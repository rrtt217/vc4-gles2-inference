// Does a one-row-tall target cost anything on VC4 -- and if it does, is it the
// lanes or the memory pattern?
//
// The engine lays every matvec out as a target one pixel tall: `draw()` emits
// `glViewport(x0, 0, w, 1)` into a `rows x 1` target, one fragment a row
// (engine/src/gpu_matvec.cpp, engine/src/gpu_state.cpp).  VC4's fragment
// pipeline is built around 2x2 pixel quads, four of which fill one 16-lane QPU
// instruction, so a one-row target should cover 8 of 16 lanes and pay twice
// the instructions a fragment.
//
// The first run (2026-11-30) said the opposite: a 2-row target was *slower*
// per fragment, and its "waiting-TMU" cycles were twice the 1-row arm's.  That
// leaves two explanations, and this probe now separates them:
//
//   lanes  a 2-row target fills both rows of every quad (16 of 16 lanes)
//   memory a 2x2 quad in a strided layout touches rows r, r+1, r+W, r+W+1 of
//          the weight matrix -- two pairs far apart, four cache lines a quad,
//          where a 1-row target touches two lines
//
// Both layouts have the same fragment count and the same arithmetic; only the
// row a fragment computes changes, so every arm computes the same set of rows
// and the sorted outputs must be identical.
//
//   arm  target    row of fragment (x, y)   what it holds fixed
//   A    rows x 1  r = x                     the engine's layout
//   B    W x 2     r = x + y*W               lanes full, but rows far apart
//   C    W x 4     r = x + y*W               the same, deeper
//   D    W x 2     r = 2x + y                lanes full, quad = 4 adjacent rows
//   E    W x 4     r = 4x + y                lanes full, quad = 4 adjacent rows
//   F    rows x 1  r = (x*257) mod rows      lanes as A, rows scattered
//
// If D/E beat A, the lanes are real and B/C lost to the memory pattern.  If D/E
// land with A, a taller target buys nothing.  F prices the memory pattern on
// its own: same lanes as A, no locality.
//
// build: make -C engine probes/lanefill_probe[_pi]
// run:   ./lanefill_probe [rows] [cols] [iters]      (default 1024 512 10)
//        PERFCNT=1 ./lanefill_probe ...              adds the QPU columns
#include "egl_surfaceless.h"
#include "perfcnt.h"

#include <GLES2/gl2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace std;
using Clock = chrono::steady_clock;
static double ms_since(Clock::time_point t) {
    return chrono::duration<double, milli>(Clock::now() - t).count();
}

static GLuint compile(GLenum type, const string& src) {
    GLuint s = glCreateShader(type);
    const char* p = src.c_str();
    glShaderSource(s, 1, &p, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[4096] = {0};
        glGetShaderInfoLog(s, sizeof(log) - 1, nullptr, log);
        printf("SHADER FAIL: %s\n", log);
    }
    return s;
}

static GLuint program(const string& fs) {
    const char* vs = "attribute vec2 p; void main(){gl_Position=vec4(p,0.,1.);}";
    GLuint p = glCreateProgram();
    glAttachShader(p, compile(GL_VERTEX_SHADER, vs));
    glAttachShader(p, compile(GL_FRAGMENT_SHADER, fs));
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[4096] = {0};
        glGetProgramInfoLog(p, sizeof(log) - 1, nullptr, log);
        printf("LINK FAIL: %s\n", log);
    }
    return p;
}

struct Target { GLuint tex = 0, fbo = 0; int w = 0, h = 0; };

static Target make_target(int w, int h) {
    Target t;
    t.w = w; t.h = h;
    glGenTextures(1, &t.tex);
    glBindTexture(GL_TEXTURE_2D, t.tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glGenFramebuffers(1, &t.fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.tex, 0);
    GLenum st = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (st != GL_FRAMEBUFFER_COMPLETE) printf("FBO incomplete: 0x%x (%dx%d)\n", st, w, h);
    return t;
}

static GLuint upload_rgba(int w, int h, const vector<unsigned char>& data) {
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, data.data());
    return t;
}

// One q8 matvec body, the engine's single-row inner loop: a weight texel (four
// weights) and one activation texel (four values) feed four multiply-adds.
// `row` is the row expression for fragment (x, y).
static GLuint matvec_prog(int rows, int cols, int tw, const string& row) {
    const int c4 = cols / 4;
    char buf[2048];
    snprintf(buf, sizeof buf,
        "precision highp float;uniform sampler2D W,X;"
        "void main(){int x=int(gl_FragCoord.x),y=int(gl_FragCoord.y);"
        "int r=%s;"
        "float s=0.0;"
        "for(int q=0;q<%d;q++){"
        "vec4 c=texture2D(W,vec2((float(q)+0.5)/float(%d),(float(r)+0.5)/float(%d)));"
        "vec4 w=c*255.0-128.0;"
        "vec4 xv=texture2D(X,vec2((float(q)+0.5)/float(%d),0.5))*255.0-128.0;"
        "s+=dot(w,xv);}"
        "gl_FragColor=vec4(clamp(s*3.0517578125e-5,0.0,1.0),0.0,0.0,1.0);}",
        row.c_str(), c4, c4, rows, c4);
    (void)tw;
    return program(buf);
}

static void draw(GLuint prog, GLuint wt, GLuint xt, Target& t, int tw) {
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glViewport(0, 0, tw, t.h);
    glUseProgram(prog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, wt);
    glUniform1i(glGetUniformLocation(prog, "W"), 0);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, xt);
    glUniform1i(glGetUniformLocation(prog, "X"), 1);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

static vector<unsigned char> read_back(Target& t) {
    vector<unsigned char> px((size_t)t.w * t.h * 4, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glFinish();
    glReadPixels(0, 0, t.w, t.h, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
    return px;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int rows = 1024, cols = 512, iters = 10;
    if (argc > 1) rows = atoi(argv[1]);
    if (argc > 2) cols = atoi(argv[2]);
    if (argc > 3) iters = atoi(argv[3]);
    if (rows % 4 || cols % 4) { printf("rows and cols must be multiples of 4\n"); return 2; }

    EglSurfaceless e = egl_surfaceless_init(2);
    if (!e.ok()) return 1;
    printf("== lanefill_probe ==\nrenderer %s\nversion %s\nrows %d cols %d iters %d\n",
           (const char*)glGetString(GL_RENDERER), (const char*)glGetString(GL_VERSION),
           rows, cols, iters);

    PerfMon pm;
    if (getenv("PERFCNT_LIST")) { pm.list(); return 0; }

    vector<unsigned char> wd((size_t)(cols / 4) * rows * 4);
    for (size_t i = 0; i < wd.size(); ++i) wd[i] = (unsigned char)((i * 37 + 11) & 0xff);
    const GLuint wt = upload_rgba(cols / 4, rows, wd);
    vector<unsigned char> xd((size_t)(cols / 4) * 4);
    for (size_t i = 0; i < xd.size(); ++i) xd[i] = (unsigned char)((i * 53 + 7) & 0xff);
    const GLuint xt = upload_rgba(cols / 4, 1, xd);

    const float tri[6] = {-1, -1, 3, -1, -1, 3};
    GLuint vb = 0;
    glGenBuffers(1, &vb);
    glBindBuffer(GL_ARRAY_BUFFER, vb);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);

    struct Arm { const char* name; int h; string row; };
    const Arm arms[] = {
        {"A 1-row",      1, "x"},
        {"B 2-row",      2, "x+y*" + to_string(rows / 2)},
        {"C 4-row",      4, "x+y*" + to_string(rows / 4)},
        {"D 2-row-int",  2, "2*x+y"},
        {"E 4-row-int",  4, "4*x+y"},
        // GLSL ES 1.00 has no %; a bijective scatter over the same rows.
        {"F 1-row-perm", 1, "((x*257)-((x*257)/" + to_string(rows) + ")*" + to_string(rows) + ")"},
    };
    const int n_arms = (int)(sizeof arms / sizeof arms[0]);

    PerfMon::Sample samples[8];
    vector<unsigned char> ref;
    double ms[8] = {0};
    double exec_ms[8] = {0}, tmu_ms[8] = {0};
    printf("\n%-13s %-9s %9s %9s %9s %8s %8s\n",
           "arm", "target", "ms/draw", "ns/frag", "vs A", "exec ms", "TMU ms");
    for (int i = 0; i < n_arms; ++i) {
        const int h = arms[i].h;
        const int tw = rows / h;
        Target t = make_target(tw, h);
        GLuint prog = matvec_prog(rows, cols, tw, arms[i].row);
        draw(prog, wt, xt, t, tw);
        glFinish();
        draw(prog, wt, xt, t, tw);
        glFinish();
        const bool counters = perfcnt_enabled() && !pm.missing();
        if (counters && i == 0) {
            pm.pick({"clk-cycles-fragment-shading", "executing-valid-instr",
                     "idle-clk-cycles", "waiting-TMU"});
            printf("PERFCNT: %zu counters\n", pm.picked_count());
        }
        if (counters) pm.begin();
        glFinish();
        auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) draw(prog, wt, xt, t, tw);
        glFinish();
        const double total = ms_since(t0);
        if (counters) {
            samples[i] = pm.end();
            long long exec = 0, tmu = 0;
            for (size_t k = 0; k < samples[i].value.size(); ++k) {
                const string& n = pm.picked_name(k);
                if (n.find("executing-valid-instr") != string::npos) exec = samples[i].value[k];
                else if (n.find("waiting-TMU") != string::npos) tmu = samples[i].value[k];
            }
            const double to_ms = 1.0 / (pm.qpus() * PERFCNT_CLOCK_MHZ * 1000.0) / iters;
            exec_ms[i] = exec * to_ms;
            tmu_ms[i] = tmu * to_ms;
        }
        ms[i] = total / iters;
        const double frags = (double)rows * iters;

        vector<unsigned char> px = read_back(t);
        vector<unsigned char> sorted = px, ref_sorted = ref;
        if (i == 0) ref = px;
        bool same = px.size() == ref.size();
        if (same) {
            // Every arm computes the same set of rows, in a different order, so
            // compare the sorted values rather than the texels.
            vector<unsigned char> a(px.size() / 4), b(ref.size() / 4);
            for (size_t k = 0; k < a.size(); ++k) { a[k] = px[k * 4]; b[k] = ref[k * 4]; }
            sort(a.begin(), a.end());
            sort(b.begin(), b.end());
            same = (a == b);
        }
        printf("%-13s %5dx%-3d %9.3f %9.2f %8.2fx %8.3f %8.3f  %s\n",
               arms[i].name, tw, h, ms[i], ms[i] * 1e6 / frags,
               ms[0] / ms[i], exec_ms[i], tmu_ms[i], same ? "same-rows" : "ROWS DIFFER");
        glDeleteFramebuffers(1, &t.fbo);
        glDeleteTextures(1, &t.tex);
    }
    printf("\nD/E beat A -> the lanes are real and a taller target pays;\n");
    printf("F slower than A -> the weight row covered by a quad is what costs.\n");
    return 0;
}
