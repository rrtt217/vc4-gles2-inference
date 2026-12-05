// What rate can a matvec stream weight bytes at?  The number the decode budget
// is missing.
//
// A matvec reads every weight byte once per token: MiniMind3's q8 container is
// 59 MB of texture, its q4 one 30 MB.  Whether that is the floor or a detail
// depends on the board's streaming rate, and nothing in the tree measures it.
//
// The first version (2026-11-30) put one fetch and one dependent add in the
// loop and measured 0.48 GB/s -- but a single accumulator serialises the
// iterations, so that number is a latency bound, not a bandwidth one.  This
// version keeps the fetch-only shape and unrolls K texels into K independent
// accumulators, which is what a matvec does (four weights an iteration, eight
// multiply-adds, no loop-carried chain of length one):
//
//   arm     loop body
//   K=1     one fetch, one add        -- the serial form, for comparison
//   K=2/4/8 K fetches, K accumulators -- how a matvec's body behaves
//   T=8     the same at 32 MB, to show the rate does not depend on footprint
//
// Each text is 4 MB (1024x1024 RGBA8), far past the board's caches; a draw
// reads every texel of every texture it binds.
//
// build: make -C engine probes/wband_probe[_pi]
// run:   ./wband_probe [w] [h] [iters]      (default 1024 1024 3)
//        PERFCNT=1 ./wband_probe ...
#include "egl_surfaceless.h"
#include "perfcnt.h"

#include <GLES2/gl2.h>

#include <chrono>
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
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        printf("FBO incomplete (%dx%d)\n", w, h);
    return t;
}

static GLuint upload(int w, int h, int seed) {
    vector<unsigned char> d((size_t)w * h * 4);
    for (size_t i = 0; i < d.size(); ++i)
        d[i] = (unsigned char)((i * 37 + seed * 101) & 0xff);
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, d.data());
    return t;
}

// T samplers, K texels an iteration into K independent accumulators.
static GLuint stream_prog(int w, int h, int T, int K) {
    string fs = "precision highp float;";
    for (int i = 0; i < T; ++i) fs += "uniform sampler2D W" + to_string(i) + ";";
    string acc, body;
    for (int k = 0; k < K; ++k) acc += "float s" + to_string(k) + "=0.0;";
    for (int i = 0; i < T; ++i) {
        body += "for(int q=0;q<" + to_string(w) + ";q+=" + to_string(K) + "){";
        for (int k = 0; k < K; ++k) {
            body += "s" + to_string(k) + "+=dot(texture2D(W" + to_string(i) +
                    ",vec2((float(q+" + to_string(k) + ")+0.5)/float(" + to_string(w) +
                    "),(float(r)+0.5)/float(" + to_string(h) + "))),vec4(1.0));";
        }
        body += "}";
    }
    string sum = "float s=(";
    for (int k = 0; k < K; ++k) sum += (k ? "+s" : "s") + to_string(k);
    sum += ");";
    fs += "void main(){int r=int(gl_FragCoord.x);" + acc + body + sum +
          "gl_FragColor=vec4(clamp(s*1.52587890625e-5,0.0,1.0),0.0,0.0,1.0);}";
    (void)w;
    return program(fs);
}

static void bind_stream(GLuint prog, const vector<GLuint>& tex, Target& t) {
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glViewport(0, 0, t.w, t.h);
    glUseProgram(prog);
    for (size_t i = 0; i < tex.size(); ++i) {
        glActiveTexture(GL_TEXTURE0 + (GLenum)i);
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glUniform1i(glGetUniformLocation(prog, ("W" + to_string(i)).c_str()), (GLint)i);
    }
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int w = 1024, h = 1024, iters = 3;
    if (argc > 1) w = atoi(argv[1]);
    if (argc > 2) h = atoi(argv[2]);
    if (argc > 3) iters = atoi(argv[3]);

    EglSurfaceless e = egl_surfaceless_init(2);
    if (!e.ok()) return 1;
    printf("== wband_probe ==\nrenderer %s\nversion %s\n%dx%d iters %d\n",
           (const char*)glGetString(GL_RENDERER), (const char*)glGetString(GL_VERSION),
           w, h, iters);

    PerfMon pm;
    if (getenv("PERFCNT_LIST")) { pm.list(); return 0; }

    const float tri[6] = {-1, -1, 3, -1, -1, 3};
    GLuint vb = 0;
    glGenBuffers(1, &vb);
    glBindBuffer(GL_ARRAY_BUFFER, vb);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);

    Target out = make_target(h, 1);
    const double mb_per_tex = (double)w * h * 4 / (1024.0 * 1024.0);
    vector<GLuint> tex;
    for (int i = 0; i < 8; ++i) tex.push_back(upload(w, h, i + 1));

    PerfMon::Sample s;
    printf("\n%-10s %6s %6s %11s %10s %10s %8s\n",
           "arm", "texs", "K", "MB/draw", "ms/draw", "GB/s", "TMU ms");
    struct Run { const char* name; int T; int K; };
    const Run runs[] = {
        {"serial", 2, 1}, {"unroll", 2, 2}, {"unroll", 2, 4}, {"unroll", 2, 8},
        {"unroll", 2, 16}, {"unroll", 8, 4}, {"unroll", 1, 4},
    };
    for (const Run& r : runs) {
        vector<GLuint> use(tex.begin(), tex.begin() + r.T);
        GLuint prog = stream_prog(w, h, r.T, r.K);
        bind_stream(prog, use, out);
        glFinish();
        const bool counters = perfcnt_enabled() && !pm.missing();
        if (counters) {
            pm.pick({"waiting-TMU", "clk-cycles-fragment-shading", "executing-valid-instr"});
            pm.begin();
        }
        glFinish();
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) bind_stream(prog, use, out);
        glFinish();
        const double ms = ms_since(t0) / iters;
        double tmu_ms = 0;
        if (counters) {
            s = pm.end();
            for (size_t k = 0; k < s.value.size(); ++k)
                if (pm.picked_name(k).find("waiting-TMU") != string::npos)
                    tmu_ms = (double)s.value[k] / (pm.qpus() * PERFCNT_CLOCK_MHZ * 1000.0) / iters;
        }
        const double mb = mb_per_tex * r.T;
        printf("%-10s %6d %6d %11.2f %10.3f %10.3f %8.2f\n",
               r.name, r.T, r.K, mb, ms, (mb / 1024.0) / (ms / 1000.0), tmu_ms);
    }

    printf("\nA token reads 59 MB (q8) or 30 MB (q4) of weights; at the K=4 rate\n");
    printf("above those set the floor of a decode if the matvec is fetch-bound.\n");
    return 0;
}
