// Does four output rows a fragment pay, now that the output can be u8?
//
// qkv_rows_probe (2026-11-21) measured four rows a fragment as +15% and
// concluded two rows was the ceiling -- because a GL fragment writes one
// RGBA8 texel and the q16 output pair holds only two rows.  With a u8 output
// a texel holds FOUR rows, so the question reopens: one activation fetch and
// four weight fetches now feed 16 multiply-adds, which is the 1.25
// instructions a weight the design assumes.
//
//   R2   two rows, q16 pair out     (the shipped shape, re-emitted here)
//   R4   four rows, u8 out          one texel holds four rows
//   R4B  four rows, u8 out, the -128 bias folded out of the loop
//
// All three read the same u8-folded activations and the same q8 weights, and
// every arm is checked against a CPU dot on the same bytes.  Priced per
// OUTPUT ROW, not per MAC executed -- the trap qkv_rows_probe recorded.
//
// build: make -C engine probes/rows4_probe[_pi]
// run:   ./rows4_probe [rows] [cols] [iters]   (default 2432 768 3)
#include "egl_surfaceless.h"
#include "perfcnt.h"
#include "matvec_bench.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace std;

bool gpu_q4_shift() { return false; }

static string r2_prog(int rows, int cols) {
    char buf[2048];
    snprintf(buf, sizeof buf,
        "precision highp float;uniform sampler2D W,X;uniform float ws;%s"
        "void main(){int t=int(gl_FragCoord.x);int r0=2*t;int r1=r0+1;float s0=0.0,s1=0.0;"
        "for(int q=0;q<%d;q++){"
        "vec4 x=texture2D(X,vec2((float(q)+0.5)/float(%d),0.5));"
        "vec4 c=texture2D(W,vec2((float(q)+0.5)/float(%d),(float(r0)+0.5)/float(%d)));"
        "s0+=dot(c*255.0-128.0,x);"
        "c=texture2D(W,vec2((float(q)+0.5)/float(%d),(float(r1)+0.5)/float(%d)));"
        "s1+=dot(c*255.0-128.0,x);}"
        "vec2 p1=q16p(s0),p2=q16p(s1);gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);}",
        mb_q16_writer().c_str(), cols / 4, cols / 4, cols / 4, rows, cols / 4, rows);
    return buf;
}

// Four rows, u8 out.  `fold` drops the per-weight -128 and corrects once.
static string r4_prog(int rows, int cols, bool fold) {
    const string dec = fold ? "c" : "c*255.0-128.0";
    const string mul = fold ? "255.0" : "1.0";
    const string base = fold ? "-128.0*sumx" : "0.0";
    const int c4 = cols / 4;
    string t = "precision highp float;uniform sampler2D W,X;uniform float ws;uniform float sumx;";
    t += "void main(){int t0=int(gl_FragCoord.x);int r0=4*t0;";
    t += "float s0=0.0,s1=0.0,s2=0.0,s3=0.0;";
    t += "for(int q=0;q<" + std::to_string(c4) + ";q++){";
    t += "vec4 x=texture2D(X,vec2((float(q)+0.5)/float(" + std::to_string(c4) + "),0.5));";
    t += "vec4 c;";
    for (int k = 0; k < 4; ++k) {
        t += "c=texture2D(W,vec2((float(q)+0.5)/float(" + std::to_string(c4) + "),"
             "(float(r0)+" + std::to_string(k) + ".5)/float(" + std::to_string(rows) + ")));";
        t += "s" + std::to_string(k) + "+=dot(" + dec + ",x);";
    }
    t += "}";
    t += "float b=" + base + ";";
    t += "gl_FragColor=clamp(vec4(s0*" + mul + "+b,s1*" + mul + "+b,s2*" + mul
         + "+b,s3*" + mul + "+b)*ws*0.5+0.5,0.0,1.0);}";
    return t;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int rows = 2432, cols = 768, iters = 3;
    if (argc > 1) rows = atoi(argv[1]);
    if (argc > 2) cols = atoi(argv[2]);
    if (argc > 3) iters = atoi(argv[3]);
    if (rows % 8) { printf("rows must be a multiple of 8\n"); return 2; }

    EglSurfaceless e = egl_surfaceless_init(2);
    if (!e.ok()) return 1;
    printf("== rows4_probe ==\nrenderer %s\n%d x %d, iters %d\n",
           (const char*)glGetString(GL_RENDERER), rows, cols, iters);
    mb_quad();

    vector<unsigned char> wb((size_t)(cols / 4) * rows * 4);
    for (size_t i = 0; i < wb.size(); ++i) wb[i] = (unsigned char)((i * 37 + 11) % 255);
    GLuint wt = mb_texture(cols / 4, rows, wb);

    vector<float> xv(cols);
    for (int i = 0; i < cols; ++i) xv[i] = 0.9f * sinf((float)i * 0.37f);
    vector<unsigned char> ba(cols);
    double sumx = 0;
    for (int i = 0; i < cols; ++i) {
        const float x = 0.5f * (xv[i] + 1.0f);
        ba[i] = (unsigned char)lrintf(x * 255.0f);
        sumx += ba[i] / 255.0;
    }
    GLuint xt = mb_texture(cols / 4, 1, ba);

    const float ws = 1.0f / 2048.0f;
    struct Arm { const char* name; string text; int rows_per_frag; bool u8out; bool fold; };
    vector<Arm> arms;
    arms.push_back({"R2", r2_prog(rows, cols), 2, false, false});
    arms.push_back({"R4", r4_prog(rows, cols, false), 4, true, false});
    arms.push_back({"R4B", r4_prog(rows, cols, true), 4, true, true});

    printf("\n%-5s %6s %10s %10s %9s %10s %8s\n", "arm", "rows/f", "ms/draw",
           "ns/row", "vs R2", "err", "exec ms");
    double base = 0;
    for (size_t i = 0; i < arms.size(); ++i) {
        GLuint prog = mb_program(arms[i].text);
        if (!prog) return 1;
        MbTarget out = mb_target(arms[i].rows_per_frag == 2 ? rows / 2 : rows / 4, 1);
        glUseProgram(prog);
        glUniform1f(glGetUniformLocation(prog, "ws"), ws);
        glUniform1f(glGetUniformLocation(prog, "sumx"), (float)sumx);
        glUniform1i(glGetUniformLocation(prog, "W"), 0);
        glUniform1i(glGetUniformLocation(prog, "X"), 1);
        const double ms = mb_time(prog, {wt, xt}, out, out.w, 1, iters);
        if (getenv("R4_DBG")) {
            vector<unsigned char> q = mb_read(out);
            double cpu = 0;
            for (int j = 0; j < cols; ++j)
                cpu += ((int)wb[j] - 128) * ((double)ba[(size_t)j] / 255.0);
            double gpu;
            if (arms[i].u8out) gpu = ((double)q[0] / 255.0 - 0.5) * 2.0 / ws;
            else gpu = mb_q16(q.data(), ws);
            printf("dbg %s px0=%d,%d,%d,%d cpu=%.2f gpu=%.2f sumx=%.2f\n", arms[i].name,
                   q[0], q[1], q[2], q[3], cpu, gpu, sumx);
        }
        vector<unsigned char> px = mb_read(out);
        double err = 0;
        for (int r = 0; r < 8; ++r) {
            double gpu;
            if (arms[i].u8out) {
                const int b = px[(size_t)(r / 4) * 4 + (r & 3)];
                gpu = ((double)b / 255.0 - 0.5) * 2.0 / ws;
            } else {
                gpu = mb_q16(&px[(size_t)(r / 2) * 4 + (r & 1) * 2], ws);
            }
            double cpu = 0;
            for (int j = 0; j < cols; ++j) {
                const int w = (int)wb[(size_t)r * cols + j] - 128;
                cpu += w * ((double)ba[(size_t)j] / 255.0);
            }
            const double den = fabs(cpu) > 1e-3 ? fabs(cpu) : 1e-3;
            err = std::max(err, fabs(gpu - cpu) / den);
        }
        if (i == 0) base = ms;
        printf("%-5s %6d %10.3f %10.2f %8.2fx %10.2e\n", arms[i].name,
               arms[i].rows_per_frag, ms, ms * 1e6 / rows, base / ms, err);
        glDeleteFramebuffers(1, &out.fbo);
        glDeleteTextures(1, &out.tex);
    }
    printf("\nns/row is per output row: R4 does twice the arithmetic of R2 a fragment.\n");
    return 0;
}