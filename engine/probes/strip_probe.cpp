// Does the matvec loop want to be strip-mined?  The engine ships one
// column a iteration: one activation fetch pair, one weight fetch pair, two
// accumulators.  Its texture fetches have ~100 cycles of latency and the
// compiler thread-switches after each one, so more independent fetches in
// flight should hide more of it -- wband_probe measured 0.48 -> 1.79 GB/s
// from 1 to 16 requests in flight.  This brings that to the real body.
//
//   S1  the shipped loop      4 fetches an iteration, 2 accumulators
//   S2  two columns merged    8 fetches, 4 accumulators
//   S4  four columns merged  16 fetches, 8 accumulators
//
// The decode is the engine's own (kDec16A/kDec16B), the output is the same
// q16 pair, and every arm computes the same pairs, so the check compares the
// sorted bytes.  Priced per output row.
//
// build: make -C engine probes/strip_probe[_pi]
// run:   ./strip_probe [rows] [cols] [iters]   (default 1536 768 5)
#include "egl_surfaceless.h"
#include "perfcnt.h"
#include "matvec_bench.h"

#include "shaders/shaders.h"
#include "shaders/shaders_internal.h"
#include "core/xformat.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace std;

bool gpu_q4_shift() { return false; }

static string strip_prog(int rows, int cols, int K) {
    const int c4 = cols / 4;
    string t = "precision highp float;uniform sampler2D W,X;uniform float ws;";
    t += kDec16A + kDec16B + mb_q16_writer();
    t += "void main(){int t0=int(gl_FragCoord.x);int r0=2*t0;int r1=r0+1;";
    for (int k = 0; k < K; ++k) {
        t += "float a" + to_string(k) + "=0.0,b" + to_string(k) + "=0.0;";
    }
    t += "for(int q=0;q<" + to_string(c4 / K) + ";q++){";
    for (int k = 0; k < K; ++k) {
        const string i = to_string(k);
        t += "int c" + i + "=q*" + to_string(K) + "+" + i + ";";
        t += "vec4 xa" + i + "=texture2D(X,vec2((float(2*c" + i + ")+0.5)/float(" + to_string(c4) + "),0.5));";
        t += "vec4 xb" + i + "=texture2D(X,vec2((float(2*c" + i + "+1)+0.5)/float(" +
             to_string(c4) + "),0.5));";
        t += "float e" + i + "=dA(xa" + i + "),f" + i + "=dB(xa" + i + "),g" + i + "=dA(xb" + i + "),h" + i + "=dB(xb" + i + ");";
        t += "vec4 w" + i + "=texture2D(W,vec2((float(c" + i + ")+0.5)/float(" + to_string(c4) + "),(float(r0)+0.5)/float(" + to_string(rows) + ")));";
        t += "w" + i + "=w" + i + "*255.0-128.0;a" + i + "+=w" + i + ".x*e" + i + "+w" + i + ".y*f" + i + "+w" + i + ".z*g" + i + "+w" + i + ".w*h" + i + ";";
        t += "w" + i + "=texture2D(W,vec2((float(c" + i + ")+0.5)/float(" + to_string(c4) + "),(float(r1)+0.5)/float(" + to_string(rows) + ")));";
        t += "w" + i + "=w" + i + "*255.0-128.0;b" + i + "+=w" + i + ".x*e" + i + "+w" + i + ".y*f" + i + "+w" + i + ".z*g" + i + "+w" + i + ".w*h" + i + ";";
    }
    t += "}";
    string s0 = "float s0=", s1 = "float s1=";
    for (int k = 0; k < K; ++k) {
        s0 += (k ? "+a" : "a") + to_string(k);
        s1 += (k ? "+b" : "b") + to_string(k);
    }
    t += s0 + ";";
    t += s1 + ";";
    t += "vec2 p1=q16p(s0),p2=q16p(s1);gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);}";
    return t;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int rows = 1536, cols = 768, iters = 5;
    if (argc > 1) rows = atoi(argv[1]);
    if (argc > 2) cols = atoi(argv[2]);
    if (argc > 3) iters = atoi(argv[3]);
    if (rows % 4 || cols % 16) { printf("rows%%4, cols%%16 required\n"); return 2; }

    EglSurfaceless e = egl_surfaceless_init(2);
    if (!e.ok()) return 1;
    printf("== strip_probe ==\nrenderer %s\n%d x %d, iters %d\n",
           (const char*)glGetString(GL_RENDERER), rows, cols, iters);
    mb_quad();

    vector<unsigned char> wb((size_t)(cols / 4) * rows * 4);
    for (size_t i = 0; i < wb.size(); ++i) wb[i] = (unsigned char)((i * 37 + 11) % 255);
    GLuint wt = mb_texture(cols / 4, rows, wb);
    vector<float> xv(cols);
    for (int i = 0; i < cols; ++i) xv[i] = 0.9f * sinf((float)i * 0.37f);
    vector<unsigned char> xb = x_pack(xv, XFormat::I16_2);
    GLuint xt = mb_texture(x_texels(cols, XFormat::I16_2), 1, xb);

    printf("\n%-5s %6s %10s %10s %10s %s\n", "arm", "strip", "ms/draw", "ns/row", "vs S1", "check");
    vector<unsigned char> ref;
    double base = 0;
    for (int K : {1, 2, 4}) {
        GLuint prog = mb_program(strip_prog(rows, cols, K));
        if (!prog) return 1;
        MbTarget out = mb_target(rows / 2, 1);
        const float ws = 1.0f / 1024.0f;
        glUseProgram(prog);
        glUniform1f(glGetUniformLocation(prog, "ws"), ws);
        glUniform1i(glGetUniformLocation(prog, "W"), 0);
        glUniform1i(glGetUniformLocation(prog, "X"), 1);
        const double ms = mb_time(prog, {wt, xt}, out, out.w, 1, iters);
        vector<unsigned char> px = mb_read(out);
        vector<unsigned char> red, refred;
        for (size_t k = 0; k < px.size(); k += 4) red.push_back(px[k]);
        if (ref.empty()) ref = px;
        for (size_t k = 0; k < ref.size(); k += 4) refred.push_back(ref[k]);
        sort(red.begin(), red.end());
        sort(refred.begin(), refred.end());
        const bool same = (red == refred);
        if (K == 1) base = ms;
        printf("%-5s %6d %10.3f %10.1f %9.2fx  %s\n", K == 1 ? "S1" : (K == 2 ? "S2" : "S4"),
               K, ms, ms * 1e6 / rows, base / ms, same ? "same-pairs" : "PAIRS DIFFER");
        glDeleteFramebuffers(1, &out.fbo);
        glDeleteTextures(1, &out.tex);
    }
    printf("\nns/row is per output row.\n");
    return 0;
}
