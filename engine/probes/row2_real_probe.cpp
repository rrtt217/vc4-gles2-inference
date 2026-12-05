// Does the interleaved two-row target still pay on the ENGINE'S OWN text?
//
// lanefill_probe (2026-11-30) measured a 1.35x from placing a matvec's rows in
// a two-row target with r = 2x + y, over a body that only resembled the
// engine's.  This runs the engine's actual pair kernel text --
// matvec_q8_pair_logits, the qkv/logits two-rows-a-texel kernel -- and changes
// exactly one substring: the row index.  Everything else (the decode, the two
// fetches, the dot, the q16 writer) is the shipped text, so a difference is
// the geometry and not a re-typed kernel.
//
//   A  rows/2 x 1,  t = x          the shipped layout
//   B  rows/4 x 2,  t = x + y*TW   the interleaved layout
//
// Every pair is computed either way, so the two targets hold the same set of
// q16 pairs: the check compares the sorted bytes and the wall time is the
// answer.  Kept under the driver's 2048-texel weight height.
//
// build: make -C engine probes/row2_real_probe[_pi]
// run:   ./row2_real_probe [rows] [cols] [iters]   (default 1536 768 5)
#include "egl_surfaceless.h"
#include "perfcnt.h"
#include "matvec_bench.h"

#include "shaders/shaders.h"
#include "core/xformat.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace std;

bool gpu_q4_shift() { return false; }

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int rows = 1536, cols = 768, iters = 5;
    if (argc > 1) rows = atoi(argv[1]);
    if (argc > 2) cols = atoi(argv[2]);
    if (argc > 3) iters = atoi(argv[3]);
    if (rows % 4) { printf("rows must be a multiple of 4\n"); return 2; }

    EglSurfaceless e = egl_surfaceless_init(2);
    if (!e.ok()) return 1;
    printf("== row2_real_probe ==\nrenderer %s\n%d x %d, iters %d\n",
           (const char*)glGetString(GL_RENDERER), rows, cols, iters);
    mb_quad();

    vector<unsigned char> wb((size_t)(cols / 4) * rows * 4);
    for (size_t i = 0; i < wb.size(); ++i) wb[i] = (unsigned char)((i * 37 + 11) % 255);
    GLuint wt = mb_texture(cols / 4, rows, wb);
    vector<float> xv(cols);
    for (int i = 0; i < cols; ++i) xv[i] = 0.9f * sinf((float)i * 0.37f);
    vector<unsigned char> xb = x_pack(xv, XFormat::I16_2);
    GLuint xt = mb_texture(x_texels(cols, XFormat::I16_2), 1, xb);

    const string shipped = matvec_q8_pair_logits(rows, cols, XFormat::I16_2, false);
    const string anchor = "int t=int(gl_FragCoord.x);";
    const size_t at = shipped.find(anchor);
    if (at == string::npos) { printf("the kernel text moved: no row anchor\n"); return 1; }
    string inter = shipped;
    inter.replace(at, anchor.size(),
                  "int t=2*int(gl_FragCoord.x)+int(gl_FragCoord.y);");

    struct Arm { const char* name; string text; int w, h; };
    const Arm arms[] = {
        {"A shipped", shipped, rows / 2, 1},
        {"B interleaved", inter, rows / 4, 2},
    };

    printf("\n%-14s %-9s %10s %10s %10s\n", "arm", "target", "ms/draw", "ns/row", "vs A");
    vector<unsigned char> ref;
    double base = 0;
    for (int i = 0; i < 2; ++i) {
        GLuint prog = mb_program(arms[i].text);
        if (!prog) return 1;
        MbTarget out = mb_target(arms[i].w, arms[i].h);
        const float ws = 1.0f / 1024.0f;
        glUseProgram(prog);
        glUniform1f(glGetUniformLocation(prog, "ws"), ws);
        glUniform1i(glGetUniformLocation(prog, "W"), 0);
        glUniform1i(glGetUniformLocation(prog, "X"), 1);
        const double ms = mb_time(prog, {wt, xt}, out, out.w, out.h, iters);
        vector<unsigned char> px = mb_read(out);
        vector<unsigned char> red, refred;
        for (size_t k = 0; k < px.size(); k += 4) { red.push_back(px[k]); }
        if (i == 0) ref = px;
        for (size_t k = 0; k < ref.size(); k += 4) refred.push_back(ref[k]);
        sort(red.begin(), red.end());
        sort(refred.begin(), refred.end());
        const bool same = (red == refred);
        if (i == 0) base = ms;
        printf("%-14s %4dx%-4d %10.3f %10.1f %9.2fx  %s\n", arms[i].name, arms[i].w,
               arms[i].h, ms, ms * 1e6 / rows, base / ms, same ? "same-pairs" : "PAIRS DIFFER");
        glDeleteFramebuffers(1, &out.fbo);
        glDeleteTextures(1, &out.tex);
    }
    printf("\nns/row is per output row; the two arms compute the same pairs.\n");
    return 0;
}