// What does one GPU job cost when the fragment work is held constant?
//
// The engine's decode issues ~135 draws a step, and a draw on VC4 is not one
// price: it is a target bind, a viewport, a program, texture/uniform setup and
// a bin/tile launch.  This probe isolates the *job* part by running the same
// real matvec text twice with the same total fragment count:
//
//   A   one target, K draws, each draw a viewport of the same target
//   B   K targets, one draw each
//
// The target is 768 texels wide and the pair kernel writes 768 pairs, so A's
// K segments have width 768/K and B's K targets have that same width.  Both
// arms issue K draws, each draw shades 768/K fragments, and the two arms
// together shade exactly 768 fragments; only the number of FBOs differs.
// The shader is matvec_q8_pair_logits(1536, 768) -- the qkv/logits pair body,
// not a toy.
//
// build: make -C engine probes/jobcost_probe
//        make -C engine probes/jobcost_probe_pi CROSS_SYSROOT=<sysroot>
// run:   ./jobcost_probe [--reps N] [--perf]
//        PERFCNT=1 ./jobcost_probe --perf
//
// K = 1, 4, 8, 16, 32; each point's min of N runs (default 5).  The answer is
// the slope difference dB/dK - dA/dK: ms of fixed cost per job.
#include "egl_surfaceless.h"
#include "matvec_bench.h"
#include "perfcnt.h"

#include "shaders/shaders.h"
#include "core/xformat.h"

#include <GLES2/gl2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using std::string;
using std::vector;

bool gpu_q4_shift() { return false; }

static const int kRows = 1536;
static const int kCols = 768;
static const int kPairs = kRows / 2;   // 768 output texels, one pair each

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static void run_a(int K, int seg, const MbTarget& a) {
    glBindFramebuffer(GL_FRAMEBUFFER, a.fbo);
    for (int i = 0; i < K; ++i) {
        glViewport(i * seg, 0, seg, 1);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
}

static void run_b(int K, int seg, const vector<MbTarget>& b) {
    for (int i = 0; i < K; ++i) {
        glBindFramebuffer(GL_FRAMEBUFFER, b[(size_t)i].fbo);
        glViewport(0, 0, seg, 1);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
}

static double time_a(int K, int seg, const MbTarget& a) {
    glFinish();
    const double t0 = now_ms();
    run_a(K, seg, a);
    glFinish();
    return now_ms() - t0;
}

static double time_b(int K, int seg, const vector<MbTarget>& b) {
    glFinish();
    const double t0 = now_ms();
    run_b(K, seg, b);
    glFinish();
    return now_ms() - t0;
}

static void free_target(MbTarget& t) {
    if (t.fbo) glDeleteFramebuffers(1, &t.fbo);
    if (t.tex) glDeleteTextures(1, &t.tex);
    t.fbo = t.tex = 0;
}

static double ls_slope(const vector<double>& x, const vector<double>& y) {
    const double n = (double)x.size();
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        sx += x[i]; sy += y[i]; sxx += x[i] * x[i]; sxy += x[i] * y[i];
    }
    const double den = n * sxx - sx * sx;
    return std::fabs(den) < 1e-12 ? 0.0 : (n * sxy - sx * sy) / den;
}

static long long counter(const PerfMon& pm, const PerfMon::Sample& s, const char* sub) {
    for (size_t i = 0; i < pm.picked_count() && i < s.value.size(); ++i)
        if (pm.picked_name(i).find(sub) != string::npos) return (long long)s.value[i];
    return -1;
}

static void print_gpu(const char* label, const PerfMon& pm, const PerfMon::Sample& s,
                      double wall_ms) {
    const double to_ms = 1.0 / ((double)pm.qpus() * PERFCNT_CLOCK_MHZ * 1000.0);
    const long long frag = counter(pm, s, "clk-cycles-fragment-shading");
    const long long exec = counter(pm, s, "executing-valid-instr");
    const long long idle = counter(pm, s, "idle-clk-cycles");
    printf("PERFCNT %-10s", label);
    if (frag >= 0) printf(" frag=%.3fms", (double)frag * to_ms);
    if (exec >= 0) printf(" exec=%.3fms", (double)exec * to_ms);
    if (idle >= 0) printf(" idle=%.3fms", (double)idle * to_ms);
    printf(" wall=%.3fms\n", wall_ms);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int reps = 5;
    bool perf = perfcnt_enabled();
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--perf")) perf = true;
        else { printf("usage: %s [--reps N] [--perf]\n", argv[0]); return 2; }
    }
    if (reps < 1) reps = 1;

    EglSurfaceless e = egl_surfaceless_init(2);
    if (!e.ok()) return 1;
    GLint max_tex = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_tex);
    printf("== jobcost_probe ==\nrenderer %s\nmax texture %d\n",
           (const char*)glGetString(GL_RENDERER), max_tex);
    printf("shape %dx%d, pair target %d x 1, total fragments/arm %d, reps %d\n",
           kRows, kCols, kPairs, kPairs, reps);
    if (kRows > max_tex || kPairs > max_tex) {
        printf("shape does not fit GL_MAX_TEXTURE_SIZE\n");
        return 1;
    }

    mb_quad();

    vector<unsigned char> wb((size_t)(kCols / 4) * kRows * 4);
    for (size_t i = 0; i < wb.size(); ++i) wb[i] = (unsigned char)((i * 37 + 11) % 255);
    GLuint wt = mb_texture(kCols / 4, kRows, wb);
    vector<float> xv(kCols);
    for (int i = 0; i < kCols; ++i) xv[(size_t)i] = 0.9f * sinf((float)i * 0.37f);
    vector<unsigned char> xb = x_pack(xv, XFormat::I16_2);
    GLuint xt = mb_texture(x_texels(kCols, XFormat::I16_2), 1, xb);

    const string src = matvec_q8_pair_logits(kRows, kCols, XFormat::I16_2, false);
    GLuint prog = mb_program(src);
    if (!prog) return 1;
    glUseProgram(prog);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    const GLfloat ws = 1.0f / 1024.0f;
    glUniform1f(glGetUniformLocation(prog, "ws"), ws);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, wt);
    glUniform1i(glGetUniformLocation(prog, "W"), 0);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, xt);
    glUniform1i(glGetUniformLocation(prog, "X"), 1);

    PerfMon pm;
    bool pm_ok = false;
    if (perf && !pm.missing())
        pm_ok = pm.pick({"clk-cycles-fragment-shading", "executing-valid-instr",
                         "idle-clk-cycles"});

    MbTarget a = mb_target(kPairs, 1);
    const int kk[] = {1, 4, 8, 16, 32};
    vector<double> xs, ta, tb;
    printf("\n%-3s %7s %9s %10s %10s %10s\n", "K", "seg_w", "frag/job", "A ms", "B ms", "B-A ms");
    for (int K : kk) {
        if (kPairs % K) { printf("K=%d does not divide %d\n", K, kPairs); return 1; }
        const int seg = kPairs / K;
        vector<MbTarget> b;
        b.reserve((size_t)K);
        for (int i = 0; i < K; ++i) b.push_back(mb_target(seg, 1));

        run_a(K, seg, a);
        run_b(K, seg, b);
        glFinish();

        double best_a = 1e30, best_b = 1e30;
        for (int r = 0; r < reps; ++r) {
            if (r & 1) {
                best_b = std::min(best_b, time_b(K, seg, b));
                best_a = std::min(best_a, time_a(K, seg, a));
            } else {
                best_a = std::min(best_a, time_a(K, seg, a));
                best_b = std::min(best_b, time_b(K, seg, b));
            }
        }
        xs.push_back((double)K);
        ta.push_back(best_a);
        tb.push_back(best_b);
        printf("%-3d %7d %9d %10.4f %10.4f %+10.4f\n", K, seg, kPairs / K,
               best_a, best_b, best_b - best_a);

        if (K == 32 && pm_ok) {
            pm.begin();
            run_a(K, seg, a);
            glFinish();
            PerfMon::Sample sa = pm.end();
            print_gpu("A K=32", pm, sa, best_a);
            pm.begin();
            run_b(K, seg, b);
            glFinish();
            PerfMon::Sample sb = pm.end();
            print_gpu("B K=32", pm, sb, best_b);
        }

        for (MbTarget& t : b) free_target(t);
    }
    free_target(a);

    const double slope_a = ls_slope(xs, ta);
    const double slope_b = ls_slope(xs, tb);
    const double per_job = slope_b - slope_a;
    const double endpoint = (xs.empty() || xs.back() == xs.front())
                                ? 0.0
                                : ((tb.back() - tb.front()) - (ta.back() - ta.front())) /
                                      (xs.back() - xs.front());
    printf("\nslope A = %.6f ms/K\nslope B = %.6f ms/K\n", slope_a, slope_b);
    printf("per_job = slopeB - slopeA = %.6f ms/job  (endpoint %.6f)\n", per_job, endpoint);
    printf("135 jobs -> %.2f ms/token fixed tax at this per-job price\n", per_job * 135.0);
    if (per_job >= 0.3)
        printf("VERDICT: per_job >= 0.3 ms -> merging jobs / fewer FBO switches is worth more than kernel work.\n");
    else if (per_job <= 0.1)
        printf("VERDICT: per_job <= 0.1 ms -> the 60 ms is not the job count; look at GPU per-draw work (tile writeback / bin).\n");
    else
        printf("VERDICT: 0.1 < per_job < 0.3 ms -> job tax is real but not the whole 60 ms.\n");

    return 0;
}
