// Does four rows a fragment plus a u8 swiglu output remove the FFN pair_swiglu stall?
//
// The engine's pair_swiglu (x_q8_pair_swiglu) is two output rows a fragment:
// one activation pair feeds four weight rows (gate/up x r0/r1), so 16 weights
// pay 4 weight fetches + 2 activation fetches.  This probe re-emits the same
// body with four output rows a fragment and a u8 store (one RGBA8 texel holds
// four rows): 32 weights pay 8 weight fetches + 2 activation fetches, i.e. the
// same 4 weight + 1 activation per 16.  That is the rows4_probe mechanism,
// applied to the pair_swiglu body rather than a plain matvec.
//
//   R2  two rows, q16 pair out, shipped text (kernel_gen PairSwiglu, K=1)
//   R4  four rows, u8 out, kernel_gen PairSwiglu rows=4/SwigluU8
//
// The u8 store is a new downstream contract (w2 would have to read four rows a
// texel); this probe prices and checks the kernel only, it does not wire it.
//
// build: make -C engine probes/pairswiglu4_probe[_pi]
// run:   PERFCNT=1 ./pairswiglu4_probe [rows] [cols]
#include "egl_surfaceless.h"
#include "matvec_bench.h"
#include "perfcnt.h"

#include "shaders/kernel_gen.h"
#include "shaders/shaders.h"
#include "shaders/shaders_internal.h"
#include "core/xformat.h"

#include <GLES2/gl2.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using std::string;
using std::to_string;
using std::vector;

bool gpu_q4_shift() { return false; }

static int q16_raw(const unsigned char* p) {
    int v = (int)p[0] * 256 + (int)p[1];
    return v >= 32768 ? v - 65536 : v;
}

static void gpu_line(const char* name, const PerfMon& pm, const PerfMon::Sample& s,
                     double wall) {
    const double to = 1.0 / ((double)pm.qpus() * PERFCNT_CLOCK_MHZ * 1000.0);
    long long frag = -1, exec = -1, idle = -1;
    for (size_t i = 0; i < pm.picked_count() && i < s.value.size(); ++i) {
        const string& n = pm.picked_name(i);
        if (n.find("clk-cycles-fragment-shading") != string::npos) frag = (long long)s.value[i];
        else if (n.find("executing-valid-instr") != string::npos) exec = (long long)s.value[i];
        else if (n.find("idle-clk-cycles") != string::npos) idle = (long long)s.value[i];
    }
    printf("%-3s wall=%7.3f", name, wall);
    if (frag >= 0) printf(" frag=%7.3f", (double)frag * to);
    if (exec >= 0) printf(" exec=%7.3f", (double)exec * to);
    if (idle >= 0) printf(" idle=%7.3f", (double)idle * to);
    if (frag >= 0 && exec >= 0)
        printf(" fe=%7.3f", (double)(frag - exec) * to);
    printf("\n");
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int rows = 1216, cols = 768;
    if (argc > 1) rows = atoi(argv[1]);
    if (argc > 2) cols = atoi(argv[2]);
    if (rows % 4 || cols % 4) { printf("rows/cols must be multiples of 4\n"); return 2; }

    EglSurfaceless e = egl_surfaceless_init(2);
    if (!e.ok()) return 1;
    printf("== pairswiglu4_probe ==\nrenderer %s\n%dx%d, uo=4 (activation +/-0.125), ws=1/1024\n",
           (const char*)glGetString(GL_RENDERER), rows, cols);

    const string r2 = kg_matvec(kg_q8_pair_swiglu(rows, cols, false, 0));
    const string rf = kg_matvec(kg_q8_pair_swiglu_fold(rows, cols, false, 0));
    const string rl = kg_matvec(kg_q8_pair_swiglu_lowreg(rows, cols, false, 0));
    // Two accumulators only: one row per pass, two columns of activations at
    // a time.  This is the harshest register cut; it re-fetches X once per
    // row, so its fetch count is NOT the candidate we would ship.
    auto col = [&](const char* row, const char* s0, const char* s1) {
        return string("for(int q=0;q<") + to_string(cols / 4) + ";q++){" +
               "{vec4 w=texture2D(W1,vec2((float(q)+0.5)/float(" + to_string(cols / 4) +
               "),(float(" + row + ")+0.5)/float(" + to_string(rows) + ")));"
               "w=w*255.0-128.0;"
               "{vec4 x=texture2D(X,vec2((float(2*q)+0.5)/float(" + to_string(cols / 2) +
               "),0.5));float a0=dA(x),a1=dB(x);" + s0 + "+=w.x*a0+w.y*a1;}"
               "{vec4 x=texture2D(X,vec2((float(2*q+1)+0.5)/float(" + to_string(cols / 2) +
               "),0.5));float a2=dA(x),a3=dB(x);" + s0 + "+=w.z*a2+w.w*a3;}}"
               "{vec4 w=texture2D(W2,vec2((float(q)+0.5)/float(" + to_string(cols / 4) +
               "),(float(" + row + ")+0.5)/float(" + to_string(rows) + ")));"
               "w=w*255.0-128.0;"
               "{vec4 x=texture2D(X,vec2((float(2*q)+0.5)/float(" + to_string(cols / 2) +
               "),0.5));float a0=dA(x),a1=dB(x);" + s1 + "+=w.x*a0+w.y*a1;}"
               "{vec4 x=texture2D(X,vec2((float(2*q+1)+0.5)/float(" + to_string(cols / 2) +
               "),0.5));float a2=dA(x),a3=dB(x);" + s1 + "+=w.z*a2+w.w*a3;}}}";
    };
    string rl3 = head(XFormat::I16_2) + kDec16A + kDec16B + qz_sl() +
        "uniform sampler2D W1,W2,X;uniform float ws1,ws2;"
        "void main(){int t=int(gl_FragCoord.x);int r0=2*t;int r1=min(r0+1," +
        to_string(rows - 1) + ");float s0=0.0,s1=0.0;" +
        col("r0", "s0", "s1") +
        "float v0=sl(qz(s0*ws1),qz(s1*ws2));s0=0.0;s1=0.0;" +
        col("r1", "s0", "s1") +
        "float v1=sl(qz(s0*ws1),qz(s1*ws2));gl_FragColor=x_st2(v0,v1);}";
    const string r4 = kg_matvec(kg_q8_pair_swiglu4(rows, cols, 0));
    if (r2.empty() || rf.empty() || rl.empty() || r4.empty()) { printf("kernel_gen emitted nothing\n"); return 1; }
    printf("R2 text %zu B, RF %zu B, RL %zu B, R4 %zu B\n", r2.size(), rf.size(), rl.size(), r4.size());

    mb_quad();
    vector<unsigned char> w1((size_t)(cols / 4) * rows * 4), w2 = w1;
    for (size_t i = 0; i < w1.size(); ++i) {
        w1[i] = (unsigned char)((i * 37 + 11) % 255);
        w2[i] = (unsigned char)((i * 53 + 7) % 255);
    }
    GLuint wt1 = mb_texture(cols / 4, rows, w1);
    GLuint wt2 = mb_texture(cols / 4, rows, w2);
    vector<float> xv(cols);
    for (int i = 0; i < cols; ++i) xv[(size_t)i] = 0.9f * sinf((float)i * 0.37f);
    vector<unsigned char> xb = x_pack(xv, XFormat::I16_2);
    GLuint xt = mb_texture(x_texels(cols, XFormat::I16_2), 1, xb);

    GLuint p2 = mb_program(r2), pf = mb_program(rf), pl = mb_program(rl), p4 = mb_program(r4);
    GLuint pl3 = mb_program(rl3);
    if (!p2 || !pf || !pl || !p4 || !pl3) return 1;
    MbTarget t2 = mb_target(rows / 2, 1);
    MbTarget tf = mb_target(rows / 2, 1);
    MbTarget tl = mb_target(rows / 2, 1);
    MbTarget tl3 = mb_target(rows / 2, 1);
    MbTarget t4 = mb_target(rows / 4, 1);
    const float ws = 1.0f / 1024.0f, uo = 4.0f;
    auto setup = [&](GLuint p) {
        glUseProgram(p);
        glUniform1f(glGetUniformLocation(p, "ws1"), ws);
        glUniform1f(glGetUniformLocation(p, "ws2"), ws);
        glUniform1f(glGetUniformLocation(p, "uo"), uo);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, wt1);
        glUniform1i(glGetUniformLocation(p, "W1"), 0);
        glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, wt2);
        glUniform1i(glGetUniformLocation(p, "W2"), 1);
        glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, xt);
        glUniform1i(glGetUniformLocation(p, "X"), 2);
    };
    setup(p2); const double ms2 = mb_time(p2, {wt1, wt2, xt}, t2, t2.w, 1, 5, 3);
    setup(pf); const double msf = mb_time(pf, {wt1, wt2, xt}, tf, tf.w, 1, 5, 3);
    setup(pl); const double msl = mb_time(pl, {wt1, wt2, xt}, tl, tl.w, 1, 5, 3);
    setup(p4); const double ms4 = mb_time(p4, {wt1, wt2, xt}, t4, t4.w, 1, 5, 3);
    setup(pl3); const double msl3 = mb_time(pl3, {wt1, wt2, xt}, tl3, tl3.w, 1, 5, 3);
    printf("timing: R2 %.3f ms, RF %.3f ms, RL %.3f ms, RL3 %.3f ms, R4 %.3f ms; R2/RL %.2fx, R2/RL3 %.2fx\n",
           ms2, msf, msl, msl3, ms4, ms2 / msl, ms2 / msl3);

    if (perfcnt_enabled()) {
        PerfMon pm;
        if (!pm.missing() && pm.pick({"clk-cycles-fragment-shading",
                                      "executing-valid-instr", "idle-clk-cycles"})) {
            setup(p2);
            pm.begin();
            glBindFramebuffer(GL_FRAMEBUFFER, t2.fbo); glViewport(0, 0, t2.w, 1);
            glDrawArrays(GL_TRIANGLES, 0, 3); glFinish();
            PerfMon::Sample s2 = pm.end();
            gpu_line("R2", pm, s2, ms2);
            setup(pf);
            pm.begin();
            glBindFramebuffer(GL_FRAMEBUFFER, tf.fbo); glViewport(0, 0, tf.w, 1);
            glDrawArrays(GL_TRIANGLES, 0, 3); glFinish();
            PerfMon::Sample sf = pm.end();
            gpu_line("RF", pm, sf, msf);
            setup(pl);
            pm.begin();
            glBindFramebuffer(GL_FRAMEBUFFER, tl.fbo); glViewport(0, 0, tl.w, 1);
            glDrawArrays(GL_TRIANGLES, 0, 3); glFinish();
            PerfMon::Sample sl = pm.end();
            gpu_line("RL", pm, sl, msl);
            setup(pl3);
            pm.begin();
            glBindFramebuffer(GL_FRAMEBUFFER, tl3.fbo); glViewport(0, 0, tl3.w, 1);
            glDrawArrays(GL_TRIANGLES, 0, 3); glFinish();
            PerfMon::Sample sl3 = pm.end();
            gpu_line("RL3", pm, sl3, msl3);
            setup(p4);
            pm.begin();
            glBindFramebuffer(GL_FRAMEBUFFER, t4.fbo); glViewport(0, 0, t4.w, 1);
            glDrawArrays(GL_TRIANGLES, 0, 3); glFinish();
            PerfMon::Sample s4 = pm.end();
            gpu_line("R4", pm, s4, ms4);
        }
    }

    vector<unsigned char> q2 = mb_read(t2), q4 = mb_read(t4);
    double max_abs = 0, max_rel = 0;
    int mn = 32767, mx = -32768;
    const int n = std::min(rows, 256);
    for (int r = 0; r < n; ++r) {
        const int v2 = q16_raw(&q2[(size_t)(r / 2) * 4 + (r & 1) * 2]);
        const int b = q4[(size_t)(r / 4) * 4 + (r & 3)];
        const double a2 = (double)v2 / 256.0;
        const double a4 = ((double)b / 255.0 - 0.5) / uo;
        mn = std::min(mn, v2); mx = std::max(mx, v2);
        const double ad = std::fabs(a4 - a2);
        max_abs = std::max(max_abs, ad);
        const double den = std::fabs(a2) > 0.001 ? std::fabs(a2) : 0.001;
        max_rel = std::max(max_rel, ad / den);
    }
    vector<unsigned char> qf = mb_read(tf), ql = mb_read(tl), ql3 = mb_read(tl3);
    int fold_abs = 0, low_abs = 0, low3_abs = 0;
    for (int r = 0; r < n; ++r) {
        const int a = q16_raw(&q2[(size_t)(r / 2) * 4 + (r & 1) * 2]);
        const int b = q16_raw(&qf[(size_t)(r / 2) * 4 + (r & 1) * 2]);
        const int c = q16_raw(&ql[(size_t)(r / 2) * 4 + (r & 1) * 2]);
        const int d = q16_raw(&ql3[(size_t)(r / 2) * 4 + (r & 1) * 2]);
        fold_abs = std::max(fold_abs, std::abs(a - b));
        low_abs = std::max(low_abs, std::abs(a - c));
        low3_abs = std::max(low3_abs, std::abs(a - d));
    }
    printf("pairs: rows=%d q16 range [%d,%d], max_abs=%.6f act, max_rel=%.3f, R2/RF=%d, R2/RL=%d, R2/RL3=%d q16\n",
           n, mn, mx, max_abs, max_rel, fold_abs, low_abs, low3_abs);
    printf("fetch/16w: R2 4 weight + 2 activation (6), R4 4 weight + 1 activation (5)\n");
    return 0;
}
