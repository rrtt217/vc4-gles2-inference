#pragma once
// Helpers shared by the session*.cpp translation units; not part of the
// Session API.

#include "core/session.h"
#include "core/switches.h"
#include "frontend/sampling.h"   // argmax_token: the greedy fallback path
#include "jinja/json.h"   // the cache sidecar: JSON is built, never concatenated
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>

#include <string>
#include <vector>

// The FFN matrices one layer dispatch uses: the dense layer's, or one expert's.
// Pointers, so the CPU and GPU FFN paths below stay a single copy of the
// chunked/whole logic.
struct FfnMats {
    const Mat* w1 = nullptr; const Mat* w3 = nullptr; const Mat* w2 = nullptr;
    const Mat* w13 = nullptr;
    const Mat* w1a = nullptr; const Mat* w3a = nullptr; const Mat* w2a = nullptr;
    const Mat* w1b = nullptr; const Mat* w3b = nullptr; const Mat* w2b = nullptr;
    int width = 0;
};

inline FfnMats ffn_mats(const Model& m, int l, int expert){
    FfnMats f;
    if (expert >= 0) {
        const Model::MoeExpert& e = m.moe[l][expert];
        f.w1 = &e.w1; f.w3 = &e.w3; f.w2 = &e.w2;
        f.w1a = &e.w1a; f.w3a = &e.w3a; f.w2a = &e.w2a;
        f.w1b = &e.w1b; f.w3b = &e.w3b; f.w2b = &e.w2b;
        f.width = m.moe_hidden;
    } else {
        // A fused-W13 container (feng, stories15M, TinyChat15M) has no w1/w3
        // at all.  Taking the address of an empty vector's element left them
        // null, and the callers' `f.w1->rows` then dereferenced it; every
        // fused-W13 model crashed from 607cf77 (2026-11-11) until this guard.
        if (!m.w1.empty()) { f.w1 = &m.w1[l]; f.w3 = &m.w3[l]; }
        if (!m.w2.empty()) f.w2 = &m.w2[l];
        if (!m.w13.empty()) f.w13 = &m.w13[l];
        if (!m.w1a.empty()) {
            f.w1a = &m.w1a[l]; f.w3a = &m.w3a[l]; f.w2a = &m.w2a[l];
            f.w1b = &m.w1b[l]; f.w3b = &m.w3b[l]; f.w2b = &m.w2b[l];
        }
        f.width = m.hidden;
    }
    return f;
}

// Top-1 routing.  norm_topk_prob is enforced by the loader, so the selected
// expert's output is used with weight exactly 1.0 and the argmax of the router
// logits is the whole decision (softmax is monotone).
inline int pick_expert(const vector<float>& gate){
    int best = 0;
    for (size_t i = 1; i < gate.size(); ++i)
        if (gate[i] > gate[best]) best = (int)i;
    return best;
}

// ACT_CPU=f32 (was ACT_F32=1) keeps the CPU layer loop's activations in f32
// instead of storing them on the q16 grid.  The grid is 1/256, which is fine for a residual of
// order 1 and fatal for one of order 0.01: LFM2.5's embedding row peaks at
// 0.05, so quantising it left 2-3 significant bits per component and the whole
// model drifted (probe: xb 8.8% off after the first norm).  The GPU path is
// unaffected -- its textures are q16 by construction.
inline bool act_f32() {
    static const bool on = [] {
        const char* v = sw_enum("ACT_CPU");
        return v && !strcmp(v, "f32");
    }();
    return on;
}

// One texture row as floats in format f (defined in session.cpp, next to read_hidden()).
vector<float> decode_act_row(const vector<uint8_t>& b, int texels, XFormat f);

// PROFILE_CPU: one line a step with the split this measurement exists
// for -- how much of the wall went into issuing the draws (inside
// glDrawArrays) and how much into the family scopes around them.  The
// destructor runs on every return path, so no path is missed.
struct StepProf {
        GPU& g; Clock::time_point t0; long d0; unsigned long long n0, f0; int pos;
        unsigned long long s0[GPU::CPU_CATS], cd0[GPU::CPU_CATS], cf0[GPU::CPU_CATS],
                           cg0[GPU::CPU_CATS];
        long cc0[GPU::CPU_CATS], cl0[GPU::CPU_CATS], cfc0[GPU::CPU_CATS];
        unsigned long long g0[GPU::CPU_CATS][GPU::GL_CALLS];
        StepProf(GPU& gg, int p) : g(gg), t0(Clock::now()), d0(gg.draws()),
                n0(gg.cpu_draw_ns_), f0(gg.cpu_finish_ns_), pos(p) {
                for (int c = 0; c < GPU::CPU_CATS; ++c) {
                        s0[c] = gg.cpu_cat_scope_ns_[c];
                        cd0[c] = gg.cpu_cat_draw_ns_[c];
                        cc0[c] = gg.cpu_cat_draws_[c];
                        cl0[c] = gg.cpu_cat_calls_[c];
                        cf0[c] = gg.cpu_cat_finish_ns_[c];
                        cfc0[c] = gg.cpu_cat_finish_calls_[c];
                        cg0[c] = gg.cpu_cat_gl_ns_[c];
                        for (int k = 0; k < GPU::GL_CALLS; ++k) g0[c][k] = gg.gl_calls_[c][k];
                }
        }
        ~StepProf() {
                if (!g.cpu_prof()) return;
                const auto now = Clock::now();
                const double wall = elapsed_ms(t0, now);
                const long d = (long)g.draws() - d0;
                const unsigned long long n = g.cpu_draw_ns_ - n0;
                unsigned long long s = 0;
                for (int c = 0; c < GPU::CPU_CATS; ++c) s += g.cpu_cat_scope_ns_[c] - s0[c];
                const unsigned long long f = g.cpu_finish_ns_ - f0;
                if (!g.cpu_prof_warm_ && g.cpu_prof_steps_ < 2) {
                        // The first steps pay the lazy shader compiles;
                        // their own lines, never averaged in.
                        cerr << "PROFILE_CPU_COLD pos=" << pos
                             << " wall=" << wall << "ms submit=" << (double)s / 1e6
                             << "ms draw=" << (double)n / 1e6
                             << "ms finish=" << (double)f / 1e6 << "ms\n";
                        ++g.cpu_prof_steps_;
                        return;
                }
                for (int c = 0; c < GPU::CPU_CATS; ++c) {
                        g.cpu_step_scope_ns_[c] += g.cpu_cat_scope_ns_[c] - s0[c];
                        g.cpu_step_scope_calls_[c] += g.cpu_cat_calls_[c] - cl0[c];
                        g.cpu_step_cat_draw_ns_[c] += g.cpu_cat_draw_ns_[c] - cd0[c];
                        g.cpu_step_cat_draws_[c] += g.cpu_cat_draws_[c] - cc0[c];
                        for (int k = 0; k < GPU::GL_CALLS; ++k)
                                g.cpu_step_gl_calls_[c][k] += g.gl_calls_[c][k] - g0[c][k];
                }
                ++g.cpu_prof_steps_;
                g.cpu_step_wall_ns_ += (unsigned long long)(wall * 1e6);
                g.cpu_step_draw_ns_ += n;
                g.cpu_step_draws_ += d;
                g.cpu_step_finish_ns_ += f;
                for (int c = 0; c < GPU::CPU_CATS; ++c) {
                        g.cpu_step_cat_finish_ns_[c] += g.cpu_cat_finish_ns_[c] - cf0[c];
                        g.cpu_step_cat_gl_ns_[c] += g.cpu_cat_gl_ns_[c] - cg0[c];
                        g.cpu_step_cat_finish_calls_[c] += g.cpu_cat_finish_calls_[c] - cfc0[c];
                }
                // The per-step counters are for the report; the calls
                // accumulator is per category over the whole run, so
                // the step table reads it from the cumulative one.
                const double submit = (double)s / 1e6;
                cerr << "PROFILE_CPU pos=" << pos
                     << " wall=" << wall << "ms"
                     << " draw=" << (double)n / 1e6 << "ms"
                     << " submit=" << submit << "ms"
                     << " outside=" << (wall - submit) << "ms"
                     << " (" << (wall > 0 ? 100.0 * (wall - submit) / wall : 0) << "%)"
                     << " draws=" << d
                     << " per_draw=" << (d ? (double)n / (double)d / 1e3 : 0.0) << "us"
                     << "\n";
        }
};
