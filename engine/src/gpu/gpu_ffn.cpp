// The FFN: split and fused SwiGLU, the 2-row packing, and the pair variants.
//
// Split out of gpu.cpp (2026-11-14, P2-1 of the 2026-11-13 audit).  The FFN is where
// the draw cap and the flush hooks earn their keep: `ffn_flush_wanted`/`ffn_sync`
// are the measurement hooks (14 sites, now two functions in gpu_state.cpp) and
// `kDrawCap` splits a 1216-wide chunk into strips.  The GLSL is in the
// shader TUs (shaders_q8.cpp / shaders_q4.cpp / shaders_block.cpp).

#include "gpu/gpu.h"
#include "gpu_internal.h"
#include "shaders/shaders.h"
#include "core/xformat.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

GLuint GPU::ffn_split_pair(const Mat& w1, const Mat& w3, GLuint x, int hidden, int hs){
        return ffn_pair_chunk(w1, w3, x, hidden, ffn_pair_a_, ffn_h_a_, hs);
    }

GLuint GPU::ffn_split_serial(const Mat& w1, const Mat& w3, GLuint x, int hidden, int hs){
        if (ffn_ab_.tex == 0 || ffn_ab_.w != hidden || ffn_ab_.h != 2) ffn_ab_ = make_target(hidden, 2);
        matvec_to_row(w1, x, ffn_ab_, 0);
        matvec_to_row(w3, x, ffn_ab_, 1);
        return swiglu_2row(ffn_ab_, hidden, hs);
    }

GLuint GPU::ffn_split(const Mat& w1, const Mat& w3, GLuint x, int hidden, int hs){
        // The old non-paired q8 path (q24 matvec_to_row + swiglu_2row) has been
        // observed to miscompute w1/w3 for hidden=1408; the paired q16 path is
        // correct and also faster.  FFN_PAIR=0 keeps the old path for A/B.
        static const bool pair_env = !(env_zero("FFN_PAIR"));
        if (pair_env && w1.type == WeightType::INT8 && w3.type == WeightType::INT8)
            return ffn_split_pair(w1, w3, x, hidden, hs);
        return ffn_split_serial(w1, w3, x, hidden, hs);
    }

GLuint GPU::ffn_fused_pair(const Mat& w13, GLuint x, int hidden, int hs){
        const int aw = x_texels(hidden, ffn_fmt_);
        if (ffn_pair_a_.tex == 0 || ffn_pair_a_.w != hidden) ffn_pair_a_ = make_target(hidden, 1);
        if (ffn_h_a_.tex == 0 || ffn_h_a_.w != aw) ffn_h_a_ = make_target(aw, 1);
        const bool wr = w13.has_row_scale();
        // Split the FFN family: pair_fused (the matvec strip can reach) and
        // the pointwise swiglu (it cannot).  The parent LAYER_PROFILE mark
        // already owns the monitor, so close its region, bracket each draw,
        // then re-arm the parent for its tail.  Off unless LAYER_PROFILE
        // and PERFCNT ask for it.
        static const bool subprof = env_set("LAYER_PROFILE") && pc_available();
        auto sub_pt = Clock::now();
        long sub_d0 = (long)draws();
        auto sub_begin = [&](const char*) {
            if (!subprof) return;
            sync();
            unsigned long long i, f, e, q;
            pc_stage_end(i, f, e, q);   // close the parent/previous region
            pc_stage_begin();
            sub_pt = Clock::now();
            sub_d0 = (long)draws();
        };
        auto sub_end = [&](const char* name) {
            if (!subprof) return;
            sync();
            const auto now = Clock::now();
            const double ms = elapsed_ms(sub_pt, now);
            unsigned long long i = 0, f = 0, e = 0, q = 0;
            const bool have = pc_stage_end(i, f, e, q);
            const double to = 1.0 / (pc_qpus() * (double)pc_mhz() * 1000.0);
            fprintf(stderr, "PROF_FFN %s wall=%.4f draws=%ld", name, ms,
                    (long)draws() - sub_d0);
            if (have) fprintf(stderr, " frag=%.4f exec=%.4f idle=%.4f quads=%llu",
                              (double)f * to, (double)e * to, (double)i * to, q);
            fprintf(stderr, "\n");
            pc_stage_begin();           // re-arm the parent for its tail
            sub_pt = now;
            sub_d0 = (long)draws();
        };
        sub_begin("pair_fused");
        GLuint p = x_q8_pair_fused(hidden, w13.cols, wr);
        bind_fbo(ffn_pair_a_.fbo);
        viewport(0, 0, hidden, 1);
        use_program(p);
        bind_tex(0, w13.tex);
        set_sampler(p, "W", 0);
        bind_tex(1, x);
        set_sampler(p, "X", 1);
        uniform1f(uloc(p, "ws"), w13.scale);
        if (wr) { bind_tex(2, w13.row_scale_tex); set_sampler(p, "WS", 2); }
        setup_attrib(p);
        draw_tri();
        sub_end("pair_fused");
        GLuint ps = x_swiglu_pair(hidden, hs);
        bind_fbo(ffn_h_a_.fbo);
        viewport(0, 0, aw, 1);
        use_program(ps);
        bind_tex(0, ffn_pair_a_.tex);
        set_sampler(ps, "A", 0);
        setup_attrib(ps);
        draw_tri();
        sub_end("swiglu_pair");
        if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
        else layer_finish("NF_FFN");
        ffn_sync();
        return ffn_h_a_.tex;
    }

GLuint GPU::ffn_fused_serial(const Mat& w13, GLuint x, int hidden, int hs){
        matvec_to(w13, x, ffn_a_);
        return swiglu_fused(ffn_a_, hidden, hs);
    }

GLuint GPU::ffn_fused(const Mat& w13, GLuint x, int hidden, int hs){
        // q8 W13 uses the paired q16 path: the old q24 path miscomputes
        // fused-W13 FFN.  q4/i16 keep the q24 path.
        if (wf_can(w13.type, WStage::FfnFusedW13))
            return ffn_fused_pair(w13, x, hidden, hs);
        return ffn_fused_serial(w13, x, hidden, hs);
    }

GLuint GPU::merged_row_scale_tex(const Mat& a, const Mat& b){
        const uint64_t key = ((uint64_t)a.row_scale_tex << 32) | (uint64_t)b.row_scale_tex;
        auto it = merged_ws_tex_.find(key);
        if (it != merged_ws_tex_.end()) return it->second;
        const int W = 4;
        const int npa = (a.rows + 1) / 2, npb = (b.rows + 1) / 2;
        const int np = npa + npb;
        vector<uint8_t> rs((size_t)np * W * 4, 0);
        auto pack = [&](const Mat& m, int base_np) {
                for (int r = 0; r < m.rows; ++r) {
                        long q = lrint((double)m.row_scale[(size_t)r] * 65536.0);
                        if (q < 0) q = 0;
                        if (q > 65535) q = 65535;
                        uint8_t* o = &rs[((size_t)(base_np + r / 2) * W) * 4];
                        if ((r & 1) == 0) { o[0] = (uint8_t)(q >> 8); o[1] = (uint8_t)q; }
                        else              { o[2] = (uint8_t)(q >> 8); o[3] = (uint8_t)q; }
                }
        };
        pack(a, 0);
        pack(b, npa);
        GLuint t = make_texture(W, np, rs.data());
        merged_ws_tex_.emplace(key, t);
        return t;
}

GLuint GPU::ffn_merged_swiglu(const Mat& w1a, const Mat& w3a, const Mat& w1b, const Mat& w3b,
                              GLuint x, int n1, int n2, int hs){
        CpuScope cs(this, CPU_FFN);   // PROFILE_CPU
        const int aw = x_texels(n1 + n2, ffn_fmt_);
        if (ffn_hm_.tex == 0 || ffn_hm_.w != aw) ffn_hm_ = make_target(aw, 1);
        const bool wr = w1a.has_row_scale() && w3a.has_row_scale() &&
                        w1b.has_row_scale() && w3b.has_row_scale();
        // Materialise any cached WS textures before bind_tex(0, ...): make_texture()
        // activates GL_TEXTURE0 and would overwrite unit 0 (W1A) on the first call.
        const GLuint ws1 = wr ? merged_row_scale_tex(w1a, w1b) : 0;
        const GLuint ws2 = wr ? merged_row_scale_tex(w3a, w3b) : 0;
        GLuint p = x_ffn_merged_swiglu(n1, n2, w1a.cols, hs, wr);
        bind_fbo(ffn_hm_.fbo);
        viewport(0, 0, aw, 1);
        use_program(p);
        bind_tex(0, w1a.tex); set_sampler(p, "W1A", 0);
        bind_tex(1, w3a.tex); set_sampler(p, "W2A", 1);
        bind_tex(2, w1b.tex); set_sampler(p, "W1B", 2);
        bind_tex(3, w3b.tex); set_sampler(p, "W2B", 3);
        bind_tex(4, x);       set_sampler(p, "X", 4);
        uniform1f(uloc(p, "ws1a"), w1a.scale);
        uniform1f(uloc(p, "ws2a"), w3a.scale);
        uniform1f(uloc(p, "ws1b"), w1b.scale);
        uniform1f(uloc(p, "ws2b"), w3b.scale);
        if (wr) {
                bind_tex(5, ws1); set_sampler(p, "WS1", 5);
                bind_tex(6, ws2); set_sampler(p, "WS2", 6);
        }
        setup_attrib(p);
        draw_tri();
        if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
        else layer_finish("NF_FFN");
        ffn_sync();
        return ffn_hm_.tex;
}

void GPU::matvec_add_merged(const Mat& w2a, const Mat& w2b, GLuint x, GLuint residual,
                            Target& out, XFormat xf){
        CpuScope cs(this, CPU_MATVEC);   // PROFILE_CPU
        const int rw = (w2a.rows + 1) / 2;
        if (out.tex == 0 || out.w != rw) out = make_target(rw, 1);
        const bool wr = w2a.has_row_scale() && w2b.has_row_scale();
        GLuint p = x_matvec_add_merged(w2a.rows, w2a.cols, xf, wr);
        bind_fbo(out.fbo);
        viewport(0, 0, rw, 1);
        use_program(p);
        bind_tex(0, w2a.tex); set_sampler(p, "WA", 0);
        bind_tex(1, w2b.tex); set_sampler(p, "WB", 1);
        bind_tex(2, x);       set_sampler(p, "X", 2);
        bind_tex(3, residual);set_sampler(p, "R", 3);
        uniform1f(uloc(p, "wsa"), w2a.scale);
        uniform1f(uloc(p, "wsb"), w2b.scale);
        if (wr) {
                bind_tex(4, w2a.row_scale_tex); set_sampler(p, "WSA", 4);
                bind_tex(5, w2b.row_scale_tex); set_sampler(p, "WSB", 5);
        }
        setup_attrib(p);
        draw_tri();
        if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
        else layer_finish("NF_MAT");
        ffn_sync();
}

void GPU::ffn_chunked_t3(const Mat& w1a, const Mat& w3a, const Mat& w1b, const Mat& w3b,
                         GLuint x, int n1, int n2, GLuint& ha, GLuint& hb, int hs){
        CpuScope cs(this, CPU_FFN);   // PROFILE_CPU
        ha = ffn_t3_pair_chunk(w1a, w3a, x, n1, ffn_ab_a_, ffn_h_a_, hs);
        hb = ffn_t3_pair_chunk(w1b, w3b, x, n2, ffn_ab_b_, ffn_h_b_, hs);
    }

void GPU::ffn_chunked_fused_i8(const Mat& w1a, const Mat& w3a, const Mat& w1b, const Mat& w3b,
                               GLuint x, int n1, int n2, GLuint& ha, GLuint& hb, int hs){
        CpuScope cs(this, CPU_FFN);   // PROFILE_CPU
        ha = ffn_pair_swiglu_chunk(w1a, w3a, x, n1, ffn_h_a_, hs);
        hb = ffn_pair_swiglu_chunk(w1b, w3b, x, n2, ffn_h_b_, hs);
    }

void GPU::ffn_chunked_fused_i4(const Mat& w1a, const Mat& w3a, const Mat& w1b, const Mat& w3b,
                               GLuint x, int n1, int n2, GLuint& ha, GLuint& hb, int hs){
        CpuScope cs(this, CPU_FFN);   // PROFILE_CPU
        ha = ffn_pair_i4_swiglu_chunk(w1a, w3a, x, n1, ffn_h_a_, hs);
        hb = ffn_pair_i4_swiglu_chunk(w1b, w3b, x, n2, ffn_h_b_, hs);
    }

void GPU::ffn_chunked_pair(const Mat& w1a, const Mat& w3a, const Mat& w1b, const Mat& w3b,
                           GLuint x, int n1, int n2, GLuint& ha, GLuint& hb, int hs){
        CpuScope cs(this, CPU_FFN);   // PROFILE_CPU
        ha = ffn_pair_chunk(w1a, w3a, x, n1, ffn_pair_a_, ffn_h_a_, hs);
        hb = ffn_pair_chunk(w1b, w3b, x, n2, ffn_pair_b_, ffn_h_b_, hs);
    }

void GPU::ffn_chunked_serial(const Mat& w1a, const Mat& w3a, const Mat& w1b, const Mat& w3b,
                             GLuint x, int n1, int n2, GLuint& ha, GLuint& hb, int hs){
        CpuScope cs(this, CPU_FFN);   // PROFILE_CPU
        if (ffn_ab_a_.tex == 0 || ffn_ab_a_.w != n1) ffn_ab_a_ = make_target(n1, 2);
        if (ffn_ab_b_.tex == 0 || ffn_ab_b_.w != n2) ffn_ab_b_ = make_target(n2, 2);
        matvec_to_row(w1a, x, ffn_ab_a_, 0);
        matvec_to_row(w3a, x, ffn_ab_a_, 1);
        ha = swiglu_2row(ffn_ab_a_, n1, ffn_h_a_, hs);
        matvec_to_row(w1b, x, ffn_ab_b_, 0);
        matvec_to_row(w3b, x, ffn_ab_b_, 1);
        hb = swiglu_2row(ffn_ab_b_, n2, ffn_h_b_, hs);
    }

void GPU::ffn_split_chunked(const Mat& w1a, const Mat& w3a, const Mat& w1b, const Mat& w3b,
                           GLuint x, int n1, int n2, GLuint& ha, GLuint& hb, int hs){
        static const bool pair_env = !(env_zero("FFN_PAIR"));
        // The paired shader assumes int8 weights; q4/i16 keep the old path.
        // It also assumes the *q16 pair* hidden layout: `matvec_i4_pair` and
        // `matvec_q8_pair` write (gate_r, up_r) as two q16 values in one texel,
        // and swiglu_pair reads that layout.  An f32 hidden is one value a
        // texel, so the pair path cannot express it -- f32 takes the
        // two-buffer path below (`swiglu_2row`, which has an f32 output).
        // Without this condition FFN_HID=f32 produced a garbage half-width
        // buffer and the model answered in one repeated token (2026-11-17).
        // The pair path's buffer is a q16 pair layout by construction; f32 and
        // bf16 both take the two-buffer path below (bf16 measured 60.93 against
        // 7148610 on pocket when it was let through, 2026-11-18).
        // A 2-bit gate has its own pair form: adjacent *rows of one matrix* per
        // texel rather than gate/up of one row, so it writes (gate, up) as two
        // rows of `ab` and swiglu_pair2row reads them.
        if (w1a.type == WeightType::T3 && w3a.type == WeightType::T3 &&
            ffn_fmt_ == XFormat::I16_2) {
                ffn_chunked_t3(w1a, w3a, w1b, w3b, x, n1, n2, ha, hb, hs);
                return;
        }
        const bool pair = pair_env && ffn_fmt_ == XFormat::I16_2 &&
                          w1a.type == w3a.type &&
                          wf_can(w1a.type, WStage::FfnPair);
        if (pair) {
            // Fused gate+swiglu: one draw per chunk instead of two.  q8 and q4
            // carry it; only an I16_2 hidden is wired to w2.
            // Default ON (measured -20 ms/token).  The fused kernel differs from the two
            // pass sequence in the last bits of the swiglu output (PPL 312.1366 vs
            // 311.1636, 0.3% - far inside the 254-token corpus noise, see WORKLOG), but
            // the greedy gates are byte-identical.  FFN_FUSE=0 restores the two-pass
            // path for A/B and for any future bit-exactness work.
            static const bool fuse_env = !(env_zero("FFN_FUSE"));
            if (fuse_env && ffn_fmt_ == XFormat::I16_2 && w1a.type == w3a.type &&
                wf_can(w1a.type, WStage::FfnFusedGate) &&
                (n1 & 1) == 0 && (n2 & 1) == 0) {
                // One fused kernel per format family: q8 and q4 write the pair
                // differently (packed bytes vs nibbles + the group plane), so
                // the adapter picks the text and the table only says it exists.
                switch (w1a.type) {
                    case WeightType::INT8:
                        ffn_chunked_fused_i8(w1a, w3a, w1b, w3b, x, n1, n2, ha, hb, hs);
                        break;
                    case WeightType::INT4:
                        ffn_chunked_fused_i4(w1a, w3a, w1b, w3b, x, n1, n2, ha, hb, hs);
                        break;
                    case WeightType::INT16:
                    case WeightType::INT6:
                    case WeightType::T3:
                        wf_no_kernel("ffn_fused_gate", w1a.type);
                }
                return;
            }

            ffn_chunked_pair(w1a, w3a, w1b, w3b, x, n1, n2, ha, hb, hs);
            return;
        }
        ffn_chunked_serial(w1a, w3a, w1b, w3b, x, n1, n2, ha, hb, hs);
    }

GLuint GPU::swiglu_2row(Target& src, int hidden, int hs){
        return swiglu_2row(src, hidden, ffn_h_, hs);
    }

GLuint GPU::swiglu_2row(Target& src, int hidden, Target& out, int hs){
        const int aw = x_texels(hidden, ffn_fmt_);
        if (out.tex == 0 || out.w != aw) out = make_target(aw, 1);
        GLuint p = x_swiglu_2row(hidden, hs);
        bind_fbo(out.fbo);
        viewport(0, 0, aw, 1);
        use_program(p);
        bind_tex(0, src.tex); set_sampler(p, "A", 0);
        setup_attrib(p);
        draw_tri();
        if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
        else layer_finish("NF_FFN");
        ffn_sync();
        return out.tex;
    }

GLuint GPU::swiglu_split(Target& a, Target& b){
        const int aw = x_texels(a.w, ffn_fmt_);
        if (ffn_h_.tex == 0 || ffn_h_.w != aw) ffn_h_ = make_target(aw, 1);
        GLuint p = x_swiglu(a.w, false);
        bind_fbo(ffn_h_.fbo);
        viewport(0, 0, ffn_h_.w, 1);
        use_program(p);
        bind_tex(0, a.tex); set_sampler(p, "A", 0);
        bind_tex(1, b.tex); set_sampler(p, "B", 1);
        setup_attrib(p);
        draw_tri();
        if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
        else layer_finish("NF_FFN");
        ffn_sync();
        return ffn_h_.tex;
    }

GLuint GPU::swiglu_fused(Target& src, int hidden, int hs){
        const int aw = x_texels(hidden, ffn_fmt_);
        if (ffn_h_.tex == 0 || ffn_h_.w != aw) ffn_h_ = make_target(aw, 1);
        GLuint p = x_swiglu(hidden, true, hs);
        bind_fbo(ffn_h_.fbo);
        viewport(0, 0, aw, 1);
        use_program(p);
        bind_tex(0, src.tex); set_sampler(p, "A", 0);
        setup_attrib(p);
        draw_tri();
        if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
        else layer_finish("NF_FFN");
        ffn_sync();
        return ffn_h_.tex;
    }

GLuint GPU::ffn_pair_swiglu_chunk(const Mat& w1, const Mat& w3, GLuint x, int rows, Target& out, int hs){
        CpuScope cs(this, CPU_FFN);   // PROFILE_CPU
        // Keep dense Q8 FFN in H=1: each fragment already reads 4 weight rows
        // (2 rows x W1/W2), so H=2 puts 16 row streams in one VC4 2x2 quad and
        // thrashes L1 TMU cache (measured +1.25 ms/L on Pi Zero).
        const int aw = x_texels(rows, ffn_fmt_);
        if (out.tex == 0 || out.w != aw || out.h != 1) out = make_target(aw, 1);
        const bool wr = w1.has_row_scale() && w3.has_row_scale();
        GLuint p = x_q8_pair_swiglu(rows, w1.cols, wr, hs, false);
        // The dense FFN on MiniMind is this pair_swiglu chunk, not the
        // pair_fused + pointwise-swiglu pair: SHADER_TIME shows xq8ps_1216_768,
        // and both FFN draws are chunks of it.  Bracket the chunk's setup+draw
        // so the family's stall can be attributed.  Off unless LAYER_PROFILE
        // and PERFCNT ask for it.
        static const bool subprof = env_set("LAYER_PROFILE") && pc_available();
        auto sub_pt = Clock::now();
        long sub_d0 = (long)draws();
        auto sub_begin = [&]() {
            if (!subprof) return;
            sync();
            unsigned long long i, f, e, q;
            pc_stage_end(i, f, e, q);   // close the parent/previous region
            pc_stage_begin();
            sub_pt = Clock::now();
            sub_d0 = (long)draws();
        };
        auto sub_end = [&]() {
            if (!subprof) return;
            sync();
            const auto now = Clock::now();
            const double ms = elapsed_ms(sub_pt, now);
            unsigned long long i = 0, f = 0, e = 0, q = 0;
            const bool have = pc_stage_end(i, f, e, q);
            const double to = 1.0 / (pc_qpus() * (double)pc_mhz() * 1000.0);
            fprintf(stderr, "PROF_FFN pair_swiglu wall=%.4f draws=%ld", ms,
                    (long)draws() - sub_d0);
            if (have) fprintf(stderr, " frag=%.4f exec=%.4f idle=%.4f quads=%llu",
                              (double)f * to, (double)e * to, (double)i * to, q);
            fprintf(stderr, "\n");
            pc_stage_begin();           // re-arm the parent for its tail
            sub_pt = now;
            sub_d0 = (long)draws();
        };
        sub_begin();
        bind_fbo(out.fbo);
        viewport(0, 0, aw, 1);
        use_program(p);
        bind_tex(0, w1.tex); set_sampler(p, "W1", 0);
        bind_tex(1, w3.tex); set_sampler(p, "W2", 1);
        bind_tex(2, x); set_sampler(p, "X", 2);
        uniform1f(uloc(p, "ws1"), w1.scale);
        uniform1f(uloc(p, "ws2"), w3.scale);
        if (wr) {
            bind_tex(3, w1.row_scale_tex); set_sampler(p, "WS1", 3);
            bind_tex(4, w3.row_scale_tex); set_sampler(p, "WS2", 4);
        }
        setup_attrib(p);
        draw_tri();
        sub_end();
        if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
        else layer_finish("NF_FFN");
        ffn_sync();
        return out.tex;
    }

// Paired gate matvec + swiglu for one FFN chunk.
GLuint GPU::ffn_pair_chunk(const Mat& w1, const Mat& w3, GLuint x, int hidden, Target& pair_buf, Target& out, int hs){
        const bool i4 = (w1.type == WeightType::INT4);
        // The two-pass q4 gate is the packed-nibble matvec_i4_pair, which reads
        // cols/8 RGBA8 texels; the default Q4_FMT=rgba4 view uploads cols/4
        // RGBA4 texels, so FFN_FUSE=0 on a 4-bit matrix used to answer with the
        // wrong layout: PPL 29854.5577 against 327.7156 on the packed view
        // (2026-12-03, MiniMind3 q4).  Refuse rather than answer with garbage;
        // FFN_FUSE=0 keeps its q8 arm, and the q4 two-pass path exists only
        // with Q4_FMT=0.  The fused 4x4 gate is the default and the only q4
        // gate kernel on the board.
        if (i4 && w1.fmt4) {
                fprintf(stderr, "FFN_FUSE=0 has no q4 gate kernel for the 4-bit "
                                "view (the packed matvec_i4_pair reads another "
                                "texture layout); set Q4_FMT=0 to A/B the q4 "
                                "two-pass path.  Refusing instead of answering "
                                "with the wrong layout.\n");
                abort();
        }
        if (pair_buf.tex == 0 || pair_buf.w != hidden) pair_buf = make_target(hidden, 1);
        const int aw = x_texels(hidden, ffn_fmt_);
        if (out.tex == 0 || out.w != aw) out = make_target(aw, 1);
        const bool wr = !i4 && w1.has_row_scale() && w3.has_row_scale();
        GLuint pp = i4 ? x_i4_pair(hidden, w1.cols) : x_q8_pair(hidden, w1.cols, wr);
        bind_fbo(pair_buf.fbo);
        viewport(0, 0, hidden, 1);
        use_program(pp);
        bind_tex(0, w1.tex);
        set_sampler(pp, "W1", 0);
        bind_tex(1, w3.tex);
        set_sampler(pp, "W2", 1);
        bind_tex(2, x);
        set_sampler(pp, "X", 2);
        if (i4) {
            bind_tex(3, w1.q4_param_tex);
            set_sampler(pp, "P1", 3);
            bind_tex(4, w3.q4_param_tex);
            set_sampler(pp, "P2", 4);
            uniform1f(uloc(pp, "ps1"), w1.q4_param_scale);
            uniform1f(uloc(pp, "ps2"), w3.q4_param_scale);
        } else {
            uniform1f(uloc(pp, "ws1"), w1.scale);
            uniform1f(uloc(pp, "ws2"), w3.scale);
            if (wr) {
                bind_tex(3, w1.row_scale_tex); set_sampler(pp, "WS1", 3);
                bind_tex(4, w3.row_scale_tex); set_sampler(pp, "WS2", 4);
            }
        }
        setup_attrib(pp);
        draw_tri();
        if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();

        GLuint ps = x_swiglu_pair(hidden, hs);
        bind_fbo(out.fbo);
        viewport(0, 0, aw, 1);
        use_program(ps);
        bind_tex(0, pair_buf.tex);
        set_sampler(ps, "A", 0);
        setup_attrib(ps);
        draw_tri();
        if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
        else layer_finish("NF_FFN");
        ffn_sync();
        return out.tex;
    }

// ---- the 2-bit FFN gate: two rows of one matrix a fragment, gate and up as the
// two rows of `ab`.  The pair kernel needs a viewport one texel row wide per
// output row pair, so it cannot go through draw() (which counts matrix rows).
void GPU::matvec_pair_to_row(const Mat& m, GLuint x, Target& out, int row){
        const int tw = (m.rows + 1) / 2;
        // NOTE: growing a target here REALLOCATES it -- a row already drawn
        // into the old texture is lost.  Callers drawing more than one row
        // must allocate the full height first (ffn_t3_pair_chunk does).
        if (out.tex == 0 || out.w != tw || out.h <= row) out = make_target(tw, row + 1);
        const bool wr = m.has_row_scale();
        GLuint p = x_t3_pair(m, wr);
        bind_fbo(out.fbo);
        use_program(p);
        bind_tex(0, m.tex); set_sampler(p, "W", 0);
        bind_tex(1, x);     set_sampler(p, "X", 1);
        // The pair kernel names its scale uniform "ws" and reads the row plane
        // through wsr2() like every other wrow kernel.
        uniform1f(uloc(p, "ws"), m.scale);
        if (wr) { bind_tex(3, m.row_scale_tex); set_sampler(p, "WS", 3); }
        setup_attrib(p);
        for (int x0 = 0; x0 < tw; x0 += kDrawCap) {
                const int w = min(kDrawCap, tw - x0);
                viewport(x0, row, w, 1);
                draw_tri();
        }
        layer_finish("NF_MAT");
}

GLuint GPU::swiglu_pair2row(Target& src, int hidden, Target& out, int hs){
        const int aw = x_texels(hidden, ffn_fmt_);
        if (out.tex == 0 || out.w != aw) out = make_target(aw, 1);
        GLuint p = x_prog("xswp2_" + to_string(hidden) + "_" + x_format_name(ffn_fmt_) +
                          (hs ? "_h" + to_string(hs) : ""),
                          ::swiglu_pair2row(hidden, ffn_fmt_, hs));
        bind_fbo(out.fbo);
        viewport(0, 0, aw, 1);
        use_program(p);
        bind_tex(0, src.tex); set_sampler(p, "A", 0);
        setup_attrib(p);
        draw_tri();
        if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
        else layer_finish("NF_FFN");
        ffn_sync();
        return out.tex;
}

GLuint GPU::ffn_t3_pair_swiglu_chunk(const Mat& w1, const Mat& w3, GLuint x, int hidden,
                                     Target& out, int hs){
        const bool h2 = res_h2_ && (hidden % 4) == 0 && (w1.rows % 4) == 0;
        const int aw = h2 ? ((hidden + 3) / 4) : x_texels(hidden, ffn_fmt_);
        const int ah = h2 ? 2 : 1;
        if (out.tex == 0 || out.w != aw || out.h != ah) out = make_target(aw, ah);
        const bool wr = w1.has_row_scale() && w3.has_row_scale();
        GLuint p = x_t3_pair_swiglu(w1, wr, hs, h2);
        bind_fbo(out.fbo);
        use_program(p);
        bind_tex(0, w1.tex); set_sampler(p, "W1", 0);
        bind_tex(1, w3.tex); set_sampler(p, "W2", 1);
        bind_tex(2, x);      set_sampler(p, "X", 2);
        uniform1f(uloc(p, "ws1"), w1.scale);
        uniform1f(uloc(p, "ws2"), w3.scale);
        if (wr) {
                bind_tex(3, w1.row_scale_tex); set_sampler(p, "WS1", 3);
                bind_tex(4, w3.row_scale_tex); set_sampler(p, "WS2", 4);
        }
        setup_attrib(p);
        const int strip = std::min(kDrawCap, aw);
        for (int x0 = 0; x0 < aw; x0 += strip) {
                const int w = std::min(strip, aw - x0);
                viewport(x0, 0, w, ah);
                draw_tri();
        }
        if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
        else layer_finish("NF_FFN");
        ffn_sync();
        return out.tex;
}

GLuint GPU::ffn_t3_pair_chunk(const Mat& w1, const Mat& w3, GLuint x, int hidden,
                              Target& ab, Target& out, int hs){
        static const bool fuse_env = !env_zero("T3_FUSE");
        if (fuse_env && ffn_fmt_ == XFormat::I16_2 && act_fmt_ == XFormat::I16_2 &&
            w1.type == WeightType::T3 && w3.type == WeightType::T3 &&
            w1.rows == w3.rows && w1.cols == w3.cols && (w1.rows & 1) == 0 &&
            w1.t3_tiles() == 1 && w3.t3_tiles() == 1 &&
            w1.has_row_scale() == w3.has_row_scale()) {
                return ffn_t3_pair_swiglu_chunk(w1, w3, x, hidden, out, hs);
        }
        // Both rows must land in ONE texture.  matvec_pair_to_row grows a
        // too-short target by REALLOCATION, which drops the row already drawn:
        // the first call allocated height 1, the second (row 1) reallocated to
        // height 2, and row 0 became whatever the driver put in the new memory.
        // The serial path survived on allocator reuse; a different allocation
        // history (the prefill group's staged targets) exposed it as a layer-0
        // FFN drift.  Allocate the full pair height up front.
        const int tw = (w1.rows + 1) / 2;
        if (ab.tex == 0 || ab.w != tw || ab.h < 2) ab = make_target(tw, 2);
        matvec_pair_to_row(w1, x, ab, 0);
        matvec_pair_to_row(w3, x, ab, 1);
        return swiglu_pair2row(ab, hidden, out, hs);
}

// The skip_env switches are process constants and layer_finish runs on every
// decode draw.  Cache by name without spelling getenv("NF_...") here: the
// switch inventory only knows the registry's names, and the dynamic getenv
// this replaces was invisible to it.
static bool env_flag_cached(const char* name) {
        if (!name) return false;
        static std::unordered_map<std::string, bool> cache;
        auto it = cache.find(name);
        if (it != cache.end()) return it->second;
        const bool v = getenv(name) != nullptr;
        cache.emplace(name, v);
        return v;
}

void GPU::layer_finish(const char* skip_env){
        const bool prof = cpu_prof();
        const unsigned long long t0 = prof ? cpu_ns_now() : 0;
        struct Fin { GPU* g; bool on; unsigned long long t; ~Fin() {
            if (!on) return;
            const unsigned long long d = cpu_ns_now() - t;
            g->cpu_finish_ns_ += d; ++g->cpu_finish_calls_;
            g->cpu_cat_finish_ns_[g->cpu_cat_] += d; ++g->cpu_cat_finish_calls_[g->cpu_cat_];
        } } fin{this, prof, t0};
        bool skip = skip_env && env_flag_cached(skip_env);
        if (skip_env && layer_fast_finish_) {
            static const bool safe_finish = getenv("LAYER_SAFE_FINISH") != nullptr;
            if (!safe_finish) {
                string s(skip_env);
                if (s == "NF_RMS" || s == "NF_MAT" || s == "NF_ATT" || s == "NF_LN") skip = true;
            }
        }
        if (skip) return;
        if (needs_finish()) { glFlush(); glFinish(); }
    }

void GPU::ffn_flush() {
        if (!cpu_prof()) { glFlush(); return; }
        const unsigned long long t0 = cpu_ns_now();
        glFlush();
        const unsigned long long d = cpu_ns_now() - t0;
        cpu_finish_ns_ += d; ++cpu_finish_calls_;
        cpu_cat_finish_ns_[cpu_cat_] += d; ++cpu_cat_finish_calls_[cpu_cat_];
    }

GLuint GPU::ffn_pair_i4_swiglu_chunk(const Mat& w1, const Mat& w3, GLuint x, int rows, Target& out, int hs){
        // Keep dense Q4 FFN in H=1: 16 weight-row streams per VC4 2x2 quad in
        // H=2 regresses TMU stall (+0.25 ms/L on Pi Zero) despite lower exec.
        const int aw = x_texels(rows, ffn_fmt_);
        if (out.tex == 0 || out.w != aw || out.h != 1) out = make_target(aw, 1);
        GLuint p = x_i4_pair_swiglu(rows, w1.cols, hs, w1.fmt4, false);
        bind_fbo(out.fbo);
        viewport(0, 0, aw, 1);
        use_program(p);
        bind_tex(0, w1.tex); set_sampler(p, "W1", 0);
        bind_tex(1, w3.tex); set_sampler(p, "W2", 1);
        bind_tex(2, x); set_sampler(p, "X", 2);
        bind_tex(3, w1.q4_param_tex); set_sampler(p, "P1", 3);
        bind_tex(4, w3.q4_param_tex); set_sampler(p, "P2", 4);
        uniform1f(uloc(p, "ps1"), w1.q4_param_scale);
        uniform1f(uloc(p, "ps2"), w3.q4_param_scale);
        setup_attrib(p);
        draw_tri();
        if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
        else layer_finish("NF_FFN");
        ffn_sync();
        return out.tex;
}

void GPU::matvec_pair_to_2d(const Mat& m, GLuint x, int H, int n, Target& out, int row0){
        const int tw = (m.rows + 1) / 2;
        if (out.tex == 0 || out.w != tw || out.h != H) out = make_target(tw, H);
        const bool wr = m.has_row_scale();
        GLuint p = x_t3_pair_2d(m, wr);
        bind_fbo(out.fbo);
        use_program(p);
        bind_tex(0, m.tex); set_sampler(p, "W", 0);
        bind_tex(1, x);     set_sampler(p, "X", 1);
        uniform1f(uloc(p, "ws"), m.scale);
        uniform1f(uloc(p, "xh"), (float)H);
        if (wr) { bind_tex(3, m.row_scale_tex); set_sampler(p, "WS", 3); }
        setup_attrib(p);
        const int strip = std::min(kDrawCap, tw);
        for (int x0 = 0; x0 < tw; x0 += strip) {
                const int w = std::min(strip, tw - x0);
                viewport(x0, row0, w, n);
                draw_tri();
        }
        layer_finish("NF_MAT");
}

GLuint GPU::swiglu_pair2row_2d(Target& a, Target& b, int hidden, int H, int n, Target& out,
                               int hs, int row0){
        const int aw = x_texels(hidden, ffn_fmt_);
        if (out.tex == 0 || out.w != aw || out.h != H) out = make_target(aw, H);
        GLuint p = x_swiglu_pair2row_2d(hidden, hs);
        bind_fbo(out.fbo);
        use_program(p);
        bind_tex(0, a.tex); set_sampler(p, "A", 0);
        bind_tex(1, b.tex); set_sampler(p, "B", 1);
        uniform1f(uloc(p, "xh"), (float)H);
        setup_attrib(p);
        const int strip = std::min(kDrawCap, aw);
        for (int x0 = 0; x0 < aw; x0 += strip) {
                const int w = std::min(strip, aw - x0);
                viewport(x0, row0, w, n);
                draw_tri();
        }
        if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
        else layer_finish("NF_FFN");
        ffn_sync();
        return out.tex;
}

GLuint GPU::ffn_t3_pair_chunk_2d(const Mat& w1, const Mat& w3, GLuint x, int hidden,
                                 int H, int n, Target& out, int hs, int row0){
        static const bool fuse_env = !env_zero("T3_FUSE");
        if (fuse_env && ffn_fmt_ == XFormat::I16_2 && act_fmt_ == XFormat::I16_2 &&
            w1.type == WeightType::T3 && w3.type == WeightType::T3 &&
            w1.rows == w3.rows && w1.cols == w3.cols && (w1.rows & 1) == 0 &&
            w1.t3_tiles() == 1 && w3.t3_tiles() == 1 &&
            w1.has_row_scale() == w3.has_row_scale()) {
                const int aw = x_texels(hidden, ffn_fmt_);
                if (out.tex == 0 || out.w != aw || out.h != H) out = make_target(aw, H);
                const bool wr = w1.has_row_scale() && w3.has_row_scale();
                GLuint p = x_t3_pair_swiglu_2d(w1, wr, hs);
                bind_fbo(out.fbo);
                use_program(p);
                bind_tex(0, w1.tex); set_sampler(p, "W1", 0);
                bind_tex(1, w3.tex); set_sampler(p, "W2", 1);
                bind_tex(2, x);      set_sampler(p, "X", 2);
                uniform1f(uloc(p, "ws1"), w1.scale);
                uniform1f(uloc(p, "ws2"), w3.scale);
                uniform1f(uloc(p, "xh"), (float)H);
                if (wr) {
                        bind_tex(3, w1.row_scale_tex); set_sampler(p, "WS1", 3);
                        bind_tex(4, w3.row_scale_tex); set_sampler(p, "WS2", 4);
                }
                setup_attrib(p);
                const int strip = std::min(kDrawCap, aw);
                for (int x0 = 0; x0 < aw; x0 += strip) {
                        const int w = std::min(strip, aw - x0);
                        viewport(x0, row0, w, n);
                        draw_tri();
                }
                if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
                else layer_finish("NF_FFN");
                ffn_sync();
                return out.tex;
        }
        matvec_pair_to_2d(w1, x, H, n, p2d_t3_a_, row0);
        matvec_pair_to_2d(w3, x, H, n, p2d_t3_b_, row0);
        return swiglu_pair2row_2d(p2d_t3_a_, p2d_t3_b_, hidden, H, n, out, hs, row0);
}

GLuint GPU::ffn_pair_swiglu_chunk_2d(const Mat& w1, const Mat& w3, GLuint x, int rows,
                                     int H, int n, Target& out, int hs, int row0){
        if (ffn_fmt_ != XFormat::I16_2 || w1.type != w3.type) {
                fprintf(stderr, "ffn_pair_swiglu_chunk_2d: unsupported config\n");
                abort();
        }
        if (w1.type == WeightType::T3)
                return ffn_t3_pair_chunk_2d(w1, w3, x, rows, H, n, out, hs, row0);
        if (w1.type != WeightType::INT8 && !(w1.type == WeightType::INT4 && w1.fmt4 && w3.fmt4)) {
                fprintf(stderr, "ffn_pair_swiglu_chunk_2d: unsupported config\n");
                abort();
        }
        const int aw = x_texels(rows, ffn_fmt_);
        if (out.tex == 0 || out.w != aw || out.h != H) out = make_target(aw, H);
        const bool i4 = (w1.type == WeightType::INT4);
        const bool wr = !i4 && w1.has_row_scale() && w3.has_row_scale();
        GLuint p = i4 ? x_i4_pair_swiglu_2d(rows, w1.cols, hs, w1.fmt4)
                      : x_q8_pair_swiglu_2d(rows, w1.cols, wr, hs);
        bind_fbo(out.fbo);
        use_program(p);
        bind_tex(0, w1.tex); set_sampler(p, "W1", 0);
        bind_tex(1, w3.tex); set_sampler(p, "W2", 1);
        bind_tex(2, x);      set_sampler(p, "X", 2);
        if (i4) {
                bind_tex(3, w1.q4_param_tex); set_sampler(p, "P1", 3);
                bind_tex(4, w3.q4_param_tex); set_sampler(p, "P2", 4);
                uniform1f(uloc(p, "ps1"), w1.q4_param_scale);
                uniform1f(uloc(p, "ps2"), w3.q4_param_scale);
        } else {
                uniform1f(uloc(p, "ws1"), w1.scale);
                uniform1f(uloc(p, "ws2"), w3.scale);
                if (wr) {
                        bind_tex(3, w1.row_scale_tex); set_sampler(p, "WS1", 3);
                        bind_tex(4, w3.row_scale_tex); set_sampler(p, "WS2", 4);
                }
        }
        uniform1f(uloc(p, "xh"), (float)H);
        setup_attrib(p);
        // `row0`: the draw starts at the batch rows the caller owns.  A MoE
        // expert's FFN runs on the rows its bucket holds (contiguous after the
        // router's permutation), so the viewport carries the offset and the
        // shader's own row coordinate -- gl_FragCoord.y, normalized by `xh` --
        // addresses the same row of the reordered input.
        const int strip = std::min(kDrawCap, aw);
        for (int x0 = 0; x0 < aw; x0 += strip) {
                const int w = std::min(strip, aw - x0);
                viewport(x0, row0, w, n);
                draw_tri();
        }
        if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
        else layer_finish("NF_FFN");
        ffn_sync();
        return out.tex;
}

void GPU::ffn_split_chunked_2d(const Mat& w1a, const Mat& w3a, const Mat& w1b, const Mat& w3b,
                               GLuint x, int n1, int n2, int H, int n, GLuint& ha, GLuint& hb,
                               int hs, int row0){
        CpuScope cs(this, CPU_FFN);
        ha = ffn_pair_swiglu_chunk_2d(w1a, w3a, x, n1, H, n, p2d_ffn_a_, hs, row0);
        hb = ffn_pair_swiglu_chunk_2d(w1b, w3b, x, n2, H, n, p2d_ffn_b_, hs, row0);
}

GLuint GPU::ffn_split_2d(const Mat& w1, const Mat& w3, GLuint x, int hidden, int H, int n,
                         int hs, int row0){
        CpuScope cs(this, CPU_FFN);
        return ffn_pair_swiglu_chunk_2d(w1, w3, x, hidden, H, n, p2d_ffn_a_, hs, row0);
}
