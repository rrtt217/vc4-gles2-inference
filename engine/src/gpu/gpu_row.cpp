// The row-pass drivers: one fullscreen draw over one row.
//
// LayerNorm, a bias add and the non-gated FFN's swish.  They were introduced
// with the encoder-decoder container, but none of them knows what a transformer
// is: bias_add_wide is already called by the decoder-only qkv path
// (gpu_attn.cpp), and a decoder-only post-norm model would call the same
// passes.  The shader text is in shaders_block.cpp; the block's layer order is
// Session's.
#include "gpu/gpu.h"
#include "gpu_internal.h"
#include "core/switches.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using std::string;
using std::to_string;

GLuint GPU::ln_q16(GLuint x, GLuint w, GLuint b, Target& out, float eps,
                   const char* kind, int layer, int site_no, int pos,
                   Target* batch, int batch_row){
        CpuScope cs(this, CPU_RMS);   // PROFILE_CPU
        const int dim = att_dim_;
        const int ow = x_texels(dim, act_fmt_);
        if (out.tex == 0 || out.w != ow) out = make_target(ow, 1);
        const bool fused = (x_per_texel(act_fmt_) == 2);
        if (fused) {
                if (ln_partial_.tex == 0 || ln_partial_.w != 32)
                        ln_partial_ = make_target(32, 1);
                {
                        uint64_t k = key64(0x51000006ull, (uint64_t)(uint32_t)dim);
                        k = key64(k, (uint64_t)(uint32_t)res_fmt_);
                        GLuint ps = x_prog_cached(k,
                            [&]{ return "lnsp16_" + to_string(dim) + "_" + x_format_name(res_fmt_); },
                            [&]{ return ln_stats_split16(dim, res_fmt_); });
                        bind_fbo(ln_partial_.fbo);
                        viewport(0, 0, 32, 1);
                        use_program(ps);
                        bind_tex(0, x); set_sampler(ps, "X", 0);
                        setup_attrib(ps);
                        draw_tri();
                }
                layer_finish("NF_LN");
                if (getenv("ENCDEC_DUMP")) {
                        sync();
                        const vector<uint8_t> buf = read_bytes(ln_partial_, 32, 1);
                        double sx = 0.0, sxx = 0.0;
                        for (int p = 0; p < 16; ++p) {
                                sx += x_unpack(buf.data(), p, XFormat::F32);
                                sxx += x_unpack(buf.data(), p + 16, XFormat::F32);
                        }
                        const double mu = sx / (double)dim;
                        const double sd = sqrt(std::max(sxx / (double)dim - mu * mu, 0.0) + (double)eps);
                        fprintf(stderr, "LNS %s%d ln%d p%d mean %.3f sd %.3f\n",
                                kind ? kind : "?", layer, site_no, pos, mu, sd);
                }
                uint64_t kn = key64(0x51000007ull, (uint64_t)(uint32_t)dim);
                kn = key64(kn, (uint64_t)(uint32_t)res_fmt_);
                kn = key64(kn, (uint64_t)(uint32_t)act_fmt_);
                GLuint pn = x_prog_cached(kn,
                    [&]{ return "lnaf_" + to_string(dim) + "_" + to_string((int)res_fmt_) +
                                "_" + to_string((int)act_fmt_); },
                    [&]{ return ln_apply_q16_fused(dim, res_fmt_, act_fmt_); });
                if (batch) {
                        bind_fbo(batch->fbo);
                        viewport(0, batch_row, ow, 1);
                } else {
                        bind_fbo(out.fbo);
                        viewport(0, 0, ow, 1);
                }
                use_program(pn);
                bind_tex(0, x); set_sampler(pn, "X", 0);
                bind_tex(1, ln_partial_.tex); set_sampler(pn, "S", 1);
                bind_tex(2, w); set_sampler(pn, "W", 2);
                bind_tex(3, b); set_sampler(pn, "B", 3);
                uniform1f(uloc(pn, "eps"), eps);
                setup_attrib(pn);
                draw_tri();
                return batch ? batch->tex : out.tex;
        }
        // S is two rows: (mean*2^-k, sd*2^-k) and k.  The statistics are a
        // split scan (64 lanes: sum(x), sum(x^2)) and a reduce, not one serial
        // fragment: the pair is scale-free, so a residual far from O(1) no
        // longer loses the whole row to a fixed 1/256 step.
        if (ln_stat_.tex == 0 || ln_stat_.w != 1 || ln_stat_.h != 2)
                ln_stat_ = make_target(1, 2);
        if (ln_partial_.tex == 0 || ln_partial_.w != 64)
                ln_partial_ = make_target(64, 1);
        {
                GLuint ps = x_prog("lnsp_" + to_string(dim) + "_" + x_format_name(res_fmt_),
                                   ln_stats_split(dim, res_fmt_));
                bind_fbo(ln_partial_.fbo);
                viewport(0, 0, 64, 1);
                use_program(ps);
                bind_tex(0, x); set_sampler(ps, "X", 0);
                setup_attrib(ps);
                draw_tri();
        }
        layer_finish("NF_LN");
        {
                GLuint pr = x_prog("lnrd_" + to_string(dim), ln_stats_reduce(dim));
                bind_fbo(ln_stat_.fbo);
                viewport(0, 0, 1, 2);
                use_program(pr);
                bind_tex(0, ln_partial_.tex); set_sampler(pr, "S", 0);
                uniform1f(uloc(pr, "eps"), eps);
                setup_attrib(pr);
                draw_tri();
        }
        layer_finish("NF_LN");
        if (getenv("ENCDEC_DUMP")) {
                sync();
                const vector<uint8_t> b = read_bytes(ln_stat_, 1, 2);
                const float mean = x_unpack(b.data(), 0, XFormat::F32);
                const float inv = x_unpack(b.data(), 1, XFormat::F32);
                // The label is the reference's site name (`enc0 ln1 p3`), so a
                // line can be diffed against its own site and position: this
                // line's stat is the *row*, and a max over all rows is a
                // different quantity.
                fprintf(stderr, "LNS %s%d ln%d p%d mean %.3f sd %.3f\n",
                        kind ? kind : "?", layer, site_no, pos,
                        (double)mean, inv > 0.0f ? 1.0 / (double)inv : 0.0);
        }
        if (getenv("ENCDEC_DUMP")) {
                static bool once = false;
                if (!once) { once = true;
                        cerr << "ENCDEC ln formats dim=" << dim
                             << " res=" << x_format_name(res_fmt_)
                             << " texels=" << x_texels(dim, res_fmt_)
                             << " act=" << x_format_name(act_fmt_) << "\n"; }
        }
        GLuint pn = x_prog("lna_" + to_string(dim) + "_" + to_string((int)res_fmt_) +
                           "_" + to_string((int)act_fmt_),
                           ln_apply_q16(dim, res_fmt_, act_fmt_));
        // A batch target keeps the row in row `batch_row` and leaves `out`
        // alone; the arithmetic is the apply's, only the render target's y
        // moves (the v5 encoder's cross-KV projection reads row b).
        if (batch) {
                bind_fbo(batch->fbo);
                viewport(0, batch_row, ow, 1);
        } else {
                bind_fbo(out.fbo);
                viewport(0, 0, ow, 1);
        }
        use_program(pn);
        bind_tex(0, x); set_sampler(pn, "X", 0);
        bind_tex(1, ln_stat_.tex); set_sampler(pn, "S", 1);
        bind_tex(2, w); set_sampler(pn, "W", 2);
        bind_tex(3, b); set_sampler(pn, "B", 3);
        setup_attrib(pn);
        draw_tri();
        return batch ? batch->tex : out.tex;
}


GLuint GPU::bias_add(GLuint x, GLuint b, Target& out){
        return bias_add_wide(x, b, out, att_dim_);
}

GLuint GPU::bias_add_wide(GLuint x, GLuint b, Target& out, int dim){
        return bias_add_f(x, b, out, dim, res_fmt_, res_fmt_);
}

GLuint GPU::bias_add_f(GLuint x, GLuint b, Target& out, int dim, XFormat xf, XFormat f){
        CpuScope cs(this, CPU_MATVEC);   // PROFILE_CPU
        const int tw = x_texels(dim, f);
        if (out.tex == 0 || out.w != tw) out = make_target(tw, 1);
        GLuint p = x_prog("badd_" + to_string(dim) + "_" + to_string((int)xf) + "_" +
                              to_string((int)f),
                          bias_add_q16(dim, xf, f));
        bind_fbo(out.fbo);
        viewport(0, 0, tw, 1);
        use_program(p);
        bind_tex(0, x); set_sampler(p, "X", 0);
        bind_tex(1, b); set_sampler(p, "B", 1);
        setup_attrib(p);
        draw_tri();
        ffn_sync();
        return out.tex;
}

void GPU::alloc_ln_batch(){
        const int w = x_texels(att_dim_, res_fmt_);
        if (ln_r1_.tex && ln_r1_.w == w && ln_r1_.h == att_seq_ &&
            ln_r2_.tex && ln_part_b_.tex && ln_stat_b_.tex)
                return;
        ln_r1_ = make_target(w, att_seq_);
        ln_r2_ = make_target(w, att_seq_);
        ln_part_b_ = make_target(64, att_seq_);
        ln_stat_b_ = make_target(2, att_seq_);
}

void GPU::ln_stats_batch(GLuint xbatch, int n){
        CpuScope cs(this, CPU_RMS);   // PROFILE_CPU
        if (n <= 0) return;
        alloc_ln_batch();
        GLuint ps = x_prog("lnspr_" + to_string(att_dim_) + "_" + x_format_name(res_fmt_) +
                               "_" + to_string(att_seq_),
                           ln_stats_split_row(att_dim_, res_fmt_, att_seq_));
        bind_fbo(ln_part_b_.fbo);
        viewport(0, 0, 64, n);
        use_program(ps);
        bind_tex(0, xbatch); set_sampler(ps, "X", 0);
        setup_attrib(ps);
        draw_tri();
        layer_finish("NF_LN");
        GLuint pr = x_prog("lnrdr_" + to_string(att_dim_) + "_" + to_string(att_seq_),
                           ln_stats_reduce_row(att_dim_, att_seq_));
        bind_fbo(ln_stat_b_.fbo);
        viewport(0, 0, 2, n);
        use_program(pr);
        bind_tex(0, ln_part_b_.tex); set_sampler(pr, "S", 0);
        uniform1f(uloc(pr, "eps"), rms_eps_);
        setup_attrib(pr);
        draw_tri();
        layer_finish("NF_LN");
}

GLuint GPU::ln_apply_row(GLuint xbatch, int row, GLuint w, GLuint b, Target& out,
                         float eps, int out_row){
        CpuScope cs(this, CPU_RMS);   // PROFILE_CPU
        (void)eps;
        const int ow = x_texels(att_dim_, act_fmt_);
        if (out.tex == 0 || out.w != ow) out = make_target(ow, 1);
        GLuint p = x_prog("lnar_" + to_string(att_dim_) + "_" + x_format_name(res_fmt_) +
                              "_" + x_format_name(act_fmt_) + "_" + to_string(att_seq_),
                          ln_apply_q16_row(att_dim_, res_fmt_, act_fmt_, att_seq_));
        bind_fbo(out.fbo);
        viewport(0, out_row, ow, 1);
        use_program(p);
        bind_tex(0, xbatch); set_sampler(p, "X", 0);
        bind_tex(1, ln_stat_b_.tex); set_sampler(p, "S", 1);
        bind_tex(2, w); set_sampler(p, "W", 2);
        bind_tex(3, b); set_sampler(p, "B", 3);
        uniform1f(uloc(p, "xr"), ((float)row + 0.5f) / (float)att_seq_);
        setup_attrib(p);
        draw_tri();
        return out.tex;
}

GLuint GPU::ln_apply_2d(GLuint xbatch, GLuint w, GLuint b, Target& out, int n){
        CpuScope cs(this, CPU_RMS);   // PROFILE_CPU
        const int ow = x_texels(att_dim_, act_fmt_);
        if (out.tex == 0 || out.w != ow || out.h != att_seq_)
                out = make_target(ow, att_seq_);
        GLuint p = x_prog("lna2d_" + to_string(att_dim_) + "_" + x_format_name(res_fmt_) +
                              "_" + x_format_name(act_fmt_) + "_" + to_string(att_seq_),
                          ln_apply_q16_2d(att_dim_, res_fmt_, act_fmt_, att_seq_));
        bind_fbo(out.fbo);
        viewport(0, 0, ow, n);
        use_program(p);
        bind_tex(0, xbatch); set_sampler(p, "X", 0);
        bind_tex(1, ln_stat_b_.tex); set_sampler(p, "S", 1);
        bind_tex(2, w); set_sampler(p, "W", 2);
        bind_tex(3, b); set_sampler(p, "B", 3);
        setup_attrib(p);
        draw_tri();
        return out.tex;
}

GLuint GPU::bias_add_f_row(GLuint x, GLuint b, Target& out, int dim, XFormat xf,
                           XFormat f, int row){
        CpuScope cs(this, CPU_MATVEC);   // PROFILE_CPU
        const int tw = x_texels(dim, f);
        GLuint p = x_prog("baddb_" + to_string(dim) + "_" + to_string((int)xf) + "_" +
                              to_string((int)f),
                          bias_add_q16_batch(dim, xf, f, out.h));
        bind_fbo(out.fbo);
        viewport(0, row, tw, 1);
        use_program(p);
        bind_tex(0, x); set_sampler(p, "X", 0);
        bind_tex(1, b); set_sampler(p, "B", 1);
        setup_attrib(p);
        draw_tri();
        return out.tex;
}

// swish(x + b): one draw where the two passes it replaces took three (the
// 2048-wide bias add splits into strips), and one texture round trip fewer.
GLuint GPU::act_swish_biased(GLuint x, GLuint b, Target& out, int dim, XFormat xf, XFormat f){
        CpuScope cs(this, CPU_FFN);   // PROFILE_CPU
        const int tw = x_texels(dim, f);
        if (out.tex == 0 || out.w != tw) out = make_target(tw, 1);
        GLuint p = x_prog("swishb_" + to_string(dim) + "_" + to_string((int)xf) + "_" +
                              to_string((int)f),
                          ::act_swish_biased(dim, xf, f));
        bind_fbo(out.fbo);
        viewport(0, 0, tw, 1);
        use_program(p);
        bind_tex(0, x); set_sampler(p, "X", 0);
        bind_tex(1, b); set_sampler(p, "B", 1);
        setup_attrib(p);
        draw_tri();
        return out.tex;
}

GLuint GPU::matvec_swish_bias(const Mat& m, GLuint x, GLuint bias, Target& out){
        if (m.type == WeightType::INT8 && act_fmt_ == XFormat::I16_2 && bias != 0 &&
            (m.cols % 4) == 0 && m.rows >= 2) {
                CpuScope cs(this, CPU_FFN);   // PROFILE_CPU
                const int pairs = (m.rows + 1) / 2;
                if (out.tex == 0 || out.w != pairs || out.h != 1)
                        out = make_target(pairs, 1);
                const bool wr = wf(m.type).wrow && m.has_row_scale();
                GLuint p = x_q8_pair_swish_bias(m.rows, m.cols, wr, false);
                bind_fbo(out.fbo);
                use_program(p);
                bind_tex(0, m.tex); set_sampler(p, "W", 0);
                bind_tex(1, x); set_sampler(p, "X", 1);
                bind_tex(2, bias); set_sampler(p, "B", 2);
                if (wr) { bind_tex(3, m.row_scale_tex); set_sampler(p, "WS", 3); }
                uniform1f(uloc(p, "ws"), m.scale);
                setup_attrib(p);
                const int strip = std::min(kDrawCap, pairs);
                for (int x0 = 0; x0 < pairs; x0 += strip) {
                        const int w = std::min(strip, pairs - x0);
                        viewport(x0, 0, w, 1);
                        draw_tri();
                }
                layer_finish("NF_MAT");
                return out.tex;
        }
        matvec_to(m, x, cd_d_);
        return act_swish_biased(cd_d_.tex, bias, out, m.rows, proj_fmt_, act_fmt_);
}

GLuint GPU::matvec_swish_bias_2d(const Mat& m, GLuint x, GLuint bias, Target& out,
                                 int H, int n, int row0){
        CpuScope cs(this, CPU_FFN);   // PROFILE_CPU
        const int pairs = (m.rows + 1) / 2;
        if (out.tex == 0 || out.w != pairs || out.h != H)
                out = make_target(pairs, H);
        const bool wr = wf(m.type).wrow && m.has_row_scale();
        GLuint p = x_q8_pair_swish_bias(m.rows, m.cols, wr, /*batched_y=*/true);
        bind_fbo(out.fbo);
        use_program(p);
        bind_tex(0, m.tex); set_sampler(p, "W", 0);
        bind_tex(1, x); set_sampler(p, "X", 1);
        bind_tex(2, bias); set_sampler(p, "B", 2);
        if (wr) { bind_tex(3, m.row_scale_tex); set_sampler(p, "WS", 3); }
        uniform1f(uloc(p, "ws"), m.scale);
        uniform1f(uloc(p, "xh"), (float)H);
        setup_attrib(p);
        const int strip = std::min(kDrawCap, pairs);
        for (int x0 = 0; x0 < pairs; x0 += strip) {
                const int w = std::min(strip, pairs - x0);
                viewport(x0, row0, w, n);
                draw_tri();
        }
        layer_finish("NF_MAT");
        return out.tex;
}


GLuint GPU::act_swish(GLuint x, Target& out, int dim, XFormat f){
        CpuScope cs(this, CPU_FFN);   // PROFILE_CPU
        const int tw = x_texels(dim, f);
        if (out.tex == 0 || out.w != tw) out = make_target(tw, 1);
        GLuint p = x_prog("swish_" + to_string(dim) + "_" + to_string((int)f),
                          ::act_swish(dim, f));
        bind_fbo(out.fbo);
        viewport(0, 0, tw, 1);
        use_program(p);
        bind_tex(0, x); set_sampler(p, "X", 0);
        setup_attrib(p);
        draw_tri();
        return out.tex;
}

// One half of the BiCrossGate gate: act(qk * x), stored into the activation
// stream.  `half` selects which `dim`-wide slice of the 2*dim matvec output is
// read, so the two halves are two draws of one program.
GLuint GPU::bicross_act(GLuint q, GLuint x, int dim, int act, int half, Target& out){
        CpuScope cs(this, CPU_FFN);   // PROFILE_CPU
        // The target is 2*dim wide: the shader stores half `hsel` at i and the
        // other at i+dim, so one texture holds concat(a,c) and the gate matvec
        // reads it as one 2*dim row.  Sizing it `dim` here wrote the second half
        // past the end of the viewport and the block's gate input was garbage
        // (PPL 23634 against the reference's 59).
        const int ow = x_texels(2 * dim, act_fmt_);
        if (out.tex == 0 || out.w != ow) out = make_target(ow, 1);
        GLuint p = x_prog("bicross_" + to_string(dim) + "_" + to_string(act) + "_" +
                              to_string((int)proj_fmt_) + "_" + to_string((int)act_fmt_),
                          ::bicross_act(dim, proj_fmt_, act_fmt_, act_fmt_, act));
        bind_fbo(out.fbo);
        viewport(0, 0, ow, 1);
        use_program(p);
        bind_tex(0, q); set_sampler(p, "A", 0);
        bind_tex(1, x); set_sampler(p, "X", 1);
        (void)half;   // one draw fills both halves; the argument keeps the call sites symmetric
        setup_attrib(p);
        draw_tri();
        // Every other FFN kernel ends with this: the next draw reads the target
        // as a texture, and without the sync the gate matvec could sample the
        // pre-draw contents (all zeros on a fresh target, which is what made the
        // block's output a pattern of 0 and 127).
        ffn_sync();
        return out.tex;
}

GLuint GPU::bicross_act_2d(GLuint q, GLuint x, int dim, int act, int H, int n_rows, Target& out){
        CpuScope cs(this, CPU_FFN);   // PROFILE_CPU
        const int ow = x_texels(2 * dim, act_fmt_);
        if (out.tex == 0 || out.w != ow || out.h != H) out = make_target(ow, H);
        GLuint p = x_prog("bicross2d_" + to_string(dim) + "_" + to_string(act) + "_" +
                              to_string((int)proj_fmt_) + "_" + to_string((int)act_fmt_),
                          ::bicross_act(dim, proj_fmt_, act_fmt_, act_fmt_, act, true));
        bind_fbo(out.fbo);
        use_program(p);
        bind_tex(0, q); set_sampler(p, "A", 0);
        bind_tex(1, x); set_sampler(p, "X", 1);
        uniform1f(uloc(p, "xh"), (float)H);
        setup_attrib(p);
        const int strip = std::min(kDrawCap, ow);
        for (int x0 = 0; x0 < ow; x0 += strip) {
                const int w = std::min(strip, ow - x0);
                viewport(x0, 0, w, n_rows);
                draw_tri();
        }
        ffn_sync();
        return out.tex;
}

// Two full-width streams multiplied.  The dense path had no such kernel: the
// swiglu family reads both operands from one texture, and the tree's two A*B
// kernels are the LFM2 conv block's and RWKV's.
GLuint GPU::mul2(GLuint a, XFormat af, GLuint b, XFormat bf, int dim, Target& out){
        CpuScope cs(this, CPU_FFN);   // PROFILE_CPU
        // The result is the *FFN hidden* stream, so it is the FFN_HID axis's
        // format, not the activation stream's.  It was `act_fmt_`, which is the
        // same value on the default plan and the wrong one the moment either
        // axis moves: ACT=bf16 wrote a bf16 hidden that the w2 matvec read as
        // q16, and FFN_HID=bf16 read an i16 hidden as bf16.  Both answered
        // garbage while the control model was fine.
        const int ow = x_texels(dim, ffn_fmt_);
        if (out.tex == 0 || out.w != ow) out = make_target(ow, 1);
        GLuint p = x_prog("mul2_" + to_string(dim) + "_" + to_string((int)af) + "_" +
                              to_string((int)bf) + "_" + to_string((int)ffn_fmt_),
                          ::mul2(dim, ffn_fmt_, af, bf));
        bind_fbo(out.fbo);
        viewport(0, 0, ow, 1);
        use_program(p);
        bind_tex(0, a); set_sampler(p, "A", 0);
        bind_tex(1, b); set_sampler(p, "B", 1);
        setup_attrib(p);
        draw_tri();
        return out.tex;
}

GLuint GPU::mul2_2d(GLuint a, XFormat af, GLuint b, XFormat bf, int dim, int H, int n_rows, Target& out){
        CpuScope cs(this, CPU_FFN);   // PROFILE_CPU
        const int ow = x_texels(dim, ffn_fmt_);
        if (out.tex == 0 || out.w != ow || out.h != H) out = make_target(ow, H);
        GLuint p = x_prog("mul2_2d_" + to_string(dim) + "_" + to_string((int)af) + "_" +
                              to_string((int)bf) + "_" + to_string((int)ffn_fmt_),
                          ::mul2(dim, ffn_fmt_, af, bf, true));
        bind_fbo(out.fbo);
        use_program(p);
        bind_tex(0, a); set_sampler(p, "A", 0);
        bind_tex(1, b); set_sampler(p, "B", 1);
        uniform1f(uloc(p, "xh"), (float)H);
        setup_attrib(p);
        const int strip = std::min(kDrawCap, ow);
        for (int x0 = 0; x0 < ow; x0 += strip) {
                const int w = std::min(strip, ow - x0);
                viewport(x0, 0, w, n_rows);
                draw_tri();
        }
        return out.tex;
}

GLuint GPU::ffn_mulgate(const Mat& up, GLuint x, GLuint gate, int n, Target& out, int H, int n_rows){
        // The result is the FFN hidden stream, so the target is sized in
        // ffn_fmt_, not act_fmt_ -- the same rule mul2 follows and the same one
        // that made ACT=bf16 answer garbage when it was act_fmt_.
        const int ow = x_texels(n, ffn_fmt_);
        if (out.tex == 0 || out.w != ow || out.h != H) out = make_target(ow, H);
        const bool batched_y = H > 1;
        const bool wr = up.type == WeightType::INT8 && up.has_row_scale();
        GLuint p = 0;
        switch (up.type) {
            case WeightType::INT8:
                p = x_q8_ffn_mulgate(n, up.cols, wr, batched_y);
                break;
            case WeightType::INT4:
                p = x_q4_ffn_mulgate(n, up.cols, up.fmt4, batched_y);
                break;
            case WeightType::INT16:
                p = x_i16_ffn_mulgate(n, up.cols, batched_y);
                break;
            case WeightType::INT6:
            case WeightType::T3:
                break;
        }
        if (!p) wf_no_kernel("ffn_mulgate", up.type);
        bind_fbo(out.fbo);
        use_program(p);
        bind_tex(0, up.tex); set_sampler(p, "W", 0);
        bind_tex(1, x); set_sampler(p, "X", 1);
        bind_tex(2, gate); set_sampler(p, "G", 2);
        if (up.type == WeightType::INT4) {
                bind_tex(3, up.q4_param_tex); set_sampler(p, "P", 3);
                uniform1f(uloc(p, "ps"), up.q4_param_scale);
        } else {
                uniform1f(uloc(p, "ws"), up.scale);
                if (wr) { bind_tex(3, up.row_scale_tex); set_sampler(p, "WS", 3); }
        }
        if (batched_y) uniform1f(uloc(p, "xh"), (float)H);
        setup_attrib(p);
        const int strip = std::min(kDrawCap, ow);
        for (int x0 = 0; x0 < ow; x0 += strip) {
                const int w = std::min(strip, ow - x0);
                viewport(x0, 0, w, n_rows);
                draw_tri();
        }
        // The same finish as ffn_pair_swiglu_chunk: this is a fused FFN producer
        // and the down matvec samples it next.
        if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
        else layer_finish("NF_FFN");
        ffn_sync();
        return out.tex;
}

GLuint GPU::rmsnorm(GLuint x, GLuint w, Target& out){
        CpuScope cs(this, CPU_RMS);   // PROFILE_CPU
        const int aw = x_texels(att_dim_, act_fmt_);
        if (out.tex == 0 || out.w != aw || out.h != 1) out = make_target(aw, 1);
        if (rms_stats_.tex == 0) rms_stats_ = make_target(1, 1);
        if (rms_partial_.tex == 0 || rms_partial_.w != RMS_PARTIALS)
            rms_partial_ = make_target(RMS_PARTIALS, 1);
        GLuint ps = x_rms_split();
        bind_fbo(rms_partial_.fbo);
        viewport(0, 0, RMS_PARTIALS, 1);
        use_program(ps);
        bind_tex(0, x);
        set_sampler(ps, "X", 0);
        setup_attrib(ps);
        draw_tri();
        // RMS_FUSED folds the 32-way reduce into every normalising fragment:
        // same summation order, so bit-identical, one draw less per rmsnorm.
        // VC4 defaults to the fused reduce (one draw less per rmsnorm, same
        // summation order so bit-identical); other backends keep the split pass,
        // where a 32-fetch fragment per output texel may cost more than a draw.
        // ACT8=1 (int8 activations) does not accept the fused form.
        const bool fused_reduce = rms_fused() && act_fmt_ != XFormat::I8_4;
        if (!fused_reduce) {
            GLuint pr = x_rms_reduce();
            bind_fbo(rms_stats_.fbo);
            viewport(0, 0, 1, 1);
            use_program(pr);
            bind_tex(0, rms_partial_.tex);
            set_sampler(pr, "S", 0);
            setup_attrib(pr);
            draw_tri();
        }
        layer_finish("NF_RMS");
        // RMS_DUMP=1: the two scalars every layer's normalisation divides by.
        // A cross-machine difference that is a *pure scale* on the normalised
        // row (measured 1.00212 on layer 0, 2026-11-18) can only come from here
        // or from the weight vector, and the weight is the same bytes.
        if (const char* rd = getenv("RMS_DUMP")) {
                // The 32 lane sums, decoded by the format RMS_STORE selected --
                // through the same accessor the shader's codec comes from, so a
                // dump cannot read the bytes as the other format.  (It did: a
                // hardcoded 24-bit decode read the f32 store as fixed point and
                // the PPL came back 6399 instead of 270.32, 2026-11-18.)
                static int layer_no = 0;
                const bool want = !*rd || atoi(rd) == layer_no;
                if (want) {
                        sync();
                        const vector<uint8_t> b = read_bytes(rms_partial_, RMS_PARTIALS, 1);
                        const XFormat rf = rms_store_format();
                        fprintf(stderr, "RMSD %d %d", layer_no, RMS_PARTIALS);
                        for (int i = 0; i < RMS_PARTIALS && (size_t)(i * 4 + 3) < b.size(); ++i)
                                fprintf(stderr, " %.6g", (double)x_unpack(b.data(), i, rf));
                        fprintf(stderr, "\n");
                }
                ++layer_no;
        }

        GLuint pn = x_rms_norm(rms_eps_stated_);
        bind_fbo(out.fbo);
        viewport(0, 0, aw, 1);
        use_program(pn);
        if (rms_eps_stated_) uniform1f(uloc(pn, "eps"), rms_eps_);
        bind_tex(0, x);
        set_sampler(pn, "X", 0);
        bind_tex(1, w);
        set_sampler(pn, "W", 1);
        bind_tex(2, fused_reduce ? rms_partial_.tex : rms_stats_.tex);
        set_sampler(pn, "S", 2);
        setup_attrib(pn);
        draw_tri();
        layer_finish("NF_RMS");
        return out.tex;
    }

GLuint GPU::act_sqrelu(GLuint x, Target& out){
        GLuint p = x_prog("act_sqrelu_" + to_string(out.w) + "_" + x_format_name(act_fmt_),
                          ::act_sqrelu(out.w, act_fmt_));
        bind_fbo(out.fbo); use_program(p);
        bind_tex(0, x); set_sampler(p, "X", 0);
        draw_row(p, out.w);
        return out.tex;
}

// A batch-row permutation over a W x H target (PREFILL_2D on a MoE model).
// Nothing is decoded: the shader copies the texels of row `map[y]` into row y,
// so a residual that lives in a packed or bit-cast format is reordered, not
// requantised.  Rows past `n` are left alone -- a batch's tail is shorter than
// the 2D height and no reader touches those rows.
void GPU::permute_rows_2d(GLuint src, Target& dst, int tw, int H, int n, const int* map){
        CpuScope cs(this, CPU_MATVEC);
        if (tw <= 0 || H < 2 || n < 1 || n > H) {
                fprintf(stderr, "permute_rows_2d: %d texels, H=%d, n=%d\n", tw, H, n);
                exit(1);
        }
        if (dst.tex == 0 || dst.w != tw || dst.h != H) dst = make_target(tw, H);
        GLuint p = x_perm_row_2d(tw, H);
        bind_fbo(dst.fbo);
        use_program(p);
        bind_tex(0, src);
        set_sampler(p, "A", 0);
        uniform1f(uloc(p, "xh"), (float)H);
        for (int y = 0; y < H; ++y) {
                const int r = (y < n) ? map[y] : y;
                uniform1f(uloc(p, ("u_p" + to_string(y)).c_str()), (float)r);
        }
        setup_attrib(p);
        const int strip = std::min(kDrawCap, tw);
        for (int x0 = 0; x0 < tw; x0 += strip) {
                const int w = std::min(strip, tw - x0);
                viewport(x0, 0, w, n);
                draw_tri();
        }
        layer_finish("NF_MAT");
}

GLuint GPU::rmsnorm_2d(GLuint x, GLuint w, int H, int n, Target& out, int final_row){
        CpuScope cs(this, CPU_RMS);
        const int aw = x_texels(att_dim_, act_fmt_);
        const int out_h = (final_row >= 0) ? 1 : H;
        const int draw_h = (final_row >= 0) ? 1 : n;
        const int stat_y0 = (final_row >= 0) ? final_row : 0;
        if (out.tex == 0 || out.w != aw || out.h != out_h)
                out = make_target(aw, out_h);
        if (p2d_rms_stat_.tex == 0 || p2d_rms_stat_.h != H)
                p2d_rms_stat_ = make_target(1, H);
        if (p2d_rms_part_.tex == 0 || p2d_rms_part_.w != RMS_PARTIALS || p2d_rms_part_.h != H)
                p2d_rms_part_ = make_target(RMS_PARTIALS, H);

        GLuint ps = x_rms_split_2d();
        bind_fbo(p2d_rms_part_.fbo);
        viewport(0, stat_y0, RMS_PARTIALS, draw_h);
        use_program(ps);
        bind_tex(0, x);
        set_sampler(ps, "X", 0);
        uniform1f(uloc(ps, "xh"), (float)H);
        uniform1f(uloc(ps, "yoff"), 0.0f);
        setup_attrib(ps);
        draw_tri();

        const bool fused_reduce = rms_fused() && act_fmt_ != XFormat::I8_4;
        if (!fused_reduce) {
                GLuint pr = x_rms_reduce_2d();
                bind_fbo(p2d_rms_stat_.fbo);
                viewport(0, stat_y0, 1, draw_h);
                use_program(pr);
                bind_tex(0, p2d_rms_part_.tex);
                set_sampler(pr, "S", 0);
                uniform1f(uloc(pr, "xh"), (float)H);
                uniform1f(uloc(pr, "yoff"), 0.0f);
                setup_attrib(pr);
                draw_tri();
        }
        layer_finish("NF_RMS");

        GLuint pn = x_rms_norm_2d(rms_eps_stated_);
        bind_fbo(out.fbo);
        use_program(pn);
        if (rms_eps_stated_) uniform1f(uloc(pn, "eps"), rms_eps_);
        uniform1f(uloc(pn, "xh"), (float)H);
        uniform1f(uloc(pn, "yoff"), final_row >= 0 ? (float)final_row : 0.0f);
        bind_tex(0, x);
        set_sampler(pn, "X", 0);
        bind_tex(1, w);
        set_sampler(pn, "W", 1);
        bind_tex(2, fused_reduce ? p2d_rms_part_.tex : p2d_rms_stat_.tex);
        set_sampler(pn, "S", 2);
        setup_attrib(pn);
        const int strip = std::min(kDrawCap, aw);
        for (int x0 = 0; x0 < aw; x0 += strip) {
                const int sw = std::min(strip, aw - x0);
                viewport(x0, 0, sw, draw_h);
                draw_tri();
        }
        layer_finish("NF_RMS");
        return out.tex;
}

static void pack_i24_65536(const float* src, int n, uint8_t* dst) {
        for (int i = 0; i < n; ++i) {
                long q = lrintf(src[i] * 65536.0f);
                if (q < -8388608L) q = -8388608L;
                if (q > 8388607L) q = 8388607L;
                const long u = q + 8388608L;
                dst[(size_t)i * 4 + 0] = 0;
                dst[(size_t)i * 4 + 1] = (uint8_t)((u >> 16) & 0xFF);
                dst[(size_t)i * 4 + 2] = (uint8_t)((u >> 8) & 0xFF);
                dst[(size_t)i * 4 + 3] = (uint8_t)(u & 0xFF);
        }
}

GLuint GPU::res_add_vec(GLuint h_tex, const vector<float>& delta, Target& dst) {
        CpuScope cs(this, CPU_MATVEC);
        const int dim = att_dim_;
        const bool h2 = res_h2_ && res_fmt_ == XFormat::I24_1 && (dim % 2) == 0;
        const int rw = h2 ? (dim / 2) : x_texels(dim, res_fmt_);
        const int rh = h2 ? 2 : 1;
        if (dst.tex == 0 || dst.w != rw || dst.h != rh) dst = make_target(rw, rh);
        if (ngram_delta_t_.tex == 0 || ngram_delta_t_.w != dim || ngram_delta_t_.h != 1)
                ngram_delta_t_ = make_target(dim, 1);
        vector<uint8_t> px((size_t)dim * 4, 0);
        pack_i24_65536(delta.data(), std::min(dim, (int)delta.size()), px.data());
        glBindTexture(GL_TEXTURE_2D, ngram_delta_t_.tex);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, dim, 1, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
        gl_state_forget_bindings();
        uint64_t k = key64(0x5200001full, (uint64_t)(uint32_t)dim);
        k = key64(k, (uint64_t)(uint32_t)res_fmt_);
        k = key64(k, (uint64_t)h2);
        GLuint p = x_prog_cached(k,
            [&]{ return "res_add_d_" + to_string(dim) + "_" + x_format_name(res_fmt_) + (h2 ? "_h2" : ""); },
            [&]{ return ::res_add_delta(dim, res_fmt_, false, h2); });
        bind_fbo(dst.fbo);
        use_program(p);
        bind_tex(0, h_tex);
        set_sampler(p, "H", 0);
        bind_tex(1, ngram_delta_t_.tex);
        set_sampler(p, "DLT", 1);
        setup_attrib(p);
        const int strip = std::min(kDrawCap, rw);
        for (int x0 = 0; x0 < rw; x0 += strip) {
                const int w = std::min(strip, rw - x0);
                viewport(x0, 0, w, rh);
                draw_tri();
        }
        layer_finish("NF_MAT");
        return dst.tex;
}

GLuint GPU::res_add_vec_2d(GLuint h_tex, const vector<vector<float>>& deltas, int H, int n, Target& dst) {
        CpuScope cs(this, CPU_MATVEC);
        const int dim = att_dim_;
        const int rw = x_texels(dim, res_fmt_);
        if (dst.tex == 0 || dst.w != rw || dst.h != H) dst = make_target(rw, H);
        if (p2d_ngram_delta_t_.tex == 0 || p2d_ngram_delta_t_.w != dim || p2d_ngram_delta_t_.h != H)
                p2d_ngram_delta_t_ = make_target(dim, H);
        vector<uint8_t> px((size_t)dim * n * 4, 0);
        for (int r = 0; r < n; ++r)
                pack_i24_65536(deltas[r].data(), std::min(dim, (int)deltas[r].size()),
                               px.data() + (size_t)r * dim * 4);
        glBindTexture(GL_TEXTURE_2D, p2d_ngram_delta_t_.tex);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, dim, n, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
        gl_state_forget_bindings();
        GLuint p = x_prog("res_add_d_2d_" + to_string(dim) + "_" + x_format_name(res_fmt_),
                          ::res_add_delta(dim, res_fmt_, true));
        bind_fbo(dst.fbo);
        use_program(p);
        bind_tex(0, h_tex);
        set_sampler(p, "H", 0);
        bind_tex(1, p2d_ngram_delta_t_.tex);
        set_sampler(p, "DLT", 1);
        uniform1f(uloc(p, "xh"), (float)H);
        setup_attrib(p);
        const int strip = std::min(kDrawCap, rw);
        for (int x0 = 0; x0 < rw; x0 += strip) {
                const int w = std::min(strip, rw - x0);
                viewport(x0, 0, w, n);
                draw_tri();
        }
        layer_finish("NF_MAT");
        return dst.tex;
}
