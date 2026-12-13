// Session members for the v5 encoder-decoder path (encdec_encode and encdec_step).

#include "core/session_internal.h"

// ---- v5: the encoder-decoder path -----------------------------------------
// The encoder runs layer-outer over every source position: stage each
// position's K/V for this layer, one batched score draw, then each position's
// stats/V and its residual chain.  What differs from the dense block is the
// post-norm order (the LayerNorm follows each residual add), a bias on every
// projection, a non-gated FFN, and no rotation.
//
// The cross-attention reads its K/V on the host for now.  That is a deliberate
// bring-up step, not the shape of the finished path: the encoder output and the

// The v5 profile lap.  Same line and the same reason as the dense loop's `mark`:
// a lap synchronises, so its wall time is QPU work plus submit plus finish, and
// only the performance counters separate them.  A stage whose GPU share is near
// zero is not slow, it is expensive to launch -- which on this board is most of
// them, and is the thing a "move it to the GPU" plan has to know.
namespace {
using EncLap = ProfLap;
}

void Session::encdec_encode(const vector<int>& src) {
        const Model& m = m_;
        const int n = (int)src.size();
        if (n <= 0 || n > m.enc_seq || n > m.seq) {
                // A refusal, not a truncation.  `cd_n_ = 0` makes the decode loop
                // stop instead of running on the previous sentence's state, which
                // is what "return here" did: a silent redirect of the model's
                // answer to something unrelated.
                cerr << "encoder: " << n << " positions do not fit (enc_seq "
                     << m.enc_seq << ", seq " << m.seq << "); the container was "
                     << "packed for a shorter source\n";
                cd_n_ = 0;
                return;
        }
        cd_n_ = n;
        const float s = m.enc_scale_embed ? sqrtf((float)m.dim) : 1.0f;
        const int E = m.enc_layers, D = m.dim, F = m.enc_ffn;
        ProgressScope enc_prog("encode", (uint64_t)(E + m.layers), "lay");
        uint64_t prog_done = 0;
        // The embedding plus the position table, on the host: this block adds
        // its positions to the embedding rather than rotating q/k, so there is
        // no kernel to add them later.
        // `h[b]` is the live Target texture handle for position b as layers
        // ping-pong through `v5_h(b, n)` / `ln_*` rather than a bare texture
        // without an FBO (so every post-norm pass can sample the previous residual).
        EncLap lap(gpu_, env_set("LAYER_PROFILE"),
                   env_set("LAYER_PROFILE") && gpu_.pc_available());
        const bool enc_ffn_fused = !env_flag("ENC_FFN_SPLIT");
        const bool wo_fused = !env_flag("ENC_WO_SPLIT");
        const bool xproj_batch = !env_flag("XPROJ_SERIAL");
        if (xproj_batch) gpu_.alloc_enc_h_batch();
        const bool stats_batch = !env_flag("STATS_SERIAL");
        const bool vb = stats_batch && env_flag("VB_BATCH");
        const bool lnb = !env_flag("LN_SERIAL") && !vb;
        if (lnb) gpu_.alloc_ln_batch();
        const bool front_batch = !env_flag("ATTB_SERIAL") && gpu_.enc_front_batch_ok();
        auto all_q8_enc = [&](const vector<Mat>& v) {
                if ((int)v.size() < E) return false;
                for (int l = 0; l < E; ++l)
                        if (v[l].type != WeightType::INT8) return false;
                return E > 0;
        };
        const bool enc_all_q8 = all_q8_enc(m.u_enc_qkv) && all_q8_enc(m.u_enc_wo) &&
                                all_q8_enc(m.u_enc_w1) && all_q8_enc(m.u_enc_w2);
        const bool enc_2d = front_batch && stats_batch && lnb && wo_fused && enc_ffn_fused &&
                            xproj_batch &&
                            gpu_.act_fmt_ == XFormat::I16_2 && gpu_.res_fmt_ == XFormat::I16_2 &&
                            enc_all_q8 &&
                            m.heads * n <= 2048;
        vector<GLuint> h;
        if (enc_2d) {
                vector<vector<float>> embs(n);
                for (int b = 0; b < n; ++b) {
                        embs[b] = embedding(src[b], /*exact_f32=*/true);
                        const float* p = m.pos_table.data() + (size_t)b * D;
                        for (int i = 0; i < D; ++i) embs[b][i] = embs[b][i] * s + p[i];
                }
                gpu_.upload_into_fmt_2d(gpu_.enc_h_batch_, embs, gpu_.enc_h_batch_.h,
                                        gpu_.act_fmt_);
        } else {
                h.resize(n);
                for (int b = 0; b < n; ++b) {
                        vector<float> x = embedding(src[b], /*exact_f32=*/true);
                        const float* p = m.pos_table.data() + (size_t)b * D;
                        for (int i = 0; i < D; ++i) x[i] = x[i] * s + p[i];
                        h[b] = gpu_.upload_into_fmt(gpu_.v5_h(b, n), x, gpu_.act_fmt_);
                }
        }
        lap.mark("encEmbed", -1);
        gpu_.set_causal(false);            // the encoder sees every position
        if (enc_2d) {
                const int H = gpu_.enc_h_batch_.h;
                constexpr int kChunk = 8;
                for (int l = 0; l < E; ++l) {
                        gpu_.set_qkv_bias(gpu_.enc_rows_.enc_qkv_b[l]);
                        for (int y0 = 0; y0 < n; y0 += kChunk)
                                gpu_.att_qkv_batch_2d(m.u_enc_qkv[l], gpu_.enc_h_batch_.tex, H,
                                                      std::min(kChunk, n - y0), y0);
                        gpu_.set_qkv_bias(0);
                        gpu_.kv_write_batch(l, n);
                        lap.mark("encQKV", l);
                        gpu_.att_scores_batch(l, n - 1, n, gpu_.enc_qkv_src_);
                        lap.mark("encScores", l);
                        gpu_.att_stats_batch(n - 1, n);
                        lap.mark("encStats", l);
                        gpu_.att_v_batch(l, n - 1, n);
                        for (int y0 = 0; y0 < n; y0 += kChunk)
                                gpu_.matvec_add_2d(m.u_enc_wo[l], gpu_.enc_ctx_.tex,
                                                   gpu_.enc_h_batch_.tex, gpu_.ln_r1_,
                                                   gpu_.act_fmt_, H, std::min(kChunk, n - y0),
                                                   y0, gpu_.enc_rows_.enc_o_b_rf[l]);
                        lap.mark("encVWo", l);
                        gpu_.ln_stats_batch(gpu_.ln_r1_.tex, n);
                        lap.mark("encLN1Stats", l);
                        gpu_.ln_apply_2d(gpu_.ln_r1_.tex, gpu_.enc_rows_.enc_ln1[l],
                                         gpu_.enc_rows_.enc_ln1b[l], gpu_.ln_r2_, n);
                        for (int y0 = 0; y0 < n; y0 += kChunk) {
                                const int ch = std::min(kChunk, n - y0);
                                gpu_.matvec_swish_bias_2d(m.u_enc_w1[l], gpu_.ln_r2_.tex,
                                                          gpu_.enc_rows_.enc_fc1_b[l],
                                                          gpu_.enc_ffn_batch_, H, ch, y0);
                                gpu_.matvec_add_2d(m.u_enc_w2[l], gpu_.enc_ffn_batch_.tex,
                                                   gpu_.ln_r2_.tex, gpu_.ln_r1_,
                                                   gpu_.act_fmt_, H, ch, y0,
                                                   gpu_.enc_rows_.enc_fc2_b_rf[l]);
                        }
                        lap.mark("encFFN", l);
                        gpu_.ln_stats_batch(gpu_.ln_r1_.tex, n);
                        lap.mark("encLN2Stats", l);
                        gpu_.ln_apply_2d(gpu_.ln_r1_.tex, gpu_.enc_rows_.enc_ln2[l],
                                         gpu_.enc_rows_.enc_ln2b[l], gpu_.enc_h_batch_, n);
                        lap.mark("encLN2Apply", l);
                        enc_prog.set(++prog_done);
                }
        } else for (int l = 0; l < E; ++l) {
                gpu_.set_qkv_bias(gpu_.enc_rows_.enc_qkv_b[l]);
                if (front_batch) {
                        for (int b = 0; b < n; ++b)
                                gpu_.att_qkv_batch(m.u_enc_qkv[l], h[b], b);
                        gpu_.set_qkv_bias(0);
                        gpu_.kv_write_batch(l, n);
                } else {
                        for (int b = 0; b < n; ++b) {
                                lap.mark("encPhase1", l);
                                gpu_.att_stage(m.u_enc_qkv[l], h[b], l, b, b, n);
                                lap.mark("encAttStage", l);
                        }
                        gpu_.set_qkv_bias(0);
                }
                lap.mark("encQKV", l);
                gpu_.att_scores_batch(l, n - 1, n,
                                      front_batch ? gpu_.enc_qkv_src_ : 0);
                lap.mark("encScores", l);
                if (stats_batch) {
                        // Every query's (max,sum) in one draw; the V pass reads
                        // row b of it instead of a per-position target.
                        gpu_.att_stats_batch(n - 1, n);
                        lap.mark("encStats", l);
                }
                if (vb) gpu_.att_v_batch(l, n - 1, n);
                if (lnb) {
                        for (int b = 0; b < n; ++b) {
                                if (!stats_batch) gpu_.att_stats_row(n - 1, b, n);
                                gpu_.att_v_row(l, n - 1, b, n, stats_batch);
                                if (wo_fused)
                                        gpu_.matvec_add_bias_rf(
                                                m.u_enc_wo[l], gpu_.att_out_.tex, h[b],
                                                gpu_.enc_rows_.enc_o_b_rf[l], gpu_.ln_r1_,
                                                gpu_.act_fmt_, gpu_.act_fmt_, b);
                                else {
                                        gpu_.matvec_add_rf(m.u_enc_wo[l], gpu_.att_out_.tex,
                                                           h[b], gpu_.ln_r1_,
                                                           gpu_.act_fmt_, gpu_.act_fmt_, b);
                                        gpu_.bias_add_f_row(gpu_.ln_r1_.tex,
                                                            gpu_.enc_rows_.enc_o_b[l],
                                                            gpu_.ln_r2_, m.dim,
                                                            gpu_.act_fmt_, gpu_.act_fmt_, b);
                                }
                        }
                        lap.mark("encVWo", l);
                        const GLuint r1tex = wo_fused ? gpu_.ln_r1_.tex : gpu_.ln_r2_.tex;
                        gpu_.ln_stats_batch(r1tex, n);
                        if (env_flag("ENCDEC_DUMP") && l == 0) {
                                const vector<uint8_t> q = gpu_.read_row(gpu_.ln_r2_, 0);
                                unsigned long long hh = 1469598103934665603ull;
                                for (uint8_t v : q) hh = (hh ^ v) * 1099511628211ull;
                                cerr << "ENCDEC r2b n" << q.size() << " h" << hex << hh << dec;
                                const vector<uint8_t> st = gpu_.read_row(gpu_.ln_stat_b_, 0);
                                cerr << " stat " << x_unpack(st.data(), 0, XFormat::F32)
                                     << " inv " << x_unpack(st.data(), 1, XFormat::F32);
                                const vector<uint8_t> pp = gpu_.read_row(gpu_.ln_part_b_, 0);
                                cerr << " sx_b";
                                for (int i = 32; i < 35; ++i)
                                        cerr << " " << x_unpack(pp.data(), i, XFormat::F32);
                                cerr << "\n";
                        }
                        lap.mark("encLN1Stats", l);
                        for (int b = 0; b < n; ++b) {
                                GLuint x1 = gpu_.ln_apply_row(r1tex, b,
                                                              gpu_.enc_rows_.enc_ln1[l],
                                                              gpu_.enc_rows_.enc_ln1b[l],
                                                              gpu_.cd_a(), m.rms_eps);
                                if (env_flag("ENCDEC_DUMP") && l == 0 && b == 0) {
                                        const vector<uint8_t> q = gpu_.read_row(gpu_.cd_a(), 0);
                                        unsigned long long hh = 1469598103934665603ull;
                                        for (uint8_t v : q) hh = (hh ^ v) * 1099511628211ull;
                                        cerr << "ENCDEC ln1_b n" << q.size() << " h" << hex << hh << dec << "\n";
                                }
                                GLuint hf = gpu_.matvec_swish_bias(m.u_enc_w1[l], x1,
                                                                   gpu_.enc_rows_.enc_fc1_b[l],
                                                                   gpu_.cd_b());
                                if (env_flag("ENCDEC_DUMP") && l == 0 && b == 0) {
                                        const vector<uint8_t> qs = gpu_.read_row(gpu_.cd_b(), 0);
                                        unsigned long long hh = 1469598103934665603ull;
                                        for (uint8_t v : qs) hh = (hh ^ v) * 1099511628211ull;
                                        cerr << "ENCDEC sw_b n" << qs.size() << " h" << hex << hh << dec << "\n";
                                }
                                // ENC_FFN_FUSED folds the fc2 bias into the w2
                                // store (one rounding, one draw fewer); the
                                // LayerNorm then reads that plane.
                                gpu_.matvec_add_bias_rf(
                                        m.u_enc_w2[l], hf, x1,
                                        enc_ffn_fused ? gpu_.enc_rows_.enc_fc2_b_rf[l] : 0,
                                        gpu_.ln_r1_, gpu_.act_fmt_, gpu_.act_fmt_, b);
                                if (env_flag("ENCDEC_DUMP") && l == 0 && b == 0) {
                                        const vector<uint8_t> q = gpu_.read_row(gpu_.ln_r1_, 0);
                                        cerr << "ENCDEC w2_b";
                                        for (int i = 0; i < 8 && i < (int)q.size(); ++i) cerr << " " << (int)q[i];
                                        cerr << "\n";
                                }
                                if (!enc_ffn_fused)
                                        gpu_.bias_add_f_row(gpu_.ln_r1_.tex,
                                                            gpu_.enc_rows_.enc_fc2_b[l],
                                                            gpu_.ln_r2_, m.dim,
                                                            gpu_.act_fmt_, gpu_.act_fmt_, b);
                        }
                        lap.mark("encFFN", l);
                        if (env_flag("ENCDEC_DUMP") && l == 0) {
                                const vector<uint8_t> q = gpu_.read_row(gpu_.ln_r2_, 0);
                                cerr << "ENCDEC r2fc_b";
                                for (int i = 0; i < 8 && i < (int)q.size(); ++i) cerr << " " << (int)q[i];
                                cerr << "\n";
                        }
                        const GLuint r2tex = enc_ffn_fused ? gpu_.ln_r1_.tex : gpu_.ln_r2_.tex;
                        gpu_.ln_stats_batch(r2tex, n);
                        if (env_flag("ENCDEC_DUMP") && l == 0) {
                                const vector<uint8_t> st = gpu_.read_row(gpu_.ln_stat_b_, 0);
                                cerr << "ENCDEC ln2stat_b " << x_unpack(st.data(), 0, XFormat::F32)
                                     << " " << x_unpack(st.data(), 1, XFormat::F32) << "\n";
                        }
                        lap.mark("encLN2Stats", l);
                        for (int b = 0; b < n; ++b) {
                                const bool to_batch = xproj_batch && l == E - 1;
                                h[b] = gpu_.ln_apply_row(r2tex, b,
                                                         gpu_.enc_rows_.enc_ln2[l],
                                                         gpu_.enc_rows_.enc_ln2b[l],
                                                         to_batch ? gpu_.enc_h_batch_
                                                                  : gpu_.v5_h(b, n),
                                                         m.rms_eps, to_batch ? b : 0);
                        }
                        lap.mark("encLN2Apply", l);
                } else {
                for (int b = 0; b < n; ++b) {
                        lap.mark("encPhase3", l);
                        // `pos` is the last *valid* key under NOCAUSAL (the
                        // scan bound), not this query's position: the encoder
                        // fills n slots of a SEQ-wide cache and the rest must
                        // not enter the softmax.
                        if (!stats_batch) gpu_.att_stats_row(n - 1, b, n);
                        lap.mark("encStatsRow", l);
                        if (!vb) gpu_.att_v_row(l, n - 1, b, n, stats_batch);
                        lap.mark("encVRow", l);
                        lap.mark("encStatsV", l);
                        // r1 = x + wo*att + o_b, then x1 = LN1(r1)
                        if (vb)
                                gpu_.matvec_add_rf_xrow(m.u_enc_wo[l], gpu_.enc_ctx_.tex, b,
                                                        h[b], gpu_.cd_b(),
                                                        gpu_.act_fmt_, gpu_.act_fmt_);
                        else
                                gpu_.matvec_add_rf(m.u_enc_wo[l], gpu_.att_out_.tex,
                                                   h[b], gpu_.cd_b(),
                                                   gpu_.act_fmt_, gpu_.act_fmt_);
                        gpu_.bias_add(gpu_.cd_b().tex, gpu_.enc_rows_.enc_o_b[l], gpu_.cd_c());
                        lap.mark("encWo", l);
                        if (env_flag("ENCDEC_DUMP") && l == 0 && b == 0) {
                                // Even components of r1 match the numpy reference
                                // and odd ones do not, which is the signature of
                                // the q16 *pair* layout going wrong on one of the
                                // two halves -- the same family of bug the comment
                                // in GPU::matvec_add records ("every odd row gained
                                // exactly 255/256").
                                vector<float> rv = read_hidden(gpu_.cd_c());
                                cerr << "ENCDEC r1[0..7]";
                                for (int i = 0; i < 8 && i < (int)rv.size(); ++i)
                                        cerr << " " << rv[i];
                                cerr << "  (reference 0.309 -0.245 1.004 -0.198"
                                        " -0.751 -0.066 0.612 -0.231)\n";
                        }
                        GLuint x1 = gpu_.ln_q16(gpu_.cd_c().tex, gpu_.enc_rows_.enc_ln1[l],
                                                gpu_.enc_rows_.enc_ln1b[l],
                                                gpu_.cd_a(), m.rms_eps, "enc", l, 1, b);
                        lap.mark("encLN1b", l);
                        if (env_flag("ENCDEC_DUMP") && l == 0 && b == 0) {
                                const vector<uint8_t> sc = gpu_.read_row(gpu_.cd_c(), 0);
                                unsigned long long hs = 1469598103934665603ull;
                                for (uint8_t v : sc) hs = (hs ^ v) * 1099511628211ull;
                                cerr << "ENCDEC r2s n" << sc.size() << " h" << hex << hs << dec;
                                const vector<uint8_t> st = gpu_.read_row(gpu_.ln_stat_probe(), 0);
                                const vector<uint8_t> si = gpu_.read_row(gpu_.ln_stat_probe(), 1);
                                cerr << " stat " << x_unpack(st.data(), 0, XFormat::F32)
                                     << " inv " << x_unpack(si.data(), 0, XFormat::F32) << "\n";
                                const vector<uint8_t> q = gpu_.read_row(gpu_.cd_a(), 0);
                                unsigned long long hh = 1469598103934665603ull;
                                for (uint8_t v : q) hh = (hh ^ v) * 1099511628211ull;
                                cerr << "ENCDEC ln1_s n" << q.size() << " h" << hex << hh << dec;
                                const vector<uint8_t> pp = gpu_.read_row(gpu_.ln_partial_probe(), 0);
                                cerr << " sx_s";
                                for (int i = 32; i < 35; ++i)
                                        cerr << " " << x_unpack(pp.data(), i, XFormat::F32);
                                cerr << "\n";
                        }
                        // f = fc2(swish(fc1(x1) + b1)) + b2, then r2 = x1 + f.
                        // cd_b holds the fc1 side, so x1 (cd_a) survives as the
                        // residual this adds into.
                        gpu_.matvec_to(m.u_enc_w1[l], x1, gpu_.cd_d());
                        lap.mark("encFC1", l);
                        // X is what `matvec_q8` wrote, and that kernel's
                        // output store is the projection's (PROJ), not the
                        // ACT axis's.  Reading it as act_fmt_ is the
                        // "FFN hidden is fine in one half only" bug.
                        // swish(fc1 + b) in one pass: the bias add was 0.59 ms
                        // against the 0.50 ms matvec that fed it, and both were
                        // their own draw.
                        if (env_flag("ENCDEC_DUMP") && l == 0 && b == 0) {
                                // The projection store itself: the tensor the
                                // PROJ axis changes, decoded by the same codec
                                // the GPU reads it with.
                                Target& t = gpu_.cd_d();
                                vector<uint8_t> wb = gpu_.read_bytes(t, 8, 1);
                                cerr << "ENCDEC w1store[0..7] " << x_format_name(gpu_.proj_fmt_);
                                for (int i = 0; i < 8; ++i)
                                        cerr << " " << x_unpack(wb.data(), i, gpu_.proj_fmt_);
                                cerr << "\n";
                        }
                        GLuint hf = gpu_.act_swish_biased(gpu_.cd_d().tex,
                                                          gpu_.enc_rows_.enc_fc1_b[l],
                                                          gpu_.cd_b(), F, gpu_.proj_fmt_,
                                                          gpu_.act_fmt_);
                        if (env_flag("ENCDEC_DUMP") && l == 0 && b == 0) {
                                const vector<uint8_t> qs = gpu_.read_row(gpu_.cd_b(), 0);
                                unsigned long long hh = 1469598103934665603ull;
                                for (uint8_t v : qs) hh = (hh ^ v) * 1099511628211ull;
                                cerr << "ENCDEC sw_s n" << qs.size() << " h" << hex << hh << dec << "\n";
                        }
                        lap.mark("encSwishB", l);
                        // hf lives in cd_b, so the add must not write there: a
                        // matvec reads X and draws into its target, and one
                        // texture for both is a hazard the strip split makes
                        // real (measured: the reply collapsed to 0 tokens).
                        // ENC_FFN_FUSED folds the fc2 bias into the w2 add's
                        // write-back: one draw instead of two, and a *different
                        // rounding* -- once instead of twice, by up to 1/256 of
                        // a value.  It is a dev arm because of that, not a
                        // refactor.  The bias belongs to exactly one arm: the
                        // kernel's or the `bias_add` below.  Giving it to both
                        // added it twice (measured: the non-fused r2 differs
                        // from the fused row by exactly fc2.bias).
                        const GLuint fb = gpu_.enc_rows_.enc_fc2_b[l];
                        gpu_.matvec_add_bias_rf(m.u_enc_w2[l], hf, x1,
                                                enc_ffn_fused ? gpu_.enc_rows_.enc_fc2_b_rf[l] : 0,
                                                gpu_.cd_d(), gpu_.act_fmt_, gpu_.act_fmt_);
                        lap.mark("encW2", l);
                        if (env_flag("ENCDEC_DUMP") && l == 0 && b == 0) {
                                const vector<uint8_t> qw = gpu_.read_row(gpu_.cd_d(), 0);
                                cerr << "ENCDEC w2_s";
                                for (int i = 0; i < 8 && i < (int)qw.size(); ++i) cerr << " " << (int)qw[i];
                                cerr << "\n";
                        }
                        if (enc_ffn_fused) gpu_.cd_c() = gpu_.cd_d();
                        else gpu_.bias_add(gpu_.cd_d().tex, fb, gpu_.cd_c());
                        if (env_flag("ENCDEC_DUMP") && l == 0 && b == 0) {
                                const vector<uint8_t> qb2 = gpu_.read_row(gpu_.cd_c(), 0);
                                cerr << "ENCDEC r2fc_s";
                                for (int i = 0; i < 8 && i < (int)qb2.size(); ++i) cerr << " " << (int)qb2[i];
                                cerr << "\n";
                                vector<float> rv = read_hidden(gpu_.cd_c());
                                cerr << "ENCDEC r2[0..7]";
                                for (int i = 0; i < 8 && i < (int)rv.size(); ++i)
                                        cerr << " " << rv[i];
                                cerr << "\n";
                        }
                        lap.mark("encFC2b", l);
                        // x = LN2(r2), straight into the group slot the next layer reads.
                        h[b] = gpu_.ln_q16(gpu_.cd_c().tex, gpu_.enc_rows_.enc_ln2[l],
                                           gpu_.enc_rows_.enc_ln2b[l],
                                           gpu_.v5_h(b, n), m.rms_eps, "enc", l, 2, b,
                                           (xproj_batch && l == E - 1) ? &gpu_.enc_h_batch_
                                                                       : nullptr, b);
                        if (env_flag("ENCDEC_DUMP") && l == 0 && b == 0) {
                                const vector<uint8_t> s0 = gpu_.read_row(gpu_.ln_stat_probe(), 0);
                                const vector<uint8_t> s1 = gpu_.read_row(gpu_.ln_stat_probe(), 1);
                                cerr << "ENCDEC ln2stat_s " << x_unpack(s0.data(), 0, XFormat::F32)
                                     << " " << x_unpack(s1.data(), 0, XFormat::F32) << "\n";
                        }
                }
                lap.mark("encFFN", l);
                enc_prog.set(++prog_done);
                }
        }
        // The encoder output and each decoder layer's cross K/V, read back once.
        cd_enc_.assign((size_t)n * D, 0.0f);
        // The host copy of the encoder's output is a **dump**, not an operand:
        // the cross-attention's K/V is built on the GPU and nothing else reads
        // this.  It used to be filled unconditionally, which is `n` finishes and
        // `n` read-backs a sentence -- the fixed cost that made the encode pass
        // look superlinear in the source length.
        if (env_flag("ENCDEC_DUMP")) {
                for (int b = 0; b < n; ++b) {
                        // An ACT row: `read_hidden` would decode it as the
                        // residual, which is a different format as soon as the
                        // two axes differ (RES=f32 printed 3e38 against an
                        // encoder that was exact).
                        const Target& t = xproj_batch ? gpu_.enc_h_batch_
                                                      : gpu_.v5_h(b, n);
                        vector<uint8_t> bytes = xproj_batch
                                ? gpu_.read_row(t, b)
                                : gpu_.read_bytes(const_cast<Target&>(t), t.w, 1);
                        vector<float> row = decode_act_row(bytes, t.w, gpu_.act_fmt_);
                        memcpy(cd_enc_.data() + (size_t)b * D, row.data(),
                               sizeof(float) * D);
                }
        }
        // ENCDEC_DUMP: the two numbers that decide whether the encode pass is
        // sane -- the output's magnitude (a post-norm stack ends O(1), so a
        // value in the tens means a residual is going un-normalised) and the
        // first decoder step's argmax, which is what a reference comparison
        // quotes.  Both were the entire diagnosis of this block.
        if (env_flag("ENCDEC_DUMP")) {
                float mx = 0.0f, ss = 0.0f;
                for (float v : cd_enc_) { mx = fabsf(v) > mx ? fabsf(v) : mx; ss += v * v; }
                cerr << "ENCDEC enc_out maxabs " << mx << " rms "
                     << sqrtf(ss / (float)cd_enc_.size()) << "\n";
                cerr << "ENCDEC enc_out[0..7]";
                for (int i = 0; i < 8 && i < (int)cd_enc_.size(); ++i)
                        cerr << " " << cd_enc_[i];
                cerr << "\n";
        }
        // The cross-attention's K/V live on the GPU now: one plane per decoder
        // layer, `[K | V]` a row, written from each projection's output.  No
        // read-back -- the host kept two vectors a layer and paid `n * layers`
        // round trips to fill them, and the decoder then paid two more per token.
        gpu_.alloc_cross_kv(n);
        lap.mark("encAllocKV", -1);
        // XKV_BATCH: the projections for every position go into one
        // att_seq_-tall plane (a matvec_to_row a position, which is the same
        // draw into another row), and then the two stores cover all rows in two
        // draws instead of 2n.  The arithmetic is the shipped path's -- the
        // store reads the same I24 value and adds the same bias -- so this is a
        // row substitution, not a new rounding.  Without the switch the
        // per-position sequence is the original.
        const bool xkv_batch = !env_flag("XKV_SERIAL");
        for (int l = 0; l < m.layers; ++l) {
                if (xproj_batch) {
                        // The final LayerNorm already put every position's
                        // output in enc_h_batch_; one q8 batch draw a layer and
                        // half is the projection, the store batch writes the
                        // rows.
                        gpu_.alloc_cross_proj();
                        gpu_.cross_matvec_batch(m.u_cross_k[l], gpu_.enc_h_batch_.tex, n,
                                                gpu_.cross_proj_);
                        gpu_.cross_kv_store_batch(l, gpu_.cross_proj_.tex, n,
                                                  /*v_half=*/false, gpu_.enc_rows_.ck_b[l]);
                        gpu_.cross_matvec_batch(m.u_cross_v[l], gpu_.enc_h_batch_.tex, n,
                                                gpu_.cross_proj_);
                        gpu_.cross_kv_store_batch(l, gpu_.cross_proj_.tex, n,
                                                  /*v_half=*/true, gpu_.enc_rows_.cv_b[l]);
                } else if (xkv_batch) {
                        gpu_.alloc_cross_proj();
                        for (int b = 0; b < n; ++b)
                                gpu_.matvec_to_row(m.u_cross_k[l], gpu_.v5_h(b, n).tex,
                                                   gpu_.cross_proj_, b);
                        gpu_.cross_kv_store_batch(l, gpu_.cross_proj_.tex, n,
                                                  /*v_half=*/false, gpu_.enc_rows_.ck_b[l]);
                        for (int b = 0; b < n; ++b)
                                gpu_.matvec_to_row(m.u_cross_v[l], gpu_.v5_h(b, n).tex,
                                                   gpu_.cross_proj_, b);
                        gpu_.cross_kv_store_batch(l, gpu_.cross_proj_.tex, n,
                                                  /*v_half=*/true, gpu_.enc_rows_.cv_b[l]);
                } else {
                        for (int b = 0; b < n; ++b) {
                                // The bias rides the store: `att_cross_kv` reads the
                                // projection's I24 row and its bias row with the same
                                // reader, so the separate bias-add pass is gone; one
                                // position is four draws (K projection, K store, V
                                // projection, V store).
                                gpu_.matvec_to(m.u_cross_k[l], gpu_.v5_h(b, n).tex, gpu_.cd_b());
                                gpu_.cross_kv_store(l, gpu_.cd_b().tex, b, /*v_half=*/false,
                                                    gpu_.enc_rows_.ck_b[l]);
                                gpu_.matvec_to(m.u_cross_v[l], gpu_.v5_h(b, n).tex, gpu_.cd_b());
                                gpu_.cross_kv_store(l, gpu_.cd_b().tex, b, /*v_half=*/true,
                                                    gpu_.enc_rows_.cv_b[l]);
                        }
                }
                lap.mark("encCrossKV", l, /*rearm=*/l + 1 < m.layers);
                enc_prog.set(++prog_done);
        }
        gpu_.set_causal(true);
}

vector<float> Session::encdec_step(int token, int pos) {
        // `encdec_encode` refuses a source that does not fit and zeroes this.
        if (cd_n_ <= 0) return vector<float>();
        StepProf sp(gpu_, pos);
        EncLap lap(gpu_, env_set("LAYER_PROFILE"),
                   env_set("LAYER_PROFILE") && gpu_.pc_available());
        const Model& m = m_;
        const int D = m.dim;
        const float s = m.enc_scale_embed ? sqrtf((float)D) : 1.0f;
        vector<float> y = embedding(token, /*exact_f32=*/true);
        const float* p = m.pos_table.data() + (size_t)pos * D;
        for (int i = 0; i < D; ++i) y[i] = y[i] * s + p[i];
        GLuint h = gpu_.upload_hidden_fmt(y, gpu_.act_fmt_);
        lap.mark("decEmbed", -1);
        const int n = cd_n_;
        // DEC_BIAS_FUSED: the three decoder biases ride their matvec-add's
        // store (one rounding, one draw fewer); the LayerNorm then reads that
        // target.  Opt-in until the Pi A/B and the text check.
        const bool dec_fused = !env_flag("DEC_BIAS_SPLIT");
        for (int l = 0; l < m.layers; ++l) {
                // Same post-norm order as the encoder: self-attention on the raw
                // residual, then LN1; cross-attention from LN1's output, then
                // LN2; the FFN from LN2's output, then LN3.
                gpu_.set_qkv_bias(gpu_.enc_rows_.qkv_b[l]);
                GLuint at = gpu_.attention_block(m.qkv[l], h, l, pos);
                gpu_.set_qkv_bias(0);
                lap.mark("decSelfAttn", l);
                if (dec_fused)
                        gpu_.matvec_add_bias_rf(m.wo[l], at, h, gpu_.enc_rows_.o_b_rf[l],
                                                gpu_.cd_b(), gpu_.act_fmt_, gpu_.act_fmt_);
                else {
                        gpu_.matvec_add_rf(m.wo[l], at, h, gpu_.cd_b(),
                                           gpu_.act_fmt_, gpu_.act_fmt_);
                        gpu_.bias_add(gpu_.cd_b().tex, gpu_.enc_rows_.o_b[l], gpu_.cd_c());
                }
                lap.mark("decWo", l);
                GLuint y1 = gpu_.ln_q16(dec_fused ? gpu_.cd_b().tex : gpu_.cd_c().tex,
                                        gpu_.enc_rows_.ln1[l],
                                        gpu_.enc_rows_.ln1b[l], gpu_.cd_a(), m.rms_eps,
                                        "dec", l, 1, pos);
                lap.mark("decLN1", l);
                // cross-attention: q from y1, k/v from the encoder (read-back
                // planes; the cross kernel is the remaining host step)
                // The cross-attention runs where the self-attention runs: the
                // query is projected on the GPU, the three passes read the plane
                // `encdec_encode` built, and the context stays in a texture.  What
                // used to be here was a read-back, a host softmax with a nested
                // loop over heads and keys, and an upload -- per layer, per token.
                // The cross-attention runs where the self-attention runs: the
                // same block, pointed at the plane `encdec_encode` built and told
                // not to touch this layer's cache.  It used to be a read-back, a
                // host softmax over heads and keys, and an upload -- per layer,
                // per token.
                //
                // The bias add leaves `qkv_target_` at `3*dim`, which is the width
                // `RQKVQ` divides by (`QKVTW`); a `dim`-wide add shrank it to a
                // third and every three q samples landed on the same texel.  The
                // uploaded bias is zero-padded to that width for the same reason.
                gpu_.set_qkv_bias(gpu_.enc_rows_.cq_b[l]);
                GLuint ctx_tex = gpu_.attention_block(m.u_cross_q[l], y1, l, n - 1,
                                                      gpu_.cross_kv_tex(l),
                                                      /*stage_kv=*/false);
                gpu_.set_qkv_bias(0);
                lap.mark("decCrossAttn", l);
                if (dec_fused)
                        gpu_.matvec_add_bias_rf(m.u_cross_o[l], ctx_tex, y1,
                                                gpu_.enc_rows_.co_b_rf[l], gpu_.cd_b(),
                                                gpu_.act_fmt_, gpu_.act_fmt_);
                else {
                        gpu_.matvec_add_rf(m.u_cross_o[l], ctx_tex, y1, gpu_.cd_b(),
                                           gpu_.act_fmt_, gpu_.act_fmt_);
                        gpu_.bias_add(gpu_.cd_b().tex, gpu_.enc_rows_.co_b[l], gpu_.cd_c());
                }
                lap.mark("decCrossO", l);
                GLuint y2 = gpu_.ln_q16(dec_fused ? gpu_.cd_b().tex : gpu_.cd_c().tex,
                                        gpu_.enc_rows_.ln2[l],
                                        gpu_.enc_rows_.ln2b[l], gpu_.cd_a(), m.rms_eps,
                                        "dec", l, 2, pos);
                lap.mark("decLN2", l);
                GLuint hid = gpu_.matvec_swish_bias(m.w1[l], y2,
                                                    gpu_.enc_rows_.fc1_b[l], gpu_.cd_b());
                lap.mark("decW1SwishB", l);
                if (dec_fused)
                        gpu_.matvec_add_bias_rf(m.w2[l], hid, y2, gpu_.enc_rows_.fc2_b_rf[l],
                                                gpu_.cd_d(), gpu_.act_fmt_, gpu_.act_fmt_);
                else {
                        gpu_.matvec_add_rf(m.w2[l], hid, y2, gpu_.cd_d(),
                                           gpu_.act_fmt_, gpu_.act_fmt_);
                        gpu_.bias_add(gpu_.cd_d().tex, gpu_.enc_rows_.fc2_b[l], gpu_.cd_c());
                }
                lap.mark("decW2", l);
                h = gpu_.ln_q16(dec_fused ? gpu_.cd_d().tex : gpu_.cd_c().tex,
                                gpu_.enc_rows_.ln3[l],
                                gpu_.enc_rows_.ln3b[l],
                                dec_fused ? gpu_.cd_c() : gpu_.cd_d(), m.rms_eps,
                                "dec", l, 3, pos);
                const bool disarm_for_logits = (l + 1 == m.layers) && env_set("LOGITS_PERFCNT");
                lap.mark("decLN3", l, /*rearm=*/!disarm_for_logits);
        }
        vector<float> lg = gpu_.logits_from(m.logits_tiles, h);
        lap.mark("decLogits", -1, /*rearm=*/false);
        // The container's head bias: a Marian head is `final_logits_bias` plus
        // the tied embedding, and the bias is per vocabulary row.  It has to
        // go in before anything reads the argmax: the bias is per row, so it
        // can *pick* the token (minecraft's step-0 argmax is 6590, while the
        // pre-bias argmax this dump used to print was 8).
        for (size_t i = 0; i < lg.size() && i < m_.logits_bias.size(); ++i) lg[i] += m_.logits_bias[i];
        if (env_flag("ENCDEC_DUMP") && !lg.empty()) {
                // A per-step FNV over the logits' bit patterns: the decoder's
                // acceptance is "the same logits", and the greedy text alone
                // hides an LSB that a folded pass moves.  Different hook from
                // the chat path's LOGITS_OUT because a v5 container has no
                // prompt/turn to attach a file to.
                unsigned long long h = 1469598103934665603ull;
                for (float v : lg) {
                        uint32_t u;
                        memcpy(&u, &v, sizeof u);
                        h = (h ^ u) * 1099511628211ull;
                }
                if (pos == 0) {
                        int best = 0;
                        for (int v = 1; v < (int)lg.size(); ++v) if (lg[v] > lg[best]) best = v;
                        cerr << "ENCDEC step0 argmax " << best << "\n";
                }
                cerr << "ENCDEC logits p" << pos << " n" << lg.size()
                     << " h" << hex << h << dec << "\n";
        }
        return lg;
}
