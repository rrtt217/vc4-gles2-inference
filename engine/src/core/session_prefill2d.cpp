// Session members for PREFILL_2D height-batched prefill, MoE 2D routing, and program precompile.

#include "core/session_internal.h"
#ifdef __GLIBC__
#include <malloc.h>
#endif

// ---- Prefill batching (PREFILL_2D) -----------------------------------------
// PREFILL_2D evaluates a batch of H positions as a W x H target: every pass of
// the layer -- norm, qkv, attention, wo, FFN -- reads height-batched rows, so
// each layer pays one draw per pass instead of one per position (while
// preserving byte-identical numerics on eligible dense, unchunked/chunked
// split FFN, T3, BiCrossGate, and I16_2/I24_1/BF16/F32 residual models).
// A hybrid model (LFM2.5) takes it too: the conv block has a 2D form of its own
// (gpu_conv.cpp) in which the batch's height axis is the convolution's time
// axis, and the two rows the block needs from before the batch come from the
// rotating state slots the serial path already keeps.
//
// A MoE model is routed *inside* the batch (ffn_moe_2d): the router runs as one
// 2D projection and is read back, the batch's rows are permuted so that one
// expert's rows are contiguous, each expert's FFN draws only its own rows, and
// the residual is permuted back.  The tokens' numbers are untouched by that --
// the row order is the only thing that moves -- so the logits stay
// byte-identical to routing each position on its own.

int Session::prefill_2d_size() const {
        const char* v = getenv("PREFILL_2D");
        if (v && *v) {
                const int n = atoi(v);
                return (n == 2 || n == 4 || n == 8) ? n : 0;
        }
        return 8;
}

bool Session::prefill_2d_ok() const {
        if (prefill_2d_size() < 2) return false;
        // 2D LoRA prefill covers dense, non-chunked Transformer layers.
        if (lora_active_ && (m_.hybrid || m_.is_moe() || m_.is_bicross() || m_.ffn_chunked || m_.is_haidass()))
                return false;
        if (m_.is_rwkv() || m_.is_encdec())
                return false;
        // Both chunked and unchunked split FFN support fused gate+up+SwiGLU
        // (`ok_ffn` below checks the per-matrix width/format rules).
        // Serial-only diagnostic hooks and overrides: 2D prefill omits these
        // probes (`MOE_DUMP` is implemented in `ffn_moe_2d`).
        if (getenv("STAGE_DUMP") || getenv("HIDDEN_DUMP") ||
            getenv("QKV_DUMP") || getenv("ATT_DUMP") || getenv("FFN_DUMP") ||
            getenv("PASS_DUP") || getenv("MATVEC_DUP") || getenv("ATTN_DUP") ||
            env_flag("DUP_PROFILE"))
                return false;
        // All 2D matvec/norm/attention kernels require the q16 pair activation
        // layout (`batched_y` only emits ACT=i16).  Residuals cover the q16 pair
        // (`I16_2`), 24-bit unpacked (`I24_1`), and the two wide float formats
        // (`BF16`, `F32`): pair residuals use the pair add kernels and 1-per-
        // texel residuals use the single-row add kernels with `Y1QR(...,ay)`.
        if (gpu_.act_fmt_ != XFormat::I16_2 ||
            (gpu_.res_fmt_ != XFormat::I16_2 && gpu_.res_fmt_ != XFormat::I24_1 &&
             gpu_.res_fmt_ != XFormat::BF16 && gpu_.res_fmt_ != XFormat::F32))
                return false;
        // MoE: the serial layer loop routes with one top-1 argmax over a
        // normalized gate, and MOE_FIXED is a debug override of that decision.
        // The 2D path reproduces the routed form only -- it buckets the batch by
        // the argmax -- so both of the serial path's other shapes fall back.
        if (m_.is_moe()) {
                if (m_.top_k != 1 || !m_.moe_norm_topk || m_.experts <= 0) return false;
                if (m_.moe_hidden <= 0) return false;
                if (env_int("MOE_FIXED", -1) >= 0) return false;
        }
        // The 2D conv kernel is the serial one's three-tap form (a fragment
        // covers channel pair 2q at one position), so a container with any other
        // kernel width has no 2D path -- and no serial GPU conv either.
        if (m_.hybrid && m_.conv_k != 3) return false;
        if (m_.has_canon() && m_.haidass.canon_kernel != 3) return false;
        if (m_.bias_dim_rows > 0 || m_.bias_ffn_rows > 0) return false;
        if (gpu_.ffn_fmt_ != XFormat::I16_2)
                return false;
        if (env_zero("FFN_PAIR") || env_zero("FFN_FUSE") || env_set("FFN_MERGE"))
                return false;
        if (m_.is_bicross() && ((m_.dim & 1) != 0 ||
            (gpu_.proj_fmt_ != XFormat::I24_1 && gpu_.proj_fmt_ != XFormat::F32)))
                return false;
        const bool q4_inl_qkv = GPU::q4_inline_stage("qkv");
        const bool q4_inl_gate = GPU::q4_inline_stage("gate");
        const bool q4_inl_w2 = GPU::q4_inline_stage("w2");
        const bool q8_inl_sw = !env_zero("FFN_SW_INLINE");
        const bool q8_inl_ap = !env_zero("Q8AP_INLINE");
        // A 2D projection (qkv, router, conv in_proj): int8, or q4 in either
        // view -- the packed nibble stream and the RGBA4 one both have
        // height-batched kernels.  A *MoE* q4 container is packed for qkv/wo
        // and RGBA4 for the expert gates (the packer marks only those), so a
        // gate that required one view would refuse the board's container.
        auto ok_proj = [&](const Mat& mat) {
                return mat.type == WeightType::INT8 ||
                       (mat.type == WeightType::INT4 && q4_inl_qkv) ||
                       (mat.type == WeightType::T3 && mat.cols % 8 == 0);
        };
        // The FFN gate/up pair takes int8, RGBA4 q4 (`Q4PairSwiglu4`), or
        // 2-bit ternary (`T3Pair` + `swiglu_pair2row_2d`).
        auto ok_w = [&](const Mat& mat) {
                return (mat.type == WeightType::INT8 && q8_inl_sw) ||
                       (mat.type == WeightType::INT4 && mat.fmt4 && q4_inl_gate) ||
                       (mat.type == WeightType::T3 && mat.cols % 8 == 0);
        };
        // A 2D residual add (wo, conv out_proj, FFN w2 chunks): carries both
        // q4 views, int8, and t3; 2-per-texel residuals (I16_2, BF16) use pair
        // kernels while 1-per-texel residuals (I24_1, F32) use single-row ones.
        auto ok_add = [&](const Mat& mat) {
                return (mat.type == WeightType::INT8 && q8_inl_ap) ||
                       (mat.type == WeightType::INT4 && q4_inl_w2) ||
                       (mat.type == WeightType::T3 && mat.cols % 8 == 0);
        };
        // The FFN shapes one layer's 2D path draws: a dense layer's, or -- on a
        // MoE container -- one expert's (the dense fields are empty there, and
        // every expert of every layer has to fit).
        auto ok_ffn = [&](const FfnMats& f) {
                if (f.w13 != nullptr) return false;
                if (m_.is_bicross()) {
                        if (!f.w1 || !f.w2) return false;
                        const bool up_ok = f.w1->type == WeightType::INT8 ||
                                           f.w1->type == WeightType::INT4 ||
                                           f.w1->type == WeightType::INT16;
                        if (!up_ok || !ok_add(*f.w2)) return false;
                        if ((f.width & 1) != 0) return false;
                        return true;
                }
                if (m_.ffn_chunked) {
                        if (!f.w1a || !f.w3a || !f.w1b || !f.w3b || !f.w2a || !f.w2b)
                                return false;
                        if (!ok_w(*f.w1a) || !ok_w(*f.w3a) || !ok_w(*f.w1b) ||
                            !ok_w(*f.w3b) || !ok_add(*f.w2a) || !ok_add(*f.w2b))
                                return false;
                        if ((m_.ffn_chunk & 1) != 0 || ((f.width - m_.ffn_chunk) & 1) != 0)
                                return false;
                } else {
                        if (!f.w1 || !f.w3 || !f.w2) return false;
                        if (!ok_w(*f.w1) || !ok_w(*f.w3) || !ok_add(*f.w2)) return false;
                        if ((f.width & 1) != 0) return false;
                }
                return true;
        };
        // A router is a projection like the others but not quantised the same
        // way: the packer keeps it at i16 (MiniMind3-MoE does), so its 2D form
        // is the i16 projection family and q8/q4 are the other two.
        auto ok_router = [&](const Mat& mat) {
                return mat.type == WeightType::INT16 || ok_proj(mat);
        };
        if (m_.is_moe()) {
                for (int l = 0; l < m_.layers; ++l) {
                        if ((size_t)l >= m_.router.size()) return false;
                        if (!ok_router(m_.router[l])) return false;
                        for (int e = 0; e < m_.experts; ++e)
                                if (!ok_ffn(ffn_mats(m_, l, e))) return false;
                }
        }
        for (int l = 0; l < m_.layers; ++l) {
                if (m_.is_conv(l)) {
                        // The conv block draws three PROJ stores and one paired
                        // residual add over the batch; all four matrices are
                        // through the 2D matvec family, and out_proj's row count
                        // must pair (its add writes two rows a texel).
                        if (!ok_proj(m_.conv_in_b[l]) || !ok_proj(m_.conv_in_c[l]) ||
                            !ok_proj(m_.conv_in_x[l]) || !ok_add(m_.conv_out[l]))
                                return false;
                        if ((m_.conv_out[l].rows & 1) != 0) return false;
                } else {
                        if (!ok_proj(m_.qkv[l]) || !ok_add(m_.wo[l])) return false;
                        if (gpu_.att_qkv_pair_ && !wf_can(m_.qkv[l].type, WStage::QkvPair))
                                return false;
                }
                if (!m_.is_moe() && !ok_ffn(ffn_mats(m_, l, -1))) return false;
                if (m_.is_bicross()) {
                        if ((size_t)l >= m_.bicross_q.size() || (size_t)l >= m_.bicross_gate.size())
                                return false;
                        if (!ok_router(m_.bicross_q[l]) || !ok_router(m_.bicross_gate[l]))
                                return false;
                }
                if (m_.has_head_gate() && !m_.head_gate_fused) {
                        if ((size_t)l >= m_.head_gate.size() || !ok_router(m_.head_gate[l]))
                                return false;
                }
        }
        return true;
}

// One layer's MoE FFN over a W x H batch.
//
// The router is one 2D projection, read back to the host (one row an expert at
// one row of the batch).  The batch is then split by its argmax into per-expert
// buckets, and because a 2D draw always covers a whole rectangle, the residual
// stream and the FFN input are permuted so that a bucket is a contiguous row
// range: the buckets' row ranges are disjoint, so every expert's FFN -- and its
// two residual adds, chunk by chunk -- draws only over its own rows and no
// mask is needed.  The result is permuted back into the layer's residual.
//
// The rows are *reordered*, never recomputed: an expert reads the same q16
// activation, the same weights and accumulates in the same order the serial
// loop would, so the logits are the serial routed path's bytes (perm_row_2d is
// a raw texel copy, which is what keeps that true for a packed residual too).
void Session::ffn_moe_2d(int l, GLuint xbf, Target* cur, int H, int n){
        const int E = m_.experts;
        const vector<float> gate = gpu_.matvec_from_2d(m_.router[l], xbf, H, n,
                                                       gpu_.p2d_router());
        vector<int> route((size_t)n, 0), order, off((size_t)E, 0), cnt((size_t)E, 0);
        order.reserve((size_t)n);
        for (int b = 0; b < n; ++b) {
                const vector<float> g(gate.begin() + (size_t)b * E,
                                      gate.begin() + (size_t)(b + 1) * E);
                route[(size_t)b] = pick_expert(g);
        }
        // Bucket in the batch's own order inside a bucket, so the permutation is
        // a function of the routes alone (a stable order keeps a replay of the
        // same batch byte-identical, which the gates rely on).
        for (int e = 0; e < E; ++e) {
                off[(size_t)e] = (int)order.size();
                for (int b = 0; b < n; ++b)
                        if (route[(size_t)b] == e) order.push_back(b);
                cnt[(size_t)e] = (int)order.size() - off[(size_t)e];
        }
        static const bool moe_dump = getenv("MOE_DUMP") != nullptr;
        if (moe_dump) {
                cerr << "MOE2D l=" << l << " H=" << H << " n=" << n;
                for (int b = 0; b < n; ++b) cerr << " r" << b << "=" << route[(size_t)b];
                cerr << "\n";
        }
        vector<int> back((size_t)n);
        for (int j = 0; j < n; ++j) back[(size_t)order[(size_t)j]] = j;
        const int tw_res = cur->w;
        const int tw_act = x_texels(m_.dim, gpu_.act_fmt_);
        Target& res0 = gpu_.p2d_hc_a();
        Target& res1 = gpu_.p2d_hc_b();
        gpu_.permute_rows_2d(cur->tex, res0, tw_res, H, n, order.data());
        gpu_.permute_rows_2d(xbf, gpu_.p2d_bf_c(), tw_act, H, n, order.data());
        const int hs = m_.hid_shift(l);
        for (int e = 0; e < E; ++e) {
                if (cnt[(size_t)e] <= 0) continue;
                if (g_stop) return;
                const FfnMats f = ffn_mats(m_, l, e);
                GLuint ha = 0, hb = 0;
                if (m_.ffn_chunked) {
                        gpu_.ffn_split_chunked_2d(*f.w1a, *f.w3a, *f.w1b, *f.w3b,
                                                  gpu_.p2d_bf_c().tex, m_.ffn_chunk,
                                                  f.width - m_.ffn_chunk, H,
                                                  cnt[(size_t)e], ha, hb, hs, off[(size_t)e]);
                        gpu_.matvec_add_2d(*f.w2a, ha, res0.tex, res1, gpu_.ffn_fmt_,
                                           H, cnt[(size_t)e], off[(size_t)e]);
                        gpu_.matvec_add_2d(*f.w2b, hb, res1.tex, res0, gpu_.ffn_fmt_,
                                           H, cnt[(size_t)e], off[(size_t)e]);
                } else {
                        ha = gpu_.ffn_split_2d(*f.w1, *f.w3, gpu_.p2d_bf_c().tex, f.width,
                                               H, cnt[(size_t)e], hs, off[(size_t)e]);
                        gpu_.matvec_add_2d(*f.w2, ha, res0.tex, res1, gpu_.ffn_fmt_,
                                           H, cnt[(size_t)e], off[(size_t)e]);
                }
        }
        if (g_stop) return;
        gpu_.permute_rows_2d((m_.ffn_chunked ? res0 : res1).tex, *cur, tw_res, H, n,
                             back.data());
}

GLuint Session::step_2d_final_xf(const vector<int>& toks, int pos0, bool want_final) {
        if (pos0 == 0 && (m_.has_canon() || m_.has_ngram())) zero_conv_state();
        const int n = (int)toks.size();
        const int H = prefill_2d_size();
        vector<vector<float>> xs(n);
        for (int b = 0; b < n; ++b) xs[b] = embedding(toks[b]);
        gpu_.upload_hidden_2d(xs, H);
        Target* cur = &gpu_.p2d_h_a();
        Target* nxt = &gpu_.p2d_h_b();
        for (int l = 0; l < m_.layers; ++l) {
                if (g_stop) return 0;
                if (m_.has_ngram() && l == m_.haidass.ngram_insert_after) {
                        vector<vector<float>> deltas((size_t)n);
                        for (int b = 0; b < n; ++b) deltas[(size_t)b] = ngram_delta(toks[(size_t)b]);
                        gpu_.res_add_vec_2d(cur->tex, deltas, H, n, *nxt);
                        std::swap(cur, nxt);
                }
                GLuint xb = gpu_.rmsnorm_2d(cur->tex, gpu_.rms_att_tex_[l], H, n, gpu_.p2d_xb_);
                if (m_.is_conv(l)) {
                        // The hybrid's conv block replaces attention: in_proj,
                        // the gate, the causal convolution over the batch axis
                        // and out_proj, with the state rotated by the batch.
                        gpu_.conv_block_2d(m_.conv_in_b[l], m_.conv_in_c[l],
                                           m_.conv_in_x[l], m_.conv_out[l],
                                           xb, cur->tex, l, H, n, *nxt);
                        std::swap(cur, nxt);
                } else {
                        GLuint attn = gpu_.attention_block_2d(m_.qkv[l], xb, l, pos0, n, H,
                                                              (m_.has_head_gate() && !m_.head_gate_fused) ? &m_.head_gate[l] : nullptr);
                        if (lora_active_ && gpu_.lora_has(l, 3)) {
                                gpu_.lora_add_residual_2d(l, 3, attn, cur->tex, *nxt,
                                                          gpu_.act_fmt_, H, n);
                                std::swap(cur, nxt);
                        }
                        gpu_.matvec_add_2d(m_.wo[l], attn, cur->tex, *nxt, gpu_.act_fmt_, H, n);
                        std::swap(cur, nxt);
                }
                GLuint xbf = gpu_.rmsnorm_2d(cur->tex, gpu_.rms_ffn_tex_[l], H, n, gpu_.p2d_xb_);
                if (m_.is_moe()) {
                        // Routed per position, so the batch is bucketed by
                        // expert instead of one draw covering all rows; the
                        // residual it leaves behind is cur's own, so no swap.
                        ffn_moe_2d(l, xbf, cur, H, n);
                        continue;
                }
                const FfnMats f = ffn_mats(m_, l, -1);
                const int hs = m_.hid_shift(l);
                if (m_.is_bicross()) {
                        GLuint hffn = run_bicross_gpu_2d(*f.w1, l, xbf, H, n,
                                                         bicross_fuse_ok(*f.w1));
                        gpu_.matvec_add_2d(*f.w2, hffn, cur->tex, *nxt, gpu_.ffn_fmt_, H, n);
                        std::swap(cur, nxt);
                } else if (m_.ffn_chunked) {
                        GLuint ha, hb;
                        gpu_.ffn_split_chunked_2d(*f.w1a, *f.w3a, *f.w1b, *f.w3b, xbf,
                                                  m_.ffn_chunk, f.width - m_.ffn_chunk, H, n,
                                                  ha, hb, hs);
                        gpu_.matvec_add_2d(*f.w2a, ha, cur->tex, *nxt, gpu_.ffn_fmt_, H, n);
                        std::swap(cur, nxt);
                        gpu_.matvec_add_2d(*f.w2b, hb, cur->tex, *nxt, gpu_.ffn_fmt_, H, n);
                        std::swap(cur, nxt);
                } else {
                        GLuint hffn = (lora_active_ && (gpu_.lora_has(l, 4) || gpu_.lora_has(l, 5)))
                                    ? gpu_.lora_ffn_split_2d(*f.w1, *f.w3, xbf, l, f.width, H, n, hs)
                                    : gpu_.ffn_split_2d(*f.w1, *f.w3, xbf, f.width, H, n, hs);
                        if (lora_active_ && gpu_.lora_has(l, 6)) {
                                gpu_.lora_add_residual_2d(l, 6, hffn, cur->tex, *nxt,
                                                          gpu_.ffn_fmt_, H, n);
                                std::swap(cur, nxt);
                        }
                        gpu_.matvec_add_2d(*f.w2, hffn, cur->tex, *nxt, gpu_.ffn_fmt_, H, n);
                        std::swap(cur, nxt);
                }
        }
        if (g_stop || !want_final) return 0;
        return gpu_.rmsnorm_2d(cur->tex, gpu_.rms_final_tex_, H, n, gpu_.xf_, n - 1);
}

// Long context: the sequence is cut into `att_nseg_` KV/VS slices, and a 2D
// batch writes exactly one of them -- its rows go into one cache texture, at
// the offset inside that slice, and the attention it runs scans every slice up
// to that one.  So a group that crosses a boundary is two batches, split where
// the slice changes.  A single-slice session (the shipped layout) gets one run
// covering the whole group.
vector<std::pair<int, int>> Session::p2d_runs(int pos0, int n) const {
        vector<std::pair<int, int>> out;
        int done = 0;
        while (done < n) {
                const int at = pos0 + done;
                const int room = gpu_.att_seg_len() - gpu_.att_seg_off(at);
                out.push_back({done, std::min(n - done, room > 0 ? room : 1)});
                done += out.back().second;
        }
        return out;
}

vector<float> Session::step_2d(const vector<int>& toks, int pos0, bool want_logits) {
        const int n = (int)toks.size();
        if (n < 2 || !prefill_2d_ok()) {
                vector<float> lg;
                for (int b = 0; b < n; ++b)
                        lg = step(toks[b], pos0 + b, want_logits && b + 1 == n);
                return lg;
        }
        const vector<std::pair<int, int>> runs = p2d_runs(pos0, n);
        vector<float> lg;
        for (size_t i = 0; i < runs.size(); ++i) {
                const int off = runs[i].first, len = runs[i].second;
                const bool last = (i + 1 == runs.size());
                if (len < 2) {
                        // One position left in the slice: the serial step.  A 2D
                        // batch is two rows at least, and the split is arithmetic,
                        // not a policy -- writing that row 2D would mean a batch of
                        // one, which no 2D kernel was measured as.
                        for (int b = 0; b < len; ++b)
                                lg = step(toks[off + b], pos0 + off + b, want_logits && last);
                        if (g_stop) return {};
                        continue;
                }
                const vector<int> sub(toks.begin() + off, toks.begin() + off + len);
                GLuint xf = step_2d_final_xf(sub, pos0 + off, want_logits && last);
                if (g_stop) return {};
                if (want_logits && last) {
                        if (!xf) return {};
                        return gpu_.logits_from(m_.logits_tiles, xf);
                }
        }
        return lg;
}

bool Session::precompile_wanted() const {
        const char* v = getenv("PRECOMPILE");
        if (v && *v) return strcmp(v, "0") != 0;
        return prefill_2d_ok() || lora_active_;
}

void Session::precompile_programs(bool need_decode) {
        if (m_.is_rwkv()) {
                if (!precompile_wanted()) return;
                const bool want_dec = need_decode && rwkv_gpu_;
                const bool want_bat = prefill_batch_ok();
                if (!want_dec && !want_bat) return;
                const auto t0 = Clock::now();
                const size_t n0 = gpu_.program_count();
                ProgressScope prog("shaders", "prg");
                gpu_.precompile_rwkv(m_, want_dec, want_bat, rwkv_wkv_cpu_, rwkv_de_);
                gpu_.precompile_logits(m_.logits_tiles);
                const size_t compiled = gpu_.program_count() - n0;
                const double ms = elapsed_ms(t0, Clock::now());
                if (getenv("TIMING") || getenv("SHADER_TIME"))
                        cerr << "PRECOMPILE rwkv programs=" << compiled
                             << " (total=" << gpu_.program_count() << ")"
                             << " ms=" << ms << "\n";
#ifdef __GLIBC__
                malloc_trim(0);
#endif
                return;
        }
        if (m_.is_encdec() || !precompile_wanted()) return;
        const auto t0 = Clock::now();
        const size_t n0 = gpu_.program_count();
        ProgressScope prog("shaders", "prg");

        if (prefill_2d_ok()) {
                const int H = prefill_2d_size();
                gpu_.precompile_rmsnorm(true);
                bool did_attn = false, did_conv = false;
                for (int l = 0; l < m_.layers; ++l) {
                        if (m_.is_conv(l)) {
                                gpu_.precompile_matvec_to(m_.conv_in_b[l], true);
                                gpu_.precompile_matvec_to(m_.conv_in_c[l], true);
                                gpu_.precompile_matvec_to(m_.conv_in_x[l], true);
                                if (!did_conv) { gpu_.precompile_conv(true); did_conv = true; }
                                gpu_.precompile_matvec_add(m_.conv_out[l], gpu_.act_fmt_, true);
                        } else {
                                gpu_.precompile_qkv(m_.qkv[l], true);
                                if (!did_attn) { gpu_.precompile_attention(H); did_attn = true; }
                                gpu_.precompile_matvec_add(m_.wo[l], gpu_.act_fmt_, true);
                        }
                        if (m_.is_bicross()) {
                                const FfnMats f = ffn_mats(m_, l, -1);
                                gpu_.precompile_matvec_to(m_.bicross_q[l], true);
                                gpu_.precompile_matvec_to(m_.bicross_gate[l], true);
                                const bool fused = f.w1 && bicross_fuse_ok(*f.w1);
                                if (fused) {
                                        if (f.w1->type == WeightType::INT8)
                                                gpu_.x_q8_ffn_mulgate(f.width, f.w1->cols,
                                                                      f.w1->has_row_scale(), true);
                                        else if (f.w1->type == WeightType::INT4)
                                                gpu_.x_q4_ffn_mulgate(f.width, f.w1->cols,
                                                                      f.w1->fmt4, true);
                                        else if (f.w1->type == WeightType::INT16)
                                                gpu_.x_i16_ffn_mulgate(f.width, f.w1->cols, true);
                                } else if (f.w1) {
                                        gpu_.precompile_matvec_to(*f.w1, true);
                                }
                                if (f.w2) gpu_.precompile_matvec_add(*f.w2, gpu_.ffn_fmt_, true);
                        } else if (m_.is_moe()) {
                                gpu_.precompile_matvec_to(m_.router[l], true);
                                gpu_.precompile_perm_row_2d(x_texels(m_.dim, gpu_.res_fmt_), H);
                                gpu_.precompile_perm_row_2d(x_texels(m_.dim, gpu_.act_fmt_), H);
                                const int hs = m_.hid_shift(l);
                                for (int e = 0; e < m_.experts; ++e) {
                                        const FfnMats f = ffn_mats(m_, l, e);
                                        if (m_.ffn_chunked) {
                                                gpu_.precompile_ffn_2d(*f.w1a, *f.w3a, m_.ffn_chunk, hs);
                                                gpu_.precompile_ffn_2d(*f.w1b, *f.w3b, f.width - m_.ffn_chunk, hs);
                                                gpu_.precompile_matvec_add(*f.w2a, gpu_.ffn_fmt_, true);
                                                gpu_.precompile_matvec_add(*f.w2b, gpu_.ffn_fmt_, true);
                                        } else {
                                                gpu_.precompile_ffn_2d(*f.w1, *f.w3, f.width, hs);
                                                gpu_.precompile_matvec_add(*f.w2, gpu_.ffn_fmt_, true);
                                        }
                                }
                        } else {
                                const FfnMats f = ffn_mats(m_, l, -1);
                                const int hs = m_.hid_shift(l);
                                if (m_.ffn_chunked) {
                                        gpu_.precompile_ffn_2d(*f.w1a, *f.w3a, m_.ffn_chunk, hs);
                                        gpu_.precompile_ffn_2d(*f.w1b, *f.w3b, f.width - m_.ffn_chunk, hs);
                                        gpu_.precompile_matvec_add(*f.w2a, gpu_.ffn_fmt_, true);
                                        gpu_.precompile_matvec_add(*f.w2b, gpu_.ffn_fmt_, true);
                                } else {
                                        if (lora_active_ && (gpu_.lora_has(l, 4) || gpu_.lora_has(l, 5))) {
                                                gpu_.precompile_matvec_to(*f.w1, true);
                                                gpu_.precompile_matvec_to(*f.w3, true);
                                        } else {
                                                gpu_.precompile_ffn_2d(*f.w1, *f.w3, f.width, hs);
                                        }
                                        gpu_.precompile_matvec_add(*f.w2, gpu_.ffn_fmt_, true);
                                }
                        }
                }
        }

        if (need_decode && exec_plan_.valid) {
                bool did_rms = false, did_attn = false, did_conv = false, did_skip = false;
                int cur_layer = -1;
                const bool pre_dense_h2 = [&]() {
                        if (env_zero("RES_H2") || gpu_.lora_active_) return false;
                        if (gpu_.res_pack_ || gpu_.act_fmt_ != XFormat::I16_2 ||
                            gpu_.res_fmt_ != XFormat::I24_1 || gpu_.ffn_fmt_ != XFormat::I16_2)
                                return false;
                        if ((m_.dim % 2) != 0 || m_.is_moe() || m_.is_bicross()) return false;
                        for (const ExecOp& op : exec_plan_.ops) {
                                switch (op.kind) {
                                    case ExecOpKind::RmsNorm:
                                    case ExecOpKind::NgramAdd:
                                    case ExecOpKind::Attention:
                                        break;
                                    case ExecOpKind::MatvecAdd: {
                                        const Mat* mat = nullptr;
                                        if (op.mat_role == MatRole::Wo) mat = &m_.wo[op.layer];
                                        else {
                                                const FfnMats f = ffn_mats(m_, op.layer, -1);
                                                mat = (op.mat_role == MatRole::W2a) ? f.w2a
                                                    : (op.mat_role == MatRole::W2b) ? f.w2b : f.w2;
                                        }
                                        if (!mat) return false;
                                        if (!(mat->type == WeightType::INT8 ||
                                              (mat->type == WeightType::INT4 && mat->fmt4)))
                                                return false;
                                        break;
                                    }
                                    case ExecOpKind::FfnDense: {
                                        if (op.ffn_path != FfnPath::SplitFusedGateInt4 &&
                                            op.ffn_path != FfnPath::SplitFusedGateInt8)
                                                return false;
                                        if ((op.width % 4) != 0) return false;
                                        const FfnMats f = ffn_mats(m_, op.layer, -1);
                                        if (!f.w1 || !f.w3) return false;
                                        if (op.ffn_path == FfnPath::SplitFusedGateInt4 &&
                                            (!f.w1->fmt4 || !f.w3->fmt4))
                                                return false;
                                        break;
                                    }
                                    case ExecOpKind::FfnSplitChunked: {
                                        if (op.ffn_path != FfnPath::ChunkedFusedGateInt4 &&
                                            op.ffn_path != FfnPath::ChunkedFusedGateInt8)
                                                return false;
                                        if ((op.n1 % 4) != 0 || (op.n2 % 4) != 0) return false;
                                        const FfnMats f = ffn_mats(m_, op.layer, -1);
                                        if (!f.w1a || !f.w3a || !f.w1b || !f.w3b) return false;
                                        if (op.ffn_path == FfnPath::ChunkedFusedGateInt4 &&
                                            (!f.w1a->fmt4 || !f.w3a->fmt4 || !f.w1b->fmt4 || !f.w3b->fmt4))
                                                return false;
                                        break;
                                    }
                                    case ExecOpKind::ConvSkipCopy:
                                    case ExecOpKind::ConvBlock:
                                    case ExecOpKind::PickExpert:
                                    case ExecOpKind::FfnMergedSwiglu:
                                    case ExecOpKind::MatvecAddMerged:
                                    case ExecOpKind::BicrossFfn:
                                        return false;
                                }
                        }
                        return true;
                }();
                const bool prev_h2 = gpu_.res_h2_;
                if (pre_dense_h2) gpu_.res_h2_ = true;
                struct RestorePreH2 { GPU& g; bool v; ~RestorePreH2() { g.res_h2_ = v; } } restore_pre_h2{gpu_, prev_h2};
                int fixed_e = -1;
                for (const ExecOp& op : exec_plan_.ops) {
                        if (op.layer != cur_layer) {
                                cur_layer = op.layer;
                                fixed_e = -1;
                        }
                        auto for_expert_or_dense = [&](auto&& fn) {
                                if (!op.uses_expert) { fn(-1); return; }
                                if (fixed_e >= 0) { fn(fixed_e); return; }
                                for (int e = 0; e < m_.experts; ++e) fn(e);
                        };
                        switch (op.kind) {
                            case ExecOpKind::RmsNorm:
                                if (!did_rms) { gpu_.precompile_rmsnorm(false); did_rms = true; }
                                break;
                            case ExecOpKind::NgramAdd:
                                break;
                            case ExecOpKind::ConvSkipCopy:
                                if (!did_skip) { gpu_.precompile_conv_skip(); did_skip = true; }
                                break;
                            case ExecOpKind::ConvBlock:
                                gpu_.precompile_matvec_to(m_.conv_in_b[op.layer], false);
                                gpu_.precompile_matvec_to(m_.conv_in_c[op.layer], false);
                                gpu_.precompile_matvec_to(m_.conv_in_x[op.layer], false);
                                if (!did_conv) { gpu_.precompile_conv(false); did_conv = true; }
                                gpu_.precompile_matvec_add(m_.conv_out[op.layer], gpu_.act_fmt_, false);
                                break;
                            case ExecOpKind::Attention:
                                gpu_.precompile_qkv(m_.qkv[op.layer], false);
                                if (!did_attn) { gpu_.precompile_attention(0); did_attn = true; }
                                break;
                            case ExecOpKind::MatvecAdd:
                                if (op.mat_role == MatRole::Wo) {
                                        gpu_.precompile_matvec_add(m_.wo[op.layer], op.in_fmt, false);
                                } else {
                                        for_expert_or_dense([&](int e) {
                                                const FfnMats f = ffn_mats(m_, op.layer, e);
                                                const Mat* mat = (op.mat_role == MatRole::W2a) ? f.w2a
                                                               : (op.mat_role == MatRole::W2b) ? f.w2b : f.w2;
                                                if (mat) gpu_.precompile_matvec_add(*mat, op.in_fmt, false, false);
                                        });
                                }
                                break;
                            case ExecOpKind::PickExpert:
                                if (op.fixed_expert >= 0) fixed_e = op.fixed_expert;
                                else gpu_.precompile_matvec_to(m_.router[op.layer], false);
                                break;
                            case ExecOpKind::FfnMergedSwiglu:
                                for_expert_or_dense([&](int e) {
                                        const FfnMats f = ffn_mats(m_, op.layer, e);
                                        if (f.w1a && f.w2a)
                                                gpu_.precompile_ffn_merged(
                                                    *f.w1a, *f.w2a, op.n1, op.n2, op.hs, gpu_.ffn_fmt_,
                                                    f.w1a->has_row_scale(), f.w2a->has_row_scale());
                                });
                                break;
                            case ExecOpKind::MatvecAddMerged:
                                break;  // precompiled with FfnMergedSwiglu
                            case ExecOpKind::FfnSplitChunked:
                                for_expert_or_dense([&](int e) {
                                        const FfnMats f = ffn_mats(m_, op.layer, e);
                                        auto one = [&](const Mat* w1, const Mat* w3, int n) {
                                                if (!w1 || !w3) return;
                                                switch (op.ffn_path) {
                                                    case FfnPath::ChunkedT3Pair:
                                                        gpu_.precompile_ffn_t3_pair(*w1, n, op.hs);
                                                        break;
                                                    case FfnPath::ChunkedFusedGateInt8:
                                                    case FfnPath::ChunkedFusedGateInt4:
                                                        gpu_.precompile_ffn_fused_gate(*w1, *w3, n, op.hs);
                                                        break;
                                                    case FfnPath::ChunkedPair:
                                                        gpu_.precompile_ffn_pair(*w1, *w3, n, op.hs);
                                                        break;
                                                    case FfnPath::ChunkedSerial:
                                                        gpu_.precompile_ffn_serial(*w1, *w3, n, op.hs);
                                                        break;
                                                    case FfnPath::None:
                                                    case FfnPath::Merged:
                                                    case FfnPath::BicrossFused:
                                                    case FfnPath::BicrossSplit:
                                                    case FfnPath::SplitFusedGateInt8:
                                                    case FfnPath::SplitFusedGateInt4:
                                                    case FfnPath::SplitPair:
                                                    case FfnPath::SplitSerial:
                                                    case FfnPath::FusedW13Pair:
                                                    case FfnPath::FusedW13Serial:
                                                        break;
                                                }
                                        };
                                        one(f.w1a, f.w3a, op.n1);
                                        one(f.w1b, f.w3b, op.n2);
                                });
                                break;
                            case ExecOpKind::FfnDense:
                                for_expert_or_dense([&](int e) {
                                        const FfnMats f = ffn_mats(m_, op.layer, e);
                                        switch (op.ffn_path) {
                                            case FfnPath::SplitFusedGateInt8:
                                            case FfnPath::SplitFusedGateInt4:
                                                gpu_.precompile_ffn_fused_gate(*f.w1, *f.w3, op.width, op.hs);
                                                break;
                                            case FfnPath::SplitPair:
                                                if (f.w1 && f.w3)
                                                        gpu_.precompile_ffn_pair(*f.w1, *f.w3, op.width, op.hs);
                                                break;
                                            case FfnPath::SplitSerial:
                                                if (f.w1 && f.w3)
                                                        gpu_.precompile_ffn_serial(*f.w1, *f.w3, op.width, op.hs);
                                                break;
                                            case FfnPath::FusedW13Pair:
                                                if (f.w13)
                                                        gpu_.precompile_ffn_fused_w13(*f.w13, op.width, op.hs, true);
                                                break;
                                            case FfnPath::FusedW13Serial:
                                                if (f.w13)
                                                        gpu_.precompile_ffn_fused_w13(*f.w13, op.width, op.hs, false);
                                                break;
                                            case FfnPath::None:
                                            case FfnPath::Merged:
                                            case FfnPath::ChunkedT3Pair:
                                            case FfnPath::ChunkedFusedGateInt8:
                                            case FfnPath::ChunkedFusedGateInt4:
                                            case FfnPath::ChunkedPair:
                                            case FfnPath::ChunkedSerial:
                                            case FfnPath::BicrossFused:
                                            case FfnPath::BicrossSplit:
                                                break;
                                        }
                                });
                                break;
                            case ExecOpKind::BicrossFfn:
                                for_expert_or_dense([&](int e) {
                                        const FfnMats f = ffn_mats(m_, op.layer, e);
                                        if (!f.w1) return;
                                        if (op.ffn_path == FfnPath::BicrossFused) {
                                                if (f.w1->type == WeightType::INT8)
                                                        gpu_.x_q8_ffn_mulgate(op.width, f.w1->cols,
                                                                              f.w1->has_row_scale(), false);
                                                else if (f.w1->type == WeightType::INT4)
                                                        gpu_.x_q4_ffn_mulgate(op.width, f.w1->cols,
                                                                              f.w1->fmt4, false);
                                                else if (f.w1->type == WeightType::INT16)
                                                        gpu_.x_i16_ffn_mulgate(op.width, f.w1->cols, false);
                                        }
                                });
                                break;
                        }
                }
        }

        if (lora_active_) gpu_.precompile_lora(m_, prefill_2d_ok());
        if (!m_.logits_tiles.empty()) gpu_.precompile_logits(m_.logits_tiles);
        prog.end();

        if (getenv("SHADER_TIME")) {
                const size_t n1 = gpu_.program_count();
                fprintf(stderr, "STARTUP %7.1f ms  precompiled %zu programs (+%zu in %.1f ms)\n",
                        run_time_ms(), n1, n1 - n0, elapsed_ms(t0, Clock::now()));
        }
#ifdef __GLIBC__
        malloc_trim(0);
#endif
}

int Session::group_size() const {
        return prefill_2d_ok() ? prefill_2d_size() : 0;
}

bool Session::group_ok() const {
        return prefill_2d_ok();
}

vector<float> Session::step_group(const vector<int>& toks, int pos0, bool want_logits){
        const int n = (int)toks.size();
        if (n >= 2 && prefill_2d_ok())
                return step_2d(toks, pos0, want_logits);
        vector<float> lg;
        for (int b = 0; b < n; ++b)
            lg = step(toks[b], pos0 + b, want_logits && b + 1 == n);
        return lg;
}
