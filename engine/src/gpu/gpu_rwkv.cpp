// The RWKV-7 (Goose) fused GPU layer loop (docs/rwkv7.md).
//
// All elementwise ops, residual stream, constant vectors, token-shift states,
// and WKV7 recurrence travel as bit-cast IEEE-754 float32 (XFormat::F32, native
// ESSL 3.00 via link_program's es3ify), matching the host f32 reference with no
// fixed-point grid or rail clamp.  The only host read-back is the final
// residual, once per token (Session::forward_gpu_rwkv).  The GLSL is in
// shaders_rwkv.cpp (rwkv_* builders); this file is the driver.
//
// When the driver offers no ESSL 3.00, Session falls back to the ES2 CPU loop.

#include "gpu/gpu.h"
#include "gpu_internal.h"
#include "shaders/shaders.h"
#include "core/xformat.h"
#include "core/deepembed.h"
#include "core/model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

void GPU::init_rwkv_formats(int dim){
        rwkv_dim_ = dim;
        res_pack_ = false;
        layer_fast_finish_ = true;
        if (gpu_es3_ok()) {
                act_fmt_ = XFormat::F32;
                ffn_fmt_ = XFormat::F32;
                res_fmt_ = XFormat::F32;
                proj_fmt_ = XFormat::F32;
        } else {
                act_fmt_ = XFormat::I24_1;
                ffn_fmt_ = XFormat::I24_1;
                res_fmt_ = XFormat::I16_1;
                proj_fmt_ = XFormat::I24_1;
        }
}

void GPU::init_rwkv(const Model& m, bool de_active){
        const int dim = m.dim, L = m.layers, H = m.heads, hs = m.rwkv.head_size;
        init_rwkv_formats(dim);
        rwkv_layers_ = L; rwkv_heads_ = H; rwkv_hs_ = hs;
        rwkv_eps_ = m.rwkv.norm_eps > 0.0f ? m.rwkv.norm_eps : 1e-5f;
        rwkv_cur_ = 0; rwkv_have_vfirst_ = false;
        rwkv_de_gpu_ = false; rwkv_de_rank_ = 0;
        rwkv_de_s1_.clear(); rwkv_de_s2a_.clear(); rwkv_de_s2b_.clear();
        rwkv_de_s0a_.clear(); rwkv_de_s0b_.clear();
        rwkv_de_semb_ = 0; rwkv_de_semb_buf_.clear();

        // Low-rank widths (the t intermediates); uniform across layers, but take
        // the max so a ragged container cannot undersize a scratch target.
        // The channel-mix scratch is sized per *chunk*: act_sqrelu draws
        // out.w fragments, so a target as wide as the widest chunk would make
        // the narrow chunk's relu^2 as expensive as the wide one's.  With
        // split_rwkv's even cut the two widths are equal (as before); with
        // RWKV_CM_SPLIT=<rows> they are not, and this is what keeps the
        // narrow half's strips at its own width.
        int rwm = 0, ram = 0, rvm = 0, rgm = 0, cmwA = 0, cmwB = 0;
        bool cm_even = true;
        for (int l = 0; l < L; ++l) {
            rwm = std::max(rwm, m.rwkv_w1[l].rows);
            ram = std::max(ram, m.rwkv_a1[l].rows);
            if (l < (int)m.rwkv_v1.size()) rvm = std::max(rvm, m.rwkv_v1[l].rows);
            if (l < (int)m.rwkv_g1.size()) rgm = std::max(rgm, m.rwkv_g1[l].rows);
            if (m.ffn_chunked) {
                cmwA = std::max(cmwA, m.w1a[l].rows);
                cmwB = std::max(cmwB, m.w1b[l].rows);
                if ((m.w1a[l].rows & 1) || (m.w1b[l].rows & 1)) cm_even = false;
            } else {
                cmwA = std::max(cmwA, m.w1[l].rows);
                if (m.w1[l].rows & 1) cm_even = false;
            }
        }
        if (cmwB <= 0) cmwB = cmwA;
        rwkv_tmp_.assign(RT_COUNT, Target());
        auto mk = [&](RwkvTmp i, int w, int h = 1) { rwkv_tmp_[i] = make_target(w, h); };
        for (RwkvTmp i : {RT_XN, RT_XN2, RT_XR, RT_XW, RT_XK, RT_XV, RT_XA, RT_XG,
                          RT_R, RT_K, RT_KD, RT_V, RT_V2, RT_U, RT_DECAY,
                          RT_A, RT_G, RT_KK, RT_Y, RT_Y2, RT_RES, RT_RES2})
            mk(i, dim);
        mk(RT_TW, rwm); mk(RT_TW2, rwm); mk(RT_TA, ram); mk(RT_TV, rvm);
        mk(RT_TG, rgm); mk(RT_TG2, rgm);
        mk(RT_CMH, cmwA); mk(RT_CMH2, cmwA); mk(RT_CMH3, cmwB); mk(RT_CMH4, cmwB);
        // The DeepEmbed modulation targets are allocated only when DeepEmbed is
        // active: non-DE RWKV models and RWKV_DE=0 pay zero extra FBO/texture memory.
        if (de_active && m.has_de()) {
            mk(RT_DEMOD, cmwA);
            if (m.ffn_chunked) mk(RT_DEMOD2, cmwB);
            if (cmwA > 0 && (cmwA & 1) == 0) mk(RT_DEMOD_H2, cmwA / 2, 2);
            if (m.ffn_chunked && cmwB > 0 && (cmwB & 1) == 0) mk(RT_DEMOD2_H2, cmwB / 2, 2);
        }
        mk(RT_X6, dim, 6);
        if ((dim & 1) == 0) {
            mk(RT_U_H2, dim / 2, 2);
            mk(RT_U2_H2, dim / 2, 2);
            mk(RT_U3_H2, dim / 2, 2);
            mk(RT_G_H2, dim / 2, 2);
            mk(RT_R_H2, dim / 2, 2);
            mk(RT_K_H2, dim / 2, 2);
            mk(RT_V_H2, dim / 2, 2);
            mk(RT_V2_H2, dim / 2, 2);
            mk(RT_VFIRST_H2, dim / 2, 2);
            mk(RT_DECAY_H2, dim / 2, 2);
            mk(RT_A_H2, dim / 2, 2);
            mk(RT_RES_H2, dim / 2, 2);
            mk(RT_RES2_H2, dim / 2, 2);
        }
        if (rwm > 0 && (rwm & 1) == 0) mk(RT_TW_H2, rwm / 2, 2);
        if (ram > 0 && (ram & 1) == 0) mk(RT_TA_H2, ram / 2, 2);
        if (rvm > 0 && (rvm & 1) == 0) mk(RT_TV_H2, rvm / 2, 2);
        if (rgm > 0 && (rgm & 1) == 0) mk(RT_TG_H2, rgm / 2, 2);
        if (cmwA > 0 && (cmwA & 1) == 0) mk(RT_CMH_H2, cmwA / 2, 2);
        if (cmwB > 0 && (cmwB & 1) == 0) mk(RT_CMH3_H2, cmwB / 2, 2);
        mk(RT_LNSTAT, 2); mk(RT_GNSTAT, H, 2);
        mk(RT_L2STAT, H); mk(RT_RK, H); mk(RT_SA, H * hs);

        rwkv_state_.assign((size_t)L * 2, Target());
        // Two token-shift textures per layer and kind: slot 0 is the one the
        // copy form uses (RWKV_SHIFT_PP off, the default), and the pair is the
        // ping-pong that lets the norm write the shift directly (docs/test-hooks).
        rwkv_shift_.assign((size_t)L * 4, Target());
        for (int l = 0; l < L; ++l) {
            for (int b = 0; b < 2; ++b)
                rwkv_state_[(size_t)l * 2 + b] = make_target(hs, H * hs);
            for (int k = 0; k < 2; ++k)
                for (int p = 0; p < 2; ++p)
                    rwkv_shift_[(size_t)l * 4 + (size_t)k * 2 + (size_t)p] = make_target(dim, 1);
        }
        rwkv_vfirst_ = make_target(dim, 1);
        rwkv_x0_ = make_target(dim, 1);
        // upload_hidden's staging texture: init_persistent makes it on the
        // transformer fused path, which RWKV does not run.
        const int rw = x_texels(dim, res_fmt_);
        hidden_in_ = make_texture(rw, 1, nullptr);
        hidden_in_w_ = rw;
        hidden_in_h_ = 1;
        clear_rwkv_state();

        // Per-layer constant vectors, packed as bit-cast F32.  The multi-row ones
        // (lerp 6, scale 3, the norm affines 2) are 2D dim x rows textures so the
        // WIDTH is always dim <= VC4's GL_MAX_TEXTURE_SIZE=2048.
        if (dim > max_target_dim_) {
            cerr << "RWKV GPU: dim " << dim << " exceeds the GL target limit "
                 << max_target_dim_ << "; the fused path needs dim <= that\n";
            exit(1);
        }
        auto up = [&](const float* p, int n) {
            vector<uint8_t> data = x_pack(p, n, XFormat::F32);
            return make_texture(n, 1, data.data());
        };
        auto up2 = [&](const float* p, int rows) {
            vector<uint8_t> data = x_pack(p, dim * rows, XFormat::F32);
            return make_texture(dim, rows, data.data());
        };
        rwkv_const_.assign((size_t)L * RC_COUNT, 0);
        for (int l = 0; l < L; ++l) {
            const size_t b6 = (size_t)l * 6 * dim, b3 = (size_t)l * 3 * dim, b2 = (size_t)l * 2 * dim;
            rwkv_const_[(size_t)l * RC_COUNT + RC_LERP]     = up2(m.rwkv_lerp.data() + b6, 6);
            rwkv_const_[(size_t)l * RC_COUNT + RC_W0]       = up(m.rwkv_bias.data() + b3, dim);
            rwkv_const_[(size_t)l * RC_COUNT + RC_A0]       = up(m.rwkv_bias.data() + b3 + dim, dim);
            rwkv_const_[(size_t)l * RC_COUNT + RC_V0]       = up(m.rwkv_bias.data() + b3 + 2 * dim, dim);
            rwkv_const_[(size_t)l * RC_COUNT + RC_SCALE]    = up2(m.rwkv_scale.data() + b3, 3);
            rwkv_const_[(size_t)l * RC_COUNT + RC_ATTNorm]  = up2(m.rwkv_att_norm.data() + b2, 2);
            rwkv_const_[(size_t)l * RC_COUNT + RC_ATTNorm2] = up2(m.rwkv_att_norm_2.data() + b2, 2);
            rwkv_const_[(size_t)l * RC_COUNT + RC_LNX]      = up2(m.rwkv_ln_x.data() + b2, 2);
            rwkv_const_[(size_t)l * RC_COUNT + RC_CMLERP]   = up(m.rwkv_cm_lerp.data() + (size_t)l * dim, dim);
        }

        // GPU DeepEmbed (RWKV_DE_GPU, default on): upload per-layer s1/s2 as
        // per-row q8r (1.5 MB CMA total at 0.1B vs 5.9 MB f32), s0 as exact F32
        // (0.15 MB), and one persistent F32 semb texture updated once per token
        // before Layer 0.  Eliminates all 12 mid-layer host syncs / read-backs.
        const bool de_gpu_ok = de_active && m.has_de() && !env_zero("RWKV_DE_GPU") &&
                               m.de.rank > 0 && (m.de.rank % 4) == 0 && (dim % 4) == 0 &&
                               cm_even && L * m.de.rank <= max_target_dim_;
        if (de_gpu_ok) {
            const int rank = m.de.rank, hidden = m.hidden;
            rwkv_de_gpu_ = true;
            rwkv_de_rank_ = rank;
            mk(RT_DEPROJ_H2, rank / 2, 2);
            mk(RT_DESS_H2, rank / 2, 2);
            rwkv_de_s1_.resize((size_t)L);
            rwkv_de_s2a_.resize((size_t)L);
            rwkv_de_s0a_.assign((size_t)L, 0);
            if (m.ffn_chunked) {
                rwkv_de_s2b_.resize((size_t)L);
                rwkv_de_s0b_.assign((size_t)L, 0);
            }
            auto upload_de_q8r = [&](const float* src, int rows, int cols, bool transpose) -> Mat {
                Mat w;
                w.rows = rows; w.cols = cols;
                w.type = WeightType::INT8;
                w.prebiased = false;
                w.q8.resize((size_t)rows * cols);
                vector<float> rs((size_t)rows, 0.0f);
                float unit = 0.0f;
                for (int r = 0; r < rows; ++r) {
                    float mx = 0.0f;
                    for (int c = 0; c < cols; ++c) {
                        const float v = transpose ? src[(size_t)c * rows + r] : src[(size_t)r * cols + c];
                        mx = std::max(mx, fabsf(v));
                    }
                    const float sr = mx / 127.0f;
                    rs[(size_t)r] = sr;
                    unit = std::max(unit, sr);
                }
                if (unit <= 0.0f) unit = 1e-30f;
                w.scale = unit;
                w.row_scale.resize((size_t)rows);
                for (int r = 0; r < rows; ++r) {
                    const float sr = rs[(size_t)r];
                    w.row_scale[(size_t)r] = sr / unit;
                    const float inv = sr > 0.0f ? (1.0f / sr) : 0.0f;
                    for (int c = 0; c < cols; ++c) {
                        const float v = transpose ? src[(size_t)c * rows + r] : src[(size_t)r * cols + c];
                        long q = lrintf(v * inv);
                        w.q8[(size_t)r * cols + c] = (int8_t)std::max(-127L, std::min(127L, q));
                    }
                }
                upload(w);
                { vector<int8_t> empty; w.q8.swap(empty); }
                { vector<float> empty; w.row_scale.swap(empty); }
                return w;
            };
            upload_batch_begin();
            for (int l = 0; l < L; ++l) {
                rwkv_de_s1_[(size_t)l] = upload_de_q8r(
                    m.de_s1_ptr() + (size_t)l * dim * rank, rank, dim, true);
                if (m.ffn_chunked) {
                    const int cA = m.w1a[l].rows, cB = m.w1b[l].rows;
                    const float* s2p = m.de_s2_ptr() + (size_t)l * hidden * rank;
                    const float* s0p = m.de_s0_ptr() + (size_t)l * hidden;
                    rwkv_de_s2a_[(size_t)l] = upload_de_q8r(s2p, cA, rank, false);
                    rwkv_de_s2b_[(size_t)l] = upload_de_q8r(s2p + (size_t)cA * rank, cB, rank, false);
                    rwkv_de_s0a_[(size_t)l] = up(s0p, cA);
                    rwkv_de_s0b_[(size_t)l] = up(s0p + cA, cB);
                } else {
                    rwkv_de_s2a_[(size_t)l] = upload_de_q8r(
                        m.de_s2_ptr() + (size_t)l * hidden * rank, hidden, rank, false);
                    rwkv_de_s0a_[(size_t)l] = up(m.de_s0_ptr() + (size_t)l * hidden, hidden);
                }
            }
            rwkv_de_semb_ = make_texture(rank, L * rank, nullptr);
            upload_batch_end();
            rwkv_de_semb_buf_.assign((size_t)L * rank * rank, 0.0f);
            // Drop PTEs on the borrowed de_s1/s2/s0 mmap pages now that GPU
            // copies are uploaded (still re-faulted if CPU prefill runs).
            m.advise_de_dontneed();
        }
}

// One host sync for a group of matvecs (docs/rwkv7.md).  Each
// matrix keeps its own draw, its own program and its own uniforms -- the strip
// split, the q8 row-scale fetch and the 2^k input scaling all happen exactly as
// in matvec() -- and only the *read-back* is shared: the draws land in the rows
// of one target and a single glReadPixels takes the block.  The RWKV CPU loop's
// cost is that sync (one per matvec, 14 per layer), not the draw.
// RWKV_PROFILE (docs/test-hooks.md): read-only timing.  The serial path's
// counters are wall time around the GL calls in rwkv_upload_slot / matvec_rows /
// GPU::matvec; the fused path's are per-stage glFinish laps in rwkv_block.
bool GPU::rwkv_prof_on() const {
        static const bool on = env_set("RWKV_PROFILE");
        return on;
}

namespace {
// The fused loop's stage laps.  A lap is glFinish + delta, so it serialises the
// pipeline and inflates the total -- that is what makes a pass's own share
// visible, and it is why this is a diagnostic, not a benchmark (docs/test-hooks).
enum { RS_LN, RS_LERP, RS_MV, RS_LOWRANK, RS_WKV, RS_GN, RS_RK, RS_GATE, RS_CM, RS_COUNT };
const char* const kRwkvStage[RS_COUNT] = {"ln", "lerp", "matvec", "lowrank",
                                          "wkv", "gn", "rk", "gate", "cm"};
double g_stage_ms[RS_COUNT];
double g_stage_tot[RS_COUNT];
Clock::time_point g_lap_t;
bool g_lap_on = false;

// RWKV_SHIFT_PP (default on; RWKV_SHIFT_PP=0 restores the copy form): the two
// token-shift copies a layer become a ping-pong on the token parity, so the
// norm writes the shift directly.  Byte-identical to the copy form (verified
// bit-identical PPL 9.1958 on Xe) and removes 24 draws/token on 0.1B.
bool rwkv_shift_pp(){
        static const bool on = !env_zero("RWKV_SHIFT_PP");
        return on;
}

// RWKV_H2 (default on; RWKV_H2=0 restores H=1 single-row matvecs): render
// even-row INT8 matvecs into (rows/2) x 2 targets so VC4 2x2 quads run at
// 100% lane occupancy, fuse sqrelu into cm_key, and combine cm_val_a/b add.
bool rwkv_h2_on(){
        static const bool on = !env_zero("RWKV_H2");
        return on;
}

// RWKV_CM_H2 (default on; RWKV_CM_H2=0 isolates channel-mix H=1 vs H=2
// while keeping time-mix on H=2 for A/B attribution).
bool rwkv_cm_h2_on(){
        static const bool on = !env_zero("RWKV_CM_H2");
        return on;
}

bool rwkv_h2_ok(const Mat& m){
        if (m.rows <= 0 || m.cols <= 0 || (m.rows & 1) != 0) return false;
        if (m.type == WeightType::INT8) return (m.cols & 3) == 0;
        if (m.type == WeightType::INT4) return (m.cols & 31) == 0 && m.q4_param_tex != 0;
        return false;
}

void lap(int stage){
        if (!g_lap_on) return;
        glFinish();
        const auto now = Clock::now();
        g_stage_ms[stage] += elapsed_ms(g_lap_t, now);
        g_lap_t = now;
}

// The cm stage's own split (P7, the board's cm task).  The channel mix is 43%
// of a Pi Zero layer and was one number; this prices its inside.  Same lap
// mechanism, separate array, and *only* when RWKV_PROFILE is set -- no GL
// call, no arithmetic and no texture otherwise, so the numbers do not move.
//
// cm region = att_norm_2 + the channel-mix lerp + the shift copy ("pre"),
// then per chunk of the split key: the key matvec and its relu^2, then per
// chunk of the value: the value matvec and the q16 residual add.  The
// non-chunked path (Xe, where the 3072-row key fits one texture) reports the
// same four stages once instead of twice.
enum { CMP_PRE, CMP_DE, CMP_KEY_A, CMP_SQ_A, CMP_VAL_A, CMP_ADD_A,
       CMP_KEY_B, CMP_SQ_B, CMP_VAL_B, CMP_ADD_B,
       CMP_KEY, CMP_SQ, CMP_VAL, CMP_ADD, CMP_COUNT };
double g_cm_ms[CMP_COUNT];

void cm_lap(int stage){
        if (!g_lap_on) return;
        glFinish();
        const auto now = Clock::now();
        g_cm_ms[stage] += elapsed_ms(g_lap_t, now);
        g_lap_t = now;
}

// One line per layer from the layout above.  total is the sum of these laps,
// so it is comparable with the layer line's cm field.
void cm_report(int l, bool chunked){
        if (!g_lap_on) return;
        double tot = 0.0;
        for (int i = 0; i < CMP_COUNT; ++i) tot += g_cm_ms[i];
        // Called from rwkv_block's finish() right after lap(RS_CM), whose own
        // delta is now ~0 because the last sub-lap closed first: fold the
        // sub-laps back in so the layer line's cm keeps meaning the whole cm
        // region (and the layer total keeps summing to the same thing).
        g_stage_ms[RS_CM] += tot;
        fprintf(stderr, "RWKV_PROFILE cm layer=%d total=%.2f pre=%.2f", l, tot,
                g_cm_ms[CMP_PRE]);
        if (g_cm_ms[CMP_DE] > 0.0)
                fprintf(stderr, " de=%.2f", g_cm_ms[CMP_DE]);
        if (chunked)
                fprintf(stderr, " key_a=%.2f sq_a=%.2f key_b=%.2f sq_b=%.2f"
                                " val_a=%.2f val_b=%.2f add_a=%.2f add_b=%.2f",
                        g_cm_ms[CMP_KEY_A], g_cm_ms[CMP_SQ_A], g_cm_ms[CMP_KEY_B],
                        g_cm_ms[CMP_SQ_B], g_cm_ms[CMP_VAL_A], g_cm_ms[CMP_VAL_B],
                        g_cm_ms[CMP_ADD_A], g_cm_ms[CMP_ADD_B]);
        else
                fprintf(stderr, " key=%.2f sq=%.2f val=%.2f add=%.2f",
                        g_cm_ms[CMP_KEY], g_cm_ms[CMP_SQ], g_cm_ms[CMP_VAL],
                        g_cm_ms[CMP_ADD]);
        fprintf(stderr, "\n");
        for (int i = 0; i < CMP_COUNT; ++i) g_cm_ms[i] = 0.0;
}
}  // namespace
GLuint GPU::rwkv_upload_slot(const vector<float>& x, int slot){
        const int n = (int)x.size();
        const int texels = x_texels(n, act_fmt_);
        vector<uint8_t> data = x_pack(x, act_fmt_);
        if ((int)rwkv_in_tex_.size() <= slot) {
                rwkv_in_tex_.resize((size_t)slot + 1, 0);
                rwkv_in_w_.resize((size_t)slot + 1, 0);
        }
        // The width has to be exactly x_texels(n): the kernels compute the
        // sample coordinate as (i+0.5)/axw from the *matrix's* column count, so a
        // wider texture silently samples other texels.  (Found the hard way: the
        // up projections, whose inputs are the rank-long t vectors, read a 384-
        // texel staging texture that had been made for a 768-long one.)
        const auto tp0 = Clock::now();
        GLuint t = rwkv_in_tex_[(size_t)slot];
        if (t == 0 || rwkv_in_w_[(size_t)slot] != texels) {
                t = make_texture(texels, 1, data.data());
                rwkv_in_tex_[(size_t)slot] = t;
                rwkv_in_w_[(size_t)slot] = texels;
                rwkv_prof.upload_ms += elapsed_ms(tp0, Clock::now());
                return t;
        }
        bind_upload_tex(t);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, texels, 1, GL_RGBA, GL_UNSIGNED_BYTE, data.data());
        if (needs_finish()) { glFlush(); glFinish(); }
        rwkv_prof.upload_ms += elapsed_ms(tp0, Clock::now());
        return t;
}

vector<vector<float>> GPU::matvec_rows(const vector<MvRow>& rows, int slot0, int read_mode){
        vector<vector<float>> out(rows.size());
        if (rows.empty()) return out;
        int w = 0;
        for (const MvRow& r : rows) w = std::max(w, r.m->rows);
        // One target for every group: grow monotonically, never shrink.  A
        // per-call make_target would put a texture in the release ledger per
        // layer per token (the create sites are not guarded, on purpose).
        Target& t = rwkv_mvrows_;
        if (t.tex == 0 || t.w < w || t.h < (int)rows.size())
                t = make_target(std::max(w, t.w), std::max((int)rows.size(), t.h));
        for (size_t i = 0; i < rows.size(); ++i) {
                GLuint xt = rwkv_upload_slot(*rows[i].x, slot0 + (int)i);
                const auto td0 = Clock::now();
                draw(*rows[i].m, xt, t, (int)i);
                rwkv_prof.draw_ms += elapsed_ms(td0, Clock::now());
        }
        if (needs_finish()) { glFlush(); glFinish(); }
        const auto tr0 = Clock::now();
        // The block read is the one thing this path does that the pre-P7 path
        // never did: a sub-rectangle of a wider target (the downs group reads
        // 128 of 768 columns) and, for the wide groups, more than one row.  The
        // logits pass has always read a multi-row block at the target's full
        // width, so read_mode 1 is the shape with prior art on VC4; read_mode 2
        // drops to one read per row and gives up the sync win on purpose.
        if (proj_fmt_ == XFormat::F32) {
                vector<uint8_t> raw;
                int stride = w;
                if (read_mode == 2) {
                        for (size_t i = 0; i < rows.size(); ++i) {
                                const int n = rows[i].m->rows;
                                vector<uint8_t> r = read_row(t, (int)i);
                                out[i].resize((size_t)n);
                                for (int j = 0; j < n; ++j)
                                        out[i][(size_t)j] = x_unpack(r.data(), j, XFormat::F32);
                        }
                        rwkv_prof.read_ms += elapsed_ms(tr0, Clock::now());
                        return out;
                }
                if (read_mode == 1) {
                        stride = t.w;
                        raw = read_bytes(t, t.w, (int)rows.size());
                } else {
                        raw = read_bytes(t, w, (int)rows.size());
                }
                rwkv_prof.read_ms += elapsed_ms(tr0, Clock::now());
                for (size_t i = 0; i < rows.size(); ++i) {
                        const int n = rows[i].m->rows;
                        out[i].resize((size_t)n);
                        const uint8_t* rp = raw.data() + i * (size_t)stride * 4;
                        for (int j = 0; j < n; ++j)
                                out[i][(size_t)j] = x_unpack(rp, j, XFormat::F32);
                }
                return out;
        }
        int stride = w;
        vector<int32_t> raw;
        if (read_mode == 2) {
                raw.assign((size_t)w * rows.size(), 0);
                for (size_t i = 0; i < rows.size(); ++i) {
                        vector<int32_t> r = read_i32_rows(t, w, (int)i, 1);
                        for (int j = 0; j < w; ++j) raw[(size_t)i * (size_t)w + (size_t)j] = r[(size_t)j];
                }
        } else if (read_mode == 1) {
                stride = t.w;
                raw = read_i32(t, t.w, (int)rows.size());
        } else {
                raw = read_i32(t, w, (int)rows.size());
        }
        rwkv_prof.read_ms += elapsed_ms(tr0, Clock::now());
        for (size_t i = 0; i < rows.size(); ++i) {
                const int n = rows[i].m->rows;
                out[i].resize((size_t)n);
                for (int j = 0; j < n; ++j) {
                        int v = raw[(size_t)i * (size_t)stride + (size_t)j];
                        if (v >= 32768) v -= 65536;
                        out[i][(size_t)j] = (float)v / ACT_SCALE;
                }
        }
        return out;
}
void GPU::clear_rwkv_state(){
        // All RWKV states (WKV, shift_att/shift_ffn, v_first) are bit-cast f32:
        // +0.0f is the texel (0,0,0,0), so black is the exact zero.
        for (auto& t : rwkv_state_) { if (t.tex) { bind_fbo(t.fbo); glClearColor(0,0,0,0); glClear(GL_COLOR_BUFFER_BIT); } }
        for (auto& t : rwkv_shift_) { if (t.tex) { bind_fbo(t.fbo); glClearColor(0,0,0,0); glClear(GL_COLOR_BUFFER_BIT); } }
        if (rwkv_vfirst_.tex) { bind_fbo(rwkv_vfirst_.fbo); glClearColor(0,0,0,0); glClear(GL_COLOR_BUFFER_BIT); }
        if (RT_VFIRST_H2 < (int)rwkv_tmp_.size() && rwkv_tmp(RT_VFIRST_H2).tex) {
            bind_fbo(rwkv_tmp(RT_VFIRST_H2).fbo); glClearColor(0,0,0,0); glClear(GL_COLOR_BUFFER_BIT);
        }
        rwkv_cur_ = 0; rwkv_have_vfirst_ = false; rwkv_vfirst_h2_ = false;
        gl_state_forget_bindings();
}

void GPU::upload_rwkv_state(const float* wkv, const float* shift_att, const float* shift_ffn){
        const int L = rwkv_layers_, dim = rwkv_dim_, H = rwkv_heads_, hs = rwkv_hs_;
        const int cur = rwkv_cur_;
        const int ppar = rwkv_shift_pp() ? (cur ^ 1) : 0;
        const size_t wkv_elems = (size_t)H * (size_t)hs * (size_t)hs;
        bind_fbo(0);
        for (int l = 0; l < L; ++l) {
            if (wkv) {
                const float* src = wkv + (size_t)l * wkv_elems;
                vector<uint8_t> wkv_px = x_pack(src, (int)wkv_elems, XFormat::F32);
                Target& st = rwkv_state_[(size_t)l * 2 + (size_t)cur];
                bind_upload_tex(st.tex);
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, hs, H * hs, GL_RGBA, GL_UNSIGNED_BYTE, wkv_px.data());
            }
            if (shift_att) {
                const float* sa = shift_att + (size_t)l * dim;
                vector<uint8_t> px = x_pack(sa, dim, XFormat::F32);
                Target& t = rwkv_shift_[(size_t)l * 4 + (size_t)ppar];
                bind_upload_tex(t.tex);
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, dim, 1, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
            }
            if (shift_ffn) {
                const float* sf = shift_ffn + (size_t)l * dim;
                vector<uint8_t> px = x_pack(sf, dim, XFormat::F32);
                Target& t = rwkv_shift_[(size_t)l * 4 + 2 + (size_t)ppar];
                bind_upload_tex(t.tex);
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, dim, 1, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
            }
        }
        gl_state_forget_bindings();
}

void GPU::download_rwkv_state(float* wkv, float* shift_att, float* shift_ffn){
        const int L = rwkv_layers_, dim = rwkv_dim_, H = rwkv_heads_, hs = rwkv_hs_;
        const int cur = rwkv_cur_;
        const int ppar = rwkv_shift_pp() ? (cur ^ 1) : 0;
        const size_t wkv_elems = (size_t)H * (size_t)hs * (size_t)hs;
        sync();
        for (int l = 0; l < L; ++l) {
            if (wkv) {
                Target& st = rwkv_state_[(size_t)l * 2 + (size_t)cur];
                vector<uint8_t> b = read_bytes(st, hs, H * hs);
                float* dst = wkv + (size_t)l * wkv_elems;
                for (size_t i = 0; i < wkv_elems; ++i)
                    dst[i] = x_unpack(b.data(), (int)i, XFormat::F32);
            }
            if (shift_att) {
                Target& t = rwkv_shift_[(size_t)l * 4 + (size_t)ppar];
                vector<uint8_t> b = read_bytes(t, dim, 1);
                float* dst = shift_att + (size_t)l * dim;
                for (int i = 0; i < dim; ++i)
                    dst[i] = x_unpack(b.data(), i, XFormat::F32);
            }
            if (shift_ffn) {
                Target& t = rwkv_shift_[(size_t)l * 4 + 2 + (size_t)ppar];
                vector<uint8_t> b = read_bytes(t, dim, 1);
                float* dst = shift_ffn + (size_t)l * dim;
                for (int i = 0; i < dim; ++i)
                    dst[i] = x_unpack(b.data(), i, XFormat::F32);
            }
        }
        gl_state_forget_bindings();
}

std::vector<float> GPU::rwkv_read_residual(GLuint tex){
        Target* t = nullptr;
        bool h2 = false;
        if (tex == rwkv_tmp(RT_RES).tex) t = &rwkv_tmp(RT_RES);
        else if (tex == rwkv_tmp(RT_RES2).tex) t = &rwkv_tmp(RT_RES2);
        else if (tex == rwkv_tmp(RT_RES_H2).tex) { t = &rwkv_tmp(RT_RES_H2); h2 = true; }
        else if (tex == rwkv_tmp(RT_RES2_H2).tex) { t = &rwkv_tmp(RT_RES2_H2); h2 = true; }
        if (!t) return {};
        sync();
        if (h2) {
            vector<uint8_t> b = read_bytes(*t, t->w, 2);
            vector<float> out((size_t)t->w * 2);
            const size_t row_bytes = (size_t)t->w * 4;
            for (int i = 0; i < t->w; ++i) {
                out[(size_t)i * 2]     = x_unpack(b.data(), i, XFormat::F32);
                out[(size_t)i * 2 + 1] = x_unpack(b.data() + row_bytes, i, XFormat::F32);
            }
            return out;
        }
        vector<uint8_t> b = read_bytes(*t, t->w, 1);
        vector<float> out((size_t)t->w);
        if (res_fmt_ == XFormat::F32) {
            for (int i = 0; i < t->w; ++i)
                out[(size_t)i] = x_unpack(b.data(), i, XFormat::F32);
        } else {
            for (int i = 0; i < t->w; ++i) {
                int u = (int)b[(size_t)i*4] * 256 + (int)b[(size_t)i*4+1];
                if (u >= 32768) u -= 65536;
                out[(size_t)i] = (float)u / ACT_SCALE;
            }
        }
        return out;
}


// A matvec into a pre-sized scratch target (no read-back).  Unlike matvec_to it
// does not recreate the target when the row count differs from a previous use:
// the RWKV scratch is sized once at init, and a narrower draw just leaves the
// tail texels unread.
GLuint GPU::rwkv_mv(const Mat& m, GLuint x, Target& out){
        if (out.tex == 0) out = make_target(m.rows, 1);
        draw(m, x, out, 0);
        return out.tex;
}

GLuint GPU::rwkv_mv_h2(const Mat& m, GLuint x, Target& out, bool x_h2, int act, float xy, GLuint mod){
        const int ow = m.rows / 2;
        if (out.tex == 0 || out.w < ow || out.h < 2) out = make_target(ow, 2);
        GLuint p = 0;
        if (m.type == WeightType::INT4) {
                const string key = "rwkv_q4_h2_" + to_string(m.rows) + "_" + to_string(m.cols) +
                                   (m.fmt4 ? "_f4" : "") + (x_h2 ? "_x2" : "") +
                                   (act ? ("_a" + to_string(act)) : "");
                p = x_prog(key, ::rwkv_q4_h2(m.rows, m.cols, m.fmt4, x_h2, act));
                bind_fbo(out.fbo);
                use_program(p);
                bind_tex(0, m.tex); set_sampler(p, "W", 0);
                bind_tex(1, x);     set_sampler(p, "X", 1);
                bind_tex(2, m.q4_param_tex); set_sampler(p, "P", 2);
                uniform1f(uloc(p, "ps"), m.q4_param_scale);
                if (!x_h2) uniform1f(uloc(p, "xy"), xy);
                if (act >= 4 && mod != 0) { bind_tex(3, mod); set_sampler(p, "M", 3); }
        } else {
                const bool wr = wf(m.type).wrow && m.has_row_scale();
                const string key = "rwkv_q8_h2_" + to_string(m.rows) + "_" + to_string(m.cols) +
                                   (wr ? "_r" : "") + (x_h2 ? "_x2" : "") +
                                   (act ? ("_a" + to_string(act)) : "");
                p = x_prog(key, ::rwkv_q8_h2(m.rows, m.cols, wr, x_h2, act));
                bind_fbo(out.fbo);
                use_program(p);
                bind_tex(0, m.tex); set_sampler(p, "W", 0);
                bind_tex(1, x);     set_sampler(p, "X", 1);
                uniform1f(uloc(p, "ws"), m.scale);
                if (!x_h2) uniform1f(uloc(p, "xy"), xy);
                if (act >= 4 && mod != 0) { bind_tex(2, mod); set_sampler(p, "M", 2); }
                if (wr) { bind_tex(3, m.row_scale_tex); set_sampler(p, "WS", 3); }
        }
        setup_attrib(p);
        const int strip = std::min(kDrawCap, ow);
        for (int x0 = 0; x0 < ow; x0 += strip) {
                viewport(x0, 0, std::min(strip, ow - x0), 2);
                draw_tri();
        }
        return out.tex;
}

void GPU::rwkv_upload_de_semb(DeepEmbedStore& de_store, int token){
        if (!rwkv_de_gpu_ || rwkv_de_semb_ == 0) return;
        const int rank = rwkv_de_rank_, L = rwkv_layers_;
        de_store.token_rows(token, rwkv_de_semb_buf_.data());
        vector<uint8_t> px = x_pack(rwkv_de_semb_buf_, XFormat::F32);
        bind_upload_tex(rwkv_de_semb_);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, rank, L * rank, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
}

GLuint GPU::rwkv_de_ss(int layer, GLuint proj_h2, Target& out){
        const int rank = rwkv_de_rank_, L = rwkv_layers_;
        GLuint p = x_prog("rwkv_de_ss_" + to_string(rank) + "_" + to_string(L),
                          ::rwkv_de_ss(rank, L));
        bind_fbo(out.fbo);
        use_program(p);
        bind_tex(0, proj_h2);       set_sampler(p, "P", 0);
        bind_tex(1, rwkv_de_semb_); set_sampler(p, "E", 1);
        uniform1f(uloc(p, "y0"), (float)(layer * rank + 0.5f) / (float)(L * rank));
        draw_row(p, rank / 2, 2);
        return out.tex;
}

GLuint GPU::rwkv_h2_to_h1(GLuint src, Target& out){
        const int tw = out.w;
        GLuint p = x_prog("rwkv_h2_to_h1_" + to_string(tw), ::rwkv_h2_to_h1(tw));
        bind_fbo(out.fbo);
        use_program(p);
        bind_tex(0, src); set_sampler(p, "A", 0);
        draw_row(p, tw);
        return out.tex;
}

GLuint GPU::rwkv_lerp6(GLuint xn, GLuint sh, GLuint lp, Target& out){
        const int dim = rwkv_dim_;
        GLuint p = x_prog("rwkv_lerp6_" + to_string(dim), ::rwkv_lerp6(dim));
        bind_fbo(out.fbo); use_program(p);
        bind_tex(0, xn); set_sampler(p, "XN", 0);
        bind_tex(1, sh); set_sampler(p, "SH", 1);
        bind_tex(2, lp); set_sampler(p, "L", 2);
        draw_row(p, dim, 6);
        return out.tex;
}

void GPU::rwkv_copy(GLuint src, Target& dst){
        const int tw = dst.w;
        if (dst.tex == 0) dst = make_target(tw, 1);
        GLuint p = x_prog("rwkv_copy_" + to_string(tw) + "_" + x_format_name(act_fmt_),
                          copy_act(tw, act_fmt_));
        bind_fbo(dst.fbo);
        use_program(p);
        bind_tex(0, src); set_sampler(p, "A", 0);
        draw_row(p, tw);
}

GLuint GPU::ln_affine(GLuint x, GLuint wb, Target& out, bool x_h2){
        const int dim = rwkv_dim_;
        Target& stat = rwkv_tmp(RT_LNSTAT);
        const string rf = x_format_name(res_fmt_);
        const string suf = x_h2 ? "_h2" : "";
        GLuint ps = x_prog("lns_" + to_string(dim) + "_" + rf + suf, rwkv_ln_stats(dim, res_fmt_, x_h2));
        bind_fbo(stat.fbo); use_program(ps);
        bind_tex(0, x); set_sampler(ps, "X", 0);
        uniform1f(uloc(ps, "eps"), rwkv_eps_);
        draw_row(ps, 2);
        GLuint pn = x_prog("lnn_" + to_string(dim) + "_" + rf + suf, rwkv_ln_norm(dim, res_fmt_, x_h2));
        bind_fbo(out.fbo); use_program(pn);
        bind_tex(0, x); set_sampler(pn, "X", 0);
        bind_tex(1, stat.tex); set_sampler(pn, "S", 1);
        bind_tex(2, wb); set_sampler(pn, "W", 2);
        draw_row(pn, dim);
        return out.tex;
}


GLuint GPU::rwkv_upload_x0(const vector<float>& x0){
        const int dim = rwkv_dim_;
        if (rwkv_x0_.tex == 0) rwkv_x0_ = make_target(dim, 1);
        vector<uint8_t> data = x_pack(x0, XFormat::F32);
        bind_upload_tex(rwkv_x0_.tex);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, dim, 1, GL_RGBA, GL_UNSIGNED_BYTE, data.data());
        return rwkv_x0_.tex;
}

GLuint GPU::rwkv_res_add(GLuint resid, GLuint delta, Target& out){
        const int dim = rwkv_dim_;
        if (out.tex == 0) out = make_target(dim, 1);
        GLuint p = x_prog("rwkv_res_add_" + to_string(dim), ::rwkv_res_add(dim));
        bind_fbo(out.fbo); use_program(p);
        bind_tex(0, resid); set_sampler(p, "R", 0);
        bind_tex(1, delta); set_sampler(p, "D", 1);
        draw_row(p, dim);
        return out.tex;
}

GLuint GPU::rwkv_res_add_h2(GLuint resid, GLuint delta_h2, Target& out){
        const int dim = rwkv_dim_;
        if (out.tex == 0) out = make_target(dim, 1);
        GLuint p = x_prog("rwkv_res_add_h2_" + to_string(dim), ::rwkv_res_add_h2(dim));
        bind_fbo(out.fbo); use_program(p);
        bind_tex(0, resid);    set_sampler(p, "R", 0);
        bind_tex(1, delta_h2); set_sampler(p, "D", 1);
        draw_row(p, dim);
        return out.tex;
}

GLuint GPU::rwkv_res_add2_h2(GLuint resid, GLuint a_h2, GLuint b_h2, Target& out){
        const int dim = rwkv_dim_;
        if (out.tex == 0) out = make_target(dim, 1);
        GLuint p = x_prog("rwkv_res_add2_h2_" + to_string(dim), ::rwkv_res_add2_h2(dim));
        bind_fbo(out.fbo); use_program(p);
        bind_tex(0, resid); set_sampler(p, "R", 0);
        bind_tex(1, a_h2);  set_sampler(p, "A", 1);
        bind_tex(2, b_h2);  set_sampler(p, "B", 2);
        draw_row(p, dim);
        return out.tex;
}

GLuint GPU::rwkv_gn(GLuint y, GLuint wb, Target& out){
        const int dim = rwkv_dim_, hs = rwkv_hs_, H = rwkv_heads_;
        Target& stat = rwkv_tmp(RT_GNSTAT);
        GLuint ps = x_prog("rwkv_gns_" + to_string(dim) + "_" + to_string(hs), rwkv_gn_stats(dim, hs));
        bind_fbo(stat.fbo); use_program(ps);
        bind_tex(0, y); set_sampler(ps, "Y", 0);
        draw_row(ps, H, 2);
        GLuint pn = x_prog("rwkv_gnn_" + to_string(dim) + "_" + to_string(hs), rwkv_gn_norm(dim, hs));
        bind_fbo(out.fbo); use_program(pn);
        bind_tex(0, y); set_sampler(pn, "Y", 0);
        bind_tex(1, stat.tex); set_sampler(pn, "S", 1);
        bind_tex(2, wb); set_sampler(pn, "W", 2);
        draw_row(pn, dim);
        return out.tex;
}

GLuint GPU::rwkv_lerp(GLuint xn, GLuint sh, GLuint lp, int which, int nrows, Target& out){
        const int dim = rwkv_dim_;
        GLuint p = x_prog("rwkv_lerp_" + to_string(dim) + "_" + to_string(which) + "_" + to_string(nrows),
                          ::rwkv_lerp(dim, which, nrows));
        bind_fbo(out.fbo); use_program(p);
        bind_tex(0, xn); set_sampler(p, "XN", 0);
        bind_tex(1, sh); set_sampler(p, "SH", 1);
        bind_tex(2, lp); set_sampler(p, "L", 2);
        draw_row(p, dim);
        return out.tex;
}

GLuint GPU::rwkv_l2(GLuint k, GLuint sc, Target& out, bool k_h2){
        const int dim = rwkv_dim_, hs = rwkv_hs_, H = rwkv_heads_;
        Target& stat = rwkv_tmp(RT_L2STAT);
        const string suf = k_h2 ? "_h2" : "";
        GLuint ps = x_prog("rwkv_l2s_" + to_string(dim) + "_" + to_string(hs) + suf, rwkv_l2_stats(dim, hs, k_h2));
        bind_fbo(stat.fbo); use_program(ps);
        bind_tex(0, k); set_sampler(ps, "K", 0);
        bind_tex(1, sc); set_sampler(ps, "SC", 1);
        draw_row(ps, H);
        GLuint pn = x_prog("rwkv_l2n_" + to_string(dim) + "_" + to_string(hs) + suf, rwkv_l2_norm(dim, hs, k_h2));
        bind_fbo(out.fbo); use_program(pn);
        bind_tex(0, k); set_sampler(pn, "K", 0);
        bind_tex(1, sc); set_sampler(pn, "SC", 1);
        bind_tex(2, stat.tex); set_sampler(pn, "N", 2);
        draw_row(pn, dim);
        return out.tex;
}

GLuint GPU::rwkv_keydelta(GLuint k, GLuint a, GLuint sc, Target& out, bool k_h2, bool a_h2){
        const int dim = rwkv_dim_;
        const string key = "rwkv_kd_" + to_string(dim) + (k_h2 ? "_k2" : "") + (a_h2 ? "_a2" : "");
        GLuint p = x_prog(key, ::rwkv_keydelta(dim, k_h2, a_h2));
        bind_fbo(out.fbo); use_program(p);
        bind_tex(0, k); set_sampler(p, "K", 0);
        bind_tex(1, a); set_sampler(p, "A", 1);
        bind_tex(2, sc); set_sampler(p, "SC", 2);
        draw_row(p, dim);
        return out.tex;
}

GLuint GPU::rwkv_tanh(GLuint x, Target& out){
        const int w = out.w;
        GLuint p = x_prog("rwkv_tanh_" + to_string(w), ::rwkv_tanh(w));
        bind_fbo(out.fbo); use_program(p);
        bind_tex(0, x); set_sampler(p, "X", 0);
        draw_row(p, w);
        return out.tex;
}

GLuint GPU::rwkv_sigmoid(GLuint x, GLuint bias, Target& out, int oscale){
        const int w = out.w;
        const bool hb = bias != 0;
        GLuint p = x_prog("rwkv_sig_" + to_string(w) + (hb ? "_b" : "") + "_" + to_string(oscale), ::rwkv_sigmoid(w, hb, oscale));
        bind_fbo(out.fbo); use_program(p);
        bind_tex(0, x); set_sampler(p, "X", 0);
        if (hb) { bind_tex(1, bias); set_sampler(p, "B", 1); }
        draw_row(p, w);
        return out.tex;
}

GLuint GPU::rwkv_sigmoid_h2(GLuint x_h2, GLuint bias, Target& out, int oscale){
        const int w = out.w;
        const bool hb = bias != 0;
        GLuint p = x_prog("rwkv_sig_h2_" + to_string(w) + (hb ? "_b" : "") + "_" + to_string(oscale), ::rwkv_sigmoid_h2(w, hb, oscale));
        bind_fbo(out.fbo); use_program(p);
        bind_tex(0, x_h2); set_sampler(p, "X", 0);
        if (hb) { bind_tex(1, bias); set_sampler(p, "B", 1); }
        draw_row(p, w);
        return out.tex;
}

GLuint GPU::rwkv_decay(GLuint u, GLuint w0, Target& out){
        const int dim = rwkv_dim_;
        GLuint p = x_prog("rwkv_decay_" + to_string(dim), ::rwkv_decay(dim));
        bind_fbo(out.fbo); use_program(p);
        bind_tex(0, u); set_sampler(p, "X", 0);
        bind_tex(1, w0); set_sampler(p, "B", 1);
        draw_row(p, dim);
        return out.tex;
}

GLuint GPU::rwkv_decay_h2(GLuint u_h2, GLuint w0, Target& out){
        const int dim = rwkv_dim_;
        GLuint p = x_prog("rwkv_decay_h2_" + to_string(dim), ::rwkv_decay_h2(dim));
        bind_fbo(out.fbo); use_program(p);
        bind_tex(0, u_h2); set_sampler(p, "X", 0);
        bind_tex(1, w0);   set_sampler(p, "B", 1);
        draw_row(p, dim);
        return out.tex;
}

GLuint GPU::rwkv_vres(GLuint v, GLuint vf, GLuint u, GLuint v0, Target& out){
        const int dim = rwkv_dim_;
        GLuint p = x_prog("rwkv_vres_" + to_string(dim), ::rwkv_vres(dim));
        bind_fbo(out.fbo); use_program(p);
        bind_tex(0, v); set_sampler(p, "V", 0);
        bind_tex(1, vf); set_sampler(p, "VF", 1);
        bind_tex(2, u); set_sampler(p, "U", 2);
        bind_tex(3, v0); set_sampler(p, "B", 3);
        draw_row(p, dim);
        return out.tex;
}

GLuint GPU::rwkv_vres_h2(GLuint v, GLuint vf, GLuint u_h2, GLuint v0, Target& out, bool v_h2){
        const int dim = rwkv_dim_;
        GLuint p = x_prog("rwkv_vres_h2_" + to_string(dim) + (v_h2 ? "_v2" : ""), ::rwkv_vres_h2(dim, v_h2));
        bind_fbo(out.fbo); use_program(p);
        bind_tex(0, v);    set_sampler(p, "V", 0);
        bind_tex(1, vf);   set_sampler(p, "VF", 1);
        bind_tex(2, u_h2); set_sampler(p, "U", 2);
        bind_tex(3, v0);   set_sampler(p, "B", 3);
        if (v_h2) draw_row(p, dim / 2, 2);
        else      draw_row(p, dim);
        return out.tex;
}


GLuint GPU::rwkv_mul(GLuint a, GLuint b, Target& out, int adiv){
        const int dim = rwkv_dim_;
        GLuint p = x_prog("rwkv_mul_" + to_string(dim) + "_" + to_string(adiv), ::rwkv_mul(dim, adiv));
        bind_fbo(out.fbo); use_program(p);
        bind_tex(0, a); set_sampler(p, "A", 0);
        bind_tex(1, b); set_sampler(p, "B", 1);
        draw_row(p, dim);
        return out.tex;
}

// The same pass at an explicit width: the DeepEmbed modulation multiplies the
// channel-mix hidden (the FFN width, or one chunk of it), not the model's dim.
GLuint GPU::rwkv_mul_w(GLuint a, GLuint b, Target& out, int width, int adiv){
        if (out.tex == 0 || out.w != width) out = make_target(width, 1);
        GLuint p = x_prog("rwkv_mul_" + to_string(width) + "_" + to_string(adiv),
                          ::rwkv_mul(width, adiv));
        bind_fbo(out.fbo); use_program(p);
        bind_tex(0, a); set_sampler(p, "A", 0);
        bind_tex(1, b); set_sampler(p, "B", 1);
        draw_row(p, width);
        return out.tex;
}

GLuint GPU::rwkv_rk(GLuint k, GLuint r, GLuint sc, GLuint v, GLuint y, Target& out,
                    GLuint gate, bool gate_h2, bool r_h2, bool v_h2){
        const int dim = rwkv_dim_, hs = rwkv_hs_, H = rwkv_heads_;
        Target& rk = rwkv_tmp(RT_RK);
        GLuint pr = x_prog("rwkv_rkr_" + to_string(dim) + "_" + to_string(hs) + (r_h2 ? "_r2" : ""),
                           rwkv_rk_reduce(dim, hs, r_h2));
        bind_fbo(rk.fbo); use_program(pr);
        bind_tex(0, k); set_sampler(pr, "K", 0);
        bind_tex(1, r); set_sampler(pr, "R", 1);
        bind_tex(2, sc); set_sampler(pr, "SC", 2);
        draw_row(pr, H);
        if (gate) {
            GLuint pa = gate_h2
                ? x_prog("rwkv_rkag_h2_" + to_string(dim) + "_" + to_string(hs) + (v_h2 ? "_v2" : ""),
                         rwkv_rk_add_gate_h2(dim, hs, v_h2))
                : x_prog("rwkv_rkag_" + to_string(dim) + "_" + to_string(hs), rwkv_rk_add_gate(dim, hs));
            bind_fbo(out.fbo); use_program(pa);
            bind_tex(0, y); set_sampler(pa, "Y", 0);
            bind_tex(1, v); set_sampler(pa, "V", 1);
            bind_tex(2, rk.tex); set_sampler(pa, "RK", 2);
            bind_tex(3, gate); set_sampler(pa, "G", 3);
            draw_row(pa, dim);
            return out.tex;
        }
        GLuint pa = x_prog("rwkv_rka_" + to_string(dim) + "_" + to_string(hs) + (v_h2 ? "_v2" : ""),
                           rwkv_rk_add(dim, hs, v_h2));
        bind_fbo(out.fbo); use_program(pa);
        bind_tex(0, y); set_sampler(pa, "Y", 0);
        bind_tex(1, v); set_sampler(pa, "V", 1);
        bind_tex(2, rk.tex); set_sampler(pa, "RK", 2);
        draw_row(pa, dim);
        return out.tex;
}

GLuint GPU::rwkv_wkv(int layer, GLuint r, GLuint k, GLuint v, GLuint a, GLuint kk,
                     GLuint decay, Target& out,
                     bool r_h2, bool dc_h2, bool v_h2, bool a_h2){
        const int H = rwkv_heads_, hs = rwkv_hs_, ROWS = H * hs;
        const int cur = rwkv_cur_, nxt = cur ^ 1;
        Target& st_old = rwkv_state_[(size_t)layer * 2 + cur];
        Target& st_new = rwkv_state_[(size_t)layer * 2 + nxt];
        Target& sa = rwkv_tmp(RT_SA);
        const string shape = to_string(H) + "_" + to_string(hs);
        // sa: one fragment per (head, row); the state is bit-cast f32.
        GLuint ps = x_prog("rwkv_wkv_sa_" + shape, ::rwkv_wkv_sa(H, hs));
        bind_fbo(sa.fbo); use_program(ps);
        bind_tex(0, st_old.tex); set_sampler(ps, "ST", 0);
        bind_tex(1, kk); set_sampler(ps, "KK", 1);
        draw_row(ps, ROWS);
        // update: one fragment per state element, kDrawCap-bounded strips.
        const string up_key = "rwkv_wkv_up_" + shape +
                              (dc_h2 ? "_d2" : "") + (v_h2 ? "_v2" : "") + (a_h2 ? "_a2" : "");
        GLuint pu = x_prog(up_key, ::rwkv_wkv_update(H, hs, dc_h2, v_h2, a_h2));
        bind_fbo(st_new.fbo); use_program(pu);
        bind_tex(0, st_old.tex); set_sampler(pu, "ST", 0);
        bind_tex(1, sa.tex); set_sampler(pu, "SA", 1);
        bind_tex(2, decay); set_sampler(pu, "DC", 2);
        bind_tex(3, v); set_sampler(pu, "V", 3);
        bind_tex(4, k); set_sampler(pu, "K", 4);
        bind_tex(5, kk); set_sampler(pu, "KK", 5);
        bind_tex(6, a); set_sampler(pu, "A", 6);
        setup_attrib(pu);
        // RWKV_WKV_ONE (default on; RWKV_WKV_ONE=0 restores the kDrawCap-split
        // 48-strip form on VC4): verified coherent on Pi Zero VC4 (same output,
        // -564 draws/token, -74ms/token) because kDrawCap is a width cap (64 <= 1024).
        static const bool wkv_one = !env_zero("RWKV_WKV_ONE");
        if (needs_finish() && !wkv_one) {
            // VC4 drops a draw wider than kDrawCap *fragments*, and the state is
            // one fragment per f32 element (H*hs*hs = 49152 here), so the update
            // is 48 cap-sized strips there -- that is the largest draw count in
            // the whole path and it is VC4-specific.  Every other driver takes it
            // in one piece: the shader derives both indices from gl_FragCoord, so
            // the fragments and their arithmetic are identical either way.
            const int rps = kDrawCap / hs;
            for (int y0 = 0; y0 < ROWS; y0 += rps) {
                viewport(0, y0, hs, std::min(rps, ROWS - y0));
                draw_tri();
            }
        } else {
            viewport(0, 0, hs, ROWS);
            draw_tri();
        }
        // out: dot the updated state with r.
        GLuint po = x_prog("rwkv_wkv_out_" + shape + (r_h2 ? "_r2" : ""), ::rwkv_wkv_out(H, hs, r_h2));
        bind_fbo(out.fbo); use_program(po);
        bind_tex(0, st_new.tex); set_sampler(po, "ST", 0);
        bind_tex(1, r); set_sampler(po, "R", 1);
        draw_row(po, ROWS);
        return out.tex;
}

void GPU::rwkv_prof_fused_summary(){
        if (!rwkv_prof_on()) return;
        double sum = 0.0;
        for (int i = 0; i < RS_COUNT; ++i) sum += g_stage_tot[i];
        if (sum <= 0.0) return;
        fprintf(stderr, "RWKV_PROFILE gpu layers total=%.2f", sum);
        for (int i = 0; i < RS_COUNT; ++i) {
                fprintf(stderr, " %s=%.2f", kRwkvStage[i], g_stage_tot[i]);
                g_stage_tot[i] = 0.0;
        }
        fprintf(stderr, "\n");
}
GLuint GPU::rwkv_block(int l, const Model& m, GLuint resid, float* cpu_wkv_state,
                        DeepEmbedStore* de_store, int token){
        static const bool layer_prof = env_set("LAYER_PROFILE");
        ProfLap plap(*this, layer_prof, layer_prof && pc_available());
        if (rwkv_prof_on()) {
                g_lap_on = true;
                g_lap_t = Clock::now();
                for (int i = 0; i < RS_COUNT; ++i) g_stage_ms[i] = 0.0;
                for (int i = 0; i < CMP_COUNT; ++i) g_cm_ms[i] = 0.0;
        }
        // Every return goes through this, so the last stage is always closed and
        // the layer's shares are printed from one place.
        auto finish = [&](GLuint tex) {
                lap(RS_CM);
                cm_report(l, m.ffn_chunked);
                if (g_lap_on) {
                        double sum = 0.0;
                        for (int i = 0; i < RS_COUNT; ++i) sum += g_stage_ms[i];
                        fprintf(stderr, "RWKV_PROFILE gpu layer=%d total=%.2f", l, sum);
                        for (int i = 0; i < RS_COUNT; ++i) {
                                fprintf(stderr, " %s=%.2f", kRwkvStage[i], g_stage_ms[i]);
                                g_stage_tot[i] += g_stage_ms[i];
                        }
                        fprintf(stderr, "\n");
                }
                return tex;
        };
        const bool have_gate = m.rwkv.gate && l < (int)m.rwkv_g1.size() && m.rwkv_g1[l].rows > 0;
        const GLuint lp = rwkv_const(l, RC_LERP), sc = rwkv_const(l, RC_SCALE);
        // O1-O3: att_norm, then the six token-shifted inputs; shift := xn.
        //
        // The shift is a per-layer *state* (the previous token's normalised
        // row), so the copy form renders xn and then copies it into the layer's
        // one shift texture -- a whole extra draw per shift, twice a layer.
        // RWKV_SHIFT_PP=1 (docs/test-hooks.md) alternates two shift textures on
        // the token parity rwkv_cur_ instead: the norm writes this token's
        // texture and the lerp reads the other one, which is byte for byte what
        // the copy would have left there, so the numbers do not move and the
        // copy draws go away.  With the switch off every index below is slot 0,
        // i.e. exactly the old behaviour.
        const bool pp = rwkv_shift_pp();
        const int par = pp ? rwkv_cur_ : 0;
        const int ppar = pp ? (rwkv_cur_ ^ 1) : 0;
        auto sh = [&](int kind, int parity) -> Target& {
                return rwkv_shift_[(size_t)l * 4 + (size_t)kind * 2 + (size_t)parity];
        };
        bool is_res_h2 = (resid == rwkv_tmp(RT_RES_H2).tex || resid == rwkv_tmp(RT_RES2_H2).tex);
        const bool gpu_h2 = (cpu_wkv_state == nullptr);
        Target& shA = sh(0, ppar);              // previous token's xn (the lerp's SH)
        Target& xnT = pp ? sh(0, par) : rwkv_tmp(RT_XN);
        GLuint xn = ln_affine(resid, rwkv_const(l, RC_ATTNorm), xnT, is_res_h2);
        lap(RS_LN);
        plap.mark("rwkv_ln", l);
        const bool h2 = rwkv_h2_on() && (rwkv_dim_ & 1) == 0;
        const bool h2_rkv = h2 && rwkv_h2_ok(m.rwkv_r[l]) && rwkv_h2_ok(m.rwkv_k[l]) && rwkv_h2_ok(m.rwkv_v[l]);
        const bool h2_w = h2 && rwkv_h2_ok(m.rwkv_w1[l]) && rwkv_h2_ok(m.rwkv_w2[l]);
        const bool have_v = (l > 0) && rwkv_have_vfirst_ && l < (int)m.rwkv_v1.size() && m.rwkv_v1[l].rows > 0;
        const bool h2_v = !have_v || (h2 && rwkv_h2_ok(m.rwkv_v1[l]) && rwkv_h2_ok(m.rwkv_v2[l]));
        const bool h2_a = h2 && rwkv_h2_ok(m.rwkv_a1[l]) && rwkv_h2_ok(m.rwkv_a2[l]);
        const bool h2_g = !have_gate || (h2 && rwkv_h2_ok(m.rwkv_g1[l]) && rwkv_h2_ok(m.rwkv_g2[l]));
        const bool use_lerp6 = h2_rkv && h2_w && h2_v && h2_a && h2_g;
        GLuint xr, xw, xk, xv, xa, xg;
        float xy_r = 0.5f, xy_w = 0.5f, xy_k = 0.5f, xy_v = 0.5f, xy_a = 0.5f, xy_g = 0.5f;
        if (use_lerp6) {
                GLuint x6 = rwkv_lerp6(xn, shA.tex, lp, rwkv_tmp(RT_X6));
                xr = xw = xk = xv = xa = xg = x6;
                xy_r = 0.5f / 6.0f; xy_w = 1.5f / 6.0f; xy_k = 2.5f / 6.0f;
                xy_v = 3.5f / 6.0f; xy_a = 4.5f / 6.0f; xy_g = 5.5f / 6.0f;
        } else {
                xr = rwkv_lerp(xn, shA.tex, lp, 0, 6, rwkv_tmp(RT_XR));
                xw = rwkv_lerp(xn, shA.tex, lp, 1, 6, rwkv_tmp(RT_XW));
                xk = rwkv_lerp(xn, shA.tex, lp, 2, 6, rwkv_tmp(RT_XK));
                xv = rwkv_lerp(xn, shA.tex, lp, 3, 6, rwkv_tmp(RT_XV));
                xa = rwkv_lerp(xn, shA.tex, lp, 4, 6, rwkv_tmp(RT_XA));
                xg = rwkv_lerp(xn, shA.tex, lp, 5, 6, rwkv_tmp(RT_XG));
        }
        if (!pp) rwkv_copy(xn, shA);
        lap(RS_LERP);
        plap.mark("rwkv_lerp", l);
        // O4-O6: the three projections.
        GLuint r, k, v;
        bool r_h2 = false, k_h2 = false, v_h2 = false;
        if (h2_rkv && gpu_h2) {
                r = rwkv_mv_h2(m.rwkv_r[l], xr, rwkv_tmp(RT_R_H2), false, 0, xy_r);
                k = rwkv_mv_h2(m.rwkv_k[l], xk, rwkv_tmp(RT_K_H2), false, 0, xy_k);
                v = rwkv_mv_h2(m.rwkv_v[l], xv,
                               (l == 0) ? rwkv_tmp(RT_VFIRST_H2) : rwkv_tmp(RT_V_H2),
                               false, 0, xy_v);
                r_h2 = k_h2 = v_h2 = true;
        } else if (h2_rkv) {
                GLuint r2 = rwkv_mv_h2(m.rwkv_r[l], xr, rwkv_tmp(RT_U_H2), false, 0, xy_r);
                GLuint k2 = rwkv_mv_h2(m.rwkv_k[l], xk, rwkv_tmp(RT_U2_H2), false, 0, xy_k);
                GLuint v2 = rwkv_mv_h2(m.rwkv_v[l], xv, rwkv_tmp(RT_U3_H2), false, 0, xy_v);
                r = rwkv_h2_to_h1(r2, rwkv_tmp(RT_R));
                k = rwkv_h2_to_h1(k2, rwkv_tmp(RT_K));
                v = rwkv_h2_to_h1(v2, rwkv_tmp(RT_V));
        } else {
                r = rwkv_mv(m.rwkv_r[l], xr, rwkv_tmp(RT_R));
                k = rwkv_mv(m.rwkv_k[l], xk, rwkv_tmp(RT_K));
                v = rwkv_mv(m.rwkv_v[l], xv, rwkv_tmp(RT_V));
        }
        lap(RS_MV);
        plap.mark("rwkv_rkv", l);
        RwkvTmp vidx = RT_V;
        // O7: decay branch (tanh on the down projection, then exp/sigmoid).
        GLuint decay;
        bool dc_h2 = false;
        if (h2_w && gpu_h2) {
                GLuint t = rwkv_mv_h2(m.rwkv_w1[l], xw, rwkv_tmp(RT_TW_H2), false, 2, xy_w);
                decay = rwkv_mv_h2(m.rwkv_w2[l], t, rwkv_tmp(RT_DECAY_H2), true, 6, 0.5f,
                                   rwkv_const(l, RC_W0));
                dc_h2 = true;
        } else if (h2_w) {
                GLuint t = rwkv_mv_h2(m.rwkv_w1[l], xw, rwkv_tmp(RT_TW_H2), false, 2, xy_w);
                GLuint u = rwkv_mv_h2(m.rwkv_w2[l], t, rwkv_tmp(RT_U_H2), true, 0);
                decay = rwkv_decay_h2(u, rwkv_const(l, RC_W0), rwkv_tmp(RT_DECAY));
        } else {
                GLuint t = rwkv_mv(m.rwkv_w1[l], xw, rwkv_tmp(RT_TW));
                t = rwkv_tanh(t, rwkv_tmp(RT_TW2));
                GLuint u = rwkv_mv(m.rwkv_w2[l], t, rwkv_tmp(RT_U));
                decay = rwkv_decay(u, rwkv_const(l, RC_W0), rwkv_tmp(RT_DECAY));
        }
        // O8: value residual (layer 0 records v_first).
        if (l == 0) {
            if (v_h2) {
                rwkv_vfirst_h2_ = true;
                rwkv_have_vfirst_ = true;
            } else {
                rwkv_copy(v, rwkv_vfirst_);
                rwkv_vfirst_h2_ = false;
                rwkv_have_vfirst_ = true;
            }
        } else if (have_v) {
            if (h2_v && v_h2 && rwkv_vfirst_h2_) {
                GLuint t = rwkv_mv_h2(m.rwkv_v1[l], xv, rwkv_tmp(RT_TV_H2), false, 0, xy_v);
                GLuint u = rwkv_mv_h2(m.rwkv_v2[l], t, rwkv_tmp(RT_U_H2), true, 0);
                v = rwkv_vres_h2(v, rwkv_tmp(RT_VFIRST_H2).tex, u, rwkv_const(l, RC_V0),
                                 rwkv_tmp(RT_V2_H2), true);
            } else if (h2_v) {
                if (v_h2) { v = rwkv_h2_to_h1(v, rwkv_tmp(RT_V)); v_h2 = false; }
                GLuint vf = rwkv_vfirst_h2_ ? rwkv_h2_to_h1(rwkv_tmp(RT_VFIRST_H2).tex, rwkv_vfirst_)
                                            : rwkv_vfirst_.tex;
                GLuint t = rwkv_mv_h2(m.rwkv_v1[l], xv, rwkv_tmp(RT_TV_H2), false, 0, xy_v);
                GLuint u = rwkv_mv_h2(m.rwkv_v2[l], t, rwkv_tmp(RT_U_H2), true, 0);
                v = rwkv_vres_h2(v, vf, u, rwkv_const(l, RC_V0), rwkv_tmp(RT_V2), false);
            } else {
                if (v_h2) { v = rwkv_h2_to_h1(v, rwkv_tmp(RT_V)); v_h2 = false; }
                GLuint vf = rwkv_vfirst_h2_ ? rwkv_h2_to_h1(rwkv_tmp(RT_VFIRST_H2).tex, rwkv_vfirst_)
                                            : rwkv_vfirst_.tex;
                GLuint t = rwkv_mv(m.rwkv_v1[l], xv, rwkv_tmp(RT_TV));
                GLuint u = rwkv_mv(m.rwkv_v2[l], t, rwkv_tmp(RT_U));
                v = rwkv_vres(v, vf, u, rwkv_const(l, RC_V0), rwkv_tmp(RT_V2));
            }
            vidx = RT_V2;
        }
        // O9: ICLR gate a = sigmoid(a2(a1(xa)) + a0).
        GLuint a;
        bool a_h2 = false;
        if (h2_a && gpu_h2) {
            GLuint t = rwkv_mv_h2(m.rwkv_a1[l], xa, rwkv_tmp(RT_TA_H2), false, 0, xy_a);
            a = rwkv_mv_h2(m.rwkv_a2[l], t, rwkv_tmp(RT_A_H2), true, 7, 0.5f,
                           rwkv_const(l, RC_A0));
            a_h2 = true;
        } else if (h2_a) {
            GLuint t = rwkv_mv_h2(m.rwkv_a1[l], xa, rwkv_tmp(RT_TA_H2), false, 0, xy_a);
            GLuint u = rwkv_mv_h2(m.rwkv_a2[l], t, rwkv_tmp(RT_U_H2), true, 0);
            a = rwkv_sigmoid_h2(u, rwkv_const(l, RC_A0), rwkv_tmp(RT_A), 1);
        } else {
            GLuint t = rwkv_mv(m.rwkv_a1[l], xa, rwkv_tmp(RT_TA));
            GLuint u = rwkv_mv(m.rwkv_a2[l], t, rwkv_tmp(RT_U));
            a = rwkv_sigmoid(u, rwkv_const(l, RC_A0), rwkv_tmp(RT_A), 1);
        }
        // O10: optional time-mix gate g = g2(sigmoid(g1(xg))).
        GLuint g = 0;
        bool g_h2 = false;
        if (have_gate) {
            if (h2_g) {
                GLuint t = rwkv_mv_h2(m.rwkv_g1[l], xg, rwkv_tmp(RT_TG_H2), false, 3, xy_g);
                g = rwkv_mv_h2(m.rwkv_g2[l], t, rwkv_tmp(RT_G_H2), true, 0);
                g_h2 = true;
            } else {
                GLuint t = rwkv_mv(m.rwkv_g1[l], xg, rwkv_tmp(RT_TG));
                t = rwkv_sigmoid(t, 0, rwkv_tmp(RT_TG2), 1);
                g = rwkv_mv(m.rwkv_g2[l], t, rwkv_tmp(RT_G));
            }
        }
        lap(RS_LOWRANK);
        plap.mark("rwkv_lowrank", l);
        // O11/O12: kk = l2norm(k*k_k) (*16 store), k' = k + (a-1)*k*k_a.
        GLuint kk = rwkv_l2(k, sc, rwkv_tmp(RT_KK), k_h2);
        GLuint kd = rwkv_keydelta(k, a, sc, rwkv_tmp(RT_KD), k_h2, a_h2);
        // O13/O14: the recurrence.
        GLuint y;
        if (cpu_wkv_state) {
            // Hybrid: the elementwise chain stays on the GPU, but the WKV
            // recurrence runs here in f32 on the host state, with F32 bit-cast
            // inputs/outputs.
            sync();
            auto readv = [&](RwkvTmp idx) {
                Target& t = rwkv_tmp(idx);
                vector<uint8_t> b = read_bytes(t, t.w, 1);
                vector<float> o((size_t)t.w);
                for (int i = 0; i < t.w; ++i)
                    o[(size_t)i] = x_unpack(b.data(), i, XFormat::F32);
                return o;
            };
            vector<float> rr = readv(RT_R), kdv = readv(RT_KD), vv = readv(vidx);
            vector<float> aa = readv(RT_A), kkv = readv(RT_KK), wv = readv(RT_DECAY);
            const int H = rwkv_heads_, hs = rwkv_hs_, dim = rwkv_dim_;
            vector<float> yv((size_t)dim);
            vector<float> sa((size_t)hs);
            float* S = cpu_wkv_state;
            for (int h = 0; h < H; ++h) {
                float* Sh = S + (size_t)h * hs * hs;
                const float* kkh = kkv.data() + (size_t)h * hs;
                const float* ah = aa.data() + (size_t)h * hs;
                const float* kh = kdv.data() + (size_t)h * hs;
                const float* vh = vv.data() + (size_t)h * hs;
                const float* wh = wv.data() + (size_t)h * hs;
                const float* rh = rr.data() + (size_t)h * hs;
                for (int i = 0; i < hs; ++i) {
                    double acc = 0.0; const float* Si = Sh + (size_t)i * hs;
                    for (int j = 0; j < hs; ++j) acc -= (double)Si[j] * (double)kkh[j];
                    sa[(size_t)i] = (float)acc;
                }
                for (int i = 0; i < hs; ++i) {
                    float* Si = Sh + (size_t)i * hs; const float vi = vh[i], s = sa[(size_t)i];
                    for (int j = 0; j < hs; ++j)
                        Si[j] = Si[j] * wh[j] + vi * kh[j] + s * (kkh[j] * ah[j]);
                }
                float* yh = yv.data() + (size_t)h * hs;
                for (int i = 0; i < hs; ++i) {
                    const float* Si = Sh + (size_t)i * hs; double acc = 0.0;
                    for (int j = 0; j < hs; ++j) acc += (double)Si[j] * (double)rh[j];
                    yh[i] = (float)acc;
                }
            }
            vector<uint8_t> px = x_pack(yv, XFormat::F32);
            bind_upload_tex(rwkv_tmp(RT_Y).tex);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, dim, 1, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
            y = rwkv_tmp(RT_Y).tex;
        } else {
            y = rwkv_wkv(l, r, kd, v, a, kk, decay, rwkv_tmp(RT_Y), r_h2, dc_h2, v_h2, a_h2);
        }
        lap(RS_WKV);
        plap.mark("rwkv_wkv", l);
        // O15: per-head group norm + ln_x affine.
        y = rwkv_gn(y, rwkv_const(l, RC_LNX), rwkv_tmp(RT_Y2));
        lap(RS_GN);
        plap.mark("rwkv_gn", l);
        // O16+O17: r_k bonus (uses the delta key) fused with optional gate g.
        y = rwkv_rk(kd, r, sc, v, y, rwkv_tmp(RT_Y), have_gate ? g : 0, g_h2, r_h2, v_h2);
        lap(RS_RK);
        lap(RS_GATE);
        plap.mark("rwkv_rk_gate", l);
        // O18/O19: W_o + residual (F32).  With H=2, fuse the residual add into
        // rwkv_mv_h2 (act=5 for H=1 input resid, act=8 for H=2 resid).
        {
            if (h2 && rwkv_h2_ok(m.wo[l])) {
                Target& wo_out = (resid == rwkv_tmp(RT_RES_H2).tex) ? rwkv_tmp(RT_RES2_H2) : rwkv_tmp(RT_RES_H2);
                resid = rwkv_mv_h2(m.wo[l], y, wo_out, false, is_res_h2 ? 8 : 5, 0.5f, resid);
                is_res_h2 = true;
            } else {
                if (is_res_h2) {
                    resid = rwkv_h2_to_h1(resid, rwkv_tmp(RT_RES));
                    is_res_h2 = false;
                }
                Target& wo_out = (resid == rwkv_tmp(RT_RES).tex) ? rwkv_tmp(RT_RES2) : rwkv_tmp(RT_RES);
                if (needs_finish()) {
                    GLuint wo_t = rwkv_mv(m.wo[l], y, rwkv_tmp(RT_U));
                    resid = rwkv_res_add(resid, wo_t, wo_out);
                } else {
                    matvec_add(m.wo[l], y, resid, wo_out, act_fmt_);
                    resid = wo_out.tex;
                }
            }
        }
        lap(RS_MV);
        plap.mark("rwkv_wo", l);
        // O20-O22: ffn norm, its token shift and the channel-mix lerp.
        Target& shF = sh(1, ppar);              // previous token's xn2 (the lerp's SH)
        Target& xn2T = pp ? sh(1, par) : rwkv_tmp(RT_XN2);
        GLuint xn2 = ln_affine(resid, rwkv_const(l, RC_ATTNorm2), xn2T, is_res_h2);
        GLuint xk2 = rwkv_lerp(xn2, shF.tex, rwkv_const(l, RC_CMLERP), 0, 1, rwkv_tmp(RT_XR));
        if (!pp) rwkv_copy(xn2, shF);
        cm_lap(CMP_PRE);
        plap.mark("rwkv_cm_pre", l);
        // DeepEmbed (metadata key 24): the channel mix hidden is multiplied by a
        // per-token, per-layer modulation vector.  With RWKV_DE_GPU=1 (default)
        // s1/semb/s2/s0 stay on GPU textures for zero mid-layer host syncs;
        // RWKV_DE_GPU=0 reads `xn2` back and computes `mod` on the host.
        const bool de = de_store != nullptr && m.has_de();
        const bool cm_h2 = h2 && rwkv_cm_h2_on();
        const bool use_cm_h2 = m.ffn_chunked
            ? (cm_h2 && rwkv_h2_ok(m.w1a[l]) && rwkv_h2_ok(m.w1b[l]) &&
               rwkv_h2_ok(m.w2a[l]) && rwkv_h2_ok(m.w2b[l]) &&
               m.w1a[l].rows == rwkv_tmp(RT_CMH_H2).w * 2 &&
               m.w1b[l].rows == rwkv_tmp(RT_CMH3_H2).w * 2)
            : (cm_h2 && rwkv_h2_ok(m.w1[l]) && rwkv_h2_ok(m.w2[l]) &&
               m.w1[l].rows == rwkv_tmp(RT_CMH_H2).w * 2);
        GLuint mod_a = 0, mod_b = 0;
        if (de) {
                if (rwkv_de_gpu_) {
                        GLuint proj = rwkv_mv_h2(rwkv_de_s1_[(size_t)l], xn2,
                                                 rwkv_tmp(RT_DEPROJ_H2), false, 0);
                        GLuint ss = rwkv_de_ss(l, proj, rwkv_tmp(RT_DESS_H2));
                        GLuint ma2 = rwkv_mv_h2(rwkv_de_s2a_[(size_t)l], ss,
                                                rwkv_tmp(RT_DEMOD_H2), true, 5, 0.5f,
                                                rwkv_de_s0a_[(size_t)l]);
                        GLuint mb2 = m.ffn_chunked
                            ? rwkv_mv_h2(rwkv_de_s2b_[(size_t)l], ss,
                                         rwkv_tmp(RT_DEMOD2_H2), true, 5, 0.5f,
                                         rwkv_de_s0b_[(size_t)l])
                            : 0;
                        if (use_cm_h2) {
                                mod_a = ma2;
                                mod_b = mb2;
                        } else {
                                mod_a = rwkv_h2_to_h1(ma2, rwkv_tmp(RT_DEMOD));
                                if (m.ffn_chunked)
                                        mod_b = rwkv_h2_to_h1(mb2, rwkv_tmp(RT_DEMOD2));
                        }
                } else {
                        sync();
                        vector<uint8_t> b = read_bytes(xn2T, xn2T.w, 1);
                        vector<float> xn2v((size_t)xn2T.w);
                        for (int i = 0; i < xn2T.w; ++i)
                                xn2v[(size_t)i] = x_unpack(b.data(), i, XFormat::F32);
                        const int dim = m.dim, hidden = m.hidden, rank = m.de.rank;
                        vector<float> semb((size_t)m.de.de_dim), mod((size_t)hidden);
                        de_store->row(token, l, semb.data());
                        de_modulate(m.de_s1_ptr() + (size_t)l * dim * rank,
                                    m.de_s2_ptr() + (size_t)l * hidden * rank,
                                    m.de_s0_ptr() + (size_t)l * hidden,
                                    semb.data(), xn2v.data(), dim, rank,
                                    mod.data(), 0, hidden);
                        auto upload_h1 = [&](Target& t, const float* src, int n) {
                                if (t.tex == 0 || t.w != n || t.h != 1) t = make_target(n, 1);
                                vector<uint8_t> px = x_pack(src, n, XFormat::F32);
                                bind_upload_tex(t.tex);
                                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, n, 1, GL_RGBA,
                                                GL_UNSIGNED_BYTE, px.data());
                                return t.tex;
                        };
                        auto upload_h2 = [&](Target& t, const float* src, int n) {
                                const int hw = n / 2;
                                if (t.tex == 0 || t.w != hw || t.h != 2) t = make_target(hw, 2);
                                vector<float> h2buf((size_t)n);
                                for (int i = 0; i < hw; ++i) {
                                        h2buf[(size_t)i] = src[2 * i];
                                        h2buf[(size_t)hw + i] = src[2 * i + 1];
                                }
                                vector<uint8_t> px = x_pack(h2buf, XFormat::F32);
                                bind_upload_tex(t.tex);
                                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, hw, 2, GL_RGBA,
                                                GL_UNSIGNED_BYTE, px.data());
                                return t.tex;
                        };
                        const int nA = m.ffn_chunked ? m.w1a[l].rows : hidden;
                        mod_a = use_cm_h2
                            ? upload_h2(rwkv_tmp(RT_DEMOD_H2), mod.data(), nA)
                            : upload_h1(rwkv_tmp(RT_DEMOD), mod.data(), nA);
                        if (m.ffn_chunked) {
                                mod_b = use_cm_h2
                                    ? upload_h2(rwkv_tmp(RT_DEMOD2_H2), mod.data() + nA, m.w1b[l].rows)
                                    : upload_h1(rwkv_tmp(RT_DEMOD2), mod.data() + nA, m.w1b[l].rows);
                        }
                }
                cm_lap(CMP_DE);
                plap.mark("rwkv_cm_de", l);
        }
        // O23-O25: key matvec -> relu^2 -> value matvec + residual.  The key is
        // chunked on VC4 (split_rwkv); the two halves recombine at the value add.
        // The cm_lap calls below are the RWKV_PROFILE sub-laps (the file's lap
        // helper); with the switch off they are one boolean test each.
        if (m.ffn_chunked) {
            if (use_cm_h2) {
                Target& mid_h2 = (resid == rwkv_tmp(RT_RES_H2).tex) ? rwkv_tmp(RT_RES2_H2) : rwkv_tmp(RT_RES_H2);
                Target& fin_h2 = (resid == rwkv_tmp(RT_RES_H2).tex) ? rwkv_tmp(RT_RES_H2) : rwkv_tmp(RT_RES2_H2);
                GLuint ha = rwkv_mv_h2(m.w1a[l], xk2, rwkv_tmp(RT_CMH_H2), false,
                                       de ? 4 : 1, 0.5f, mod_a);
                cm_lap(CMP_KEY_A);
                plap.mark("rwkv_cm_key_a", l);
                GLuint hb = rwkv_mv_h2(m.w1b[l], xk2, rwkv_tmp(RT_CMH3_H2), false,
                                       de ? 4 : 1, 0.5f, mod_b);
                cm_lap(CMP_KEY_B);
                plap.mark("rwkv_cm_key_b", l);
                GLuint ca = rwkv_mv_h2(m.w2a[l], ha, mid_h2, true, is_res_h2 ? 8 : 5, 0.5f, resid);
                cm_lap(CMP_VAL_A);
                plap.mark("rwkv_cm_val_a", l);
                GLuint cm_fin = rwkv_mv_h2(m.w2b[l], hb, fin_h2, true, 8, 0.5f, ca);
                cm_lap(CMP_VAL_B);
                plap.mark("rwkv_cm_val_b", l, false);
                return finish(cm_fin);
            }
            if (is_res_h2) {
                resid = rwkv_h2_to_h1(resid, rwkv_tmp(RT_RES));
                is_res_h2 = false;
            }
            Target& mid = (resid == rwkv_tmp(RT_RES).tex) ? rwkv_tmp(RT_RES2) : rwkv_tmp(RT_RES);
            Target& fin = (resid == rwkv_tmp(RT_RES).tex) ? rwkv_tmp(RT_RES) : rwkv_tmp(RT_RES2);
            GLuint ha = rwkv_mv(m.w1a[l], xk2, rwkv_tmp(RT_CMH));
            cm_lap(CMP_KEY_A);
            plap.mark("rwkv_cm_key_a", l);
            ha = act_sqrelu(ha, rwkv_tmp(RT_CMH2));
            // The modulation lands in the key's own target, which the relu^2
            // above has just left.
            if (de) ha = rwkv_mul_w(ha, mod_a, rwkv_tmp(RT_CMH), m.w1a[l].rows);
            cm_lap(CMP_SQ_A);
            plap.mark("rwkv_cm_sq_a", l);
            GLuint hb = rwkv_mv(m.w1b[l], xk2, rwkv_tmp(RT_CMH3));
            cm_lap(CMP_KEY_B);
            plap.mark("rwkv_cm_key_b", l);
            hb = act_sqrelu(hb, rwkv_tmp(RT_CMH4));
            if (de) hb = rwkv_mul_w(hb, mod_b, rwkv_tmp(RT_CMH3), m.w1b[l].rows);
            cm_lap(CMP_SQ_B);
            plap.mark("rwkv_cm_sq_b", l);
            // mid != resid; the final add reuses resid's (now dead) buffer.
            if (needs_finish()) {
                GLuint ca = rwkv_mv(m.w2a[l], ha, rwkv_tmp(RT_U));
                cm_lap(CMP_VAL_A);
                plap.mark("rwkv_cm_val_a", l);
                GLuint mid_r = rwkv_res_add(resid, ca, mid);
                cm_lap(CMP_ADD_A);
                plap.mark("rwkv_cm_add_a", l);
                GLuint cb = rwkv_mv(m.w2b[l], hb, rwkv_tmp(RT_U));
                cm_lap(CMP_VAL_B);
                plap.mark("rwkv_cm_val_b", l);
                GLuint cm_fin = rwkv_res_add(mid_r, cb, fin);
                cm_lap(CMP_ADD_B);
                plap.mark("rwkv_cm_add_b", l, false);
                return finish(cm_fin);
            }
            // Fused path (Xe): the add is inside the matvec, so add_a/add_b are
            // 0 and val_a/val_b carry the add.
            matvec_add(m.w2a[l], ha, resid, mid, act_fmt_);
            cm_lap(CMP_VAL_A);
            plap.mark("rwkv_cm_val_a", l);
            matvec_add(m.w2b[l], hb, mid.tex, fin, act_fmt_);
            cm_lap(CMP_VAL_B);
            plap.mark("rwkv_cm_val_b", l, false);
            return finish(fin.tex);
        }
        if (use_cm_h2) {
            Target& cm_out = (resid == rwkv_tmp(RT_RES_H2).tex) ? rwkv_tmp(RT_RES2_H2) : rwkv_tmp(RT_RES_H2);
            GLuint h = rwkv_mv_h2(m.w1[l], xk2, rwkv_tmp(RT_CMH_H2), false,
                                  de ? 4 : 1, 0.5f, mod_a);
            cm_lap(CMP_KEY);
            plap.mark("rwkv_cm_key", l);
            GLuint cm_fin = rwkv_mv_h2(m.w2[l], h, cm_out, true, is_res_h2 ? 8 : 5, 0.5f, resid);
            cm_lap(CMP_VAL);
            plap.mark("rwkv_cm_val", l, false);
            return finish(cm_fin);
        }
        if (is_res_h2) {
            resid = rwkv_h2_to_h1(resid, rwkv_tmp(RT_RES));
            is_res_h2 = false;
        }
        Target& cm_out = (resid == rwkv_tmp(RT_RES).tex) ? rwkv_tmp(RT_RES2) : rwkv_tmp(RT_RES);
        GLuint h = rwkv_mv(m.w1[l], xk2, rwkv_tmp(RT_CMH));
        cm_lap(CMP_KEY);
        plap.mark("rwkv_cm_key", l);
        h = act_sqrelu(h, rwkv_tmp(RT_CMH2));
        if (de) h = rwkv_mul_w(h, mod_a, rwkv_tmp(RT_CMH), m.w1[l].rows);
        cm_lap(CMP_SQ);
        plap.mark("rwkv_cm_sq", l);
        if (needs_finish()) {
            GLuint cm_t = rwkv_mv(m.w2[l], h, rwkv_tmp(RT_U));
            cm_lap(CMP_VAL);
            plap.mark("rwkv_cm_val", l);
            GLuint cm_fin = rwkv_res_add(resid, cm_t, cm_out);
            cm_lap(CMP_ADD);
            plap.mark("rwkv_cm_add", l, false);
            return finish(cm_fin);
        }
        matvec_add(m.w2[l], h, resid, cm_out, act_fmt_);
        cm_lap(CMP_VAL);
        plap.mark("rwkv_cm_val", l, false);
        return finish(cm_out.tex);
}

void GPU::precompile_rwkv(const Model& m, bool need_decode, bool need_batch, bool wkv_cpu, bool de_active){
        const int dim = rwkv_dim_ > 0 ? rwkv_dim_ : m.dim;
        const int H = rwkv_heads_ > 0 ? rwkv_heads_ : m.heads;
        const int hs = rwkv_hs_ > 0 ? rwkv_hs_ : m.rwkv.head_size;
        const bool pp = rwkv_shift_pp();
        const bool h2 = rwkv_h2_on() && (dim & 1) == 0;
        const bool cm_h2 = h2 && rwkv_cm_h2_on();
        const bool have_gate = m.rwkv.gate && !m.rwkv_g1.empty();
        bool any_lerp6 = false, any_lerp1 = false;
        bool any_h2_w = false, any_h1_w = false;
        bool any_h2_v = false, any_h1_v = false;
        bool any_h2_a = false, any_h1_a = false;
        bool any_h2_g = false, any_h1_g = false;
        bool any_h2_res = false, any_h2_res2 = false, any_h1_res = false;
        bool any_h2_to_h1 = false, any_h1_cm = false;
        for (int l = 0; l < m.layers; ++l) {
                const bool h2_rkv = h2 && l < (int)m.rwkv_r.size() &&
                                    rwkv_h2_ok(m.rwkv_r[l]) && rwkv_h2_ok(m.rwkv_k[l]) &&
                                    rwkv_h2_ok(m.rwkv_v[l]);
                const bool h2_w = h2 && l < (int)m.rwkv_w1.size() &&
                                  rwkv_h2_ok(m.rwkv_w1[l]) && rwkv_h2_ok(m.rwkv_w2[l]);
                const bool have_v = (l > 0) && l < (int)m.rwkv_v1.size() && m.rwkv_v1[l].rows > 0;
                const bool h2_v = !have_v || (h2 && rwkv_h2_ok(m.rwkv_v1[l]) && rwkv_h2_ok(m.rwkv_v2[l]));
                const bool h2_a = h2 && l < (int)m.rwkv_a1.size() &&
                                  rwkv_h2_ok(m.rwkv_a1[l]) && rwkv_h2_ok(m.rwkv_a2[l]);
                const bool h2_g = !have_gate || (h2 && l < (int)m.rwkv_g1.size() &&
                                                 rwkv_h2_ok(m.rwkv_g1[l]) && rwkv_h2_ok(m.rwkv_g2[l]));
                if (h2_rkv && h2_w && h2_v && h2_a && h2_g) any_lerp6 = true;
                else any_lerp1 = true;
                if (h2_rkv) any_h2_to_h1 = true;
                if (h2_w) any_h2_w = true; else any_h1_w = true;
                if (have_v) { if (h2_v) any_h2_v = true; else any_h1_v = true; }
                if (h2_a) any_h2_a = true; else any_h1_a = true;
                if (have_gate) { if (h2_g) any_h2_g = true; else any_h1_g = true; }
                const bool h2_wo = h2 && l < (int)m.wo.size() && rwkv_h2_ok(m.wo[l]);
                if (h2_wo) any_h2_res = true; else any_h1_res = true;
                if (m.ffn_chunked) {
                        const bool h2_cm = cm_h2 && l < (int)m.w1a.size() &&
                                           rwkv_h2_ok(m.w1a[l]) && rwkv_h2_ok(m.w1b[l]) &&
                                           rwkv_h2_ok(m.w2a[l]) && rwkv_h2_ok(m.w2b[l]);
                        if (h2_cm) any_h2_res2 = true;
                        else { any_h1_res = true; any_h1_cm = true; }
                } else {
                        const bool h2_cm = cm_h2 && l < (int)m.w1.size() &&
                                           rwkv_h2_ok(m.w1[l]) && rwkv_h2_ok(m.w2[l]);
                        if (h2_cm) any_h2_res = true;
                        else { any_h1_res = true; any_h1_cm = true; }
                }
        }
        auto pre_h2 = [&](const Mat& mat, bool x_h2, int act, bool allow_h2 = true) {
                if (mat.rows <= 0) return;
                if (need_decode) {
                        if (allow_h2 && h2 && rwkv_h2_ok(mat)) {
                                if (mat.type == WeightType::INT4) {
                                        const string key = "rwkv_q4_h2_" + to_string(mat.rows) + "_" +
                                                           to_string(mat.cols) + (mat.fmt4 ? "_f4" : "") +
                                                           (x_h2 ? "_x2" : "") +
                                                           (act ? ("_a" + to_string(act)) : "");
                                        x_prog(key, ::rwkv_q4_h2(mat.rows, mat.cols, mat.fmt4, x_h2, act));
                                } else {
                                        const bool wr = wf(mat.type).wrow && mat.has_row_scale();
                                        const string key = "rwkv_q8_h2_" + to_string(mat.rows) + "_" +
                                                           to_string(mat.cols) + (wr ? "_r" : "") +
                                                           (x_h2 ? "_x2" : "") +
                                                           (act ? ("_a" + to_string(act)) : "");
                                        x_prog(key, ::rwkv_q8_h2(mat.rows, mat.cols, wr, x_h2, act));
                                }
                        } else {
                                precompile_matvec_to(mat, false);
                        }
                }
                if (need_batch && wf_can(mat.type, WStage::Batch)) {
                        if (mat.type == WeightType::INT4) {
                                x_q4_batch(mat.rows, mat.cols, mat.fmt4);
                        } else {
                                const bool wrow = wf(mat.type).wrow && mat.has_row_scale();
                                if (!env_zero("RWKV_PREFILL_H2") && act_fmt_ == XFormat::F32)
                                        x_rwkv_q8_batch_h2(mat.rows, mat.cols, wrow);
                                x_q8_batch(mat.rows, mat.cols, wrow);
                        }
                }
        };
        if (need_decode) {
                const bool gpu_h2 = !wkv_cpu;
                const string rf = x_format_name(res_fmt_);
                const string af = x_format_name(act_fmt_);
                x_prog("lns_" + to_string(dim) + "_" + rf, rwkv_ln_stats(dim, res_fmt_));
                x_prog("lnn_" + to_string(dim) + "_" + rf, rwkv_ln_norm(dim, res_fmt_));
                if (any_h2_res || any_h2_res2) {
                        x_prog("lns_" + to_string(dim) + "_" + rf + "_h2", rwkv_ln_stats(dim, res_fmt_, true));
                        x_prog("lnn_" + to_string(dim) + "_" + rf + "_h2", rwkv_ln_norm(dim, res_fmt_, true));
                }
                if (any_lerp6) {
                        x_prog("rwkv_lerp6_" + to_string(dim), ::rwkv_lerp6(dim));
                }
                if (any_lerp1) {
                        for (int w = 0; w < 6; ++w)
                                x_prog("rwkv_lerp_" + to_string(dim) + "_" + to_string(w) + "_6",
                                       ::rwkv_lerp(dim, w, 6));
                }
                x_prog("rwkv_lerp_" + to_string(dim) + "_0_1", ::rwkv_lerp(dim, 0, 1));
                x_prog("rwkv_copy_" + to_string(dim) + "_" + af, copy_act(dim, act_fmt_));
                (void)pp;
                if (any_h2_w && !gpu_h2) x_prog("rwkv_decay_h2_" + to_string(dim), ::rwkv_decay_h2(dim));
                if (any_h1_w) x_prog("rwkv_decay_" + to_string(dim), ::rwkv_decay(dim));
                if (any_h2_v) {
                        if (gpu_h2 && any_h2_to_h1)
                                x_prog("rwkv_vres_h2_" + to_string(dim) + "_v2", ::rwkv_vres_h2(dim, true));
                        else
                                x_prog("rwkv_vres_h2_" + to_string(dim), ::rwkv_vres_h2(dim, false));
                }
                if (any_h1_v) x_prog("rwkv_vres_" + to_string(dim), ::rwkv_vres(dim));
                if (any_h2_a && !gpu_h2) x_prog("rwkv_sig_h2_" + to_string(dim) + "_b_1", ::rwkv_sigmoid_h2(dim, true, 1));
                if (any_h1_a) x_prog("rwkv_sig_" + to_string(dim) + "_b_1", ::rwkv_sigmoid(dim, true, 1));
                const bool k_h2_pre = gpu_h2 && any_h2_to_h1;
                const bool a_h2_pre = gpu_h2 && any_h2_a;
                const bool d_h2_pre = gpu_h2 && any_h2_w;
                x_prog("rwkv_l2s_" + to_string(dim) + "_" + to_string(hs) + (k_h2_pre ? "_h2" : ""),
                       rwkv_l2_stats(dim, hs, k_h2_pre));
                x_prog("rwkv_l2n_" + to_string(dim) + "_" + to_string(hs) + (k_h2_pre ? "_h2" : ""),
                       rwkv_l2_norm(dim, hs, k_h2_pre));
                x_prog("rwkv_kd_" + to_string(dim) + (k_h2_pre ? "_k2" : "") + (a_h2_pre ? "_a2" : ""),
                       ::rwkv_keydelta(dim, k_h2_pre, a_h2_pre));
                if (!wkv_cpu && H > 0 && hs > 0) {
                        const string shape = to_string(H) + "_" + to_string(hs);
                        x_prog("rwkv_wkv_sa_" + shape, ::rwkv_wkv_sa(H, hs));
                        x_prog("rwkv_wkv_up_" + shape +
                               (d_h2_pre ? "_d2" : "") + (k_h2_pre ? "_v2" : "") + (a_h2_pre ? "_a2" : ""),
                               ::rwkv_wkv_update(H, hs, d_h2_pre, k_h2_pre, a_h2_pre));
                        x_prog("rwkv_wkv_out_" + shape + (k_h2_pre ? "_r2" : ""),
                               ::rwkv_wkv_out(H, hs, k_h2_pre));
                }
                x_prog("rwkv_gns_" + to_string(dim) + "_" + to_string(hs), rwkv_gn_stats(dim, hs));
                x_prog("rwkv_gnn_" + to_string(dim) + "_" + to_string(hs), rwkv_gn_norm(dim, hs));
                x_prog("rwkv_rkr_" + to_string(dim) + "_" + to_string(hs) + (k_h2_pre ? "_r2" : ""),
                       rwkv_rk_reduce(dim, hs, k_h2_pre));
                if (m.rwkv.gate) {
                        if (any_h2_g)
                                x_prog("rwkv_rkag_h2_" + to_string(dim) + "_" + to_string(hs) + (k_h2_pre ? "_v2" : ""),
                                       rwkv_rk_add_gate_h2(dim, hs, k_h2_pre));
                        if (any_h1_g)
                                x_prog("rwkv_rkag_" + to_string(dim) + "_" + to_string(hs), rwkv_rk_add_gate(dim, hs));
                } else {
                        x_prog("rwkv_rka_" + to_string(dim) + "_" + to_string(hs) + (k_h2_pre ? "_v2" : ""),
                               rwkv_rk_add(dim, hs, k_h2_pre));
                }
                if (any_h2_to_h1 && !gpu_h2)
                        x_prog("rwkv_h2_to_h1_" + to_string(dim), ::rwkv_h2_to_h1(dim));
                if (any_h1_res && needs_finish())
                        x_prog("rwkv_res_add_" + to_string(dim), ::rwkv_res_add(dim));
                if (any_h1_w && m.rwkv.r_w > 0)
                        x_prog("rwkv_tanh_" + to_string(m.rwkv.r_w), ::rwkv_tanh(m.rwkv.r_w));
                if (any_h1_g && m.rwkv.gate && m.rwkv.r_g > 0)
                        x_prog("rwkv_sig_" + to_string(m.rwkv.r_g) + "_1", ::rwkv_sigmoid(m.rwkv.r_g, false, 1));
                if (any_h1_cm) {
                        if (m.ffn_chunked) {
                                if (rwkv_tmp(RT_CMH2).w > 0) {
                                        x_prog("act_sqrelu_" + to_string(rwkv_tmp(RT_CMH2).w) + "_" + af,
                                               ::act_sqrelu(rwkv_tmp(RT_CMH2).w, act_fmt_));
                                        if (de_active)
                                                x_prog("rwkv_mul_" + to_string(rwkv_tmp(RT_CMH2).w) + "_0",
                                                       ::rwkv_mul(rwkv_tmp(RT_CMH2).w, 0));
                                }
                                if (rwkv_tmp(RT_CMH4).w > 0) {
                                        x_prog("act_sqrelu_" + to_string(rwkv_tmp(RT_CMH4).w) + "_" + af,
                                               ::act_sqrelu(rwkv_tmp(RT_CMH4).w, act_fmt_));
                                        if (de_active)
                                                x_prog("rwkv_mul_" + to_string(rwkv_tmp(RT_CMH4).w) + "_0",
                                                       ::rwkv_mul(rwkv_tmp(RT_CMH4).w, 0));
                                }
                        } else if (rwkv_tmp(RT_CMH2).w > 0) {
                                x_prog("act_sqrelu_" + to_string(rwkv_tmp(RT_CMH2).w) + "_" + af,
                                       ::act_sqrelu(rwkv_tmp(RT_CMH2).w, act_fmt_));
                                if (de_active)
                                        x_prog("rwkv_mul_" + to_string(rwkv_tmp(RT_CMH2).w) + "_0",
                                               ::rwkv_mul(rwkv_tmp(RT_CMH2).w, 0));
                        }
                }
        }
        bool pre_res_h2 = false;
        for (int l = 0; l < m.layers; ++l) {
                const bool gpu_h2 = !wkv_cpu;
                const bool h2_w = h2 && rwkv_h2_ok(m.rwkv_w1[l]) && rwkv_h2_ok(m.rwkv_w2[l]);
                const bool have_v = (l > 0) && l < (int)m.rwkv_v1.size() && m.rwkv_v1[l].rows > 0;
                const bool h2_v = have_v && h2 && rwkv_h2_ok(m.rwkv_v1[l]) && rwkv_h2_ok(m.rwkv_v2[l]);
                const bool h2_a = h2 && rwkv_h2_ok(m.rwkv_a1[l]) && rwkv_h2_ok(m.rwkv_a2[l]);
                const bool h2_g = have_gate && l < (int)m.rwkv_g1.size() &&
                                  h2 && rwkv_h2_ok(m.rwkv_g1[l]) && rwkv_h2_ok(m.rwkv_g2[l]);
                pre_h2(m.rwkv_r[l], false, 0);
                pre_h2(m.rwkv_k[l], false, 0);
                pre_h2(m.rwkv_v[l], false, 0);
                pre_h2(m.rwkv_w1[l], false, h2_w ? 2 : 0);
                pre_h2(m.rwkv_w2[l], h2_w, (h2_w && gpu_h2) ? 6 : 0);
                if (l < (int)m.rwkv_v1.size()) pre_h2(m.rwkv_v1[l], false, 0);
                if (l < (int)m.rwkv_v2.size()) pre_h2(m.rwkv_v2[l], h2_v, 0);
                pre_h2(m.rwkv_a1[l], false, 0);
                pre_h2(m.rwkv_a2[l], h2_a, (h2_a && gpu_h2) ? 7 : 0);
                if (l < (int)m.rwkv_g1.size()) pre_h2(m.rwkv_g1[l], false, h2_g ? 3 : 0);
                if (l < (int)m.rwkv_g2.size()) pre_h2(m.rwkv_g2[l], h2_g, 0);
                const bool h2_wo = h2 && rwkv_h2_ok(m.wo[l]);
                pre_h2(m.wo[l], false, h2_wo ? (pre_res_h2 ? 8 : 5) : 0);
                if (h2_wo) pre_res_h2 = true;
                else {
                        pre_res_h2 = false;
                        if (need_decode && !needs_finish())
                                precompile_matvec_add(m.wo[l], act_fmt_, false);
                }
                if (m.ffn_chunked) {
                        const bool h2_cm = cm_h2 && rwkv_h2_ok(m.w1a[l]) && rwkv_h2_ok(m.w1b[l]) &&
                                           rwkv_h2_ok(m.w2a[l]) && rwkv_h2_ok(m.w2b[l]);
                        const int cm_act = h2_cm ? (de_active ? 4 : 1) : 0;
                        pre_h2(m.w1a[l], false, cm_act, h2_cm);
                        pre_h2(m.w1b[l], false, cm_act, h2_cm);
                        pre_h2(m.w2a[l], h2_cm, h2_cm ? (pre_res_h2 ? 8 : 5) : 0, h2_cm);
                        pre_h2(m.w2b[l], h2_cm, h2_cm ? 8 : 0, h2_cm);
                        if (h2_cm) pre_res_h2 = true;
                        else {
                                pre_res_h2 = false;
                                if (need_decode && !needs_finish()) {
                                        precompile_matvec_add(m.w2a[l], act_fmt_, false);
                                        precompile_matvec_add(m.w2b[l], act_fmt_, false);
                                }
                        }
                } else {
                        const bool h2_cm = cm_h2 && rwkv_h2_ok(m.w1[l]) && rwkv_h2_ok(m.w2[l]);
                        const int cm_act = h2_cm ? (de_active ? 4 : 1) : 0;
                        pre_h2(m.w1[l], false, cm_act, h2_cm);
                        pre_h2(m.w2[l], h2_cm, h2_cm ? (pre_res_h2 ? 8 : 5) : 0, h2_cm);
                        if (h2_cm) pre_res_h2 = true;
                        else {
                                pre_res_h2 = false;
                                if (need_decode && !needs_finish())
                                        precompile_matvec_add(m.w2[l], act_fmt_, false);
                        }
                }
        }
        if (need_decode && de_active && rwkv_de_gpu_) {
                x_prog("rwkv_de_ss_" + to_string(rwkv_de_rank_) + "_" + to_string(rwkv_layers_),
                       ::rwkv_de_ss(rwkv_de_rank_, rwkv_layers_));
                auto pre_de = [&](const Mat& mat, bool x_h2, int act) {
                        if (mat.rows <= 0) return;
                        const bool wr = wf(mat.type).wrow && mat.has_row_scale();
                        const string key = "rwkv_q8_h2_" + to_string(mat.rows) + "_" +
                                           to_string(mat.cols) + (wr ? "_r" : "") +
                                           (x_h2 ? "_x2" : "") +
                                           (act ? ("_a" + to_string(act)) : "");
                        x_prog(key, ::rwkv_q8_h2(mat.rows, mat.cols, wr, x_h2, act));
                };
                if (!rwkv_de_s1_.empty()) pre_de(rwkv_de_s1_[0], false, 0);
                if (!rwkv_de_s2a_.empty()) pre_de(rwkv_de_s2a_[0], true, 5);
                if (!rwkv_de_s2b_.empty()) pre_de(rwkv_de_s2b_[0], true, 5);
                if (any_h1_cm) {
                        if (rwkv_tmp(RT_DEMOD).w > 0)
                                x_prog("rwkv_h2_to_h1_" + to_string(rwkv_tmp(RT_DEMOD).w),
                                       ::rwkv_h2_to_h1(rwkv_tmp(RT_DEMOD).w));
                        if (m.ffn_chunked && rwkv_tmp(RT_DEMOD2).w > 0)
                                x_prog("rwkv_h2_to_h1_" + to_string(rwkv_tmp(RT_DEMOD2).w),
                                       ::rwkv_h2_to_h1(rwkv_tmp(RT_DEMOD2).w));
                }
        }
}


