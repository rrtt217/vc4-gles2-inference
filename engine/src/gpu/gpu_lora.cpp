// MMAD LoRA runtime (adapter_type = 2) for the fused GPU layer loop.
//
// The frozen base matrices stay on their own textures and kernels.  Each
// adapter projection is evaluated as two low-rank GPU draws:
//   h     = A * x                  (rank values, F32 target)
//   y    += scale * B * h           (added into the existing projection stream)
// Modules that share an input (q/k/v, gate/up) are stacked into one A texture
// and one B texture, so the whole layer pays two draws per shared group.

#include "gpu/gpu.h"
#include "gpu/gpu_internal.h"
#include "core/adapter.h"
#include "core/model.h"
#include "shaders/shaders.h"
#include "core/xformat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using std::string;
using std::vector;

namespace {
struct RawLora {
    bool has = false;
    int rank = 0;
    float scale = 0.0f;
    const AdapterTensor* a = nullptr;
    const AdapterTensor* b = nullptr;
};

int xf_vpt(XFormat f) {
    if (f == XFormat::I16_2 || f == XFormat::BF16) return 2;
    if (f == XFormat::I8_4) return 4;
    return 1;
}

bool lora_ffn_can_fuse(int rg, bool has_g, int ru, bool has_u, XFormat out_fmt, XFormat wfmt) {
    const int step = (wfmt == XFormat::I8_4) ? 4 : (wfmt == XFormat::BF16) ? 2 : 1;
    const int fetches = (has_g ? (rg + step - 1) / step : 0) +
                        (has_u ? (ru + step - 1) / step : 0);
    // VC4's QPU register allocator fails on fused loraF when unrolled fetches
    // across packed outputs exceed 32 (e.g. f32 r=16 gate+up with I16_2 -> 64).
    // Keep fused loraF within 32 and split into proj_fmt add + SwiGLU above it.
    return fetches * xf_vpt(out_fmt) <= 32;
}

bool supported_lora_formats(XFormat res, XFormat proj, string* err) {
    if (proj != XFormat::I24_1 && proj != XFormat::F32) {
        if (err) *err = string("LoRA needs PROJ=i24 or f32, got ") + x_format_name(proj);
        return false;
    }
    const int v = xf_vpt(res);
    if (res == XFormat::S24_1 || v == 4) {
        if (err) *err = string("LoRA does not support residual format ") + x_format_name(res);
        return false;
    }
    return true;
}

bool build_raw(const Adapter& a, int layers, int dim, int hidden, int q_out, int kv_out,
               vector<vector<RawLora>>& raw, string* err) {
    raw.assign((size_t)layers, vector<RawLora>(7));
    const auto& mods = a.modules();
    const auto& ts = a.tensors();
    for (size_t i = 0; i < mods.size(); ++i) {
        const AdapterModule& m = mods[i];
        if (m.layer >= layers) {
            if (err) *err = "LoRA module layer out of range: " + std::to_string(m.layer);
            return false;
        }
        if (m.target_id > 6) {
            if (err) *err = "LoRA module target " + std::to_string(m.target_id) +
                            " (conv in/out projection) is not implemented";
            return false;
        }
        if (m.rank == 0 || m.a_index >= ts.size() || m.b_index >= ts.size()) {
            if (err) *err = "LoRA module has invalid rank or tensor index";
            return false;
        }
        const AdapterTensor& A = ts[m.a_index];
        const AdapterTensor& B = ts[m.b_index];
        int in_exp = 0, out_exp = 0;
        switch (m.target_id) {
            case 0: in_exp = dim; out_exp = q_out; break;
            case 1: case 2: in_exp = dim; out_exp = kv_out; break;
            case 3: in_exp = q_out; out_exp = dim; break;
            case 4: case 5: in_exp = dim; out_exp = hidden; break;
            default: in_exp = hidden; out_exp = dim; break; // down_proj
        }
        if (A.rows != (uint32_t)m.rank || B.cols != (uint32_t)m.rank ||
            A.cols != (uint32_t)in_exp || B.rows != (uint32_t)out_exp) {
            if (err) *err = "LoRA module " + std::to_string(m.layer) + "/" +
                            std::to_string(m.target_id) + " shape does not match geometry";
            return false;
        }
        RawLora& r = raw[(size_t)m.layer][m.target_id];
        if (r.has) {
            if (err) *err = "duplicate LoRA module " + std::to_string(m.layer) + "/" +
                            std::to_string(m.target_id);
            return false;
        }
        r.has = true;
        r.rank = m.rank;
        r.scale = m.scale;
        r.a = &A;
        r.b = &B;
    }
    return true;
}
}  // namespace

bool GPU::lora_active() const { return lora_active_; }

bool GPU::lora_has(int layer, int target) const {
    return lora_active_ && layer >= 0 && (size_t)layer < lora_layers_.size() &&
           target >= 0 && target < 7 &&
           ((lora_layers_[(size_t)layer].mask >> target) & 1u) != 0;
}

bool GPU::lora_needs_ffn_serial() const {
    return lora_active_ && lora_ffn_serial_;
}

void GPU::clear_lora_adapter() {
    for (GLuint t : lora_tex_) gpu_scene_forget_texture(t);
    lora_tex_.clear();
    lora_layers_.clear();
    lora_active_ = false;
    lora_ffn_serial_ = false;
    lora_dim_ = lora_hidden_ = lora_kv_ = 0;
    lora_fmt_ = XFormat::F32;
}

bool GPU::set_lora_adapter(const Adapter* a, std::string* err) {
    clear_lora_adapter();
    if (!a) return true;
    if (!a->is_lora()) {
        if (err) *err = "GPU::set_lora_adapter got a non-LoRA adapter";
        return false;
    }
    if (!gpu_es3_ok()) {
        if (err) *err = "LoRA runtime needs an ESSL 3.00 context (f32 A/B textures)";
        return false;
    }
    if (att_qkv_triple_) {
        if (err) *err = "LoRA runtime requires QKV_R3 to be off";
        return false;
    }
    if (!supported_lora_formats(res_fmt_, proj_fmt_, err)) return false;
    XFormat wfmt = XFormat::F32;
    if (const char* v = getenv("LORA_FMT"); v && *v) {
        if (!strcmp(v, "f32")) wfmt = XFormat::F32;
        else if (!strcmp(v, "bf16")) wfmt = XFormat::BF16;
        else if (!strcmp(v, "q8")) wfmt = XFormat::I8_4;
        else {
            if (err) *err = string("unknown LORA_FMT: ") + v + " (expected f32|bf16|q8)";
            return false;
        }
    }
    lora_fmt_ = wfmt;
    const AdapterGeometry& g = a->geometry();
    const int dim = g.dim, hidden = g.hidden, layers = g.layers;
    const int q_out = g.heads * g.head_size;
    const int kv_out = g.kv_heads * g.head_size;
    if (dim <= 0 || hidden <= 0 || layers <= 0 || q_out <= 0 || kv_out <= 0) {
        if (err) *err = "invalid LoRA base geometry";
        return false;
    }
    vector<vector<RawLora>> raw;
    if (!build_raw(*a, layers, dim, hidden, q_out, kv_out, raw, err)) return false;

    const int vpt = (wfmt == XFormat::I8_4) ? 4 : (wfmt == XFormat::BF16) ? 2 : 1;
    auto upload_lora = [&](int cols, int rows, const vector<float>& vals, float* out_scale) -> GLuint {
        const int tw = (cols + vpt - 1) / vpt;
        if (tw <= 0 || rows <= 0 || tw > max_target_dim_ || rows > max_target_dim_) {
            if (err) *err = "LoRA tensor texture dimension exceeds GPU limit";
            return 0;
        }
        *out_scale = 1.0f;
        vector<uint8_t> packed;
        if (wfmt == XFormat::F32) {
            packed = x_pack(vals, XFormat::F32);
        } else if (wfmt == XFormat::BF16) {
            packed.assign((size_t)tw * rows * 4, 0);
            for (int r = 0; r < rows; ++r) {
                vector<uint8_t> rowp = x_pack(&vals[(size_t)r * cols], cols, XFormat::BF16);
                memcpy(packed.data() + (size_t)r * tw * 4, rowp.data(), (size_t)tw * 4);
            }
        } else {
            float amax = 0.0f;
            for (float v : vals) amax = std::max(amax, std::fabs(v));
            const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            *out_scale = sc;
            packed.assign((size_t)tw * rows * 4, 128);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    int q = (int)lrintf(vals[(size_t)r * cols + (size_t)c] * inv);
                    q = std::max(-127, std::min(127, q));
                    packed[((size_t)r * tw + (size_t)(c / 4)) * 4 + (size_t)(c & 3)] =
                        (uint8_t)(q + 128);
                }
            }
        }
        GLuint t = make_texture(tw, rows, packed.data());
        lora_tex_.push_back(t);
        return t;
    };
    auto outdim_of = [&](int t) -> int {
        if (t == 0) return q_out;
        if (t == 1 || t == 2) return kv_out;
        if (t == 3) return dim;
        if (t == 4 || t == 5) return hidden;
        return dim;
    };
    lora_layers_.assign((size_t)layers, LoraLayer());
    lora_dim_ = dim;
    lora_hidden_ = hidden;
    lora_kv_ = kv_out;
    int max_h = 0;
    bool ok = true;
    for (int l = 0; l < layers && ok; ++l) {
        LoraLayer& gl = lora_layers_[(size_t)l];
        for (int t = 0; t < 7; ++t)
            if (raw[(size_t)l][(size_t)t].has) gl.mask |= (1u << t);
        if (!gl.mask) continue;

        auto build_group = [&](LoraGroup& grp, const vector<int>& tids, int cols) -> bool {
            grp = LoraGroup();
            grp.cols = cols;
            int nmod = 0, rmax = 0, htot = 0, bh = 0;
            for (int t : tids) {
                const RawLora& r = raw[(size_t)l][(size_t)t];
                if (!r.has) continue;
                grp.target[nmod] = t;
                grp.rank[nmod] = r.rank;
                grp.scale[nmod] = r.scale;
                ++nmod;
                rmax = std::max(rmax, r.rank);
                htot += r.rank;
                bh += outdim_of(t);
            }
            grp.nmod = nmod;
            grp.total_rank = htot;
            // gate/up share out rows, so packing B horizontally as
            // [gate rank | up rank] x hidden fits VC4's 2048 texture limit;
            // the qkv group's rows differ and stacks vertically (<= 960 here).
            const bool horiz = (tids.size() == 2 && tids[0] == 4 && tids[1] == 5);
            const int rpad = ((rmax + vpt - 1) / vpt) * vpt;
            grp.b_w = horiz ? rpad * nmod : rpad;
            grp.b_h = horiz ? ((tids.empty()) ? 0 : outdim_of(tids[0])) : bh;
            if (!nmod) return true;
            vector<float> adata((size_t)cols * htot, 0.0f);
            int ro = 0;
            for (int m = 0; m < nmod; ++m) {
                const RawLora& r = raw[(size_t)l][(size_t)grp.target[m]];
                for (int row = 0; row < r.rank; ++row)
                    for (int c = 0; c < cols; ++c)
                        adata[(size_t)(ro + row) * cols + c] =
                            r.a->data[(size_t)row * cols + (size_t)c];
                ro += r.rank;
            }
            grp.a_tex = upload_lora(cols, htot, adata, &grp.a_scale);
            if (!grp.a_tex) return false;
            vector<float> bdata((size_t)grp.b_w * grp.b_h, 0.0f);
            int bo = 0, col = 0;
            for (int m = 0; m < nmod; ++m) {
                const int t = grp.target[m];
                const RawLora& r = raw[(size_t)l][(size_t)t];
                const int od = outdim_of(t);
                const float sc = r.scale;
                for (int row = 0; row < od; ++row)
                    for (int rr = 0; rr < r.rank; ++rr) {
                        const float v = r.b->data[(size_t)row * r.rank + (size_t)rr] * sc;
                        if (horiz)
                            bdata[(size_t)row * grp.b_w + (size_t)(col + rr)] = v;
                        else
                            bdata[(size_t)(bo + row) * grp.b_w + (size_t)rr] = v;
                    }
                bo += od;
                col += rpad;
            }
            grp.b_tex = upload_lora(grp.b_w, grp.b_h, bdata, &grp.b_scale);
            if (!grp.b_tex) return false;
            max_h = std::max(max_h, htot);
            return true;
        };

        if (gl.mask & 0x07u) {
            ok = build_group(gl.qkv, {0, 1, 2}, dim);
            if (!ok) break;
        }
        if (gl.mask & 0x30u) {
            ok = build_group(gl.gate_up, {4, 5}, dim);
            if (!ok) break;
            lora_ffn_serial_ = true;
        }
        if (gl.mask & 0x08u) {
            ok = build_group(gl.o, {3}, q_out);
            if (!ok) break;
        }
        if (gl.mask & 0x40u) {
            ok = build_group(gl.down, {6}, hidden);
            if (!ok) break;
        }
    }
    if (!ok) {
        clear_lora_adapter();
        return false;
    }
    if (max_h > 0) {
        if (lora_h_.tex == 0 || lora_h_.w != max_h || lora_h_.h != 1)
            lora_h_ = make_target(max_h, 1);
    }
    lora_active_ = true;
    return true;
}

void GPU::precompile_lora(const Model& m, bool with_2d) {
    if (!lora_active_) return;
    const string wsuf = (lora_fmt_ == XFormat::F32) ? "" : (string("_w") + x_format_name(lora_fmt_));
    auto compile_pass = [&](bool b2d) {
        const string bsuf = b2d ? "_2d" : "";
        for (size_t l = 0; l < lora_layers_.size(); ++l) {
            const LoraLayer& gl = lora_layers_[l];
            if (!gl.mask) continue;
            if (gl.qkv.nmod && gl.qkv.a_tex && gl.qkv.b_tex) {
                const LoraGroup& g = gl.qkv;
                const string akey = "loraA_" + std::to_string(g.cols) + "_" +
                                    std::to_string(g.total_rank) + "_" + x_format_name(act_fmt_) + wsuf + bsuf;
                x_prog(akey, lora_a_shader(g.cols, g.total_rank, act_fmt_, lora_fmt_, b2d));
                bool has[3] = {false, false, false};
                int rank[3] = {0, 0, 0};
                for (int i = 0; i < g.nmod; ++i) {
                    const int t = g.target[i];
                    if (t >= 0 && t < 3) { has[t] = true; rank[t] = g.rank[i]; }
                }
                const bool pair = att_qkv_pair_;
                const string qkey = "loraQ_" + std::to_string(att_dim_) + "_" +
                                    std::to_string(att_kv_dim_) +
                                    (has[0] ? "_q" + std::to_string(rank[0]) : "") +
                                    (has[1] ? "_k" + std::to_string(rank[1]) : "") +
                                    (has[2] ? "_v" + std::to_string(rank[2]) : "") +
                                    (pair ? "_pair" : "_flat") + "_" + x_format_name(proj_fmt_) + wsuf + bsuf;
                x_prog(qkey, lora_qkv_shader(att_dim_, att_kv_dim_, has[0], rank[0],
                                             has[1], rank[1], has[2], rank[2], pair, proj_fmt_, lora_fmt_, b2d));
            }
            if (gl.o.nmod && gl.o.a_tex && gl.o.b_tex) {
                const LoraGroup& g = gl.o;
                const string akey = "loraA_" + std::to_string(g.cols) + "_" +
                                    std::to_string(g.total_rank) + "_" + x_format_name(act_fmt_) + wsuf + bsuf;
                x_prog(akey, lora_a_shader(g.cols, g.total_rank, act_fmt_, lora_fmt_, b2d));
                const string rkey = "loraR_" + std::to_string(lora_dim_) + "_" +
                                    std::to_string(g.rank[0]) + "_" + x_format_name(res_fmt_) + wsuf + bsuf;
                x_prog(rkey, lora_res_shader(lora_dim_, g.rank[0], res_fmt_, lora_fmt_, b2d));
            }
            if (gl.gate_up.nmod && gl.gate_up.a_tex && gl.gate_up.b_tex) {
                const LoraGroup& g = gl.gate_up;
                const string akey = "loraA_" + std::to_string(g.cols) + "_" +
                                    std::to_string(g.total_rank) + "_" + x_format_name(act_fmt_) + wsuf + bsuf;
                x_prog(akey, lora_a_shader(g.cols, g.total_rank, act_fmt_, lora_fmt_, b2d));
                bool has_g = false, has_u = false;
                int rg = 0, ru = 0;
                for (int i = 0; i < g.nmod; ++i) {
                    if (g.target[i] == 4) { has_g = true; rg = g.rank[i]; }
                    if (g.target[i] == 5) { has_u = true; ru = g.rank[i]; }
                }
                const int hs = ((int)l < m.layers) ? m.hid_shift((int)l) : 0;
                if (lora_ffn_can_fuse(rg, has_g, ru, has_u, ffn_fmt_, lora_fmt_)) {
                    const string fkey = "loraF_" + std::to_string(lora_hidden_) +
                                        (has_g ? "_g" + std::to_string(rg) : "") +
                                        (has_u ? "_u" + std::to_string(ru) : "") +
                                        "_" + x_format_name(ffn_fmt_) + "_hs" + std::to_string(hs) +
                                        "_" + x_format_name(proj_fmt_) + wsuf + bsuf;
                    x_prog(fkey, lora_ffn_shader(lora_hidden_, rg, has_g, ru, has_u,
                                                 ffn_fmt_, hs, proj_fmt_, lora_fmt_, b2d));
                } else if (!b2d) {
                    const string a2key = "loraFA_" + std::to_string(lora_hidden_) +
                                         (has_g ? "_g" + std::to_string(rg) : "") +
                                         (has_u ? "_u" + std::to_string(ru) : "") +
                                         "_" + x_format_name(proj_fmt_) + wsuf;
                    x_prog(a2key, lora_ffn_add_shader(lora_hidden_, rg, has_g, ru, has_u,
                                                      proj_fmt_, lora_fmt_));
                } else {
                    const int vpt = (lora_fmt_ == XFormat::I8_4) ? 4 : (lora_fmt_ == XFormat::BF16) ? 2 : 1;
                    const int rmax = std::max(has_g ? rg : 0, has_u ? ru : 0);
                    const int rpad = ((rmax + vpt - 1) / vpt) * vpt;
                    const int bw = rpad * ((has_g ? 1 : 0) + (has_u ? 1 : 0));
                    if (has_g) {
                        const string k = "loraFB2d_" + std::to_string(lora_hidden_) + "_r" + std::to_string(rg) +
                                         "_h0_c0_bw" + std::to_string(bw) + "_" + x_format_name(proj_fmt_) + wsuf;
                        x_prog(k, lora_ffn_add_branch_2d_shader(lora_hidden_, rg, 0, 0, bw, proj_fmt_, lora_fmt_));
                    }
                    if (has_u) {
                        const int h_off = has_g ? rg : 0;
                        const int b_col = has_g ? rpad : 0;
                        const string k = "loraFB2d_" + std::to_string(lora_hidden_) + "_r" + std::to_string(ru) +
                                         "_h" + std::to_string(h_off) + "_c" + std::to_string(b_col) +
                                         "_bw" + std::to_string(bw) + "_" + x_format_name(proj_fmt_) + wsuf;
                        x_prog(k, lora_ffn_add_branch_2d_shader(lora_hidden_, ru, h_off, b_col, bw, proj_fmt_, lora_fmt_));
                    }
                    const string skey = "loraF_" + std::to_string(lora_hidden_) +
                                        "_" + x_format_name(ffn_fmt_) + "_hs" + std::to_string(hs) +
                                        "_" + x_format_name(proj_fmt_) + "_2d";
                    x_prog(skey, lora_ffn_shader(lora_hidden_, 0, false, 0, false,
                                                 ffn_fmt_, hs, proj_fmt_, lora_fmt_, true));
                }
            }
            if (gl.down.nmod && gl.down.a_tex && gl.down.b_tex) {
                const LoraGroup& g = gl.down;
                const string akey = "loraA_" + std::to_string(g.cols) + "_" +
                                    std::to_string(g.total_rank) + "_" + x_format_name(ffn_fmt_) + wsuf + bsuf;
                x_prog(akey, lora_a_shader(g.cols, g.total_rank, ffn_fmt_, lora_fmt_, b2d));
                const string rkey = "loraR_" + std::to_string(lora_dim_) + "_" +
                                    std::to_string(g.rank[0]) + "_" + x_format_name(res_fmt_) + wsuf + bsuf;
                x_prog(rkey, lora_res_shader(lora_dim_, g.rank[0], res_fmt_, lora_fmt_, b2d));
            }
        }
    };
    compile_pass(false);
    if (with_2d) compile_pass(true);
}

void GPU::lora_apply_qkv(int layer, GLuint x) {
    if (!lora_active_ || layer < 0 || (size_t)layer >= lora_layers_.size()) return;
    const LoraGroup& g = lora_layers_[(size_t)layer].qkv;
    if (!g.nmod || !g.a_tex || !g.b_tex) return;
    const string wsuf = (lora_fmt_ == XFormat::F32) ? "" : (string("_w") + x_format_name(lora_fmt_));

    // A pass: stacked [q; k; v] rows share the activation stream x.
    {
        const string key = "loraA_" + std::to_string(g.cols) + "_" + std::to_string(g.total_rank) +
                           "_" + x_format_name(act_fmt_) + wsuf;
        const GLuint p = x_prog(key, lora_a_shader(g.cols, g.total_rank, act_fmt_, lora_fmt_));
        bind_fbo(lora_h_.fbo);
        use_program(p);
        bind_tex(0, g.a_tex); set_sampler(p, "A", 0);
        bind_tex(1, x);       set_sampler(p, "X", 1);
        if (lora_fmt_ == XFormat::I8_4) {
            GLint loc = uloc(p, "AS"); if (loc >= 0) uniform1f(loc, g.a_scale);
        }
        setup_attrib(p);
        for (int x0 = 0; x0 < g.total_rank; x0 += kDrawCap) {
            viewport(x0, 0, std::min(kDrawCap, g.total_rank - x0), 1);
            draw_tri();
        }
        glFlush();
        ffn_sync();
    }

    bool has[3] = {false, false, false};
    int rank[3] = {0, 0, 0};
    for (int i = 0; i < g.nmod; ++i) {
        const int t = g.target[i];
        if (t >= 0 && t < 3) {
            has[t] = true;
            rank[t] = g.rank[i];
        }
    }
    const bool pair = att_qkv_pair_;
    const string key = "loraQ_" + std::to_string(att_dim_) + "_" + std::to_string(att_kv_dim_) +
                       (has[0] ? "_q" + std::to_string(rank[0]) : "") +
                       (has[1] ? "_k" + std::to_string(rank[1]) : "") +
                       (has[2] ? "_v" + std::to_string(rank[2]) : "") +
                       (pair ? "_pair" : "_flat") + "_" + x_format_name(proj_fmt_) + wsuf;
    const GLuint p = x_prog(key, lora_qkv_shader(att_dim_, att_kv_dim_, has[0], rank[0],
                                                 has[1], rank[1], has[2], rank[2],
                                                 pair, proj_fmt_, lora_fmt_));
    if (lora_qkv_.tex == 0 || lora_qkv_.w != qkv_target_.w || lora_qkv_.h != qkv_target_.h)
        lora_qkv_ = make_target(qkv_target_.w, qkv_target_.h);
    bind_fbo(lora_qkv_.fbo);
    use_program(p);
    bind_tex(0, qkv_target_.tex); set_sampler(p, "Q", 0);
    bind_tex(1, lora_h_.tex);     set_sampler(p, "H", 1);
    bind_tex(2, g.b_tex);         set_sampler(p, "B", 2);
    { GLint loc = uloc(p, "HW"); if (loc >= 0) uniform1f(loc, (float)lora_h_.w); }
    if (lora_fmt_ == XFormat::I8_4) {
        GLint loc = uloc(p, "BS"); if (loc >= 0) uniform1f(loc, g.b_scale);
    }
    setup_attrib(p);
    for (int y0 = 0; y0 < qkv_target_.h; ++y0)
        for (int x0 = 0; x0 < qkv_target_.w; x0 += kDrawCap) {
            viewport(x0, y0, std::min(kDrawCap, qkv_target_.w - x0), 1);
            draw_tri();
        }
    if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
    else layer_finish("NF_LORA");
    ffn_sync();
    std::swap(qkv_target_, lora_qkv_);
}

void GPU::lora_add_residual(int layer, int target, GLuint x, GLuint residual, XFormat xf) {
    if (!lora_active_ || layer < 0 || (size_t)layer >= lora_layers_.size()) return;
    const LoraLayer& gl = lora_layers_[(size_t)layer];
    const LoraGroup& g = (target == 3) ? gl.o : gl.down;
    if (!g.nmod || !g.a_tex || !g.b_tex) return;
    const int rank = g.rank[0];
    const int rows = lora_dim_;
    const string wsuf = (lora_fmt_ == XFormat::F32) ? "" : (string("_w") + x_format_name(lora_fmt_));

    // A pass over the projection's own activation stream.
    {
        const string key = "loraA_" + std::to_string(g.cols) + "_" + std::to_string(g.total_rank) +
                           "_" + x_format_name(xf) + wsuf;
        const GLuint p = x_prog(key, lora_a_shader(g.cols, g.total_rank, xf, lora_fmt_));
        bind_fbo(lora_h_.fbo);
        use_program(p);
        bind_tex(0, g.a_tex); set_sampler(p, "A", 0);
        bind_tex(1, x);       set_sampler(p, "X", 1);
        if (lora_fmt_ == XFormat::I8_4) {
            GLint loc = uloc(p, "AS"); if (loc >= 0) uniform1f(loc, g.a_scale);
        }
        setup_attrib(p);
        for (int x0 = 0; x0 < g.total_rank; x0 += kDrawCap) {
            viewport(x0, 0, std::min(kDrawCap, g.total_rank - x0), 1);
            draw_tri();
        }
        glFlush();
        ffn_sync();
    }

    const int rw = x_texels(rows, res_fmt_);
    if (lora_res_.tex == 0 || lora_res_.w != rw || lora_res_.h != 1)
        lora_res_ = make_target(rw, 1);
    const string key = "loraR_" + std::to_string(rows) + "_" + std::to_string(rank) +
                       "_" + x_format_name(res_fmt_) + wsuf;
    const GLuint p = x_prog(key, lora_res_shader(rows, rank, res_fmt_, lora_fmt_));
    bind_fbo(lora_res_.fbo);
    use_program(p);
    bind_tex(0, lora_h_.tex); set_sampler(p, "H", 0);
    bind_tex(1, g.b_tex);     set_sampler(p, "B", 1);
    bind_tex(2, residual);    set_sampler(p, "R", 2);
    { GLint loc = uloc(p, "HW"); if (loc >= 0) uniform1f(loc, (float)lora_h_.w); }
    if (lora_fmt_ == XFormat::I8_4) {
        GLint loc = uloc(p, "BS"); if (loc >= 0) uniform1f(loc, g.b_scale);
    }
    setup_attrib(p);
    for (int x0 = 0; x0 < rw; x0 += kDrawCap) {
        viewport(x0, 0, std::min(kDrawCap, rw - x0), 1);
        draw_tri();
    }
    if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
    else layer_finish("NF_LORA");
    ffn_sync();
}

void GPU::lora_ffn_split_serial(const Mat& w1, const Mat& w3, GLuint x, int layer,
                               int hidden, int hs) {
    if (ffn_ab_.tex == 0 || ffn_ab_.w != hidden || ffn_ab_.h != 2)
        ffn_ab_ = make_target(hidden, 2);
    matvec_to_row(w1, x, ffn_ab_, 0);
    matvec_to_row(w3, x, ffn_ab_, 1);

    const LoraGroup& g = lora_layers_[(size_t)layer].gate_up;
    if (g.nmod && g.a_tex && g.b_tex) {
        const string wsuf = (lora_fmt_ == XFormat::F32) ? "" : (string("_w") + x_format_name(lora_fmt_));
        {
            const string key = "loraA_" + std::to_string(g.cols) + "_" + std::to_string(g.total_rank) +
                               "_" + x_format_name(act_fmt_) + wsuf;
            const GLuint p = x_prog(key, lora_a_shader(g.cols, g.total_rank, act_fmt_, lora_fmt_));
            bind_fbo(lora_h_.fbo);
            use_program(p);
            bind_tex(0, g.a_tex); set_sampler(p, "A", 0);
            bind_tex(1, x);       set_sampler(p, "X", 1);
            if (lora_fmt_ == XFormat::I8_4) {
                GLint loc = uloc(p, "AS"); if (loc >= 0) uniform1f(loc, g.a_scale);
            }
            setup_attrib(p);
            for (int x0 = 0; x0 < g.total_rank; x0 += kDrawCap) {
                viewport(x0, 0, std::min(kDrawCap, g.total_rank - x0), 1);
                draw_tri();
            }
            glFlush();
            ffn_sync();
        }
        bool has_g = false, has_u = false;
        int rg = 0, ru = 0;
        for (int i = 0; i < g.nmod; ++i) {
            if (g.target[i] == 4) { has_g = true; rg = g.rank[i]; }
            if (g.target[i] == 5) { has_u = true; ru = g.rank[i]; }
        }
        if (lora_ffn_can_fuse(rg, has_g, ru, has_u, ffn_fmt_, lora_fmt_)) {
            const int aw = x_texels(hidden, ffn_fmt_);
            if (ffn_h_.tex == 0 || ffn_h_.w != aw) ffn_h_ = make_target(aw, 1);
            const string key = "loraF_" + std::to_string(hidden) +
                               (has_g ? "_g" + std::to_string(rg) : "") +
                               (has_u ? "_u" + std::to_string(ru) : "") +
                               "_" + x_format_name(ffn_fmt_) + "_hs" + std::to_string(hs) +
                               "_" + x_format_name(proj_fmt_) + wsuf;
            const GLuint p = x_prog(key, lora_ffn_shader(hidden, rg, has_g, ru, has_u,
                                                         ffn_fmt_, hs, proj_fmt_, lora_fmt_));
            bind_fbo(ffn_h_.fbo);
            use_program(p);
            bind_tex(0, ffn_ab_.tex);    set_sampler(p, "BASE", 0);
            bind_tex(1, lora_h_.tex);    set_sampler(p, "H", 1);
            bind_tex(2, g.b_tex);        set_sampler(p, "B", 2);
            { GLint loc = uloc(p, "HW"); if (loc >= 0) uniform1f(loc, (float)lora_h_.w); }
            if (lora_fmt_ == XFormat::I8_4) {
                GLint loc = uloc(p, "BS"); if (loc >= 0) uniform1f(loc, g.b_scale);
            }
            setup_attrib(p);
            for (int x0 = 0; x0 < aw; x0 += kDrawCap) {
                viewport(x0, 0, std::min(kDrawCap, aw - x0), 1);
                draw_tri();
            }
            if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
            else layer_finish("NF_LORA");
            ffn_sync();
            return;
        }
        if (lora_ffn_ab_.tex == 0 || lora_ffn_ab_.w != hidden || lora_ffn_ab_.h != 2)
            lora_ffn_ab_ = make_target(hidden, 2);
        const string key = "loraFA_" + std::to_string(hidden) +
                           (has_g ? "_g" + std::to_string(rg) : "") +
                           (has_u ? "_u" + std::to_string(ru) : "") +
                           "_" + x_format_name(proj_fmt_) + wsuf;
        const GLuint p = x_prog(key, lora_ffn_add_shader(hidden, rg, has_g, ru, has_u,
                                                         proj_fmt_, lora_fmt_));
        bind_fbo(lora_ffn_ab_.fbo);
        use_program(p);
        bind_tex(0, ffn_ab_.tex);    set_sampler(p, "BASE", 0);
        bind_tex(1, lora_h_.tex);    set_sampler(p, "H", 1);
        bind_tex(2, g.b_tex);        set_sampler(p, "B", 2);
        { GLint loc = uloc(p, "HW"); if (loc >= 0) uniform1f(loc, (float)lora_h_.w); }
        if (lora_fmt_ == XFormat::I8_4) {
            GLint loc = uloc(p, "BS"); if (loc >= 0) uniform1f(loc, g.b_scale);
        }
        setup_attrib(p);
        for (int y0 = 0; y0 < 2; ++y0)
            for (int x0 = 0; x0 < hidden; x0 += kDrawCap) {
                viewport(x0, y0, std::min(kDrawCap, hidden - x0), 1);
                draw_tri();
            }
        if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
        else layer_finish("NF_LORA");
        ffn_sync();
        swiglu_2row(lora_ffn_ab_, hidden, hs);
        return;
    }
    swiglu_2row(ffn_ab_, hidden, hs);
}

void GPU::lora_apply_qkv_2d(int layer, GLuint x, int H, int n) {
    if (!lora_active_ || layer < 0 || (size_t)layer >= lora_layers_.size()) return;
    const LoraGroup& g = lora_layers_[(size_t)layer].qkv;
    if (!g.nmod || !g.a_tex || !g.b_tex) return;
    const string wsuf = (lora_fmt_ == XFormat::F32) ? "" : (string("_w") + x_format_name(lora_fmt_));
    const int hw = std::max(lora_h_.w, g.total_rank);
    if (p2d_lora_h_.tex == 0 || p2d_lora_h_.w != hw || p2d_lora_h_.h != H)
        p2d_lora_h_ = make_target(hw, H);

    // A pass: [total_rank x n] in one batched 2D draw.
    {
        const string key = "loraA_" + std::to_string(g.cols) + "_" + std::to_string(g.total_rank) +
                           "_" + x_format_name(act_fmt_) + wsuf + "_2d";
        const GLuint p = x_prog(key, lora_a_shader(g.cols, g.total_rank, act_fmt_, lora_fmt_, true));
        bind_fbo(p2d_lora_h_.fbo);
        use_program(p);
        bind_tex(0, g.a_tex); set_sampler(p, "A", 0);
        bind_tex(1, x);       set_sampler(p, "X", 1);
        uniform1f(uloc(p, "xh"), (float)H);
        if (lora_fmt_ == XFormat::I8_4) {
            GLint loc = uloc(p, "AS"); if (loc >= 0) uniform1f(loc, g.a_scale);
        }
        setup_attrib(p);
        for (int x0 = 0; x0 < g.total_rank; x0 += kDrawCap) {
            viewport(x0, 0, std::min(kDrawCap, g.total_rank - x0), n);
            draw_tri();
        }
        glFlush();
        ffn_sync();
    }

    bool has[3] = {false, false, false};
    int rank[3] = {0, 0, 0};
    for (int i = 0; i < g.nmod; ++i) {
        const int t = g.target[i];
        if (t >= 0 && t < 3) { has[t] = true; rank[t] = g.rank[i]; }
    }
    const bool pair = att_qkv_pair_;
    const string key = "loraQ_" + std::to_string(att_dim_) + "_" + std::to_string(att_kv_dim_) +
                       (has[0] ? "_q" + std::to_string(rank[0]) : "") +
                       (has[1] ? "_k" + std::to_string(rank[1]) : "") +
                       (has[2] ? "_v" + std::to_string(rank[2]) : "") +
                       (pair ? "_pair" : "_flat") + "_" + x_format_name(proj_fmt_) + wsuf + "_2d";
    const GLuint p = x_prog(key, lora_qkv_shader(att_dim_, att_kv_dim_, has[0], rank[0],
                                                 has[1], rank[1], has[2], rank[2],
                                                 pair, proj_fmt_, lora_fmt_, true));
    if (p2d_lora_qkv_.tex == 0 || p2d_lora_qkv_.w != p2d_qkv_.w || p2d_lora_qkv_.h != H)
        p2d_lora_qkv_ = make_target(p2d_qkv_.w, H);
    bind_fbo(p2d_lora_qkv_.fbo);
    use_program(p);
    bind_tex(0, p2d_qkv_.tex);    set_sampler(p, "Q", 0);
    bind_tex(1, p2d_lora_h_.tex); set_sampler(p, "H", 1);
    bind_tex(2, g.b_tex);         set_sampler(p, "B", 2);
    { GLint loc = uloc(p, "HW"); if (loc >= 0) uniform1f(loc, (float)p2d_lora_h_.w); }
    uniform1f(uloc(p, "xh"), (float)H);
    if (lora_fmt_ == XFormat::I8_4) {
        GLint loc = uloc(p, "BS"); if (loc >= 0) uniform1f(loc, g.b_scale);
    }
    setup_attrib(p);
    for (int x0 = 0; x0 < p2d_qkv_.w; x0 += kDrawCap) {
        viewport(x0, 0, std::min(kDrawCap, p2d_qkv_.w - x0), n);
        draw_tri();
    }
    if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
    else layer_finish("NF_LORA");
    ffn_sync();
    std::swap(p2d_qkv_, p2d_lora_qkv_);
}

void GPU::lora_add_residual_2d(int layer, int target, GLuint x, GLuint residual, Target& out,
                               XFormat xf, int H, int n) {
    if (!lora_active_ || layer < 0 || (size_t)layer >= lora_layers_.size()) return;
    const LoraLayer& gl = lora_layers_[(size_t)layer];
    const LoraGroup& g = (target == 3) ? gl.o : gl.down;
    if (!g.nmod || !g.a_tex || !g.b_tex) return;
    const int rank = g.rank[0];
    const int rows = lora_dim_;
    const string wsuf = (lora_fmt_ == XFormat::F32) ? "" : (string("_w") + x_format_name(lora_fmt_));
    const int hw = std::max(lora_h_.w, g.total_rank);
    if (p2d_lora_h_.tex == 0 || p2d_lora_h_.w != hw || p2d_lora_h_.h != H)
        p2d_lora_h_ = make_target(hw, H);

    {
        const string key = "loraA_" + std::to_string(g.cols) + "_" + std::to_string(g.total_rank) +
                           "_" + x_format_name(xf) + wsuf + "_2d";
        const GLuint p = x_prog(key, lora_a_shader(g.cols, g.total_rank, xf, lora_fmt_, true));
        bind_fbo(p2d_lora_h_.fbo);
        use_program(p);
        bind_tex(0, g.a_tex); set_sampler(p, "A", 0);
        bind_tex(1, x);       set_sampler(p, "X", 1);
        uniform1f(uloc(p, "xh"), (float)H);
        if (lora_fmt_ == XFormat::I8_4) {
            GLint loc = uloc(p, "AS"); if (loc >= 0) uniform1f(loc, g.a_scale);
        }
        setup_attrib(p);
        for (int x0 = 0; x0 < g.total_rank; x0 += kDrawCap) {
            viewport(x0, 0, std::min(kDrawCap, g.total_rank - x0), n);
            draw_tri();
        }
        glFlush();
        ffn_sync();
    }

    const int rw = x_texels(rows, res_fmt_);
    if (out.tex == 0 || out.w != rw || out.h != H) out = make_target(rw, H);
    const string key = "loraR_" + std::to_string(rows) + "_" + std::to_string(rank) +
                       "_" + x_format_name(res_fmt_) + wsuf + "_2d";
    const GLuint p = x_prog(key, lora_res_shader(rows, rank, res_fmt_, lora_fmt_, true));
    bind_fbo(out.fbo);
    use_program(p);
    bind_tex(0, p2d_lora_h_.tex); set_sampler(p, "H", 0);
    bind_tex(1, g.b_tex);         set_sampler(p, "B", 1);
    bind_tex(2, residual);        set_sampler(p, "R", 2);
    { GLint loc = uloc(p, "HW"); if (loc >= 0) uniform1f(loc, (float)p2d_lora_h_.w); }
    uniform1f(uloc(p, "xh"), (float)H);
    if (lora_fmt_ == XFormat::I8_4) {
        GLint loc = uloc(p, "BS"); if (loc >= 0) uniform1f(loc, g.b_scale);
    }
    setup_attrib(p);
    for (int x0 = 0; x0 < rw; x0 += kDrawCap) {
        viewport(x0, 0, std::min(kDrawCap, rw - x0), n);
        draw_tri();
    }
    if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
    else layer_finish("NF_LORA");
    ffn_sync();
}

GLuint GPU::lora_ffn_split_2d(const Mat& w1, const Mat& w3, GLuint x, int layer,
                              int hidden, int H, int n, int hs) {
    matvec_to_2d(w1, x, H, n, p2d_lora_g_);
    matvec_to_2d(w3, x, H, n, p2d_lora_u_);
    const LoraGroup& g = lora_layers_[(size_t)layer].gate_up;
    const string wsuf = (lora_fmt_ == XFormat::F32) ? "" : (string("_w") + x_format_name(lora_fmt_));
    const int hw = std::max(lora_h_.w, g.total_rank);
    if (p2d_lora_h_.tex == 0 || p2d_lora_h_.w != hw || p2d_lora_h_.h != H)
        p2d_lora_h_ = make_target(hw, H);

    {
        const string key = "loraA_" + std::to_string(g.cols) + "_" + std::to_string(g.total_rank) +
                           "_" + x_format_name(act_fmt_) + wsuf + "_2d";
        const GLuint p = x_prog(key, lora_a_shader(g.cols, g.total_rank, act_fmt_, lora_fmt_, true));
        bind_fbo(p2d_lora_h_.fbo);
        use_program(p);
        bind_tex(0, g.a_tex); set_sampler(p, "A", 0);
        bind_tex(1, x);       set_sampler(p, "X", 1);
        uniform1f(uloc(p, "xh"), (float)H);
        if (lora_fmt_ == XFormat::I8_4) {
            GLint loc = uloc(p, "AS"); if (loc >= 0) uniform1f(loc, g.a_scale);
        }
        setup_attrib(p);
        for (int x0 = 0; x0 < g.total_rank; x0 += kDrawCap) {
            viewport(x0, 0, std::min(kDrawCap, g.total_rank - x0), n);
            draw_tri();
        }
        glFlush();
        ffn_sync();
    }

    bool has_g = false, has_u = false;
    int rg = 0, ru = 0;
    for (int i = 0; i < g.nmod; ++i) {
        if (g.target[i] == 4) { has_g = true; rg = g.rank[i]; }
        if (g.target[i] == 5) { has_u = true; ru = g.rank[i]; }
    }
    const int aw = x_texels(hidden, ffn_fmt_);
    if (p2d_ffn_a_.tex == 0 || p2d_ffn_a_.w != aw || p2d_ffn_a_.h != H)
        p2d_ffn_a_ = make_target(aw, H);
    if (lora_ffn_can_fuse(rg, has_g, ru, has_u, ffn_fmt_, lora_fmt_)) {
        const string key = "loraF_" + std::to_string(hidden) +
                           (has_g ? "_g" + std::to_string(rg) : "") +
                           (has_u ? "_u" + std::to_string(ru) : "") +
                           "_" + x_format_name(ffn_fmt_) + "_hs" + std::to_string(hs) +
                           "_" + x_format_name(proj_fmt_) + wsuf + "_2d";
        const GLuint p = x_prog(key, lora_ffn_shader(hidden, rg, has_g, ru, has_u,
                                                     ffn_fmt_, hs, proj_fmt_, lora_fmt_, true));
        bind_fbo(p2d_ffn_a_.fbo);
        use_program(p);
        bind_tex(0, p2d_lora_g_.tex); set_sampler(p, "BG", 0);
        bind_tex(1, p2d_lora_u_.tex); set_sampler(p, "BU", 1);
        bind_tex(2, p2d_lora_h_.tex); set_sampler(p, "H", 2);
        bind_tex(3, g.b_tex);         set_sampler(p, "B", 3);
        { GLint loc = uloc(p, "HW"); if (loc >= 0) uniform1f(loc, (float)p2d_lora_h_.w); }
        uniform1f(uloc(p, "xh"), (float)H);
        if (lora_fmt_ == XFormat::I8_4) {
            GLint loc = uloc(p, "BS"); if (loc >= 0) uniform1f(loc, g.b_scale);
        }
        setup_attrib(p);
        for (int x0 = 0; x0 < aw; x0 += kDrawCap) {
            viewport(x0, 0, std::min(kDrawCap, aw - x0), n);
            draw_tri();
        }
        if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
        else layer_finish("NF_LORA");
        ffn_sync();
        return p2d_ffn_a_.tex;
    }

    const int vpt = (lora_fmt_ == XFormat::I8_4) ? 4 : (lora_fmt_ == XFormat::BF16) ? 2 : 1;
    const int rmax = std::max(has_g ? rg : 0, has_u ? ru : 0);
    const int rpad = ((rmax + vpt - 1) / vpt) * vpt;
    const int bw = rpad * ((has_g ? 1 : 0) + (has_u ? 1 : 0));
    if (p2d_lora_tmp_.tex == 0 || p2d_lora_tmp_.w != hidden || p2d_lora_tmp_.h != H)
        p2d_lora_tmp_ = make_target(hidden, H);
    auto add_branch = [&](Target& dst, int rank, int h_off, int b_col) {
        const string k = "loraFB2d_" + std::to_string(hidden) + "_r" + std::to_string(rank) +
                         "_h" + std::to_string(h_off) + "_c" + std::to_string(b_col) +
                         "_bw" + std::to_string(bw) + "_" + x_format_name(proj_fmt_) + wsuf;
        const GLuint p = x_prog(k, lora_ffn_add_branch_2d_shader(hidden, rank, h_off, b_col,
                                                                 bw, proj_fmt_, lora_fmt_));
        bind_fbo(p2d_lora_tmp_.fbo);
        use_program(p);
        bind_tex(0, dst.tex);         set_sampler(p, "BASE", 0);
        bind_tex(1, p2d_lora_h_.tex); set_sampler(p, "H", 1);
        bind_tex(2, g.b_tex);         set_sampler(p, "B", 2);
        { GLint loc = uloc(p, "HW"); if (loc >= 0) uniform1f(loc, (float)p2d_lora_h_.w); }
        uniform1f(uloc(p, "xh"), (float)H);
        if (lora_fmt_ == XFormat::I8_4) {
            GLint loc = uloc(p, "BS"); if (loc >= 0) uniform1f(loc, g.b_scale);
        }
        setup_attrib(p);
        for (int x0 = 0; x0 < hidden; x0 += kDrawCap) {
            viewport(x0, 0, std::min(kDrawCap, hidden - x0), n);
            draw_tri();
        }
        glFlush();
        ffn_sync();
        std::swap(dst, p2d_lora_tmp_);
    };
    if (has_g) add_branch(p2d_lora_g_, rg, 0, 0);
    if (has_u) add_branch(p2d_lora_u_, ru, has_g ? rg : 0, has_g ? rpad : 0);

    const string skey = "loraF_" + std::to_string(hidden) +
                        "_" + x_format_name(ffn_fmt_) + "_hs" + std::to_string(hs) +
                        "_" + x_format_name(proj_fmt_) + "_2d";
    const GLuint sp = x_prog(skey, lora_ffn_shader(hidden, 0, false, 0, false,
                                                   ffn_fmt_, hs, proj_fmt_, lora_fmt_, true));
    bind_fbo(p2d_ffn_a_.fbo);
    use_program(sp);
    bind_tex(0, p2d_lora_g_.tex); set_sampler(sp, "BG", 0);
    bind_tex(1, p2d_lora_u_.tex); set_sampler(sp, "BU", 1);
    uniform1f(uloc(sp, "xh"), (float)H);
    setup_attrib(sp);
    for (int x0 = 0; x0 < aw; x0 += kDrawCap) {
        viewport(x0, 0, std::min(kDrawCap, aw - x0), n);
        draw_tri();
    }
    if (ffn_flush_wanted(layer_fast_finish_)) ffn_flush();
    else layer_finish("NF_LORA");
    ffn_sync();
    return p2d_ffn_a_.tex;
}
