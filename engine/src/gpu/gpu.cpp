// The GL object's own state: the constructor, the capability queries and the
// little probes that read the model's layout back.
//
// This file used to be 2674 lines.  The translation units around it took the work
// that belongs to a layer -- `gpu_gl.cpp` (EGL/GL, draw, binds, read-back),
// `gpu_state.cpp` (textures/targets and the release ledger), `gpu_prog.cpp` (the
// program cache), `gpu_attn.cpp`, `gpu_conv.cpp`, `gpu_ffn.cpp`, `gpu_matvec.cpp`,
// `gpu_upload.cpp` and `gpu_diag.cpp` -- and what is left here is the object
// itself.  `gpu_internal.h` is the seam: the bind cache, the draw cap, the shared
// program-layer symbols and the two measurement hooks.
//
// The invariants did not move with the code: a program key is not a program text
// (`gpu_prog.cpp`), everything the GPU owns is released and reset
// (`gpu_state.cpp`, gate/check_target_reset.sh) and a draw never covers more
// than `kDrawCap` fragments (`gpu_internal.h`).

#include "gpu/gpu.h"
#include "gpu_internal.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

// Startup upload accounting (SHADER_TIME=1 / UPLOAD_TIME=1): the weight upload is
// the last large, controllable part of a cold start on this board.  The counters
// live with the factories in gpu_state.cpp; these are the accessors the CLI prints.
int gpu_upload_textures(){ return g_up_tex; }
double gpu_upload_texture_ms(){ return g_up_tex_ms; }

GPU::GPU(){
        init_egl();
        init_gl();
        GLint max_tex = 0, max_rb = 0, max_vp[2] = {0, 0};
        glGetIntegerv(GL_MAX_TEXTURE_IMAGE_UNITS, &max_tex_units_);
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_tex);
        glGetIntegerv(GL_MAX_RENDERBUFFER_SIZE, &max_rb);
        glGetIntegerv(GL_MAX_VIEWPORT_DIMS, max_vp);
        max_target_dim_ = max_tex;
        if (max_rb > 0 && max_rb < max_target_dim_) max_target_dim_ = max_rb;
        if (max_vp[0] > 0 && max_vp[0] < max_target_dim_) max_target_dim_ = max_vp[0];
        if (max_vp[1] > 0 && max_vp[1] < max_target_dim_) max_target_dim_ = max_vp[1];
        if (max_target_dim_ <= 0) max_target_dim_ = 2048;
        // TEX_LIMIT lowers that bound, never raises it.  It exists so a machine
        // with a larger limit can run the board's geometry: every seq-sized
        // target, the FFN chunk width and the upload's row tiling are checked
        // against max_target_dim(), so one number reproduces VC4's 2048 on Xe
        // and the difference between the two runs is the layout and nothing
        // else.  Clamping here, in the one place the limit is decided, is why
        // the probe cannot disagree with what make_target() enforces.
        const int lim = (int) env_int("TEX_LIMIT", 0);
        if (lim > 0 && lim < max_target_dim_) max_target_dim_ = lim;
        if (lim > 0)
                fprintf(stderr, "GL target limit %d (driver %d, TEX_LIMIT=%d)\n",
                        max_target_dim_, max_tex > 0 ? max_tex : max_target_dim_, lim);
    }

bool GPU::gpu_attn_enabled() const{
        return env_flag("GPU_ATTN");
    }

bool GPU::gpu_layer_enabled() const{
        return env_flag("GPU_LAYER");
    }

void GPU::sync(){
        note_sync();
        if (!cpu_prof()) { glFinish(); return; }
        const unsigned long long t0 = cpu_ns_now();
        glFinish();
        const unsigned long long d = cpu_ns_now() - t0;
        cpu_finish_ns_ += d; ++cpu_finish_calls_;
        cpu_cat_finish_ns_[cpu_cat_] += d; ++cpu_cat_finish_calls_[cpu_cat_];
    }

void GPU::forget_state(){ gl_state_forget_bindings(); }

// Decode the qkv target to per-row q16 integers.  The decode is over the integers,
// not the texels, so the one-row (24-bit) and the paired (packed q16) layouts
// decode alike: a QKV_PAIR=0 run and a QKV_PAIR=1 run of the same model must
// produce the same vector for every layer and position.  QKV_DUMP uses it.
vector<int> GPU::qkv_values(int rows){
        vector<int> out(rows, 0);
        if (qkv_target_.tex == 0) return out;
        const int tw = att_qkv_triple_ ? (rows + 2) / 3
                                        : (att_qkv_pair_ ? (rows + 1) / 2 : rows);
        vector<uint8_t> b((size_t)tw * 4);
        glFinish();
        glBindFramebuffer(GL_FRAMEBUFFER, qkv_target_.fbo);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, tw, 1, GL_RGBA, GL_UNSIGNED_BYTE, b.data());
        gl_state_forget_bindings();
        // QKV_R3: the third row of every fragment is in the depth plane, so the
        // dump has to read that plane too or the vector is a third wrong.
        vector<uint32_t> d;
        if (att_qkv_triple_ && qkv_target_.depth) d = read_depth(qkv_target_, tw, 1);
        for (int i = 0; i < rows; ++i) {
            if (att_qkv_triple_ && !d.empty()) {
                const int t = i / 3, k = i - 3 * t;
                if (k == 2) {
                    int n = (int)((d[(size_t)t] + 128u) / 256u);
                    if (n < 0) n = 0;
                    if (n > 65535) n = 65535;
                    out[i] = n - 32768;
                    continue;
                }
                const int o = t * 4 + (k ? 2 : 0);
                int v = (int)b[o] * 256 + (int)b[o + 1];
                if (v >= 32768) v -= 65536;
                out[i] = v;
            } else if (att_qkv_pair_) {
                const int o = (i / 2) * 4 + ((i & 1) ? 2 : 0);
                int v = (int)b[o] * 256 + (int)b[o + 1];
                if (v >= 32768) v -= 65536;
                out[i] = v;
            } else {
                const int o = i * 4;
                const int64_t u = (int64_t)b[o] * 16777216 + (int64_t)b[o + 1] * 65536 +
                                  (int64_t)b[o + 2] * 256 + b[o + 3] - 8388608;
                out[i] = (int)u;
            }
        }
        return out;
    }

unsigned long long GPU::qkv_hash(int rows){
        const vector<int> v = qkv_values(rows);
        unsigned long long h = 1469598103934665603ull;
        for (int x : v) {
            h ^= (unsigned long long)(uint32_t)x;
            h *= 1099511628211ull;
        }
        return h;
    }

bool GPU::rms_fused() const{
        // RMS_FUSED forces it on, RMS_SPLIT forces the old two-pass form.
        if (getenv("RMS_FUSED")) return true;
        if (getenv("RMS_SPLIT")) return false;
        return needs_finish();   // VC4 / VideoCore
    }

bool GPU::needs_finish() const{
        // Driver property, fixed once the renderer string is known; the two
        // string searches used to run on every layer_finish (80 a decode step),
        // which showed up in the attention setup's residual.
        if (needs_finish_cache_ >= 0) return needs_finish_cache_ != 0;
        const bool v = getenv("FORCE_GLFINISH") != nullptr ||
                       renderer_.find("VC4") != string::npos ||
                       renderer_.find("VideoCore") != string::npos;
        needs_finish_cache_ = v ? 1 : 0;
        return v;
    }

AttnConfig GPU::att_cfg(int segk, bool accumulate) const{
        AttnConfig c;
        c.dim = att_dim_; c.kv_dim = att_kv_dim_; c.heads = att_heads_;
        c.kv_heads = att_kv_heads_; c.head_dim = att_head_dim_; c.seq = att_seq_;
        c.rope_half = att_rope_half_; c.qk_norm = att_qk_norm_;
        c.kv = kv_;
        c.proj = proj_fmt_;
        c.score_scale = att_score_scale_; c.sum_scale = att_sum_scale_;
        c.sum_log = att_sum_log_;
        c.exp_poly = exp_poly_enabled();   // EXP=drv|poly, one axis (shaders_common.cpp)
        c.qkv_pair = att_qkv_pair_;
        // QKV_R3: the plane is the three-row one, so every reader of it emits
        // qkv_read's triple form (a third row fetched from the depth lane).
        c.qkv_triple = att_qkv_triple_;
        c.rope_none = att_rope_none_;
        c.causal = att_causal_;
        // Long context: the builders need the cut to emit the segment chain.
        c.nseg = att_nseg_;
        c.seg = att_seg_;
        c.segk = segk;
        c.accumulate = accumulate;
        return c;
    }
