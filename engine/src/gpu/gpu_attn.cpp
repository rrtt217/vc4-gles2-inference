// The attention block: qkv draws, RoPE, scores, softmax, the KV writes and the
// probes that isolate each of them.
//
// Split out of gpu.cpp (2026-11-14, P2-1 of the 2026-11-13 audit).  The GLSL is not
// here -- `shaders_attn.cpp` owns that -- this is the dispatch, and `attn_dup`
// (ATTN_DUP) is the per-draw probe that named the layer's cost when the block was
// being written.

#include "gpu/gpu.h"
#include "gpu_internal.h"
#include "shaders/shaders.h"
#include "core/model.h"
#include "core/switches.h"
#include "core/xformat.h"

#include <cmath>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
// PROF_ATTN_SPLIT's a and c terms.  Both are RAII and both cost nothing when
// PROFILE_CPU is off: one bool check at construction, which the branch
// predictor folds away in the unprofiled run.
struct AttnKeyScope {
        GPU* g; bool on; unsigned long long t0;
        explicit AttnKeyScope(GPU* g_) : g(g_), on(g_->cpu_prof()) {
                if (on) t0 = GPU::cpu_ns_now();
        }
        ~AttnKeyScope() {
                if (on) g->attn_key_ns_ += GPU::cpu_ns_now() - t0;
        }
};
struct AttnCoordScope {
        GPU* g; bool on; unsigned long long t0;
        explicit AttnCoordScope(GPU* g_) : g(g_), on(g_->cpu_prof()) {
                if (on) t0 = GPU::cpu_ns_now();
        }
        ~AttnCoordScope() {
                if (on) g->attn_coord_ns_ += GPU::cpu_ns_now() - t0;
        }
};
}  // namespace

// Default-off probe (ATTN_DUP=qkv,rope,qknorm,qrot,score,stats,v or all):
// replay one attention pass per layer.  Every shader involved is deterministic
// and writes the same FBO from unchanged inputs, so the second draw reproduces
// the same texels and the output stays byte-identical.  The end-to-end delta is
// the true marginal cost of that pass, unlike the LAYER_PROFILE laps, whose glFinish
// also retires the draw issued before the lap started.
// ATTN_FUSE (stage 1): the qk-norm scale folded into the rotated-Q pass.  The
// qknorm draw has exactly one consumer (att_qrot; att_kv_rope derives the K
// scale in its own kernel), so the dense decoder can drop the draw and let
// qrot compute the head's sum of squares.  The shader builder reads the same
// switch (shaders_attn.cpp), so the text and the dispatch cannot disagree.
// On since 2026-12-02: folding the scale into the rotated-Q pass removes a
// link from the attention chain (7 draws -> 6), worth 8.8 ms a token, and the
// scale has one consumer so the fold is a reassociation the PPL gate accepted
// (q8 270.9168 -> 270.2206).  ATTN_FUSE=0 restores the two-draw block.
static bool qknorm_inline_on() { static const bool on = !env_zero("ATTN_FUSE"); return on; }

static bool attn_dup(const char* name){
    static const std::string env = getenv("ATTN_DUP") ? getenv("ATTN_DUP") : "";
    if (env.empty()) return false;
    const std::string want(name);
    size_t p = 0;
    while (p <= env.size()) {
        const size_t q = env.find(",", p);
        const std::string tok = env.substr(p, q == std::string::npos ? std::string::npos : q - p);
        if (tok == want || tok == "all") return true;
        if (q == std::string::npos) break;
        p = q + 1;
    }
    return false;
}


// Long context: bind the segment chain.  `nseg == 1` binds the caller's own
// texture under its own name, which is the shipped call.  With more, sampler
// `S` gets segment 0 and `S1..S{nseg-1}` the rest, in that order from
// `base_unit` -- the order the builder's uniform list declares them in, because
// set_sampler takes the name and the unit separately and a mismatch binds a
// segment to the wrong name silently.
void GPU::bind_seg(int base_unit, const char* base, const vector<GLuint>& tex, GLuint prog) {
        for (int k = 0; k < att_nseg_ && base_unit + k < 8; ++k) {
                bind_tex(base_unit + k, tex[(size_t)k]);
                const string name = k == 0 ? string(base) : string(base) + to_string(k);
                set_sampler(prog, name.c_str(), base_unit + k);
        }
}

// QKV_R3: the plane and its depth lane, on the units the program declares.
// `name` is QKV for the rope and V-grid readers and R for the qk-norm and qrot
// ones; the depth sampler is that name + D, which is what qkv_read emits.
void GPU::bind_qkv_plane(GLuint prog, const char* name, int unit, int depth_unit) {
        bind_tex(unit, qkv_target_.tex);
        set_sampler(prog, name, unit);
        if (!att_qkv_triple_) return;
        const string dname = string(name) + "D";
        // QKV_R3_STALE=1: the readers sample a DEPTH plane the live qkv draw does
        // not write -- allocated once, never updated -- so their fenced resource
        // set is the pair side's while the decode path is unchanged.  A timing
        // arm only: the values it reads are stale by construction.
        static const bool stale = getenv("QKV_R3_STALE") != nullptr;
        if (stale) {
                if (!qkv_lane_stale_.depth)
                        qkv_lane_stale_ = make_target(qkv_target_.w, qkv_target_.h, true);
                bind_tex(depth_unit, qkv_lane_stale_.depth);
        } else {
                bind_tex(depth_unit, qkv_target_.depth);
        }
        set_sampler(prog, dname.c_str(), depth_unit);
}

void GPU::att_geometry_line() const {
        fprintf(stderr, "attn: dim %d seq %d heads %d head_dim %d nseg %d seg %d "
                        "kv_width %d kv_bits %d kv_fmt %d qkv_pair %d qkv_triple %d "
                        "rope_none %d causal %d\n",
                att_dim_, att_seq_, att_heads_, att_head_dim_, att_nseg_, att_seg_,
                kv_.texels, kv_.bits, (int)kv_.codec,
                (int)att_qkv_pair_, (int)att_qkv_triple_,
                (int)att_rope_none_, (int)att_causal_);
}

void GPU::init_attention(int dim, int kv_dim, int heads, int kv_heads, int head_dim,
                        int seq, bool rope_half, bool qk_norm, int layers,
                        const vector<float>& qn, const vector<float>& kn,
                        const vector<float>& rcos, const vector<float>& rsin, bool qkv_pair,
                        bool hybrid, const vector<uint8_t>* layer_type, bool rope_none,
                        bool qkv_triple, bool haidass){
        // A new model/config invalidates every attention integer key below.
        ++att_cfg_epoch_;
        // v5: no rotation at all.  The causal/rope flags are AttnConfig, so the
        // builders emit NOROPE only for this caller.
        att_rope_none_ = rope_none;
        att_dim_ = dim; att_kv_dim_ = kv_dim; att_heads_ = heads;
        att_kv_heads_ = kv_heads; att_head_dim_ = head_dim; att_seq_ = seq;
        att_rope_half_ = rope_half; att_qk_norm_ = qk_norm;
        att_qkv_pair_ = qkv_pair && ((dim + 2 * kv_dim) % 2 == 0);
        att_qkv_unpaired_ = false;
        // The KV axis, one value: i24 | q8 | q16 | bf16 | f32.  It replaces
        // KV_PACK (the width) and KV_FMT (the codec), whose interaction was
        // undefined.  The layout built here is the one place the codec, the
        // values a texel, the row width and the grid come from; the shaders
        // read it through AttnConfig and the cache flags through kv_.
        // A hybrid model defaults to the packed 16-bit KV: the canonical
        // Pi/Xe setting, and the one LFM2.5's shape was validated on.
        const char* kv = sw_enum("KV");
        if (!kv) kv = (hybrid || rope_none) ? "q16" : (haidass ? (gpu_es3_ok() ? "bf16" : "i24") : "i24");
        KvLayout L;
        if (!strcmp(kv, "bf16")) { L.codec = KvCodec::Bf16; L.bits = 16; }
        else if (!strcmp(kv, "f32")) { L.codec = KvCodec::F32; L.bits = 0; }
        else if (!strcmp(kv, "q16")) { L.bits = 16; }
        else if (!strcmp(kv, "q8")) { L.bits = 8; }
        L.vpt = L.bits == 16 ? 2 : L.bits == 8 ? 4 : 1;
        L.texels = L.bits == 16 ? kv_dim : L.bits == 8 ? kv_dim / 2 : 2 * kv_dim;
        att_score_scale_ = (float) env_double("ATT_SCORE_GRID", haidass ? 256.0 : kAttnScoreScale);
        if (att_score_scale_ < 1.0f) att_score_scale_ = 1.0f;
        att_sum_scale_ = (float) env_double("ATT_SUM_GRID", kAttnSumScale);
        if (att_sum_scale_ < 1.0f) att_sum_scale_ = 1.0f;
        // The sum's domain, not its grid: see AttnConfig::sum_log for why the
        // linear grid stays the default even though log2 is the more accurate
        // one (the two MiniMind3 containers disagree in sign).
        if (const char* sd = getenv("ATT_SUM")) att_sum_log_ = !strcmp(sd, "log2");
        L.scale = (float) env_double("KV_GRID",
                        L.bits == 16 ? 2048.0 : L.bits == 8 ? 16.0 : 16384.0);
        if (L.scale < 1.0f) L.scale = 1.0f;
        if (L.codec == KvCodec::F32) {
                // KVSCALE is only the grid the dump and the checker print on.
                L.scale = 512.0f;
                L.texels = 2 * kv_dim;
        }
        if (L.bits != 0 &&
            ((kv_dim % 2) != 0 || (L.bits == 8 && ((kv_dim % 4) != 0 || (head_dim % 4) != 0)))) {
            cerr << "KV: width not divisible for the packed layout; falling back to i24\n";
            L = KvLayout();
        }
        // 8-bit KV: an opt-in per-head, per-position grid for V (max/127),
        // because V head ranges differ by an order of magnitude while K is
        // qk-normed.  Off by default: it buys q4 6% of PPL but costs q8 6%
        // and one extra pass per layer (docs/benchmarks.md).  K always keeps
        // the global KVSCALE grid.
        L.vstep = L.bits == 8 && env_flag("KV_VSTEP");
        kv_ = L;
        q_norm_tex_.clear(); k_norm_tex_.clear();
        if (qk_norm) {
            for (int l = 0; l < layers; ++l) {
                vector<float> q(qn.begin() + (size_t)l * head_dim, qn.begin() + (size_t)(l + 1) * head_dim);
                vector<float> k(kn.begin() + (size_t)l * head_dim, kn.begin() + (size_t)(l + 1) * head_dim);
                q_norm_tex_.push_back(make_q16_texture(q));
                k_norm_tex_.push_back(make_q16_texture(k));
            }
        }
        const int half = head_dim / 2;
        const int qkv_rows = dim + 2 * kv_dim;
        const int qkv_pairs = (qkv_rows + 1) / 2;
        // QKV_R3: the caller's container read, ANDed with what the plane and
        // its readers need.  The three-row store is the q8 pair store's text
        // with a third chain, so it needs I16_2 activations; the depth sampler
        // is bound by four shaders and each of them is the shipped text with
        // qkv_read's triple form, which the batch/prefill plane, the v5 bias
        // front and NOROPE's Q-from-qkv shortcut do not go through.
        att_qkv_triple_ = qkv_triple && att_qkv_pair_ && att_qkv_bias_ == 0 &&
                          !rope_none && act_fmt_ == XFormat::I16_2 &&
                          (dim % 4) == 0 && (qkv_rows % 3) == 0;
        const int qkv_triples = (qkv_rows + 2) / 3;
        qkv_target_ = make_target(att_qkv_triple_ ? qkv_triples
                                                  : (att_qkv_pair_ ? qkv_pairs : qkv_rows),
                                  1, att_qkv_triple_);
        // Long context: how many seq-sized textures the driver's limit forces.
        // `seg` is the positions a texture holds, `nseg` how many textures the
        // cache is cut into; nseg == 1 is the shipped layout and every kernel
        // emits its text unchanged (gate/shader_hashes.sh proves it).
        const int lim = max_target_dim() > 0 ? max_target_dim() : 2048;
        // SEG_CAP forces a smaller segment than the driver needs, so the split
        // can be exercised -- and diffed against the single-texture path -- on a
        // machine whose limit is larger than the window.  It never enlarges.
        const int cap = (int) env_int("SEG_CAP", 0);
        const int seg_lim = (cap > 0 && cap < lim) ? cap : lim;
        // A slice must hold an even number of positions.  The score grid packs
        // two positions a texel, so an odd slice length puts its last pair half
        // in this slice and half in the next -- the fragment then scores a
        // position that belongs to the following slice, and the stats and value
        // scans see it in both.  Rounding the length down keeps every pair
        // inside one slice (and costs at most one position a slice).
        int seg = std::min(seq, seg_lim);
        if (seg < seq && (seg & 1)) --seg;
        if (seg < 2) seg = 2;
        att_seg_ = seg;
        att_nseg_ = (seq + att_seg_ - 1) / att_seg_;
        // A texture holds nseg positions per row; the score grid packs two
        // positions a texel, so its width is seg/2 and its capacity is 2*seg
        // positions a row.  Both are bounded by the driver's limit.
        const int score_w = (att_seg_ + 1) / 2;
        if (score_w > lim) {
                cerr << "SEQ " << seq << ": a " << att_nseg_ << "-segment score grid is "
                     << score_w << " texels wide, over the GL target limit " << lim << "\n";
                exit(1);
        }
        if (getenv("SEG_DUMP"))
                fprintf(stderr, "SEGGEO seq=%d lim=%d cap=%d seg=%d nseg=%d score_w=%d\n",
                        seq, lim, cap, att_seg_, att_nseg_, score_w);
        score_parts_.clear();
        for (int k = 0; k < att_nseg_; ++k) score_parts_.push_back(make_target(score_w, heads));
        att_scores_ = score_parts_[0];
        att_stats_ = make_target(heads, 1);
        // att_probs_ is the unfused probability texture, and the fused q16 path
        // has not written or read it since the probability pass was retired into
        // att_v.  Allocating it `seq` tall was the one target that would have
        // kept SEQ clamped to the driver limit after the split, so it is sized
        // to the fused layout's own width (one texel a head) and stays unused.
        att_probs_ = make_target(heads, 1);
        att_out_ = make_target(x_texels(dim, act_fmt_), 1);
        // Only attention layers carry a KV cache.  A hybrid model has 8 conv
        // layers whose entries would never be read: at SEQ 2048 their share is
        // 8 x 512 x 2048 x 4 = 33.5 MB of CMA, which is what kept SEQ above
        // 1024 out of reach on the Pi.
        auto is_attn = [&](int l) {
                return !(layer_type && (int)layer_type->size() > l && (*layer_type)[l]);
        };
        kv_cache_.clear();
        kv_parts_.clear();
        vs_targets_.clear();
        vs_parts_.clear();
        kv_cache_.reserve(layers);
        kv_parts_.reserve((size_t)layers * att_nseg_);
        vs_targets_.reserve(layers);
        vs_parts_.reserve((size_t)layers * att_nseg_);
        for (int l = 0; l < layers; ++l) {
                const bool a = is_attn(l);
                Target first;
                for (int k = 0; k < att_nseg_; ++k) {
                        Target t = a ? make_target(kv_.texels, att_seg_) : Target();
                        if (k == 0) first = t;
                        kv_parts_.push_back(t);
                }
                kv_cache_.push_back(first);
                if (kv_.vstep) {
                        Target vfirst;
                        for (int k = 0; k < att_nseg_; ++k) {
                                Target t = a ? make_target(att_kv_heads_, att_seg_) : Target();
                                if (k == 0) vfirst = t;
                                vs_parts_.push_back(t);
                        }
                        vs_targets_.push_back(vfirst);
                }
        }
        // The rope table is one texture a segment: a position's (cos, sin) pair
        // for each rope pair, at x = pair*2, y = the position inside its segment.
        rope_parts_.clear();
        const int rw = 2 * half;
        for (int k = 0; k < att_nseg_; ++k) {
            const int p0 = k * att_seg_;
            const int rows = std::min(att_seg_, seq - p0);
            vector<uint8_t> data((size_t)rows * rw * 4);
            for (int p = 0; p < rows; ++p) {
                for (int i = 0; i < half; ++i) {
                    int c = (int)lrintf(rcos[(size_t)(p0 + p) * half + i] * 4096.0f) + 8388608;
                    int s = (int)lrintf(rsin[(size_t)(p0 + p) * half + i] * 4096.0f) + 8388608;
                    for (int kk = 0; kk < 2; ++kk) {
                        int u = kk == 0 ? c : s;
                        size_t o = ((size_t)p * rw + 2 * i + kk) * 4;
                        data[o + 0] = 0; data[o + 1] = (u >> 16) & 255;
                        data[o + 2] = (u >> 8) & 255; data[o + 3] = u & 255;
                    }
                }
            }
            if (getenv("SEG_DUMP"))
                fprintf(stderr, "SEGROPE k=%d rows=%d rw=%d first=%d last=%d\n", k, rows, rw,
                        data.empty() ? -1 : (int)data[1], (int)data[(size_t)(rows - 1) * rw * 4 + 1]);
            rope_parts_.push_back(make_texture(rw, rows, data.data()));
        }
        rope_tex_ = rope_parts_[0];

    }

void GPU::init_haidass(const Model& m){
        ++att_cfg_epoch_;
        att_rope_dim_ = m.haidass.rope_dim;
        att_qk_eps_ = m.rms_eps > 0.0f ? m.rms_eps : 1e-5f;
        att_has_canon_ = m.has_canon();
        att_value_residual_ = m.has_value_residual();
        att_head_gate_ = m.has_head_gate();
        att_head_gate_fused_ = m.head_gate_fused;
        att_head_gate_scale_ = m.head_gate_scale;
        att_value_mix_ = m.value_mix;
        if (att_has_canon_) {
                const int qkv_rows = m.dim + 2 * m.kv_dim;
                const int raw_rows = att_head_gate_fused_ ? (qkv_rows + m.heads) : qkv_rows;
                canon_w_ = att_qkv_pair_ ? (raw_rows + 1) / 2 : raw_rows;
                canon_state_.assign((size_t)m.layers * 3, Target());
                canon_cur_.assign((size_t)m.layers, 0);
                canon_w_tex_.assign((size_t)m.layers, 0);
                for (int l = 0; l < m.layers; ++l) {
                        for (int s = 0; s < 3; ++s)
                                canon_slot(l, s) = make_target(canon_w_, 1);
                        vector<uint8_t> px((size_t)qkv_rows * 3 * 4, 0);
                        for (int r = 0; r < qkv_rows; ++r) {
                                for (int k = 0; k < 3; ++k) {
                                        const float v = m.canon_w[l][(size_t)r * 3 + k];
                                        long q = lrintf(v * 65536.0f);
                                        if (q < -8388608L) q = -8388608L;
                                        if (q > 8388607L) q = 8388607L;
                                        const long u = q + 8388608L;
                                        const size_t o = ((size_t)k * qkv_rows + (size_t)r) * 4;
                                        px[o + 0] = 0;
                                        px[o + 1] = (uint8_t)((u >> 16) & 0xFF);
                                        px[o + 2] = (uint8_t)((u >> 8) & 0xFF);
                                        px[o + 3] = (uint8_t)(u & 0xFF);
                                }
                        }
                        canon_w_tex_[l] = make_texture(qkv_rows, 3, px.data());
                }
                clear_canon_state();
        }
}

void GPU::clear_canon_state(){
        // I24_1 is offset-binary in .gba (0.0 encodes as g=128/255, b=a=0);
        // clearing it to (0,0,0,0) decoded as -32768.0 on unpaired qkv (q4 /
        // QKV_PAIR=0).  I16_2 pairs and F32 bit-casts encode 0.0 as all zeros.
        const bool i24_zero = !att_qkv_pair_ && proj_fmt_ == XFormat::I24_1;
        const float g0 = i24_zero ? (128.0f / 255.0f) : 0.0f;
        for (auto& v : canon_state_) {
                if (!v.tex) continue;
                bind_fbo(v.fbo);
                glClearColor(0.0f, g0, 0.0f, 0.0f);
                glClear(GL_COLOR_BUFFER_BIT);
        }
        for (auto& c : canon_cur_) c = 0;
        gl_state_forget_bindings();
}

bool GPU::att_qkv_draw_to(const Mat& qkv, GLuint x, Target& dst, int row, bool triple, GLuint bias){
        CpuScope cs(this, CPU_ATTN);   // PROFILE_CPU
        if (att_qkv_pair_ && wf_can(qkv.type, WStage::QkvPair)) {
            const bool wr = qkv.has_row_scale();
            // QKV_R3: three rows a fragment into the depth-carrying plane.
            // The target's width is the plane's layout, so a matrix that
            // cannot take the third lane while the plane is the three-row one
            // is a wrong answer either way -- refuse instead of drawing a
            // pair into a triple plane (or the reverse).
            const bool triple_ok = !wr && qkv.rows % 3 == 0 &&
                                   (qkv.rows + 2) / 3 == dst.w;
            if (triple && !triple_ok) {
                cerr << "QKV_R3: the qkv plane is three rows a fragment, but this "
                        "matrix is not (" << qkv.rows << " rows, row scale " << (int)wr
                     << "); the plane and the kernel must agree\n";
                exit(2);
            }
            triple = triple && triple_ok;
            const bool fold_bias = bias != 0 && qkv.type == WeightType::INT8 && !triple &&
                                   act_fmt_ == XFormat::I16_2 && (qkv.cols % 4) == 0 &&
                                   qkv.rows >= 2;
            const int pairs = (qkv.rows + 1) / 2;
            const int triples = (qkv.rows + 2) / 3;
            // A t3 qkv holds both rows of the pair in one texel, so its
            // kernel fetches once where the q8 one fetches twice; both write
            // x_st2q, which is why the rope/qk-norm readers do not care.
            GLuint p;
            {
                AttnKeyScope ks(this);
                if (qkv.type == WeightType::T3) {
                    p = x_t3_pair(qkv, wr);
                } else if (qkv.type == WeightType::INT4) {
                    p = x_i4_pair_logits(qkv.rows, qkv.cols, qkv.fmt4, false);
                } else if (triple) {
                    p = x_q8_triple_logits_k1(qkv.rows, qkv.cols);
                } else {
                    p = x_q8_pair_logits_k1(qkv.rows, qkv.cols, wr, fold_bias);
                }
            }
            bind_fbo(dst.fbo);
            // The depth state is load-bearing, not decoration (probes/three_lane_probe):
            // with the test disabled the driver drops every depth store and the
            // third row is simply missing, with no error.  GL_ALWAYS rather than a
            // real test because the row whose code is -32768 must reach the store,
            // and there is no depth clear -- every fragment writes every texel it
            // owns, and a clear is 0.9-1.0 ms a draw.
            if (triple) {
                // The consumers left this plane's own depth texture on the lane's
                // sampler unit (4), and this draw's FBO has it attached: a texture
                // may not be sampled while it is the draw's depth attachment, and
                // the last one this pass wrote was the previous layer's.  Unbind it
                // -- the readers re-bind it after the draw.
                bind_tex(4, 0);
                glEnable(GL_DEPTH_TEST); glDepthFunc(GL_ALWAYS); glDepthMask(GL_TRUE);
            }
            viewport(0, row, triple ? triples : pairs, 1);
            use_program(p);
            bind_tex(0, qkv.tex); set_sampler(p, "W", 0);
            bind_tex(1, x); set_sampler(p, "X", 1);
            if (qkv.type == WeightType::INT4) {
                bind_tex(2, qkv.q4_param_tex); set_sampler(p, "P", 2);
                uniform1f(uloc(p, "ps"), qkv.q4_param_scale);
            } else {
                uniform1f(uloc(p, "ws"), qkv.scale);
                if (wr) { bind_tex(2, qkv.row_scale_tex); set_sampler(p, "WS", 2); }
                if (fold_bias) { bind_tex(3, bias); set_sampler(p, "B", 3); }
            }
            setup_attrib(p);
            draw_tri();
            // The state belongs to this draw alone: every other pass draws into
            // a colour-only target, and leaving the test on across the block
            // would make the driver store a depth plane nothing writes.
            if (triple) glDisable(GL_DEPTH_TEST);
            return fold_bias;
        } else {
            att_qkv_unpaired_ = true;
            matvec_to_row(qkv, x, dst, row);
            return false;
        }
}

void GPU::att_qkv_draw(const Mat& qkv, GLuint x, Target* dst_override){
        Target& dst = dst_override ? *dst_override : qkv_target_;
        const bool folded = att_qkv_draw_to(qkv, x, dst, 0,
                                            dst_override ? false : att_qkv_triple_,
                                            att_qkv_bias_);
        // v5: a block whose projection carries a bias (Marian biases q/k/v
        // separately).  When Q8PairLogits folds the bias directly, no second
        // pass is needed; otherwise add into a second target and swap.
        if (att_qkv_bias_ && !folded) {
                bias_add_f(dst.tex, att_qkv_bias_, qkv_biased_,
                           dst_override ? qkv.rows : 3 * att_dim_,
                           qkv_fmt(), qkv_fmt());
                std::swap(dst, qkv_biased_);
        }
}

void GPU::alloc_qkv_batch(){
        const int rows = att_dim_ + 2 * att_kv_dim_;
        const int w = att_qkv_pair_ ? (rows + 1) / 2 : rows;
        if (qkv_batch_.tex && qkv_batch_.w == w && qkv_batch_.h == att_seq_ &&
            qkv_bias_batch_.tex)
                return;
        qkv_batch_ = make_target(w, att_seq_);
        qkv_bias_batch_ = make_target(w, att_seq_);
}

void GPU::att_qkv_batch(const Mat& qkv, GLuint x, int row){
        CpuScope cs(this, CPU_ATTN);   // PROFILE_CPU
        alloc_qkv_batch();
        // The batch plane is the pair layout whatever the decode path does:
        // its readers take the row from gl_FragCoord.y and there is one draw a
        // position, so a third lane there would be a second mechanism.
        const bool folded = att_qkv_draw_to(qkv, x, qkv_batch_, row, false, att_qkv_bias_);
        if (att_qkv_bias_ && !folded) {
                bias_add_f_row(qkv_batch_.tex, att_qkv_bias_, qkv_bias_batch_,
                               3 * att_dim_, qkv_fmt(), qkv_fmt(), row);
                enc_qkv_src_ = qkv_bias_batch_.tex;
        } else {
                enc_qkv_src_ = qkv_batch_.tex;
        }
}

void GPU::att_qkv_batch_2d(const Mat& qkv, GLuint x, int H, int n, int row0){
        CpuScope cs(this, CPU_ATTN);   // PROFILE_CPU
        alloc_qkv_batch();
        const bool wr = qkv.has_row_scale();
        const bool fold_bias = att_qkv_bias_ != 0 && qkv.type == WeightType::INT8 &&
                               act_fmt_ == XFormat::I16_2 && (qkv.cols % 4) == 0 &&
                               qkv.rows >= 2;
        const int ow = (qkv.rows + 1) / 2;
        GLuint p;
        {
                AttnKeyScope ks(this);
                p = x_q8_pair_logits_k1_2d(qkv.rows, qkv.cols, wr, fold_bias);
        }
        bind_fbo(qkv_batch_.fbo);
        use_program(p);
        bind_tex(0, qkv.tex); set_sampler(p, "W", 0);
        bind_tex(1, x); set_sampler(p, "X", 1);
        uniform1f(uloc(p, "ws"), qkv.scale);
        uniform1f(uloc(p, "xh"), (float)H);
        if (wr) { bind_tex(2, qkv.row_scale_tex); set_sampler(p, "WS", 2); }
        if (fold_bias) { bind_tex(3, att_qkv_bias_); set_sampler(p, "B", 3); }
        setup_attrib(p);
        const int strip = std::min(kDrawCap, ow);
        for (int x0 = 0; x0 < ow; x0 += strip) {
                const int w = std::min(strip, ow - x0);
                viewport(x0, row0, w, n);
                draw_tri();
        }
        enc_qkv_src_ = qkv_batch_.tex;
}

bool GPU::enc_front_batch_ok() const{
        // NOROPE, no qk-norm, one KV segment and the q16 pair projection: the
        // shape the row substitution was written for.  Anything else keeps the
        // per-position front.
        return att_rope_none_ && !att_qk_norm_ && att_nseg_ == 1 && att_qkv_pair_ &&
               !kv_.vstep;
}

void GPU::kv_write_batch(int layer, int n){
        CpuScope cs(this, CPU_ATTN);   // PROFILE_CPU
        if (!enc_front_batch_ok() || n <= 0 || enc_qkv_src_ == 0) return;
        GLuint p = x_kv_batch(n);
        bind_fbo(kv_part(layer, 0).fbo);
        viewport(0, 0, kv_.texels, n);
        use_program(p);
        const int u_qkv = uloc(p, "QKV");
        if (u_qkv != 0) forget_state();
        bind_tex(u_qkv < 0 ? 0 : u_qkv, enc_qkv_src_);
        set_sampler(p, "QKV", u_qkv < 0 ? 0 : u_qkv);
        // NOROPE prunes the rope table and KVSTEP prunes the V step plane; a
        // qk-normed model would still need KN, so ask only for what exists.
        const int u_kn = att_qk_norm_ ? uloc(p, "KN") : -1;
        if (att_qk_norm_) {
                bind_tex(u_kn < 0 ? 1 : u_kn, k_norm_tex_[layer]);
                set_sampler(p, "KN", u_kn < 0 ? 1 : u_kn);
        }
        setup_attrib(p);
        draw_tri();
        att_finish();
}

GLuint GPU::attention_block(const Mat& qkv, GLuint x, int layer, int pos,
                            GLuint kv, bool stage_kv, const Mat* head_gate){
        CpuScope cs(this, CPU_ATTN);   // PROFILE_CPU
        if (qkv_target_.tex == 0 || kv_cache_.empty()) return 0;
        // Per-pass attribution: the block is five dependent draws and the whole
        // thing used to be one number in the profile.
        const bool prof = env_set("LAYER_PROFILE");
        // BLOCK_PROFILE=1: the same marks, but each one closes a hardware-counter
        // region instead of reading a clock, so the block's timeline carries the
        // QPU's own columns -- idle above all -- with a draw's name attached.
        // LAYER_PROFILE's wall cannot separate "this stage worked" from "this
        // stage waited"; the counters can, and the difference between the pair
        // and the lane arms lives in exactly that gap.
        static const bool blk = env_set("BLOCK_PROFILE");
        const bool blk_c = blk && pc_available();
        if (blk_c) {
            glFinish();
            pc_stage_begin();
        }
        auto tp = Clock::now();
        auto lap = [&](const char* name, bool rearm = true) {
            if (blk_c) {
                glFinish();
                unsigned long long idle = 0, frag = 0, exec = 0, quads = 0, tmu = 0;
                if (pc_stage_end(idle, frag, exec, quads, tmu)) {
                    const double to_ms = 1.0 / (GPU::pc_qpus() * (double)GPU::pc_mhz() * 1000.0);
                    auto now = Clock::now();
                    cerr << "BLK " << name << " wall=" << elapsed_ms(tp, now)
                         << " idle=" << (double)idle * to_ms
                         << " frag=" << (double)frag * to_ms
                         << " exec=" << (double)exec * to_ms
                         << " tmu=" << (double)tmu * to_ms
                         << " quads=" << quads << "\n";
                    tp = now;
                }
                if (rearm) pc_stage_begin();
                if (!prof) return;
            }
            if (!prof) return;
            glFinish();
            auto now = Clock::now();
            cerr << "PROFATT " << name << " " << elapsed_ms(tp, now) << "\n";
            tp = now;
        };
        // A replay's delta is a wall delta; DUP_PROFILE=1 answers whether the
        // replay cost QPU cycles or a finish.  Same columns as the PROF stage
        // line (see session_fused.cpp).
        static const bool dup_prof = env_set("DUP_PROFILE");
        const bool dup_c = dup_prof && pc_available();
        auto dup_price = [&](const char* name, auto&& fn) {
            if (!dup_prof) { fn(); return; }
            unsigned long long idle = 0, frag = 0, exec = 0, quads = 0, tmu = 0;
            const auto t0 = Clock::now();
            sync();
            if (dup_c) pc_stage_begin();
            fn();
            sync();
            const double ms = elapsed_ms(t0, Clock::now());
            const bool have = dup_c && pc_stage_end(idle, frag, exec, quads, tmu);
            if (have) {
                const double to_ms = 1.0 / (GPU::pc_qpus() * (double)GPU::pc_mhz() * 1000.0);
                // The same columns the PROF stage line prints, because a
                // replay's wall is only interpretable next to them: gpu is the
                // QPU's fragment-shading cycles, exec the ones that retired an
                // instruction, idle the ones it had nothing to issue, and quads
                // the TMU's text quads.  A wall that rises while gpu falls has
                // to land in idle, in quads, or outside the QPU altogether.
                cerr << "DUPA " << name << " wall=" << ms
                     << " gpu=" << ((double)frag * to_ms)
                     << " exec=" << ((double)exec * to_ms)
                     << " idle=" << ((double)idle * to_ms)
                     << " quads=" << quads
                     << " tmu=" << ((double)tmu * to_ms) << "\n";
            } else {
                cerr << "DUPA " << name << " wall=" << ms << "\n";
            }
        };
        // Two qkv rows per fragment: one activation decode feeds two dot
        // products, exactly like the paired logits pass.  The kernel writes the
        // same per-row q16 integers the 24-bit writer produced (x_st2q applies
        // the identical round/clamp), so the rope/qk-norm/qrot readers see the
        // same values.
        const bool lora_qkv = lora_active_ &&
                              (lora_has(layer, 0) || lora_has(layer, 1) || lora_has(layer, 2));
        const bool use_cross_q = !stage_kv && qkv.rows == att_dim_ &&
                                 att_rope_none_ && !att_qk_norm_ && !env_flag("QROT_COPY") &&
                                 !lora_qkv;
        Target* q_dst = nullptr;
        if (use_cross_q) {
            const int cw = att_qkv_pair_ ? (att_dim_ + 1) / 2 : att_dim_;
            if (cross_q_target_.tex == 0 || cross_q_target_.w != cw || cross_q_target_.h != 1)
                cross_q_target_ = make_target(cw, 1);
            q_dst = &cross_q_target_;
        }
        if (att_has_canon_ && stage_kv) {
            const int cur = canon_cur_[layer];
            const int prev = (cur + 2) % 3;
            const int nxt = (cur + 1) % 3;
            att_qkv_draw(qkv, x, &canon_slot(layer, nxt));
            if (attn_dup("qkv")) dup_price("qkv", [&]{ att_qkv_draw(qkv, x, &canon_slot(layer, nxt)); });
            att_finish();
            if (lora_qkv) lora_apply_qkv(layer, x);
            const int qkv_rows = att_dim_ + 2 * att_kv_dim_;
            uint64_t ck = key64(0x52c4a01100000001ull, (uint64_t)(uint32_t)qkv_rows);
            ck = key64(ck, (uint64_t)(uint32_t)canon_w_);
            ck = key64(ck, (uint64_t)att_qkv_pair_);
            ck = key64(ck, (uint64_t)(uint32_t)proj_fmt_);
            GLuint pc = x_prog_cached(ck,
                [&]{ return "att_canon_" + to_string(qkv_rows) + "_" + to_string(canon_w_) + "_" +
                            to_string((int)att_qkv_pair_) + "_" + x_format_name(proj_fmt_); },
                [&]{ return att_canon_act(qkv_rows, att_qkv_pair_, proj_fmt_, canon_w_); });
            bind_fbo(qkv_target_.fbo);
            use_program(pc);
            bind_tex(0, canon_slot(layer, prev).tex); set_sampler(pc, "S0", 0);
            bind_tex(1, canon_slot(layer, cur).tex);  set_sampler(pc, "S1", 1);
            bind_tex(2, canon_slot(layer, nxt).tex);  set_sampler(pc, "S2", 2);
            bind_tex(3, canon_w_tex_[layer]);         set_sampler(pc, "W", 3);
            setup_attrib(pc);
            const int strip = std::min(kDrawCap, qkv_target_.w);
            for (int x0 = 0; x0 < qkv_target_.w; x0 += strip) {
                const int w = std::min(strip, qkv_target_.w - x0);
                viewport(x0, 0, w, 1);
                draw_tri();
            }
            canon_cur_[layer] = (uint8_t)nxt;
            att_finish();
        } else {
            att_qkv_draw(qkv, x, q_dst);
            if (attn_dup("qkv")) dup_price("qkv", [&]{ att_qkv_draw(qkv, x, q_dst); });
            att_finish();
            if (lora_qkv) lora_apply_qkv(layer, x);
        }
        lap("qkv");
        // QKV_DUMP: exact per-row q16 values of the matvec output, layout-agnostic
        // (QKV_DUMP=1 hashes every layer/position, 2 also prints the first two
        // positions).  This is how a 1-LSB scheduling difference is caught: the
        // row-pair family has produced one before.
        static const char* qkv_dump = getenv("QKV_DUMP");
        if (qkv_dump && layer < 8) {
            const char* d = qkv_dump;
            if (atoi(d) >= 2 && pos < 2) {
                const vector<int> v = qkv_values(qkv.rows);
                cerr << "QKVV " << layer << " " << pos;
                for (int x : v) cerr << " " << x;
                cerr << "\n";
            } else {
                const unsigned long long h = qkv_hash(qkv.rows);
                cerr << "QKVD " << layer << " " << pos << " " << h << "\n";
            }
        }
        if (stage_kv && kv_.vstep) { kv_vscale(layer, pos); lap("vscale"); }
        if (stage_kv) kv_rope_write(layer, pos);
        if (stage_kv && attn_dup("rope"))
            dup_price("rope", [&]{ kv_rope_write(layer, pos); });
        lap("rope");
        att_scores(layer, pos, kv, q_dst);
        lap("scores");
        att_stats(pos);
        if (attn_dup("stats")) dup_price("stats", [&]{ att_stats(pos); });
        lap("stats");
        // q16-packed scores/stats are decoded directly in att_v; the old
        // standalone probability pass is no longer compatible and is retired.
        lap("probs");
        if (att_head_gate_ && !att_head_gate_fused_ && head_gate) {
            const int gw = x_texels(att_heads_, proj_fmt_);
            if (head_gate_target_.tex == 0 || head_gate_target_.w != gw || head_gate_target_.h != 1)
                head_gate_target_ = make_target(gw, 1);
            matvec_to(*head_gate, x, head_gate_target_);
            att_finish();
        }
        att_v(layer, pos, kv);
        if (attn_dup("v")) dup_price("v", [&]{ att_v(layer, pos, kv); });
        static const char* att_dump = getenv("ATT_DUMP");
        if (att_dump && pos == atoi(att_dump)) dump_attention(layer, pos, kv);
        lap("v", false);
        return att_out_.tex;
    }

void GPU::att_finish() {
    // VC4 needs an explicit finish between FBO -> texture passes.
    layer_finish("NF_ATT");
}

void GPU::kv_vscale(int layer, int pos){
        // 8-bit KV only: one fragment per KV head, one texel per position of
        // this layer.  The texel holds the step (head max / 127) and is read by
        // both the V write (to quantise) and att_v (to dequantise), so the two
        // always agree.  It is per layer: the head max is a property of this
        // layer qkv, and one shared plane would be overwritten by the next
        // layer before the previous layer attention is read back.
        GLuint p;
        { AttnKeyScope ks(this); p = x_vscale(); }
        bind_fbo(vs_targets_[layer].fbo);
        viewport(0, pos, att_kv_heads_, 1);
        use_program(p);
        // This kernel reads one sampler, QKV, and nothing else: the rope table
        // was never one of its inputs, so asking for RT here only produced a
        // "uniform not found" line on the q8 KV step path.
        const int u_qkv = uloc(p, "QKV");
        const int u_qkvd = att_qkv_triple_ ? uloc(p, "QKVD") : 4;
        if (u_qkv != 0 || (att_qkv_triple_ && u_qkvd != 4)) forget_state();
        bind_qkv_plane(p, "QKV", u_qkv < 0 ? 0 : u_qkv, u_qkvd < 0 ? 4 : u_qkvd);
        setup_attrib(p);
        draw_tri();
        att_finish();
}

void GPU::att_scores(int layer, int pos, GLuint kv, const Target* q_override){
        // The q16 score-pair layout requires the hoisted q path; ATTN_HOIST=0
        // was removed with the kernel it selected (see att_score).
        const bool sprof = env_set("LAYER_PROFILE");
        auto stp = Clock::now();
        auto slap = [&](const char* n) {
            if (!sprof) return;
            glFinish();
            auto nw = Clock::now();
            cerr << "PROFATT2 " << n << " " << elapsed_ms(stp, nw) << "\n";
            stp = nw;
        };
        // Position-only work first: qk-norm factor per head, then the rotated q.
        // ATTN_FUSE: the scale has one consumer (this qrot), so the fused form
        // computes it inside that kernel and the draw is gone (7 -> 6 draws).
        const bool qn_inline = att_qk_norm_ && !att_rope_none_ && qknorm_inline_on();
        if (att_qk_norm_ && !qn_inline) {
            if (qscale_target_.tex == 0 || qscale_target_.w != att_heads_)
                qscale_target_ = make_target(att_heads_, 1);
            GLuint pq;
            { AttnKeyScope ks(this); pq = x_qnorm(); }
            auto go = [&]{
                bind_fbo(qscale_target_.fbo);
                viewport(0, 0, att_heads_, 1);
                use_program(pq);
                bind_qkv_plane(pq, "R", 0, att_qkv_triple_ ? uloc(pq, "RD") : 4);
                setup_attrib(pq);
                draw_tri();
                att_finish();
            };
            go();
            if (attn_dup("qknorm")) go();
            slap("qknorm");
        }
        // v5 with no rope and no qk-norm: the qrot pass is a q16 -> q16 copy of
        // the Q the qkv draw already wrote (qval() returns qv unchanged), so the
        // score pass reads that target directly and the draw disappears.  The
        // self-attention's projection target also holds K/V and is dim/2 + the
        // K/V half wide, so its program divides by that width instead of dim/2;
        // the cross-attention's 512-row projection is dim/2 wide and keeps the
        // shipped score text.
        const bool q_direct = att_rope_none_ && !att_qk_norm_ && !env_flag("QROT_COPY");
        if (!q_direct) {
            if (qrot_target_.tex == 0 || qrot_target_.w != att_dim_ / 2)
                qrot_target_ = make_target(att_dim_ / 2, 1);
            // The rope table is segmented with the KV cache, so the rotated-Q pass
            // reads the plane for *this* position's segment.  A one-segment session
            // is segment 0 and the shipped text, so this is the identical call.
            int qseg;
            { AttnCoordScope cs(this); qseg = seg_of(pos); }
            GLuint pr;
            { AttnKeyScope ks(this); pr = x_qrot(qseg); }
            auto go_qrot = [&]{
                bind_fbo(qrot_target_.fbo);
                viewport(0, 0, att_dim_ / 2, 1);
                use_program(pr);
                // NOROPE: the compiler drops RT and pos, so the host does not ask
                // for them (a "uniform not found" here reads like a typo).
                const int u_r = uloc(pr, "R");
                const int u_rt = att_rope_none_ ? -1 : uloc(pr, "RT");
                const int u_rd = att_qkv_triple_ ? uloc(pr, "RD") : 4;
                if (u_r != 0 || u_rt != 1 || (att_qkv_triple_ && u_rd != 4)) forget_state();
                bind_qkv_plane(pr, "R", u_r < 0 ? 0 : u_r, u_rd < 0 ? 4 : u_rd);
                if (!att_rope_none_) {
                    bind_tex(u_rt < 0 ? 1 : u_rt, rope_parts_[qseg]);
                    set_sampler(pr, "RT", u_rt < 0 ? 1 : u_rt);
                }
                if (att_qk_norm_) {
                    const int u_qn = uloc(pr, "QN");
                    bind_tex(u_qn < 0 ? 2 : u_qn, q_norm_tex_[layer]);
                    set_sampler(pr, "QN", u_qn < 0 ? 2 : u_qn);
                    // The fused text has no QS: the scale is computed in qval.
                    if (!qn_inline) {
                        const int u_qs = uloc(pr, "QS");
                        bind_tex(u_qs < 0 ? 3 : u_qs, qscale_target_.tex);
                        set_sampler(pr, "QS", u_qs < 0 ? 3 : u_qs);
                    }
                }
                if (!att_rope_none_) uniform1f(uloc(pr, "pos"), (float)pos);
                setup_attrib(pr);
                draw_tri();
                att_finish();
            };
            go_qrot();
            if (attn_dup("qrot")) go_qrot();
            slap("qrot");
        }

        const float invsqrt = [&] {
            AttnCoordScope cs(this);
            return 1.0f / sqrtf((float)att_head_dim_);
        }();
        auto go_score = [&]{
            // Long context: one program and one draw a segment.  Segment k's
            // grid is `seg/2` wide and its fragments are the global positions
            // [k*seg, (k+1)*seg); the shader's own SEGK/SEG put the causal test
            // and the fetch on the global index, so the union of the draws is
            // the same work the single draw did.
            const Target& qsrc = q_override ? *q_override : qkv_target_;
            for (int k = 0; k < att_nseg_; ++k) {
                // Only the self-attention's projection is wider than dim/2;
                // the cross one uses cross_q_target_ (dim/2) and reuses the shipped score text.
                const bool q_plane = q_direct && (qsrc.w != att_dim_ / 2);
                GLuint p;
                { AttnKeyScope ks(this); p = x_score(k, q_plane); }
                // The last slice can be shorter than `seg` when the window does
                // not divide evenly.  Drawing its full width would score pairs
                // that hold no position, which then feed the stats scan and the
                // value pass as if they were real.
                const int rows = std::min(att_seg_, att_seq_ - k * att_seg_);
                bind_fbo(score_parts_[k].fbo);
                viewport(0, 0, (rows + 1) / 2, att_heads_);
                use_program(p);
                bind_tex(0, q_direct ? qsrc.tex : qrot_target_.tex);
                set_sampler(p, "Q", 0);
                bind_tex(1, (kv && k == 0) ? kv : kv_part(layer, k).tex);
                set_sampler(p, "KV", 1);
                uniform1f(uloc(p, "pos"), (float)pos);
                uniform1f(uloc(p, "invsqrt"), invsqrt);
                setup_attrib(p);
                draw_tri();
            }
            att_finish();
        };
        go_score();
        if (attn_dup("score")) go_score();
        slap("score");
    }

void GPU::att_stats(int pos){
        if (att_nseg_ == 1) {
                // The shipped form, unchanged: one draw into att_stats_ itself.
                GLuint p0;
                { AttnKeyScope ks(this); p0 = x_stats(); }
                bind_fbo(att_stats_.fbo);
                viewport(0, 0, att_heads_, 1);
                use_program(p0);
                bind_tex(0, att_scores_.tex);
                set_sampler(p0, "S", 0);
                uniform1f(uloc(p0, "pos"), (float)pos);
                setup_attrib(p0);
                draw_tri();
                att_finish();
                return;
        }
        // Two passes a slice.  The first writes (own max, sum-on-own-max) and
        // the fold takes the max of maxima; the second re-sums every slice
        // against that global max, so the fold's remaining job is a plain add --
        // one rounding on the 1/32 grid, which is what the single-draw kernel
        // does.  A per-slice rescale instead rounds twice and lands an LSB away,
        // and that LSB reaches att_v and every layer after it.
        if (stats_gmax_.tex == 0 || stats_gmax_.w != att_heads_)
                stats_gmax_ = make_target(att_heads_, 1);
        auto pass = [&](bool use_gmax) {
            for (int k = 0; k < att_nseg_; ++k) {
                if (k >= (int)stats_parts_.size()) stats_parts_.resize(att_nseg_);
                if (stats_parts_[k].tex == 0 || stats_parts_[k].w != att_heads_)
                    stats_parts_[k] = make_target(att_heads_, 1);
                GLuint p;
                { AttnKeyScope ks(this); p = x_stats(k); }
                bind_fbo(stats_parts_[k].fbo);
                viewport(0, 0, att_heads_, 1);
                use_program(p);
                bind_tex(0, score_parts_[k].tex);
                set_sampler(p, "S", 0);
                uniform1f(uloc(p, "use_gmax"), use_gmax ? 1.0f : 0.0f);
                if (use_gmax) {
                        bind_tex(1, stats_gmax_.tex);
                        set_sampler(p, "GM", 1);
                }
                uniform1f(uloc(p, "pos"), (float)pos);
                setup_attrib(p);
                draw_tri();
            }
            att_finish();
        };
        pass(false);
        att_stats_fold(false);        // the per-head max, into stats_gmax_
        pass(true);
        att_stats_fold(true);         // the plain add, into att_stats_
    }

// Long context: fold the per-segment (max, sum) pairs into one.  The max is a
// max of maxima; the sum is recomputed as sum_k exp(max_k - max_global) * sum_k,
// which is exact for the same reason the softmax is: the exponentials differ by
// a constant factor that the max has already normalised out.  Reading the
// segment sums back as texels and doing the arithmetic on the host keeps this a
// handful of bytes a layer rather than another shader -- and a shader would have
// to be a second reduction over N samplers anyway.
void GPU::att_stats_fold(bool final){
        const int h = att_heads_;
        vector<float> mx((size_t)att_nseg_ * h), sm((size_t)att_nseg_ * h);
        for (int k = 0; k < att_nseg_; ++k) {
                const vector<uint8_t> b = gpu_read_target_row(stats_parts_[k], 0);
                for (int i = 0; i < h; ++i) {
                        const size_t o = (size_t)i * 4;
                        auto dec = [&](int comp) {
                                const int v = (int)b[o + (size_t)comp * 2] * 256 +
                                              b[o + (size_t)comp * 2 + 1];
                                return (float)(v >= 32768 ? v - 65536 : v);
                        };
                        mx[(size_t)k * h + i] = dec(0) / att_score_scale_;
                        sm[(size_t)k * h + i] = dec(1) / att_sum_scale_;
                }
        }
        if (!final) {
                // Pass 1: the global max per head, on the I24_1 layout xformat.h
                // defines -- offset-binary int24 in .gba with a zero top byte,
                // big-endian, which is what x_q24raw decodes (g*65536+b*256+a
                // -2^23).  Writing it as r*2^24+... reads back as -2^23 and
                // makes every sum 0.
                vector<uint8_t> g((size_t)h * 4, 0);
                for (int i = 0; i < h; ++i) {
                        float m = -1e30f;
                        for (int k = 0; k < att_nseg_; ++k)
                                m = std::max(m, mx[(size_t)k * h + i]);
                        long q = lrintf(m * att_score_scale_);
                        q = std::max(-8388608L, std::min(8388607L, q)) + 8388608L;
                        g[(size_t)i * 4 + 0] = 0;
                        g[(size_t)i * 4 + 1] = (uint8_t)((q >> 16) & 0xFF);
                        g[(size_t)i * 4 + 2] = (uint8_t)((q >> 8) & 0xFF);
                        g[(size_t)i * 4 + 3] = (uint8_t)(q & 0xFF);
                }
                glBindTexture(GL_TEXTURE_2D, stats_gmax_.tex);
                glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, h, 1, GL_RGBA, GL_UNSIGNED_BYTE, g.data());
                forget_state();
                return;
        }
        vector<uint8_t> out((size_t)h * 4);
        for (int i = 0; i < h; ++i) {
                float g = -1e30f;
                for (int k = 0; k < att_nseg_; ++k) g = std::max(g, mx[(size_t)k * h + i]);
                // Pass 2: every slice already summed against `g`, so this is a
                // plain add of values on one grid.
                double sum = 0.0;
                for (int k = 0; k < att_nseg_; ++k) sum += (double)sm[(size_t)k * h + i];
                auto enc = [&](int comp, float v, float scale) {
                        int q = (int)lrintf(v * scale);
                        if (q < -32768) q = -32768;
                        if (q > 32767) q = 32767;
                        if (q < 0) q += 65536;
                        out[(size_t)i * 4 + (size_t)comp * 2] = (uint8_t)(q >> 8);
                        out[(size_t)i * 4 + (size_t)comp * 2 + 1] = (uint8_t)(q & 255);
                };
                enc(0, g, att_score_scale_);
                enc(1, (float)sum, att_sum_scale_);
        }
        glBindTexture(GL_TEXTURE_2D, att_stats_.tex);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, h, 1, GL_RGBA, GL_UNSIGNED_BYTE, out.data());
        forget_state();
}

void GPU::att_probs(int pos){
        GLuint p = x_prob();
        bind_fbo(att_probs_.fbo);
        viewport(0, 0, att_seq_ / 2, att_heads_);
        use_program(p);
        bind_tex(0, att_scores_.tex);
        set_sampler(p, "S", 0);
        bind_tex(1, att_stats_.tex);
        set_sampler(p, "ST", 1);
        uniform1f(uloc(p, "pos"), (float)pos);
        setup_attrib(p);
        draw_tri();
        att_finish();
    }

void GPU::att_v(int layer, int pos, GLuint kv){
        // q16 score/stats layout has one packed texel per head; fused decode is mandatory.
        if (att_nseg_ == 1) {
                GLuint p0;
                { AttnKeyScope ks(this); p0 = x_v(); }
                bind_fbo(att_out_.fbo);
                viewport(0, 0, att_out_.w, 1);
                use_program(p0);
                if (att_head_gate_) forget_state();
                bind_tex(0, att_scores_.tex);
                set_sampler(p0, "S", 0);
                bind_tex(2, att_stats_.tex);
                set_sampler(p0, "ST", 2);
                bind_tex(1, kv ? kv : kv_cache_[layer].tex);
                set_sampler(p0, "KV", 1);
                if (kv_.vstep) {
                        bind_tex(3, vs_targets_[layer].tex);
                        set_sampler(p0, "VS", 3);
                }
                if (att_head_gate_) {
                        bind_tex(5, att_head_gate_fused_ ? canon_slot(layer, canon_cur_[layer]).tex
                                                         : head_gate_target_.tex);
                        set_sampler(p0, "HG", 5);
                        if (att_head_gate_fused_)
                                uniform1f(uloc(p0, "hgs"), att_head_gate_scale_[layer]);
                }
                uniform1f(uloc(p0, "pos"), (float)pos);
                setup_attrib(p0);
                draw_tri();
                att_finish();
                return;
        }
        // Long context: the V accumulation is a sum over positions, so a slice
        // can only produce a partial.  Each slice writes its OWN target -- a
        // texture cannot be sampled while it is the render target -- and
        // att_v_fold() sums them with the format's own X1/XST.
        for (int k = 0; k < att_nseg_; ++k) {
            if (k >= (int)v_parts_.size()) v_parts_.resize(att_nseg_);
            if (v_parts_[k].tex == 0 || v_parts_[k].w != att_out_.w)
                v_parts_[k] = make_target(att_out_.w, 1);
            GLuint p;
            { AttnKeyScope ks(this); p = x_v(k, false); }
            bind_fbo(v_parts_[k].fbo);
            viewport(0, 0, att_out_.w, 1);
            use_program(p);
            if (att_head_gate_) forget_state();
            bind_tex(0, score_parts_[k].tex);
            set_sampler(p, "S", 0);
            bind_tex(2, att_stats_.tex);
            set_sampler(p, "ST", 2);
            bind_tex(1, (kv && k == 0) ? kv : kv_part(layer, k).tex);
            set_sampler(p, "KV", 1);
            if (kv_.vstep) {
                bind_tex(3, vs_part(layer, k).tex);
                set_sampler(p, "VS", 3);
            }
            if (att_head_gate_) {
                bind_tex(5, att_head_gate_fused_ ? canon_slot(layer, canon_cur_[layer]).tex
                                                 : head_gate_target_.tex);
                set_sampler(p, "HG", 5);
                if (att_head_gate_fused_)
                        uniform1f(uloc(p, "hgs"), att_head_gate_scale_[layer]);
            }
            uniform1f(uloc(p, "pos"), (float)pos);
            setup_attrib(p);
            draw_tri();
        }
        att_finish();
        att_v_fold();
    }

// Long context: sum the per-slice value partials into att_out_.  A GPU pass, not
// a host decode: the packed fixed-point layouts are the format's business, and
// re-implementing I24_1 in C++ is how its encoder drifted once already (the
// value lives in .gba with a zero top byte; reading .rgba as a 24-bit number is
// a different format).
void GPU::att_v_fold(){
        if (att_nseg_ <= 1) { att_out_ = v_parts_[0]; return; }
        // Every slice has to be folded in.  A slice left unbound reads unit 0,
        // which sums the first slice again and silently loses the rest --
        // measured at nine slices before this was a loop: PPL 59.0 against 1.2
        // for the same text at one slice.
        //
        // The fold's program carries one sampler a slice, so it can only cover
        // as many slices as there are texture units.  When there are more, the
        // fold runs in rounds and each round adds into att_out_ (the second and
        // later rounds use the accumulate form of the kernel).
        // A round folds at most `units` slices when it only reads, and one fewer
        // when it also adds, because ACC needs a unit of its own: binding ACC to
        // unit `n` with n == units is off the end of 0..units-1 and the driver
        // then reads unit 0, i.e. the first slice again.
        // Eight, not the queried GL_MAX_TEXTURE_IMAGE_UNITS: Xe answers 32, but
        // this engine's own bind path (bind_tex/set_sampler) addresses units
        // 0..7 and the kernels are written for that ceiling.  Using the queried
        // number asked one draw to bind sixteen samplers, most of which never
        // reached the program.
        const int units = std::min(8, max_texture_units());
        const int per_round = std::max(1, units - 1);
        if (att_nseg_ > per_round) {
                if (v_fold_tmp_.tex == 0 || v_fold_tmp_.w != att_out_.w)
                        v_fold_tmp_ = make_target(att_out_.w, 1);
                if (v_fold_tmp2_.tex == 0 || v_fold_tmp2_.w != att_out_.w)
                        v_fold_tmp2_ = make_target(att_out_.w, 1);
        }
        int round = 0;
        for (int base = 0; base < att_nseg_; base += per_round, ++round) {
                const int n = std::min(per_round, att_nseg_ - base);
                const bool add = round > 0;
                GLuint fp;
                { AttnKeyScope ks(this); fp = x_v_fold(n, add); }
                const bool last = (base + n >= att_nseg_);
                Target& dst = last ? att_out_
                                   : ((round & 1) ? v_fold_tmp2_ : v_fold_tmp_);
                const Target& src = (round & 1) ? v_fold_tmp_ : v_fold_tmp2_;
                bind_fbo(dst.fbo);
                viewport(0, 0, att_out_.w, 1);
                use_program(fp);
                forget_state();
                for (int k = 0; k < n; ++k) {
                        const string nm = "V" + std::to_string(k);
                        bind_tex(k, v_parts_[base + k].tex);
                        set_sampler(fp, nm.c_str(), k);
                }
                if (add) {
                        bind_tex(n, src.tex);
                        set_sampler(fp, "ACC", n);
                }
                uniform1f(uloc(fp, "VW"), (float)att_out_.w);
                setup_attrib(fp);
                draw_tri();
                att_finish();
        }
}

void GPU::kv_rope_write(int layer, int pos){
        // Long context: the row is written into the segment that owns `pos`, at
        // its offset inside that segment.  The rope table and the V step plane
        // carry the same cut, so every sampler this kernel reads is bound for
        // the segment it is writing.
        int sg, off;
        { AttnCoordScope cs(this); sg = seg_of(pos); off = seg_off(pos); }
        // The program is the one for *this* segment: SEGK is a compile-time
        // constant in its text, so the rope table's y and the V step plane's y
        // are both `pos - SEGK*SEG`.  Asking for segment 0's program while
        // writing segment k's row is how every position past the first segment
        // read the wrong rope pair (a silent, plausible-looking wrong number).
        const bool vmix = att_value_residual_ && layer > 0;
        GLuint p;
        { AttnKeyScope ks(this); p = x_kv_rope(sg, vmix); }
        bind_fbo(kv_part(layer, sg).fbo);
        // The viewport's y is where the row goes, and the kernel's rope/V-step
        // fetch must read the *same* row of its segment-sized plane.  A
        // one-segment session has `seg_off(pos) == pos` and the shipped shader
        // text, so this is the identical call; a split session writes into the
        // segment's own texture at the offset, and SEGK in the text makes the
        // rope table agree.
        viewport(0, off, kv_.texels, 1);
        use_program(p);
        // Bind every sampler to the unit the *program* declares.  The shipped
        // text puts QKV on unit 0 and RT on 1; a segmented text declares its
        // planes first, so the driver numbers QKV 1 and RT 0.  bind_tex caches
        // by unit and set_sampler by (program, name), so a different numbering
        // has to forget the unit cache or the bind is skipped as "already done"
        // while the unit really holds the previous program's texture.
        // Ask only for the uniforms this build actually emits: uloc() prints a
        // "not found" line for a name the compiler dropped, and KN/VS are
        // inside `if(QKNORM==1)` / `if(KVSTEP==1)` in the kernel, so a q16
        // container legitimately has no VS at all.
        if (vmix) {
                forget_state();
                bind_qkv_plane(p, "QKV", 0, 4);
                if (!att_rope_none_) {
                        bind_tex(1, rope_parts_[sg]);
                        set_sampler(p, "RT", 1);
                }
                if (att_qk_norm_) {
                        bind_tex(2, k_norm_tex_[layer]);
                        set_sampler(p, "KN", 2);
                }
                if (kv_.vstep) {
                        bind_tex(3, vs_part(layer, sg).tex);
                        set_sampler(p, "VS", 3);
                }
                bind_tex(5, kv_part(0, sg).tex);
                set_sampler(p, "VF", 5);
                uniform1f(uloc(p, "vmix0"), att_value_mix_[(size_t)layer * 2 + 0]);
                uniform1f(uloc(p, "vmix1"), att_value_mix_[(size_t)layer * 2 + 1]);
        } else {
                const int u_qkv = uloc(p, "QKV");
                // With NOROPE the rotation is dead code to the compiler, so RT (and the
                // write kernel's pos) are pruned out of the program: asking for them
                // prints "uniform not found", which for a *deliberately* removed fetch
                // reads like a typo.  The host knows, so it does not ask.
                const int u_rt = att_rope_none_ ? -1 : uloc(p, "RT");
                // QKV_R3 adds one sampler (the third row's depth plane) on unit 4,
                // which is past the four this kernel already declares.
                const int u_qkvd = att_qkv_triple_ ? uloc(p, "QKVD") : 4;
                if (u_qkv != 0 || u_rt != 1 || (att_qkv_triple_ && u_qkvd != 4)) forget_state();
                bind_qkv_plane(p, "QKV", u_qkv < 0 ? 0 : u_qkv, u_qkvd < 0 ? 4 : u_qkvd);
                if (!att_rope_none_) {
                        bind_tex(u_rt < 0 ? 1 : u_rt, rope_parts_[sg]);
                        set_sampler(p, "RT", u_rt < 0 ? 1 : u_rt);
                }
                if (att_qk_norm_) {
                        const int u_kn = uloc(p, "KN");
                        bind_tex(u_kn < 0 ? 2 : u_kn, k_norm_tex_[layer]);
                        set_sampler(p, "KN", u_kn < 0 ? 2 : u_kn);
                }
                if (kv_.vstep) {
                        const int u_vs = uloc(p, "VS");
                        bind_tex(u_vs < 0 ? 3 : u_vs, vs_part(layer, sg).tex);
                        set_sampler(p, "VS", u_vs < 0 ? 3 : u_vs);
                }
        }
        // The write kernel's `pos` is the row inside its own segment: the
        // viewport already put the draw there, and the rope table and V step
        // plane it reads are segment-sized.  Handing it the global position
        // read past the end of both planes for every position past the first
        // segment.
        if (!att_rope_none_) uniform1f(uloc(p, "pos"), (float)off);
        setup_attrib(p);
        draw_tri();
        att_finish();
    }

// ---- Batched-query attention helpers (v5 encoder & PREFILL_2D) -------------
// att_stage / att_qrot_stage stage each position's rotated Q into row b of
// qrot_batch_ and its K/V into the cache when the v5 encoder batch front is
// inactive (ATTB_SERIAL or !enc_front_batch_ok()).  att_scores_batch scores N
// queries in one draw (seq/2 x heads*n, row r = h*n + b, adjacent rows
// coalescing KV fetches in 2x2 quads).  att_stats_row / att_v_row reduce row b
// from scores_batch_.

void GPU::att_stage(const Mat& qkv, GLuint x, int layer, int pos, int b, int n){
        att_qkv_draw(qkv, x);
        att_finish();
        if (kv_.vstep) kv_vscale(layer, pos);
        kv_rope_write(layer, pos);
        att_qrot_stage(layer, pos, b, n);
}

void GPU::att_qrot_stage(int layer, int pos, int b, int n){
        if (qrot_batch_.tex == 0 || qrot_batch_.w != att_dim_ / 2 || qrot_batch_.h != n)
            qrot_batch_ = make_target(att_dim_ / 2, n);
        // The prefill stage shares the qrot builder, so the same ATTN_FUSE form
        // has to drop the qknorm draw here as well (the dense family only: the
        // v5 front has no rope and is excluded by the shader's own condition).
        const bool qn_inline = att_qk_norm_ && !att_rope_none_ && qknorm_inline_on();
        if (att_qk_norm_ && !qn_inline) {
            if (qscale_target_.tex == 0 || qscale_target_.w != att_heads_)
                qscale_target_ = make_target(att_heads_, 1);
            GLuint pq = x_qnorm();
            bind_fbo(qscale_target_.fbo);
            viewport(0, 0, att_heads_, 1);
            use_program(pq);
            bind_qkv_plane(pq, "R", 0, att_qkv_triple_ ? uloc(pq, "RD") : 4);
            setup_attrib(pq);
            draw_tri();
            att_finish();
        }
        GLuint pr = x_qrot();
        bind_fbo(qrot_batch_.fbo);
        // The qrot kernel reads gl_FragCoord.x only, so rendering at y = b
        // stages row b with the serial text unchanged.
        viewport(0, b, att_dim_ / 2, 1);
        use_program(pr);
        bind_qkv_plane(pr, "R", 0, att_qkv_triple_ ? uloc(pr, "RD") : 4);
        if (!att_rope_none_) {
                bind_tex(1, rope_tex_);
                set_sampler(pr, "RT", 1);
        }
        if (att_qk_norm_) {
            bind_tex(2, q_norm_tex_[layer]);
            set_sampler(pr, "QN", 2);
            if (!qn_inline) {   // the fused text computes rq in qval
                bind_tex(3, qscale_target_.tex);
                set_sampler(pr, "QS", 3);
            }
        }
        if (!att_rope_none_) uniform1f(uloc(pr, "pos"), (float)pos);
        setup_attrib(pr);
        draw_tri();
        att_finish();
}

void GPU::alloc_cross_kv(int n){
        // Height `att_seq_`, not `n`: every attention kernel addresses the KV plane
        // with the compile-time `SEQ` (`(pos+0.5)/SEQ`), so a plane six rows tall
        // put the source positions in the top tenth of a 64-row grid and every
        // query read row 0.  The self-attention's cache has this height for the
        // same reason.
        (void)n;
        // These planes are a per-container singleton: the shape is
        // (kv_.texels x att_seq_) whatever the source length is, and a second
        // encode overwrites the same rows.  Rebuilding them every call allocated
        // a fresh texture and FBO and left the previous pair in the scene
        // ledger until release_scene(): one translation leaked
        // kv_cache_.size() * kv_.texels * att_seq_ * 4 B (6.3 MB at 512x512),
        // and a repeat of three exhausted the board's CMA and hung the GPU
        // (the board's watchdog then rebooted it).  Reuse them.
        const bool stale = cross_kv_.size() != kv_cache_.size() ||
                           (!cross_kv_.empty() &&
                            (cross_kv_[0].tex == 0 || cross_kv_[0].w != kv_.texels ||
                             cross_kv_[0].h != att_seq_));
        if (!stale) return;
        cross_kv_.assign((size_t)kv_cache_.size(), Target());
        for (size_t l = 0; l < cross_kv_.size(); ++l)
                cross_kv_[l] = make_target(kv_.texels, att_seq_);
}

void GPU::alloc_cross_proj(){
        const int w = x_texels(att_kv_dim_, proj_fmt_);
        if (cross_proj_.tex && cross_proj_.w == w && cross_proj_.h == att_seq_) return;
        cross_proj_ = make_target(w, att_seq_);
}

void GPU::alloc_enc_h_batch(){
        const int w = x_texels(att_dim_, act_fmt_);
        if (enc_h_batch_.tex && enc_h_batch_.w == w && enc_h_batch_.h == att_seq_) return;
        enc_h_batch_ = make_target(w, att_seq_);
}

void GPU::cross_matvec_batch(const Mat& m, GLuint xb, int n, Target& out){
        CpuScope cs(this, CPU_MATVEC);   // PROFILE_CPU
        if (n <= 0 || m.rows <= 0 || xb == 0) return;
        const bool wrow = wf(m.type).wrow && wf_can(m.type, WStage::Batch) && m.has_row_scale();
        const GLuint p = x_q8_batch(m.rows, m.cols, wrow);
        bind_fbo(out.fbo);
        use_program(p);
        bind_tex(0, m.tex);
        set_sampler(p, "W", 0);
        bind_tex(1, xb);
        set_sampler(p, "X", 1);
        if (wrow) { bind_tex(3, m.row_scale_tex); set_sampler(p, "WS", 3); }
        // Both divisors are the textures' own dimensions: the X plane is a row
        // of the activation layout, the outputs land in rows 0..n-1 of `out`.
        uniform1f(uloc(p, "xh"), (float)out.h);
        uniform1f(uloc(p, "xw"), (float)x_texels(m.cols, act_fmt_));
        uniform1f(uloc(p, "ws"), m.scale);
        setup_attrib(p);
        // VC4's 1024-fragment draw cap is width-only (probes/prefill2d_probe),
        // so rows up to kDrawCap fit in a single height-n draw.
        const int strip = std::min(kDrawCap, m.rows);
        for (int x0 = 0; x0 < m.rows; x0 += std::max(1, strip)) {
                const int w = std::min(std::max(1, strip), m.rows - x0);
                viewport(x0, 0, w, n);
                draw_tri();
        }
        layer_finish("NF_MAT");
}

void GPU::cross_kv_store_batch(int layer, GLuint proj, int n, bool v_half, GLuint bias){
        CpuScope cs(this, CPU_ATTN);   // PROFILE_CPU
        if (layer < 0 || (size_t)layer >= cross_kv_.size() || cross_kv_[layer].tex == 0 ||
            proj == 0 || n <= 0) return;
        const int half = kv_.texels / 2;
        GLuint p = x_prog(string("xkvqb_") + (v_half ? "v" : "k") + "_" +
                              to_string(kv_.texels) + "_" + to_string((int)kv_.codec) +
                              "_" + x_format_name(proj_fmt_),
                          ::att_cross_kv_batch(att_cfg(), v_half, proj_fmt_, bias != 0));
        bind_fbo(cross_kv_[layer].fbo);
        // Rows 0..n-1 of both planes; the row is gl_FragCoord.y in the shader,
        // and NB is the shared height (att_seq_), not n, because the KV plane
        // is addressed with the compile-time SEQ.
        viewport(v_half ? half : 0, 0, half, n);
        use_program(p);
        bind_tex(0, proj);
        set_sampler(p, "XS", 0);
        if (bias) { bind_tex(1, bias); set_sampler(p, "BS", 1); }
        uniform1f(uloc(p, "XOFF"), v_half ? (float)half : 0.0f);
        uniform1f(uloc(p, "NB"), (float)att_seq_);
        setup_attrib(p);
        draw_tri();
}

// One half of one row of the cross plane.  The viewport is where the values go --
// K at x=0, V at x=kv_dim/2 -- so one draw is one half of one position's row, and
// the kernel is the attention's own KV encoder (same grid, so nothing can drift).
void GPU::cross_kv_store(int layer, GLuint x, int b, bool v_half, GLuint bias){
        CpuScope cs(this, CPU_ATTN);   // PROFILE_CPU
        if (layer < 0 || (size_t)layer >= cross_kv_.size() || cross_kv_[layer].tex == 0) return;
        const int half = kv_.texels / 2;
        GLuint p = x_prog(string("xkv_") + (v_half ? "v" : "k") + "_" +
                              to_string(kv_.texels) + "_" + to_string((int)kv_.codec) +
                              "_" + x_format_name(proj_fmt_),
                          ::att_cross_kv(att_cfg(), v_half, proj_fmt_, bias != 0));
        bind_fbo(cross_kv_[layer].fbo);
        viewport(v_half ? half : 0, b, half, 1);
        use_program(p);
        bind_tex(0, x);
        set_sampler(p, "XS", 0);
        if (bias) { bind_tex(1, bias); set_sampler(p, "BS", 1); }
        uniform1f(uloc(p, "XOFF"), v_half ? (float)half : 0.0f);
        setup_attrib(p);
        draw_tri();
}

void GPU::att_scores_batch(int layer, int pos0, int n, GLuint q_tex){
        CpuScope cs(this, CPU_ATTN);   // PROFILE_CPU
        if (scores_batch_.tex == 0 || scores_batch_.w != att_seq_ / 2 ||
            scores_batch_.h != att_heads_ * n)
            scores_batch_ = make_target(att_seq_ / 2, att_heads_ * n);
        GLuint p = x_score_batch(n, q_tex != 0);
        bind_fbo(scores_batch_.fbo);
        const int w = std::min(att_seq_ / 2, (pos0 + n + 1) / 2);
        viewport(0, 0, w, att_heads_ * n);
        use_program(p);
        bind_tex(0, q_tex ? q_tex : qrot_batch_.tex);
        set_sampler(p, "Q", 0);
        bind_tex(1, kv_cache_[layer].tex);
        set_sampler(p, "KV", 1);
        // The bidirectional build has no clip to make, so the compiler prunes
        // `pos` out and uloc() prints "uniform not found" -- which is the
        // warning a typo produces, so a deliberate absence has to be silent.
        if (att_causal_) uniform1f(uloc(p, "pos"), (float)pos0);
        uniform1f(uloc(p, "invsqrt"), 1.0f / sqrtf((float)att_head_dim_));
        setup_attrib(p);
        draw_tri();
        att_finish();
}

void GPU::att_stats_row(int pos, int b, int n){
        CpuScope cs(this, CPU_ATTN);   // PROFILE_CPU
        GLuint p = x_stats_row(n);
        bind_fbo(att_stats_.fbo);
        viewport(0, 0, att_heads_, 1);
        use_program(p);
        bind_tex(0, scores_batch_.tex);
        set_sampler(p, "S", 0);
        // `pos` is live in both modes: causal, it is this query's position;
        // bidirectional, the last *valid* key (the scan is what bounds which
        // keys enter the softmax either way).  Gating this on `causal` left the
        // uniform at its default of 0, so every query saw exactly one key and
        // the encoder's attention returned V of position 0.
        uniform1f(uloc(p, "pos"), (float)pos);
        uniform1f(uloc(p, "qrow0"), (float)b);
        setup_attrib(p);
        draw_tri();
        att_finish();
}

void GPU::alloc_stats_batch(){
        if (stats_batch_.tex && stats_batch_.w == att_heads_ && stats_batch_.h == att_seq_)
                return;
        stats_batch_ = make_target(att_heads_, att_seq_);
}

void GPU::att_stats_batch(int pos, int n){
        CpuScope cs(this, CPU_ATTN);   // PROFILE_CPU
        if (n <= 0) return;
        alloc_stats_batch();
        GLuint p = x_stats_batch(n);
        bind_fbo(stats_batch_.fbo);
        viewport(0, 0, att_heads_, n);
        use_program(p);
        bind_tex(0, scores_batch_.tex);
        set_sampler(p, "S", 0);
        uniform1f(uloc(p, "pos"), (float)pos);
        setup_attrib(p);
        draw_tri();
        att_finish();
}

void GPU::alloc_enc_ctx(){
        const int w = x_texels(att_dim_, act_fmt_);
        if (enc_ctx_.tex && enc_ctx_.w == w && enc_ctx_.h == att_seq_) return;
        enc_ctx_ = make_target(w, att_seq_);
}

void GPU::att_v_batch(int layer, int pos, int n){
        CpuScope cs(this, CPU_ATTN);   // PROFILE_CPU
        if (n <= 0) return;
        alloc_enc_ctx();
        GLuint p = x_v_batch(n);
        bind_fbo(enc_ctx_.fbo);
        viewport(0, 0, enc_ctx_.w, n);
        use_program(p);
        bind_tex(0, scores_batch_.tex);
        set_sampler(p, "S", 0);
        bind_tex(2, stats_batch_.tex);
        set_sampler(p, "ST", 2);
        bind_tex(1, kv_cache_[layer].tex);
        set_sampler(p, "KV", 1);
        if (kv_.vstep) {
                bind_tex(3, vs_targets_[layer].tex);
                set_sampler(p, "VS", 3);
        }
        uniform1f(uloc(p, "pos"), (float)pos);
        setup_attrib(p);
        draw_tri();
        att_finish();
}

void GPU::att_v_row(int layer, int pos, int b, int n, bool stats_batched){
        CpuScope cs(this, CPU_ATTN);   // PROFILE_CPU
        GLuint p = x_v_row(n, stats_batched);
        bind_fbo(att_out_.fbo);
        viewport(0, 0, att_out_.w, 1);
        use_program(p);
        bind_tex(0, scores_batch_.tex);
        set_sampler(p, "S", 0);
        bind_tex(2, stats_batched ? stats_batch_.tex : att_stats_.tex);
        set_sampler(p, "ST", 2);
        bind_tex(1, kv_cache_[layer].tex);
        set_sampler(p, "KV", 1);
        if (kv_.vstep) {
            bind_tex(3, vs_targets_[layer].tex);
            set_sampler(p, "VS", 3);
        }
        // `pos` is live in both modes: causal, it is this query's position;
        // bidirectional, the last *valid* key (the scan is what bounds which
        // keys enter the softmax either way).  Gating this on `causal` left the
        // uniform at its default of 0, so every query saw exactly one key and
        // the encoder's attention returned V of position 0.
        uniform1f(uloc(p, "pos"), (float)pos);
        uniform1f(uloc(p, "qrow0"), (float)b);
        setup_attrib(p);
        draw_tri();
        att_finish();
}

void GPU::att_qkv_draw_2d(const Mat& qkv, GLuint x, int H, int n){
        if (!wf_accepts(qkv.type, act_fmt_)) wf_no_activation("att_qkv_draw_2d", qkv.type, act_fmt_);
        const bool pair = att_qkv_pair_ && wf_can(qkv.type, WStage::QkvPair);
        const int ow = pair ? (qkv.rows + 1) / 2 : qkv.rows;
        if (p2d_qkv_.tex == 0 || p2d_qkv_.w != ow || p2d_qkv_.h != H)
                p2d_qkv_ = make_target(ow, H);
        const bool wr = !pair && wf(qkv.type).wrow && qkv.has_row_scale();
        const bool wr_pair = pair && wf(qkv.type).wrow && qkv.has_row_scale();
        GLuint p = 0;
        if (pair) {
                if (qkv.type == WeightType::T3)
                        p = x_t3_pair_2d(qkv, wr_pair);
                else if (qkv.type == WeightType::INT4)
                        p = x_i4_pair_logits_2d(qkv.rows, qkv.cols, qkv.fmt4);
                else
                        p = x_q8_pair_logits_k1_2d(qkv.rows, qkv.cols, wr_pair);
        } else {
                switch (qkv.type) {
                    case WeightType::INT4: p = x_i4_2d(qkv.rows, qkv.cols, qkv.fmt4); break;
                    case WeightType::INT8: p = x_q8_2d(qkv.rows, qkv.cols, wr); break;
                    case WeightType::T3:   p = x_t3_2d(qkv, wr); break;
                    case WeightType::INT6:
                    case WeightType::INT16:
                        wf_no_kernel("att_qkv_draw_2d", qkv.type);
                        break;
                }
        }
        bind_fbo(p2d_qkv_.fbo);
        use_program(p);
        bind_tex(0, qkv.tex); set_sampler(p, "W", 0);
        bind_tex(1, x);       set_sampler(p, "X", 1);
        if (qkv.type == WeightType::INT4) {
                bind_tex(2, qkv.q4_param_tex); set_sampler(p, "P", 2);
                uniform1f(uloc(p, "ps"), qkv.q4_param_scale);
        } else {
                uniform1f(uloc(p, "ws"), qkv.scale);
                if (wr || wr_pair) {
                        bind_tex(2, qkv.row_scale_tex);
                        set_sampler(p, "WS", 2);
                }
        }
        uniform1f(uloc(p, "xh"), (float)H);
        setup_attrib(p);
        const int strip = std::min(kDrawCap, ow);
        for (int x0 = 0; x0 < ow; x0 += strip) {
                const int w = std::min(strip, ow - x0);
                viewport(x0, 0, w, n);
                draw_tri();
        }
        att_finish();
}

// ---- Long context: PREFILL_2D on a segmented session -----------------------
//
// A 2D batch writes one KV/VS slice -- the session splits a group at the slice
// boundary -- so every pass that *writes* uses the batch's own slice and the
// position inside it (the rope table, the V step plane and the cache row are
// all slice-sized, and the program is the slice's own because SEGK is in its
// text).  Every pass that *reads* has to scan all slices up to that one:
// attention is over the whole prefix, so a slice before the batch is all-past
// and the batch's own slice is bounded by the queries' positions -- and a past
// slice is handed the batch's position in *that* slice's frame, because the
// scan's range end puts one pair past a full slice and the query's distance
// from it decides whether that pair's second half counts.  The join is the
// serial path's -- a host max-of-maxima fold, a second stats pass against the
// folded max, and a GPU value fold -- except one row a query instead of one row
// a token.
Target& GPU::p2d_score_part(int k, int H){
        if ((int)p2d_score_parts_.size() < att_nseg_) p2d_score_parts_.resize(att_nseg_);
        const int w = (att_seg_ + 1) / 2;
        Target& t = p2d_score_parts_[(size_t)k];
        if (t.tex == 0 || t.w != w || t.h != att_heads_ * H)
                t = make_target(w, att_heads_ * H);
        return t;
}

Target& GPU::p2d_stats_part(int k, int H){
        if ((int)p2d_stats_parts_.size() < att_nseg_) p2d_stats_parts_.resize(att_nseg_);
        Target& t = p2d_stats_parts_[(size_t)k];
        if (t.tex == 0 || t.w != att_heads_ || t.h != H) t = make_target(att_heads_, H);
        return t;
}

Target& GPU::p2d_v_part(int k, int H){
        if ((int)p2d_v_parts_.size() < att_nseg_) p2d_v_parts_.resize(att_nseg_);
        const int ow = x_texels(att_dim_, act_fmt_);
        Target& t = p2d_v_parts_[(size_t)k];
        if (t.tex == 0 || t.w != ow || t.h != H) t = make_target(ow, H);
        return t;
}

void GPU::kv_vscale_2d(int layer, int pos0, int n, int H){
        const int sg = seg_of(pos0), off = seg_off(pos0);
        GLuint p;
        { AttnKeyScope ks(this); p = x_vscale_2d(); }
        bind_fbo(vs_part(layer, sg).fbo);
        viewport(0, off, att_kv_heads_, n);
        use_program(p);
        bind_tex(0, p2d_qkv_.tex);
        set_sampler(p, "QKV", 0);
        uniform1f(uloc(p, "pos"), (float)off);
        uniform1f(uloc(p, "xh"), (float)H);
        setup_attrib(p);
        draw_tri();
        att_finish();
}

void GPU::kv_rope_write_2d(int layer, int pos0, int n, int H){
        const int sg = seg_of(pos0), off = seg_off(pos0);
        const bool vmix = att_value_residual_ && layer > 0;
        GLuint p;
        { AttnKeyScope ks(this); p = x_kv_rope_2d(sg, vmix); }
        bind_fbo(kv_part(layer, sg).fbo);
        use_program(p);
        // A segmented program declares its planes first (RT, VS, then QKV, KN),
        // so the units are not the shipped ones and the bind cache has to be
        // forgotten -- the serial driver's contract, same reason.
        if (vmix) {
                forget_state();
                bind_tex(0, p2d_qkv_.tex);
                set_sampler(p, "QKV", 0);
                if (!att_rope_none_) {
                        bind_tex(1, rope_parts_[sg]);
                        set_sampler(p, "RT", 1);
                }
                if (att_qk_norm_) {
                        bind_tex(2, k_norm_tex_[layer]);
                        set_sampler(p, "KN", 2);
                }
                if (kv_.vstep) {
                        bind_tex(3, vs_part(layer, sg).tex);
                        set_sampler(p, "VS", 3);
                }
                bind_tex(5, kv_part(0, sg).tex);
                set_sampler(p, "VF", 5);
                uniform1f(uloc(p, "vmix0"), att_value_mix_[(size_t)layer * 2 + 0]);
                uniform1f(uloc(p, "vmix1"), att_value_mix_[(size_t)layer * 2 + 1]);
        } else {
                const int u_qkv = uloc(p, "QKV");
                const int u_rt = att_rope_none_ ? -1 : uloc(p, "RT");
                if (u_qkv != 0 || (!att_rope_none_ && u_rt != 1) || seg_split()) forget_state();
                bind_tex(u_qkv < 0 ? 0 : u_qkv, p2d_qkv_.tex);
                set_sampler(p, "QKV", u_qkv < 0 ? 0 : u_qkv);
                if (!att_rope_none_) {
                        bind_tex(u_rt < 0 ? 1 : u_rt, rope_parts_[sg]);
                        set_sampler(p, "RT", u_rt < 0 ? 1 : u_rt);
                }
                if (att_qk_norm_) {
                        const int u_kn = uloc(p, "KN");
                        bind_tex(u_kn < 0 ? 2 : u_kn, k_norm_tex_[layer]);
                        set_sampler(p, "KN", u_kn < 0 ? 2 : u_kn);
                }
                if (kv_.vstep) {
                        const int u_vs = uloc(p, "VS");
                        bind_tex(u_vs < 0 ? 3 : u_vs, vs_part(layer, sg).tex);
                        set_sampler(p, "VS", u_vs < 0 ? 3 : u_vs);
                }
        }
        uniform1f(uloc(p, "pos"), (float)off);
        uniform1f(uloc(p, "xh"), (float)H);
        setup_attrib(p);
        const int strip = std::min(kDrawCap, kv_.texels);
        for (int x0 = 0; x0 < kv_.texels; x0 += strip) {
                const int w = std::min(strip, kv_.texels - x0);
                viewport(x0, off, w, n);
                draw_tri();
        }
        att_finish();
}

void GPU::att_scores_2d(int layer, int pos0, int n, int H){
        const int sh = att_heads_ * H;
        const int sg = seg_of(pos0), off = seg_off(pos0);
        // One grid a slice, the batch's own and every slice before it.  A slice
        // before the batch is handed the batch's position *in that slice's own
        // frame* (`off + (sg-k)*SEG`), which is the serial path's global
        // position minus that slice's base: the scan's range end puts one pair
        // past a full slice, and whether its second half is added depends on
        // exactly how far the query is past that end, so the offset has to be
        // the real distance and not a "big enough" bound.
        auto pos_in = [&](int k) { return k == sg ? off : off + (sg - k) * att_seg_; };
        const int last = seg_split() ? sg : 0;
        if (!seg_split() &&
            (p2d_scores_.tex == 0 || p2d_scores_.w != att_seq_ / 2 || p2d_scores_.h != sh))
                p2d_scores_ = make_target(att_seq_ / 2, sh);
        for (int k = 0; k <= last; ++k) {
                const bool own = (k == sg);
                const int pos = pos_in(k);
                const int full_w = seg_split() ? (att_seg_ + 1) / 2 : att_seq_ / 2;
                const int sw = own ? std::min(full_w, (off + n + 1) / 2) : full_w;
                Target& dst = seg_split() ? p2d_score_part(k, H) : p2d_scores_;
                GLuint p;
                { AttnKeyScope ks(this); p = x_score_2d(H, false, seg_split() ? k : 0); }
                bind_fbo(dst.fbo);
                use_program(p);
                bind_tex(0, p2d_qrot_.tex);
                set_sampler(p, "Q", 0);
                bind_tex(1, kv_part(layer, k).tex);
                set_sampler(p, "KV", 1);
                uniform1f(uloc(p, "pos"), (float)pos);
                uniform1f(uloc(p, "invsqrt"), 1.0f / sqrtf((float)att_head_dim_));
                uniform1f(uloc(p, "qn"), (float)n);
                setup_attrib(p);
                const int strip = std::min(kDrawCap, sw);
                for (int x0 = 0; x0 < sw; x0 += strip) {
                        const int w = std::min(strip, sw - x0);
                        viewport(x0, 0, w, sh);
                        draw_tri();
                }
                att_finish();
        }
}

void GPU::att_stats_2d(int pos0, int n, int H){
        const int sg = seg_of(pos0), off = seg_off(pos0);
        if (!seg_split() &&
            (p2d_stats_.tex == 0 || p2d_stats_.w != att_heads_ || p2d_stats_.h != H))
                p2d_stats_ = make_target(att_heads_, H);
        if (!seg_split()) {
                GLuint p;
                { AttnKeyScope ks(this); p = x_stats_2d(H); }
                bind_fbo(p2d_stats_.fbo);
                viewport(0, 0, att_heads_, n);
                use_program(p);
                bind_tex(0, p2d_scores_.tex);
                set_sampler(p, "S", 0);
                uniform1f(uloc(p, "pos"), (float)pos0);
                setup_attrib(p);
                draw_tri();
                att_finish();
                return;
        }
        // The batch's position in each slice's own frame, the serial path's
        // global position minus that slice's base (see att_scores_2d).
        auto pos_in = [&](int k) { return k == sg ? off : off + (sg - k) * att_seg_; };
        // Two passes a slice, the serial fold's own shape: the first writes
        // (own max, sum on own max), the host fold takes the max of maxima, the
        // second re-sums every slice against it, and the fold that is left is a
        // plain add on one grid.
        if (p2d_stats_gmax_.tex == 0 || p2d_stats_gmax_.w != att_heads_ ||
            p2d_stats_gmax_.h != H)
                p2d_stats_gmax_ = make_target(att_heads_, H);
        if (p2d_stats_.tex == 0 || p2d_stats_.w != att_heads_ || p2d_stats_.h != H)
                p2d_stats_ = make_target(att_heads_, H);
        auto pass = [&](bool use_gmax) {
                for (int k = 0; k <= sg; ++k) {
                        Target& st = p2d_stats_part(k, H);
                        GLuint p;
                        { AttnKeyScope ks(this); p = x_stats_2d(H, k); }
                        bind_fbo(st.fbo);
                        viewport(0, 0, att_heads_, n);
                        use_program(p);
                        bind_tex(0, p2d_score_part(k, H).tex);
                        set_sampler(p, "S", 0);
                        uniform1f(uloc(p, "use_gmax"), use_gmax ? 1.0f : 0.0f);
                        if (use_gmax) {
                                bind_tex(1, p2d_stats_gmax_.tex);
                                set_sampler(p, "GM", 1);
                        }
                        uniform1f(uloc(p, "pos"), (float)pos_in(k));
                        setup_attrib(p);
                        draw_tri();
                }
                att_finish();
        };
        pass(false);
        att_stats_fold_2d(sg + 1, n, false);
        pass(true);
        att_stats_fold_2d(sg + 1, n, true);
}

void GPU::att_v_2d(int layer, int pos0, int n, int H){
        const int ow = x_texels(att_dim_, act_fmt_);
        const int sg = seg_of(pos0), off = seg_off(pos0);
        if (p2d_att_out_.tex == 0 || p2d_att_out_.w != ow || p2d_att_out_.h != H)
                p2d_att_out_ = make_target(ow, H);
        if (!seg_split()) {
                GLuint p;
                { AttnKeyScope ks(this); p = x_v_2d(H); }
                bind_fbo(p2d_att_out_.fbo);
                use_program(p);
                if (att_head_gate_) forget_state();
                bind_tex(0, p2d_scores_.tex);
                set_sampler(p, "S", 0);
                bind_tex(1, p2d_stats_.tex);
                set_sampler(p, "ST", 1);
                bind_tex(2, kv_part(layer, 0).tex);
                set_sampler(p, "KV", 2);
                if (kv_.vstep) {
                        bind_tex(3, vs_part(layer, 0).tex);
                        set_sampler(p, "VS", 3);
                }
                if (att_head_gate_) {
                        bind_tex(5, att_head_gate_fused_ ? p2d_qkv_raw_.tex : p2d_head_gate_.tex);
                        set_sampler(p, "HG", 5);
                        if (att_head_gate_fused_)
                                uniform1f(uloc(p, "hgs"), att_head_gate_scale_[layer]);
                }
                uniform1f(uloc(p, "pos"), (float)pos0);
                setup_attrib(p);
                const int strip = std::min(kDrawCap, ow);
                for (int x0 = 0; x0 < ow; x0 += strip) {
                        const int w = std::min(strip, ow - x0);
                        viewport(x0, 0, w, n);
                        draw_tri();
                }
                att_finish();
                return;
        }
        auto pos_in = [&](int k) { return k == sg ? off : off + (sg - k) * att_seg_; };
        // A slice can only produce a partial value row, and the packed fixed
        // point cannot be added by the blender, so each slice writes its own
        // plane of `n` rows and att_v_fold_2d() sums them in the format's own
        // X1/XST.
        for (int k = 0; k <= sg; ++k) {
                Target& dst = p2d_v_part(k, H);
                GLuint p;
                { AttnKeyScope ks(this); p = x_v_2d(H, k); }
                bind_fbo(dst.fbo);
                viewport(0, 0, ow, n);
                use_program(p);
                if (att_head_gate_) forget_state();
                bind_tex(0, p2d_score_part(k, H).tex);
                set_sampler(p, "S", 0);
                bind_tex(1, p2d_stats_.tex);
                set_sampler(p, "ST", 1);
                bind_tex(2, kv_part(layer, k).tex);
                set_sampler(p, "KV", 2);
                if (kv_.vstep) {
                        bind_tex(3, vs_part(layer, k).tex);
                        set_sampler(p, "VS", 3);
                }
                if (att_head_gate_) {
                        bind_tex(5, att_head_gate_fused_ ? p2d_qkv_raw_.tex : p2d_head_gate_.tex);
                        set_sampler(p, "HG", 5);
                        if (att_head_gate_fused_)
                                uniform1f(uloc(p, "hgs"), att_head_gate_scale_[layer]);
                }
                uniform1f(uloc(p, "pos"), (float)pos_in(k));
                setup_attrib(p);
                const int strip = std::min(kDrawCap, ow);
                for (int x0 = 0; x0 < ow; x0 += strip) {
                        const int w = std::min(strip, ow - x0);
                        viewport(x0, 0, w, n);
                        draw_tri();
                }
        }
        att_finish();
                for (int k = 0; k <= sg; ++k)
        att_v_fold_2d(sg + 1, n, H, ow);
}

// The 2D value fold: one draw a round, `n` rows a round, the same ping-pong the
// one-row fold uses when there are more slices than texture units.
void GPU::att_v_fold_2d(int used, int rows, int H, int w){
        const int units = std::min(8, max_texture_units());
        const int per_round = std::max(1, units - 1);
        if (used > per_round) {
                if (p2d_v_fold_tmp_.tex == 0 || p2d_v_fold_tmp_.w != w ||
                    p2d_v_fold_tmp_.h != H)
                        p2d_v_fold_tmp_ = make_target(w, H);
                if (p2d_v_fold_tmp2_.tex == 0 || p2d_v_fold_tmp2_.w != w ||
                    p2d_v_fold_tmp2_.h != H)
                        p2d_v_fold_tmp2_ = make_target(w, H);
        }
        int round = 0;
        for (int base = 0; base < used; base += per_round, ++round) {
                const int cnt = std::min(per_round, used - base);
                const bool add = round > 0;
                const bool last = (base + cnt >= used);
                GLuint fp;
                { AttnKeyScope ks(this); fp = x_v_fold(cnt, add, true); }
                Target& dst = last ? p2d_att_out_
                                   : ((round & 1) ? p2d_v_fold_tmp2_ : p2d_v_fold_tmp_);
                const Target& src = (round & 1) ? p2d_v_fold_tmp_ : p2d_v_fold_tmp2_;
                bind_fbo(dst.fbo);
                viewport(0, 0, w, rows);
                use_program(fp);
                forget_state();
                for (int k = 0; k < cnt; ++k) {
                        const std::string nm = "V" + std::to_string(k);
                        bind_tex(k, p2d_v_parts_[(size_t)(base + k)].tex);
                        set_sampler(fp, nm.c_str(), k);
                }
                if (add) {
                        bind_tex(cnt, src.tex);
                        set_sampler(fp, "ACC", cnt);
                }
                uniform1f(uloc(fp, "VW"), (float)w);
                uniform1f(uloc(fp, "HB"), (float)H);
                setup_attrib(fp);
                draw_tri();
                att_finish();
        }
}

// The 2D (max, sum) fold: the serial fold's arithmetic, but a plane of rows --
// one a query -- instead of one token's row.  One whole-plane read a slice, not
// one read a row: the read is the expensive part (a finish), and the plane is
// `heads x rows` texels.
void GPU::att_stats_fold_2d(int used, int rows, bool final){
        const int h = att_heads_;
        vector<float> mx((size_t)used * rows * h), sm(mx.size());
        for (int k = 0; k < used; ++k) {
                const vector<uint8_t> b = gpu_read_target_all(p2d_stats_parts_[(size_t)k]);
                for (int r = 0; r < rows; ++r) {
                        for (int i = 0; i < h; ++i) {
                                const size_t o = ((size_t)r * h + (size_t)i) * 4;
                                auto dec = [&](int comp) {
                                        const int v = (int)b[o + (size_t)comp * 2] * 256 +
                                                      b[o + (size_t)comp * 2 + 1];
                                        return (float)(v >= 32768 ? v - 65536 : v);
                                };
                                const size_t at = ((size_t)k * rows + (size_t)r) * h + (size_t)i;
                                mx[at] = dec(0) / att_score_scale_;
                                sm[at] = dec(1) / att_sum_scale_;
                        }
                }
        }
        auto enc = [&](int comp, vector<uint8_t>& out, size_t o, float v, float scale) {
                int q = (int)lrintf(v * scale);
                if (q < -32768) q = -32768;
                if (q > 32767) q = 32767;
                if (q < 0) q += 65536;
                out[o + (size_t)comp * 2] = (uint8_t)(q >> 8);
                out[o + (size_t)comp * 2 + 1] = (uint8_t)(q & 255);
        };
        if (!final) {
                // Pass 1: the global max per head per row, on the I24_1 layout
                // xformat defines (offset-binary int24 in .gba, zero top byte).
                vector<uint8_t> g((size_t)h * rows * 4, 0);
                for (int r = 0; r < rows; ++r) {
                        for (int i = 0; i < h; ++i) {
                                float m = -1e30f;
                                for (int k = 0; k < used; ++k)
                                        m = std::max(m, mx[((size_t)k * rows + (size_t)r) * h + (size_t)i]);
                                long q = lrintf(m * att_score_scale_);
                                q = std::max(-8388608L, std::min(8388607L, q)) + 8388608L;
                                const size_t o = ((size_t)r * h + (size_t)i) * 4;
                                g[o + 0] = 0;
                                g[o + 1] = (uint8_t)((q >> 16) & 0xFF);
                                g[o + 2] = (uint8_t)((q >> 8) & 0xFF);
                                g[o + 3] = (uint8_t)(q & 0xFF);
                        }
                }
                glBindTexture(GL_TEXTURE_2D, p2d_stats_gmax_.tex);
                glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, h, rows, GL_RGBA, GL_UNSIGNED_BYTE,
                                g.data());
                forget_state();
                return;
        }
        vector<uint8_t> out((size_t)h * rows * 4);
        for (int r = 0; r < rows; ++r) {
                for (int i = 0; i < h; ++i) {
                        float g = -1e30f;
                        for (int k = 0; k < used; ++k)
                                g = std::max(g, mx[((size_t)k * rows + (size_t)r) * h + (size_t)i]);
                        double sum = 0.0;
                        for (int k = 0; k < used; ++k) sum += (double)sm[((size_t)k * rows + (size_t)r) * h + (size_t)i];
                        const size_t o = ((size_t)r * h + (size_t)i) * 4;
                        enc(0, out, o, g, att_score_scale_);
                        enc(1, out, o, (float)sum, att_sum_scale_);
                }
        }
        glBindTexture(GL_TEXTURE_2D, p2d_stats_.tex);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, h, rows, GL_RGBA, GL_UNSIGNED_BYTE, out.data());
        forget_state();
}

GLuint GPU::attention_block_2d(const Mat& qkv, GLuint x, int layer, int pos0, int n, int H,
                               const Mat* head_gate){
        CpuScope cs(this, CPU_ATTN);
        const int sg = seg_of(pos0), off = seg_off(pos0);
        att_qkv_draw_2d(qkv, x, H, n);
        if (lora_active_ && (lora_has(layer, 0) || lora_has(layer, 1) || lora_has(layer, 2)))
                lora_apply_qkv_2d(layer, x, H, n);
        if (att_has_canon_) {
                const int raw_w = p2d_qkv_.w;
                const int qkv_rows = att_dim_ + 2 * att_kv_dim_;
                const int ow = att_qkv_pair_ ? (qkv_rows + 1) / 2 : qkv_rows;
                std::swap(p2d_qkv_, p2d_qkv_raw_);
                if (p2d_qkv_.tex == 0 || p2d_qkv_.w != ow || p2d_qkv_.h != H)
                        p2d_qkv_ = make_target(ow, H);
                const int cur = canon_cur_[layer];
                const int prev = (cur + 2) % 3;
                const int nxt = (cur + 1) % 3;
                uint64_t ck = key64(0x52c4a01100000002ull, (uint64_t)(uint32_t)qkv_rows);
                ck = key64(ck, (uint64_t)(uint32_t)raw_w);
                ck = key64(ck, (uint64_t)att_qkv_pair_);
                ck = key64(ck, (uint64_t)(uint32_t)proj_fmt_);
                GLuint pc = x_prog_cached(ck,
                    [&]{ return "att_canon_2d_" + to_string(qkv_rows) + "_" + to_string(raw_w) + "_" +
                                to_string((int)att_qkv_pair_) + "_" + x_format_name(proj_fmt_); },
                    [&]{ return att_canon_act_2d(qkv_rows, att_qkv_pair_, proj_fmt_, raw_w); });
                bind_fbo(p2d_qkv_.fbo);
                use_program(pc);
                bind_tex(0, canon_slot(layer, prev).tex); set_sampler(pc, "S0", 0);
                bind_tex(1, canon_slot(layer, cur).tex);  set_sampler(pc, "S1", 1);
                bind_tex(2, p2d_qkv_raw_.tex);            set_sampler(pc, "S2", 2);
                bind_tex(3, canon_w_tex_[layer]);         set_sampler(pc, "W", 3);
                uniform1f(uloc(pc, "xh"), (float)H);
                setup_attrib(pc);
                const int strip = std::min(kDrawCap, ow);
                for (int x0 = 0; x0 < ow; x0 += strip) {
                        const int w = std::min(strip, ow - x0);
                        viewport(x0, 0, w, n);
                        draw_tri();
                }
                att_finish();
                uint64_t rk = key64(0x52c4a01100000003ull, (uint64_t)(uint32_t)raw_w);
                GLuint prc = x_prog_cached(rk,
                    [&]{ return "copy_raw_row_" + to_string(raw_w); },
                    [&]{ return copy_raw_row_2d(raw_w); });
                const int rstrip = std::min(kDrawCap, raw_w);
                auto copy_row = [&](int row_idx, Target& dst) {
                        bind_fbo(dst.fbo);
                        use_program(prc);
                        bind_tex(0, p2d_qkv_raw_.tex);
                        set_sampler(prc, "A", 0);
                        uniform1f(uloc(prc, "yu"), ((float)row_idx + 0.5f) / (float)H);
                        setup_attrib(prc);
                        for (int x0 = 0; x0 < raw_w; x0 += rstrip) {
                                const int w = std::min(rstrip, raw_w - x0);
                                viewport(x0, 0, w, 1);
                                draw_tri();
                        }
                };
                if (n >= 2) copy_row(n - 2, canon_slot(layer, cur));
                copy_row(n - 1, canon_slot(layer, nxt));
                canon_cur_[layer] = (uint8_t)nxt;
                att_finish();
        }
        if (kv_.vstep) kv_vscale_2d(layer, pos0, n, H);
        kv_rope_write_2d(layer, pos0, n, H);

        static const bool qn_inline_env = !env_zero("ATTN_FUSE");
        const bool qn_inline = att_qk_norm_ && !att_rope_none_ && qn_inline_env;
        if (att_qk_norm_ && !qn_inline) {
                if (p2d_qscale_.tex == 0 || p2d_qscale_.w != att_heads_ || p2d_qscale_.h != H)
                        p2d_qscale_ = make_target(att_heads_, H);
                GLuint pqn;
                { AttnKeyScope ks(this); pqn = x_qnorm_2d(); }
                bind_fbo(p2d_qscale_.fbo);
                viewport(0, 0, att_heads_, n);
                use_program(pqn);
                bind_tex(0, p2d_qkv_.tex);
                set_sampler(pqn, "R", 0);
                uniform1f(uloc(pqn, "xh"), (float)H);
                setup_attrib(pqn);
                draw_tri();
                att_finish();
        }

        const int qrot_w = att_dim_ / 2;
        if (p2d_qrot_.tex == 0 || p2d_qrot_.w != qrot_w || p2d_qrot_.h != H)
                p2d_qrot_ = make_target(qrot_w, H);
        GLuint pq;
        { AttnKeyScope ks(this); pq = x_qrot_2d(sg); }
        bind_fbo(p2d_qrot_.fbo);
        use_program(pq);
        bind_tex(0, p2d_qkv_.tex);
        set_sampler(pq, "R", 0);
        if (!att_rope_none_) {
                bind_tex(1, rope_parts_[sg]);
                set_sampler(pq, "RT", 1);
        }
        if (att_qk_norm_) {
                bind_tex(2, q_norm_tex_[layer]);
                set_sampler(pq, "QN", 2);
                if (!qn_inline) {
                        bind_tex(3, p2d_qscale_.tex);
                        set_sampler(pq, "QS", 3);
                }
        }
        if (!att_rope_none_) uniform1f(uloc(pq, "pos"), (float)off);
        uniform1f(uloc(pq, "xh"), (float)H);
        setup_attrib(pq);
        const int qstrip = std::min(kDrawCap, qrot_w);
        for (int x0 = 0; x0 < qrot_w; x0 += qstrip) {
                const int w = std::min(qstrip, qrot_w - x0);
                viewport(x0, 0, w, n);
                draw_tri();
        }
        att_finish();

        att_scores_2d(layer, pos0, n, H);
        att_stats_2d(pos0, n, H);
        if (att_head_gate_ && !att_head_gate_fused_ && head_gate) {
                const int gw = x_texels(att_heads_, proj_fmt_);
                if (p2d_head_gate_.tex == 0 || p2d_head_gate_.w != gw || p2d_head_gate_.h != H)
                        p2d_head_gate_ = make_target(gw, H);
                matvec_to_2d(*head_gate, x, H, n, p2d_head_gate_);
                att_finish();
        }
        att_v_2d(layer, pos0, n, H);
        return p2d_att_out_.tex;
}
