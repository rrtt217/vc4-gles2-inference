#pragma once

#include "core/common.h"
#include "core/exec_plan.h"
#include <cstdint>
#include "core/deepembed.h"
#include "core/model.h"
#include "gpu/gpu.h"
#include <string>
#include <utility>
#include <vector>

class Session {
public:
    Session(Model& model, GPU& gpu);

    // Rebuild this session for the model the same object now holds.  Used by the
    // REPL's /model: the GPU context and its compiled programs stay, the scene
    // (textures, FBOs, scratch targets) is released by GPU::release_scene()
    // before this runs, so every target is recreated from the new dimensions.
    void reset();

    // A cache whose token prefix is not fully reused must not leave its conv
    // or RWKV recurrent history behind: the history is a running state, and
    // replaying the prompt from token 0 with a history from another token
    // stream is wrong.
    void zero_conv_state();
    void zero_rwkv_state();

    // system_fnv / tools_fnv are hashes of the inputs this cache was built from
    // (0 when the cache came from a prompt file).  They go into the sidecar so a
    // rebuild trigger compares hashes instead of re-rendering the header.
    bool save_prefix_cache(const string& path, const vector<int>& toks,
                           uint64_t system_fnv = 0, uint64_t tools_fnv = 0);

    bool load_prefix_cache(const string& path, vector<int>& toks);

    // exact_f32: keep the row off the q16 activation grid.  An RWKV container's
    // embedding peaks at 0.08, where the grid's 1/256 step is 5% of the row --
    // and the block's first op is a LayerNorm, which divides by the row's
    // deviation and amplifies exactly that.  The transformer CPU path has the
    // same trap behind ACT_F32; the fused path never sees it because its
    // texture is q16 by construction.
    vector<float> embedding(int token, bool exact_f32 = false);

    vector<float> forward(int token, int pos);

    GLuint forward_gpu_hidden(int token, int pos, bool want_logits);

    vector<float> step(int token, int pos, bool want_logits);

    // ---- v5 (encoder-decoder) -------------------------------------------
    // The encoder runs layer-outer over all source positions (the same order
    // the prefill group loop uses), then the decoder walks one position at a
    // time against it.  `encdec_encode` leaves the source's output in `cd_enc_`
    // and each decoder layer's cross K/V in `cd_k_`/`cd_v_`, on the host,
    // because the cross-attention here reads them there (see the note in the
    // implementation: the cross kernel is the next step, and this is the
    // bring-up that proves the rest of the block).
    void encdec_encode(const vector<int>& src);
    // One decoder position: `token` at `pos`, logits including the container's
    // head bias.  Requires `encdec_encode` to have run.
    vector<float> encdec_step(int token, int pos);
    int encdec_src_len() const { return cd_n_; }
    vector<float> cd_enc_;                  // n * dim, the encoder's output
    vector<vector<float>> cd_k_, cd_v_;     // [decoder layer][n * dim]
    int cd_n_ = 0;

    // Greedy fast path: run one position and return the winning token id
    // without reading the vocabulary back.  When the GPU reduction is not
    // available (CPU path, unpacked logits, GPU_ARGMAX=0) it falls back to
    // step() + argmax_token, so the answer is the same either way.  Returns
    // -1 when g_stop interrupted the forward pass.  The caller must still
    // apply its own eligibility rules (penalties, marker masks, LOGITS_OUT,
    // logprobs) -- this only guarantees the argmax itself is unchanged.
    int step_greedy(int token, int pos);
    bool greedy_fast_ok() const;

    // P1 (task-13): RWKV-7 chunked prefill.  A prompt is run one *layer* pass at
    // a time over a batch of tokens: the projections (r/k/v, the four low-rank
    // pairs, W_o, the channel-mix key and value) are drawn once per weight for
    // the whole batch, while the elementwise chain and the WKV7 recurrence stay
    // per token and in token order, which is what makes the state this leaves
    // behind identical to the serial loop's.  Off by default (RWKV_PREFILL=1);
    // RWKV_PREFILL_N sets the batch size, so the two paths A/B in one binary.
    bool prefill_batch_ok() const;
    vector<float> prefill_batch(const vector<int>& toks, bool want_logits);
    int prefill_batch_size() const;
    // The prefill loop that produced the recurrent state this session holds:
    // bit 0 = the fused GPU loop (clear = the CPU loop), bit 1 = the batched
    // prefill.  The loops do not agree bit for bit -- the fused loop runs the
    // elementwise chain as GLSL and the batched prefill in host f32
    // (docs/rwkv7.md known gap 2), and even on the CPU loop the two use
    // different matvec kernels -- so a state snapshot is only valid for the
    // loop that made it.  The prefix cache writes this into the file and
    // refuses a load that does not match the loop the next prompt will run.
    int rwkv_state_flavour() const;
    // 0 = the batched kernel has not been checked on this machine yet, 1 = it
    // reproduces the serial matvec bit for bit, -1 = it does not, so every later
    // prompt takes the serial path.  One real matvec, once per session: a driver
    // whose batched draws or 2^k fold this path got wrong must not answer, and
    // "default off" is not a guard for someone who turns it on.
    int rwkv_batch_state_ = 0;
    // The flavour read out of a loaded snapshot, until the next prefill moves
    // the state on.  Without it a PREFIX_CACHE_RESAVE straight after a load
    // would stamp the file with this session's flavour instead of its own.
    int rwkv_loaded_flavour_ = -1;

    // Grouped prefill entry backed by Tier 2 2D height-batched prefill
    // (PREFILL_2D=2|4|8, docs/prefill-batching.md), falling back to serial
    // step() when ineligible.
    bool group_ok() const;
    int group_size() const;
    vector<float> step_group(const vector<int>& toks, int pos0, bool want_logits);

    // Tier 2 full-layer 2D height-batched prefill (PREFILL_2D=2|4|8).
    int prefill_2d_size() const;
    bool prefill_2d_ok() const;
    bool precompile_wanted() const;
    void precompile_programs(bool need_decode);
    vector<float> step_2d(const vector<int>& toks, int pos0, bool want_logits);
    // Long context: the runs one 2D prefill group splits into, one a KV/VS
    // slice (a 2D batch writes exactly one).  Each entry is (offset, length)
    // inside the group; a single-slice session gets one run covering it.
    vector<std::pair<int, int>> p2d_runs(int pos0, int n) const;
    int step_group_greedy(const vector<int>& toks, int pos0);

    CandidateResult step_candidates(int token, int pos, int topk, float temp, float top_p);

private:
    Model& m_;
    GPU& gpu_;
    bool gpu_attn_ = false;
    bool gpu_layer_ = false;
    vector<vector<float>> kv_cache_k_, kv_cache_v_;
    // The conv block's gated history: (k-1) rows of `dim` per conv layer, the
    // oldest first.  Decode reads it and then shifts in the new row.
    vector<vector<float>> conv_state_;
    vector<float> rope_cos_, rope_sin_;
    ExecPlan exec_plan_;

    // ---- RWKV-7 (docs/rwkv7.md) ----------------------------
    // An RWKV layer has no KV cache: its whole history is one head_size x
    // head_size recurrence per head plus the two token-shift vectors, which is
    // why the state is a fixed-size block rather than [seq x dim].  0.1B:
    // 12 * 12 * 64 * 64 floats = 2.36 MB.  f32 on purpose -- the plan's S-1
    // measures the q16 grid on this state at +0.1543 nats/token and greedy
    // 6/8, so it is the one tensor P2 must not quantise.
    struct RwkvState {
        vector<float> wkv;        // [layers][heads][head_size][head_size]
        vector<float> shift_att;  // [layers][dim]: previous token's att_norm out
        vector<float> shift_ffn;  // [layers][dim]: previous token's ffn_norm out
        vector<float> v_first;    // [dim]: layer 0's value, mixed in from layer 1
        bool have_v_first = false;
    };
    RwkvState rwkv_state_;
    // The DeepEmbed per-token table (metadata key 24).  Opened in the
    // constructor for a container that declares one; empty otherwise, and the
    // channel mix asks `rwkv_de_` before it reaches for it.
    DeepEmbedStore de_store_;
    // "This run modulates the channel mix": the container declares key 24 and
    // `RWKV_DE=0` did not switch the table off.  One flag for all three paths
    // (CPU serial, batched prefill, fused GPU), because the ablation has to
    // reach the fused loop too -- it reads the table inside GPU::rwkv_block,
    // and a switch only the CPU loop honoured measured the table twice (the
    // board read 7.3369 with and without it, 2026-12-13).
    bool rwkv_de_ = false;

    // One token through the block, returning the residual stream after the last
    // layer.  The four big matvecs and the logits matvec go through the GPU;
    // every elementwise op and the WKV recurrence run here in f32 (P2 is the
    // correctness path -- P6 is the fused/GPU one).
    vector<float> forward_rwkv(int token);
    // P1 (task-13): the same block for N tokens, projection-batched.  Returns
    // the residual stream after the last layer for every token, in the order the
    // tokens were given (the k-grouping inside GPU::matvec_batch_group is
    // internal and is undone before it returns).
    vector<vector<float>> forward_rwkv_batch(const vector<int>& toks);
    // P6: the fused GPU layer loop (RWKV_GPU=1).  Elementwise ops and the WKV7
    // recurrence run on textures; only the final residual crosses back per token.
    vector<float> forward_gpu_rwkv(int token);
    bool rwkv_gpu_ = false;
    bool rwkv_wkv_cpu_ = false;   // RWKV_WKV_CPU=1: hybrid (GPU elementwise + CPU f32 WKV)
    // Lazy host <-> GPU state coherence when RWKV_PREFILL=1 and RWKV_GPU=1 are
    // both active: multi-chunk prefills stay on the host with zero mid-prefill
    // uploads, syncing once into the GPU before the first fused decode token
    // and back to the host only before a later turn's batched prefill.
    bool rwkv_gpu_dirty_ = false;
    bool rwkv_cpu_dirty_ = false;
    // The output LayerNorm, the metadata key 17 head-input scale and the logits
    // matvec: one place, so step() and step_candidates() cannot disagree.
    vector<float> rwkv_head_input(const vector<float>& x);
    vector<float> step_rwkv(int token, bool want_logits);
    GLuint step_2d_final_xf(const vector<int>& toks, int pos0, bool want_final);
    // The MoE FFN of one 2D batch: route, bucket the batch by expert, run each
    // expert's FFN on its own rows, permute the residual back (PREFILL_2D).
    void ffn_moe_2d(int l, GLuint xbf, Target* cur, int H, int n);
    // A matvec through the GPU, with the input normalised by a power of two so
    // it cannot cross the q16 rail (the token-shift lerps reach 225).  The
    // compensating factor goes into the matrix's read-back scale, *not* into
    // the result -- GPU::matvec_s does it the other way round, which multiplies
    // the output before the kernel's own clamp and would break this block's
    // 90-magnitude outputs.  See the comment on the definition.
    vector<float> rwkv_mv(const Mat& m, const vector<float>& x);
    // The same matvec, for a group: one read-back for all of them.  Each keeps
    // its own 2^k input scaling, its own draw and its own uniforms, so the
    // numbers are rwkv_mv's; only the host sync is shared (P7, A2/A3).
    // `slot0` picks a disjoint staging-texture range per call site (three
    // groups per layer, each with its own input lengths).
    vector<vector<float>> rwkv_mv_group(const vector<const Mat*>& ms,
                                        const vector<const vector<float>*>& xs, int slot0);
    vector<vector<float>> rwkv_mv_group_impl(const vector<const Mat*>& ms,
                                             const vector<const vector<float>*>& xs,
                                             int slot0, int mode);
    // LayerNorm with weight and bias, f32 statistics (O1): the mean and the
    // biased variance over the whole row, eps from key 16.
    static vector<float> rwkv_layernorm(const vector<float>& x, const float* wb, float eps);
    // The DeepEmbed modulation of one layer's channel-mix hidden, in place:
    //   ss  = (xn2 @ s1) @ semb[token, layer]      [rank]
    //   mod = ss @ s2 + s0                         [hidden]
    //   h  *= mod
    // `h` is the relu^2 hidden of `offset` onwards (the chunked key on VC4
    // hands it over in two halves), `xn2` the LayerNorm output the projection
    // reads -- not the token-shifted row the key matvec uses.
    void rwkv_de_modulate(int token, int layer, const vector<float>& xn2,
                          vector<float>& h, int offset);

    vector<float> rms_norm(const vector<float>& x, const float* w);
    // A/B probe: the GPU rmsnorm (fixed-point partial sums) instead of the
    // CPU f32 mean, so the only changed variable is the norm's statistics.
    vector<float> rms_gpu(const vector<float>& x, int layer, bool ffn);
    vector<float> rms_final_gpu(const vector<float>& x);
    // A/B probe: read a residual-layout target back as floats.
    vector<float> read_hidden(const Target& t);

    vector<float> head_rms_norm(const vector<float>& v, int n_heads, const float* w);

    vector<float> rope(const vector<float>& v, int n_heads, int pos);

    vector<float> attention(const vector<float>& q, int layer, int pos);

    vector<float> add_q16(const vector<float>& a, const vector<float>& b);

    vector<float> swiglu(const vector<float>& h, int n);

    vector<float> swiglu(const vector<float>& h);
    // The BiCrossGate FFN (metadata key 23), CPU.  The oracle for the fused
    // path, not a fast path: CPU_FFN=1 has to be able to say whether the three
    // new kernels agree.
    vector<float> bicross_ffn(const vector<float>& x, int l);
    bool bicross_fuse_ok(const Mat& up) const;
    GLuint run_bicross_gpu(const Mat& up, int l, GLuint x, bool fused, bool dump);
    GLuint run_bicross_gpu_2d(const Mat& up, int l, GLuint x, int H, int n, bool fused);
    // The FFN's hidden stream on the fused path, for all three block shapes
    // (SwiGLU pair, fused W13, BiCrossGate).  Empty Mats mean "this model does
    // not use that form"; a BiCross model has no w3 at all.
    GLuint ffn_hidden(const Mat& w1, const Mat& w3, const Mat& w13,
                      int width, int l, GLuint x, int hs);
};
