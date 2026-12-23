#pragma once

// All GLSL source construction lives here.  The GPU object only caches and
// binds programs; shader text is not mixed with GL state changes.
#include "core/xformat.h"

#include <string>

// Default fragment-shader precisions required by GLSL ES 1.00/3.00: without
// explicit `highp int` and `highp sampler2D`, drivers that lower mediump/lowp
// to 16-bit (e.g. Mesa llvmpipe) round fragment coordinates >= 1024 in FP16
// and narrow UNORM8 texture fetches to FP16 before unpacking.
inline std::string frag_prec() {
    return "precision highp float;\nprecision highp int;\nprecision highp sampler2D;\n";
}

// The attention block's grids, in one place: `AttnConfig`'s field defaults and
// the environment defaults in gpu_attn.cpp have to agree, and a bare 1024 in a
// gpu*.cpp is what check_draw_cap.sh refuses (kDrawCap has the same value and
// the two are unrelated -- that is exactly the confusion the check prevents).
constexpr float kAttnScoreScale = 1024.0f;   // score grid +-32, step 1/1024
constexpr float kAttnSumScale = 32.0f;       // (max,sum) texel, sum step 1/32
constexpr float kAttnSumLogScale = 2048.0f;  // sum stored as log2(sum)*this

// The post-norm block's LayerNorm weight and bias rows: one q16 pair a texel.
// The producer (upload_v5_rows) and the reader (ln_apply_q16) share this one
// name -- it is a layout, not an axis, because both numbers are O(1) after a
// normalisation (the widest measured is 5.4).  Decoding it with another
// stream's format (the residual's, as this used to) is right only by accident.
// The statistics are *not* in this layout: they are (mean, 1/sd) f32, see
// ln_stats_reduce -- the mean and the inverse std have reciprocal scales, and
// one fixed grid cannot serve both.
constexpr XFormat kLnPairFmt = XFormat::I16_2;

// The XFormat the rms partial sums are stored in: S24_1 (default) or F32.  One
// accessor so the host dump decodes with the shader's format.
//
// Two inputs, in this order: the container's metadata key 19, then the
// `RMS_STORE` switch.  The container comes first because a model that saturates
// the 24-bit store must not depend on the operator remembering a variable --
// SmolLM2 answered *empty* until `RMS_STORE=f32` was set by hand, and that is a
// property of the checkpoint, not of a run.  The switch stays as the override
// and as the A/B, exactly like `RES` overrides key 12.
//
// `set_rms_store_f32` must be called before the first program that writes a
// partial sum is built; the choice is baked into the emitted text (the S_ST /
// S_LD aliases), so it is not a uniform and cannot change under a live program.
void set_rms_store_f32(bool on);
bool rms_store_f32_from_container();
XFormat rms_store_format();
// The S_ST/S_LD aliases for the rms partial-sum plane: a consumer that folds the
// normalisation into its own kernel reads the same 32 partials (shaders_block.cpp).
std::string rms_store_alias_glsl();

// The KV cache's layout, built once from the `KV` value.  A codec is an
// encoding *and* the number of values a texel holds: i24 and f32 one, q16 and
// bf16 two, q8 four.  `vpt` is the constant every writer and reader needs --
// the cross-KV writer assumed two and lost half of every i24 row because no
// name carried it.  `texels` is the [K | V] row width, `scale` the grid the
// fixed codec uses, and `vstep` the 8-bit per-head V grid.
enum class KvCodec : uint8_t { Fixed = 0, Bf16 = 1, F32 = 2 };

struct KvLayout {
    KvCodec codec = KvCodec::Fixed;
    int bits = 0;      // 0 = i24/f32, 16 = q16/bf16, 8 = q8
    int vpt = 1;       // values a texel
    int texels = 0;    // [K | V] row width
    float scale = 16384.0f;
    bool vstep = false;
};

struct AttnConfig {
    int dim = 0;
    int kv_dim = 0;
    int heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int seq = 0;
    bool rope_half = false;
    int rope_dim = 0;       // 0 or head_dim = full RoPE; else partial RoPE on [0..rope_dim)
    float qk_eps = 1e-6f;   // QK-Norm epsilon (default literal 0.000001)
    bool value_mix = false; // Haidass value residual mix against layer-0 KV plane
    bool head_gate = false; // Haidass per-head sigmoid attention gate
    bool head_gate_fused = false; // head_gate rows appended to raw qkv target
    bool qk_norm = false;
    bool qkv_pair = false;  // qkv matvec writes two q16 rows per texel
    // QKV_R3: the qkv matvec writes three q16 rows a fragment -- rows 3t and
    // 3t+1 in the colour texel and 3t+2 in the fragment's depth store, which
    // the reader samples through a second sampler (QKVD, RD).  The plane is
    // (dim + 2*kv_dim + 2)/3 texels wide.  Only the shapes init_attention
    // admits set it, so every other program's text is the shipped one
    // (gate/shader_hashes.sh).
    bool qkv_triple = false;
    // Every key is visible: a bidirectional pass (the encoder) or a
    // cross-attention.  Emitting nothing when it is true is what keeps every
    // decoder-only program's text byte-identical (gate/shader_hashes.sh).
    bool causal = true;
    // No rotation at all (v5): the block's positions are a table added to the
    // embedding, so the K write and the Q stage must not rotate either.
    bool rope_none = false;
    // v5: the score pass reads Q straight out of the qkv projection target.
    // With rope_none and no qk-norm the qrot pass is a q16 -> q16 copy, so the
    // draw buys nothing; `q_width` is that target's texel width (the Q part is
    // its first dim/2 texels, whatever the K/V half makes the texture wider).
    bool q_from_qkv = false;
    int q_width = 0;
    // The Q texture's height when it is the projection plane (att_seq_), which
    // is not QB: the score batch's rows are a block of QB queries, but the Q
    // plane holds att_seq_ positions.
    int q_rows = 0;
    // v5 encoder: the stats pass covers every query in one draw (grid
    // heads x n, the row from gl_FragCoord.y) and writes into a heads x att_seq_
    // plane; the V pass then reads row qrow0 of that plane.  The scan and the
    // arithmetic are the serial row kernel's.
    bool stats_batched = false;
    int stats_rows = 0;
    // v5 encoder: the V pass covers every query in one draw (grid ow x n), the
    // row from gl_FragCoord.y; the result is one context plane the wo add reads
    // by row.  The arithmetic is the per-query kernel's.
    bool v_batch = false;
    // v5 encoder front: the KV write reads row y of a projection plane (one
    // row a source position) and writes row y of the cache, grid
    // kv_texels x n.  The QKV row is gl_FragCoord.y instead of 0.5.
    bool qkv_batch = false;
    // The KV cache's layout, built once from `KV` in init_attention.  The
    // per-head V grid is part of it: 8-bit KV only, derived from the head max,
    // with K on the global KVSCALE grid (qk-normed, so already unit RMS).
    KvLayout kv;
    // The projection store's format (`PROJ`): the qkv target when it is not
    // the pair layout, and the cross K/V projection the cross-kv kernel reads.
    XFormat proj = XFormat::I24_1;
    // ATT_EXP=poly: use the portable exp (x_exp) instead of the driver's.
    // VC4's exp/exp2 are the same fixed-point sequence at 4.6e-05 worst
    // relative error against Xe's 2.2e-06; the polynomial is 1.5e-06 on
    // both (probes/sumorder_probe).  Off by default: the pins and the
    // shader digests belong to the driver's exp.
    bool exp_poly = false;
    // The score and (max,sum) grids.  q16 with these scales: the score texel
    // holds round(score*score_scale), so the representable score range is
    // +-32768/score_scale (1024 -> +-32, 256 -> +-128) and the step is
    // 1/score_scale.  The stats max rides the same grid, the sum its own
    // (32 -> step 1/32).  Default 1024 is what every model before 2026-11-17
    // was measured on; ATT_SCALE overrides for a model whose scores exceed it.
    float score_scale = kAttnScoreScale;
    float sum_scale = kAttnSumScale;
    // The sum's domain.  `sum_log` stores log2(sum)*sum_log_scale in the same
    // q16 slot: 1/2048 per octave is 0.03% relative for any sum, where the
    // linear grid on `sum_scale` is 2% at sum ~ 1.5.  Default is the linear
    // grid, because the more accurate one is not the better model: MiniMind3
    // q8 PPL 270.3170 (linear) against 274.4160 (log2) at SEQ=768, and q4
    // 326.1483 against 323.8378 -- the two containers disagree in sign, so the
    // sum's rounding is not a quality lever here, it is a redistribution of a
    // sub-0.1% per-head gain.  ATT_SUM=log2 selects it.
    bool sum_log = false;
    float sum_log_scale = kAttnSumLogScale;
    // Batched-query attention (shared by PREFILL_2D and the v5 encoder).
    // 1 = the serial kernels, text unchanged.  N > 1: the score grid is
    // seq/2 x (heads*N), one query row per head-major block (row = h*N + b),
    // and `pos` carries the group's first position.  When v5 reads row by row
    // (ATT_V_ROW / STATS_SERIAL), stats/v address scores via row = h*N + qrow0
    // (qrow0 = b uniform); when stats_batched/v_batch/p2d is set, gl_FragCoord.y
    // supplies the batch row directly.
    int qbatch = 1;
    // Long context: the sequence is split into `nseg` textures of at most
    // `seg` positions each (docs/long-context.md).  `nseg == 1` is the shipped
    // layout and every builder emits its text unchanged -- the segment
    // arithmetic below is all guarded on `nseg > 1`, because a state document's
    // claim ("NSEG=1 is the old layout") has to be true of the emitted GLSL and
    // not only of the results.  With `nseg > 1` a texture holds `nseg * seg`
    // positions laid out k-major: position t lives in texture `t / seg` at
    // x = `(t % seg) * stride`, where `stride` is the KV vector's texel count
    // in the KV passes and 1 in the score passes (whose own x is the position
    // pair).  The segment is a compile-time constant, so the sampler is chosen
    // by a chain of `if (s == k)` and no array indexing is needed (ESSL 1.00
    // has no indexed sampler).
    // Each segment gets its own program (`segk`), so a kernel binds exactly one
    // sampler per plane and scans only its own slice of the sequence -- no
    // sampler chain (ESSL 1.00 cannot index one, and VC4 has eight units).
    int nseg = 1;
    int seg = 0;
    int segk = 0;
    // The value kernel adds into its destination instead of overwriting it (a
    // segmented session accumulates one slice at a time).
    bool accumulate = false;
    // Tier 2 2D height-batched prefill (`PREFILL_2D`): multiple query positions
    // (0..n-1) run in parallel across gl_FragCoord.y with causal offset pos + y.
    // False leaves every existing shader text byte-identical.
    bool p2d = false;
};

// The GLSL that turns `t` (a sequence position, or a pair index for the score
// grid) into a fetch: the sampler for texture number `t / seg`, and the
// normalized coordinate along the sequence axis inside that texture.
// `nseg == 1` returns the caller's own two strings, so a builder that uses this
// emits byte-identical GLSL in the shipped layout.
struct SegRef {
    std::string sampler;   // the sampler expression to fetch from
    std::string y;         // the normalized coordinate along the sequence axis
};
// `single` is the builder's own normalized-x text for the shipped layout; it is
// returned unchanged when nseg == 1, which is what keeps the emitted GLSL
// byte-identical (gate/shader_hashes.sh).
SegRef seg_ref(const AttnConfig& c, const std::string& base, const std::string& t,
               const std::string& single_tex, const std::string& single_y,
               const std::string& div = "SEG");
// The rope table's y: `ropeY` in the shipped layout (the builders' own text),
// the segmented expression otherwise.  One helper because nine fetches in three
// kernels read it and they must agree.
std::string seg_rope_y(const AttnConfig& c);
// The sampler for a one-texel-a-position plane (the rope table, the V step plane).
std::string seg_seq_tex(const AttnConfig& c, const std::string& base);
// `uniform sampler2D a, b;` for the segment chain (nseg == 1: `a`).
std::string seg_uniforms(const AttnConfig& c, const std::string& base);

std::string att_defs(const AttnConfig& c);
// A projection's row into one half of a KV row (cross-attention, v5).
std::string att_cross_kv(const AttnConfig& c, bool v_half, XFormat xf, bool bias);
std::string att_cross_kv_batch(const AttnConfig& c, bool v_half, XFormat xf, bool bias);
std::string att_helpers(const AttnConfig& c);

// The 2-bit ternary body (dtype 7, --quant t3).  ESSL 3.00: the text carries a
// `//T3` marker that link_program() keys on, exactly like the q4 nibble split's
// "&15".  Sixteen weights a texel, four a byte, bit 0 magnitude and bit 1 sign.
std::string matvec_t3(int rows, int cols, XFormat xf, XFormat of, bool wrow, int t3_th, int t3_tiles);
std::string matvec_t3_add(int rows, int cols, XFormat xf, XFormat rf, XFormat of,
                          bool wrow, int t3_th, int t3_tiles);
// q8 FFN gate+up pair.
std::string matvec_q8_pair(int rows, int cols, XFormat xf, bool wrow = false);
// Signed 6-bit head: a 4-bit low plane and a 2-bit high plane in two textures
// (one sampler cannot be fetched twice in a fragment on VC4), one 24-bit value
// per fragment, per-row scale plane when `wrow`.
std::string matvec_q6(int rows, int cols, XFormat xf, XFormat of, bool wrow);
// Q4_FMT=rgba4's single-row residual add (reached with RES=unpacked).  The
// other 4x4 builders are the generator's now.
std::string matvec_i4_add_4x4(int rows, int cols, XFormat xf, XFormat rf, XFormat of);

// `hs` is the container's per-layer FFN-hidden scale exponent (metadata key
// 15): the hidden is written as value * 2^-hs so it fits the q16 activation
// rail, and w2's read-back multiplies by 2^hs.  hs = 0 emits exactly the text
// the builder produced before the key existed, so every existing container's
// programs are byte-identical.
std::string swiglu_pair(int hidden, XFormat out, int hs = 0);
std::string swiglu_2row(int hidden, XFormat out, int hs = 0, XFormat proj = XFormat::I24_1);
// the FFN gate when the weights are 2-bit: `A` is two rows of q16 pairs
std::string swiglu_pair2row(int hidden, XFormat out, int hs = 0);
// 2D batched version: gate pairs in `A` and up pairs in `B`, row-addressed by gl_FragCoord.y.
std::string swiglu_pair2row_2d(int hidden, XFormat out, int hs = 0);
// EXP=drv|poly: one switch for every exponential the shaders emit (the SiLU in
// the FFN kernels, the sigmoid in the RWKV gate kernels, and the attention
// weights).  See shaders_common.cpp for the evidence.
bool exp_poly_enabled();
std::string exp_poly_source();

std::string swiglu(int hidden, bool fused, XFormat out, int hs = 0, XFormat proj = XFormat::I24_1);
// LFM2 conv block: elementwise gate, 3-tap depthwise convolution, and a copy
// (the state shift).  All three work in raw q16 units on I16_2 textures.
// One elementwise multiply of two conv-block activations.  A and B each
// carry their own source layout: two matvec outputs are 24-bit, the
// convolution result is q16, and the decoder follows the operand.
std::string mul_act(int dim, XFormat xf, XFormat af, XFormat bf);
std::string conv3_act(int dim, XFormat xf);
std::string copy_act(int dim, XFormat xf);
std::string att_canon_act(int qkv_rows, bool qkv_pair, XFormat proj_fmt, int src_tw = 0);
std::string att_canon_act_2d(int qkv_rows, bool qkv_pair, XFormat proj_fmt, int src_tw = 0);
std::string copy_raw_row_2d(int tex_w);
std::string res_add_delta(int dim, XFormat res_fmt, bool batched_y = false, bool r_h2 = false);
// The same three passes over a `W x B` height-batched target (PREFILL_2D): the
// fragment's row is one position of the batch, so the gate and the second gate
// read row `ay` of both operands, the convolution shifts along the batch axis
// (rows b-1/b-2, falling back to the two state rows at the bottom), and the
// state copy extracts one row of the batch into a one-row state slot.
std::string mul_act_2d(int dim, XFormat xf, XFormat af, XFormat bf);
std::string conv3_act_2d(int dim, XFormat xf);
std::string copy_row_2d(int dim, XFormat xf);
// The batch-row permutation a MoE 2D prefill needs to group a batch's rows by
// the router's expert (`u_p<y>` = the source row of destination row y).  Raw
// texels, so it is format agnostic; `tw` is the target's texel width and `H` the
// batch height the chain is emitted for.
std::string perm_row_2d(int tw, int H);

std::string rms_stats_split(int dim, XFormat residual, bool r_h2 = false);
std::string rms_stats_reduce();
std::string rms_norm(int dim, XFormat residual, XFormat out, bool fused_reduce,
                     bool use_eps_uniform, bool r_h2 = false);
std::string rms_stats_split_2d(int dim, XFormat residual);
std::string rms_stats_reduce_2d();
std::string rms_norm_2d(int dim, XFormat residual, XFormat out, bool fused_reduce,
                        bool use_eps_uniform);

std::string att_kv_rope(const AttnConfig& c);
std::string att_vscale(const AttnConfig& c);
std::string att_qnorm_scale(const AttnConfig& c);
std::string att_qrot(const AttnConfig& c);
std::string att_score(const AttnConfig& c);
std::string att_stats(const AttnConfig& c);
std::string att_prob(const AttnConfig& c);
std::string att_v(const AttnConfig& c, XFormat out);
// The multi-segment value fold: sum `nseg` slices of the same target layout
// into one row, in the format's own arithmetic.
std::string att_v_fold_shader(const AttnConfig& c, XFormat out, int nseg,
                              bool accumulate = false);

std::string top2_fast(int rows, int chunk, XFormat proj = XFormat::I24_1);
std::string top2(int rows, int chunk, XFormat proj = XFormat::I24_1);
std::string top2_fast_packed(int rows, int chunk);
std::string top2_packed(int rows, int chunk);
// Greedy argmax over the packed logits target: stage 1 reuses top2_fast_packed;
// these reduce the chunk winners to one winner per tile in two 16-bound
// loops (the VC4-proven length).  Byte-identical to read-back + max_element.
std::string top1_group(int n);
std::string top1_final(int groups);

// ---- RWKV-7 (Goose) GPU layer loop (docs/rwkv7.md) -----------
// The elementwise ops, residual stream, constant vectors, token-shift states,
// and WKV7 recurrence all travel as bit-cast f32 (XFormat::F32, ESSL 3.00),
// matching the host f32 reference with no fixed-point grid or rail clamp.
// Only the logits head (rwkv_q8_pair_h2) keeps 2-rows-per-texel q16 pair
// outputs (x_st2) so VC4's single color attachment halves draws and read-back
// bandwidth; batched prefill (rwkv_q8_batch_h2) uses H=2 interleaved x_f32enc.

std::string rwkv_ln_stats(int dim, XFormat rf, bool x_h2 = false);
std::string rwkv_ln_norm(int dim, XFormat rf, bool x_h2 = false);

std::string rwkv_res_add(int dim);
// H=2 interleaved matvec ((rows/2) x 2, row = 2*x + y) so VC4 2x2 quads run at
// 100% lane occupancy instead of 50% on H=1 strips, with optional fused post-op
// (act: 0=none, 1=sqrelu, 2=tanh, 3=sigmoid, 4=sqrelu*mod, 5=bias) and companion H=2 ops.
std::string rwkv_q8_h2(int rows, int cols, bool wrow, bool x_h2, int act);
std::string rwkv_q4_h2(int rows, int cols, bool fmt4, bool x_h2, int act);
std::string rwkv_de_ss(int rank, int layers);
std::string rwkv_q8_pair_h2(int rows, int cols, bool wrow);
std::string rwkv_q4_pair_h2(int rows, int cols, bool fmt4);
std::string rwkv_q8_batch_h2(int rows, int cols, bool wrow);
std::string rwkv_h2_to_h1(int dim);
std::string rwkv_lerp6(int dim);
std::string rwkv_decay_h2(int dim);
std::string rwkv_vres_h2(int dim, bool v_h2 = false);
std::string rwkv_sigmoid_h2(int dim, bool has_bias, int oscale);
std::string rwkv_rk_add_gate_h2(int dim, int hs, bool v_h2 = false);
std::string rwkv_res_add_h2(int dim);
std::string rwkv_res_add2_h2(int dim);

std::string rwkv_gn_stats(int dim, int hs);
std::string rwkv_gn_norm(int dim, int hs);
std::string rwkv_lerp(int dim, int which, int nrows);
std::string rwkv_l2_stats(int dim, int hs, bool k_h2 = false);
std::string rwkv_l2_norm(int dim, int hs, bool k_h2 = false);
std::string rwkv_keydelta(int dim, bool k_h2 = false, bool a_h2 = false);
std::string rwkv_tanh(int dim);
std::string rwkv_sigmoid(int dim, bool has_bias, int oscale);
std::string rwkv_decay(int dim);
std::string rwkv_vres(int dim);
std::string rwkv_mul(int dim, int adiv);
std::string rwkv_rk_reduce(int dim, int hs, bool r_h2 = false);
std::string rwkv_rk_add(int dim, int hs, bool v_h2 = false);
std::string rwkv_rk_add_gate(int dim, int hs);
// WKV7 recurrence: three native-ESSL-3.00 passes over a per-head 64x64 state
// held as bit-cast f32 in RGBA8 ping-pong textures (exact recurrence; f32 carries
// its own exponent, so no per-head scale).  sa dots old state with kk; update
// applies S*w + v*k + sa*(kk*a); out dots new state with r.
std::string rwkv_wkv_sa(int heads, int hs);
std::string rwkv_wkv_update(int heads, int hs, bool dc_h2 = false, bool v_h2 = false, bool a_h2 = false);
std::string rwkv_wkv_out(int heads, int hs, bool r_h2 = false);

// ---- post-norm block row passes --------------------------------------------
// Generic and XFORMAT-clean: LayerNorm (mean removed) in two draws, x += b, and
// the non-gated FFN's swish.  RWKV's rwkv_ln_* above are a different
// implementation with its own bit-cast stats codec; these are the ones a
// post-norm transformer block calls.
std::string ln_stats_split(int dim, XFormat rf);
std::string ln_stats_split16(int dim, XFormat rf);
std::string ln_stats_reduce(int dim);
std::string ln_apply_q16(int dim, XFormat rf, XFormat out);
std::string ln_apply_q16_fused(int dim, XFormat rf, XFormat out);
std::string ln_stats_split_row(int dim, XFormat rf, int bh);
std::string ln_stats_reduce_row(int dim, int bh);
std::string ln_apply_q16_row(int dim, XFormat rf, XFormat out, int bh);
std::string ln_apply_q16_2d(int dim, XFormat rf, XFormat out, int bh);
std::string bias_add_q16(int dim, XFormat xf, XFormat f);
std::string bias_add_q16_batch(int dim, XFormat xf, XFormat f, int rows);
std::string act_swish(int dim, XFormat f);
std::string act_swish_biased(int dim, XFormat xf, XFormat f);
// The BiCrossGate FFN's two elementwise passes (metadata key 23).  `bicross_act`
// is act(qk*x) for one half of a 2*dim matvec output -- act 1 = silu, 2 =
// gelu(erf) -- and `mul2` multiplies two full-width streams from two samplers.
// Neither existed: the swiglu family reads both operands from one texture, and
// the two A*B kernels in the tree are gated to the LFM2 conv block and to RWKV.
std::string bicross_act(int dim, XFormat pf, XFormat xf, XFormat out, int act, bool batched_y = false);
std::string mul2(int dim, XFormat out, XFormat af, XFormat bf, bool batched_y = false);
std::string act_sqrelu(int dim, XFormat xf = XFormat::I24_1);

// ---- MMAD LoRA low-rank passes (adapter_type = 2) ---------------------------
// A is stacked [total_rank, cols] and B [sum(out_rows), max_rank], packed in
// wfmt (F32, BF16 2-wide, or I8_4 4-wide q8); the passes keep the frozen base
// projections on their own formats.
std::string lora_a_shader(int cols, int total_rank, XFormat xf, XFormat wfmt = XFormat::F32,
                          bool batched_y = false);
std::string lora_res_shader(int rows, int rank, XFormat rf, XFormat wfmt = XFormat::F32,
                            bool batched_y = false);
std::string lora_ffn_shader(int hidden, int rg, bool has_g, int ru, bool has_u,
                            XFormat out_fmt, int hs = 0, XFormat proj_fmt = XFormat::I24_1,
                            XFormat wfmt = XFormat::F32, bool batched_y = false);
std::string lora_ffn_add_shader(int hidden, int rg, bool has_g, int ru, bool has_u,
                                XFormat proj_fmt = XFormat::I24_1, XFormat wfmt = XFormat::F32);
std::string lora_ffn_add_branch_2d_shader(int hidden, int rank, int h_off, int b_col, int bw,
                                          XFormat proj_fmt = XFormat::I24_1,
                                          XFormat wfmt = XFormat::F32);
std::string lora_qkv_shader(int dim, int kv_dim, bool has_q, int rq, bool has_k, int rk,
                            bool has_v, int rv, bool pair_layout, XFormat proj_fmt,
                            XFormat wfmt = XFormat::F32, bool batched_y = false);
