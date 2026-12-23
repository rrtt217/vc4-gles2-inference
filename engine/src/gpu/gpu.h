#pragma once

#include "core/common.h"
#include "core/xformat.h"
#include "core/weight_format.h"
#include "shaders/shaders.h"
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>


// Wall clock since main() started; a static default keeps the probe usable
// before the engine sets it (it then only measures from first use).
void gpu_set_run_t0(Clock::time_point t);
// True when the context offers ESSL 3.00 and the q4 shift decode is enabled.
bool gpu_q4_shift();
// True when the context offers ESSL 3.00 (the RWKV bit-cast f32 state needs it).
bool gpu_es3_ok();
// Dump-only override: --dump-shaders has no context to query, and the q4
// builders emit different text for the two decodes, so it forces both.
void gpu_force_q4_shift(bool on);
double run_time_ms();
int gpu_upload_textures();
size_t gpu_scene_bytes();   // textures this scene has uploaded so far
double gpu_upload_texture_ms();

class Model;
class Adapter;
class DeepEmbedStore;

struct Candidate { float value; int token; };
struct CandidateResult {
    vector<Candidate> cand;
    vector<float> full;
    bool complete = false;
    float logsumexp = 0.0f;
    float max_logit = 0.0f;
    float denom = 1.0f;
    bool strict = false;
};

class GPU {
    friend class Session;
public:
    long draws() const { return draws_; }
    // Host<->GPU synchronisations: every glFinish plus every glReadPixels on the
    // hot path (SYNCCOUNT prints them; docs/test-hooks.md).  A draw is cheap to
    // issue and a sync is not, so the two are counted separately.
    long syncs() const { return syncs_; }
    // Hardware counters (GL_AMD_performance_monitor).  A profile mark already
    // synchronises, so the wall time it prints is "QPU work + submit + finish"
    // with no way to split it; these four counters are what splits it, and on
    // VC4 the split is the difference between a stage worth optimising and one
    // whose time is the per-draw overhead.  `pc_stage()` brackets one mark and
    // returns the cycles the QPU ran in it (0 when the driver offers no
    // counters, which is every machine except the board and Mesa on a desktop).
    //
    //   PERFCNT=1        create the monitor (no cost when unset)
    //   the box below    idle / fragment / executing-valid / TMU quads
    // Lazily initialised on the first question: a caller asks "are
    // counters available" before it knows whether it wants a region.
    bool pc_available();
    void pc_stage_begin();
    // Returns false when the counters are off or the region was not readable.
    bool pc_stage_end(unsigned long long& idle, unsigned long long& frag,
                      unsigned long long& exec, unsigned long long& quads,
                      unsigned long long& tmu);
    // The four-column form every other caller uses; the TMU-wait column is
    // opt-in (PC_TMU=1), because adding a counter to the selection moves the
    // totals on this driver.
    bool pc_stage_end(unsigned long long& idle, unsigned long long& frag,
                      unsigned long long& exec, unsigned long long& quads) {
        unsigned long long tmu = 0;
        return pc_stage_end(idle, frag, exec, quads, tmu);
    }
    // QPU-equivalents of clock the counters are summed over, and the clock in
    // MHz: the divisor that turns cycles into milliseconds.  Measured on the
    // board (12 and 300); see probes/perfcnt.h for how.
    static int pc_qpus() { return 12; }
    static int pc_mhz() { return 300; }
    GPU();
    ~GPU();

    void upload(Mat& m);
    // Weight-upload batching.  The caller brackets its upload loop with these
    // two; every make_texture()/make_q4_texture() in between stops finishing
    // the pipeline per texture (a 157 MB, 480-texture container paid 43.2 s of
    // it on the Pi), and the bracket's end pays one finish for the batch.
    // `UPLOAD_SYNC=1` restores the per-texture finish for an A/B.
    void upload_batch_begin();
    void upload_batch_end();
    // v5: build the bias and LayerNorm row textures (needs the container's rows).
    void upload_v5_rows(const class Model& m, XFormat qkf);
    // The row passes (src/gpu/gpu_row.cpp).  `wb` is one texture holding a
    // LayerNorm's weight at row 0 and its bias at row 1; each pass takes the
    // format its *caller* uses, because a matvec output is act_fmt_ and a
    // residual is res_fmt_ and reading one as the other silently shrinks the
    // row to a fixed factor.
    // `kind`/`layer`/`site_no`/`pos` are the dump's label only (ENCDEC_DUMP):
    // a bare counter could not be matched to a site of the reference's forward,
    // which is how a per-row number once got compared to a max over positions.
    // `batch`/`batch_row`: write the normalised row into row `batch_row` of a
    // batch texture instead of `out` (the v5 encoder keeps every position's
    // output in one texture, so the cross-KV projection can read row b).  The
    // apply's arithmetic is unchanged; only the render target's y moves.
    GLuint ln_q16(GLuint x, GLuint w, GLuint b, Target& out, float eps,
                  const char* kind = nullptr, int layer = -1, int site_no = -1,
                  int pos = -1, Target* batch = nullptr, int batch_row = -1);
    // LN_BATCH: the split and reduce cover every row of a batch residual plane
    // (2 + 1 draws a layer), then ln_apply_row normalises one row into the
    // position's own target.  The arithmetic is ln_q16's three passes.
    void ln_stats_batch(GLuint xbatch, int n);
    GLuint ln_apply_row(GLuint xbatch, int row, GLuint w, GLuint b, Target& out, float eps,
                        int out_row = 0);
    GLuint ln_apply_2d(GLuint xbatch, GLuint w, GLuint b, Target& out, int n);
    Target ln_part_b_, ln_stat_b_;
    Target ln_r1_, ln_r2_, enc_ffn_batch_;
    void alloc_ln_batch();
    // The q/k/v projection target's own layout: a fixed q16 pair (or I24)
    // shared with the rope/score/KV readers, not res_fmt_.  The bias add and
    // the bias upload use it, so the qkv path cannot drift with ACT/RES.
    XFormat qkv_fmt() const {
        // The pair is a packing decision (two rows a texel) and keeps its q16;
        // the unpaired store is a plain projection and follows PROJ.
        return att_qkv_pair_ ? XFormat::I16_2 : proj_fmt_;
    }
    Target& ln_stat_probe() { return ln_stat_; }
    Target& ln_partial_probe() { return ln_partial_; }
    GLuint upload_bias(const vector<float>& b, XFormat f);
    GLuint upload_into(Target& t, const vector<float>& x);
    GLuint upload_into_fmt(Target& t, const vector<float>& x, XFormat f);
    GLuint upload_into_fmt_2d(Target& t, const vector<vector<float>>& xs, int H, XFormat f);
    void attach_dump_fbo(Target& t);
    GLuint bias_add(GLuint x, GLuint b, Target& out);
    GLuint bias_add_wide(GLuint x, GLuint b, Target& out, int dim);
    // `xf` is what wrote x (a matvec writes the projection's format, an
    // *add-into-residual* writes res_fmt_), `f` is the bias and the output.
    // They are different axes and the same format only by accident.
    GLuint bias_add_f(GLuint x, GLuint b, Target& out, int dim, XFormat xf, XFormat f);
    GLuint act_swish(GLuint x, Target& out, int n, XFormat f);
    // The BiCrossGate FFN (metadata key 23): one half of act(qk*x) into the
    // activation stream, and the two-stream multiply the block closes with.
    GLuint bicross_act(GLuint qtex, GLuint x, int n, int act, int half, Target& out);
    GLuint bicross_act_2d(GLuint qtex, GLuint x, int n, int act, int H, int n_rows, Target& out);
    // The two operands are separate streams and each carries its own format:
    // in the BiCrossGate block they are both the *projection* store (i24),
    // not the activation stream, and decoding them as the latter read an
    // i24 texel as two q16 pairs -- every second value came out 0.25.
    GLuint mul2(GLuint a, XFormat af, GLuint b, XFormat bf, int n, Target& out);
    GLuint mul2_2d(GLuint a, XFormat af, GLuint b, XFormat bf, int n, int H, int n_rows, Target& out);
    // BiCrossGate's last matvec: up(x) times the gate's projection store, in one
    // pass instead of `mul2` + the down matvec.  Supports q8, q4, and i16 (1D and 2D).
    GLuint ffn_mulgate(const Mat& up, GLuint x, GLuint gate, int n, Target& out,
                       int H = 1, int n_rows = 1);
    // swish(x + b) in one pass: the bias add and the activation are one
    // elementwise expression and two formats.
    GLuint act_swish_biased(GLuint x, GLuint b, Target& out, int dim, XFormat xf, XFormat f);
    // Fused v5 FFN first projection: swish(m * x + bias) in one paired pass
    // (2 rows/frag, I16_2 -> I16_2), falling back to matvec_to + act_swish_biased.
    GLuint matvec_swish_bias(const Mat& m, GLuint x, GLuint bias, Target& out);
    GLuint matvec_swish_bias_2d(const Mat& m, GLuint x, GLuint bias, Target& out,
                                int H, int n, int row0 = 0);

    // Everything this context created that is *scene* rather than *program*:
    // weight textures, per-layer tables, scratch/FBO targets, the upload cache.
    // Shader programs are the expensive part (13 program links cost 1.89 s of a
    // first token on the board, engine/README.md) and they survive
    // release_scene(), which is what makes replacing a model in one process
    // worth anything at all.  Handles are recorded as they are created, so a
    // swap cannot silently leave a texture behind (that would be a CMA leak on
    // the Pi, where one model barely fits).
    void release_scene();
    // Back to the constructor's format plan.  A new Session runs this first, so
    // a swap cannot inherit the previous model's ACT8/RES_PACK choices.
    void reset_format_plan();
    // Zeroes every scratch Target (textures and FBOs are in the ledger).  Kept
    // next to release_scene() because the two always run together, and
    // gate/check_target_reset.sh keeps the list complete.
    void reset_targets();

    vector<float> matvec(const Mat& m, const vector<float>& x);

    GLuint upload_input(const vector<float>& x);

    void matvec_to(const Mat& m, GLuint x, Target& out);

    void matvec_to_row(const Mat& m, GLuint x, Target& out, int row);

    vector<float> matvec_from(const Mat& m, GLuint x);

    // `hs` = the layer's FFN-hidden store scale exponent (metadata key 15):
    // the SwiGLU output is written *2^-hs and w2's scale was already folded by
    // 2^hs in Model::apply_hidden_scale().  hs = 0 is the historical path.
    GLuint ffn_split(const Mat& w1, const Mat& w3, GLuint x, int hidden, int hs = 0);
    // `row0` is the batch row the draw starts at: a MoE layer runs one expert's
    // FFN on the rows its bucket owns, which are contiguous after the router's
    // permutation (PREFILL_2D).
    GLuint ffn_split_2d(const Mat& w1, const Mat& w3, GLuint x, int hidden, int H, int n,
                        int hs = 0, int row0 = 0);
    GLuint ffn_split_pair(const Mat& w1, const Mat& w3, GLuint x, int hidden, int hs = 0);
    GLuint ffn_split_serial(const Mat& w1, const Mat& w3, GLuint x, int hidden, int hs = 0);
    // MMAD LoRA (adapter_type = 2): the base projections stay frozen and the
    // low-rank correction runs in its own draws.  The layer loop calls the
    // qkv/residual/gate-up hooks only where the mounted adapter has a module.
    bool set_lora_adapter(const Adapter* a, std::string* err = nullptr);
    void clear_lora_adapter();
    bool lora_active() const;
    bool lora_has(int layer, int target) const;
    bool lora_needs_ffn_serial() const;
    bool lora_is_serial_ffn() const { return lora_ffn_serial_; }
    void lora_apply_qkv(int layer, GLuint x);
    void lora_apply_qkv_2d(int layer, GLuint x, int H, int n);
    void lora_ffn_split_serial(const Mat& w1, const Mat& w3, GLuint x, int layer,
                               int hidden, int hs);
    GLuint lora_ffn_split_2d(const Mat& w1, const Mat& w3, GLuint x, int layer,
                             int hidden, int H, int n, int hs);
    void lora_add_residual(int layer, int target, GLuint x, GLuint residual, XFormat xf);
    void lora_add_residual_2d(int layer, int target, GLuint x, GLuint residual, Target& out,
                              XFormat xf, int H, int n);
    const Target& lora_res_target() const { return lora_res_; }
    GLuint ffn_fused(const Mat& w13, GLuint x, int hidden, int hs = 0);
    GLuint ffn_fused_pair(const Mat& w13, GLuint x, int hidden, int hs = 0);
    GLuint ffn_fused_serial(const Mat& w13, GLuint x, int hidden, int hs = 0);

    // Paired gate matvec + swiglu for one FFN chunk.
    GLuint ffn_pair_chunk(const Mat& w1, const Mat& w3, GLuint x, int hidden, Target& pair_buf, Target& out, int hs = 0);
    GLuint ffn_pair_swiglu_chunk(const Mat& w1, const Mat& w3, GLuint x, int rows, Target& out, int hs = 0);
    GLuint ffn_pair_i4_swiglu_chunk(const Mat& w1, const Mat& w3, GLuint x, int rows, Target& out, int hs = 0);

    // FFN_MERGE (J4/J5): the whole 2-chunk FFN as two draws -- one gate/up
    // block and one down+residual block.  Both reproduce the two-draw chain's
    // rounding, so the output is bit-identical to the chunked path.
    GLuint ffn_merged_swiglu(const Mat& w1a, const Mat& w3a, const Mat& w1b, const Mat& w3b,
                             GLuint x, int n1, int n2, int hs);
    void matvec_add_merged(const Mat& w2a, const Mat& w2b, GLuint x, GLuint residual,
                           Target& out, XFormat xf);
    void ffn_split_chunked(const Mat& w1a, const Mat& w3a, const Mat& w1b, const Mat& w3b,
                           GLuint x, int n1, int n2, GLuint& ha, GLuint& hb, int hs = 0);
    void ffn_split_chunked_2d(const Mat& w1a, const Mat& w3a, const Mat& w1b, const Mat& w3b,
                              GLuint x, int n1, int n2, int H, int n, GLuint& ha, GLuint& hb,
                              int hs = 0, int row0 = 0);
    void ffn_chunked_t3(const Mat& w1a, const Mat& w3a, const Mat& w1b, const Mat& w3b,
                        GLuint x, int n1, int n2, GLuint& ha, GLuint& hb, int hs = 0);
    void ffn_chunked_fused_i8(const Mat& w1a, const Mat& w3a, const Mat& w1b, const Mat& w3b,
                              GLuint x, int n1, int n2, GLuint& ha, GLuint& hb, int hs = 0);
    void ffn_chunked_fused_i4(const Mat& w1a, const Mat& w3a, const Mat& w1b, const Mat& w3b,
                              GLuint x, int n1, int n2, GLuint& ha, GLuint& hb, int hs = 0);
    void ffn_chunked_pair(const Mat& w1a, const Mat& w3a, const Mat& w1b, const Mat& w3b,
                          GLuint x, int n1, int n2, GLuint& ha, GLuint& hb, int hs = 0);
    void ffn_chunked_serial(const Mat& w1a, const Mat& w3a, const Mat& w1b, const Mat& w3b,
                            GLuint x, int n1, int n2, GLuint& ha, GLuint& hb, int hs = 0);

    GLuint swiglu_2row(Target& src, int hidden, int hs = 0);

    GLuint swiglu_2row(Target& src, int hidden, Target& out, int hs = 0);
    // The 2-bit FFN gate: `ab` holds the gate in row 0 and the up projection in
    // row 1, each as q16 pairs (one texel = rows 2t, 2t+1).
    GLuint swiglu_pair2row(Target& src, int hidden, Target& out, int hs = 0);
    GLuint ffn_t3_pair_chunk(const Mat& w1, const Mat& w3, GLuint x, int hidden,
                             Target& ab, Target& out, int hs = 0);
    GLuint ffn_t3_pair_swiglu_chunk(const Mat& w1, const Mat& w3, GLuint x, int hidden,
                                    Target& out, int hs = 0);
    void matvec_pair_to_row(const Mat& m, GLuint x, Target& out, int row);
    GLuint swiglu_pair2row_2d(Target& a, Target& b, int hidden, int H, int n, Target& out,
                              int hs = 0, int row0 = 0);
    GLuint ffn_t3_pair_chunk_2d(const Mat& w1, const Mat& w3, GLuint x, int hidden,
                                int H, int n, Target& out, int hs = 0, int row0 = 0);
    void matvec_pair_to_2d(const Mat& m, GLuint x, int H, int n, Target& out, int row0 = 0);

    GLuint swiglu_split(Target& a, Target& b);

    GLuint swiglu_fused(Target& src, int hidden, int hs = 0);

    vector<float> logits(const vector<Mat>& tiles, const vector<float>& x);

    CandidateResult logits_candidates(const vector<Mat>& tiles, const vector<float>& x,
                                      int topk, float temp, float top_p);

    CandidateResult logits_candidates_from(const vector<Mat>& tiles, GLuint xt,
                                           int topk, float temp, float top_p);

    void init_attention(int dim, int kv_dim, int heads, int kv_heads, int head_dim,
                        int seq, bool rope_half, bool qk_norm, int layers,
                        const vector<float>& qn, const vector<float>& kn,
                        const vector<float>& rcos, const vector<float>& rsin, bool qkv_pair,
                        bool hybrid = false, const std::vector<uint8_t>* layer_type = nullptr,
                        bool rope_none = false,
                        // QKV_R3: the caller's read of the container (every qkv
                        // Mat is int8, its row count divides by 3, no row-scale
                        // plane).  init_attention ANDs it with what the
                        // configuration needs -- I16_2 activations, no bias
                        // front, rope present -- and stores the answer.
                        bool qkv_triple = false, bool haidass = false);
    void init_haidass(const Model& m);
    void clear_canon_state();
    GLuint res_add_vec(GLuint h_tex, const vector<float>& delta, Target& dst);
    GLuint res_add_vec_2d(GLuint h_tex, const vector<vector<float>>& deltas, int H, int n, Target& dst);

    // One block, two callers.  `kv` overrides the K/V plane the three passes
    // read (0 = this layer's cache); `stage_kv` false skips `kv_rope_write`,
    // because a cross-attention's K/V was built once by the encoder and this
    // layer's cache belongs to the self-attention.  A second hand-rolled
    // sequence for the cross is what drifted, and it cost a day.
    GLuint attention_block(const Mat& qkv, GLuint x, int layer, int pos,
                           GLuint kv = 0, bool stage_kv = true,
                           const Mat* head_gate = nullptr);

    // Batched-query attention helpers shared with the v5 encoder: att_stage
    // stages rotated Q into qrot_batch_ and K/V into the cache when the v5
    // batch front is unavailable, att_scores_batch scores N queries in one
    // draw, and att_stats_row / att_v_row reduce against scores_batch_.
    void att_qkv_draw(const Mat& qkv, GLuint x, Target* dst_override = nullptr);
    // v5: the q/k/v bias the next qkv draw must add, 0 for none.  Set around a
    // block rather than passed through attention_block, so the block's draw
    // sequence is untouched.
    void set_qkv_bias(GLuint b) { att_qkv_bias_ = b; }
    // The staged qkv row (debugging): the projection's output, before rope.
    Target& att_qkv_target() { return qkv_target_; }
    void set_causal(bool c) { att_causal_ = c; }
    // Phase 1 of a group, one position: qkv draw, V grid, KV write, rotated Q
    // staged into row b.  The serial attention_block's draws in the same order.
    void att_stage(const Mat& qkv, GLuint x, int layer, int pos, int b, int n);
    // The cross-attention's K/V plane, one per decoder layer, `kv_.texels`
    // wide by the source's length tall: `[K | V]` per row, the layout
    // `kv_rope_write` already produces for the self-attention's cache.
    vector<Target> cross_kv_;
    // The per-layer K/V projections for *every* source position, one row a
    // position: the batch store reads row b from here instead of the
    // projection being rebuilt and stored a position at a time.  Same shape
    // policy as cross_kv_ (att_seq_ tall, reused across translations).
    Target cross_proj_;
    // The encoder's per-position outputs, one row a position: the batch
    // cross-KV projection reads row b from here (ln_q16 writes it).
    Target enc_h_batch_;
    void alloc_cross_kv(int n);
    void alloc_cross_proj();
    void alloc_enc_h_batch();
    // FFN_MERGE (probe switch): the two chunk pairs in one draw each.  The text
    // is the generator's and has no strip axis.
    GLuint x_ffn_merged_swiglu(int n1, int n2, int cols, int hs, bool wrow = false);
    GLuint x_matvec_add_merged(int rows, int cols_half, XFormat xf, bool wrow = false);
    // One q8 projection draw for every position (matvec_q8_batch); the
    // per-position form is matvec_to_row.
    void cross_matvec_batch(const Mat& m, GLuint xb, int n, Target& out);
    // Both halves of every position's row in one draw (the per-position store
    // is cross_kv_store).
    void cross_kv_store_batch(int layer, GLuint proj, int n, bool v_half, GLuint bias = 0);
    const Target& att_scores_ref() const { return att_scores_; }
    GLuint cross_kv_tex(int l) const { return (size_t)l < cross_kv_.size() ? cross_kv_[(size_t)l].tex : 0; }
    void att_qrot_stage(int layer, int pos, int b, int n);
    // One half of a cross-attention KV row: the projection `x` (a one-row I24
    // texture) into `cross_kv_[layer]` at row `b`, K half or V half.
    void cross_kv_store(int layer, GLuint x, int b, bool v_half, GLuint bias = 0);
    // The cross-attention's query: projection -> bias -> the hoisted q the score
    // pass reads.  One call, because the three steps share `qkv_target_` and a
    // caller reaching for it by name is how the width of the bias add gets
    // confused with the self-attention's 3*dim.
    void att_scores_batch(int layer, int pos0, int n, GLuint q_tex = 0);
    void att_stats_row(int pos, int b, int n);
    // One draw for every query's (max,sum), grid heads x n, into stats_batch_;
    // att_v_row then reads row b of it (the fifth argument).
    void att_stats_batch(int pos, int n);
    void att_v_row(int layer, int pos, int b, int n, bool stats_batched = false);
    void att_v_batch(int layer, int pos, int n);
    Target stats_batch_;
    void alloc_stats_batch();
    Target enc_ctx_;
    void alloc_enc_ctx();
    // v5 encoder front: one projection plane (and one biased copy) with a row
    // a source position, so the score and KV passes read row b instead of a
    // per-position target and the qrot staging disappears.
    Target qkv_batch_, qkv_bias_batch_;
    GLuint enc_qkv_src_ = 0;
    void alloc_qkv_batch();
    // `triple` is the caller's answer to "is dst the three-row plane?": only
    // the decode path's qkv_target_ is (att_qkv_triple_), while the encoder's
    // batch plane stays two rows a fragment.  Returns true when `bias` was
    // folded directly into the projection shader.
    bool att_qkv_draw_to(const Mat& qkv, GLuint x, Target& dst, int row, bool triple,
                         GLuint bias = 0);
    void att_qkv_batch(const Mat& qkv, GLuint x, int row);
    void att_qkv_batch_2d(const Mat& qkv, GLuint x, int H, int n, int row0 = 0);
    void kv_write_batch(int layer, int n);
    bool enc_front_batch_ok() const;
    GLuint bias_add_f_row(GLuint x, GLuint b, Target& out, int dim, XFormat xf,
                          XFormat f, int row);
    Target& v5_h(int b, int n);
    Target& p2d_h_a() { return p2d_h_a_; }
    Target& p2d_h_b() { return p2d_h_b_; }
    Target& p2d_hc_a() { return p2d_hc_a_; }
    Target& p2d_hc_b() { return p2d_hc_b_; }
    Target& p2d_bf_c() { return p2d_bf_c_; }
    Target& p2d_router() { return p2d_router_; }

    // Long context: a 2D prefill batch writes one KV/VS slice, so the session
    // splits a group at the slice boundary and hands each part a pos0 inside its
    // slice.
    int att_seg_len() const { return att_seg_ > 0 ? att_seg_ : (1 << 30); }
    int att_seg_of(int pos) const { return seg_of(pos); }
    int att_seg_off(int pos) const { return seg_off(pos); }
    bool att_seg_split() const { return seg_split(); }

    GLuint upload_hidden_2d(const vector<vector<float>>& xs, int H);
    GLuint rmsnorm_2d(GLuint x, GLuint w, int H, int n, Target& out, int final_row = -1);
    GLuint attention_block_2d(const Mat& qkv, GLuint x, int layer, int pos0, int n, int H,
                              const Mat* head_gate = nullptr);
    void matvec_add_2d(const Mat& m, GLuint x, GLuint residual, Target& out, XFormat xf,
                       int H, int n, int row0 = 0, GLuint bias = 0);
    // The projection-only draw of the 2D matvec family (no residual add): the
    // three LFM2 in_proj slices of a conv layer, which the serial path draws
    // through matvec_to/`draw`.  One value a texel in PROJ, like `draw`.
    void matvec_to_2d(const Mat& m, GLuint x, int H, int n, Target& out);
    // The projection's read-back form over a W x H batch: the router of a MoE
    // layer, one row an expert, H rows the batch.  Same store and same decode as
    // matvec_from(), so the host sees the routing decision the serial path sees.
    vector<float> matvec_from_2d(const Mat& m, GLuint x, int H, int n, Target& out);
    // Copy row `map[y]` of `src` into row y of `dst` (`y < n`).  A raw texel
    // copy: the residual stream's and the FFN input's formats are reordered
    // without being decoded (PREFILL_2D's MoE expert bucketing).  `tw` is the
    // texel width of both targets.
    void permute_rows_2d(GLuint src, Target& dst, int tw, int H, int n, const int* map);
    // The conv block of a hybrid model over a W x B batch (PREFILL_2D): the
    // gates and the convolution shift along the batch axis, the state keeps the
    // batch's last two positions.
    GLuint conv_mul_2d(GLuint a, XFormat af, GLuint b, XFormat bf, int H, int n, Target& out);
    GLuint conv3_2d(GLuint s0, GLuint s1, GLuint g, GLuint ktex, int H, int n, Target& out);
    void conv_col_2d(GLuint src, int H, int row, Target& out);
    GLuint conv_block_2d(const Mat& in_b, const Mat& in_c, const Mat& in_x,
                         const Mat& out_proj, GLuint xb, GLuint residual,
                         int layer, int H, int n, Target& out);

    void init_persistent(int dim, int layers, const vector<float>& rms_att,
                        const vector<float>& rms_ffn, const vector<float>& rms_final);

    GLuint upload_hidden(const vector<float>& x);
    // A v5 block reads its input as an activation (the first attention and
    // the first add both take it), so that upload names its format.
    GLuint upload_hidden_fmt(const vector<float>& x, XFormat f);

    GLuint rmsnorm(GLuint x, GLuint w, Target& out);

    void matvec_add(const Mat& m, GLuint x, GLuint residual, Target& out, XFormat xf, bool x_h2 = false);
    // `rf` is the format of the *base* being added into.  It is res_fmt_ in
    // the dense chain, and act_fmt_ in a v5 block, where every sublayer
    // adds into the previous LayerNorm's output.  The store is always
    // res_fmt_: that is what the next LayerNorm reads.
    void matvec_add_rf(const Mat& m, GLuint x, GLuint residual, Target& out,
                       XFormat xf, XFormat rf, int out_row = 0);
    // The same add with X in row `xrow` of a batch context plane (the residual
    // is still this position's one-row target).  q8 + I16_2 X only; anything
    // else falls back to matvec_add_rf.
    void matvec_add_rf_xrow(const Mat& m, GLuint x, int xrow, GLuint residual, Target& out,
                            XFormat xf, XFormat rf);
    // The same, with a bias folded into the write-back: one draw where the
    // caller would otherwise add another.  `bias` on a kernel without the arm
    // is ignored, so a caller must still pay its own `bias_add` there.
    void matvec_add_bias(const Mat& m, GLuint x, GLuint residual, GLuint bias,
                         Target& out, XFormat xf) {
        matvec_add_bias_rf(m, x, residual, bias, out, xf, res_fmt_);
    }
    void matvec_add_bias_rf(const Mat& m, GLuint x, GLuint residual, GLuint bias,
                            Target& out, XFormat xf, XFormat rf, int out_row = 0, bool x_h2 = false);

    // LFM2 conv block.  The three in_proj row slices are drawn into their own
    // 1024-wide targets (a 3072-wide draw would exceed VC4's 2048), the gates
    // and the 3-tap convolution are elementwise passes, and the k-1 rows of
    // state live in three rotating targets per conv layer: the newest row is
    // written straight into the slot that held x[pos-k+1], which is dead, so a
    // token costs no state copies at all (it used to be two fullscreen draws
    // per conv layer).  conv_cur_ names the slot holding x[pos-1].
    void init_conv(int layers, int dim);
    Target conv_t_b_, conv_t_c_, conv_t_x_, conv_cv_, conv_y_;
    std::vector<Target> conv_state_;        // [layer*3 + slot]
    std::vector<uint8_t> conv_cur_;         // newest slot per layer
    std::vector<GLuint> conv_k_tex_;
    int conv_texels_ = 0;
    Target& conv_slot(int layer, int slot) { return conv_state_[(size_t)layer * 3 + slot]; }
    GLuint conv_mul(GLuint a, XFormat af, GLuint b, XFormat bf, Target& out);
    GLuint conv3(GLuint s0, GLuint s1, GLuint g, GLuint ktex, Target& out);
    // Per-channel depthwise kernel as q16: width dim/2, height k, row t holds
    // tap t for channels 2q and 2q+1.
    void set_conv_kernel(int layer, const float* w, int dim, int k);
    // The prefix cache carries the conv history: one row per state texture.
    int conv_state_row_bytes() const { return conv_texels_ * 4; }
    bool read_conv_state(int layer, int which, vector<uint8_t>& out);
    bool write_conv_state(int layer, int which, const vector<uint8_t>& in);
    void clear_conv_state();
    GLuint conv_copy(GLuint src, Target& out);
    GLuint conv_block(const Mat& in_b, const Mat& in_c, const Mat& in_x,
                      const Mat& out_proj, GLuint xb, GLuint residual,
                      int layer, Target& out,
                      const std::function<void(const char*)>* submark = nullptr);

    // RWKV-7 (Goose) fused GPU layer loop (docs/rwkv7.md).
    // init_rwkv_formats sets the RWKV stream formats (F32 when ESSL 3.00 is
    // available, I24_1/I16_1 fallback otherwise) for both RWKV GPU and CPU
    // loops.
    // init_rwkv additionally uploads the per-channel constant vectors (F32) and
    // allocates the per-head WKV state ping-pong, the token-shift rows and the
    // scratch targets.  rwkv_block runs one whole layer on textures and returns
    // the new residual texel row; the only host read-back is the final residual
    // once per token.  RWKV_GPU=1 selects it (Session::forward_gpu_rwkv).
    void init_rwkv_formats(int dim);
    void init_rwkv(const Model& m, bool de_active = true);
    bool rwkv_de_gpu_active() const { return rwkv_de_gpu_; }
    // `semb` has all L layers for one token (`L * rank` rows x `rank` cols);
    // uploaded once per token before Layer 0 when `rwkv_de_gpu_` is active.
    void rwkv_upload_de_semb(DeepEmbedStore& de, int token);
    // `de` is the DeepEmbed table when the container declares one (metadata key
    // 24) and null otherwise; `token` is the token this layer is running.  With
    // RWKV_DE_GPU=1 (default), s1/semb/s2/s0 run on GPU textures with zero
    // mid-layer syncs; RWKV_DE_GPU=0 reads `xn2` back and computes `mod` on host.
    GLuint rwkv_block(int layer, const Model& m, GLuint residual,
                      float* cpu_wkv_state = nullptr,
                      DeepEmbedStore* de = nullptr, int token = 0);
    // One host sync for a group of matvecs: each is drawn into its own row of one
    // scratch target and the block is read back with a single glReadPixels.  The
    // draws, their programs and their uniforms are unchanged, so the result is
    // bit-identical to calling matvec() once per matrix -- the RWKV CPU loop's
    // cost is the read-back, and it paid one per matvec (docs/rwkv7.md).
    // rows[i].x is uploaded to its own staging texture (slot i), so several
    // inputs of the same length cannot overwrite each other.
    struct MvRow { const Mat* m; const vector<float>* x; };
    // `read_mode` is the VC4 bisect (RWKV_GROUP): 0 = read the block at the
    // group's own width, 1 = read it at the target's full width, 2 = one read
    // per matrix row (no sync win; isolates the multi-row read).
    vector<vector<float>> matvec_rows(const vector<MvRow>& rows, int slot0 = 0, int read_mode = 0);
    // P1 (task-13): a *batched* matvec -- one draw per matrix for a whole group
    // of inputs, instead of one draw per input.  xs holds N input rows; they are
    // uploaded as N rows of one staging texture and the kernel takes its input
    // row from gl_FragCoord.y (matvec_q8_batch), so fragment (row r, input b)
    // is matvec_q8's result for row r of input b.  Each input keeps its own 2^k
    // normalisation: rows are grouped by k, each group is one draw with the
    // matrix scale folded exactly as rwkv_mv() folds it, so every output row is
    // bit-identical to rwkv_mv() on that input.  One read-back per call.
    struct MvBatch { const Mat* m; const vector<const vector<float>*>* xs; };
    vector<vector<vector<float>>> matvec_batch_group(const vector<MvBatch>& groups);
    // The batch's staging texture (in_w x groups*N) and its read-back block
    // (max rows x groups*N); both grow monotonically, like rwkv_mvrows_.
    Target rwkv_batch_in_;
    Target rwkv_batch_out_;
    vector<uint8_t> rwkv_batch_in_buf_;
    GLuint rwkv_upload_slot(const vector<float>& x, int slot);
    // RWKV_PROFILE (docs/test-hooks.md): where a serial-path token's time goes.
    // Wall time around the three GL steps of a matvec, filled only when the
    // switch is on.  On a needs_finish() driver the upload finishes inside its
    // own step, so the read-back is what carries the GPU work.
    struct RwkvProf { double upload_ms = 0, draw_ms = 0, read_ms = 0; };
    RwkvProf rwkv_prof;
    struct RwkvBatchProf {
        double pack_ms = 0, upload_ms = 0, draw_ms = 0, read_ms = 0, unpack_ms = 0;
        long calls = 0, draws = 0;
        void reset() { pack_ms = upload_ms = draw_ms = read_ms = unpack_ms = 0; calls = draws = 0; }
    };
    RwkvBatchProf rwkv_batch_prof;
    bool rwkv_prof_on() const;   // RWKV_PROFILE, read once
    // The fused loop's per-stage totals, printed once per token (RWKV_PROFILE).
    void rwkv_prof_fused_summary();
    void rwkv_flip() { rwkv_cur_ ^= 1; }
    void clear_rwkv_state();
    // Bidirectional host <-> GPU state sync for RWKV-7 (used by RWKV_PREFILL=1
    // with RWKV_GPU=1 so batched prefill and fused GPU decode share one state
    // across single- and multi-turn chats).  `wkv` may be null in hybrid
    // RWKV_WKV_CPU=1 mode, where the recurrence stays on the host.
    void upload_rwkv_state(const float* wkv, const float* shift_att, const float* shift_ffn);
    void download_rwkv_state(float* wkv, float* shift_att, float* shift_ffn);
    // Read the final residual row back as floats (once per token).
    std::vector<float> rwkv_read_residual(GLuint tex);

    vector<float> logits_from(const vector<Mat>& tiles, GLuint x);

    // Greedy fast path: draw the logits, reduce to the winning token on the
    // GPU and read back one texel per tile instead of the whole vocabulary.
    // Only the packed q16 logits layout is supported (logits_argmax_ok);
    // the reduction is byte-identical to read_logits_full + max_element.
    // GPU_ARGMAX=0 refuses it so the two paths can be A/B-ed in one binary.
    bool logits_argmax_ok(const vector<Mat>& tiles) const;
    int logits_argmax_from(const vector<Mat>& tiles, GLuint x);

    // PASS_DUP=logits_draw probe: re-run the logits draw only, without the
    // finish/read-back, so the draw and the sync can be priced separately.
    void logits_pass_only(const vector<Mat>& tiles, GLuint x);

    vector<uint8_t> read_bytes(Target& t, int w, int h);
    vector<uint8_t> read_row(const Target& t, int row);

    void sync();
    // Drop the bind caches.  Any code that touches glBindFramebuffer /
    // glBindTexture directly (prefix-cache save/load, debug dumps) must call
    // this, or a later bind_tex()/bind_fbo() will skip a needed bind.
    void forget_state();
    void dump_target(const Target& t, const char* name, int n);
    // The same, in an explicit format: a target does not carry one, and
    // guessing it is what made an i24 row read as saturated q16.
    void dump_target(const Target& t, const char* name, int n, XFormat f);
    // A host-side float row in the same format and printer as dump_target
    // (STAGE_DUMP / HIDDEN_DUMP on the fused path).
    void dump_cpu_row(const vector<float>& v, XFormat f, const char* name, int n);
    // ATT_DUMP=<pos> probe: the exact integers the score/softmax path consumed
    // and produced, for every layer at one position.  qrot and the K row are in
    // their q16 grids (value = int/256 and int/KVSCALE), scores in the 1/1024
    // units att_score writes, stats raw as att_stats wrote them.  Offline that
    // is checkable with a dot product and a softmax, no second engine path.
    // `kv` is the plane the passes actually read (0 = this layer's cache),
    // so a cross-attention dump shows the cross K/V and not the self cache.
    void dump_attention(int layer, int pos, GLuint kv = 0);
    // Decoded per-row q16 integers of the qkv target, hashed.  Layout-agnostic
    // (24-bit row texels and packed q16 pairs hash alike), so QKV_PAIR=0 and
    // QKV_PAIR=1 runs can be compared exactly for every layer and position.
    std::vector<int> qkv_values(int rows);
    unsigned long long qkv_hash(int rows);
    bool needs_finish() const;
    mutable int needs_finish_cache_ = -1;   // -1 unknown, 0/1 after the renderer string is set
    bool rms_fused() const;
    int max_target_dim() const { return max_target_dim_; }
    // GL_MAX_TEXTURE_IMAGE_UNITS: how many samplers one draw may bind.
    int max_texture_units() const { return max_tex_units_ > 0 ? max_tex_units_ : 8; }
    // How many programs this context has compiled.  A model swap keeps them, so
    // this is the quantity that makes the second start cheaper than the first.
    size_t program_count() const { return programs_.size(); }
    static bool q4_inline_stage(const char* name);
    // Startup precompilation (M3c): compile every shader program the current
    // configuration will touch so the first decode/prefill token pays 0 links.
    void precompile_rmsnorm(bool p2d);
    void precompile_qkv(const Mat& qkv, bool p2d);
    void precompile_attention(int p2d_H);
    void precompile_conv(bool p2d);
    void precompile_conv_skip();
    void precompile_matvec_to(const Mat& m, bool p2d);
    void precompile_matvec_add(const Mat& m, XFormat xf, bool p2d, bool x_h2 = false);
    void precompile_ffn_2d(const Mat& w1, const Mat& w3, int rows, int hs);
    void precompile_ffn_t3_pair(const Mat& w1, int hidden, int hs);
    void precompile_ffn_fused_gate(const Mat& w1, const Mat& w3, int hidden, int hs);
    void precompile_ffn_pair(const Mat& w1, const Mat& w3, int hidden, int hs);
    void precompile_ffn_serial(const Mat& w1, const Mat& w3, int hidden, int hs);
    void precompile_ffn_fused_w13(const Mat& w13, int hidden, int hs, bool pair);
    void precompile_ffn_merged(const Mat& w1a, const Mat& w2a, int n1, int n2, int hs,
                               XFormat in_fmt, bool gate_wrow = false, bool add_wrow = false);
    void precompile_perm_row_2d(int tw, int H);
    void precompile_logits(const vector<Mat>& tiles);
    void precompile_lora(const class Model& m, bool with_2d = false);
    void precompile_rwkv(const class Model& m, bool need_decode, bool need_batch, bool wkv_cpu, bool de_active = false);
    // RMSNorm epsilon: the container's `rms_norm_eps` when it states one, else
    // the historical 1e-5 the shaders used to hardcode.
    void set_rms_eps(float e, bool stated) { rms_eps_ = e > 0.0f ? e : 1e-5f; rms_eps_stated_ = stated; }
    float rms_eps() const { return rms_eps_; }

private:
    AttnConfig att_cfg(int segk = 0, bool accumulate = false) const;
    GLuint x_prog(const string& key, const string& src);
    // Integer-key front for the attention programs: the key and the shader
    // text are built only on a miss, so a steady decode step does no string
    // concatenation and no GLSL source generation for a program it already
    // has.  The u64 must contain every input the text depends on.
    static uint64_t key64(uint64_t h, uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
    }
    template <class KeyF, class SrcF>
    GLuint x_prog_cached(uint64_t k, KeyF keyf, SrcF srcf) {
        // GLSL_OVERRIDE deliberately replaces a key's text; the integer cache
        // must not hide that, so the override path keeps going through x_prog.
        static const bool bypass = getenv("GLSL_OVERRIDE") != nullptr;
        if (bypass) return x_prog(keyf(), srcf());
        auto it = prog_u64_.find(k);
        if (it != prog_u64_.end()) return it->second;
        GLuint p = x_prog(keyf(), srcf());
        prog_u64_.emplace(k, p);
        return p;
    }
    GLuint x_q8(int rows, int cols, bool wrow = false);
    GLuint x_q8_batch(int rows, int cols, bool wrow);
    GLuint x_q4_batch(int rows, int cols, bool fmt4 = false);
    GLuint x_q8_2d(int rows, int cols, bool wrow = false);
    GLuint x_i4_2d(int rows, int cols, bool fmt4 = false);
    GLuint x_i16_2d(int rows, int cols, XFormat proj);
    GLuint x_q8_pair_logits_k1_2d(int rows, int cols, bool wrow, bool bias = false);
    GLuint x_q8_pair_swiglu_2d(int rows, int cols, bool wrow = false, int hs = 0);
    GLuint x_i4_pair_swiglu_2d(int rows, int cols, int hs = 0, bool fmt4 = false);
    GLuint x_q8_add_pair_2d(int rows, int cols, XFormat xf, XFormat rf, bool wrow = false, bool bias = false);
    GLuint x_i4_add_pair_2d(int rows, int cols, XFormat xf, XFormat rf, bool fmt4 = false);
    GLuint x_q8_add_2d(int rows, int cols, XFormat xf, XFormat rf, bool wrow = false);
    GLuint x_i4_add_2d(int rows, int cols, XFormat xf, XFormat rf, bool fmt4 = false);
    GLuint x_t3_2d(const Mat& m, bool wrow = false);
    GLuint x_t3_add_2d(const Mat& m, XFormat xf, XFormat rf, bool wrow = false);
    GLuint x_t3_pair_2d(const Mat& m, bool wrow = false);
    GLuint x_t3_pair_swiglu_2d(const Mat& w1, bool wrow, int hs);
    GLuint x_t3_add_pair_2d(const Mat& m, XFormat xf, XFormat rf, bool wrow = false);
    GLuint x_swiglu_pair2row_2d(int hidden, int hs = 0);
    GLuint x_perm_row_2d(int tw, int H);
    GLuint x_rms_split_2d();
    GLuint x_rms_reduce_2d();
    GLuint x_rms_norm_2d(bool use_eps_uniform);
    GLuint x_kv_rope_2d(int segk = 0, bool vmix = false);
    GLuint x_vscale_2d();
    GLuint x_qnorm_2d();
    GLuint x_qrot_2d(int segk = 0);
    GLuint x_score_2d(int qb, bool q_from_qkv = false, int segk = 0);
    GLuint x_stats_2d(int qb, int segk = 0);
    GLuint x_v_2d(int qb, int segk = 0);
    GLuint x_q6(int rows, int cols, bool wrow = false);
    GLuint x_q8_pair(int rows, int cols, bool wrow = false);
    GLuint x_q8_pair_swiglu(int rows, int cols, bool wrow = false, int hs = 0, bool h2 = false);
    GLuint x_q8_ffn_mulgate(int rows, int cols, bool wrow = false, bool batched_y = false);
    GLuint x_i16_ffn_mulgate(int rows, int cols, bool batched_y = false);
    GLuint x_q4_ffn_mulgate(int rows, int cols, bool fmt4 = false, bool batched_y = false);
    GLuint x_q8_pair_fused(int rows, int cols, bool wrow = false);
    GLuint x_i4_pair(int rows, int cols);
    GLuint x_i4_pair_swiglu(int rows, int cols, int hs = 0, bool fmt4 = false, bool h2 = false);
    GLuint x_q8_add(int rows, int cols, XFormat xf, XFormat rf, bool wrow = false, bool h2 = false, bool x_h2 = false);
    GLuint x_q8_add_xrow(int rows, int cols, XFormat xf, bool wrow = false);
    GLuint x_q8_add_pair_xrow(int rows, int cols, XFormat xf, bool wrow = false);
    GLuint x_t3(const Mat& m, bool wrow = false);
    GLuint x_t3_add(const Mat& m, XFormat xf, XFormat rf, bool wrow = false);
    GLuint x_t3_pair(const Mat& m, bool wrow = false);
    GLuint x_t3_pair_swiglu(const Mat& w1, bool wrow, int hs, bool h2 = false);
    GLuint x_t3_add_pair(const Mat& m, XFormat xf, XFormat rf, bool wrow = false,
                         bool h2 = false, bool x_h2 = false);
    GLuint x_q8_add_pair(int rows, int cols, XFormat xf, XFormat rf, bool wrow, bool bias);
    GLuint x_i4_add_pair(int rows, int cols, XFormat xf, XFormat rf, bool fmt4 = false);
    GLuint x_i16(int rows, int cols);
    GLuint x_i16_add(int rows, int cols, XFormat xf, XFormat rf);
    GLuint x_i4(int rows, int cols, bool fmt4 = false);
    GLuint x_i4_add(int rows, int cols, XFormat xf, XFormat rf, bool fmt4 = false, bool h2 = false, bool x_h2 = false);
    GLuint x_swiglu_pair(int hidden, int hs = 0);
    GLuint x_swiglu_2row(int hidden, int hs = 0);
    GLuint x_swiglu(int hidden, bool fused, int hs = 0);
    GLuint x_rms_split();
    GLuint x_rms_reduce();
    GLuint x_rms_norm(bool use_eps_uniform);
    GLuint x_v(int segk = 0, bool accumulate = false);
    GLuint x_v_fold(int n, bool accumulate = false, bool p2d = false);
    GLuint x_vscale();
    GLuint x_kv_rope(int segk = 0, bool vmix = false);
    GLuint x_qnorm();
    GLuint x_qrot(int segk = 0);
    GLuint x_score(int segk = 0, bool q_from_qkv = false);
    GLuint x_stats(int segk = 0);
    // qbatch variants: the score grid is seq/2 x heads*n; stats/v address the
    // batched score rows through the qrow0 uniform (n baked into the text).
    GLuint x_score_batch(int n, bool q_from_qkv = false);
    GLuint x_kv_batch(int n);
    GLuint x_stats_row(int n);
    GLuint x_stats_batch(int n);
    GLuint x_v_row(int n, bool stats_batched = false);
    GLuint x_v_batch(int n);
    GLuint x_prob();
    GLuint x_top2_fast(int rows, int chunk);
    GLuint x_top2(int rows, int chunk);
    GLuint x_q8_pair_logits(int rows, int cols, bool wrow = false, bool h2 = false);
    GLuint x_i4_pair_logits(int rows, int cols, bool fmt4 = false, bool h2 = false);
    GLuint x_i4_pair_logits_2d(int rows, int cols, bool fmt4 = false);
    GLuint x_rwkv_q8_pair_h2(int rows, int cols, bool wrow = false);
    GLuint x_rwkv_q4_pair_h2(int rows, int cols, bool fmt4);
    GLuint x_rwkv_q8_batch_h2(int rows, int cols, bool wrow = false);
    // LOGITS_R3: the same head with a third row a fragment, carried in
    // gl_FragDepth (docs/engine-internals.md, "The third lane").  It returns 0
    // for a spec the emitter refuses -- every shape outside kg_supported's
    // triple-logits rule -- which is the caller's signal to keep the pair
    // family rather than draw a kernel it does not have.
    GLuint x_q8_triple_logits(int rows, int cols, bool wrow = false);
    // The qkv front's own entry: the same kernel, pinned to strip 1.  The
    // attention block used to call the builder directly, which is why qkv never
    // took the strip when the default moved to 2; this keeps its text (and the
    // PPL pins) at K=1 while putting it behind the generator like the rest.
    GLuint x_q8_pair_logits_k1(int rows, int cols, bool wrow, bool bias = false);
    GLuint x_q8_pair_swish_bias(int rows, int cols, bool wrow, bool batched_y = false);
    // QKV_R3: the triple family at the qkv front's pinned strip (K=1), which
    // is the only form the board measured (probes/three_lane_probe's draws
    // mode: 1.94 against 2.72 ms a 1536x768 tile).
    GLuint x_q8_triple_logits_k1(int rows, int cols);
    GLuint x_top2_fast_packed(int rows, int chunk);
    GLuint x_top2_packed(int rows, int chunk);
    GLuint x_top1_group(int n);
    GLuint x_top1_final(int groups);
    bool logits_pair() const;
    bool logits_pair_ok(const vector<Mat>& tiles) const;
    void logits_pass(const vector<Mat>& tiles, GLuint x);
    vector<float> read_logits_full(const vector<Mat>& tiles);
    // The logits plane's row mapping, in one place because the draw and the
    // read-back must agree: with LOGITS_R3 on, a tile whose row count divides by
    // 3 is drawn three rows a fragment and read back as rows 3t, 3t+1 from the
    // colour texel and 3t+2 from the depth texel.  Every other tile -- an odd
    // vocabulary (void1 259, opus/minecraft 489), a tile with a row scale, a
    // non-I16_2 activation -- keeps the shipped two-row family.
    bool logits_r3_tile(const Mat& m) const;
    bool logits_r3_any(const vector<Mat>& tiles) const;
    // Whether the last logits pass drew any three-row tile (the read-back's
    // switch, and what makes the top-k and argmax paths fall back to the full
    // read-back: they sample the colour plane as a two-rows-a-texel texture).
    bool logits_r3_ = false;
    bool logits_h2_ = false;
    // The width the read-back reads the depth plane over: the target's own
    // width when every tile is triple, the pair fallback's half-width when one
    // is not, and 0 with the lane off.  A width, not a Target, so
    // reset_targets() does not own it -- it is re-derived on every pass.
    int logits_r3_w_ = 0;

    // Counter state.  Function pointers resolved through eglGetProcAddress:
    // GL_AMD_performance_monitor exports none through libGLESv2.
    bool pc_ok_ = false;
    unsigned pc_monitor_ = 0;
    unsigned pc_group_ = 0;
    bool pc_armed_ = false;
    void pc_init();

    EGLDisplay dpy_ = EGL_NO_DISPLAY;
    EGLContext ctx_ = EGL_NO_CONTEXT;
    unordered_map<string, GLuint> programs_;
    // PROG_CACHE (probe, off by default): the fixed builders rebuild their
    // GLSL text and re-hash it on every call, so the 42 vocabulary tiles of a
    // 64402-row head generate the same program's text 42 times a token.  Keyed
    // by the builder key -- which already carries rows, cols, activation
    // format, strip and lean, and is therefore a pure function of the text --
    // so a hit returns the program x_prog would have returned.  Bypassed when
    // GLSL_OVERRIDE/GLSL_DUMP is set: those probes own what a key builds.
    unordered_map<string, GLuint> prog_cache_;
    // The attention integer front: x_prog_cached() stores the same GLuint the
    // string-keyed cache would, keyed by the full input set (see key64()).
    unordered_map<uint64_t, GLuint> prog_u64_;
    // Which shader text each key in programs_ was built from.  A key alone is
    // not enough: the same key produces different GLSL for another model or
    // format plan, and the entry used to be returned without looking at the
    // text at all (found by swapping a model: the second model ran the first
    // model's attention shaders).
    unordered_map<string, size_t> prog_key_hash_;
    unordered_map<size_t, GLuint> text_programs_;  // program text hash -> program
    // The name is OWNED: callers pass .c_str() of a temporary std::string
    // ("V" + to_string(k)), so storing the pointer would compare a dangling
    // address -- and two temporaries can land on the same one, which made every
    // V{k} in the value fold resolve to the first location the cache held.
    struct ULocRec { std::string name; GLint loc; };
    unordered_map<GLuint, vector<ULocRec>> uloc_cache_;
    GLuint uloc_prog_ = 0;
    vector<ULocRec>* uloc_tab_ = nullptr;
    GLint uloc(GLuint prog, const char* name);
    long draws_ = 0;
    // ---- PROFILE_CPU ------------------------------------------------------
    // Where a token's CPU time goes.  tri() is the one draw entry: it issues
    // exactly the glDrawArrays(GL_TRIANGLES,0,3) + draws_ the call sites had,
    // and only adds clock reads when the switch is on.  A CpuScope brackets a
    // family entry so the time inside it (bind + uniform + attrib + draw) is
    // attributed to matvec / attn / ffn / rms / logits / other.
public:
    enum CpuCat { CPU_MATVEC = 0, CPU_ATTN, CPU_FFN, CPU_RMS, CPU_LOGITS, CPU_OTHER, CPU_CATS };
    static unsigned long long cpu_ns_now();
    bool cpu_prof() const { return cpu_prof_on_; }
    void draw_tri();
    // GL_AUDIT=1 (gpu_state.cpp): the self-sampling audit, default off.  A draw
    // that samples its own attachment breaks the job every draw; the audit is
    // the run-time proof that no shipped draw does.
    void audit_draw();
    void audit_begin() { audit_on_ = true; }
    void audit_report() const;
    // TARGET_LOG=1 (gpu_state.cpp): target/texture/FBO constructions per run.
    void target_log_report() const;
    bool audit_on() const { return audit_on_; }
    bool audit_on_ = false;
    long audit_draws_ = 0, audit_hits_ = 0;
    unordered_map<string, long> audit_rows_;   // (program|unit|plane) -> draws
    void cpu_prof_report() const;
    struct CpuScope {
        CpuScope(GPU* g_, int c_);
        ~CpuScope();
        GPU* g; int c; int prev; unsigned long long t0;
    };
    // The third counter: time inside glFlush()/glFinish().  It is inside the
    // family scopes, so it is part of "submit", but it is not CPU encode work
    // and it is not glDrawArrays -- a separate column is the only way to see it.
    // Decode boundary: the prompt's steps are a different mix of draws, so the
    // per-step table starts counting at begin_decode().
    void cpu_prof_decode_begin();
    bool cpu_prof_warm_ = false;   // the first two steps are the warm-up
    void ffn_flush();
    unsigned long long cpu_finish_ns_ = 0;
    long cpu_finish_calls_ = 0;
    unsigned long long cpu_cat_finish_ns_[CPU_CATS] = {};
    long cpu_cat_finish_calls_[CPU_CATS] = {};
    unsigned long long cpu_step_finish_ns_ = 0;
    long cpu_step_finish_calls_ = 0;
    unsigned long long cpu_step_cat_finish_ns_[CPU_CATS] = {};
    long cpu_step_cat_finish_calls_[CPU_CATS] = {};
    bool cpu_prof_on_ = false;   // PROFILE_CPU, latched at renderer setup
    long cpu_cat_ = CPU_OTHER;
    unsigned long long cpu_draw_ns_ = 0;       // time inside glDrawArrays
    long cpu_prof_draws_ = 0;
    unsigned long long cpu_cat_scope_ns_[CPU_CATS] = {};
    unsigned long long cpu_cat_draw_ns_[CPU_CATS] = {};
    long cpu_cat_draws_[CPU_CATS] = {};
    long cpu_cat_calls_[CPU_CATS] = {};
    int cpu_scope_depth_ = 0;
    // Only the step() deltas are reported: the startup draws (bias uploads,
    // the CLI prefix-cache build) are not part of a token.
    long cpu_prof_steps_ = 0;
    // PROF_ATTN_SPLIT: attention entry setup split.  Reset at decode begin so
    // the numbers are the decode loop's.  a = key+x_prog, b = uloc, c = the
    // explicit coordinate/rope work, d = the residual (bind/uniform/finish).
    unsigned long long attn_key_ns_ = 0;
    unsigned long long attn_uloc_ns_ = 0;
    unsigned long long attn_coord_ns_ = 0;
    unsigned long long attn_fbo_ns_ = 0;
    unsigned long long cpu_step_wall_ns_ = 0;
    unsigned long long cpu_step_draw_ns_ = 0;
    long cpu_step_draws_ = 0;
    unsigned long long cpu_step_scope_ns_[CPU_CATS] = {};
    long cpu_step_scope_calls_[CPU_CATS] = {};
    unsigned long long cpu_step_cat_draw_ns_[CPU_CATS] = {};
    long cpu_step_cat_draws_[CPU_CATS] = {};
    // The GL calls the state setters actually issue (the caches in gpu_gl.cpp
    // mean a call site is not a GL call).  One counter a class, per category.
    enum GlCall { GL_BIND = 0, GL_UNIF, GL_PROG, GL_VIEW, GL_ATTR, GL_CALLS };
    unsigned long long gl_calls_[CPU_CATS][GL_CALLS] = {};
    unsigned long long cpu_step_gl_calls_[CPU_CATS][GL_CALLS] = {};
    // Inline so the default path is the shipped gl* call plus one predictable
    // branch: the instrumented build must not cost the unprofiled run anything
    // (measured before this change: +0.5-1.3% wall, 2026-12-01).
    // setup is split into the GL calls and everything else (engine maths and
    // the string/key work): the wrappers time their own gl* call, and the
    // residual is what the report calls "math+str".
    unsigned long long cpu_cat_gl_ns_[CPU_CATS] = {};
    unsigned long long cpu_step_cat_gl_ns_[CPU_CATS] = {};
    void viewport(GLint x, GLint y, GLsizei w, GLsizei h) {
        if (!cpu_prof_on_) { glViewport(x, y, w, h); return; }
        const unsigned long long t0 = cpu_ns_now();
        glViewport(x, y, w, h);
        cpu_cat_gl_ns_[cpu_cat_] += cpu_ns_now() - t0;
        ++gl_calls_[cpu_cat_][GL_VIEW];
    }
    void uniform1f(GLint loc, GLfloat v) {
        if (!cpu_prof_on_) { glUniform1f(loc, v); return; }
        const unsigned long long t0 = cpu_ns_now();
        glUniform1f(loc, v);
        cpu_cat_gl_ns_[cpu_cat_] += cpu_ns_now() - t0;
        ++gl_calls_[cpu_cat_][GL_UNIF];
    }
    void uniform1i(GLint loc, GLint v) {
        if (!cpu_prof_on_) { glUniform1i(loc, v); return; }
        const unsigned long long t0 = cpu_ns_now();
        glUniform1i(loc, v);
        cpu_cat_gl_ns_[cpu_cat_] += cpu_ns_now() - t0;
        ++gl_calls_[cpu_cat_][GL_UNIF];
    }
    void uniform2f(GLint loc, GLfloat a, GLfloat b) {
        if (!cpu_prof_on_) { glUniform2f(loc, a, b); return; }
        const unsigned long long t0 = cpu_ns_now();
        glUniform2f(loc, a, b);
        cpu_cat_gl_ns_[cpu_cat_] += cpu_ns_now() - t0;
        ++gl_calls_[cpu_cat_][GL_UNIF];
    }
    long syncs_ = 0;
    void note_sync() { ++syncs_; }
    GLint aloc(GLuint prog, const char* name);
    void bind_tex(int unit, GLuint tex);
    // Force unit 0 active and bind, for a glTexSubImage2D upload.
    void bind_upload_tex(GLuint tex);
    // What unit `u` currently holds (debugging a stale binding).
    static GLuint bound_tex(int u);
    void bind_fbo(GLuint fbo);
    void use_program(GLuint prog);
    void set_sampler(GLuint prog, const char* name, int unit);
    void setup_attrib(GLuint prog);
    bool attrib_ready_ = false;
    GLint attrib_p_ = -1;
    unordered_map<GLuint, vector<ULocRec>> aloc_cache_;
    bool logits_packed_ = false;
    GLuint aloc_prog_ = 0;
    vector<ULocRec>* aloc_tab_ = nullptr;
    struct SampRec { const char* name; int unit; };
    unordered_map<GLuint, vector<SampRec>> sampler_set_;
    // The per-program vector for the program used last; a draw sets several
    // samplers on one program, so this removes the repeated hash lookup.
    GLuint sampler_prog_ = 0;
    vector<SampRec>* sampler_tab_ = nullptr;
    unordered_map<int, GLuint> input_textures_;
    unordered_map<int, Target> targets_;
    Target logits_target_;
    Target candidate_target_;
    // Greedy argmax reduction: chunk winners, group winners, tile winners.
    Target argmax_chunk_, argmax_group_, argmax_tile_;
    Target sum_target_;
    Target ffn_a_, ffn_b_, ffn_h_, ffn_ab_;
    // The BiCrossGate FFN's scratch: the two activated halves, the gate matvec
    // output and the up-projection it multiplies.  Registered in
    // reset_targets() like every other member (gate/check_target_reset.sh).
    Target bic_ac_, bic_g_, bic_up_, bic_m_, bic_q_;
    Target ffn_ab_a_, ffn_ab_b_, ffn_h_a_, ffn_h_b_, ffn_hm_;
    Target ln_stat_;   // v5: row 0 (mean, sd)*2^-k, row 1 k
    Target ln_partial_; // v5: 64 lanes, sum(x) then sum(x^2), f32 bit-cast
    Target qkv_biased_;  // v5: the biased qkv, swapped with qkv_target_
    Target cross_q_target_;  // v5: dedicated dim/2 cross-attention Q target
    Target qkv_target_, att_scores_, att_stats_, att_probs_, att_out_, qrot_target_, qscale_target_;
    // v5 scratch (session_encdec.cpp): the LN output, r, the FFN hidden, one matvec
    // output.  Owned here so release_scene()/reset_targets() cover them.
    Target cd_a_, cd_b_, cd_c_, cd_d_;
public:
    Target& cd_a() { return cd_a_; }
    Target& cd_b() { return cd_b_; }
    Target& cd_c() { return cd_c_; }
    Target& cd_d() { return cd_d_; }
private:
    // v5 encoder batched attention planes: staged rotated Q (dim/2 x n) when
    // ATTB_SERIAL / !enc_front_batch_ok(), the batched score grid
    // (seq/2 x heads*n), and per-position activation-stream row targets.
    Target qrot_batch_, scores_batch_;
    vector<Target> v5_h_;
    // Tier 2 full-layer 2D height-batched prefill (PREFILL_2D=2|4|8).
    Target p2d_h_a_, p2d_h_b_;
    Target p2d_rms_part_, p2d_rms_stat_, p2d_xb_;
    Target p2d_qkv_, p2d_qscale_, p2d_qrot_, p2d_scores_, p2d_stats_, p2d_att_out_;
    // Long context + 2D prefill: a batch lives inside one KV slice, but the
    // attention it runs scans every slice up to its own, so those passes need a
    // grid, a (max,sum) pair and a value partial a slice -- one row a query --
    // and a folded per-row max.  A one-slice session keeps using the three
    // single targets above.
    vector<Target> p2d_score_parts_, p2d_stats_parts_, p2d_v_parts_;
    Target p2d_stats_gmax_;
    // The 2D value fold's ping-pong pair, used only when there are more slices
    // than texture units (the one-row fold's rule, one row a query).
    Target p2d_v_fold_tmp_, p2d_v_fold_tmp2_;
    Target p2d_ffn_a_, p2d_ffn_b_;
    Target p2d_t3_a_, p2d_t3_b_;
    // The MoE 2D prefill's reordered scratch (PREFILL_2D on a routed model):
    // `hc_a`/`hc_b` hold the residual stream with the batch's rows grouped by
    // expert (and ping-pong through the two FFN chunks' adds), `bf_c` the FFN
    // input in the same order, and `router` the batch's router logits (one row
    // an expert, read back to route on the host).
    Target p2d_hc_a_, p2d_hc_b_, p2d_bf_c_, p2d_router_;
    // The hybrid (LFM2) conv block in 2D (PREFILL_2D): the three in_proj row
    // slices (B, C, x), the gate B*x whose rows are the layer's x[pos0..], the
    // convolution's result, and the second gate C*cv.
    Target p2d_conv_b_, p2d_conv_c_, p2d_conv_x_, p2d_conv_g_, p2d_conv_cv_, p2d_conv_y_;
    Target p2d_bic_q_, p2d_bic_ac_, p2d_bic_g_, p2d_bic_m_, p2d_bic_up_;
    // Haidass 2.0: Canon depthwise QKV conv state, per-head attention gate, and
    // host N-gram delta upload targets.
    vector<Target> canon_state_;            // [layer*3 + slot]
    Target head_gate_target_, p2d_head_gate_, p2d_qkv_raw_;
    Target ngram_delta_t_, p2d_ngram_delta_t_;
    Target& canon_slot(int layer, int slot) { return canon_state_[(size_t)layer * 3 + slot]; }
    // 8-bit KV: one per-head V step texel per position, one plane per layer.
    vector<Target> vs_targets_;
    vector<Target> kv_cache_;
    // Long context (docs/long-context.md): the sequence is split into `att_nseg_`
    // textures of at most `att_seg_` positions each, so the KV cache, the rope
    // table, the V step planes and the score grid all stop at the driver's
    // limit.  `att_nseg_ == 1` is the shipped single-texture layout.
    int att_nseg_ = 1, att_seg_ = 0;
    vector<Target> kv_parts_, vs_parts_;    // [layer * nseg + k]
    vector<GLuint> rope_parts_;             // [k]
    vector<Target> score_parts_;            // [k]
    vector<Target> stats_parts_;            // [k] (nseg > 1 only)
    vector<Target> v_parts_;                // [k] (nseg > 1 only)
    // The folded per-head max, one I24_1 texel a head (docs/long-context.md).
    Target stats_gmax_;
    // The value fold's ping-pong pair, used only when there are more
    // slices than texture units (docs/long-context.md).
    Target v_fold_tmp_, v_fold_tmp2_;
    Target& kv_part(int layer, int k) { return kv_parts_[(size_t)layer * att_nseg_ + k]; }
    Target& vs_part(int layer, int k) { return vs_parts_[(size_t)layer * att_nseg_ + k]; }
    // The segment a position lives in, and its offset inside it.
    int seg_of(int pos) const { return att_seg_ > 0 ? pos / att_seg_ : 0; }
    int seg_off(int pos) const { return att_seg_ > 0 ? pos - (pos / att_seg_) * att_seg_ : pos; }
    // True when this position needs the generic (multi-segment) path.
    bool seg_split() const { return att_nseg_ > 1; }
    void bind_seg(int base_unit, const char* base, const std::vector<GLuint>& tex, GLuint prog);
    // QKV_R3: bind the qkv plane under `name` and, when the plane is the
    // three-row one, its depth attachment under `name` + "D" at `depth_unit`.
    // One helper because four shaders read the plane and each of them must
    // bind the same two textures, on the units its own program declares.
    void bind_qkv_plane(GLuint prog, const char* name, int unit, int depth_unit);
    Target hidden_a_, hidden_b_, xb_, xbf_, xf_, rms_stats_, rms_partial_, ffn_pair_a_, ffn_pair_b_;
    // ---- MMAD LoRA runtime (gpu_lora.cpp) -------------------------------
    struct LoraGroup {
        int nmod = 0;
        int target[3] = {0, 0, 0};
        int rank[3] = {0, 0, 0};
        float scale[3] = {0.0f, 0.0f, 0.0f};
        int cols = 0, total_rank = 0;
        int b_w = 0, b_h = 0;
        float a_scale = 1.0f, b_scale = 1.0f;
        GLuint a_tex = 0, b_tex = 0;
    };
    struct LoraLayer {
        unsigned mask = 0;   // bit t set when target t (0..6) is present
        LoraGroup qkv, gate_up, o, down;
    };
    bool lora_active_ = false;
    bool lora_ffn_serial_ = false;
    XFormat lora_fmt_ = XFormat::F32;
    int lora_dim_ = 0, lora_hidden_ = 0, lora_kv_ = 0;
    std::vector<LoraLayer> lora_layers_;
    std::vector<GLuint> lora_tex_;
    Target lora_h_, lora_res_, lora_qkv_, lora_ffn_ab_;
    Target p2d_lora_h_, p2d_lora_qkv_, p2d_lora_g_, p2d_lora_u_, p2d_lora_tmp_;
    bool layer_fast_finish_ = false;
    bool res_pack_ = false;   // residual stream holds two int16 per texel
    bool res_h2_ = false;     // T3_H2: residual + FFN intermediates stored in H=2 interleaved layout
    XFormat act_fmt_ = XFormat::I16_2;
    // A *projection*'s output (the single-value matvec store; the pair
    // kernels keep their packed q16).  PROJ=i24 (default) | f32.
    XFormat proj_fmt_ = XFormat::I24_1;
public:
    XFormat act_fmt() const { return act_fmt_; }
    // The attention's resolved geometry.  A scan bound is the first thing to
    // check when a pass costs 20x the same pass on another model.
    void att_geometry_line() const;
    XFormat res_fmt() const { return res_fmt_; }
private:  // matvec input (qkv/wo/gate/logits)
    XFormat ffn_fmt_ = XFormat::I16_2;  // FFN hidden state (w2 input)
    XFormat res_fmt_ = XFormat::I16_1;  // residual stream layout
    GLuint hidden_in_ = 0;
    int hidden_in_w_ = 0;
    int hidden_in_h_ = 0;
    vector<GLuint> rms_att_tex_, rms_ffn_tex_;
    GLuint rms_final_tex_ = 0;
    GLuint rope_tex_ = 0;
    int att_dim_ = 0, att_kv_dim_ = 0, att_heads_ = 0, att_kv_heads_ = 0;
    int att_head_dim_ = 0, att_seq_ = 0;
    // Bumped by init_attention; the attention integer program keys include it,
    // so a model swap cannot reuse a program built from another config.
    uint64_t att_cfg_epoch_ = 0;
    bool att_rope_half_ = false;
    bool att_qk_norm_ = false;
    bool att_qkv_pair_ = false;  // qkv target holds two q16 per texel
    bool att_qkv_unpaired_ = false;  // true if qkv used unpaired stripped matvec
    // QKV_R3: the qkv target holds three q16 rows a texel's fragment -- .rg,
    // .ba and the depth store -- so its width is (rows + 2)/3 and every reader
    // that samples it goes through qkv_read's triple form.  Decided once, in
    // init_attention, because the target's attachments are chosen there and
    // every program's text depends on it.
    bool att_qkv_triple_ = false;
    Target qkv_lane_stale_;   // QKV_R3_STALE: a depth plane the live draw never writes
    // The KV cache's layout: codec, values a texel, row width, grid and the
    // 8-bit per-head V grid.  Built once from `KV` in init_attention; this is
    // the only place those facts live.
    KvLayout kv_;
    int rms_eps_ = 1e-5f;
    // A container that states an epsilon makes the shader read a uniform; one
    // that does not keeps the literal 1e-5, because turning a constant into a
    // uniform is *not* a no-op on this driver (measured: PPL 270.3170 ->
    // 269.9303 with eps numerically identical).
    bool rms_eps_stated_ = false;
    // v5: the block has no rotation; its positions are a table added to the
    // embedding (AttnConfig::rope_none, which emits #define NOROPE).
    bool att_rope_none_ = false;
    int att_rope_dim_ = 0;
    float att_qk_eps_ = 1e-6f;
    bool att_has_canon_ = false;
    bool att_value_residual_ = false;
    bool att_head_gate_ = false;
    bool att_head_gate_fused_ = false;
    vector<float> att_head_gate_scale_;
    vector<float> att_value_mix_;
    vector<GLuint> canon_w_tex_;
    vector<uint8_t> canon_cur_;
    int canon_w_ = 0;
    GLuint att_qkv_bias_ = 0;   // v5: q/k/v bias for the next qkv draw
    bool att_causal_ = true;    // v5: false for the encoder's bidirectional pass
    float att_score_scale_ = 1024.0f;   // ATT_SCALE: score/(max) grid
    float att_sum_scale_ = 32.0f;       // ATT_SUM_SCALE: exp-sum grid (linear)
    bool att_sum_log_ = false;          // ATT_SUM=log2: sum stored as log2
    int max_target_dim_ = 0;
    int max_tex_units_ = 8;
    vector<GLuint> q_norm_tex_, k_norm_tex_;
    std::unordered_map<uint64_t, GLuint> merged_ws_tex_;
    GLuint merged_row_scale_tex(const Mat& a, const Mat& b);
    GLuint vbo_ = 0;
    Target probe_;
    GLuint probe_zero_tex_ = 0;
    string renderer_;

    // ---- RWKV-7 GPU scene (P6) -------------------------------------------
    // Scratch targets indexed by RwkvTmp; per-layer WKV state / scale ping-pong
    // and token-shift rows; the uploaded constant vectors.  All released by
    // release_scene()/reset_targets() like the conv scene.
    enum RwkvTmp { RT_XN, RT_XN2, RT_XR, RT_XW, RT_XK, RT_XV, RT_XA, RT_XG, RT_X6,
        RT_R, RT_K, RT_KD, RT_V, RT_V2, RT_TW, RT_TW2, RT_TA, RT_TV, RT_TG, RT_TG2, RT_U,
        RT_DECAY, RT_A, RT_G, RT_KK, RT_Y, RT_Y2, RT_CMH, RT_CMH2, RT_CMH3, RT_CMH4,
        RT_U_H2, RT_U2_H2, RT_U3_H2, RT_G_H2, RT_TW_H2, RT_TA_H2, RT_TV_H2, RT_TG_H2,
        RT_R_H2, RT_K_H2, RT_V_H2, RT_V2_H2, RT_VFIRST_H2, RT_DECAY_H2, RT_A_H2,
        RT_RES_H2, RT_RES2_H2,
        RT_CMH_H2, RT_CMH3_H2,
        RT_LNSTAT, RT_GNSTAT, RT_L2STAT, RT_RK, RT_SA,
        RT_DEMOD, RT_DEMOD2,          // the DeepEmbed modulation, H=1 per cm chunk
        RT_DEPROJ_H2, RT_DESS_H2,     // GPU DeepEmbed proj & ss, H=2 (rank/2 x 2)
        RT_DEMOD_H2, RT_DEMOD2_H2,    // the DeepEmbed modulation, H=2 per cm chunk
        RT_RES, RT_RES2, RT_COUNT };
    std::vector<Target> rwkv_tmp_;
    std::vector<Target> rwkv_state_;   // [layer*2 + buf], hs x (heads*hs), bit-cast f32
    std::vector<Target> rwkv_shift_;   // [layer*2 + (0 att, 1 ffn)], dim x 1
    std::vector<GLuint> rwkv_const_;   // per-layer constant textures (RwkvConst)
    Target rwkv_vfirst_;
    // layer-0 input, F32 bit-cast (precise; no fixed-point rounding on embeddings)
    Target rwkv_x0_;
    // The grouped matvecs' read-back block (matvec_rows) and their staging
    // textures, one slot per input so equal lengths cannot collide.
    Target rwkv_mvrows_;
    vector<GLuint> rwkv_in_tex_;
    vector<int> rwkv_in_w_;            // each staging texture's width, in texels
    int rwkv_cur_ = 0;                 // state/scale ping-pong parity, flips per token
    int rwkv_dim_ = 0, rwkv_layers_ = 0, rwkv_heads_ = 0, rwkv_hs_ = 0;
    bool rwkv_have_vfirst_ = false;
    bool rwkv_vfirst_h2_ = false;
    float rwkv_eps_ = 1e-5f;
    bool rwkv_de_gpu_ = false;
    int rwkv_de_rank_ = 0;
    std::vector<Mat> rwkv_de_s1_, rwkv_de_s2a_, rwkv_de_s2b_;
    std::vector<GLuint> rwkv_de_s0a_, rwkv_de_s0b_;
    GLuint rwkv_de_semb_ = 0;
    std::vector<float> rwkv_de_semb_buf_;
    GLuint rwkv_de_ss(int layer, GLuint proj_h2, Target& out);
    enum RwkvConst { RC_LERP, RC_W0, RC_A0, RC_V0, RC_SCALE, RC_ATTNorm,
        RC_ATTNorm2, RC_LNX, RC_CMLERP, RC_COUNT };
    GLuint rwkv_const(int layer, RwkvConst c) const {
        return rwkv_const_[(size_t)layer * RC_COUNT + c];
    }
    Target& rwkv_tmp(RwkvTmp i) { return rwkv_tmp_[i]; }
    // Granular passes (gpu_rwkv.cpp); each writes a pre-sized scratch target.
    GLuint rwkv_mv(const Mat& m, GLuint x, Target& out);
    GLuint rwkv_mv_h2(const Mat& m, GLuint x, Target& out, bool x_h2, int act, float xy = 0.5f, GLuint mod = 0);
    GLuint rwkv_h2_to_h1(GLuint src, Target& out);
    GLuint rwkv_lerp6(GLuint xn, GLuint sh, GLuint lp, Target& out);
    GLuint ln_affine(GLuint x, GLuint wb, Target& out, bool x_h2 = false);
    GLuint rwkv_res_add(GLuint resid, GLuint delta, Target& out);
    GLuint rwkv_res_add_h2(GLuint resid, GLuint delta_h2, Target& out);
    GLuint rwkv_res_add2_h2(GLuint resid, GLuint a_h2, GLuint b_h2, Target& out);
    GLuint rwkv_upload_x0(const std::vector<float>& x0);
    GLuint rwkv_gn(GLuint y, GLuint wb, Target& out);
    GLuint rwkv_lerp(GLuint xn, GLuint sh, GLuint lp, int which, int nrows, Target& out);
    GLuint rwkv_l2(GLuint k, GLuint sc, Target& out, bool k_h2 = false);
    GLuint rwkv_keydelta(GLuint k, GLuint a, GLuint sc, Target& out, bool k_h2 = false, bool a_h2 = false);
    GLuint rwkv_tanh(GLuint x, Target& out);
    GLuint rwkv_sigmoid(GLuint x, GLuint bias, Target& out, int oscale);
    GLuint rwkv_sigmoid_h2(GLuint x_h2, GLuint bias, Target& out, int oscale);
    GLuint rwkv_decay(GLuint u, GLuint w0, Target& out);
    GLuint rwkv_decay_h2(GLuint u_h2, GLuint w0, Target& out);
    GLuint rwkv_vres(GLuint v, GLuint vf, GLuint u, GLuint v0, Target& out);
    GLuint rwkv_vres_h2(GLuint v, GLuint vf, GLuint u_h2, GLuint v0, Target& out, bool v_h2 = false);
    GLuint act_sqrelu(GLuint x, Target& out);
    // The v5 row passes.  `wb` is one texture holding the LayerNorm weight at
    // row 0 and its bias at row 1 (dim-wide each, q16 pairs), which is the same
    // packing the rmsnorm weights use; `bias_add` takes a single such row.
    // The v5 f32 rows, as textures the row passes read: one (w,b) pair a
    // LayerNorm, one row a bias vector, and the position table as rows.  Built
    // after the matrix upload because they come from metadata-sized vectors.

    struct EncdecRows {
        // Each LayerNorm is two one-row textures: `ln1` the weight, `ln1b` the
        // bias.  They were one two-row texture until the format audit: no
        // XFORMAT macro addresses a second row, so that shape forced two
        // hand-written fetches inside a kernel whose neighbours all read like
        // `R1(W, i, TW)`.
        vector<GLuint> ln1, ln1b, ln2, ln2b, ln3, ln3b;
        vector<GLuint> enc_ln1, enc_ln1b, enc_ln2, enc_ln2b;
        vector<GLuint> qkv_b, o_b, cq_b, ck_b, cv_b, co_b, fc1_b, fc2_b;  // [layer]
        vector<GLuint> enc_qkv_b, enc_o_b, enc_fc1_b, enc_fc2_b;          // [enc layer]
        // The fused w2 arm's copy of enc_fc2_b, encoded in the format that
        // arm reads its base in (the activation stream); the plain one is
        // res for the separate bias_add.
        vector<GLuint> enc_fc2_b_rf;                                    // [enc layer]
        vector<GLuint> enc_o_b_rf;                                      // [enc layer]
        vector<GLuint> o_b_rf, co_b_rf, fc2_b_rf;                        // [dec layer]
        GLuint logits_b = 0;
        GLuint pos = 0;
        // Cleared on a release: these are the only handles of this set the
        // ledger deletes *before* anyone reads them back, so `ready` used to sit
        // true over deleted names.  `gate/check_target_reset.sh` cannot see a
        // set that is not `Target`s, which is why it was missing and is now
        // cleared by name in `release_scene()`.
        void clear() {
                ln1.clear(); ln1b.clear(); ln2.clear(); ln2b.clear();
                ln3.clear(); ln3b.clear();
                enc_ln1.clear(); enc_ln1b.clear(); enc_ln2.clear(); enc_ln2b.clear();
                qkv_b.clear(); o_b.clear(); cq_b.clear(); ck_b.clear();
                cv_b.clear(); co_b.clear(); fc1_b.clear(); fc2_b.clear();
                enc_qkv_b.clear(); enc_o_b.clear(); enc_fc1_b.clear(); enc_fc2_b.clear();
                enc_fc2_b_rf.clear();
                enc_o_b_rf.clear();
                o_b_rf.clear(); co_b_rf.clear(); fc2_b_rf.clear();
                logits_b = pos = 0;
        }    } enc_rows_;
    GLuint rwkv_mul(GLuint a, GLuint b, Target& out, int adiv);
    // The same pass at an explicit width: the DeepEmbed modulation multiplies
    // the channel-mix hidden, which is the FFN width (or one chunk of it), not
    // the model's dim.
    GLuint rwkv_mul_w(GLuint a, GLuint b, Target& out, int width, int adiv = 0);
    GLuint rwkv_rk(GLuint k, GLuint r, GLuint sc, GLuint v, GLuint y, Target& out,
                   GLuint gate = 0, bool gate_h2 = false, bool r_h2 = false, bool v_h2 = false);
    GLuint rwkv_wkv(int layer, GLuint r, GLuint k, GLuint v, GLuint a, GLuint kk,
                    GLuint decay, Target& out,
                    bool r_h2 = false, bool dc_h2 = false, bool v_h2 = false, bool a_h2 = false);
    void rwkv_copy(GLuint src, Target& dst);
    void draw_row(GLuint prog, int w, int h = 1);


    void init_egl();

    void init_gl();

    static GLuint compile_shader(GLenum type, const string& src);
    static bool shader_time_on();
    static double shader_time_ms();

    static GLuint link_program(const string& fs);
    void check_program_runs(GLuint p, const string& key);

    static GLuint make_texture(int w, int h, const void* data);
    // INT4 matrices as 4-bit texels (Q4_FMT=rgba4): same bytes, twice the
    // width, four weights per texel.  Measured on the board 2026-11-14:
    // accepted, exact, and the sample lands in reverse column order (GL packs
    // R into the most significant nibble).
    static GLuint make_q4_texture(int w, int h, const void* data);

    static GLuint make_q24_texture(const vector<float>& x, float scale);

    static GLuint make_q16_texture(const vector<float>& x);
    static GLuint make_q16_pair_texture(const vector<float>& x);

    // depth = true also attaches a DEPTH_COMPONENT24 texture of the same size
    // (the third lane of the logits plane).  The depth attachment is free; what
    // is not free is a depth clear, which no caller here does (every fragment
    // writes every texel it owns).
    Target make_target(int w, int h, bool depth = false);
    // The DEPTH_COMPONENT24 texture a depth-carrying target attaches; it is in
    // the scene ledger, so release_scene() owns it.
    GLuint make_depth_texture(int w, int h);

    Target& target_for(int rows);

    GLuint upload_activations(const vector<float>& x);






    // q4: one RGBA8 texel holds 8 nibbles; load it once and unroll all 8.


    // w1 row r and w3 row r in one fragment, sharing the activation decode.


    // SwiGLU over the paired gate: (gate, up) already share a texel.




    // Two residual rows per fragment: rows 2t/2t+1 share one activation decode
    // and one residual fetch, and are written back as two int16 in one texel.





    // q4 + residual: same 8-nibble unroll, but output must stay q16.
















    void layer_finish(const char* skip_env = nullptr);

    void att_finish();



    // qk-norm factor per head: was recomputed inside every score fragment.


    // Rotated + normed q, one fragment per (head, dim); position-only work.










    void kv_rope_write(int layer, int pos);

    void kv_vscale(int layer, int pos);

    // `kv` overrides the KV plane the pass reads; 0 means `kv_cache_[layer]`.
    // v5's cross-attention keeps its K/V in a plane of its own, built once by
    // `encdec_encode`, and the decoder runs these passes against it with no host
    // round trip.
    void att_scores(int layer, int pos, GLuint kv = 0, const Target* q_override = nullptr);

    void att_stats(int pos);
    // The multi-segment (max, sum) fold (docs/long-context.md).
    void att_stats_fold(bool final);
    // The multi-segment value sum (docs/long-context.md).
    void att_v_fold();
    // The multi-segment value sum (docs/long-context.md).

    void att_probs(int pos);

    void att_v(int layer, int pos, GLuint kv = 0);
    void att_qkv_draw_2d(const Mat& qkv, GLuint x, int H, int n);
    void kv_vscale_2d(int layer, int pos0, int n, int H);
    void kv_rope_write_2d(int layer, int pos0, int n, int H);
    void att_scores_2d(int layer, int pos0, int n, int H);
    void att_stats_2d(int pos0, int n, int H);
    void att_v_2d(int layer, int pos0, int n, int H);
    // The per-slice 2D planes: the score grid, the (max,sum) pair and the value
    // partial of slice k, all one row a query (docs/long-context.md §6).
    Target& p2d_score_part(int k, int H);
    Target& p2d_stats_part(int k, int H);
    Target& p2d_v_part(int k, int H);
    // The H-row forms of the two folds: `used` slices of `rows` queries each.
    void att_stats_fold_2d(int used, int rows, bool final);
    void att_v_fold_2d(int used, int rows, int H, int w);
    GLuint ffn_pair_swiglu_chunk_2d(const Mat& w1, const Mat& w3, GLuint x, int rows,
                                    int H, int n, Target& out, int hs, int row0 = 0);

    // Parallel sum of squares: the serial version is one fragment looping DIM
    // times, so every iteration pays full texture latency (~3.5 ms per call).
    // Splitting it over RMS_PARTIALS fragments cuts the serial chain by 32x.
    static const int RMS_PARTIALS = 32;









    void draw(const Mat& m, GLuint x, Target& t, int row = 0);

    vector<int32_t> read_i32(Target& t, int w, int h);
    // The depth attachment, as the 24-bit integers the driver stores.  Mesa
    // returns them in the high three bytes of the word on both machines
    // measured (probes/store_ceiling_probe), so the low 24 bits are normalised
    // here and no caller has to know.
    vector<uint32_t> read_depth(Target& t, int w, int h);
    // A readback of the projection store: f32 reads the floats, i24 the
    // offset-binary layout at 1/256 (what read_i32 decodes).
    vector<float> read_proj(Target& t, int w, int h);
    // One row of it, starting at `y` (the group bisect's per-row arm).
    vector<int32_t> read_i32_rows(Target& t, int w, int y, int h);
};

// Shared stage profiler for LAYER_PROFILE=1 (+ PERFCNT=1 / PC_TMU=1).
// Used by encdec, RWKV fused decode, and RWKV batched prefill so all
// architectures emit the same PROF line format.
struct ProfLap {
    GPU& g;
    bool prof;
    bool counters;
    bool armed = false;
    bool want_tmu = false;
    Clock::time_point pt = Clock::now();
    long draws = 0;
    ProfLap(GPU& gg, bool p, bool c) : g(gg), prof(p), counters(c) {
        if (!prof) return;
        want_tmu = std::getenv("PC_TMU") != nullptr;
        draws = (long)g.draws();
        if (counters) { g.pc_stage_begin(); armed = true; }
    }
    ~ProfLap() {
        if (counters && armed) {
            unsigned long long i, f, e, q, t;
            g.pc_stage_end(i, f, e, q, t);
            armed = false;
        }
    }
    void mark(const char* name, int l, bool rearm = true) {
        if (!prof) return;
        g.sync();
        auto now = Clock::now();
        const long d = (long)g.draws();
        const double ms = elapsed_ms(pt, now);
        unsigned long long idle = 0, frag = 0, exec = 0, quads = 0, tmu = 0;
        bool have = false;
        if (counters && armed) {
            have = g.pc_stage_end(idle, frag, exec, quads, tmu);
            armed = false;
        }
        std::fprintf(stderr, "PROF l=%d %s %.4f draws=%ld", l, name, ms, d - draws);
        if (have) {
            const double to_ms = 1.0 / (GPU::pc_qpus() * (double)GPU::pc_mhz() * 1000.0);
            const double gpu_ms = (double)frag * to_ms;
            std::fprintf(stderr, " gpu=%.4f (%d%%) exec=%.4f idle=%.4f quads=%llu",
                         gpu_ms, ms > 0 ? (int)(100.0 * gpu_ms / ms) : 0,
                         (double)exec * to_ms, (double)idle * to_ms, quads);
            if (want_tmu) std::fprintf(stderr, " tmu=%.4f", (double)tmu * to_ms);
        }
        std::fprintf(stderr, "\n");
        if (counters && rearm) { g.pc_stage_begin(); armed = true; }
        draws = d;
        pt = now;
    }
};
