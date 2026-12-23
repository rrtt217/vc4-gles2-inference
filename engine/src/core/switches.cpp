// The switch registry: see switches.h for why it exists and what the rules are.
// The table is ordered by axis, then by name; `--dump-switches` prints it in
// that order, and docs/test-hooks.md documents the same names in prose.
#include "core/switches.h"

#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using std::map;
using std::string;

static const SwitchDef kSwitches[] = {
    // ---- Dump: the engine's numbers, written out for an offline oracle ------
    {"T3_EXPAND", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Load,
     "expand a 2-bit body to the q8 values it stands for at load time (4x the RAM); the oracle the t3 kernels are diffed against"},
    {"T3_GEOM", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "the 2-bit body's tile geometry as the uploader made it and as the shader reads it -- two machines comparing numbers need this to be the same lines"},
    {"STAGE_DUMP", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "per-layer xb/att/x1/xbf/hid/hidA as q16 texels (the pair path adds x1b/p2in/p2part)"},
    {"BICROSS_DUMP", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Dump,
     "the BiCrossGate FFN's per-stage values (bicq/bicac/bicg/bicup/bichid), each in the format it is stored in -- the only way to bisect a block whose three kernels feed each other"},
    {"BICROSS_FUSE", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Ffn,
     "the BiCrossGate FFN's gate store folded into the up matvec (default on); BICROSS_FUSE=0 restores the mul2 pass"},
    {"HIDDEN_DUMP", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "the same for the layer output on the GPU path"},
    {"DUMP_F32", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "dump rows as raw IEEE bits instead of q16 texels"},
    {"CHAT_DUMP", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Dump,
     "the rendered prompt on stderr, segment by segment"},
    {"CHAT_CACHE", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "the cache split of every model call (cached / prefill / prompt)"},
    {"QKV_DUMP", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "hash every qkv matvec row; 2 also prints the first two"},
    {"ATT_DUMP", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "the score/softmax integers at one position, for check_att.py"},
    {"FFN_DUMP", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "the first 8 texels of layer 0's gate output"},
    {"LOGITS_OUT", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "float32 logits after prefill, for cmp_logits.py"},
    {"TOKENS_OUT", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "prompt and generated token ids (int32)"},
    {"PPL_DUMP", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "one `pos token nll window window_pos` line per scored token (window_pos is the position inside the window, i.e. the context length; a 3-column dump from an older binary is still read)"},
    {"PPL_STRIDE", "", SwKind::Str, "", SwStatus::Permanent, SwAxis::Dump,
     "window stride for --ppl (0 restores the cold pre-2026-11-12 windows)"},
    {"PPL_STREAM", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Rwkv,
     "with --ppl on RWKV: score the whole file in one continuous recurrent pass without SEQ window resets (one step a token, so it never exercises RWKV_PREFILL's batched matvecs)"},
    {"MODEL_DUMP", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "the parsed container metadata, right after load"},
    {"MMCF_DEBUG", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "per-tensor detail while walking the container table"},
    {"MOE_DUMP", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "the route of every MoE layer/position"},
    {"MOE_FIXED", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "pin every MoE layer to one expert and skip the router (a different model)"},
    {"RWKV_DUMP", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Dump,
     "the RWKV block's per-layer peaks (state/residual/sqrelu rails)"},
    {"CONV_DEBUG", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "the LFM2 conv block's stages for layer 0"},
    {"PASS_DUP", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "replay one fixed per-token pass (embed, rms_att, rms_ffn, logits); dup_env()"},
    {"MATVEC_DUP", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "replay one weight-matrix pass per layer (wo,ffn,w2 or all); dup_env()"},
    {"ARGMAX_DUMP", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "with the greedy fast path, print the chunk winners"},
    {"SHADER_SRC", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "print the GLSL of every program whose key contains the substring"},
    {"KG_TRACE", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Dump,
     "print the KMatvec spec of every kernel the generator is asked for (one KGSPEC line each)"},
    {"PROG_CACHE", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "cache the vocabulary pair-logits program by its builder key, so the tiles of one head stop regenerating and re-hashing the same GLSL text; off is the shipped path"},
    {"GLSL_DUMP", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "write every program this run builds to <dir>/<key>.glsl: the seed for a kernel experiment"},
    {"GLSL_OVERRIDE", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "compile <file> for <key>, one or more <key>=<file>[,<key>=<file>...]; a key that never builds is named at exit"},
    {"PLAN_DUMP", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Dump,
     "print the compiled ExecPlan op list and Tier 1/2 lowering at session setup"},

    // ---- Probe: what one pass costs ----------------------------------------
    {"TEX_LIMIT", "", SwKind::Int, "0..16384", SwStatus::Probe, SwAxis::Probe,
     "lower the GL target limit every seq-sized texture is checked against (0 = the driver's); the board's 2048, on a machine that has more"},
    {"SHADER_TIME", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "STARTUP phase marks and one line per program"},
    {"TIMING", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Probe,
     "prefill and decode timings to stderr"},
    {"UPLOAD_TIME", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Probe,
     "upload wall time and the per-texture breakdown"},
    {"UPLOAD_SYNC", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "one glFinish per texture upload (the pre-batch form), for an A/B"},
    {"UPLOAD_PREFETCH", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "read the next matrix ahead of its upload (on unless set to 0)"},
    {"DRAWCOUNT", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Probe,
     "draws per decoded token"},
    {"SYNCCOUNT", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Probe,
     "host <-> GPU synchronisations per decoded token"},
    {"PROFILE_CPU", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "per-step CPU split: time inside glDrawArrays vs inside the family scopes (matvec/attn/ffn/rms/logits), plus a per-family table at the end; off issues exactly the same GL calls"},
    {"LAYER_PROFILE", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "per-pass marks inside a layer"},
    {"BLOCK_PROFILE", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "the attention block's own marks, each closing a hardware-counter region instead of reading a clock: per draw, wall against idle/frag/exec/tmu/quads, so which neighbour the QPU waits for has a name"},
    {"TARGET_LOG", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "at exit, how many targets, textures, depth textures, FBO attachments and reset_targets() calls the run made: a plane rebuilt a draw costs milliseconds and hides in the same bucket as a submit"},
    {"PC_TMU", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "adds waiting-TMU as a fifth hardware counter to the per-stage set; off is the four-counter set the campaign's numbers were taken with, because changing the group's membership moves the totals"},
    {"PERFCNT", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "with LAYER_PROFILE or DUP_PROFILE, add the V3D hardware counters to each mark (gpu/exec/idle/quads)"},
    {"LOGITS_PERFCNT", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "with PERFCNT, the logits pass's own counters (its wall time cannot separate work from waiting)"},
    {"DUP_PROFILE", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "with a *_DUP replay, price the replay itself: wall against gpu cycles"},
    {"ATTN_DUP", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Probe,
     "replay one attention pass; the end-to-end delta is its marginal cost"},
    {"READBACK_TIME", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Probe,
     "the per-token logits finish/read-back time"},
    {"GL_AUDIT", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "the self-sampling audit: each draw's declared sampler units against its own FBO's attachments, one row a (program, unit, plane) plus a summary, so 'no draw samples its own target' is a run and not a reading"},
    {"GL_AUDIT_INJECT", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "with GL_AUDIT, leave the target's colour attachment on a unit the program samples once: the audit's own control, so a clean audit is shown able to fail (the injected draw renders garbage)"},
    {"RWKV_PROFILE", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "the RWKV paths' per-phase timing"},
    {"RWKV_CHUNK_TEST", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Probe,
     "sweep the RWKV channel-mix cut (probe: it moves the numbers)"},

    // ---- Placement: which path runs ----------------------------------------
    {"GPU_LAYER", "", SwKind::Flag, "", SwStatus::Permanent, SwAxis::Place,
     "no-op: the fused GPU layer loop is the only path; GPU_LAYER=0 is refused at startup"},
    {"CONV_SKIP", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Place,
     "the LFM2 conv layers become identity copies"},
    {"NO_SHADER_SELFTEST", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Place,
     "skip the startup shader self-test"},
    {"DRAW_CLEAR", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Place,
     "clear the target before every draw (a correctness oracle, not a setting)"},
    {"MATVEC_STRIP", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Place,
     "override the fragment budget of the matvec draws"},
    {"EGL_PLATFORM_DEVICE", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Place,
     "use EGL_PLATFORM_DEVICE_EXT from eglQueryDevicesEXT (EGL_EXT_platform_device, an EGL_NV_device_cuda device) instead of Mesa's EGL_PLATFORM_SURFACELESS_MESA display"},
    {"ATTN_FUSE", "", SwKind::Flag, "", SwStatus::Permanent, SwAxis::Att,
     "dense decoder: fold the qk-norm scale into the rotated-Q pass (attention 7 draws -> 6).  On since 2026-12-02: -8.8 ms a token, q8 PPL 270.9168 -> 270.2206; =0 restores the two-draw block"},
    {"FFN_MERGE", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Ffn,
     "dense decode: the two chunk FFN pairs collapse to one gate/up draw and one down+residual draw (4 draws -> 2); the merged add keeps the two-draw chain's rounding but the gate/up fuses the swiglu inline, so the arm is PPL 271.8210 against the chunked 272.5036 (Xe, SEQ=768, same greedy); off is the shipped chunked FFN"},
    {"MV_LOOP_STRIP", "", SwKind::Int, "0..4", SwStatus::Probe, SwAxis::Place,
     "column iterations merged per loop step in the generated matvec; 2 (default) splits the loop into two accumulator chains and changes the summation order, so PPL and shader digests are rebaselined on 2 (1 = the old shipped text)"},
    {"MV_LEAN", "", SwKind::Flag, "", SwStatus::Permanent, SwAxis::Place,
     "the generated q8 matvec body's two 2026-12-02 rewrites, on by default since 2026-12-02 (MV_LEAN=0 restores the non-lean body): one running float for the texture coordinates (texel-exact, asserted at emit) and the q8 -128 zero point folded into one activation sum (a reassociation, needs the PPL gate); rewrites PairLogits, AddPair, PairSwiglu and PairFused's inline I16_2 bodies only"},
    {"QKV_R3_STALE", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "with QKV_R3, the four readers sample a depth plane the live qkv draw never writes (allocated once, never updated), so their fenced resource set is the pair side's while the decode path is unchanged; a timing arm only, the values it reads are stale by construction"},
    {"QKV_R3", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Place,
     "the qkv projection's third output row: rows 3t and 3t+1 in the colour texel exactly as x_q8_pair_logits_k1 writes them, row 3t+2 in gl_FragDepth through a DEPTH_COMPONENT24 attachment that is never cleared; the four readers (kv_rope_write, kv_vscale, att_qnorm_scale, att_qrot) fetch the lane through a second sampler on the unit their own program declares.  The batch/prefill plane, the v5 bias front, NOROPE, a non-I16_2 activation and a row count that does not divide by 3 keep the shipped pair projection.  Off by default: measured twice, once through a fence bug and once clean, it loses"},
    {"LOGITS_R3", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Place,
     "the logits pass's third lane: three vocabulary rows a fragment, rows 3t and 3t+1 in the colour texel exactly as the pair family writes them and 3t+2 as (q16 + 32768) * 256 / 16777215 in gl_FragDepth, through a DEPTH_COMPONENT24 attachment that is never cleared; a non-I16_2 activation and a per-row scale plane keep the shipped two-row family, and the top-k and argmax reductions fall back to the full read-back because they sample the colour plane; a tile whose row count does not divide by 3 is padded since 2026-12-07 (its phantom rows fetch the last weight texel and are never read); the row-scale plane is refused because a repeated WS fetch inside the matvec loop returns garbage on VC4 from the second tile on (measured, feng q8 2026-12-08), which is why LFM2.5's and BitCPM's --head-dedup heads cannot take the lane; off is the shipped plane"},

    // ---- Act: the activation streams' precision ----------------------------
    // The GPU streams (the uploaded h, the attention output, xb, xbf) are one
    // axis with one value, and it covers what used to be three switches:
    // ACT_FMT (format), ACT8=1 (width) and ACT8=2 (the FFN hidden's width).
    {"ACT", "ACT_FMT", SwKind::Str, "i16|i8|bf16|f32", SwStatus::Permanent, SwAxis::Act,
     "the GPU activation streams' format: i16 q16 grid (default), i8, bf16, or bit-cast f32"},
    {"FFN_HID", "", SwKind::Str, "i16|i8|bf16|f32", SwStatus::Permanent, SwAxis::Act,
     "the FFN hidden stream's format: q16 (default), i8, bf16, or f32 past the q16 rail"},
    {"Q16_DECODE", "", SwKind::Str, "", SwStatus::Permanent, SwAxis::Act,
     "the q16 decode: fast classifies the -32768 rail at 32767.5, exact is integer"},

    // ---- Att: the attention block's own fixed-point ------------------------
    {"ATT_SCORE_GRID", "ATT_SCALE", SwKind::Num, "", SwStatus::Permanent, SwAxis::Att,
     "score/(max) grid: round(score*N), so +-32768/N range and 1/N step (1024)"},
    {"RMS_DUMP", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Dump,
     "prints the 32 rms partial sums as the shader wrote them (RMS_DUMP=<layer> for one layer)"},
    {"RMS_STORE", "", SwKind::Str, "i24|f32", SwStatus::Probe, SwAxis::Act,
     "the rms partial sums: 24-bit fixed point (default, 1/4096 step, pins at a lane sum of 2048) or a bit-cast f32; a residual above ~11 needs f32"},
    {"ENC_FFN_SPLIT", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "v5: keep the encoder FFN's fc2 bias as a separate add (default: folded into w2, one rounding)"},
    {"ENC_WO_SPLIT", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "v5: keep the encoder wo bias as a separate add (default: folded into the add)"},
    {"DEC_BIAS_SPLIT", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Encdec,
     "v5 decoder: keep the wo/cross-o/fc2 biases as separate adds (default: folded)"},
    {"EXP", "ATT_EXP", SwKind::Str, "drv|poly", SwStatus::Probe, SwAxis::Act,
     "every exponential the shaders emit: drv (default) or a portable polynomial; VC4's SFU exp is 20x Xe's error"},
    {"ATT_SUM", "", SwKind::Str, "linear|log2", SwStatus::Permanent, SwAxis::Att,
     "the sum's domain: linear grid (default) or log2(sum)*2048 — a trade, see the doc"},
    {"ATT_SUM_GRID", "ATT_SUM_SCALE", SwKind::Num, "", SwStatus::Permanent, SwAxis::Att,
     "the linear sum grid in the same (max,sum) texel (32 = step 1/32)"},

    // ---- Kv: the KV cache's encoding --------------------------------------
    // One axis, one value.  KV_PACK (bits) and KV_FMT (codec) were its two
    // halves and their interaction was undefined; kRenames maps both.
    {"KV", "", SwKind::Str, "i24|q8|q16|bf16|f32", SwStatus::Permanent, SwAxis::Kv,
     "the KV value encoding (i24 fixed 24-bit, q16/q8 packed, bf16, or f32)"},
    {"KV_GRID", "KV_SCALE", SwKind::Num, "", SwStatus::Permanent, SwAxis::Kv,
     "the fixed-point KV scale (16384 for i24, 2048 for q16, 16 for q8)"},
    {"KV_VSTEP", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Kv,
     "q8 only: a per-head, per-position V grid (buys q4 6% PPL, costs q8 6%)"},
    // ---- Res: the residual stream's format --------------------------------
    {"RES", "RES_FMT", SwKind::Str, "i16|i16_1|i24|bf16|f32", SwStatus::Permanent, SwAxis::Res,
     "residual format: i16 packed pairs (default), i16_1 one a texel, i24, bf16, or f32"},
    {"PROJ", "", SwKind::Str, "i24|f32", SwStatus::Permanent, SwAxis::Act,
     "a projection's output: i24 (default) or f32 (exact, same decode cost, needs ESSL 3.00)"},

    // ---- Ffn: the FFN hidden stream and the finish policy ------------------
    {"FFN_FLUSH", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Ffn,
     "flush policy after the FFN (FFN_FLUSH=0 keeps the default)"},
    {"FFN_SYNC", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Ffn,
     "sync after the FFN's draws"},
    {"FFN_FUSE", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Ffn,
     "the fused gate+swiglu (default on); FFN_FUSE=0 restores the two-pass path.  For INT4 that path exists only in the packed view (Q4_FMT=0): a 4-bit matrix refuses rather than read the wrong texture layout"},
    {"FFN_PAIR", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Ffn,
     "two output rows per FFN fragment (default on); FFN_PAIR=0 disables"},
    {"QKV_PAIR", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Act,
     "two qkv rows per fragment (int8 only, default on); QKV_PAIR=0 disables"},
    {"FFN_SW_INLINE", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Ffn,
     "FFN_SW_INLINE=0 restores the generic X4Q activation decode in the swiglu"},
    {"Q8AP_INLINE", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Ffn,
     "Q8AP_INLINE=0 restores the generic X4Q activation decode"},
    {"LAYER_SAFE_FINISH", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Ffn,
     "restore the fully-finished GPU layer path"},
    {"FORCE_GLFINISH", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Ffn,
     "force the VC4 finish path on other drivers"},
    {"T3_LEAN", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Ffn,
     "T3 pair kernels hoist row coords and running float x/w coord (default on); T3_LEAN=0 restores the shipped texel-index form"},
    {"T3_DEC", "", SwKind::Str, "xor|sh24|sb", SwStatus::Probe, SwAxis::Ffn,
     "T3 2-bit decode form: xor (default, sign-bit flip + mag mul), sh24 (shift/mask signbit), or sb (shipped signbit)"},
    {"T3_STRIP", "", SwKind::Int, "1..4", SwStatus::Probe, SwAxis::Ffn,
     "loop strip factor for T3Pair/T3AddPair (default 2; 4 hits VC4 4 KB icache cliff)"},
    {"T3_FUSE", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Ffn,
     "fused T3PairSwiglu FFN gate (w1+w3+swiglu in one draw, default on); T3_FUSE=0 restores two-pass"},
    {"T3_FFN_STRIP", "", SwKind::Int, "1..4", SwStatus::Probe, SwAxis::Ffn,
     "loop strip factor for fused T3PairSwiglu (default 1; 2 hits VC4 4 KB icache cliff)"},
    {"T3_H2", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Ffn,
     "H=2 interleaved target layout for T3 ffn_gate/w2/wo and rms read (default on); T3_H2=0 restores H=1"},
    {"RES_H2", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Ffn,
     "H=2 interleaved target layout for dense Q4/Q8 ffn_gate/w2/wo and I24_1 residual (default on); RES_H2=0 restores H=1"},
    {"HEAD_H2", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Ffn,
     "H=2 interleaved logits tiles for INT8 and INT4 heads when act_fmt=x16_2 (default on); HEAD_H2=0 restores H=1"},

    // ---- Q4: the 4-bit weight kernels --------------------------------------
    // This axis is where the regime hurt most: 26 arms from the 2026-11-16
    // campaign, most of them a *stage* of one measurement (the pricing arms and
    // the flat-loop variants), all still compiled into the acceptance path.
    {"Q4_WEIGHTS", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Q4,
     "quantize to q4 at load (prefer an offline container: q8 -> q4 loses twice)"},
    {"Q4_SCOPE", "", SwKind::Str, "all|attn|ffn", SwStatus::Probe, SwAxis::Q4,
     "which parts Q4_WEIGHTS converts"},
    {"Q4_FMT", "", SwKind::Str, "rgba4|0", SwStatus::Probe, SwAxis::Q4,
     "bind an INT4 matrix as GL_RGBA4 (dma-buf); Q4_FMT=0 keeps the packed view"},
    {"Q4_SHIFT", "", SwKind::Str, "0|1", SwStatus::Permanent, SwAxis::Q4,
     "Q4_SHIFT=0 forces the float nibble decode instead of the ESSL 3.00 shift"},
    {"Q4_SHIFT_NO_MESA", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Q4,
     "skip the MESA ES 3.00 version override that Q4_SHIFT needs"},
    {"Q4_SHIFT_VERBOSE", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Q4,
     "report the q4 decode choice at startup"},
    {"Q4_IMPORT_CHECK", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Q4,
     "after the first imported q4 surface, verify texel (0,0) end to end"},
    {"Q4_TEX_STATS", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Q4,
     "per texture: dma-buf import or upload, and its logical size"},
    {"Q4_INLINE", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Q4,
     "inline the q4 group decode into the kernel body"},
    {"Q4_LEAN", "", SwKind::Flag, "", SwStatus::Permanent, SwAxis::Q4,
     "the q4 4x4 bodies' coordinate hoist, on by default since 2026-12-03 (Q4_LEAN=0 restores the shipped builder's text byte for byte): a running float for the group, weight and activation coordinates, texel-exact and asserted at emit; the group plane has no zero point, so the q8 -128 fold does not port"},

    {"Q4_W2_FLAT", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Q4,
     "the flat-loop form of the q4 w2/wo matvec-add"},

    // ---- Rwkv: the RWKV-7 layer loop --------------------------------------
    {"RWKV_GPU", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Rwkv,
     "RWKV's fused GPU layer loop (P6), default on; RWKV_GPU=0 restores the CPU serial loop (the numeric reference)"},
    {"RWKV_WKV_CPU", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Rwkv,
     "with RWKV_GPU: the elementwise chain on the GPU, the WKV state on the host"},
    {"RWKV_WKV_ONE", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Rwkv,
     "with RWKV_GPU: run the WKV update in one draw (default on, removes 564 draws/token on 0.1B); RWKV_WKV_ONE=0 restores kDrawCap-split strips"},
    {"RWKV_H2", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Rwkv,
     "with RWKV_GPU: H=2 interleaved INT8 matvecs with fused sqrelu and combined cm add (default on); RWKV_H2=0 restores H=1 matvecs"},
    {"RWKV_CM_H2", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Rwkv,
     "with RWKV_GPU + RWKV_H2: H=2 interleaved channel-mix matvecs with fused sqrelu (and DeepEmbed modulation when active, default on); RWKV_CM_H2=0 forces only channel-mix onto H=1 for A/B attribution"},
    {"RWKV_SHIFT_PP", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Rwkv,
     "with RWKV_GPU: ping-pong the two token-shift copies (default on, removes 24 draws/token); RWKV_SHIFT_PP=0 restores the copy form"},
    {"RWKV_GROUP", "", SwKind::Int, "0..4", SwStatus::Probe, SwAxis::Rwkv,
     "the serial RWKV path's matvec grouping (P7)"},
    {"RWKV_GROUP_CHECK", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Rwkv,
     "with the grouping on, recompute every grouped matvec and compare"},
    {"RWKV_CM_SPLIT", "", SwKind::Int, "", SwStatus::Probe, SwAxis::Rwkv,
     "the RWKV channel-mix cut point (moves the numbers: the add is per chunk)"},
    {"RWKV_PREFILL", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Rwkv,
     "RWKV chunked prefill (P1): one draw per weight over a batch of tokens, default on; RWKV_PREFILL=0 restores the serial per-token prefill (which shares the GPU decode loop's GLSL elementwise chain)"},
    {"RWKV_PREFILL_N", "", SwKind::Int, "", SwStatus::Probe, SwAxis::Rwkv,
     "batch size for RWKV_PREFILL"},
    {"RWKV_PREFILL_STRIP", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Rwkv,
     "fragment budget of one batched prefill draw (default kDrawCap)"},
    {"RWKV_PREFILL_CHECK", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Rwkv,
     "compare every batched matvec row against the serial kernel, in the run"},
    {"RWKV_PREFILL_H2", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Rwkv,
     "RWKV chunked prefill with two output rows a fragment (default on, bit-exact; halves the batched draw's fragments and shares the X fetch); RWKV_PREFILL_H2=0 restores the one-row batch kernel.  The pair body speaks I24_1 only, so it is used only where act_fmt_ is I24_1 -- under RWKV_GPU=0 the one-row body (generated for act_fmt_) runs instead"},
    {"RWKV_DE", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Rwkv,
     "the DeepEmbed channel-mix modulation (default on); RWKV_DE=0 is the ablation that drops the per-token table, which is what proves the table is read at all (the 0.1B container scores PPL 6069 without it against 7.34 with it, docs/rwkv7.md)"},
    {"ADAPTER_ENABLE", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Load,
     "apply a mounted MMAD adapter (rwkv_state initial state or dense LoRA deltas; default on); ADAPTER_ENABLE=0 skips it for the base ablation A/B and accepts a base prefix cache"},
    {"LORA_FMT", "", SwKind::Str, "f32|bf16|q8", SwStatus::Probe, SwAxis::Load,
     "GPU texture packing for dense LoRA A/B weights (default f32; bf16 packs 2 values/texel for 2x lower CMA/fetches, q8 packs 4 int8 values/texel with per-group scale for 4x lower CMA/fetches)"},
    {"RWKV_DE_GPU", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Rwkv,
     "with RWKV_GPU + DeepEmbed: run s1/semb/s2/s0 modulation on GPU textures (default on, 0 mid-layer host syncs); RWKV_DE_GPU=0 restores host sync + de_modulate + upload for A/B attribution"},
    {"DE_CACHE_MB", "", SwKind::Int, "", SwStatus::Probe, SwAxis::Rwkv,
     "the DeepEmbed token-record cache's fixed RAM budget in MiB (default 8, about 680 q8-row tokens); it never grows, so a long prompt cannot turn the table into a second copy of itself"},

    // ---- Prefill ----------------------------------------------------------
    {"PREFILL_REPEAT", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Prefill,
     "replay the prefill n times, for timing"},
    {"PREFILL_2D", "", SwKind::Int, "0|2|4|8", SwStatus::Permanent, SwAxis::Prefill,
     "full-layer 2D height-batched prefill for N positions (default 8; 0 = serial, 2, 4, or 8)"},
    {"PRECOMPILE", "", SwKind::Str, "0|1", SwStatus::Permanent, SwAxis::Prefill,
     "precompile GPU shader programs at startup (default on when PREFILL_2D is active; 0 disables, 1 forces on)"},

    // ---- Encoder-decoder (MMCF v5) ----------------------------------------
    {"ENCDEC_DUMP", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Encdec,
     "print the encoder/decoder stage magnitudes and the first step's argmax"},
    {"ENCDEC_REPEAT", "", SwKind::Int, "", SwStatus::Probe, SwAxis::Encdec,
     "repeat encode+greedy decode n times in one process and report the last (warms shaders and clocks)"},
    {"QROT_COPY", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Encdec,
     "v5: keep the qrot copy draw that NOROPE skips, for the byte-identical A/B"},
    {"XKV_SERIAL", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Encdec,
     "v5 encoder: keep the per-position cross-KV store (default: all rows in two stores)"},
    {"XPROJ_SERIAL", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Encdec,
     "v5 encoder: keep the per-position cross-KV projection (default: one batch matvec a layer)"},
    {"STATS_SERIAL", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Encdec,
     "v5 encoder: keep the per-position stats draw (default: one draw for every query)"},
    {"ATTB_SERIAL", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Encdec,
     "v5 encoder: keep the per-position qkv/KV-write/qrot front (default: one projection plane)"},
    {"VB_BATCH", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Encdec,
     "v5 encoder: one V draw for every query (opt-in; measured ~0.4 s slower than the per-position pass on Pi)"},
    {"LN_SERIAL", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Encdec,
     "v5 encoder: keep the per-position LayerNorm passes (default: split/reduce over a batch plane)"},

    // ---- Load: the container, the memory, the upload ----------------------
    {"MODEL", "", SwKind::Str, "", SwStatus::Permanent, SwAxis::Load,
     "the container to run when --model is absent"},
    {"ADAPTER", "", SwKind::Str, "", SwStatus::Permanent, SwAxis::Load,
     "path to an MMAD v1 adapter (rwkv_state or dense LoRA) to mount at startup (same as --adapter)"},
    {"SEQ", "", SwKind::Str, "", SwStatus::Permanent, SwAxis::Load,
     "override the container's KV cache length (split over several textures past the GL limit)"},
    {"MAX_SEG", "", SwKind::Int, "1..64", SwStatus::Permanent, SwAxis::Load,
     "how many seq-sized textures the context may be split into (16 = 32768 on the board)"},
    {"SEG_DUMP", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Probe,
     "print the attention slice geometry at startup (seq, limit, slice length, count)"},
    {"SEG_CAP", "", SwKind::Int, "0..16384", SwStatus::Probe, SwAxis::Probe,
     "force a smaller attention segment than the driver needs, to A/B the split on a machine that does not need it"},
    {"TOKENIZER", "", SwKind::Str, "", SwStatus::Permanent, SwAxis::Load,
     "override the container's tokenizer blob; nothing warns, leave it unset"},
    {"CHAT_TEMPLATE", "", SwKind::Str, "", SwStatus::Permanent, SwAxis::Load,
     "override the container's embedded chat template with a Jinja file"},
    {"MODEL_BORROW", "", SwKind::Str, "", SwStatus::Permanent, SwAxis::Load,
     "MODEL_BORROW=0 copies the CPU weights instead of borrowing the mapping"},
    {"KEEP_CPU_WEIGHTS", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Load,
     "keep the CPU weights after the upload (debugging only)"},
    {"Q8_LAYERS", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Load,
     "per-layer weight precision mix at load"},
    {"Q8_PARTS", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Load,
     "per-part weight precision mix at load"},
    {"UPLOAD_XOR", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Load,
     "UPLOAD_XOR=0 restores the byte-at-a-time int8 -> uint8 conversion"},

    // ---- Tok: the tokenizer ----------------------------------------------
    {"TOK_NO_PREFIX", "", SwKind::Flag, "", SwStatus::Permanent, SwAxis::Tok,
     "do not force a leading space/prefix before the first token"},
    {"TOK_SPACE_FOLD", "", SwKind::Flag, "", SwStatus::Permanent, SwAxis::Tok,
     "fold the space that SentencePiece prefixes onto the next piece"},

    // ---- Gen: sampling, penalties, stop policy ---------------------------
    {"IGNORE_EOS", "", SwKind::Str, "", SwStatus::Permanent, SwAxis::Gen,
     "keep generating past the stop token"},
    {"BLOCK_MARKERS", "", SwKind::Flag, "", SwStatus::Probe, SwAxis::Gen,
     "mask the <|...|> marker tokens while generating"},
    {"REPETITION_PENALTY", "", SwKind::Str, "", SwStatus::Permanent, SwAxis::Gen,
     "sampler: repetition penalty"},
    {"FREQUENCY_PENALTY", "", SwKind::Str, "", SwStatus::Permanent, SwAxis::Gen,
     "sampler: frequency penalty"},
    {"PRESENCE_PENALTY", "", SwKind::Str, "", SwStatus::Permanent, SwAxis::Gen,
     "sampler: presence penalty"},
    {"NO_REPEAT_NGRAM", "", SwKind::Str, "", SwStatus::Permanent, SwAxis::Gen,
     "sampler: block an n-gram from repeating"},
    {"MIN_P", "", SwKind::Str, "", SwStatus::Permanent, SwAxis::Gen,
     "sampler: min-p cut"},
    {"TOPK_FAST", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Gen,
     "the fast top-k selection path"},
    {"GPU_ARGMAX", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Gen,
     "greedy: reduce the packed q16 logits on the GPU"},
    {"LOGITS_SPLIT", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Gen,
     "unpaired logits rows (a kernel-shape arm of the logits matvec)"},
    {"RMS_FUSED", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Ffn,
     "force the fused rmsnorm reduce"},
    {"RMS_SPLIT", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Ffn,
     "force the split rmsnorm reduce"},

    // ---- Prefix: the disk cache ------------------------------------------
    {"PREFIX_CACHE_RESAVE", "", SwKind::Str, "", SwStatus::Probe, SwAxis::Prefix,
     "write the loaded KV rows back through the save path, to diff the two"},

    // ---- Env: read, but set by the environment ---------------------------
    {"TZ", "", SwKind::Str, "", SwStatus::Permanent, SwAxis::Env,
     "the timezone the tool's date functions render in"},

    // ---- Retired: documented as gone; the source must not read them ------
    // The four q4 4x4-view probes.  Every one of them kept a hand-written body
    // alive after the generator had the same text, so they went when the three
    // shipped 4x4 families were routed to the generator (2026-12-03): the q4
    // matrix showed all 301 format rows byte-identical, the dump entries moved
    // with them and shader_hashes.txt gained one line (205 programs / 10940 B).
    // Q4_ADD_FIX named four arms and none won: res (hoist the residual fetch)
    // cost +3% of fragment time, drop was pricing only (wrong output), pipe
    // (prefetch the next group's P pair) cost +2% ns/weight, and unif (the
    // scale constants hoisted out of the loop) cut 0.4% of the text with no
    // exec change.  Q4_QKV_FLAT was the flat qkv loop: -12.5 ms/token against
    // nested on the board (2026-11-16) and never the default.  Q4_GATE_NESTED
    // was the pre-2026-11-16 nested gate, superseded by the flat 8-wide body
    // and then by the generator's copy of it.  Q4_NOMIN was a pricing arm that
    // dropped the min term (wrong output); the emitter reproduces neither it
    // nor the others.
    {"Q4_ADD_FIX", "", SwKind::Str, "res|drop|pipe|unif", SwStatus::Retired, SwAxis::Retired,
     "dead: four priced arms of the 4x4 residual add (res +3% frag, drop pricing only, pipe +2% ns/wt, unif -0.4% text); the body is the generator's"},
    {"Q4_QKV_FLAT", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "dead: flat qkv loop, -12.5 ms/token against nested on the board; the nested body is the generator's"},
    {"Q4_GATE_NESTED", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "dead: the pre-2026-11-16 nested gate; the flat body is the generator's"},
    {"Q4_NOMIN", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "dead: pricing arm that dropped the min term (wrong output)"},
    // The 2026-11-16 q4 campaign's nine arms.  Each was a stage removal (ONEW,
    // ONEROW, NOOUT, NOP: wrong results on purpose) or a loop shape on the way
    // to the flat 8-wide gate (FLAT, FLAT8, FLAT8M, FLAT8G, FLAT8B), and the
    // flat 8-wide body IS the default now, so the road is the conclusion.  They
    // were deleted on 2026-11-17 (194 lines, shader_hashes.txt unchanged, which
    // is what makes the deletion safe to believe); docs/benchmarks.md keeps
    // what they measured.
    {"Q4_4X4_FLAT", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "dead: the 4-wide flat gate arm; the flat 8-wide body is the default"},
    {"Q4_4X4_FLAT8", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "dead: the flat 8-wide arm; it became the default and the arm was removed"},
    {"Q4_4X4_FLAT8M", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "dead: pricing arm, metadata applied per iteration"},
    {"Q4_4X4_FLAT8G", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "dead: pricing arm, metadata decoded once per group"},
    {"Q4_4X4_FLAT8B", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "dead: the byte-identical candidate; it is the shipped gate now"},
    {"Q4_4X4_ONEW", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "dead: stage-removal arm, one matrix of the 4-bit gate (8.18 -> 6.31 ms)"},
    {"Q4_4X4_ONEROW", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "dead: stage-removal arm, one row of the 4-bit gate (-> 5.71 ms)"},
    {"Q4_4X4_NOOUT", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "dead: stage-removal arm; the driver deletes the kernel, so it measured 0.8 ms"},
    {"Q4_4X4_NOP", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "dead: pricing arm, constant scale/min (84 ms of the gate's 159 on the Pi)"},
    {"ATTN_HOIST", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "dead: the hoisted attention path is mandatory, there is no other score kernel"},
    {"ATTN_FUSE_PROB", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "dead: there is no probability texture to read, att_v fuses the decode"},
    {"LEGACY_Q8", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "dead: gone with the legacy q8 reader (the container states its precision)"},
    {"ROPE_THETA", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "dead: the container carries the rope configuration"},
    {"ROPE_HALF", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "dead: the container carries the rope configuration"},
    {"RMS_CONSUME", "", SwKind::Flag, "", SwStatus::Retired, SwAxis::Retired,
     "2026-12-01 retired: measured a wash (2 draws saved, per-element fetches added; Xe FFN gate 2.5->3.9ms); the consume path is gone"},
    {"ROW2", "", SwKind::Flag, "", SwStatus::Retired, SwAxis::Retired,
     "2026-12-01 retired: 1.53x on the qkv pass, no measurable token gain (paired median +5.5%)"},
    {"Q4_MV4", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "2026-12-03 retired with the packed-nibble q4 builders: it selected the vec4 tap form of matvec_i4_pair_swiglu, and the generator owns that body now (spelled only as it shipped)"},
    {"Q4_NOUNPACK", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "2026-12-03 retired with the packed-nibble q4 builders: it priced the nibble unpack with a constant scale, and the generator spells only the shipped decode"},
    {"Q4_BFAST", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "2026-12-03 retired with the packed-nibble q4 builders: it priced the four byte floors, which the generator now owns"},
    {"Q4_HFAST", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "2026-12-03 retired with the packed-nibble q4 builders: it built the high nibble from the texel, and the generator spells only the shipped byte decode"},
    {"PREFILL_PAIR", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "2026-12-06 retired: slower on Pi Zero VC4 (-5% to -17% on q8 after MV_LOOP_STRIP=2 and MV_LEAN=1), adds ~970 ms shader compile, non-exact on q8 after serial strip/lean; P2 path removed"},
    {"PAIR_WROW", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "2026-12-06 retired with PREFILL_PAIR"},
    {"PAIR_PROFILE", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "2026-12-06 retired with PREFILL_PAIR"},
    {"PREFILL_BATCH", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "2026-12-07 retired: <2% on Pi Zero and missing SEG/FFN_MERGE coverage after PREFILL_2D expanded; group fallback removed"},
    {"GPU_ATTN", "", SwKind::Flag, "", SwStatus::Retired, SwAxis::Retired,
     "2026-12-16 retired with the CPU layer loop: GPU attention with a CPU FFN has no path"},
    {"CPU_FFN", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "2026-12-16 retired with the CPU layer loop and the BiCrossGate CPU oracle"},
    {"GPU_FFN", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "2026-12-16 retired with the CPU layer loop: the fused path always runs the GPU FFN"},
    {"CPU_RMS_GPU", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "2026-12-16 retired with the CPU layer loop"},
    {"CPU_ADD_GPU", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "2026-12-16 retired with the CPU layer loop"},
    {"ACT_CPU", "ACT_F32", SwKind::Str, "q16|f32", SwStatus::Retired, SwAxis::Retired,
     "2026-12-16 retired with the CPU layer loop: the GPU textures are q16 by construction"},
    {"KV8_SIM", "", SwKind::Int, "0..6", SwStatus::Retired, SwAxis::Retired,
     "2026-12-16 retired with the CPU layer loop: it priced an 8-bit KV grid on CPU attention"},
    {"KV8_SIM_SCALE", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "2026-12-16 retired with KV8_SIM"},
    {"KV8_STATS", "", SwKind::Str, "", SwStatus::Retired, SwAxis::Retired,
     "2026-12-16 retired with KV8_SIM"},
};

// The legacy spellings, and what they mean now.  Two kinds live here:
//
//   - a pure respelling keeps its value (RES_FMT=i24_1 -> RES=i24_1), and
//   - a value that the new axis spells differently (KV_PACK=16 -> KV=q16),
//     including the ones that used to set *one half* of an axis (ACT8=1 set the
//     GPU act streams and the FFN hidden; ACT8=2 set only the hidden).
//
// A rewrite only happens when the canonical name is unset: the new spelling
// wins, and the old one says so on stderr instead of quietly overriding it.
static const SwRename kRenames[] = {
    // activation axis
    {"ACT_FMT", "", "ACT", ""},
    {"ACT8", "1", "ACT", "i8"},
    {"ACT8", "1", "FFN_HID", "i8"},
    {"ACT8", "2", "FFN_HID", "i8"},
    {"ACT8", "0", "ACT", "i16"},
    {"ACT8", "0", "FFN_HID", "i16"},
    // residual axis: RES_PACK=0 was the unpacked q16 stream, one value a texel
    {"RES_FMT", "", "RES", ""},
    {"RES_PACK", "0", "RES", "i16_1"},
    // KV axis: the two halves of it
    {"KV_PACK", "0", "KV", "i24"},
    {"KV_PACK", "8", "KV", "q8"},
    {"KV_PACK", "16", "KV", "q16"},
    {"KV_FMT", "", "KV", ""},
    {"KV_SCALE", "", "KV_GRID", ""},
    // attention grids
    {"ATT_SCALE", "", "ATT_SCORE_GRID", ""},
    {"ATT_SUM_SCALE", "", "ATT_SUM_GRID", ""},
};

static const int kSwitchCount = (int) (sizeof(kSwitches) / sizeof(kSwitches[0]));
static const int kRenameCount = (int) (sizeof(kRenames) / sizeof(kRenames[0]));

int sw_count() { return kSwitchCount; }

const SwitchDef& sw_at(int i) {
    if (i < 0 || i >= kSwitchCount) i = 0;
    return kSwitches[i];
}

const char* sw_axis_name(SwAxis a) {
    switch (a) {
        case SwAxis::Dump: return "dump";
        case SwAxis::Probe: return "probe";
        case SwAxis::Place: return "place";
        case SwAxis::Act: return "act";
        case SwAxis::Att: return "att";
        case SwAxis::Kv: return "kv";
        case SwAxis::Res: return "res";
        case SwAxis::Ffn: return "ffn";
        case SwAxis::Q4: return "q4";
        case SwAxis::Rwkv: return "rwkv";
        case SwAxis::Prefill: return "prefill";
        case SwAxis::Encdec: return "encdec";
        case SwAxis::Load: return "load";
        case SwAxis::Tok: return "tok";
        case SwAxis::Gen: return "gen";
        case SwAxis::Prefix: return "prefix";
        case SwAxis::Env: return "env";
        case SwAxis::Retired: return "retired";
    }
    return "?";
}

const char* sw_kind_name(SwKind k) {
    switch (k) {
        case SwKind::Flag: return "flag";
        case SwKind::Int: return "int";
        case SwKind::Num: return "num";
        case SwKind::Str: return "str";
    }
    return "?";
}

const char* sw_status_name(SwStatus s) {
    switch (s) {
        case SwStatus::Permanent: return "permanent";
        case SwStatus::Probe: return "probe";
        case SwStatus::Retired: return "retired";
    }
    return "?";
}

const SwitchDef* sw_find(const char* name) {
    if (!name) return nullptr;
    for (int i = 0; i < kSwitchCount; ++i)
        if (!strcmp(kSwitches[i].name, name)) return &kSwitches[i];
    return nullptr;
}

// "a|b|c" or "lo..hi" -> is `v` one of them?  An empty set means free form,
// which is what most switches are: `MODEL` takes a path, `SEQ` a number.
static bool value_ok(const char* set, const char* v) {
    if (!set || !*set) return true;
    if (const char* dots = strstr(set, "..")) {
        char* end = nullptr;
        const long lo = strtol(set, &end, 10);
        const long hi = strtol(dots + 2, &end, 10);
        char* vEnd = nullptr;
        const long x = strtol(v, &vEnd, 10);
        return vEnd && *vEnd == '\0' && x >= lo && x <= hi;
    }
    const size_t n = strlen(v);
    for (const char* p = set; *p;) {
        const char* q = strchr(p, '|');
        const size_t len = q ? (size_t) (q - p) : strlen(p);
        if (len == n && !strncmp(p, v, n)) return true;
        if (!q) break;
        p = q + 1;
    }
    return false;
}

namespace {
struct Resolved {
    map<string, string> value;   // canonical name -> value (only when set)
    bool inited = false;
};

Resolved g_sw;

// One line per legacy spelling, however many times the engine reads it.
static void warn_rename(const SwRename& r, const char* v) {
    fprintf(stderr,
            "[switch] %s is now %s=%s (the old spelling still works; see "
            "docs/test-hooks.md)\n",
            r.legacy, r.name, (r.becomes && *r.becomes) ? r.becomes : v);
}
}  // namespace

void sw_init() {
    if (g_sw.inited) return;
    g_sw.inited = true;

    // 1. the canonical spellings.
    for (int i = 0; i < kSwitchCount; ++i) {
        const SwitchDef& d = kSwitches[i];
        if (d.status == SwStatus::Retired) continue;
        if (const char* v = getenv(d.name)) g_sw.value[d.name] = v;
        // A pure respelling of the same axis, same values.
        if (!g_sw.value.count(d.name) && d.aliases && *d.aliases) {
            string list(d.aliases);
            for (size_t p = 0; p < list.size();) {
                size_t q = list.find(',', p);
                if (q == string::npos) q = list.size();
                const string alias = list.substr(p, q - p);
                p = q + 1;
                if (alias.empty()) continue;
                if (const char* v = getenv(alias.c_str())) {
                    g_sw.value[d.name] = v;
                    fprintf(stderr, "[switch] %s is now %s (the old spelling "
                                    "still works; see docs/test-hooks.md)\n",
                            alias.c_str(), d.name);
                    break;
                }
            }
        }
    }

    // 2. the legacy value spellings, only where the canonical name is unset.
    for (int i = 0; i < kRenameCount; ++i) {
        const SwRename& r = kRenames[i];
        const char* v = getenv(r.legacy);
        if (!v) continue;
        if (r.value && *r.value && strcmp(v, r.value) != 0) continue;
        if (g_sw.value.count(r.name)) continue;  // the new spelling wins
        const string nv = (r.becomes && *r.becomes) ? string(r.becomes) : string(v);
        g_sw.value[r.name] = nv;
        warn_rename(r, v);
    }

    // 3. a closed set is checked once, for every set switch, before any kernel
    //    reads it: a typo must not fall back to a default (the TOKENIZER lesson).
    for (int i = 0; i < kSwitchCount; ++i) {
        const SwitchDef& d = kSwitches[i];
        auto it = g_sw.value.find(d.name);
        if (it == g_sw.value.end()) continue;
        if (!value_ok(d.values, it->second.c_str())) {
            fprintf(stderr, "switch %s=%s: expected one of %s\n", d.name,
                    it->second.c_str(), d.values);
            exit(2);
        }
    }
}

bool sw_isset(const char* name) {
    sw_init();
    const SwitchDef* d = sw_find(name);
    const char* n = d ? d->name : name;
    return g_sw.value.count(n) != 0;
}

const char* sw_str(const char* name) {
    sw_init();
    const SwitchDef* d = sw_find(name);
    const char* n = d ? d->name : name;
    auto it = g_sw.value.find(n);
    if (it != g_sw.value.end()) return it->second.c_str();
    // an unregistered name still works: the registry is the inventory, not a
    // gatekeeper (docs_check.sh is what keeps the inventory complete).
    if (!d) return getenv(name);
    return nullptr;
}

const char* sw_enum(const char* name) { return sw_str(name); }

bool sw_flag(const char* name) {
    const char* v = sw_str(name);
    return v && strcmp(v, "0") != 0;
}

int sw_int(const char* name, int def) {
    const char* v = sw_str(name);
    return v ? atoi(v) : def;
}

double sw_num(const char* name, double def) {
    const char* v = sw_str(name);
    return v ? atof(v) : def;
}

void sw_dump(FILE* out) {
    sw_init();
    fprintf(out, "# %d switches (%d renames).  `set` is what this environment "
                 "resolved to.\n", kSwitchCount, kRenameCount);
    const char* axis = "";
    for (int i = 0; i < kSwitchCount; ++i) {
        const SwitchDef& d = kSwitches[i];
        const char* a = sw_axis_name(d.axis);
        if (strcmp(a, axis)) {
            fprintf(out, "\n## %s\n", a);
            axis = a;
        }
        auto it = g_sw.value.find(d.name);
        fprintf(out, "%-18s %-9s %-10s %-22s %s\n", d.name, sw_kind_name(d.kind),
                sw_status_name(d.status),
                (d.values && *d.values) ? d.values : "-",
                it != g_sw.value.end() ? ("= " + it->second).c_str() : "");
        fprintf(out, "  %s\n", d.note);
        if (d.aliases && *d.aliases) fprintf(out, "  aliases: %s\n", d.aliases);
    }
}
