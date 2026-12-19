#pragma once

// The generated matvec: a loop body built from a spec, not typed out per variant.
//
// The engine has 122 GLSL builders, 47 of them matvec-ish, and the loop body is
// re-typed in each.  Every axis is therefore a new function and a new byte to
// check: the weight codec, the activation codec, the rows a fragment, the strip
// count K, the output packing and the row expression.  This emitter owns the
// body once and takes the axes as values.
//
// The contract that makes it safe to land next to the shipped kernels: with the
// shipped axis values the emitted text is BYTE-IDENTICAL to the hand written
// builder (test_kernel_gen pins one K=1 golden a family).  A diff is then a new
// axis and not a re-typing.
//
// The emitter is text-only: it reads no environment switch and prints nothing.
// MV_LOOP_STRIP belongs to the caller (gpu_select.cpp); a spec it cannot emit
// returns an empty string, and the caller keeps the shipped builder.
#include <string>

#include "core/xformat.h"

// The weight codec.  Q8 and Q4 are the packed q8/q4 streams, T3 is the 2-bit
// ternary stream and I16 is the unquantised q16 pair stream.  A codec owns its
// decode text; a family owns the shape of the fragment and the store.
enum class KWeightCodec : uint8_t { Q8, Q4, T3, I16 };

enum class KFamily : uint8_t {
    // q8 -- every family carries its codec prefix, so the enum reads as a
    // codec x shape table and no reader has to remember that the unprefixed
    // names meant q8.
    Q8PairLogits,  // two output rows a fragment, one q16 pair written
    // Three output rows a fragment: rows 2t, 2t+1 exactly as the pair family
    // writes them, and the third row as a q16 code in gl_FragDepth -- the
    // fragment's one remaining store (docs/engine-internals.md, "The third
    // lane").  The caller only asks for a tile whose row count divides by 3,
    // and the depth attachment is a property of the target, not of this text.
    Q8TripleLogits,
    // BiCrossGate's up matvec with the gate's projection store folded in: two
    // rows a fragment, one q8 dot each, the swiglu store carrying qz()*g/256.
    // The gate store is a *projection* (proj) read back through x_projdec.
    Q8FfnMulgate,
    I16FfnMulgate,
    Q4FfnMulgate,
    Q4FfnMulgate4,
    Q8PairSwiglu,  // gate + up: two rows, two weight planes, two swiglu pairs
    Q8PairSwishBias,  // two rows, +bias, swish, q16 pair out (v5 FFN)
    Q8PairFused,   // gate + up in one W13 plane: rows r and r+rows a fragment
    Q8Add,         // one row, q16 base plus a packed residual, q16 add store
    Q8AddPair,     // two rows, q16 pair plus a packed residual
    Q8AddXRow,     // one row, the batch context row (X2R), residual add
    Q8SingleRow,   // one row, a projection store (q24 or f32)
    // i16
    I16Row,      // one row, q16 pairs a texel, projection store
    I16Add,      // one row, q16 pairs a texel, residual add
    // q8 batch: matvec_q8's text with the input row from gl_FragCoord.y, one
    // fragment (row r, input b) -- the RWKV chunked prefill and the
    // encoder-decoder cross projection.
    Q8BatchRow,
    // q4 batch: Q4Row / Q4Row4 with the input row from gl_FragCoord.y and
    // variable staging stride xw -- RWKV chunked prefill for q4 and mixed
    // q4+q8 containers.
    Q4BatchRow,
    Q4BatchRow4,
    // t3
    T3Row,        // one row, 2-bit ternary weights, projection store
    T3Add,        // one row, 2-bit ternary weights, residual add
    T3Pair,       // two rows, 2-bit weights, one pair store (all four bytes used)
    T3AddPair,    // two rows, 2-bit weights, pair residual add
    T3PairSwiglu, // two rows, gate(W1)/up(W2) + swiglu in one draw
    // q8, the merged FFN (FFN_MERGE): two chunks in one draw each.  Their main
    // is two chunk loops, not one body per strip step, so they have no K axis
    // (kg_supported refuses strip > 1) and the emitter spells the whole main.
    Q8PairSwigluMerged,  // both FFN gate/up chunk pairs, one draw
    Q8AddPairMerged,     // both down-projection chunks + the residual, one draw
    // q4, the packed-nibble stream (Q4_FMT=0): eight weights a texel, the
    // nibble unpack in the body.
    Q4Row,       // one row, packed nibbles, projection store
    Q4Add,       // one row, packed nibbles, residual add
    Q4Pair,      // one row, two weight planes a fragment (the FFN gate)
    Q4PairSwiglu,   // two rows, gate(W1)/up(W2) + swiglu in one draw
    Q4AddPair,   // two rows, packed residual add
    Q4PairLogits,  // two output rows a fragment, packed nibbles, q16 pair out
    // q4, the GL_RGBA4 weight view (Q4_FMT=rgba4, the default path).  A texel
    // is four 4-bit weights of one row, so a fragment's fetch is two texels an
    // eight-weight step and the sampler does the decode; the group scale plane
    // (P) and the store are the same as the packed families'.
    Q4Add4,      // one row, residual add, 4x4 view (RES unpacked)
    Q4AddPair4,  // two output rows a fragment, residual add, 4x4 view
    Q4PairLogits4,  // two output rows a fragment, 4x4 view, q16 pair out
    Q4PairSwiglu4,  // two rows, gate(W1)/up(W2) folded + swiglu, 4x4 view
    Q4Row4,      // one row, projection store, 4x4 view
};

// What the fragment writes.  It is an axis because families can share a row
// expression and differ only in the store.
enum class KOutPack : uint8_t {
    Q16Pair,     // enc16 pair, .rgba = row 2t then row 2t+1
    PairFused,   // raw q16 pair for rows r and r+rows of a W13 plane
    SwigluPair,  // x_st2(sl(qz(gate)), v1) with the optional HIDSCALE fold
    SwigluU8,    // four swiglu rows, one u8 a row, one RGBA8 texel
    AddQ16,      // x_q16enc_at of (q16 matvec + q16 residual)
    AddRes,      // YST1Q/xs1 of (q16 matvec + residual) for the add families
    Proj,        // x_projenc(q16), the i24/f32 projection store
    // The pair store unchanged in .rgba, plus the third row's q16 code as
    // gl_FragDepth = (clamp(q) + 32768) / 65535.  The read-back decodes
    // round(depth * 65535) - 32768; the 24-bit depth store is what makes that
    // lossless (8 bits of headroom over the 16-bit code).
    Q16PairDepth,
};

struct KMatvec {
    // The axes.  The factories below set the fixed ones; a caller only has to
    // set the values its model varies (act, strip, wrow) and the residual /
    // projection format where the family reads one.
    KFamily family = KFamily::Q8PairLogits;
    KWeightCodec weight = KWeightCodec::Q8;
    XFormat act = XFormat::I16_2;   // activation codec
    XFormat res = XFormat::I16_2;   // residual read
    XFormat out = XFormat::I16_2;   // residual store / projection store
    XFormat proj = XFormat::I24_1;  // q8 SingleRow's projection store
    int rows = 0;
    int cols = 0;
    // The merged FFN's second chunk: the first chunk's rows are `rows`, the
    // second's are here, and the text spells each half with its own row count.
    int rows2 = 0;
    int rows_per_frag = 2;
    int strip = 1;                  // column iterations merged a loop step
    bool wrow = false;              // the per-row scale plane
    bool bias = false;              // AddPair folds the bias plane into the row
    bool fold = false;              // PairSwiglu: fold the q8 -128 into one xsum term
    // The 2026-12-02 audit's two loop-body rewrites, one flag (MV_LEAN):
    //   strength: the column coordinate becomes one running float g advanced
    //     by K/COLS4 a loop step, with the row coordinates hoisted out.  It is
    //     texel-exact -- it fetches the same texels -- and kernel_gen asserts
    //     that at emit time (drift < 0.5 texel of the shipped expression);
    //   zfold: the q8 -128 zero point leaves the weight unpack and becomes one
    //     128*sum(activation) term in the epilogue.  That is a reassociation
    //     of the column sum, so it is a numerics change and needs the PPL gate.
    // Only the four inline I16_2 q8 bodies the runtime runs are rewritten; any
    // other format keeps the shipped text, so the flag is a no-op there.
    bool lean = false;              // the running-float coordinate + the -128 fold, both
    // Q4_LEAN (on by default; Q4_LEAN=0 restores the shipped body): the
    // coordinate half of the q4 4x4 bodies.  The group plane has no zero point,
    // so the q8 -128 fold has no q4 form; what ports is the running float for
    // the group / weight / activation coordinates, which the texel-exactness
    // check licenses the same way.
    bool q4_lean = false;
    bool lowreg = false;            // PairSwiglu: two activation temps, one weight vec4
    // The dA/dB form where the builder has that choice (PairSwiglu, Add,
    // AddPair, Q4Row).  False is registered fallback for those; the families
    // whose builder has no such choice ignore it.
    bool inline_decode = true;
    int hs = 0;                     // PairSwiglu's HIDSCALE exponent
    std::string xrow = "0.5";       // AddPair's normalized X row ("xr" = batch)
    KOutPack pack = KOutPack::Q16Pair;
    // t3 geometry: the tile height in rows and the tiles in the plane.  One
    // tile is the untiled fetch; th is the matrix height when untiled.
    int t3_th = 0;
    int t3_tiles = 1;
    // t3 optimization axes (default off/0 so existing golden tests stay exact):
    //   t3_lean: hoist W row coord + running float g for W and inline I16_2 X.
    //   t3_dec:  0 = signbit (shipped), 1 = xor_mul (XOR sign onto x * mag),
    //            2 = sh24 (signbit with (u<<30..24)&0x80000000u).
    bool t3_lean = false;
    int t3_dec = 0;
    // H=2 interleaved target (pair t at (t/2, t&1)) for VC4 2x2 quad fill.
    bool h2 = false;
    // H=2 interleaved activation input X (for T3AddPair consuming H=2 FFN output).
    bool x_h2 = false;
    // q4 nibble decode: the ES3 bitwise split.  This is driver state, passed by
    // the caller; the emitter never asks the GPU.
    bool q4_shift = false;
    // Tier 2 2D height-batched prefill: read activation (and residual, where
    // applicable) at row ay = (float(int(gl_FragCoord.y)) + 0.5) / xh instead
    // of 0.5.  False keeps the serial text byte-identical.
    bool batched_y = false;
};

// The shipped axes, one factory a family.  A caller that leaves the spec
// untouched gets the K=1 text the hand-written builder emits.
KMatvec kg_q8_pair_logits(int rows, int cols, bool wrow, bool bias = false);
KMatvec kg_q8_pair_swish_bias(int rows, int cols, bool wrow);
// The pair logits with the third row in gl_FragDepth.  rows must be a multiple
// of 3 and the row scale plane is refused (a fragment would need a third scale
// the pair fetches do not carry), so the caller keeps the two-row family for
// those shapes.
KMatvec kg_q8_triple_logits(int rows, int cols, bool wrow);
KMatvec kg_q8_pair_swiglu(int rows, int cols, bool wrow, int hs);
KMatvec kg_q8_pair_swiglu_fold(int rows, int cols, bool wrow, int hs);
KMatvec kg_q8_pair_swiglu_lowreg(int rows, int cols, bool wrow, int hs);
KMatvec kg_q8_pair_swiglu4(int rows, int cols, int hs);
KMatvec kg_q8_pair_fused(int rows, int cols, bool wrow);
KMatvec kg_q8_pair_swiglu_merged(int n1, int n2, int cols, XFormat act, int hs,
                                  bool wrow = false);
KMatvec kg_q8_add_pair_merged(int rows, int cols_half, XFormat act, XFormat res, XFormat of,
                              bool wrow = false);
KMatvec kg_q8_add(int rows, int cols, bool wrow);
KMatvec kg_q8_add_pair(int rows, int cols, bool wrow, bool bias, const char* xrow = "0.5");
KMatvec kg_q8_add_xrow(int rows, int cols, bool wrow);
KMatvec kg_q8_single_row(int rows, int cols, XFormat proj, bool wrow);
KMatvec kg_q8_ffn_mulgate(int rows, int cols, XFormat act, XFormat proj, bool wrow);
KMatvec kg_i16_ffn_mulgate(int rows, int cols, XFormat act, XFormat proj);
KMatvec kg_q4_ffn_mulgate(int rows, int cols, XFormat act, XFormat proj, bool fmt4, bool q4_shift);
KMatvec kg_q8_batch(int rows, int cols, XFormat act, XFormat proj, bool wrow);
KMatvec kg_q4_batch(int rows, int cols, XFormat act, XFormat proj, bool fmt4, bool inl,
                    bool q4_shift);

KMatvec kg_i16_row(int rows, int cols, XFormat act, XFormat of);
KMatvec kg_i16_add(int rows, int cols, XFormat act, XFormat res, XFormat of);
KMatvec kg_t3_row(int rows, int cols, XFormat act, XFormat of, bool wrow, int th, int tiles);
KMatvec kg_t3_add(int rows, int cols, XFormat act, XFormat res, XFormat of, bool wrow,
                  int th, int tiles);
KMatvec kg_t3_pair(int rows, int cols, XFormat act, bool wrow, int th, int tiles);
KMatvec kg_t3_pair_swiglu(int rows, int cols, XFormat act, bool wrow, int hs, int th, int tiles);
KMatvec kg_t3_add_pair(int rows, int cols, XFormat act, XFormat res, XFormat of, bool wrow,
                       int th, int tiles);
KMatvec kg_q4_row(int rows, int cols, XFormat act, XFormat of, bool inl, bool q4_shift);
KMatvec kg_q4_add(int rows, int cols, XFormat act, XFormat res, XFormat of, bool q4_shift);
KMatvec kg_q4_add_pair4(int rows, int cols, XFormat act, XFormat res, XFormat of, bool inl);
KMatvec kg_q4_add4(int rows, int cols, XFormat act, XFormat res, XFormat of);
KMatvec kg_q4_pair_swiglu4(int rows, int cols, XFormat act, bool inl, int hs);
KMatvec kg_q4_row4(int rows, int cols, XFormat act, XFormat of, bool inl);
KMatvec kg_q4_pair(int rows, int cols, XFormat act, bool q4_shift);
KMatvec kg_q4_pair_swiglu(int rows, int cols, XFormat act, bool inl, int hs, bool q4_shift);
KMatvec kg_q4_add_pair(int rows, int cols, XFormat act, XFormat res, XFormat of, bool inl,
                       bool q4_shift);
KMatvec kg_q4_pair_logits(int rows, int cols, XFormat act, bool inl, bool q4_shift);
KMatvec kg_q4_pair_logits4(int rows, int cols, XFormat act, bool inl);

// The emitted body.  An unsupported shape, codec, row expression or packing
// returns an empty string -- the caller refuses that spec and keeps the
// shipped builder; it never substitutes another kernel.
//
// Registered fallbacks (each pinned to empty by test_kernel_gen): the q8
// PairSwiglu/Add/AddPair non-inline forms (inline_decode = false), q8
// non-I16_2 X4Q forms (PairLogits, SingleRow), q8 Add/AddPair formats outside
// their inline pair/store set, q4 pair/gate/swiglu and the 4x4 view, t3
// pair, and i16 adds with a non-residual store.  They are fallbacks,
// not emitted families.
std::string kg_matvec(const KMatvec& s);

// Whether the emitter knows this spec -- the same answer kg_matvec gives as an
// empty string.  A caller that chooses between two families before building
// either text asks this one instead of generating a kernel to throw away.
bool kg_supported(const KMatvec& s);

// The body's column steps at K=1.  A caller that owns the strip axis has to
// pick a divisor of this before asking for text: the emitter refuses a strip
// that does not divide the count rather than silently emitting another body.
int kg_matvec_steps(const KMatvec& s);

// The emitted body's instruction count per strip step, the number the audit
// prints next to the measured exec cycles.  A planning aid for the pair-logits
// shape, not a measurement.
int kg_matvec_budget(const KMatvec& s);
