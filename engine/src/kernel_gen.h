#pragma once

// The generated matvec: a loop body built from a spec, not typed out per variant.
//
// The engine has 122 GLSL builders, 47 of them matvec-ish, and the loop body is
// re-typed in each.  Every axis is therefore a new function and a new byte to
// check: rows a fragment, a strip count, a bias fold, an activation codec, a
// target geometry.  This emitter owns the body once and takes the axes as
// values: the weight codec, the activation codec, the rows a fragment, the
// strip count K, the output packing and the row expression.
//
// The contract that makes it safe to land next to the shipped kernels: with
// the shipped axis values the emitted text is BYTE-IDENTICAL to the hand
// written builder (test_kernel_gen pins all four q8 families).  A diff is then
// a new axis and not a re-typing.
//
// The emitter is text-only: it reads no environment switch and prints nothing.
// MV_LOOP_STRIP belongs to the caller (gpu_select.cpp); a spec it cannot emit
// returns an empty string, and the caller keeps the shipped builder.
#include <string>

#include "xformat.h"

// The q8 weight family's shapes.  Add and AddPair are the residual family's
// one-row and two-row forms; a family fixes the fragment shape and the output
// packing, and the fields below the family are the axes that may vary inside
// it.
enum class KFamily : uint8_t {
    PairLogits,  // two output rows a fragment, one q16 pair written
    PairSwiglu,  // gate + up: two rows, two weight planes, two swiglu pairs
    Add,         // one row, q16 base plus a packed residual, q16 add store
    AddPair,     // two rows, q16 pair plus a packed residual
    SingleRow,   // one row, a projection store (q24 or f32)
};

// The weight texel decode.  Q8 is the shipped one: the byte is a signed int8
// at c*255-128, four lanes a texel.  A new codec is a new branch here, not a
// new family.
enum class KWeightCodec : uint8_t { Q8 };

// What the fragment writes.  It is an axis because two families can share a
// row expression and differ only in the store.
enum class KOutPack : uint8_t {
    Q16Pair,     // enc16 pair, .rgba = row 2t then row 2t+1
    SwigluPair,  // x_st2(sl(qz(gate)), v1) with the optional HIDSCALE fold
    AddQ16,      // x_q16enc_at of (q16 matvec + q16 residual)
    Proj,        // x_projenc(q16), the i24/f32 projection store
};

struct KMatvec {
    // The axes.  The factories below set the fixed ones; a caller only has to
    // set the values its model varies (act, strip, wrow) and the residual /
    // projection format where the family reads one.
    KFamily family = KFamily::PairLogits;
    KWeightCodec weight = KWeightCodec::Q8;
    XFormat act = XFormat::I16_2;   // activation codec
    XFormat res = XFormat::I16_2;   // residual read (Add: I16_1)
    XFormat out = XFormat::I16_2;   // residual store (Add: I16_1)
    XFormat proj = XFormat::I24_1;  // SingleRow's projection store
    int rows = 0;
    int cols = 0;
    int rows_per_frag = 2;
    int strip = 1;                  // column iterations merged a loop step
    bool wrow = false;              // the per-row scale plane
    bool bias = false;              // AddPair folds the bias plane into the row
    bool inline_decode = true;      // the dA/dB form; false is not emitted
    int hs = 0;                     // PairSwiglu's HIDSCALE exponent
    std::string xrow = "0.5";       // AddPair's normalized X row ("xr" = batch)
    KOutPack pack = KOutPack::Q16Pair;
};

// The shipped q8 axes, one factory a family.  A caller that leaves the spec
// untouched gets the K=1 text the hand-written builder emits.
KMatvec kg_pair_logits(int rows, int cols, bool wrow);
KMatvec kg_pair_swiglu(int rows, int cols, bool wrow, int hs);
KMatvec kg_add(int rows, int cols, bool wrow);
KMatvec kg_add_pair(int rows, int cols, bool wrow, bool bias, const char* xrow = "0.5");
KMatvec kg_single_row(int rows, int cols, XFormat proj, bool wrow);

// The emitted body.  An unsupported shape, codec, row expression or packing
// returns an empty string -- the caller refuses that spec and keeps the
// shipped builder; it never substitutes another kernel.
std::string kg_matvec(const KMatvec& s);

// The emitted body's instruction count per strip step, the number the audit
// prints next to the measured exec cycles.  A planning aid for the pair-logits
// shape, not a measurement.
int kg_matvec_budget(const KMatvec& s);
