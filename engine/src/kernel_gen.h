#pragma once

// The generated matvec: a loop body built from axes, not typed out per variant.
//
// The engine has 122 GLSL builders, 47 of them matvec-ish, and the loop body
// is re-typed in each (texture2D(W appears 39 times in shaders_q8.cpp alone).
// Every axis is therefore a new function and a new byte to check: rows a
// fragment, a strip count, a bias fold, an activation codec, a target
// geometry.  This emitter owns the body once and takes the axes as values.
//
// The contract that makes it safe to land next to the shipped kernels: with
// the shipped axis values the emitted text is BYTE-IDENTICAL to the hand
// written builder (test_kernel_gen asserts it).  A diff is then a new axis and
// not a re-typing.
#include <string>

#include "xformat.h"

struct KMatvec {
    int rows = 0;
    int cols = 0;
    XFormat act = XFormat::I16_2;
    // Column iterations merged into one loop step, each with its own pair of
    // accumulators: the probe measured 1.47x at 4 on the board.
    int strip = 1;
    // The per-row scale plane (wrow_scale in shaders_common.cpp).
    bool wrow = false;
};

// Two output rows a fragment, one q16 pair a texel, the I16_2 decode inlined.
// An unsupported shape or codec returns an empty string -- the caller refuses,
// it never substitutes another kernel.
std::string kg_matvec_pair(const KMatvec& s);

// The strip transform for a builder this file does not emit itself: K copies of
// the loop body, the loop variable renamed q*K+k, the accumulators split into K
// chains and folded back after the loop.  Returns the text unchanged when K is
// 1 or the builder does not follow the convention, so a caller can wrap any
// shipped builder without a case analysis.
std::string kg_strip(const std::string& text, int K);

// The emitted body's instruction count per strip step, the number the audit
// prints next to the measured exec cycles.  A planning aid, not a measurement.
int kg_matvec_budget(const KMatvec& s);
