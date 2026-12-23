#include "shaders/kernel_gen.h"

#include "core/switches.h"
#include "shaders/shaders.h"
#include "shaders_internal.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

using std::string;
using std::to_string;

namespace {

// NVIDIA's ESSL1 compiler has no integer min() overload: min(int,int) there
// is "implicit cast from int to float" and the shader fails to compile.
// Keep the shipped text byte-identical on the Mesa targets (the digests
// gate them); only the EGL device path (EGL_PLATFORM_DEVICE=1) spells the
// bound as int(min(float(a),float(b))).
string imin_glsl(const string& a, const string& b) {
    if (sw_flag("EGL_PLATFORM_DEVICE"))
        return "int(min(float(" + a + "),float(" + b + ")))";
    return "min(" + a + "," + b + ")";
}

// The probe's spelling of a coordinate constant (`%.16g`), so the emitted body
// and probes/instr_audit_probe's text mode agree byte for byte.  A double here
// and a GLSL float there: the drift that matters is the one the shader's
// binary32 add makes, and lean_worst_drift() models exactly that.
string fnum(double v) {
    char b[40];
    snprintf(b, sizeof b, "%.16g", v);
    string s(b);
    if (s.find('.') == string::npos && s.find('e') == string::npos &&
        s.find('E') == string::npos) s += ".0";
    return s;
}

// ---------------------------------------------------------------------------
// The lean coordinate, asserted texel-exact at emit time.
//
// The shipped coordinate of strip step k in loop iteration q is
//
//     W: (float(q*K+k)+0.5)/COLS4      X: (float(2*(q*K+k))+0.5)/AXW
//                                          (float(2*(q*K+k)+1)+0.5)/AXW
//
// The lean form hoists the row coordinate out of the loop and replaces the
// column arithmetic with one running float g, advanced by K/COLS4 a step, plus
// a per-strip literal: g + (k+0.5)/COLS4, g + k/COLS4 + 0.5/AXW and
// g + k/COLS4 + 1.5/AXW.  The same texel is fetched iff the running value stays
// within 0.5 texel of the shipped expression's, so that is what this check
// asserts for every iteration the loop can make, in binary32, with the same
// decimal literals the text carries.  The probe measured the 768-column drift
// at 0.004 texel; the bound is a check, not a claim, and the emitted text
// records the number this run asserted.
float lean_literal(double v) { return strtof(fnum(v).c_str(), nullptr); }

double lean_worst_drift(int cols4, int K, int iters);

// The engine builds a program's text once per draw (the getter calls
// kg_matvec before x_prog's cache lookup), so this simulation must not run per
// call: on the board it is ~576 snprintf/strtof per text and it cost 3.3x the
// token when the rewrite first landed (the GPU cycles went *down*; the CPU text
// build was the regression).  The answer is a property of (cols4, K, iters), so
// cache it -- and the emitted note with it, because that is what the text
// carries.
struct LeanNote {
    int c4, k, iters;
    bool ok;
    string text;
};
LeanNote g_lean_notes[16];
int g_lean_n = 0;

const LeanNote& lean_note(int cols4, int K, int iters) {
    for (int i = 0; i < g_lean_n; ++i) {
        const LeanNote& e = g_lean_notes[i];
        if (e.c4 == cols4 && e.k == K && e.iters == iters) return e;
    }
    LeanNote& e = g_lean_notes[g_lean_n < 16 ? g_lean_n++ : 15];
    e.c4 = cols4;
    e.k = K;
    e.iters = iters;
    e.ok = true;
    double drift = lean_worst_drift(cols4, K, iters);
    if (drift >= 0.5) {
        fprintf(stderr, "kernel_gen: the lean coordinate drifts %.4f texel on a "
                        "%d-column body with K=%d (limit 0.5); refusing to emit it\n",
                drift, cols4 * 4, K);
        e.ok = false;
    }
    char num[32];
    snprintf(num, sizeof num, "%.4f", drift);
    e.text = "// lean: C=q*K+k -> g+(k+0.5)/COLS4; g advances K/COLS4 a step, "
             "drift " + string(num) + " texel\n"
             "// of the 0.5-texel margin, so every fetch below is the shipped "
             "texel.  The q8\n// -128 zero point is one -128*xsum in the "
             "epilogue (a reassociation).\n";
    return e;
}

double lean_worst_drift(int cols4, int K, int iters) {
    const float adv = lean_literal((double)K / cols4);
    const double axw = 2.0 * cols4;
    float g = 0.0f;
    double worst = 0.0;
    for (int q = 0; q < iters; ++q) {
        for (int k = 0; k < K; ++k) {
            const double C = (double)(q * K + k);
            const float wc = lean_literal((double)k / cols4 + 0.5 / cols4);
            const float x1 = lean_literal((double)k / cols4 + 0.5 / axw);
            const float x2 = lean_literal((double)k / cols4 + 1.5 / axw);
            const double gd = (double)g;
            // The shipped expressions, in the same units: W is (C+0.5)/COLS4,
            // X is (2C+0.5)/AXW and (2C+1.5)/AXW with AXW = 2*COLS4.  The
            // drift is divided by that coordinate's texel size.
            const double dw = std::fabs((gd + wc) - (C + 0.5) / cols4) * cols4;
            const double d1 = std::fabs((gd + x1) - (2.0 * C + 0.5) / axw) * axw;
            const double d2 = std::fabs((gd + x2) - (2.0 * C + 1.5) / axw) * axw;
            if (dw > worst) worst = dw;
            if (d1 > worst) worst = d1;
            if (d2 > worst) worst = d2;
        }
        g += adv;
    }
    return worst;
}

// The q4 4x4 coordinate hoist (Q4_LEAN, on by default; Q4_LEAN=0 restores the
// shipped body).  Same licence as the q8 lean: the emitted coordinate is
// compared with the shipped expression in binary32, and the two must land in
// the same texel.  The q4 group plane has no zero point, so this is the
// coordinate half only.
struct LeanQ4Note {
    int cols, step, k, iters, per_texel;
    bool ok;
    string text;
};
LeanQ4Note g_lean_q4[32];
int g_lean_q4_n = 0;

// step: the columns one loop step covers (32 for the group families, 8 for the
// flat gate); have_t: the step has an inner four-way loop (row/add pair) or is
// flat (the gate).  X advances xadv texels and W wadv texels a step.
double lean_q4_drift(int cols, int step, bool have_t, int K, int iters, int per_texel = 2) {
    const int c4 = cols / 4;
    const int axw = cols / per_texel;  // 2 for I16_2, 1 for F32
    const int wadv = step / 4;
    const int xadv = step / per_texel;
    const int x_step = 8 / per_texel;
    const float itw = lean_literal(1.0 / c4);
    const float ix = lean_literal(1.0 / axw);
    const float wmul = lean_literal((double)wadv / c4);
    const float w0 = lean_literal(0.5 / c4);
    const float xmul = lean_literal((double)xadv / axw);
    const float x0 = lean_literal(0.5 / axw);
    double worst = 0.0;
    for (int q = 0; q < iters; ++q) {
        for (int k = 0; k < K; ++k) {
            const int Q = q * K + k;
            const float gq = (float)Q;  // exact: Q < 2^24
            volatile float wq = gq * wmul + w0;
            volatile float xq = gq * xmul + x0;
            for (int t = 0; t < (have_t ? 4 : 1); ++t) {
                // W: c0 and c1; the shipped form is (float(ix)+0.5)*itw
                for (int u = 0; u < 2; ++u) {
                    const int idx = Q * wadv + (have_t ? t * 2 : 0) + u;
                    volatile float ship = ((float)idx + 0.5f) * itw;
                    volatile float em = wq + (have_t ? (float)(t * 2) : 0.0f) * itw +
                                        (u ? itw : 0.0f);
                    const double d = std::fabs((double)em - (double)ship) * c4;
                    if (d > worst) worst = d;
                }
                // X: x_step texels a step; the shipped form is (float(ix)+0.5)/axw
                for (int j = 0; j < x_step; ++j) {
                    const int idx = Q * xadv + (have_t ? t * x_step : 0) + j;
                    volatile float ship = ((float)idx + 0.5f) / (float)axw;
                    volatile float em = xq + (float)((have_t ? t * x_step : 0) + j) * ix;
                    const double d = std::fabs((double)em - (double)ship) * axw;
                    if (d > worst) worst = d;
                }
            }
        }
    }
    return worst;
}

const LeanQ4Note& lean_note_q4(int cols, int step, bool have_t, int K, int iters, int per_texel = 2) {
    for (int i = 0; i < g_lean_q4_n; ++i) {
        const LeanQ4Note& e = g_lean_q4[i];
        if (e.cols == cols && e.step == step && e.k == K && e.iters == iters && e.per_texel == per_texel) return e;
    }
    LeanQ4Note& e = g_lean_q4[g_lean_q4_n < 32 ? g_lean_q4_n++ : 31];
    e.cols = cols;
    e.step = step;
    e.k = K;
    e.iters = iters;
    e.per_texel = per_texel;
    e.ok = true;
    const double drift = lean_q4_drift(cols, step, have_t, K, iters, per_texel);
    if (drift >= 0.5) {
        fprintf(stderr, "kernel_gen: the q4 lean coordinate drifts %.4f texel on a "
                        "%d-column body with K=%d (limit 0.5); refusing to emit it\n",
                drift, cols, K);
        e.ok = false;
    }
    char num[32];
    snprintf(num, sizeof num, "%.4f", drift);
    e.text = "// q4 lean: W=(Q*wadv+o+0.5)/COLS4 and X=(Q*xadv+o+0.5)/AXW "
             "hoisted to a running G;\n// drift " + string(num) +
             " texel of the 0.5-texel margin, so every fetch is the shipped "
             "texel.\n";
    return e;
}

// The q16 pair writers, byte for byte the strings shaders_q8.cpp uses.  They
// live in that TU's anonymous namespace, so a generated body that needs the
// same text has to carry its own copy; the golden test is what keeps the two
// from drifting.
const char* kEnc16Mul =
    "vec2 enc16(float s,float w){float v=clamp(floor(s*w+0.5),-32768.0,32767.0);"
    "if(v<0.0)v+=65536.0;float hi=floor(v/256.0);"
    "return vec2(hi/255.0,(v-hi*256.0)/255.0);}";
const char* kEnc16Raw =
    "vec2 enc16(float v){v=clamp(floor(v+0.5),-32768.0,32767.0);"
    "if(v<0.0)v+=65536.0;float hi=floor(v/256.0);"
    "return vec2(hi/255.0,(v-hi*256.0)/255.0);}";
// The 2-bit ternary weight decode, byte for byte shaders_t3.cpp's t3_dec_def().
const char* kT3Dec =
    "vec4 t3dec(float bb){uint u=uint(bb*255.0+0.5);return vec4("
    "uintBitsToFloat(0x3F800000u|(((u>>1)&1u)<<31))*float(u&1u),"
    "uintBitsToFloat(0x3F800000u|(((u>>3)&1u)<<31))*float((u>>2)&1u),"
    "uintBitsToFloat(0x3F800000u|(((u>>5)&1u)<<31))*float((u>>4)&1u),"
    "uintBitsToFloat(0x3F800000u|(((u>>7)&1u)<<31))*float((u>>6)&1u));}\n";
// Faster sign-bit shift/mask decode: (u<<30..24)&0x80000000u saves one shift
// per weight over ((u>>(2k+1))&1u)<<31 (probes/t3dec_probe: 1.81 vs 2.03 ns/MAC).
const char* kT3DecSh24 =
    "vec4 t3dec(float bb){uint u=uint(bb*255.0+0.5);return vec4("
    "uintBitsToFloat(0x3F800000u|((u<<30)&0x80000000u))*float(u&1u),"
    "uintBitsToFloat(0x3F800000u|((u<<28)&0x80000000u))*float((u>>2)&1u),"
    "uintBitsToFloat(0x3F800000u|((u<<26)&0x80000000u))*float((u>>4)&1u),"
    "uintBitsToFloat(0x3F800000u|((u<<24)&0x80000000u))*float((u>>6)&1u));}\n";
// XOR-sign dot: flips activation's sign bit directly and keeps one float(mag)
// mul in the mul slot to dual-issue on VC4 (probes/t3dec_probe: 1.82 vs 2.03
// ns/MAC at H=1, 1.31 vs 1.43 at H=2).
const char* kT3DotXor =
    "float t3dot(float bb,vec4 x){uint u=uint(bb*255.0+0.5);"
    "return uintBitsToFloat(floatBitsToUint(x.x)^((u<<30)&0x80000000u))*float(u&1u)"
    "+uintBitsToFloat(floatBitsToUint(x.y)^((u<<28)&0x80000000u))*float((u>>2)&1u)"
    "+uintBitsToFloat(floatBitsToUint(x.z)^((u<<26)&0x80000000u))*float((u>>4)&1u)"
    "+uintBitsToFloat(floatBitsToUint(x.w)^((u<<24)&0x80000000u))*float((u>>6)&1u);}\n";

const char* const kPairLogitsAcc[] = {"s0", "s1"};
// The third lane: the pair's two accumulators and the depth row's.
const char* const kTripleLogitsAcc[] = {"s0", "s1", "s2"};
const char* const kPairSwigluAcc[] = {"s10", "s20", "s11", "s21"};
const char* const kPairSwiglu4Acc[] = {"s10", "s20", "s11", "s21", "s12", "s22", "s13", "s23"};
const char* const kPairFusedAcc[] = {"s1", "s2"};
const char* const kQ4PairAcc[] = {"s1", "s2"};
const char* const kAddAcc[] = {"s"};
const char* const kAddPairAcc[] = {"s0", "s1"};
const char* const kSingleAcc[] = {"s"};

// One emitted body.  The spec says which codec, family and row expression;
// this struct only knows how to spell the shipped shapes with those values.
// K = 1 spells them exactly as the hand-written builder does; K > 1 is the
// same body K times, one braced chain a piece, with the accumulators split and
// folded after the loop.
struct Emit {
    const KMatvec& s;
    const int K;
    const string COLS4, ROWS, AXW;

    Emit(const KMatvec& m)
        : s(m), K(m.strip), COLS4(to_string(m.cols / 4)), ROWS(to_string(m.rows)),
          AXW(to_string(x_texels(m.cols, m.act))) {}

    // The loop variable names the shipped builder uses: q for the four-lane
    // q8/i16 step, g for the eight-lane t3 and 32-column q4 group.
    const char* loop_var() const {
        switch (s.family) {
            case KFamily::T3Row:
            case KFamily::T3Add:
            case KFamily::T3Pair:
            case KFamily::T3AddPair:
            case KFamily::T3PairSwiglu:
            case KFamily::Q4Pair:
            case KFamily::Q4PairSwiglu:
            case KFamily::Q4AddPair:
            case KFamily::Q4PairLogits:
            case KFamily::Q4Row:
            case KFamily::Q4Add:
            case KFamily::Q4Add4:
            case KFamily::Q4AddPair4:
            case KFamily::Q4PairLogits4:
            case KFamily::Q4Row4:
            case KFamily::Q4BatchRow:
            case KFamily::Q4BatchRow4:
            case KFamily::Q4FfnMulgate:
            case KFamily::Q4FfnMulgate4:
                return "g";
            default:
                return "q";
        }
    }

    // Column iterations in the untiled body.  The strip divides this count.
    int steps() const {
        switch (s.family) {
            case KFamily::I16Row:
            case KFamily::I16Add:
            case KFamily::I16FfnMulgate:
                return (s.cols + 1) / 2;
            case KFamily::T3Row:
            case KFamily::T3Add:
            case KFamily::T3Pair:
            case KFamily::T3AddPair:
            case KFamily::T3PairSwiglu:
                return (s.cols + 7) / 8;
            case KFamily::Q4Pair:
            case KFamily::Q4PairSwiglu:
            case KFamily::Q4AddPair:
            case KFamily::Q4PairLogits:
            case KFamily::Q4Row:
            case KFamily::Q4Add:
            case KFamily::Q4Add4:
            case KFamily::Q4AddPair4:
            case KFamily::Q4PairLogits4:
            case KFamily::Q4Row4:
            case KFamily::Q4BatchRow:
            case KFamily::Q4BatchRow4:
            case KFamily::Q4FfnMulgate:
            case KFamily::Q4FfnMulgate4:
                return (s.cols + 31) / 32;
            case KFamily::Q4PairSwiglu4:
                return s.cols / 8;
            default:
                return s.cols / 4;
        }
    }

    // ---- the lean body (MV_LEAN) ------------------------------------------
    // Only the four inline I16_2 q8 bodies the board runs are rewritten; the
    // generic X4Q forms, the u8 swiglu and the lowreg form keep the shipped
    // text, so the flag is a no-op there and the PPL gate sees one change.
    bool lean_body() const {
        if (!s.lean || s.act != XFormat::I16_2 || !s.inline_decode) return false;
        switch (s.family) {
            case KFamily::Q8PairLogits:
            case KFamily::Q8PairSwishBias:
            case KFamily::Q8TripleLogits:
            case KFamily::Q8PairFused:
                return true;
            case KFamily::Q8AddPair:
                return s.res == XFormat::I16_2 && s.out == XFormat::I16_2;
            case KFamily::Q8Add:
                return !add_inline() && !s.batched_y;
            case KFamily::Q8PairSwiglu:
                return s.rows_per_frag == 2 && !s.lowreg;
            default:
                return false;
        }
    }
    // The q8 -128 fold: PairSwiglu already owns a `fold` field from the
    // pairswiglu4 probe, so lean shares its machinery rather than adding a
    // second spelling of the same epilogue.
    bool fold_on() const { return s.fold || lean_body(); }

    // The q8 add's inline integer form is the builder's arm for this exact
    // triple; every other activation/base/store combination is its generic
    // X4Q/Y1Q text.  This is the discriminator the first q8 campaign missed.
    bool add_inline() const {
        return s.family == KFamily::Q8Add && s.act == XFormat::I16_2 &&
               s.res == XFormat::I16_1 && s.out == XFormat::I16_1;
    }

    // W: g + (k+0.5)/COLS4; X: g + k/COLS4 + 0.5/AXW and + 1.5/AXW.  The
    // constants are the probe's `%.16g` spellings.
    string lean_coord(int k, const char* row) const {
        const double c4 = s.cols / 4;
        return string("vec2(g+") + fnum((double)k / c4 + 0.5 / c4) + "," + row + ")";
    }
    string act_named_lean(int k, const char* line) const {
        const double c4 = s.cols / 4, axw = 2.0 * c4;
        string out = "vec4 xa=texture2D(X,vec2(g+";
        out += fnum((double)k / c4 + 0.5 / axw);
        out += "," + string(line) + "));vec4 xb=texture2D(X,vec2(g+";
        out += fnum((double)k / c4 + 1.5 / axw);
        out += "," + string(line) + "));";
        out += "float a0=dA(xa),a1=dB(xa),a2=dA(xb),a3=dB(xb);";
        return out;
    }
    // The row coordinate, exactly as the shipped coord() spells its second
    // component; hoisted out of the loop when lean.
    string row_coord(const string& row) const {
        return "(float(" + row + ")+0.5)/float(" + ROWS + ")";
    }
    string row_coord2(const string& row) const {
        return "(float(" + row + ")+0.5)/float(" + to_string(2 * s.rows) + ")";
    }
    // The lean declarations and the texel-exactness assertion.  The check is a
    // hard one: a spec whose running float could cross into another texel must
    // not be emitted, because the rewrite's whole licence is "same fetch".
    string lean_decls() const {
        if (!lean_body()) return string();
        const LeanNote& note = lean_note(s.cols / 4, K, steps() / K);
        if (!note.ok) abort();  // the message is printed by lean_note()
        string out = note.text;
        if (s.family != KFamily::Q8PairSwiglu) out += "float xsum=0.0;";
        out += "float g=0.0;";
        switch (s.family) {
            case KFamily::Q8PairLogits:
            case KFamily::Q8PairSwishBias:
            case KFamily::Q8PairSwiglu:
                out += "float wt0=" + row_coord("r0") + ",wt1=" + row_coord("r1") + ";";
                break;
            case KFamily::Q8TripleLogits:
                out += "float wt0=" + row_coord("r0") + ",wt1=" + row_coord("r1") +
                       ",wt2=" + row_coord("r2") + ";";
                break;
            case KFamily::Q8AddPair:
                out += "float wt0=" + row_coord("r0") + ",wt1=" +
                       row_coord(imin_glsl("r1", to_string(s.rows - 1))) + ";";
                break;
            case KFamily::Q8Add:
                out += "float wt0=" + row_coord("r") + ";";
                break;
            case KFamily::Q8PairFused:
                out += "float wt0=" + row_coord2("r") + ",wt1=" +
                       row_coord2("r+" + ROWS) + ";";
                break;
            default:
                break;
        }
        return out;
    }

    // K = 1 keeps the shipped spelling; a strip wraps the loop index in
    // parentheses so the body's arithmetic stays on the logical column.
    string q(int k) const {
        if (K == 1) return string(loop_var());
        return "(" + string(loop_var()) + "*" + to_string(K) + "+" + to_string(k) + ")";
    }

    // Each strip chain owns its accumulators; K = 1 keeps the unsuffixed names
    // the shipped builder uses.
    string acc(const char* base, int k) const {
        if (K == 1) return string(base);
        return string(base) + "_" + to_string(k);
    }

    const char* const* accs() const {
        switch (s.family) {
            case KFamily::Q8PairLogits:
            case KFamily::Q8PairSwishBias:
            case KFamily::Q8FfnMulgate:
            case KFamily::I16FfnMulgate:
            case KFamily::Q4FfnMulgate:
            case KFamily::Q4FfnMulgate4: return kPairLogitsAcc;
            case KFamily::Q8TripleLogits: return kTripleLogitsAcc;
            case KFamily::Q8PairSwiglu: return s.rows_per_frag == 4 ? kPairSwiglu4Acc : kPairSwigluAcc;
            case KFamily::Q8PairFused: return kPairFusedAcc;
            case KFamily::Q8Add:
            case KFamily::Q8AddXRow: return kAddAcc;
            case KFamily::Q8AddPair: return kAddPairAcc;
            case KFamily::Q8SingleRow:
            case KFamily::Q8BatchRow:
            case KFamily::I16Row:
            case KFamily::I16Add:
            case KFamily::T3Row:
            case KFamily::T3Add:
            case KFamily::Q4Row:
            case KFamily::Q4Add:
            case KFamily::Q4Add4:
            case KFamily::Q4Row4:
            case KFamily::Q4BatchRow:
            case KFamily::Q4BatchRow4: return kSingleAcc;
            case KFamily::T3Pair:
            case KFamily::T3AddPair:
            case KFamily::Q4AddPair4:
            case KFamily::Q4PairLogits4:
            case KFamily::Q4AddPair:
            case KFamily::Q4PairLogits: return kAddPairAcc;
            case KFamily::Q4Pair: return kQ4PairAcc;
            case KFamily::T3PairSwiglu:
            case KFamily::Q4PairSwiglu: return kPairSwigluAcc;
            // nacc() is 0 for the unrolled gate, so the array is never read.
            case KFamily::Q4PairSwiglu4: return kSingleAcc;
            // The merged families never reach Emit: kg_matvec dispatches them to
            // their own emitters.  The case keeps the switch exhaustive (-Wswitch
            // is an error under warncheck).
            case KFamily::Q8PairSwigluMerged:
            case KFamily::Q8AddPairMerged: return kSingleAcc;
        }
        return kAddAcc;
    }
    int nacc() const {
        switch (s.family) {
            case KFamily::Q8PairLogits:
            case KFamily::Q8PairSwishBias:
            case KFamily::Q8FfnMulgate:
            case KFamily::I16FfnMulgate:
            case KFamily::Q4FfnMulgate:
            case KFamily::Q4FfnMulgate4: return 2;
            case KFamily::Q8TripleLogits: return 3;
            case KFamily::Q8PairSwiglu: return s.rows_per_frag == 4 ? 8 : 4;
            case KFamily::Q8PairFused: return 2;
            case KFamily::Q8Add: return 1;
            case KFamily::Q8AddPair: return 2;
            case KFamily::Q8AddXRow: return 1;
            case KFamily::Q8SingleRow:
            case KFamily::Q8BatchRow: return 1;
            case KFamily::I16Row:
            case KFamily::I16Add:
            case KFamily::T3Row:
            case KFamily::T3Add:
            case KFamily::Q4Row:
            case KFamily::Q4Add:
            case KFamily::Q4Add4:
            case KFamily::Q4Row4:
            case KFamily::Q4BatchRow:
            case KFamily::Q4BatchRow4: return 1;
            case KFamily::T3Pair:
            case KFamily::T3AddPair:
            case KFamily::Q4AddPair4:
            case KFamily::Q4PairLogits4:
            case KFamily::Q4AddPair:
            case KFamily::Q4PairLogits:
            case KFamily::Q4Pair: return 2;
            case KFamily::T3PairSwiglu:
            case KFamily::Q4PairSwiglu: return 4;
            // The flat gate keeps its temporaries and accumulators across the
            // whole loop (the group boundary resets them), so its strip is a
            // pure unroll and has no per-chain accumulator.
            case KFamily::Q4PairSwiglu4: return 0;
            case KFamily::Q8PairSwigluMerged:
            case KFamily::Q8AddPairMerged: return 0;   // never reaches Emit
        }
        return 0;
    }

    string act_named(int k, const char* line) const {
        const string Q = q(k);
        return "vec4 xa=texture2D(X,vec2((float(2*" + Q + ")+0.5)/float(" + AXW + ")," + line + "));"
               "vec4 xb=texture2D(X,vec2((float(2*" + Q + "+1)+0.5)/float(" + AXW + ")," + line + "));"
               "float a0=dA(xa),a1=dB(xa),a2=dA(xb),a3=dB(xb);";
    }
    string act_assign(int k, const char* line) const {
        const string Q = q(k);
        return "vec4 xa=texture2D(X,vec2((float(2*" + Q + ")+0.5)/float(" + AXW + ")," + line + "));"
               "vec4 xb=texture2D(X,vec2((float(2*" + Q + "+1)+0.5)/float(" + AXW + ")," + line + "));";
    }
    string coord(int k, const string& row) const {
        return "vec2((float(" + q(k) + ")+0.5)/float(" + COLS4 + "),(float(" + row +
               ")+0.5)/float(" + ROWS + "))";
    }

    const char* act_row() const { return s.batched_y ? "ay" : "0.5"; }
    const char* add_pair_xrow() const { return s.batched_y ? "ay" : s.xrow.c_str(); }
    string batched_y_prelude() const { return s.batched_y ? "uniform float xh;" : string(); }
    string batched_y_prologue() const {
        return s.batched_y ? "float ay=(float(int(gl_FragCoord.y))+0.5)/xh;" : string();
    }
    // Wide residuals (BF16, F32) on the 2D path get a row-parameterised Y1Q
    // macro; I16_2 and I24_1 keep their exact shipped text (and digests).
    string wide_res_row_glsl() const {
        return (s.batched_y && (s.res == XFormat::BF16 || s.res == XFormat::F32))
                   ? x_residual_row_glsl(s.res) : string();
    }
    string y1qr_at(const string& tex, const string& idx, int texw, const char* row) const {
        return "Y1QR(" + tex + "," + idx + "," + to_string(texw) + ".0," + row + ")";
    }
    // The I16_2 X4Q macro's expansion with its row argument set to `row` (X4Q
    // itself bakes in 0.5, which is row 0 of a height-batched activation).
    string x4q_at(const string& b, const char* row) const {
        const string y(row);
        return "x_i16quadq(texture2D(X,vec2((float((" + b + ")/2)+0.5)/(" + AXW + ".0)," + y +
               ")),texture2D(X,vec2((float((" + b + ")/2+1)+0.5)/(" + AXW + ".0)," + y + ")))";
    }

    string body_pair_logits(int k) const {
        if (lean_body()) {
            return act_named_lean(k, act_row()) + "xsum+=a0+a1+a2+a3;"
                   "vec4 c=texture2D(W," + lean_coord(k, "wt0") + ");vec4 w=c*255.0;" +
                   acc("s0", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;"
                   "c=texture2D(W," + lean_coord(k, "wt1") + ");w=c*255.0;" +
                   acc("s1", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;";
        }
        const string w0 = coord(k, "r0"), w1 = coord(k, "r1");
        if (s.act != XFormat::I16_2)
            return "vec4 x=X4Q(X," + q(k) + "*4," + AXW + ".0);" +
                   "vec4 c=texture2D(W," + w0 + ");vec4 w=c*255.0-128.0;" +
                   acc("s0", k) + "+=w.x*x.x+w.y*x.y+w.z*x.z+w.w*x.w;" +
                   "c=texture2D(W," + w1 + ");w=c*255.0-128.0;" +
                   acc("s1", k) + "+=w.x*x.x+w.y*x.y+w.z*x.z+w.w*x.w;";
        return act_named(k, act_row()) +
               "vec4 c=texture2D(W," + w0 + ");vec4 w=c*255.0-128.0;" +
               acc("s0", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;" +
               "c=texture2D(W," + w1 + ");w=c*255.0-128.0;" +
               acc("s1", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;";
    }
    // The pair-logits loop with one more chain: the same two weight rows and
    // one activation decode, plus the row that leaves through gl_FragDepth.
    // Only the inline I16_2 spelling exists -- a column step's decode is shared
    // by three rows here, and the generic X4Q form was never priced -- so
    // kg_supported refuses every other activation.
    string body_triple_logits(int k) const {
        if (lean_body()) {
            return act_named_lean(k, "0.5") + "xsum+=a0+a1+a2+a3;"
                   "vec4 c=texture2D(W," + lean_coord(k, "wt0") + ");vec4 w=c*255.0;" +
                   acc("s0", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;"
                   "c=texture2D(W," + lean_coord(k, "wt1") + ");w=c*255.0;" +
                   acc("s1", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;"
                   "c=texture2D(W," + lean_coord(k, "wt2") + ");w=c*255.0;" +
                   acc("s2", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;";
        }
        const string w0 = coord(k, "r0"), w1 = coord(k, "r1"), w2 = coord(k, "r2");
        return act_named(k, "0.5") +
               "vec4 c=texture2D(W," + w0 + ");vec4 w=c*255.0-128.0;" +
               acc("s0", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;" +
               "c=texture2D(W," + w1 + ");w=c*255.0-128.0;" +
               acc("s1", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;" +
               "c=texture2D(W," + w2 + ");w=c*255.0-128.0;" +
               acc("s2", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;";
    }
    // shaders_q8.cpp's matvec_q8_ffn_mulgate: BiCrossGate's up matvec with the
    // gate's projection store folded in.  Two output rows a fragment, one
    // activation decode feeding both, and the epilogue multiplies the qz()'d
    // dot by the gate's projection (a projected value, hence x_projdec, and
    // /256 because the store is an f32 in q16 units).
    string body_q8_ffn_mulgate(int k) const {
        const string Q = q(k);
        return "vec4 xa=texture2D(X,vec2((float(2*" + Q + ")+0.5)/float(" + AXW + ")," + act_row() + "));"
               "vec4 xb=texture2D(X,vec2((float(2*" + Q + "+1)+0.5)/float(" + AXW + ")," + act_row() + "));"
               "float a0=dA(xa),a1=dB(xa),a2=dA(xb),a3=dB(xb);"
               "vec4 c=texture2D(W," + coord(k, "r0") + ");vec4 w=c*255.0-128.0;" +
               acc("s0", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;"
               "c=texture2D(W," + coord(k, "r1") + ");w=c*255.0-128.0;" +
               acc("s1", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;";
    }

    string body_i16_mulgate(int k) const {
        const string Q = q(k);
        const string TW = to_string((s.cols + 1) / 2);
        const string xf = s.batched_y
            ? "vec2 x=x_i16pairq(texture2D(X,vec2((float(" + Q + ")+0.5)/float(" + TW + "),ay)))"
            : "vec2 x=X2Q(X,2*" + Q + "," + AXW + ".0)";
        return xf + ";"
               "vec4 c0=texture2D(W,vec2((float(" + Q + ")+0.5)/float(" + TW + "),"
               "(float(r0)+0.5)/float(" + ROWS + ")));"
               "vec4 c1=texture2D(W,vec2((float(" + Q + ")+0.5)/float(" + TW + "),"
               "(float(r1)+0.5)/float(" + ROWS + ")));"
               "float u00=x_i16raw(c0.gr),u01=x_i16raw(c0.ab);"
               "float u10=x_i16raw(c1.gr),u11=x_i16raw(c1.ab);" +
               acc("s0", k) + "+=u00*x.x;" + acc("s1", k) + "+=u10*x.x;"
               "if(2*" + Q + "+1<" + to_string(s.cols) + "){" +
               acc("s0", k) + "+=u01*x.y;" + acc("s1", k) + "+=u11*x.y;}";
    }

    string body_pair_swiglu(int k) const {
        const bool lb = lean_body();
        const string dec = fold_on() ? "c*255.0" : "c*255.0-128.0";
        const string xs = fold_on() ? "xsum+=a0+a1+a2+a3;" : "";
        if (!s.inline_decode || s.act != XFormat::I16_2) {
            // Generic X4Q form: the two texel fetches are macro arguments.
            const string w0 = coord(k, "r0"), w1 = coord(k, "r1");
            return "vec4 x=X4Q(X," + q(k) + "*4," + AXW + ".0);" +
                   "vec4 c=texture2D(W1," + w0 + ");vec4 w=" + dec + ";" +
                   acc("s10", k) + "+=w.x*x.x+w.y*x.y+w.z*x.z+w.w*x.w;" +
                   "c=texture2D(W2," + w0 + ");w=" + dec + ";" +
                   acc("s20", k) + "+=w.x*x.x+w.y*x.y+w.z*x.z+w.w*x.w;" +
                   "c=texture2D(W1," + w1 + ");w=" + dec + ";" +
                   acc("s11", k) + "+=w.x*x.x+w.y*x.y+w.z*x.z+w.w*x.w;" +
                   "c=texture2D(W2," + w1 + ");w=" + dec + ";" +
                   acc("s21", k) + "+=w.x*x.x+w.y*x.y+w.z*x.z+w.w*x.w;";
        }
        const string w0 = lb ? lean_coord(k, "wt0") : coord(k, "r0");
        const string w1 = lb ? lean_coord(k, "wt1") : coord(k, "r1");
        return (lb ? act_named_lean(k, act_row()) : act_named(k, act_row())) + xs +
               "vec4 c=texture2D(W1," + w0 + ");vec4 w=" + dec + ";" +
               acc("s10", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;" +
               "c=texture2D(W2," + w0 + ");w=" + dec + ";" +
               acc("s20", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;" +
               "c=texture2D(W1," + w1 + ");w=" + dec + ";" +
               acc("s11", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;" +
               "c=texture2D(W2," + w1 + ");w=" + dec + ";" +
               acc("s21", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;";
    }
    string body_pair_swiglu_lowreg(int k) const {
        const string w0 = coord(k, "r0"), w1 = coord(k, "r1");
        const string Q = q(k);
        const string X0 = "vec2((float(2*" + Q + ")+0.5)/float(" + AXW + "),0.5)";
        const string X1 = "vec2((float(2*" + Q + "+1)+0.5)/float(" + AXW + "),0.5)";
        // x0/x1 stay as vec4, but only two decoded activation floats are live
        // at a time; one weight vec4 is live and is reused for the two halves
        // (and for the gate/up planes in turn).  The decode is repeated once
        // per weight vec4: that is the register/source trade.
        auto half = [&](const char* wij, const string& row, const char* s) {
            return std::string("{vec4 w=texture2D(") + wij + "," + row +
                   ");w=w*255.0-128.0;" +
                   "{vec4 x=texture2D(X," + X0 + ");float a0=dA(x),a1=dB(x);" +
                   acc(s, k) + "+=w.x*a0+w.y*a1;}" +
                   "{vec4 x=texture2D(X," + X1 + ");float a2=dA(x),a3=dB(x);" +
                   acc(s, k) + "+=w.z*a2+w.w*a3;}}";
        };
        return half("W1", w0, "s10") + half("W2", w0, "s20") +
               half("W1", w1, "s11") + half("W2", w1, "s21");
    }
    string body_pair_swiglu4(int k) const {
        const string w0 = coord(k, "r0"), w1 = coord(k, "r1");
        const string w2 = coord(k, "r2"), w3 = coord(k, "r3");
        return act_named(k, "0.5") +
               "vec4 c=texture2D(W1," + w0 + ");vec4 w=c*255.0-128.0;" +
               acc("s10", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;" +
               "c=texture2D(W2," + w0 + ");w=c*255.0-128.0;" +
               acc("s20", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;" +
               "c=texture2D(W1," + w1 + ");w=c*255.0-128.0;" +
               acc("s11", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;" +
               "c=texture2D(W2," + w1 + ");w=c*255.0-128.0;" +
               acc("s21", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;" +
               "c=texture2D(W1," + w2 + ");w=c*255.0-128.0;" +
               acc("s12", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;" +
               "c=texture2D(W2," + w2 + ");w=c*255.0-128.0;" +
               acc("s22", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;" +
               "c=texture2D(W1," + w3 + ");w=c*255.0-128.0;" +
               acc("s13", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;" +
               "c=texture2D(W2," + w3 + ");w=c*255.0-128.0;" +
               acc("s23", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;";
    }
    string body_pair_fused(int k) const {
        const string Q = q(k);
        const string rows2 = to_string(2 * s.rows);
        if (lean_body()) {
            return act_named_lean(k, act_row()) + "xsum+=a0+a1+a2+a3;"
                   "vec4 c1=texture2D(W," + lean_coord(k, "wt0") + ");"
                   "vec4 c2=texture2D(W," + lean_coord(k, "wt1") + ");"
                   "vec4 w1=c1*255.0;vec4 w2=c2*255.0;" +
                   acc("s1", k) + "+=w1.x*a0+w1.y*a1+w1.z*a2+w1.w*a3;" +
                   acc("s2", k) + "+=w2.x*a0+w2.y*a1+w2.z*a2+w2.w*a3;";
        }
        if (s.act != XFormat::I16_2)
            return "vec4 c1=texture2D(W,vec2((float(" + Q + ")+0.5)/float(" + COLS4 + "),"
                   "(float(r)+0.5)/float(" + rows2 + ")));"
                   "vec4 c2=texture2D(W,vec2((float(" + Q + ")+0.5)/float(" + COLS4 + "),"
                   "(float(r+" + ROWS + ")+0.5)/float(" + rows2 + ")));"
                   "vec4 w1=c1*255.0-128.0;vec4 w2=c2*255.0-128.0;"
                   "vec4 x=X4Q(X," + Q + "*4," + AXW + ".0);" +
                   acc("s1", k) + "+=w1.x*x.x+w1.y*x.y+w1.z*x.z+w1.w*x.w;" +
                   acc("s2", k) + "+=w2.x*x.x+w2.y*x.y+w2.z*x.z+w2.w*x.w;";
        return act_named(k, act_row()) +
               "vec4 c1=texture2D(W,vec2((float(" + Q + ")+0.5)/float(" + COLS4 + "),"
               "(float(r)+0.5)/float(" + rows2 + ")));"
               "vec4 c2=texture2D(W,vec2((float(" + Q + ")+0.5)/float(" + COLS4 + "),"
               "(float(r+" + ROWS + ")+0.5)/float(" + rows2 + ")));"
               "vec4 w1=c1*255.0-128.0;vec4 w2=c2*255.0-128.0;" +
               acc("s1", k) + "+=w1.x*a0+w1.y*a1+w1.z*a2+w1.w*a3;" +
               acc("s2", k) + "+=w2.x*a0+w2.y*a1+w2.z*a2+w2.w*a3;";
    }
    string body_add(int k) const {
        if (s.family == KFamily::Q8Add && lean_body()) {
            if (s.x_h2 && !s.batched_y) {
                const double c4 = s.cols / 4;
                const string u = "g+" + fnum(((double)k + 0.5) / c4);
                return "{float xu=" + u + ";"
                       "vec4 xa=texture2D(X,vec2(xu,0.25));"
                       "vec4 xb=texture2D(X,vec2(xu,0.75));"
                       "float a0=dA(xa),a1=dB(xa),a2=dA(xb),a3=dB(xb);"
                       "xsum+=a0+a1+a2+a3;"
                       "vec4 c=texture2D(W,vec2(xu,wt0));vec4 w=c*255.0;" +
                       acc("s", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;}";
            }
            return act_named_lean(k, act_row()) + "xsum+=a0+a1+a2+a3;"
                   "vec4 c=texture2D(W," + lean_coord(k, "wt0") + ");vec4 w=c*255.0;" +
                   acc("s", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;";
        }
        if ((s.family == KFamily::Q8SingleRow || s.family == KFamily::Q8Add) &&
            (s.family == KFamily::Q8Add
                 ? (!add_inline() && (!s.batched_y || s.res != XFormat::I24_1))
                 : s.act != XFormat::I16_2)) {
            // Serial F32 residual adds run the generic X4Q body; its 2D twin
            // must keep that exact expression tree and read X at `ay`.
            const string x = (s.batched_y && s.act == XFormat::I16_2)
                ? "vec4 x=" + x4q_at(q(k) + "*4", "ay") + ";"
                : "vec4 x=X4Q(X," + q(k) + "*4," + AXW + ".0);";
            return "vec4 c=texture2D(W," + coord(k, "r") + ");vec4 w=c*255.0-128.0;" +
                   x + acc("s", k) + "+=w.x*x.x+w.y*x.y+w.z*x.z+w.w*x.w;";
        }
        return "vec4 c=texture2D(W," + coord(k, "r") + ");vec4 w=c*255.0-128.0;" +
               act_assign(k, act_row()) +
               acc("s", k) + "+=w.x*dA(xa)+w.y*dB(xa)+w.z*dA(xb)+w.w*dB(xb);";
    }
    string body_add_xrow(int k) const {
        const string Q = q(k);
        return "vec4 c=texture2D(W," + coord(k, "r") + ");vec4 w=c*255.0-128.0;"
               "vec2 p0=X2R(" + Q + "*4),p1=X2R(" + Q + "*4+2);" +
               acc("s", k) + "+=w.x*p0.x+w.y*p0.y+w.z*p1.x+w.w*p1.y;";
    }
    // The retired shaders_q8.cpp matvec_q8_batch: matvec_q8's body with the
    // input row taken from gl_FragCoord.y (`ay`, in the texture's normalized
    // space, because the staging plane packs rows of different lengths).  The
    // I16_2 fast path is inline; the other layouts keep the generic fetch, whose
    // last arm is the I8_4 expression the builder emitted for every remaining
    // format -- byte-identical coverage includes that arm.
    string body_batch(int k) const {
        const string Q = q(k);
        const string WROW = "vec4 c=texture2D(W," + coord(k, "r") + ");vec4 w=c*255.0-128.0;";
        if (s.act == XFormat::I16_2)
            return WROW +
                   "vec4 xa=texture2D(X,vec2((float(2*" + Q + ")+0.5)/xw,ay));"
                   "vec4 xb=texture2D(X,vec2((float(2*" + Q + "+1)+0.5)/xw,ay));" +
                   acc("s", k) + "+=w.x*dA(xa)+w.y*dB(xa)+w.z*dA(xb)+w.w*dB(xb);";
        auto fetch = [&](const string& i) -> string {
            if (s.act == XFormat::F32)
                return "(x_f32(texture2D(X,vec2((float(" + i + ")+0.5)/xw,ay)))*256.0)";
            if (s.act == XFormat::I24_1)
                return "x_q24raw(texture2D(X,vec2((float(" + i + ")+0.5)/xw,ay)))";
            if (s.act == XFormat::I16_1)
                return "x_i16raw(texture2D(X,vec2((float(" + i + ")+0.5)/xw,ay)).rg)";
            return "((texture2D(X,vec2((float((" + i + ")/4)+0.5)/xw,ay))*255.0-128.0)*16.0)";
        };
        return WROW + "vec4 x=vec4(" + fetch(Q + "*4") + "," + fetch(Q + "*4+1") + ","
               + fetch(Q + "*4+2") + "," + fetch(Q + "*4+3") + ");" +
               acc("s", k) + "+=w.x*x.x+w.y*x.y+w.z*x.z+w.w*x.w;";
    }
    string body_add_pair(int k) const {
        const bool lb = lean_body();
        const string w0 = lb ? lean_coord(k, "wt0") : coord(k, "r0");
        const string w1 = lb ? lean_coord(k, "wt1")
                             : coord(k, imin_glsl("r1", to_string(s.rows - 1)));
        if (!s.inline_decode || s.act != XFormat::I16_2 || s.res != XFormat::I16_2 || s.out != XFormat::I16_2) {
            return "vec4 c0=texture2D(W," + w0 + ");" +
                   "vec4 c1=texture2D(W," + w1 + ");" +
                   "vec4 w0=c0*255.0-128.0;vec4 w1=c1*255.0-128.0;" +
                   (s.xrow == "0.5"
                        ? (s.batched_y ? "vec4 x=" + x4q_at(q(k) + "*4", "ay") + ";"
                                       : "vec4 x=X4Q(X," + q(k) + "*4," + AXW + ".0);")
                        : "vec4 x=vec4(X2R(" + q(k) + "*4),X2R(" + q(k) + "*4+2));") +
                   acc("s0", k) + "+=w0.x*x.x+w0.y*x.y+w0.z*x.z+w0.w*x.w;" +
                   acc("s1", k) + "+=w1.x*x.x+w1.y*x.y+w1.z*x.z+w1.w*x.w;";
        }
        const string dec = lb ? "c0*255.0;vec4 w1=c1*255.0;"
                              : "c0*255.0-128.0;vec4 w1=c1*255.0-128.0;";
        return "vec4 c0=texture2D(W," + w0 + ");" +
               "vec4 c1=texture2D(W," + w1 + ");" +
               "vec4 w0=" + dec +
               (lb ? act_named_lean(k, add_pair_xrow()) + "xsum+=a0+a1+a2+a3;"
                   : act_named(k, add_pair_xrow())) +
               acc("s0", k) + "+=w0.x*a0+w0.y*a1+w0.z*a2+w0.w*a3;" +
               acc("s1", k) + "+=w1.x*a0+w1.y*a1+w1.z*a2+w1.w*a3;";
    }

    string body_i16(int k) const {
        const string Q = q(k);
        const string TW = to_string((s.cols + 1) / 2);
        // `batched_y`: the same fetch as X2Q with the batch row in place of the
        // single row.  X2Q is a macro with the row baked in (xformat owns the
        // codec bodies), so the height-batched form names the same decoder and
        // moves only the coordinate -- which is why a router reads back the
        // numbers the serial projection produces.
        const string xf = s.batched_y
            ? "vec2 x=x_i16pairq(texture2D(X,vec2((float(" + Q + ")+0.5)/float(" + TW + "),ay)))"
            : "vec2 x=X2Q(X,2*" + Q + "," + AXW + ".0)";
        return "vec4 c=texture2D(W,vec2((float(" + Q + ")+0.5)/float(" + TW + "),"
               "(float(r)+0.5)/float(" + ROWS + ")));"
               "float u0=x_i16raw(c.gr);float u1=x_i16raw(c.ab);" + xf + ";" +
               acc("s", k) + "+=u0*x.x;if(2*" + Q + "+1<" + to_string(s.cols) + ")" +
               acc("s", k) + "+=u1*x.y;";
    }
    string body_t3(int k) const {
        const string Q = q(k);
        const bool wide_by = s.batched_y && s.family == KFamily::T3Add &&
                             s.res == XFormat::F32;
        const string act = wide_by
            ? ("vec4 xa=" + x4q_at(Q + "*8", "ay") + ";" +
               "vec4 xb=" + x4q_at(Q + "*8+4", "ay") + ";")
            : (s.batched_y
               ? q4_act(Q + "*8", act_row())
               : ("vec4 xa=X4Q(X," + Q + "*8," + AXW + ".0);"
                  "vec4 xb=X4Q(X," + Q + "*8+4," + AXW + ".0);"));
        return "vec4 c=" + t3_fetch("float(" + Q + ")", "float(t)") + ";"
               "vec2 bb=mix(c.ba,c.rg,1.0-h);" + act +
               acc("s", k) + "+=dot(t3dec(bb.x),xa)+dot(t3dec(bb.y),xb);";
    }
    // The retired shaders_q4.cpp matvec_i4_add_4x4: the RGBA4 single-row
    // residual add (the unpacked-RES arm; the packed pair add is Q4AddPair4's).
    // One 4-bit texel is four weights, so a group step fetches two texels an
    // eight-weight run and the sampler does the decode.
    string body_q4_add4(int k) const {
        const string Q = q(k);
        const string GROUPS = to_string(steps());
        const string TEXW = to_string(s.cols / 4);
        const string act = (s.batched_y && s.res == XFormat::F32)
            ? ("vec4 xa=" + x4q_at("c", "ay") + ";" +
               "vec4 xb=" + x4q_at("c+4", "ay") + ";")
            : (s.batched_y
               ? q4_act("c", act_row())
               : ("vec4 xa=X4Q(X,c," + AXW + ".0);"
                  "vec4 xb=X4Q(X,c+4," + AXW + ".0);"));
        return "vec4 p=texture2D(P,vec2((float(" + Q + ")+0.5)/float(" + GROUPS + "),vr));"
               "float u=65280.0*15.0*ps,v=255.0*15.0*ps;"
               "float sc=p.r*u+p.g*v,mn=x_i16raw(p.ba)*ps;"
               "float xsum=0.0,d=0.0;"
               "for(int t=0;t<4;t++){int c=" + Q + "*32+t*8;" +
               act + q4_xsum() +
               "float c0=(float(" + Q + "*8+t*2)+0.5)*itw,c1=c0+itw;"
               "vec4 w0=texture2D(W,vec2(c0,vr)),w1=texture2D(W,vec2(c1,vr));"
               "d+=w0.x*xa.x+w0.y*xa.y+w0.z*xa.z+w0.w*xa.w+"
               "w1.x*xb.x+w1.y*xb.y+w1.z*xb.z+w1.w*xb.w;}" +
               acc("s", k) + "+=sc*d+mn*xsum;";
    }

    bool t3_lean_body() const {
        return s.t3_lean && s.act == XFormat::I16_2 && s.inline_decode &&
               (s.family == KFamily::T3Pair || s.family == KFamily::T3AddPair ||
                s.family == KFamily::T3PairSwiglu);
    }
    const char* t3_dec_glsl() const {
        if (s.t3_dec == 1) return kT3DotXor;
        if (s.t3_dec == 2) return kT3DecSh24;
        return kT3Dec;
    }
    string t3_dot(const char* byte_expr, const char* vec_expr) const {
        if (s.t3_dec == 1)
            return string("t3dot(") + byte_expr + "," + vec_expr + ")";
        return string("dot(t3dec(") + byte_expr + ")," + vec_expr + ")";
    }
    string t3_lean_note() const {
        if (!t3_lean_body()) return string();
        const int nq = steps();
        const int axw = s.cols / 2;
        const double inv_w = 1.0 / (double)nq;
        const double inv_x = 1.0 / (double)axw;
        const float adv = lean_literal((double)K / (double)nq);
        float g = 0.0f;
        double worst = 0.0;
        const int iters = nq / K;
        for (int q = 0; q < iters; ++q) {
            for (int k = 0; k < K; ++k) {
                const double Q = (double)(q * K + k);
                const float wc = lean_literal(((double)k + 0.5) * inv_w);
                const double dw = std::fabs(((double)g + wc) - (Q + 0.5) * inv_w) * nq;
                if (dw > worst) worst = dw;
                for (int j = 0; j < 4; ++j) {
                    const float xc = lean_literal(((double)(4 * k + j) + 0.5) * inv_x);
                    const double dx = std::fabs(((double)g + xc) - (4.0 * Q + j + 0.5) * inv_x) * axw;
                    if (dx > worst) worst = dx;
                }
            }
            g += adv;
        }
        if (worst >= 0.5) {
            fprintf(stderr, "kernel_gen: t3_lean drifts %.4f texel on cols=%d K=%d (limit 0.5)\n",
                    worst, s.cols, K);
            abort();
        }
        return (s.t3_tiles <= 1 ? "float wt=(float(t)+0.5)/" + to_string(s.t3_th) + ".0;" : string()) +
               "float tg=0.0;";
    }
    // The retired shaders_t3.cpp matvec_t3_pair: two output rows a fragment, so
    // all four bytes of one weight fetch are used (b0,b1 = row 2t's two column
    // groups, b2,b3 = row 2t+1's) and the activation fetch feeds both dots.
    string body_t3_pair(int k) const {
        if (t3_lean_body()) {
            const int nq = steps();
            const int axw = s.cols / 2;
            const double inv_w = 1.0 / (double)nq;
            const double inv_x = 1.0 / (double)axw;
            const string line = s.batched_y ? "ay" : "0.5";
            const string wfetch = s.t3_tiles <= 1
                ? "texture2D(W,vec2(tg+" + fnum(((double)k + 0.5) * inv_w) + ",wt))"
                : "texture2D(W,vec2((float(" + q(k) + ")+float(int(float(t)/" +
                  to_string(s.t3_th) + ".0))*" + to_string(nq) + ".0+0.5)/(" +
                  to_string(nq) + ".0*" + to_string(s.t3_tiles) + ".0),(mod(float(t)," +
                  to_string(s.t3_th) + ".0)+0.5)/" + to_string(s.t3_th) + ".0))";
            if (s.x_h2 && !s.batched_y) {
                const int axw2 = s.cols / 4;
                const double inv_x2 = 1.0 / (double)axw2;
                const string xa0 = "tg+" + fnum(((double)(2 * k) + 0.5) * inv_x2);
                const string xa1 = "tg+" + fnum(((double)(2 * k + 1) + 0.5) * inv_x2);
                return "vec4 c=" + wfetch + ";"
                       "vec4 t0=texture2D(X,vec2(" + xa0 + ",0.25));"
                       "vec4 t1=texture2D(X,vec2(" + xa0 + ",0.75));"
                       "vec4 t2=texture2D(X,vec2(" + xa1 + ",0.25));"
                       "vec4 t3=texture2D(X,vec2(" + xa1 + ",0.75));"
                       "vec4 xa=vec4(dA(t0),dB(t0),dA(t1),dB(t1));"
                       "vec4 xb=vec4(dA(t2),dB(t2),dA(t3),dB(t3));" +
                       acc("s0", k) + "+=" + t3_dot("c.r", "xa") + "+" + t3_dot("c.g", "xb") + ";" +
                       acc("s1", k) + "+=" + t3_dot("c.b", "xa") + "+" + t3_dot("c.a", "xb") + ";";
            }
            const string x0 = "tg+" + fnum(((double)(4 * k) + 0.5) * inv_x);
            const string x1 = "tg+" + fnum(((double)(4 * k + 1) + 0.5) * inv_x);
            const string x2 = "tg+" + fnum(((double)(4 * k + 2) + 0.5) * inv_x);
            const string x3 = "tg+" + fnum(((double)(4 * k + 3) + 0.5) * inv_x);
            return "vec4 c=" + wfetch + ";"
                   "vec4 t0=texture2D(X,vec2(" + x0 + "," + line + "));"
                   "vec4 t1=texture2D(X,vec2(" + x1 + "," + line + "));"
                   "vec4 t2=texture2D(X,vec2(" + x2 + "," + line + "));"
                   "vec4 t3=texture2D(X,vec2(" + x3 + "," + line + "));"
                   "vec4 xa=vec4(dA(t0),dB(t0),dA(t1),dB(t1));"
                   "vec4 xb=vec4(dA(t2),dB(t2),dA(t3),dB(t3));" +
                   acc("s0", k) + "+=" + t3_dot("c.r", "xa") + "+" + t3_dot("c.g", "xb") + ";" +
                   acc("s1", k) + "+=" + t3_dot("c.b", "xa") + "+" + t3_dot("c.a", "xb") + ";";
        }
        const string Q = q(k);
        const string act = s.batched_y
            ? q4_act(Q + "*8", act_row())
            : ("vec4 xa=X4Q(X," + Q + "*8," + AXW + ".0);"
               "vec4 xb=X4Q(X," + Q + "*8+4," + AXW + ".0);");
        return "vec4 c=" + t3_fetch("float(" + Q + ")", "float(t)") + ";" + act +
               acc("s0", k) + "+=" + t3_dot("c.r", "xa") + "+" + t3_dot("c.g", "xb") + ";" +
               acc("s1", k) + "+=" + t3_dot("c.b", "xa") + "+" + t3_dot("c.a", "xb") + ";";
    }
    string body_t3_pair_swiglu(int k) const {
        if (t3_lean_body()) {
            const int nq = steps();
            const int axw = s.cols / 2;
            const double inv_w = 1.0 / (double)nq;
            const double inv_x = 1.0 / (double)axw;
            const string line = s.batched_y ? "ay" : "0.5";
            const string coord = s.t3_tiles <= 1
                ? "vec2(tg+" + fnum(((double)k + 0.5) * inv_w) + ",wt)"
                : "vec2((float(" + q(k) + ")+float(int(float(t)/" +
                  to_string(s.t3_th) + ".0))*" + to_string(nq) + ".0+0.5)/(" +
                  to_string(nq) + ".0*" + to_string(s.t3_tiles) + ".0),(mod(float(t)," +
                  to_string(s.t3_th) + ".0)+0.5)/" + to_string(s.t3_th) + ".0)";
            const string x0 = "tg+" + fnum(((double)(4 * k) + 0.5) * inv_x);
            const string x1 = "tg+" + fnum(((double)(4 * k + 1) + 0.5) * inv_x);
            const string x2 = "tg+" + fnum(((double)(4 * k + 2) + 0.5) * inv_x);
            const string x3 = "tg+" + fnum(((double)(4 * k + 3) + 0.5) * inv_x);
            return "vec4 c1=texture2D(W1," + coord + ");"
                   "vec4 c2=texture2D(W2," + coord + ");"
                   "vec4 t0=texture2D(X,vec2(" + x0 + "," + line + "));"
                   "vec4 t1=texture2D(X,vec2(" + x1 + "," + line + "));"
                   "vec4 t2=texture2D(X,vec2(" + x2 + "," + line + "));"
                   "vec4 t3=texture2D(X,vec2(" + x3 + "," + line + "));"
                   "vec4 xa=vec4(dA(t0),dB(t0),dA(t1),dB(t1));"
                   "vec4 xb=vec4(dA(t2),dB(t2),dA(t3),dB(t3));" +
                   acc("s10", k) + "+=" + t3_dot("c1.r", "xa") + "+" + t3_dot("c1.g", "xb") + ";" +
                   acc("s11", k) + "+=" + t3_dot("c1.b", "xa") + "+" + t3_dot("c1.a", "xb") + ";" +
                   acc("s20", k) + "+=" + t3_dot("c2.r", "xa") + "+" + t3_dot("c2.g", "xb") + ";" +
                   acc("s21", k) + "+=" + t3_dot("c2.b", "xa") + "+" + t3_dot("c2.a", "xb") + ";";
        }
        const string Q = q(k);
        const string act = s.batched_y
            ? q4_act(Q + "*8", act_row())
            : ("vec4 xa=X4Q(X," + Q + "*8," + AXW + ".0);"
               "vec4 xb=X4Q(X," + Q + "*8+4," + AXW + ".0);");
        const string nq = to_string(steps()) + ".0";
        auto wf = [&](const char* tex) {
            if (s.t3_tiles <= 1)
                return string("texture2D(") + tex + ",vec2((float(" + Q + ")+0.5)/" + nq +
                       ",(float(t)+0.5)/" + to_string(s.t3_th) + ".0))";
            return string("texture2D(") + tex + ",vec2((float(" + Q + ")+float(int(float(t)/" +
                   to_string(s.t3_th) + ".0))*" + nq + "+0.5)/(" + nq + "*" +
                   to_string(s.t3_tiles) + ".0),(mod(float(t)," + to_string(s.t3_th) +
                   ".0)+0.5)/" + to_string(s.t3_th) + ".0))";
        };
        return "vec4 c1=" + wf("W1") + ";vec4 c2=" + wf("W2") + ";" + act +
               acc("s10", k) + "+=" + t3_dot("c1.r", "xa") + "+" + t3_dot("c1.g", "xb") + ";" +
               acc("s11", k) + "+=" + t3_dot("c1.b", "xa") + "+" + t3_dot("c1.a", "xb") + ";" +
               acc("s20", k) + "+=" + t3_dot("c2.r", "xa") + "+" + t3_dot("c2.g", "xb") + ";" +
               acc("s21", k) + "+=" + t3_dot("c2.b", "xa") + "+" + t3_dot("c2.a", "xb") + ";";
    }
    string body_q4_row(int k) const {
        const string Q = q(k);
        const string GROUPS = to_string(steps());
        const string TEXW = to_string(s.cols / 8);
        return "vec4 p=texture2D(P,vec2((float(" + Q + ")+0.5)/float(" + GROUPS + "),"
               "(float(r)+0.5)/float(" + ROWS + ")));"
               "float sc=x_i16raw(p.rg)*ps;float mn=x_i16raw(p.ba)*ps;"
               "for(int t=0;t<4;t++){int c=" + Q + "*32+t*8;"
               "vec4 w=texture2D(W,vec2((float(" + Q + "*4+t)+0.5)/float(" + TEXW + "),"
               "(float(r)+0.5)/float(" + ROWS + ")));" +
               q4_taps() + q4_act("c", act_row()) +
               "float d0=l0*xa.x+h0*xa.y;"
               "float d1=l1*xa.z+h1*xa.w;"
               "float d2=l2*xb.x+h2*xb.y;"
               "float d3=l3*xb.z+h3*xb.w;" +
               acc("s", k) + "+=sc*(d0+d1+d2+d3)" + q4_mint() + ";}";
    }
    string body_q4_add(int k) const {
        const string Q = q(k);
        const string GROUPS = to_string(steps());
        const string TEXW = to_string(s.cols / 8);
        const string act = (s.batched_y && s.res == XFormat::F32)
            ? ("vec4 xa=" + x4q_at("c", "ay") + ";" +
               "vec4 xb=" + x4q_at("c+4", "ay") + ";")
            : (s.batched_y
               ? q4_act("c", act_row())
               : ("vec4 xa=X4Q(X,c," + AXW + ".0);"
                  "vec4 xb=X4Q(X,c+4," + AXW + ".0);"));
        return "vec4 p=texture2D(P,vec2((float(" + Q + ")+0.5)/float(" + GROUPS + "),"
               "(float(r)+0.5)/float(" + ROWS + ")));"
               "float sc=x_i16raw(p.rg)*ps;float mn=x_i16raw(p.ba)*ps;"
               "for(int t=0;t<4;t++){int c=" + Q + "*32+t*8;"
               "vec4 w=texture2D(W,vec2((float(" + Q + "*4+t)+0.5)/float(" + TEXW + "),"
               "(float(r)+0.5)/float(" + ROWS + ")));" +
               q4_taps() + act +
               "float d0=l0*xa.x+h0*xa.y;"
               "float d1=l1*xa.z+h1*xa.w;"
               "float d2=l2*xb.x+h2*xb.y;"
               "float d3=l3*xb.z+h3*xb.w;" +
               acc("s", k) + "+=sc*(d0+d1+d2+d3)" + q4_mint() + ";}";
    }

    // shaders_q4.cpp's packed-nibble pair family (Q4_FMT=0).  A fragment is one
    // output row of two weight planes, the activation decode shared, and the
    // group's 32 taps summed as a TREE (d1/d2 vs t1..t4) -- the order
    // probes/sumorder_probe measured as necessary on VC4.
    string body_q4_pair(int k) const {
        const string Q = q(k);
        const string TEXW = to_string(s.cols / 8);
        const string GROUPS = to_string(steps());
        return "vec4 q1=texture2D(P1,vec2((float(" + Q + ")+0.5)/float(" + GROUPS + "),"
               "(float(r)+0.5)/float(" + ROWS + ")));"
               "vec4 q2=texture2D(P2,vec2((float(" + Q + ")+0.5)/float(" + GROUPS + "),"
               "(float(r)+0.5)/float(" + ROWS + ")));"
               "float sa1=x_i16raw(q1.rg)*ps1,ma1=x_i16raw(q1.ba)*ps1;"
               "float sa2=x_i16raw(q2.rg)*ps2,ma2=x_i16raw(q2.ba)*ps2;"
               "float xsum=0.0,t1=0.0,t2=0.0,t3=0.0,t4=0.0;"
               "for(int q=0;q<4;q++){int c=" + Q + "*32+q*8;"
               "vec4 xa=X4Q(X,c," + AXW + ".0);"
               "vec4 xb=X4Q(X,c+4," + AXW + ".0);" +
               q4_xsum() +
               "vec4 w0=texture2D(W1,vec2((float(" + Q + "*4+q)+0.5)/float(" + TEXW + "),"
               "(float(r)+0.5)/float(" + ROWS + ")));"
               "float p1=dot4(w0,xa,xb);"
               "w0=texture2D(W2,vec2((float(" + Q + "*4+q)+0.5)/float(" + TEXW + "),"
               "(float(r)+0.5)/float(" + ROWS + ")));"
               "float p2=dot4(w0,xa,xb);"
               "if(q==0){t1=p1;t2=p2;}else if(q==1){t1+=p1;t2+=p2;}"
               "else if(q==2){t3=p1;t4=p2;}else{t3+=p1;t4+=p2;}}"
               "s1+=sa1*((t1+t3))+ma1*xsum;s2+=sa2*((t2+t4))+ma2*xsum;";
    }

    // shaders_q4.cpp's packed-nibble fused gate: two rows a fragment, the row
    // pair sharing one activation decode and one xsum, each row's w1/w3 dots
    // swiglu-d in-kernel, the two results written as one q16 pair.
    string body_q4_pair_swiglu(int k) const {
        const string Q = q(k);
        const string TEXW = to_string(s.cols / 8);
        const string GROUPS = to_string(steps());
        const string TAIL = "dot4(w0,xa,xb);";
        const string R0 = "(u0+0.5)/float(" + ROWS + ")";
        const string R1 = "(u1+0.5)/float(" + ROWS + ")";
        auto wtap = [&](const char* dst, const char* W, const string& row, int idx) {
            const string decl = idx == 0 ? "vec4 w0=texture2D(" : "w0=texture2D(";
            return decl + W + ",vec2((float(" + Q + "*4+q)+0.5)/float(" + TEXW + ")," +
                   row + "));" + dst + "+=" + TAIL;
        };
        return "vec4 q1=texture2D(P1,vec2((float(" + Q + ")+0.5)/float(" + GROUPS + ")," + R0 + "));"
               "vec4 q2=texture2D(P2,vec2((float(" + Q + ")+0.5)/float(" + GROUPS + ")," + R0 + "));"
               "vec4 p1=texture2D(P1,vec2((float(" + Q + ")+0.5)/float(" + GROUPS + ")," + R1 + "));"
               "vec4 p2=texture2D(P2,vec2((float(" + Q + ")+0.5)/float(" + GROUPS + ")," + R1 + "));"
               "float sa1=x_i16raw(q1.rg)*ps1,ma1=x_i16raw(q1.ba)*ps1;"
               "float sa2=x_i16raw(q2.rg)*ps2,ma2=x_i16raw(q2.ba)*ps2;"
               "float sb1=x_i16raw(p1.rg)*ps1,mb1=x_i16raw(p1.ba)*ps1;"
               "float sb2=x_i16raw(p2.rg)*ps2,mb2=x_i16raw(p2.ba)*ps2;"
               "float xsum=0.0,d1=0.0,d2=0.0,e1=0.0,e2=0.0;"
               "for(int q=0;q<4;q++){int c=" + Q + "*32+q*8;" +
               q4_act("c", act_row()) + q4_xsum() +
               wtap("d1", "W1", R0, 0) + wtap("d2", "W2", R0, 1) +
               wtap("e1", "W1", R1, 2) + wtap("e2", "W2", R1, 3) + "}" +
               "s10+=sa1*d1+ma1*xsum;s20+=sa2*d2+ma2*xsum;"
               "s11+=sb1*e1+mb1*xsum;s21+=sb2*e2+mb2*xsum;";
    }

    // shaders_q4.cpp's packed-nibble two-row residual add: rows 2t and 2t+1
    // share one activation decode and one residual fetch, written as a raw q16
    // pair (the accumulator is in raw q16 units, not activation units).
    string body_q4_add_pair(int k) const {
        const string Q = q(k);
        const string TEXW = to_string(s.cols / 8);
        const string GROUPS = to_string(steps());
        const string R0 = "(float(r0)+0.5)/float(" + ROWS + ")";
        const string R1 = "(float(r1)+0.5)/float(" + ROWS + ")";
        return "vec4 pa=texture2D(P,vec2((float(" + Q + ")+0.5)/float(" + GROUPS + ")," + R0 + "));"
               "vec4 pb=texture2D(P,vec2((float(" + Q + ")+0.5)/float(" + GROUPS + ")," + R1 + "));"
               "float sa=x_i16raw(pa.rg)*ps,ma=x_i16raw(pa.ba)*ps;"
               "float sb=x_i16raw(pb.rg)*ps,mb=x_i16raw(pb.ba)*ps;"
               "float xsum=0.0,dota=0.0,dotb=0.0;"
               "for(int q=0;q<4;q++){int c=" + Q + "*32+q*8;" +
               q4_act("c", act_row()) + q4_xsum() +
               "vec4 w0=texture2D(W,vec2((float(" + Q + "*4+q)+0.5)/float(" + TEXW + ")," + R0 + "));"
               "dota+=dot4(w0,xa,xb);"
               "w0=texture2D(W,vec2((float(" + Q + "*4+q)+0.5)/float(" + TEXW + ")," + R1 + "));"
               "dotb+=dot4(w0,xa,xb);}"
               "s0+=sa*dota+ma*xsum;s1+=sb*dotb+mb*xsum;";
    }

    // shaders_q4.cpp's matvec_i4_add_pair_4x4 (the Q4_FMT=rgba4 residual add):
    // two output rows a fragment, one RGBA4 texel a four-weight group step on
    // each row, the group scale from the P plane.  The builder's default arm
    // only; the 4x4 pricing probes that used to vary it are retired.
    string body_q4_add_pair4(int k) const {
        const string Q = q(k);
        const string GROUPS = to_string(steps());
        const string TEXW = to_string(s.cols / 4);
        const auto D8 = [](const char* d, const char* w0, const char* w1) {
            const string w(w0), v(w1);
            return string(d) + "+=" + w + ".x*xa.x+" + w + ".y*xa.y+" + w + ".z*xa.z+" +
                   w + ".w*xa.w+" + v + ".x*xb.x+" + v + ".y*xb.y+" + v + ".z*xb.z+" +
                   v + ".w*xb.w;";
        };
        return "vec4 pa=texture2D(P,vec2((float(" + Q + ")+0.5)/float(" + GROUPS + "),v0r));"
               "vec4 pb=texture2D(P,vec2((float(" + Q + ")+0.5)/float(" + GROUPS + "),v1r));"
               "float u1s=65280.0*15.0*ps,v1s=255.0*15.0*ps;"
               "float sa=pa.r*u1s+pa.g*v1s,sb=pb.r*u1s+pb.g*v1s;"
               "float ma=x_i16raw(pa.ba)*ps,mb=x_i16raw(pb.ba)*ps;"
               "float xsum=0.0,dota=0.0,dotb=0.0;"
               "for(int q=0;q<4;q++){int c=" + Q + "*32+q*8;" +
               q4_act("c", act_row()) + q4_xsum() +
               "float c0=(float(" + Q + "*8+q*2)+0.5)*itw,c1=c0+itw;"
               "vec4 wq0=texture2D(W,vec2(c0,v0r)),wq1=texture2D(W,vec2(c1,v0r));" +
               D8("dota", "wq0", "wq1") +
               "vec4 wr0=texture2D(W,vec2(c0,v1r)),wr1=texture2D(W,vec2(c1,v1r));" +
               D8("dotb", "wr0", "wr1") + "}" +
               acc("s0", k) + "+=sa*dota+ma*xsum;" +
               acc("s1", k) + "+=sb*dotb+mb*xsum;";
    }

    // shaders_q4.cpp's i4_gate_flat8b (the shipped Q4_FMT=rgba4 fused gate):
    // one flat loop over eight-weight steps, the group boundary carried as
    // q-g*4==0 / ==3, four accumulators (two rows x gate/up) committed once a
    // group, and the temporaries shared across the whole loop.  Because the
    // state is shared, a strip K is a PURE UNROLL of K consecutive steps: the
    // iteration order, the reset/commit points and every sum are the shipped
    // ones, so the K=2 text is the K=1 text with the index substituted.
    string body_q4_pair_swiglu4(int k) const {
        const string Q = q(k);
        const string GROUPS = to_string((s.cols + 31) / 32);
        const string TEXW = to_string(s.cols / 4);
        const auto DOT8 = [](const char* w0, const char* w1) {
            const string a(w0), b(w1);
            return a + ".x*xa.x+" + a + ".y*xa.y+" + a + ".z*xa.z+" + a + ".w*xa.w+" +
                   b + ".x*xb.x+" + b + ".y*xb.y+" + b + ".z*xb.z+" + b + ".w*xb.w";
        };
        return "int g=" + Q + "/4;"
               "if(" + Q + "-g*4==0){"
               "d1=0.0;d2=0.0;e1=0.0;e2=0.0;xsum=0.0;"
               "float gp=(float(g)+0.5)/float(" + GROUPS + ");"
               "vec4 q1=texture2D(P1,vec2(gp,v0r)),q2=texture2D(P2,vec2(gp,v0r));"
               "vec4 p1=texture2D(P1,vec2(gp,v1r)),p2=texture2D(P2,vec2(gp,v1r));"
               "sa1=q1.r*u1s+q1.g*v1s;sa2=q2.r*u2s+q2.g*v2s;"
               "sb1=p1.r*u1s+p1.g*v1s;sb2=p2.r*u2s+p2.g*v2s;"
               "ma1=x_i16raw(q1.ba)*ps1;ma2=x_i16raw(q2.ba)*ps2;"
               "mb1=x_i16raw(p1.ba)*ps1;mb2=x_i16raw(p2.ba)*ps2;}"
               "int c=" + Q + "*8;" +
               q4_act("c", act_row()) + q4_xsum() +
               "float c0=(float(" + Q + "*2)+0.5)*itw,c1=c0+itw;"
               "vec4 wt0=texture2D(W1,vec2(c0,v0r)),wt1=texture2D(W1,vec2(c1,v0r));"
               "d1+=" + DOT8("wt0", "wt1") + ";"
               "vec4 wt2=texture2D(W2,vec2(c0,v0r)),wt3=texture2D(W2,vec2(c1,v0r));"
               "d2+=" + DOT8("wt2", "wt3") + ";"
               "vec4 wt4=texture2D(W1,vec2(c0,v1r)),wt5=texture2D(W1,vec2(c1,v1r));"
               "e1+=" + DOT8("wt4", "wt5") + ";"
               "vec4 wt6=texture2D(W2,vec2(c0,v1r)),wt7=texture2D(W2,vec2(c1,v1r));"
               "e2+=" + DOT8("wt6", "wt7") + ";"
               "if(" + Q + "-g*4==3){"
               "s10+=sa1*d1+ma1*xsum;s20+=sa2*d2+ma2*xsum;"
               "s11+=sb1*e1+mb1*xsum;s21+=sb2*e2+mb2*xsum;}";
    }

    // shaders_q4.cpp's matvec_i4_4x4 (the Q4_FMT=rgba4 projection matvec:
    // qkv, the conv block's in/out projections): one row a fragment, a group
    // loop with an inner four-step of eight weights, the projection store.
    string body_q4_row4(int k) const {
        const string Q = q(k);
        const string GROUPS = to_string(steps());
        const string TEXW = to_string(s.cols / 4);
        const auto DOT8 = [](const char* w0, const char* w1) {
            const string a(w0), b(w1);
            return a + ".x*xa.x+" + a + ".y*xa.y+" + a + ".z*xa.z+" + a + ".w*xa.w+" +
                   b + ".x*xb.x+" + b + ".y*xb.y+" + b + ".z*xb.z+" + b + ".w*xb.w";
        };
        return "vec4 p=texture2D(P,vec2((float(" + Q + ")+0.5)/float(" + GROUPS + "),vr));"
               "float u=65280.0*15.0*ps,v=255.0*15.0*ps;"
               "float sc=p.r*u+p.g*v,mn=x_i16raw(p.ba)*ps;"
               "float xsum=0.0,d=0.0;"
               "for(int t=0;t<4;t++){int c=" + Q + "*32+t*8;" +
               q4_act("c", act_row()) + q4_xsum() +
               "float c0=(float(" + Q + "*8+t*2)+0.5)*itw,c1=c0+itw;"
               "vec4 w0=texture2D(W,vec2(c0,vr)),w1=texture2D(W,vec2(c1,vr));"
               "d+=" + DOT8("w0", "w1") + ";}" +
               acc("s", k) + "+=sc*d+mn*xsum;";
    }

    // Batched activation fetch for Q4BatchRow / Q4BatchRow4: reads 8 values
    // starting at column `c` from row `ay` of the variable-stride staging
    // texture X (width uniform `xw`).  Arithmetic matches Q4Row / Q4Row4.
    string q4_batch_act(const string& c) const {
        if (s.act == XFormat::I16_2) {
            if (s.inline_decode) {
                return "vec4 t0=texture2D(X,vec2((float(" + c + "/2)+0.5)/xw,ay));"
                       "vec4 t1=texture2D(X,vec2((float(" + c + "/2+1)+0.5)/xw,ay));"
                       "vec4 t2=texture2D(X,vec2((float(" + c + "/2+2)+0.5)/xw,ay));"
                       "vec4 t3=texture2D(X,vec2((float(" + c + "/2+3)+0.5)/xw,ay));"
                       "float a0=dA(t0),a1=dB(t0),a2=dA(t1),a3=dB(t1),"
                       "a4=dA(t2),a5=dB(t2),a6=dA(t3),a7=dB(t3);"
                       "vec4 xa=vec4(a0,a1,a2,a3);vec4 xb=vec4(a4,a5,a6,a7);";
            }
            return "vec4 xa=x_i16quadq(texture2D(X,vec2((float(" + c + "/2)+0.5)/xw,ay)),"
                   "texture2D(X,vec2((float(" + c + "/2+1)+0.5)/xw,ay)));"
                   "vec4 xb=x_i16quadq(texture2D(X,vec2((float(" + c + "/2+2)+0.5)/xw,ay)),"
                   "texture2D(X,vec2((float(" + c + "/2+3)+0.5)/xw,ay)));";
        }
        if (s.act == XFormat::BF16) {
            return "vec4 xa=vec4(x_bf16pair(texture2D(X,vec2((float(" + c + "/2)+0.5)/xw,ay)))*256.0,"
                   "x_bf16pair(texture2D(X,vec2((float(" + c + "/2+1)+0.5)/xw,ay)))*256.0);"
                   "vec4 xb=vec4(x_bf16pair(texture2D(X,vec2((float(" + c + "/2+2)+0.5)/xw,ay)))*256.0,"
                   "x_bf16pair(texture2D(X,vec2((float(" + c + "/2+3)+0.5)/xw,ay)))*256.0);";
        }
        auto fetch = [&](const string& i) -> string {
            if (s.act == XFormat::F32)
                return "(x_f32(texture2D(X,vec2((float(" + i + ")+0.5)/xw,ay)))*256.0)";
            if (s.act == XFormat::I24_1)
                return "x_q24raw(texture2D(X,vec2((float(" + i + ")+0.5)/xw,ay)))";
            return "x_i16raw(texture2D(X,vec2((float(" + i + ")+0.5)/xw,ay)).rg)";
        };
        return "vec4 xa=vec4(" + fetch(c) + "," + fetch(c + "+1") + "," +
               fetch(c + "+2") + "," + fetch(c + "+3") + ");"
               "vec4 xb=vec4(" + fetch(c + "+4") + "," + fetch(c + "+5") + "," +
               fetch(c + "+6") + "," + fetch(c + "+7") + ");";
    }

    string body_q4_batch(int k) const {
        const string Q = q(k);
        const string GROUPS = to_string(steps());
        const string TEXW = to_string(s.cols / 8);
        return "vec4 p=texture2D(P,vec2((float(" + Q + ")+0.5)/float(" + GROUPS + "),"
               "(float(r)+0.5)/float(" + ROWS + ")));"
               "float sc=x_i16raw(p.rg)*ps;float mn=x_i16raw(p.ba)*ps;"
               "for(int t=0;t<4;t++){int c=" + Q + "*32+t*8;"
               "vec4 w=texture2D(W,vec2((float(" + Q + "*4+t)+0.5)/float(" + TEXW + "),"
               "(float(r)+0.5)/float(" + ROWS + ")));" +
               q4_taps() + q4_batch_act("c") +
               "float d0=l0*xa.x+h0*xa.y;"
               "float d1=l1*xa.z+h1*xa.w;"
               "float d2=l2*xb.x+h2*xb.y;"
               "float d3=l3*xb.z+h3*xb.w;" +
               acc("s", k) + "+=sc*(d0+d1+d2+d3)" + q4_mint() + ";}";
    }

    string body_q4_batch4(int k) const {
        const string Q = q(k);
        const string GROUPS = to_string(steps());
        const auto DOT8 = [](const char* w0, const char* w1) {
            const string a(w0), b(w1);
            return a + ".x*xa.x+" + a + ".y*xa.y+" + a + ".z*xa.z+" + a + ".w*xa.w+" +
                   b + ".x*xb.x+" + b + ".y*xb.y+" + b + ".z*xb.z+" + b + ".w*xb.w";
        };
        return "vec4 p=texture2D(P,vec2((float(" + Q + ")+0.5)/float(" + GROUPS + "),vr));"
               "float u=65280.0*15.0*ps,v=255.0*15.0*ps;"
               "float sc=p.r*u+p.g*v,mn=x_i16raw(p.ba)*ps;"
               "float xsum=0.0,d=0.0;"
               "for(int t=0;t<4;t++){int c=" + Q + "*32+t*8;" +
               q4_batch_act("c") + q4_xsum() +
               "float c0=(float(" + Q + "*8+t*2)+0.5)*itw,c1=c0+itw;"
               "vec4 w0=texture2D(W,vec2(c0,vr)),w1=texture2D(W,vec2(c1,vr));"
               "d+=" + DOT8("w0", "w1") + ";}" +
               acc("s", k) + "+=sc*d+mn*xsum;";
    }

    // ---- the q4 lean body (Q4_LEAN) ---------------------------------------
    // Only the three 4x4 families' inline I16_2 bodies, and only when the
    // caller asks: the shipped text is byte-identical without it, so the
    // digest table and the matrix pin do not move by default.  The group
    // plane has no zero point, so only the coordinate half exists here.
    bool lean_q4_body() const {
        if (!s.q4_lean || !s.inline_decode) return false;
        if (s.act != XFormat::I16_2 && s.act != XFormat::F32) return false;
        switch (s.family) {
            case KFamily::Q4Row4:
            case KFamily::Q4Add4:
                return !s.batched_y || s.family == KFamily::Q4Row4;
            case KFamily::Q4AddPair4:
            case KFamily::Q4PairLogits4:
            case KFamily::Q4PairSwiglu4:
                return true;
            default:
                return false;
        }
    }
    string q4_lean_decls() const {
        if (!lean_q4_body()) return string();
        const bool flat = s.family == KFamily::Q4PairSwiglu4;
        const bool xh2 = s.x_h2 && s.act == XFormat::I16_2 && !s.batched_y;
        const int pt = xh2 ? 4 : x_per_texel(s.act);
        const LeanQ4Note& note = lean_note_q4(s.cols, flat ? 8 : 32, !flat, K, steps() / K, pt);
        if (!note.ok) abort();  // the message is printed by lean_note_q4()
        string out = note.text;
        out += "float G=0.0;";
        const int xw = xh2 ? (s.cols / 4) : x_texels(s.cols, s.act);
        out += "float q4ix=" + fnum(1.0 / xw) + ";";
        if ((s.h2 && s.family == KFamily::Q4PairLogits4) || s.family == KFamily::Q4Add4)
            out += "float u1s=65280.0*15.0*ps,v1s=255.0*15.0*ps;";
        return out;
    }
    // The activation texels of one eight-column step, from the hoisted
    // coordinate.  I16_2 fetches four texels (two values each via dA/dB);
    // F32 fetches eight texels (one float each via x_f32 * 256.0).
    string q4_lean_act(const char* idx, const char* row = "0.5") const {
        const string I = string(idx);
        const string R = string(row);
        if (s.act == XFormat::F32) {
            return "vec4 xa=vec4("
                   "x_f32(texture2D(X,vec2(xq+float(" + I + "*8+0)*q4ix," + R + "))),"
                   "x_f32(texture2D(X,vec2(xq+float(" + I + "*8+1)*q4ix," + R + "))),"
                   "x_f32(texture2D(X,vec2(xq+float(" + I + "*8+2)*q4ix," + R + "))),"
                   "x_f32(texture2D(X,vec2(xq+float(" + I + "*8+3)*q4ix," + R + "))))*256.0;"
                   "vec4 xb=vec4("
                   "x_f32(texture2D(X,vec2(xq+float(" + I + "*8+4)*q4ix," + R + "))),"
                   "x_f32(texture2D(X,vec2(xq+float(" + I + "*8+5)*q4ix," + R + "))),"
                   "x_f32(texture2D(X,vec2(xq+float(" + I + "*8+6)*q4ix," + R + "))),"
                   "x_f32(texture2D(X,vec2(xq+float(" + I + "*8+7)*q4ix," + R + "))))*256.0;";
        }
        if (s.x_h2 && !s.batched_y) {
            return "float xu0=xq+float(" + I + "*2)*q4ix,xu1=xu0+q4ix;"
                   "vec4 t0=texture2D(X,vec2(xu0,0.25));"
                   "vec4 t1=texture2D(X,vec2(xu0,0.75));"
                   "vec4 t2=texture2D(X,vec2(xu1,0.25));"
                   "vec4 t3=texture2D(X,vec2(xu1,0.75));"
                   "float a0=dA(t0),a1=dB(t0),a2=dA(t1),a3=dB(t1),"
                   "a4=dA(t2),a5=dB(t2),a6=dA(t3),a7=dB(t3);"
                   "vec4 xa=vec4(a0,a1,a2,a3);vec4 xb=vec4(a4,a5,a6,a7);";
        }
        return "vec4 t0=texture2D(X,vec2(xq+float(" + I + "*4+0)*q4ix," + R + "));"
               "vec4 t1=texture2D(X,vec2(xq+float(" + I + "*4+1)*q4ix," + R + "));"
               "vec4 t2=texture2D(X,vec2(xq+float(" + I + "*4+2)*q4ix," + R + "));"
               "vec4 t3=texture2D(X,vec2(xq+float(" + I + "*4+3)*q4ix," + R + "));"
               "float a0=dA(t0),a1=dB(t0),a2=dA(t1),a3=dB(t1),"
               "a4=dA(t2),a5=dB(t2),a6=dA(t3),a7=dB(t3);"
               "vec4 xa=vec4(a0,a1,a2,a3);vec4 xb=vec4(a4,a5,a6,a7);";
    }
    string q4_lean_act_at(const char* row = "0.5") const {
        // The flat gate has no inner step loop: its texels are j=0..3 (I16_2)
        // or j=0..7 (F32).
        const string R = string(row);
        if (s.act == XFormat::F32) {
            return "vec4 xa=vec4("
                   "x_f32(texture2D(X,vec2(xq+float(0)*q4ix," + R + "))),"
                   "x_f32(texture2D(X,vec2(xq+float(1)*q4ix," + R + "))),"
                   "x_f32(texture2D(X,vec2(xq+float(2)*q4ix," + R + "))),"
                   "x_f32(texture2D(X,vec2(xq+float(3)*q4ix," + R + "))))*256.0;"
                   "vec4 xb=vec4("
                   "x_f32(texture2D(X,vec2(xq+float(4)*q4ix," + R + "))),"
                   "x_f32(texture2D(X,vec2(xq+float(5)*q4ix," + R + "))),"
                   "x_f32(texture2D(X,vec2(xq+float(6)*q4ix," + R + "))),"
                   "x_f32(texture2D(X,vec2(xq+float(7)*q4ix," + R + "))))*256.0;";
        }
        return "vec4 t0=texture2D(X,vec2(xq+float(0)*q4ix," + R + "));"
               "vec4 t1=texture2D(X,vec2(xq+float(1)*q4ix," + R + "));"
               "vec4 t2=texture2D(X,vec2(xq+float(2)*q4ix," + R + "));"
               "vec4 t3=texture2D(X,vec2(xq+float(3)*q4ix," + R + "));"
               "float a0=dA(t0),a1=dB(t0),a2=dA(t1),a3=dB(t1),"
               "a4=dA(t2),a5=dB(t2),a6=dA(t3),a7=dB(t3);"
               "vec4 xa=vec4(a0,a1,a2,a3);vec4 xb=vec4(a4,a5,a6,a7);";
    }
    string body_q4_row4_lean(int k) const {
        const string GQ = K == 1 ? string("G") : "(G+" + to_string(k) + ")";
        const string GROUPS = to_string(steps());
        const double xadv = 32.0 / x_per_texel(s.act);
        const string DOT = "w0.x*xa.x+w0.y*xa.y+w0.z*xa.z+w0.w*xa.w+"
                           "w1.x*xb.x+w1.y*xb.y+w1.z*xb.z+w1.w*xb.w";
        return "float gq=" + GQ + ";"
               "vec4 p=texture2D(P,vec2((gq+0.5)/float(" + GROUPS + "),vr));"
               "float u=65280.0*15.0*ps,v=255.0*15.0*ps;"
               "float sc=p.r*u+p.g*v,mn=x_i16raw(p.ba)*ps;"
               "float xsum=0.0,d=0.0;"
               "float wq=gq*" + fnum(8.0 / (s.cols / 4)) + "+" + fnum(0.5 / (s.cols / 4)) +
               ",xq=gq*" + fnum(xadv / x_texels(s.cols, s.act)) + "+" +
               fnum(0.5 / x_texels(s.cols, s.act)) + ";"
               "for(int t=0;t<4;t++){" + q4_lean_act("t", act_row()) +
               "xsum+=xa.x+xa.y+xa.z+xa.w+xb.x+xb.y+xb.z+xb.w;"
               "float c0=wq+float(t*2)*itw,c1=c0+itw;"
               "vec4 w0=texture2D(W,vec2(c0,vr)),w1=texture2D(W,vec2(c1,vr));"
               "d+=" + DOT + ";}" +
               acc("s", k) + "+=sc*d+mn*xsum;";
    }
    string body_q4_add4_lean(int k) const {
        const string GQ = K == 1 ? string("G") : "(G+" + to_string(k) + ")";
        const string GROUPS = to_string(steps());
        const bool xh2 = s.x_h2 && s.act == XFormat::I16_2 && !s.batched_y;
        const int xw = xh2 ? (s.cols / 4) : x_texels(s.cols, s.act);
        const double xadv = xh2 ? 8.0 : (32.0 / x_per_texel(s.act));
        const string DOT = "w0.x*xa.x+w0.y*xa.y+w0.z*xa.z+w0.w*xa.w+"
                           "w1.x*xb.x+w1.y*xb.y+w1.z*xb.z+w1.w*xb.w";
        // Defer P fetch past the inner 4-step loop to free sc/mn live registers on VC4.
        return "float gq=" + GQ + ";"
               "float xsum=0.0,d=0.0;"
               "float wq=gq*" + fnum(8.0 / (s.cols / 4)) + "+" + fnum(0.5 / (s.cols / 4)) +
               ",xq=gq*" + fnum(xadv / xw) + "+" + fnum(0.5 / xw) + ";"
               "for(int t=0;t<4;t++){" + q4_lean_act("t", act_row()) +
               "xsum+=xa.x+xa.y+xa.z+xa.w+xb.x+xb.y+xb.z+xb.w;"
               "float c0=wq+float(t*2)*itw,c1=c0+itw;"
               "vec4 w0=texture2D(W,vec2(c0,vr)),w1=texture2D(W,vec2(c1,vr));"
               "d+=" + DOT + ";}"
               "vec4 p=texture2D(P,vec2((gq+0.5)/float(" + GROUPS + "),vr));"
               "float sc=p.r*u1s+p.g*v1s,mn=x_i16raw(p.ba)*ps;" +
               acc("s", k) + "+=sc*d+mn*xsum;";
    }
    string body_q4_add_pair4_lean(int k) const {
        const string GQ = K == 1 ? string("G") : "(G+" + to_string(k) + ")";
        const string GROUPS = to_string(steps());
        const double xadv = 32.0 / x_per_texel(s.act);
        const auto D8 = [](const char* d, const char* w0, const char* w1) {
            const string a(w0), c(w1);
            return string(d) + "+=" + a + ".x*xa.x+" + a + ".y*xa.y+" + a + ".z*xa.z+" +
                   a + ".w*xa.w+" + c + ".x*xb.x+" + c + ".y*xb.y+" + c + ".z*xb.z+" +
                   c + ".w*xb.w;";
        };
        const string pfetch =
               "vec4 pa=texture2D(P,vec2((gq+0.5)/float(" + GROUPS + "),v0r));"
               "vec4 pb=texture2D(P,vec2((gq+0.5)/float(" + GROUPS + "),v1r));" +
               ((s.h2 && s.family == KFamily::Q4PairLogits4) ? string()
                : "float u1s=65280.0*15.0*ps,v1s=255.0*15.0*ps;") +
               "float sa=pa.r*u1s+pa.g*v1s,sb=pb.r*u1s+pb.g*v1s;"
               "float ma=x_i16raw(pa.ba)*ps,mb=x_i16raw(pb.ba)*ps;";
        const string qloop =
               "float xsum=0.0,dota=0.0,dotb=0.0;"
               "float wq=gq*" + fnum(8.0 / (s.cols / 4)) + "+" + fnum(0.5 / (s.cols / 4)) +
               ",xq=gq*" + fnum(xadv / x_texels(s.cols, s.act)) + "+" +
               fnum(0.5 / x_texels(s.cols, s.act)) + ";"
               "for(int q=0;q<4;q++){" + q4_lean_act("q", act_row()) +
               "xsum+=xa.x+xa.y+xa.z+xa.w+xb.x+xb.y+xb.z+xb.w;"
               "float c0=wq+float(q*2)*itw,c1=c0+itw;"
               "vec4 wq0=texture2D(W,vec2(c0,v0r)),wq1=texture2D(W,vec2(c1,v0r));" +
               D8("dota", "wq0", "wq1") +
               "vec4 wr0=texture2D(W,vec2(c0,v1r)),wr1=texture2D(W,vec2(c1,v1r));" +
               D8("dotb", "wr0", "wr1") + "}";
        // Deferring P fetches past the inner q loop frees 4 live registers
        // across the loop on VC4, raising QPU occupancy and cutting stall
        // (bitcpm q4 head: 160.2 -> 56.4 ms, exec 44.7 -> 38.4 ms).
        return "float gq=" + GQ + ";" +
               ((s.h2 && s.family == KFamily::Q4PairLogits4) ? (qloop + pfetch) : (pfetch + qloop)) +
               acc("s0", k) + "+=sa*dota+ma*xsum;" +
               acc("s1", k) + "+=sb*dotb+mb*xsum;";
    }
    string body_q4_pair_swiglu4_lean(int k) const {
        const string Q = q(k);
        const string GQ = K == 1 ? string("G") : "(G+" + to_string(k) + ")";
        const string GROUPS = to_string((s.cols + 31) / 32);
        const double xadv = 8.0 / x_per_texel(s.act);
        const auto DOT8 = [](const char* w0, const char* w1) {
            const string a(w0), b(w1);
            return a + ".x*xa.x+" + a + ".y*xa.y+" + a + ".z*xa.z+" + a + ".w*xa.w+" +
                   b + ".x*xb.x+" + b + ".y*xb.y+" + b + ".z*xb.z+" + b + ".w*xb.w";
        };
        if (s.h2) {
            return "float gq=" + GQ + ";"
                   "float wq=gq*" + fnum(2.0 / (s.cols / 4)) + "+" + fnum(0.5 / (s.cols / 4)) +
                   ",xq=gq*" + fnum(xadv / x_texels(s.cols, s.act)) + "+" +
                   fnum(0.5 / x_texels(s.cols, s.act)) + ";"
                   "int g=" + Q + "/4;"
                   "if(" + Q + "-g*4==0){d1=0.0;d2=0.0;e1=0.0;e2=0.0;xsum=0.0;}" +
                   q4_lean_act_at(act_row()) +
                   "xsum+=xa.x+xa.y+xa.z+xa.w+xb.x+xb.y+xb.z+xb.w;"
                   "vec4 wt0=texture2D(W1,vec2(wq,v0r)),wt1=texture2D(W1,vec2(wq+itw,v0r));"
                   "d1+=" + DOT8("wt0", "wt1") + ";"
                   "vec4 wt2=texture2D(W2,vec2(wq,v0r)),wt3=texture2D(W2,vec2(wq+itw,v0r));"
                   "d2+=" + DOT8("wt2", "wt3") + ";"
                   "vec4 wt4=texture2D(W1,vec2(wq,v1r)),wt5=texture2D(W1,vec2(wq+itw,v1r));"
                   "e1+=" + DOT8("wt4", "wt5") + ";"
                   "vec4 wt6=texture2D(W2,vec2(wq,v1r)),wt7=texture2D(W2,vec2(wq+itw,v1r));"
                   "e2+=" + DOT8("wt6", "wt7") + ";"
                   "if(" + Q + "-g*4==3){"
                   "float gp=(float(g)+0.5)/float(" + GROUPS + ");"
                   "vec4 pp=texture2D(P1,vec2(gp,v0r));"
                   "s10+=(pp.r*u1s+pp.g*v1s)*d1+x_i16raw(pp.ba)*ps1*xsum;"
                   "pp=texture2D(P2,vec2(gp,v0r));"
                   "s20+=(pp.r*u2s+pp.g*v2s)*d2+x_i16raw(pp.ba)*ps2*xsum;"
                   "pp=texture2D(P1,vec2(gp,v1r));"
                   "s11+=(pp.r*u1s+pp.g*v1s)*e1+x_i16raw(pp.ba)*ps1*xsum;"
                   "pp=texture2D(P2,vec2(gp,v1r));"
                   "s21+=(pp.r*u2s+pp.g*v2s)*e2+x_i16raw(pp.ba)*ps2*xsum;}";
        }
        return "float gq=" + GQ + ";"
               "float wq=gq*" + fnum(2.0 / (s.cols / 4)) + "+" + fnum(0.5 / (s.cols / 4)) +
               ",xq=gq*" + fnum(xadv / x_texels(s.cols, s.act)) + "+" +
               fnum(0.5 / x_texels(s.cols, s.act)) + ";"
               "int g=" + Q + "/4;"
               "if(" + Q + "-g*4==0){"
               "d1=0.0;d2=0.0;e1=0.0;e2=0.0;xsum=0.0;"
               "float gp=(float(g)+0.5)/float(" + GROUPS + ");"
               "vec4 q1=texture2D(P1,vec2(gp,v0r)),q2=texture2D(P2,vec2(gp,v0r));"
               "vec4 p1=texture2D(P1,vec2(gp,v1r)),p2=texture2D(P2,vec2(gp,v1r));"
               "sa1=q1.r*u1s+q1.g*v1s;sa2=q2.r*u2s+q2.g*v2s;"
               "sb1=p1.r*u1s+p1.g*v1s;sb2=p2.r*u2s+p2.g*v2s;"
               "ma1=x_i16raw(q1.ba)*ps1;ma2=x_i16raw(q2.ba)*ps2;"
               "mb1=x_i16raw(p1.ba)*ps1;mb2=x_i16raw(p2.ba)*ps2;}" +
               q4_lean_act_at(act_row()) +
               "xsum+=xa.x+xa.y+xa.z+xa.w+xb.x+xb.y+xb.z+xb.w;"
               "vec4 wt0=texture2D(W1,vec2(wq,v0r)),wt1=texture2D(W1,vec2(wq+itw,v0r));"
               "d1+=" + DOT8("wt0", "wt1") + ";"
               "vec4 wt2=texture2D(W2,vec2(wq,v0r)),wt3=texture2D(W2,vec2(wq+itw,v0r));"
               "d2+=" + DOT8("wt2", "wt3") + ";"
               "vec4 wt4=texture2D(W1,vec2(wq,v1r)),wt5=texture2D(W1,vec2(wq+itw,v1r));"
               "e1+=" + DOT8("wt4", "wt5") + ";"
               "vec4 wt6=texture2D(W2,vec2(wq,v1r)),wt7=texture2D(W2,vec2(wq+itw,v1r));"
               "e2+=" + DOT8("wt6", "wt7") + ";"
               "if(" + Q + "-g*4==3){"
               "s10+=sa1*d1+ma1*xsum;s20+=sa2*d2+ma2*xsum;"
               "s11+=sb1*e1+mb1*xsum;s21+=sb2*e2+mb2*xsum;}";
    }

    string body(int k) const {
        switch (s.family) {
            case KFamily::Q8PairLogits:
            case KFamily::Q8PairSwishBias: return body_pair_logits(k);
            case KFamily::Q8TripleLogits: return body_triple_logits(k);
            case KFamily::Q8FfnMulgate: return body_q8_ffn_mulgate(k);
            case KFamily::I16FfnMulgate: return body_i16_mulgate(k);
            case KFamily::Q4FfnMulgate: return body_q4_add_pair(k);
            case KFamily::Q4FfnMulgate4: return body_q4_add_pair4(k);
            case KFamily::Q8PairSwiglu:
                if (s.lowreg) return body_pair_swiglu_lowreg(k);
                return s.rows_per_frag == 4 ? body_pair_swiglu4(k) : body_pair_swiglu(k);
            case KFamily::Q8PairFused: return body_pair_fused(k);
            case KFamily::Q8Add: return body_add(k);
            case KFamily::Q8BatchRow: return body_batch(k);
            case KFamily::Q8AddXRow: return body_add_xrow(k);
            case KFamily::Q8AddPair: return body_add_pair(k);
            case KFamily::Q8SingleRow: return body_add(k);
            case KFamily::I16Row:
            case KFamily::I16Add: return body_i16(k);
            case KFamily::T3Row:
            case KFamily::T3Add: return body_t3(k);
            case KFamily::T3Pair:
            case KFamily::T3AddPair: return body_t3_pair(k);
            case KFamily::T3PairSwiglu: return body_t3_pair_swiglu(k);
            case KFamily::Q4Row: return body_q4_row(k);
            case KFamily::Q4Add: return body_q4_add(k);
            case KFamily::Q4Add4:
                return lean_q4_body() ? body_q4_add4_lean(k) : body_q4_add4(k);
            case KFamily::Q4Pair: return body_q4_pair(k);
            case KFamily::Q4PairSwiglu: return body_q4_pair_swiglu(k);
            case KFamily::Q4AddPair:
            case KFamily::Q4PairLogits: return body_q4_add_pair(k);
            case KFamily::Q4AddPair4:
            case KFamily::Q4PairLogits4:
                return lean_q4_body() ? body_q4_add_pair4_lean(k) : body_q4_add_pair4(k);
            case KFamily::Q4PairSwiglu4:
                return lean_q4_body() ? body_q4_pair_swiglu4_lean(k) : body_q4_pair_swiglu4(k);
            case KFamily::Q4Row4:
                return lean_q4_body() ? body_q4_row4_lean(k) : body_q4_row4(k);
            case KFamily::Q4BatchRow:
                return body_q4_batch(k);
            case KFamily::Q4BatchRow4:
                return body_q4_batch4(k);
            // Never reached: kg_matvec emits these families before Emit.
            case KFamily::Q8PairSwigluMerged:
            case KFamily::Q8AddPairMerged: return string();
        }
        return string();
    }

    string loop() const {
        string out = "for(int " + string(loop_var()) + "=0;" + loop_var() + "<" +
                     to_string(steps() / K) + ";" + loop_var() + "++){";
        for (int k = 0; k < K; ++k) {
            if (K > 1) out += "{";
            out += body(k);
            if (K > 1) out += "}";
        }
        // The running coordinate advances once a loop step, after the K strip
        // chains; K=1 advances it after the one body, exactly as the probe did.
        if (lean_body()) out += "g+=" + fnum((double)K / (s.cols / 4)) + ";";
        if (t3_lean_body()) out += "tg+=" + fnum((double)K / (double)steps()) + ";";
        // ESSL 1.00 has no implicit int-to-float: the advance is a float literal.
        if (lean_q4_body()) out += "G+=" + to_string(K) + ".0;";
        out += "}";
        return out;
    }

    string decls() const {
        if (s.family == KFamily::Q4PairSwiglu4) {
            string out = s.h2
                ? string("float d1=0.0,d2=0.0,e1=0.0,e2=0.0,xsum=0.0;"
                         "float s10=0.0,s20=0.0,s11=0.0,s21=0.0;")
                : string("float sa1=0.0,ma1=0.0,sa2=0.0,ma2=0.0,sb1=0.0,mb1=0.0,sb2=0.0,mb2=0.0;"
                         "float d1=0.0,d2=0.0,e1=0.0,e2=0.0,xsum=0.0;"
                         "float s10=0.0,s20=0.0,s11=0.0,s21=0.0;");
            out += q4_lean_decls();
            return out;
        }
        const char* const* a = accs();
        const int n = nacc();
        string out;
        for (int k = 0; k < K; ++k) {
            out += "float ";
            for (int i = 0; i < n; ++i) {
                if (i) out += ",";
                out += acc(a[i], k);
                out += "=0.0";
            }
            out += ";";
        }
        if (s.family == KFamily::Q4AddPair4 || s.family == KFamily::Q4PairLogits4 || s.family == KFamily::Q4FfnMulgate4)
            out += "float v0r=(float(r0)+0.5)/float(" + ROWS + "),v1r=(float(r1)+0.5)/float(" +
                   ROWS + ");float itw=1.0/float(" + to_string(s.cols / 4) + ");";
        if (s.family == KFamily::Q4Row4 || s.family == KFamily::Q4Add4 ||
            s.family == KFamily::Q4BatchRow4)
            out += "float vr=(float(r)+0.5)/float(" + ROWS + "),itw=1.0/float(" +
                   to_string(s.cols / 4) + ");";
        out += lean_decls();
        out += q4_lean_decls();
        out += t3_lean_note();
        return out;
    }

    string folds() const {
        if (K == 1) return string();
        const char* const* a = accs();
        const int n = nacc();
        string out;
        for (int i = 0; i < n; ++i) {
            out += "float " + string(a[i]) + "=";
            for (int k = 0; k < K; ++k) {
                if (k) out += "+";
                out += acc(a[i], k);
            }
            out += ";";
        }
        return out;
    }

    // The packed-nibble decode.  The two spellings are shaders_q4.cpp's
    // q4_taps() with its pricing probes at their default (off) and the driver's
    // ES3 bitwise split selected by the q4_shift axis.
    // `tex` is the texel name: the row/group bodies call it with their own
    // `w`, and the packed pair families' dot4 helper takes its argument `w0`.
    string q4_taps(const char* tex = "w") const {
        const string d = string(tex) + ".";
        if (s.q4_shift)
            return "int b0=int(" + d + "r*255.0+0.5),b1=int(" + d + "g*255.0+0.5),"
                   "b2=int(" + d + "b*255.0+0.5),b3=int(" + d + "a*255.0+0.5);"
                   "float h0=float(b0>>4),h1=float(b1>>4),h2=float(b2>>4),h3=float(b3>>4);"
                   "float l0=float(b0&15),l1=float(b1&15),l2=float(b2&15),l3=float(b3&15);";
        return "float b0=floor(" + d + "r*255.0+0.5),b1=floor(" + d + "g*255.0+0.5),"
               "b2=floor(" + d + "b*255.0+0.5),b3=floor(" + d + "a*255.0+0.5);"
               "float h0=floor(b0*0.0625),h1=floor(b1*0.0625),"
               "h2=floor(b2*0.0625),h3=floor(b3*0.0625);"
               "float l0=b0-h0*16.0,l1=b1-h1*16.0,l2=b2-h2*16.0,l3=b3-h3*16.0;";
    }
    // shaders_q4.cpp's q4_act(): the inline dA/dB form for I16_2, the generic
    // X4Q form otherwise.  c is the loop body's int column expression.
    string q4_act(const string& c, const char* row = "0.5") const {
        if (!s.inline_decode || s.act != XFormat::I16_2)
            return "vec4 xa=X4Q(X," + c + "," + AXW + ".0);"
                   "vec4 xb=X4Q(X," + c + "+4," + AXW + ".0);";
        const string R = string(row);
        return "vec4 t0=texture2D(X,vec2((float(" + c + "/2)+0.5)/" + AXW + ".0," + R + "));"
               "vec4 t1=texture2D(X,vec2((float(" + c + "/2+1)+0.5)/" + AXW + ".0," + R + "));"
               "vec4 t2=texture2D(X,vec2((float(" + c + "/2+2)+0.5)/" + AXW + ".0," + R + "));"
               "vec4 t3=texture2D(X,vec2((float(" + c + "/2+3)+0.5)/" + AXW + ".0," + R + "));"
               "float a0=dA(t0),a1=dB(t0),a2=dA(t1),a3=dB(t1),"
               "a4=dA(t2),a5=dB(t2),a6=dA(t3),a7=dB(t3);"
               "vec4 xa=vec4(a0,a1,a2,a3);vec4 xb=vec4(a4,a5,a6,a7);";
    }
    string q4_mint() const {
        return "+mn*(xa.x+xa.y+xa.z+xa.w+xb.x+xb.y+xb.z+xb.w)";
    }
    // shaders_q4.cpp's q4_xsum(): the group's activation sum, accumulated once
    // and multiplied by the min at the group's commit (the pair families use
    // this instead of the in-line q4_mint sum).
    string q4_xsum() const {
        return "xsum+=xa.x+xa.y+xa.z+xa.w+xb.x+xb.y+xb.z+xb.w;";
    }
    // shaders_t3.cpp's t3_fetch(), untiled and tile-folded.
    string t3_fetch(const string& g, const string& t) const {
        const string NQ = to_string(steps()) + ".0";
        if (s.t3_tiles <= 1)
            return "texture2D(W,vec2((" + g + "+0.5)/" + NQ + ",(" + t + "+0.5)/" +
                   to_string(s.t3_th) + ".0))";
        return "texture2D(W,vec2((" + g + "+float(int((" + t + ")/" + to_string(s.t3_th) +
               ".0))*" + NQ + "+0.5)/(" + NQ + "*" + to_string(s.t3_tiles) +
               ".0),(mod(" + t + "," + to_string(s.t3_th) + ".0)+0.5)/" +
               to_string(s.t3_th) + ".0))";
    }
    // shaders_q4.cpp's q4_head(): the inline pair decoders only for I16_2.
    string q4_head() const {
        if (!s.inline_decode || s.act != XFormat::I16_2) return head(s.act);
        return head(s.act) + kDec16A + "\n" + kDec16B + "\n";
    }

    string prelude() const {
        const string WD = s.wrow ? wrow_scale(s.rows) : "";
        switch (s.family) {
            case KFamily::Q8FfnMulgate:
                // The store is x_st2 and the decode is inline I16_2's; the
                // builder refuses any other activation (the caller takes the
                // two-pass mul2 path), so kg_supported does too.
                return head(s.act) + x_proj_glsl(s.proj) + qz_sl() +
                       "uniform sampler2D W,X,G;uniform float ws;" + WD +
                       batched_y_prelude() + kDec16A + kDec16B;
            case KFamily::I16FfnMulgate:
                return head(s.act) + x_proj_glsl(s.proj) + qz_sl() +
                       "uniform sampler2D W,X,G;uniform float ws;" + batched_y_prelude();
            case KFamily::Q4FfnMulgate:
                return q4_head() + x_proj_glsl(s.proj) + qz_sl() +
                       "uniform sampler2D W,P,X,G;uniform float ps;" + batched_y_prelude() +
                       "float dot4(vec4 w0,vec4 xa,vec4 xb){" + q4_taps("w0") +
                       "return l0*xa.x+h0*xa.y+l1*xa.z+h1*xa.w+l2*xb.x+h2*xb.y+l3*xb.z+h3*xb.w;}";
            case KFamily::Q4FfnMulgate4:
                return q4_head() + x_proj_glsl(s.proj) + qz_sl() +
                       "uniform sampler2D W,P,X,G;uniform float ps;" + batched_y_prelude();
            case KFamily::Q8PairLogits:
                if (s.act != XFormat::I16_2)
                    return head(s.act) + "uniform sampler2D W,X;uniform float ws;" + WD;
                if (s.bias)
                    return frag_prec() + "uniform sampler2D W,X,B;uniform float ws;" + WD +
                           batched_y_prelude() + kDec16A + kDec16B + kEnc16Raw;
                return frag_prec() + "uniform sampler2D W,X;uniform float ws;" + WD +
                       batched_y_prelude() + kDec16A + kDec16B + kEnc16Mul;
            case KFamily::Q8PairSwishBias:
                return frag_prec() + poly_src() +
                       "uniform sampler2D W,X,B;uniform float ws;" + WD +
                       batched_y_prelude() + kDec16A + kDec16B + kEnc16Raw;
            case KFamily::Q8TripleLogits:
                // The third lane needs the fragment-depth extension, and the
                // directive has to precede every other token, so it is the
                // shader's first line.  The spelling is the one
                // probes/three_lane_probe measured under this engine's forced
                // ES 3.0 context on both machines: ESSL 1.00 text plus
                // GL_EXT_frag_depth, whose output name is gl_FragDepthEXT.
                return "#extension GL_EXT_frag_depth : enable\n" + frag_prec() +
                       "uniform sampler2D W,X;uniform float ws;" + WD +
                       kDec16A + kDec16B + kEnc16Mul;
            case KFamily::Q8PairSwiglu:
                if (!s.inline_decode || s.act != XFormat::I16_2)
                    return head(s.act) + hid_scale_def(s.hs) +
                           "uniform sampler2D W1,W2,X;uniform float ws1,ws2;" +
                           (s.rows_per_frag == 4 ? "uniform float uo;" : "") +
                           (s.wrow ? wrow_scale(s.rows, "WS1", "wsr1", "ws1") +
                                     wrow_scale(s.rows, "WS2", "wsr2", "ws2")
                                   : "") +
                           (s.act != XFormat::I16_2 ? std::string() : std::string()) + qz_sl();
                return head(s.act) + hid_scale_def(s.hs) +
                       "uniform sampler2D W1,W2,X;uniform float ws1,ws2;" +
                       (s.rows_per_frag == 4 ? "uniform float uo;" : "") +
                       (s.wrow ? wrow_scale(s.rows, "WS1", "wsr1", "ws1") +
                                 wrow_scale(s.rows, "WS2", "wsr2", "ws2")
                               : "") +
                       batched_y_prelude() +
                       (s.inline_decode ? kDec16A + kDec16B : std::string()) + qz_sl();
            case KFamily::Q8PairFused:
                if (s.act != XFormat::I16_2)
                    return head(s.act) + "uniform sampler2D W,X;uniform float ws;" +
                           (s.wrow ? wrow_scale(2 * s.rows, "WS", "wsr", "ws", true) : "");
                return frag_prec() + "uniform sampler2D W,X;uniform float ws;" +
                       (s.wrow ? wrow_scale(2 * s.rows, "WS", "wsr", "ws", true) : "") +
                       batched_y_prelude() + kDec16A + kDec16B + kEnc16Mul;
            case KFamily::Q8Add:
                if (s.batched_y)
                    return head(s.act) + x_residual_glsl(s.res) + wide_res_row_glsl() +
                           (s.out == s.res ? std::string() : x_store_glsl(s.out)) +
                           "uniform sampler2D W,X,R;uniform float ws;" + WD +
                           batched_y_prelude() + kDec16A + kDec16B;
                if (!add_inline())
                    return head(s.act) + x_residual_glsl(s.res) +
                           (s.out == s.res ? std::string() : x_store_glsl(s.out)) +
                           "uniform sampler2D W,X,R;uniform float ws;" + WD +
                           (lean_body() ? string(kDec16A) + kDec16B : std::string());
                return frag_prec() + "uniform sampler2D W,X,R;uniform float ws;" + WD +
                       kDec16A + kDec16B;
            case KFamily::Q8AddXRow:
                return head(s.act) + x_residual_glsl(s.res) +
                       (s.out == s.res ? std::string() : x_store_glsl(s.out)) +
                       "uniform sampler2D W,X,R;uniform float ws;uniform float xr;" + WD +
                       "vec2 X2R(int b){return x_i16pairq(texture2D(X,vec2((float(b/2)+0.5)/float(" +
                       AXW + "),xr)));}";
            case KFamily::Q8AddPair:
                if (!s.inline_decode || s.act != XFormat::I16_2 || s.res != XFormat::I16_2 || s.out != XFormat::I16_2)
                    return head(s.act) + x_pair2_glsl(s.out) + x_residual_glsl(s.res) +
                           wide_res_row_glsl() + batched_y_prelude() +
                           "uniform sampler2D W,X,R" + string(s.bias ? ",B" : "") +
                           ";uniform float ws;" + (s.xrow == "0.5" ? "" : "uniform float xr;") + WD +
                           (s.xrow == "0.5" ? std::string() :
                            "vec2 X2R(int b){return x_i16pairq(texture2D(X,vec2((float(b/2)+0.5)/float(" + AXW + "),xr)));}");
                return frag_prec() + "uniform sampler2D W,X,R" +
                       string(s.bias ? ",B" : "") + ";uniform float ws;" +
                       (s.xrow == "0.5" ? "" : "uniform float xr;") + WD +
                       batched_y_prelude() + kDec16A + kDec16B + kEnc16Raw;
            case KFamily::Q8SingleRow:
                if (s.act != XFormat::I16_2)
                    return head(s.act) + x_proj_glsl(s.proj) +
                           "uniform sampler2D W,X;uniform float ws;" + WD;
                return frag_prec() + x_proj_glsl(s.proj) +
                       "uniform sampler2D W,X;uniform float ws;" + WD + batched_y_prelude() +
                       kDec16A + kDec16B;
            case KFamily::Q8BatchRow:
                // The batch kernel's uniforms are xh/xw (the staging texture's
                // own dimensions), never a literal: one call packs rows of
                // different lengths into one plane.
                if (s.act != XFormat::I16_2)
                    return head(s.act) + x_proj_glsl(s.proj) +
                           "uniform sampler2D W,X;uniform float ws;"
                           "uniform float xh;uniform float xw;" + WD;
                return frag_prec() + x_proj_glsl(s.proj) +
                       "uniform sampler2D W,X;uniform float ws;"
                       "uniform float xh;uniform float xw;" + WD + kDec16A + kDec16B;
            case KFamily::I16Row:
                return head(s.act) + x_proj_glsl(s.out) +
                       "uniform sampler2D W,X;uniform float ws;" + batched_y_prelude();
            case KFamily::I16Add:
                return head(s.act) + x_residual_glsl(s.res) +
                       (s.out == s.res ? std::string() : x_store_glsl(s.out)) +
                       "uniform sampler2D W,X,R;uniform float ws;";
            case KFamily::T3Row:
                return "//T3\n" + head(s.act) + x_proj_glsl(s.out) + kT3Dec +
                       (s.batched_y ? kDec16A + "\n" + kDec16B + "\n" : std::string()) +
                       "uniform sampler2D W,X;uniform float ws;" + WD + batched_y_prelude();
            case KFamily::T3Add:
                return "//T3\n" + head(s.act) + kT3Dec +
                       (s.batched_y ? kDec16A + "\n" + kDec16B + "\n" : std::string()) +
                       x_residual_glsl(s.res) + wide_res_row_glsl() +
                       (s.out == s.res ? std::string() : x_store_glsl(s.out)) +
                       "uniform sampler2D W,X,R;uniform float ws;" + WD + batched_y_prelude();
            case KFamily::T3Pair:
                return "//T3\n" + head(s.act) + t3_dec_glsl() +
                       ((s.batched_y || t3_lean_body()) ? kDec16A + "\n" + kDec16B + "\n" : std::string()) +
                       x_pair2_glsl(s.act) + "uniform sampler2D W,X;uniform float ws;" + WD +
                       batched_y_prelude();
            case KFamily::T3AddPair:
                // The pair store is the *out* format's: the builder writes
                // x_p2_stq whatever the residual is, and never asks for
                // x_store_glsl.
                return "//T3\n" + head(s.act) + t3_dec_glsl() +
                       ((s.batched_y || t3_lean_body()) ? kDec16A + "\n" + kDec16B + "\n" : std::string()) +
                       x_pair2_glsl(s.out) + x_residual_glsl(s.res) + wide_res_row_glsl() +
                       "uniform sampler2D W,X,R;uniform float ws;" + WD + batched_y_prelude();
            case KFamily::T3PairSwiglu: {
                const string WS = s.wrow
                    ? wrow_scale(s.rows, "WS1", "wsr1", "ws1") +
                      wrow_scale(s.rows, "WS2", "wsr2", "ws2")
                    : "";
                return "//T3\n" + head(s.act) + hid_scale_def(s.hs) + t3_dec_glsl() +
                       ((s.batched_y || t3_lean_body()) ? kDec16A + "\n" + kDec16B + "\n" : std::string()) +
                       "uniform sampler2D W1,W2,X;uniform float ws1,ws2;" + WS +
                       batched_y_prelude() + qz_sl();
            }
            case KFamily::Q4Pair:
                // The packed pair gate: no inline-decode field, the two planes'
                // dot4 helper carries the taps (q4_taps), the activation is the
                // generic X4Q.
                return head(s.act) +
                       "uniform sampler2D W1,W2,P1,P2,X;uniform float ps1,ps2;" +
                       "float dot4(vec4 w0,vec4 xa,vec4 xb){" + q4_taps("w0") +
                       "return l0*xa.x+h0*xa.y+l1*xa.z+h1*xa.w+l2*xb.x+h2*xb.y+l3*xb.z+h3*xb.w;}";
            case KFamily::Q4PairSwiglu:
                return q4_head() + hid_scale_def(s.hs) +
                       "uniform sampler2D W1,W2,P1,P2,X;uniform float ps1,ps2;" +
                       "float dot4(vec4 w0,vec4 xa,vec4 xb){" + q4_taps("w0") +
                       "return l0*xa.x+h0*xa.y+l1*xa.z+h1*xa.w+l2*xb.x+h2*xb.y+l3*xb.z+h3*xb.w;}" +
                       qz_sl();
            case KFamily::Q4AddPair:
                return q4_head() + x_pair2_glsl(s.out) + x_residual_glsl(s.res) + wide_res_row_glsl() +
                       "uniform sampler2D W,P,X,R;uniform float ps;" + batched_y_prelude() +
                       "float dot4(vec4 w0,vec4 xa,vec4 xb){" + q4_taps("w0") +
                       "return l0*xa.x+h0*xa.y+l1*xa.z+h1*xa.w+l2*xb.x+h2*xb.y+l3*xb.z+h3*xb.w;}";
            case KFamily::Q4PairLogits:
                return q4_head() + x_pair2_glsl(XFormat::I16_2) +
                       "uniform sampler2D W,P,X;uniform float ps;" + batched_y_prelude() +
                       "float dot4(vec4 w0,vec4 xa,vec4 xb){" + q4_taps("w0") +
                       "return l0*xa.x+h0*xa.y+l1*xa.z+h1*xa.w+l2*xb.x+h2*xb.y+l3*xb.z+h3*xb.w;}";
            case KFamily::Q4Row:
                return q4_head() + x_proj_glsl(s.out) +
                       "uniform sampler2D W,P,X;uniform float ps;" + batched_y_prelude();
            case KFamily::Q4Add:
                return (s.batched_y ? q4_head() : head(s.act)) + x_residual_glsl(s.res) +
                       wide_res_row_glsl() + (s.out == s.res ? std::string() : x_store_glsl(s.out)) +
                       "uniform sampler2D W,P,X,R;uniform float ps;" + batched_y_prelude();
            case KFamily::Q4Add4:
                return ((s.batched_y || lean_q4_body()) ? q4_head() : head(s.act)) + x_residual_glsl(s.res) +
                       wide_res_row_glsl() + (s.out == s.res ? std::string() : x_store_glsl(s.out)) +
                       "uniform sampler2D W,P,X,R;uniform float ps;" + batched_y_prelude();
            case KFamily::Q4AddPair4:
                return q4_head() + x_pair2_glsl(s.out) + x_residual_glsl(s.res) + wide_res_row_glsl() +
                       "uniform sampler2D W,P,X,R;uniform float ps;" + batched_y_prelude();
            case KFamily::Q4PairLogits4:
                return q4_head() + x_pair2_glsl(XFormat::I16_2) +
                       "uniform sampler2D W,P,X;uniform float ps;" + batched_y_prelude();
            case KFamily::Q4PairSwiglu4:
                return q4_head() + hid_scale_def(s.hs) +
                       "uniform sampler2D W1,W2,P1,P2,X;uniform float ps1,ps2;" +
                       batched_y_prelude() + qz_sl();
            case KFamily::Q4Row4:
                return q4_head() + x_proj_glsl(s.out) +
                       "uniform sampler2D W,P,X;uniform float ps;" + batched_y_prelude();
            case KFamily::Q4BatchRow:
            case KFamily::Q4BatchRow4:
                return q4_head() + x_proj_glsl(s.proj) +
                       "uniform sampler2D W,P,X;uniform float ps;"
                       "uniform float xh;uniform float xw;";
            case KFamily::Q8PairSwigluMerged:
            case KFamily::Q8AddPairMerged: return string();   // never reaches Emit
        }
        return string();
    }

    string prologue() const {
        switch (s.family) {
            case KFamily::Q8PairLogits: {
                const string rw = to_string((s.rows + 1) / 2);
                if (s.h2) {
                    return "void main(){"
                           "int fy=int(gl_FragCoord.y)-2*int(floor(gl_FragCoord.y*0.5));"
                           "int t=int(gl_FragCoord.x)*2+fy;"
                           "int r0=" + imin_glsl("2*t", to_string(s.rows - 1)) + ";"
                           "int r1=" + imin_glsl("r0+1", to_string(s.rows - 1)) + ";" +
                           (s.wrow ? "vec2 s=wsr2(r0);" : "") +
                           (s.bias ? "vec4 bt=texture2D(B,vec2((float(t)+0.5)/float(" + rw +
                                     "),0.5));float b0=dA(bt),b1=dB(bt);" : "");
                }
                return string("void main(){") + batched_y_prologue() +
                       "int t=int(gl_FragCoord.x);int r0=2*t;int r1=r0+1;" +
                       (s.wrow ? "vec2 s=wsr2(r0);" : "") +
                       (s.bias ? "vec4 bt=texture2D(B,vec2((float(t)+0.5)/float(" + rw +
                                 "),0.5));float b0=dA(bt),b1=dB(bt);" : "");
            }
            case KFamily::Q8PairSwishBias: {
                const string rw = to_string((s.rows + 1) / 2);
                return string("void main(){") + batched_y_prologue() +
                       "int t=int(gl_FragCoord.x);int r0=2*t;"
                       "int r1=" + imin_glsl("r0+1", to_string(s.rows - 1)) + ";" +
                       (s.wrow ? "vec2 s=wsr2(r0);" : "") +
                       "vec4 bt=texture2D(B,vec2((float(t)+0.5)/float(" + rw +
                       "),0.5));float b0=dA(bt),b1=dB(bt);";
            }
            case KFamily::Q8TripleLogits:
                // Three whole rows per fragment; the pass draws ceil(rows/3)
                // fragments, so a tile whose row count does not divide by 3 has
                // phantom rows past the end (they fetch the last weight texel and
                // are never read, exactly as the pair family's odd tile does).
                // The row-scale plane is fetched in the epilogue, one wsr(r) a
                // row: wsr2(r0) would pair rows r0 and r0+1 only when r0 is even,
                // and r0 = 3t is odd half the time.
                return "void main(){int t=int(gl_FragCoord.x);int r0=3*t;"
                       "int r1=r0+1;int r2=r0+2;";
            case KFamily::Q8FfnMulgate:
            case KFamily::I16FfnMulgate:
            case KFamily::Q4FfnMulgate:
            case KFamily::Q4FfnMulgate4:
                return string("void main(){") + batched_y_prologue() +
                       "int t=int(gl_FragCoord.x);int r0=2*t;"
                       "int r1=" + imin_glsl("r0+1", to_string(s.rows - 1)) + ";";
            case KFamily::Q8PairSwiglu:
                if (s.rows_per_frag == 4)
                    return "void main(){int t=int(gl_FragCoord.x);int r0=4*t;"
                           "int r1=" + imin_glsl("r0+1", to_string(s.rows - 1)) + ";"
                           "int r2=" + imin_glsl("r0+2", to_string(s.rows - 1)) + ";"
                           "int r3=" + imin_glsl("r0+3", to_string(s.rows - 1)) + ";";
                if (s.h2 && !s.batched_y)
                    return "void main(){int t=int(gl_FragCoord.x)*2+int(gl_FragCoord.y);int r0=2*t;"
                           "int r1=" + imin_glsl("r0+1", to_string(s.rows - 1)) + ";" +
                           (s.wrow ? "vec2 s1=wsr12(r0),s2=wsr22(r0);" : "") +
                           (fold_on() ? "float xsum=0.0;" : "");
                return "void main(){" + batched_y_prologue() +
                       "int t=int(gl_FragCoord.x);int r0=2*t;"
                       "int r1=" + imin_glsl("r0+1", to_string(s.rows - 1)) + ";" +
                       (s.wrow ? "vec2 s1=wsr12(r0),s2=wsr22(r0);" : "") +
                       (fold_on() ? "float xsum=0.0;" : "");
            case KFamily::Q8PairFused:
                return string("void main(){") + batched_y_prologue() + "int r=int(gl_FragCoord.x);" +
                       (s.wrow ? "vec2 s=wsr2(r);" : "");
            case KFamily::Q8BatchRow:
            case KFamily::Q4BatchRow:
            case KFamily::Q4BatchRow4:
                return "void main(){int r=int(gl_FragCoord.x);int b=int(gl_FragCoord.y);"
                       "float ay=(float(b)+0.5)/xh;";
            case KFamily::Q8SingleRow:
            case KFamily::Q4Row4:
                return "void main(){" + batched_y_prologue() + "int r=int(gl_FragCoord.x);";
            case KFamily::Q8Add:
                if (s.h2 && !s.batched_y)
                    return "void main(){int fx=int(gl_FragCoord.x);int fy=int(gl_FragCoord.y);int r=fx*2+fy;";
                return "void main(){" + batched_y_prologue() + "int r=int(gl_FragCoord.x);";
            case KFamily::Q8AddXRow:
            case KFamily::I16Row:
                return "void main(){" + batched_y_prologue() + "int r=int(gl_FragCoord.x);";
            case KFamily::I16Add:
            case KFamily::Q4Pair:
                return "void main(){int r=int(gl_FragCoord.x);";
            case KFamily::Q4Add4:
                if (s.h2 && !s.batched_y)
                    return "void main(){int fx=int(gl_FragCoord.x);int fy=int(gl_FragCoord.y);int r=fx*2+fy;";
                return "void main(){" + batched_y_prologue() + "int r=int(gl_FragCoord.x);";
            case KFamily::Q4Add:
                return "void main(){" + batched_y_prologue() + "int r=int(gl_FragCoord.x);";
            case KFamily::Q4Row:
                return "void main(){" + batched_y_prologue() + "int r=int(gl_FragCoord.x);";
            case KFamily::Q4PairSwiglu:
                return "void main(){int t=int(gl_FragCoord.x);int r0=2*t;"
                       "int r1=" + imin_glsl("r0+1", to_string(s.rows - 1)) + ";"
                       "float u0=float(r0),u1=float(r1);";
            case KFamily::Q4AddPair:
                return "void main(){" + batched_y_prologue() +
                       "int t=int(gl_FragCoord.x);int r0=2*t;int r1=r0+1;";
            case KFamily::Q4AddPair4:
                return "void main(){" + batched_y_prologue() +
                       "int t=int(gl_FragCoord.x);int r0=2*t;int r1=r0+1;";
            case KFamily::Q4PairLogits:
            case KFamily::Q4PairLogits4:
                if (s.h2)
                    return "void main(){"
                           "int fy=int(gl_FragCoord.y)-2*int(floor(gl_FragCoord.y*0.5));"
                           "int t=int(gl_FragCoord.x)*2+fy;"
                           "int r0=" + imin_glsl("2*t", to_string(s.rows - 1)) + ";"
                           "int r1=" + imin_glsl("r0+1", to_string(s.rows - 1)) + ";";
                return "void main(){" + batched_y_prologue() +
                       "int t=int(gl_FragCoord.x);int r0=2*t;int r1=r0+1;";
            case KFamily::Q4PairSwiglu4:
                return "void main(){" + batched_y_prologue() +
                       ((s.h2 && !s.batched_y) ? "int t=int(gl_FragCoord.x)*2+int(gl_FragCoord.y);int r0=2*t;"
                                               : "int t=int(gl_FragCoord.x);int r0=2*t;") +
                       "int r1=" + imin_glsl("r0+1", to_string(s.rows - 1)) + ";"
                       "float v0r=(float(r0)+0.5)/float(" + ROWS + "),v1r=(float(r1)+0.5)/float(" +
                       ROWS + ");float itw=1.0/float(" + to_string(s.cols / 4) + ");"
                       "float u1s=65280.0*15.0*ps1,v1s=255.0*15.0*ps1;"
                       "float u2s=65280.0*15.0*ps2,v2s=255.0*15.0*ps2;";
            // Never reached: these families' whole main is their emitter.
            case KFamily::Q8PairSwigluMerged:
            case KFamily::Q8AddPairMerged: return string();
            case KFamily::T3Row:
            case KFamily::T3Add:
                return "void main(){" + batched_y_prologue() +
                       "int r=int(gl_FragCoord.x);int t=r/2;float h=float(r-2*t);";
            case KFamily::T3Pair:
                if (s.h2)
                    return string("void main(){int t=int(gl_FragCoord.x)*2+int(gl_FragCoord.y);") +
                           (s.wrow ? "vec2 sc=wsr2(2*t);" : "");
                return string("void main(){") + batched_y_prologue() + "int t=int(gl_FragCoord.x);" +
                       (s.wrow ? "vec2 sc=wsr2(2*t);" : "");
            case KFamily::T3PairSwiglu:
                if (s.h2)
                    return string("void main(){int t=int(gl_FragCoord.x)*2+int(gl_FragCoord.y);int r0=2*t;") +
                           (s.wrow ? "vec2 sc1=wsr12(2*t),sc2=wsr22(2*t);" : "");
                return string("void main(){") + batched_y_prologue() +
                       "int t=int(gl_FragCoord.x);int r0=2*t;" +
                       (s.wrow ? "vec2 sc1=wsr12(2*t),sc2=wsr22(2*t);" : "");
            case KFamily::T3AddPair: {
                const string TX = to_string(x_texels(s.rows, s.res));
                if (s.h2 && s.res == XFormat::I16_2) {
                    const string RW2 = to_string((s.rows + 3) / 4);
                    return "void main(){int fx=int(gl_FragCoord.x);int fy=int(gl_FragCoord.y);"
                           "int t=fx*2+fy;int r0=2*t;int r1=" +
                           imin_glsl("r0+1", to_string(s.rows - 1)) + ";" +
                           (s.wrow ? "vec2 sc=wsr2(2*t);" : "") +
                           "vec4 rc=texture2D(R,vec2((float(fx)+0.5)/float(" + RW2 + "),(float(fy)+0.5)*0.5));"
                           "float res0=dA(rc),res1=dB(rc);";
                }
                if (s.batched_y && s.res == XFormat::I16_2)
                    return "void main(){" + batched_y_prologue() +
                           "int t=int(gl_FragCoord.x);int r0=2*t;int r1=" +
                           imin_glsl("r0+1", to_string(s.rows - 1)) + ";" +
                           (s.wrow ? "vec2 sc=wsr2(2*t);" : "") +
                           "vec4 rc=texture2D(R,vec2((float(t)+0.5)/float(" + TX + "),ay));"
                           "float res0=dA(rc),res1=dB(rc);";
                if (s.batched_y)
                    return "void main(){" + batched_y_prologue() +
                           "int t=int(gl_FragCoord.x);int r0=2*t;int r1=" +
                           imin_glsl("r0+1", to_string(s.rows - 1)) + ";" +
                           (s.wrow ? "vec2 sc=wsr2(2*t);" : "") +
                           "float res0=" + y1qr_at("R", "r0", x_texels(s.rows, s.res), "ay") +
                           ",res1=" + y1qr_at("R", "r1", x_texels(s.rows, s.res), "ay") + ";";
                if (t3_lean_body() && s.res == XFormat::I16_2)
                    return "void main(){int t=int(gl_FragCoord.x);int r0=2*t;int r1=" +
                           imin_glsl("r0+1", to_string(s.rows - 1)) + ";" +
                           (s.wrow ? "vec2 sc=wsr2(2*t);" : "") +
                           "vec4 rc=texture2D(R,vec2((float(t)+0.5)/float(" + TX + "),0.5));"
                           "float res0=dA(rc),res1=dB(rc);";
                return "void main(){int t=int(gl_FragCoord.x);int r0=2*t;int r1=" +
                       imin_glsl("r0+1", to_string(s.rows - 1)) + ";" +
                       (s.wrow ? "vec2 sc=wsr2(2*t);" : "") +
                       "float res0=Y1Q(R,r0," + TX + ".0);"
                       "float res1=Y1Q(R,r1," + TX + ".0);";
            }
            case KFamily::Q8AddPair: {
                const string rw = to_string((s.rows + 1) / 2);
                string out = string("void main(){") + batched_y_prologue() +
                             "int t=int(gl_FragCoord.x);int r0=2*t;int r1=r0+1;" +
                             (s.wrow ? "vec2 sc=wsr2(r0);" : "");
                if (!s.inline_decode || s.act != XFormat::I16_2 || s.res != XFormat::I16_2 || s.out != XFormat::I16_2) {
                    if (s.batched_y) {
                        const int tx = x_texels(s.rows, s.res);
                        out += "float res0=" + y1qr_at("R", "r0", tx, "ay") + ";" +
                               "float res1=" + y1qr_at("R", "r1", tx, "ay") + ";";
                    } else {
                        out += "float res0=Y1Q(R,r0," + to_string(x_texels(s.rows, s.res)) + ".0);"
                               "float res1=Y1Q(R,r1," + to_string(x_texels(s.rows, s.res)) + ".0);";
                    }
                    if (s.bias)
                        out += "float b0=Y1(B,r0," + to_string(x_texels(s.rows, s.res)) + ".0);"
                               "float b1=Y1(B,r1," + to_string(x_texels(s.rows, s.res)) + ".0);";
                    return out;
                }
                out += "vec4 rc=texture2D(R,vec2((float(t)+0.5)/float(" + rw + ")," +
                       string(act_row()) + "));"
                       "float res0=dA(rc),res1=dB(rc);";
                if (s.bias)
                    out += "vec4 bt=texture2D(B,vec2((float(t)+0.5)/float(" + rw + "),0.5));"
                           "float b0=dA(bt),b1=dB(bt);";
                return out;
            }
        }
        return string();
    }

    string epilogue() const {
        const string ST = (s.out == s.res) ? "YST1Q" : "xs1";
        switch (s.family) {
            case KFamily::Q8PairLogits: {
                const string SC0 = s.wrow ? "s.x" : "ws";
                const string SC1 = s.wrow ? "s.y" : "ws";
                if (s.act != XFormat::I16_2)
                    return "gl_FragColor=x_st2q(s0*" + SC0 + ",s1*" + SC1 + ");}";
                if (s.bias) {
                    const string A0 = lean_body() ? "(s0-128.0*xsum)*" + SC0 : "s0*" + SC0;
                    const string A1 = lean_body() ? "(s1-128.0*xsum)*" + SC1 : "s1*" + SC1;
                    return "vec2 p1=enc16(" + A0 + "+b0),p2=enc16(" + A1 + "+b1);"
                           "gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);}";
                }
                if (lean_body())
                    return "vec2 p1=enc16(s0-128.0*xsum," + SC0 + "),"
                           "p2=enc16(s1-128.0*xsum," + SC1 + ");"
                           "gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);}";
                return "vec2 p1=enc16(s0," + SC0 + "),p2=enc16(s1," + SC1 + ");"
                       "gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);}";
            }
            case KFamily::Q8PairSwishBias: {
                const string SC0 = s.wrow ? "s.x" : "ws";
                const string SC1 = s.wrow ? "s.y" : "ws";
                const string A0 = lean_body() ? "(s0-128.0*xsum)*" + SC0 : "s0*" + SC0;
                const string A1 = lean_body() ? "(s1-128.0*xsum)*" + SC1 : "s1*" + SC1;
                return "float v0=(" + A0 + "+b0)*0.00390625;"
                       "float v1=(" + A1 + "+b1)*0.00390625;"
                       "float y0=v0/(1.0+" + EXP("-v0") + ");"
                       "float y1=(r0+1<" + ROWS + ")?v1/(1.0+" + EXP("-v1") + "):0.0;"
                       "vec2 p1=enc16(y0*256.0),p2=enc16(y1*256.0);"
                       "gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);}";
            }
            case KFamily::Q8TripleLogits: {
                // The pair store is the two-row family's text, unchanged; the
                // third row is the same q16 code enc16 would write (its first
                // line), carried as a normalised depth.  The probe priced this
                // encoding: 0.0020 LSB of store quantisation plus 0.0039 from
                // the highp divide, against a 24-bit store -- exact for all
                // 65536 codes, and row for row identical to the pair kernel.
                //
                const string C0 = lean_body() ? "s0-128.0*xsum" : "s0";
                const string C1 = lean_body() ? "s1-128.0*xsum" : "s1";
                const string C2 = lean_body() ? "s2-128.0*xsum" : "s2";
                return "vec2 p1=enc16(" + C0 + ",ws),p2=enc16(" + C1 + ",ws);"
                       "gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);"
                       "gl_FragDepthEXT=(clamp(floor((" + C2 +
                       ")*ws+0.5),-32768.0,32767.0)+32768.0)*256.0/16777215.0;}";
            }
            case KFamily::Q8FfnMulgate:
            case KFamily::I16FfnMulgate: {
                const string S0 = (s.family == KFamily::Q8FfnMulgate && s.wrow) ? "wsr(r0)" : "ws";
                const string S1 = (s.family == KFamily::Q8FfnMulgate && s.wrow) ? "wsr(r1)" : "ws";
                const string GR0 = "vec2((float(r0)+0.5)/float(" + ROWS + ")," + act_row() + ")";
                const string GR1 = "vec2((float(r1)+0.5)/float(" + ROWS + ")," + act_row() + ")";
                return "float g0=x_projdec(texture2D(G," + GR0 + "));"
                       "float v0=qz(s0*" + S0 + ")*0.00390625*g0;"
                       "float v1=0.0;"
                       "if(r0+1<" + ROWS + "){float g1=x_projdec(texture2D(G," + GR1 + "));"
                       "v1=qz(s1*" + S1 + ")*0.00390625*g1;}"
                       "gl_FragColor=x_st2(v0,v1);}";
            }
            case KFamily::Q4FfnMulgate:
            case KFamily::Q4FfnMulgate4: {
                const string GR0 = "vec2((float(r0)+0.5)/float(" + ROWS + ")," + act_row() + ")";
                const string GR1 = "vec2((float(r1)+0.5)/float(" + ROWS + ")," + act_row() + ")";
                return "float g0=x_projdec(texture2D(G," + GR0 + "));"
                       "float v0=qz(s0)*0.00390625*g0;"
                       "float v1=0.0;"
                       "if(r0+1<" + ROWS + "){float g1=x_projdec(texture2D(G," + GR1 + "));"
                       "v1=qz(s1)*0.00390625*g1;}"
                       "gl_FragColor=x_st2(v0,v1);}";
            }
            case KFamily::Q8PairSwiglu: {
                if (s.rows_per_frag == 4) {
                    return "float v0=sl(qz(s10*ws1),qz(s20*ws2));"
                           "float v1=sl(qz(s11*ws1),qz(s21*ws2));"
                           "float v2=sl(qz(s12*ws1),qz(s22*ws2));"
                           "float v3=sl(qz(s13*ws1),qz(s23*ws2));"
                           "gl_FragColor=clamp(vec4(v0,v1,v2,v3)*uo+0.5,0.0,1.0);}";
                }
                const string A10 = s.wrow ? "s1.x" : "ws1", A20 = s.wrow ? "s2.x" : "ws2";
                const string A11 = s.wrow ? "s1.y" : "ws1", A21 = s.wrow ? "s2.y" : "ws2";
                const string HM = hid_scale_mul(s.hs);
                const string B = fold_on() ? "128.0*xsum" : "";
                const string Q10 = fold_on() ? "(s10-" + B + ")*" + A10 : "s10*" + A10;
                const string Q20 = fold_on() ? "(s20-" + B + ")*" + A20 : "s20*" + A20;
                const string Q11 = fold_on() ? "(s11-" + B + ")*" + A11 : "s11*" + A11;
                const string Q21 = fold_on() ? "(s21-" + B + ")*" + A21 : "s21*" + A21;
                return "float v1=(r0+1<" + ROWS + ")?sl(qz(" + Q11 + "),qz(" + Q21 +
                       ")):0.0;"
                       "gl_FragColor=x_st2(sl(qz(" + Q10 + "),qz(" + Q20 + "))" + HM +
                       ",v1" + HM + ");}";
            }
            case KFamily::Q8PairFused: {
                const string SC1 = s.wrow ? "s.x" : "ws", SC2 = s.wrow ? "s.y" : "ws";
                if (s.act != XFormat::I16_2)
                    return "gl_FragColor=x_st2q(s1*" + SC1 + ",s2*" + SC2 + ");}";
                if (lean_body())
                    return "vec2 p1=enc16(s1-128.0*xsum," + SC1 + "),"
                           "p2=enc16(s2-128.0*xsum," + SC2 + ");"
                           "gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);}";
                return "vec2 p1=enc16(s1," + SC1 + "),p2=enc16(s2," + SC2 + ");"
                       "gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);}";
            }
            case KFamily::Q8Add: {
                const string SC = s.wrow ? "wsr(r)" : "ws";
                const string A = lean_body() ? "(s-128.0*xsum)*" + SC : "s*" + SC;
                if (!add_inline()) {
                    const string ST = (s.out == s.res) ? "YST1Q" : "xs1";
                    if (s.h2 && s.res == XFormat::I24_1 && !s.batched_y)
                        return "float res=x_q24raw(texture2D(R,vec2((float(fx)+0.5)/" +
                               to_string(s.rows / 2) + ".0,(float(fy)+0.5)*0.5)));"
                               "gl_FragColor=" + ST + "(" + A + "+res);}";
                    if (s.batched_y)
                        return s.res == XFormat::I24_1
                            ? "float res=x_q24raw(texture2D(R,vec2((float(r)+0.5)/" +
                              to_string(s.rows) + ".0,ay)));"
                              "gl_FragColor=" + ST + "(" + A + "+res);}"
                            : "float res=" + y1qr_at("R", "r", x_texels(s.rows, s.res), "ay") +
                              ";gl_FragColor=" + ST + "(" + A + "+res);}";
                    return "float res=Y1Q(R,r," + to_string(x_texels(s.rows, s.res)) + ".0);"
                           "gl_FragColor=" + ST + "(" + A + "+res);}";
                }
                return "float v=clamp(floor(s*" + SC + "+0.5),-32768.0,32767.0);"
                       "vec4 rc=texture2D(R,vec2((float(r)+0.5)/float(" + ROWS + "),0.5));"
                       "float oq=v+x_q16raw_at(rc.rg);"
                       "gl_FragColor=vec4(x_q16enc_at(oq/256.0,256.0),0.0,1.0);}";
            }
            case KFamily::Q8AddXRow: {
                const string SC = s.wrow ? "wsr(r)" : "ws";
                return "float res=Y1Q(R,r," + to_string(x_texels(s.rows, s.res)) + ".0);"
                       "gl_FragColor=" + ST + "(s*" + SC + "+res);}";
            }
            case KFamily::Q8AddPair: {
                if (!s.inline_decode || s.act != XFormat::I16_2 || s.res != XFormat::I16_2 || s.out != XFormat::I16_2) {
                    // The generic arm carries the row-scale plane too: the
                    // builder's wrow form is sc.x/sc.y from wsr2(r0), and the
                    // first campaign's gate dropped it (feng/void1 q8r died).
                    const string SC0 = s.wrow ? "sc.x" : "ws", SC1 = s.wrow ? "sc.y" : "ws";
                    const string B0 = s.bias ? "+b0" : "", B1 = s.bias ? "+b1" : "";
                    return "gl_FragColor=x_p2_stq(s0*" + SC0 + "+res0" + B0 + ",s1*" + SC1 +
                           "+res1" + B1 + ");}";
                }
                const string SC0 = s.wrow ? "sc.x" : "ws", SC1 = s.wrow ? "sc.y" : "ws";
                const string B0 = s.bias ? "+b0" : "", B1 = s.bias ? "+b1" : "";
                if (lean_body())
                    return "vec2 p1=enc16((s0-128.0*xsum)*" + SC0 + "+res0" + B0 + "),"
                           "p2=enc16((s1-128.0*xsum)*" + SC1 + "+res1" + B1 + ");"
                           "gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);}";
                return "vec2 p1=enc16(s0*" + SC0 + "+res0" + B0 + "),"
                       "p2=enc16(s1*" + SC1 + "+res1" + B1 + ");"
                       "gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);}";
            }
            case KFamily::Q8SingleRow: {
                const string SC = s.wrow ? "wsr(r)" : "ws";
                return "gl_FragColor=x_projenc(s*" + SC + ");}";
            }
            case KFamily::Q8BatchRow: {
                const string SC = s.wrow ? "wsr(r)" : "ws";
                return "gl_FragColor=x_projenc(s*" + SC + ");}";
            }
            case KFamily::I16Row:
                return "gl_FragColor=x_projenc(s*ws);}";
            case KFamily::I16Add:
                return "float res=Y1Q(R,r," + to_string(x_texels(s.rows, s.res)) + ".0);"
                       "gl_FragColor=" + ST + "(s*ws+res);}";
            case KFamily::T3Row: {
                const string SC = s.wrow ? "wsr(r)" : "ws";
                return "gl_FragColor=x_projenc(s*" + SC + ");}";
            }
            case KFamily::T3Add: {
                const string SC = s.wrow ? "wsr(r)" : "ws";
                if (s.batched_y)
                    return s.res == XFormat::I24_1
                        ? "float res=x_q24raw(texture2D(R,vec2((float(r)+0.5)/" +
                          to_string(s.rows) + ".0,ay)));"
                          "gl_FragColor=" + ST + "(s*" + SC + "+res);}"
                        : "float res=" + y1qr_at("R", "r", x_texels(s.rows, s.res), "ay") +
                          ";gl_FragColor=" + ST + "(s*" + SC + "+res);}";
                return "float res=Y1Q(R,r," + to_string(x_texels(s.rows, s.res)) + ".0);"
                       "gl_FragColor=" + ST + "(s*" + SC + "+res);}";
            }
            case KFamily::T3Pair: {
                const string SC0 = s.wrow ? "sc.x" : "ws", SC1 = s.wrow ? "sc.y" : "ws";
                return "gl_FragColor=x_st2q(s0*" + SC0 + ",s1*" + SC1 + ");}";
            }
            case KFamily::T3AddPair: {
                const string SC0 = s.wrow ? "sc.x" : "ws", SC1 = s.wrow ? "sc.y" : "ws";
                return "gl_FragColor=x_p2_stq(s0*" + SC0 + "+res0,s1*" + SC1 + "+res1);}";
            }
            case KFamily::T3PairSwiglu: {
                const string A10 = s.wrow ? "sc1.x" : "ws1", A20 = s.wrow ? "sc2.x" : "ws2";
                const string A11 = s.wrow ? "sc1.y" : "ws1", A21 = s.wrow ? "sc2.y" : "ws2";
                const string HM = hid_scale_mul(s.hs);
                return "float v1=(r0+1<" + ROWS + ")?sl(qz(s11*" + A11 + "),qz(s21*" + A21 +
                       ")):0.0;"
                       "gl_FragColor=x_st2(sl(qz(s10*" + A10 + "),qz(s20*" + A20 + "))" + HM +
                       ",v1" + HM + ");}";
            }
            case KFamily::Q4Row:
                return "gl_FragColor=x_projenc(s);}";
            case KFamily::Q4Add: {
                if (s.batched_y)
                    return s.res == XFormat::I24_1
                        ? "float res=x_q24raw(texture2D(R,vec2((float(r)+0.5)/" +
                          to_string(s.rows) + ".0,ay)));"
                          "gl_FragColor=" + ST + "(s+res);}"
                        : "float res=" + y1qr_at("R", "r", x_texels(s.rows, s.res), "ay") +
                          ";gl_FragColor=" + ST + "(s+res);}";
                return "float res=Y1Q(R,r," + to_string(x_texels(s.rows, s.res)) + ".0);"
                       "gl_FragColor=" + ST + "(s+res);}";
            }
            case KFamily::Q4Pair:
                return "gl_FragColor=x_st2q(s1,s2);}";
            case KFamily::Q4PairSwiglu: {
                const string HM = hid_scale_mul(s.hs);
                return "float v0=sl(qz(s10),qz(s20))" + HM + ";"
                       "float v1=(r0+1<" + ROWS + ")?sl(qz(s11),qz(s21))" + HM + ":0.0;"
                       "gl_FragColor=x_st2(v0,v1);}";
            }
            case KFamily::Q4AddPair: {
                const string TX = to_string(x_texels(s.rows, s.res));
                // The residual is read per batch row when the height axis is on:
                // the pair store writes rows 2t/2t+1 of the fragment's own row.
                if (s.batched_y)
                    return s.res == XFormat::I16_2
                        ? "vec4 rc=texture2D(R,vec2((float(t)+0.5)/float(" + TX + "),ay));"
                          "float res0=dA(rc),res1=dB(rc);"
                          "gl_FragColor=x_p2_stq(s0+res0,s1+res1);}"
                        : "float res0=" + y1qr_at("R", "r0", x_texels(s.rows, s.res), "ay") +
                          ",res1=" + y1qr_at("R", "r1", x_texels(s.rows, s.res), "ay") +
                          ";gl_FragColor=x_p2_stq(s0+res0,s1+res1);}";
                return "float res0=Y1Q(R,r0," + TX + ".0),res1=Y1Q(R,r1," + TX + ".0);"
                       "gl_FragColor=x_p2_stq(s0+res0,s1+res1);}";
            }
            case KFamily::Q4AddPair4: {
                const string TX = to_string(x_texels(s.rows, s.res));
                if (s.batched_y)
                    return s.res == XFormat::I16_2
                        ? "vec4 rc=texture2D(R,vec2((float(t)+0.5)/float(" + TX + "),ay));"
                          "float res0=dA(rc),res1=dB(rc);"
                          "gl_FragColor=x_p2_stq(s0+res0,s1+res1);}"
                        : "float res0=" + y1qr_at("R", "r0", x_texels(s.rows, s.res), "ay") +
                          ",res1=" + y1qr_at("R", "r1", x_texels(s.rows, s.res), "ay") +
                          ";gl_FragColor=x_p2_stq(s0+res0,s1+res1);}";
                return "float res0=Y1Q(R,r0," + TX + ".0),res1=Y1Q(R,r1," + TX + ".0);"
                       "gl_FragColor=x_p2_stq(s0+res0,s1+res1);}";
            }
            case KFamily::Q4PairLogits:
            case KFamily::Q4PairLogits4:
                return "gl_FragColor=x_p2_stq(s0,s1);}";
            case KFamily::Q4Add4: {
                const string ST = (s.out == s.res) ? "YST1Q" : "xs1";
                if (s.h2 && s.res == XFormat::I24_1 && !s.batched_y)
                    return "float res=x_q24raw(texture2D(R,vec2((float(fx)+0.5)/" +
                           to_string(s.rows / 2) + ".0,(float(fy)+0.5)*0.5)));"
                           "gl_FragColor=" + ST + "(s+res);}";
                if (s.batched_y)
                    return s.res == XFormat::I24_1
                        ? "float res=x_q24raw(texture2D(R,vec2((float(r)+0.5)/" +
                          to_string(s.rows) + ".0,ay)));"
                          "gl_FragColor=" + ST + "(s+res);}"
                        : "float res=" + y1qr_at("R", "r", x_texels(s.rows, s.res), "ay") +
                          ";gl_FragColor=" + ST + "(s+res);}";
                return "float res=Y1Q(R,r," + to_string(x_texels(s.rows, s.res)) + ".0);"
                       "gl_FragColor=" + ST + "(s+res);}";
            }
            case KFamily::Q4Row4:
            case KFamily::Q4BatchRow:
            case KFamily::Q4BatchRow4:
                return "gl_FragColor=x_projenc(s);}";
            case KFamily::Q4PairSwiglu4: {
                const string HM = hid_scale_mul(s.hs);
                return "float v0=sl(qz(s10),qz(s20))" + HM + ";"
                       "float v1=(r0+1<" + ROWS + ")?sl(qz(s11),qz(s21))" + HM + ":0.0;"
                       "gl_FragColor=x_st2(v0,v1);}";
            }
            case KFamily::Q8PairSwigluMerged:
            case KFamily::Q8AddPairMerged: return string();   // never reaches Emit
        }
        return string();
    }

};

// ---- the merged FFN families (FFN_MERGE) --------------------------------
// Each is two chunk loops inside one main, so their shape is not "one body a
// strip step": they have no K axis and are emitted whole.  The text is the
// retired builders' byte for byte, which the matrix in test_kernel_gen pinned
// before the deletion.

// shaders_q8.cpp's matvec_q8_pair_swiglu_merged: the two FFN gate/up chunk
// pairs in one draw.  Fragment t < n1/2 is chunk A's row pair, the rest is
// chunk B's; each half is the fused gate/up body (four accumulators, one
// activation decode, the swiglu store with the HIDSCALE fold).
string emit_pair_swiglu_merged(const KMatvec& s) {
    const string ROWS1 = to_string(s.rows), ROWS2 = to_string(s.rows2);
    const string N1H = to_string(s.rows / 2);
    const string COLS4 = to_string(s.cols / 4);
    const string AXW = to_string(x_texels(s.cols, s.act));
    const string HM = hid_scale_mul(s.hs);
    auto half = [&](const char* W1, const char* W2, const char* S1, const char* S2,
                    const string& rows, const string& base) {
        const string SC10 = s.wrow ? ("sc1.x*" + string(S1)) : string(S1);
        const string SC11 = s.wrow ? ("sc1.y*" + string(S1)) : string(S1);
        const string SC20 = s.wrow ? ("sc2.x*" + string(S2)) : string(S2);
        const string SC21 = s.wrow ? ("sc2.y*" + string(S2)) : string(S2);
        return string("int r0=2*") + base + ";int r1=" + imin_glsl("r0+1", rows + "-1") + ";" +
               (s.wrow ? "vec2 sc1=wsr12(2*t),sc2=wsr22(2*t);" : "") +
               "float s10=0.0,s20=0.0,s11=0.0,s21=0.0;"
               "for(int q=0;q<" + COLS4 + ";q++){"
               "vec4 xa=texture2D(X,vec2((float(2*q)+0.5)/float(" + AXW + "),0.5));"
               "vec4 xb=texture2D(X,vec2((float(2*q+1)+0.5)/float(" + AXW + "),0.5));"
               "float a0=dA(xa),a1=dB(xa),a2=dA(xb),a3=dB(xb);"
               "vec4 c=texture2D(" + W1 + ",vec2((float(q)+0.5)/float(" + COLS4 + "),"
               "(float(r0)+0.5)/float(" + rows + ")));vec4 w=c*255.0-128.0;"
               "s10+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;"
               "c=texture2D(" + W2 + ",vec2((float(q)+0.5)/float(" + COLS4 + "),"
               "(float(r0)+0.5)/float(" + rows + ")));w=c*255.0-128.0;"
               "s20+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;"
               "c=texture2D(" + W1 + ",vec2((float(q)+0.5)/float(" + COLS4 + "),"
               "(float(r1)+0.5)/float(" + rows + ")));w=c*255.0-128.0;"
               "s11+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;"
               "c=texture2D(" + W2 + ",vec2((float(q)+0.5)/float(" + COLS4 + "),"
               "(float(r1)+0.5)/float(" + rows + ")));w=c*255.0-128.0;"
               "s21+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;}"
               "float v1=(r0+1<" + rows + ")?sl(qz(s11*" + SC11 + "),qz(s21*" + SC21 + ")):0.0;"
               "gl_FragColor=x_st2(sl(qz(s10*" + SC10 + "),qz(s20*" + SC20 + "))" + HM + ",v1" + HM + ");";
    };
    const string WS = s.wrow
        ? wrow_scale(s.rows + s.rows2, "WS1", "wsr1", "1.0") +
          wrow_scale(s.rows + s.rows2, "WS2", "wsr2", "1.0")
        : "";
    return head(s.act) + hid_scale_def(s.hs) +
        "uniform sampler2D W1A,W2A,W1B,W2B,X;uniform float ws1a,ws2a,ws1b,ws2b;"
        + WS + kDec16A + kDec16B + qz_sl() +
        "void main(){int t=int(gl_FragCoord.x);"
        "if(t<" + N1H + "){" + half("W1A", "W2A", "ws1a", "ws2a", ROWS1, "t") + "}"
        "else{int tt=t-" + N1H + ";" +
        half("W1B", "W2B", "ws1b", "ws2b", ROWS2, "tt") + "}}";
}

// shaders_q8.cpp's matvec_q8_add_pair_merged: the two down-projection chunks and
// the residual in one draw.  Two loops, not one, so the compiler schedules and
// contracts each exactly as the chunked kernel's loop did; the first half's q16
// store is reproduced as an integer and then decoded, which is what makes the
// two-draw chain's rounding come back bit for bit.
string emit_add_pair_merged(const KMatvec& s) {
    const int cols_half = s.cols / 2;
    const int axw = x_texels(s.cols, s.act);          // the merged hidden plane
    const int ct = x_texels(cols_half, s.act);        // one half's texel offset
    const int rw = (s.rows + 1) / 2;
    const string ROWS = to_string(s.rows), CH = to_string(cols_half / 4),
                 AXW = to_string(axw), CT = to_string(ct), RAW = to_string(rw);
    const string WS = s.wrow
        ? wrow_scale(s.rows, "WSA", "wsra", "wsa") +
          wrow_scale(s.rows, "WSB", "wsrb", "wsb")
        : "";
    const string SA0 = s.wrow ? "sca.x" : "wsa", SA1 = s.wrow ? "sca.y" : "wsa";
    const string SB0 = s.wrow ? "scb.x" : "wsb", SB1 = s.wrow ? "scb.y" : "wsb";
    return frag_prec() + "uniform sampler2D WA,WB,X,R;uniform float wsa,wsb;"
           + WS + kDec16A + kDec16B + kEnc16Raw +
        "void main(){int t=int(gl_FragCoord.x);int r0=2*t;int r1=r0+1;" +
        (s.wrow ? "vec2 sca=wsra2(r0),scb=wsrb2(r0);" : "") +
        "vec4 rc=texture2D(R,vec2((float(t)+0.5)/float(" + RAW + "),0.5));"
        "float res0=dA(rc),res1=dB(rc);"
        "float sa0=0.0,sa1=0.0;"
        "for(int q=0;q<" + CH + ";q++){"
        "vec4 c0=texture2D(WA,vec2((float(q)+0.5)/float(" + CH + "),"
        "(float(r0)+0.5)/float(" + ROWS + ")));"
        "vec4 c1=texture2D(WA,vec2((float(q)+0.5)/float(" + CH + "),"
        "(float(" + imin_glsl("r1", to_string(s.rows - 1)) + ")+0.5)/float(" + ROWS + ")));"
        "vec4 w0=c0*255.0-128.0,w1=c1*255.0-128.0;"
        "vec4 xa=texture2D(X,vec2((float(2*q)+0.5)/float(" + AXW + "),0.5));"
        "vec4 xb=texture2D(X,vec2((float(2*q+1)+0.5)/float(" + AXW + "),0.5));"
        "float a0=dA(xa),a1=dB(xa),a2=dA(xb),a3=dB(xb);"
        "sa0+=w0.x*a0+w0.y*a1+w0.z*a2+w0.w*a3;"
        "sa1+=w1.x*a0+w1.y*a1+w1.z*a2+w1.w*a3;}"
        "float sb0=0.0,sb1=0.0;"
        "for(int q=0;q<" + CH + ";q++){"
        "vec4 d0=texture2D(WB,vec2((float(q)+0.5)/float(" + CH + "),"
        "(float(r0)+0.5)/float(" + ROWS + ")));"
        "vec4 d1=texture2D(WB,vec2((float(q)+0.5)/float(" + CH + "),"
        "(float(" + imin_glsl("r1", to_string(s.rows - 1)) + ")+0.5)/float(" + ROWS + ")));"
        "vec4 u0=d0*255.0-128.0,u1=d1*255.0-128.0;"
        "vec4 ya=texture2D(X,vec2((float(2*q+" + CT + ")+0.5)/float(" + AXW + "),0.5));"
        "vec4 yb=texture2D(X,vec2((float(2*q+1+" + CT + ")+0.5)/float(" + AXW + "),0.5));"
        "float b0=dA(ya),b1=dB(ya),b2=dA(yb),b3=dB(yb);"
        "sb0+=u0.x*b0+u0.y*b1+u0.z*b2+u0.w*b3;"
        "sb1+=u1.x*b0+u1.y*b1+u1.z*b2+u1.w*b3;}"
        "float h0=clamp(floor(sa0*" + SA0 + "+res0+0.5),-32768.0,32767.0);"
        "float h1=clamp(floor(sa1*" + SA1 + "+res1+0.5),-32768.0,32767.0);"
        "vec2 o1=enc16(sb0*" + SB0 + "+h0),o2=enc16(sb1*" + SB1 + "+h1);"
        "gl_FragColor=vec4(o1.x,o1.y,o2.x,o2.y);}";
}

// Column iterations in the untiled body, mirrored from Emit::steps().
int kg_steps(const KMatvec& s) {
    switch (s.family) {
        case KFamily::I16Row:
        case KFamily::I16Add:
            return (s.cols + 1) / 2;
        case KFamily::T3Row:
        case KFamily::T3Add:
        case KFamily::T3Pair:
        case KFamily::T3AddPair:
        case KFamily::T3PairSwiglu:
            return (s.cols + 7) / 8;
        case KFamily::Q4Row:
        case KFamily::Q4Add:
        case KFamily::Q4Add4:
        case KFamily::Q4AddPair4:
        case KFamily::Q4PairLogits:
        case KFamily::Q4PairLogits4:
            return (s.cols + 31) / 32;
        case KFamily::Q4PairSwiglu4:
            return s.cols / 8;
        case KFamily::Q4Row4:
        case KFamily::Q4BatchRow:
        case KFamily::Q4BatchRow4:
            return (s.cols + 31) / 32;
        default:
            return s.cols / 4;
    }
}

bool kg_proj_ok(XFormat f) { return f == XFormat::I24_1 || f == XFormat::F32; }

bool kg_residual_ok(XFormat res, XFormat out) {
    return x_can_residual(res) && (out == res || x_can_residual(out));
}

bool kg_supported_impl(const KMatvec& s) {
    if (s.rows <= 0 || s.cols <= 0 || s.strip < 1) return false;
    const int steps = kg_steps(s);
    if (steps <= 0 || steps % s.strip) return false;
    if (s.batched_y) {
        if (s.act != XFormat::I16_2 || !s.inline_decode) return false;
        switch (s.family) {
            case KFamily::Q8PairLogits:
            case KFamily::Q8PairSwishBias:
            case KFamily::Q8SingleRow:
            case KFamily::Q8PairFused:
            case KFamily::Q4Row4:
            case KFamily::Q4PairLogits:
            case KFamily::Q4PairLogits4:
            case KFamily::Q4PairSwiglu4:
            case KFamily::Q8FfnMulgate:
            case KFamily::I16FfnMulgate:
            case KFamily::Q4FfnMulgate:
            case KFamily::Q4FfnMulgate4:
                break;
            // The projection store's i16 matrix -- a MoE router, the one
            // projection a routed model routes on (PREFILL_2D).
            case KFamily::I16Row:
                if (s.pack != KOutPack::Proj) return false;
                break;
            case KFamily::Q8PairSwiglu:
                if (s.rows_per_frag != 2 || s.lowreg) return false;
                break;
            case KFamily::Q8AddPair:
                if ((s.res != XFormat::I16_2 && s.res != XFormat::BF16) ||
                    s.out != s.res || s.xrow != "0.5")
                    return false;
                break;
            case KFamily::Q4AddPair4:
                if ((s.res != XFormat::I16_2 && s.res != XFormat::BF16) || s.out != s.res)
                    return false;
                break;
            // The *packed* q4 residual add: a routed model's w2 chunks are not
            // RGBA4 (docs/quantization.md), so a MoE 2D prefill has to keep the
            // nibble view the serial path draws.
            case KFamily::Q4AddPair:
                if ((s.res != XFormat::I16_2 && s.res != XFormat::BF16) || s.out != s.res)
                    return false;
                break;
            // The packed-nibble projection: a MoE container's qkv/wo keep the
            // packed view (the packer marks only the expert gates RGBA4).
            case KFamily::Q4Row:
            case KFamily::T3Row:
            case KFamily::T3Pair:
            case KFamily::T3PairSwiglu:
                break;
            case KFamily::Q8Add:
            case KFamily::Q4Add:
            case KFamily::Q4Add4:
            case KFamily::T3Add:
                if ((s.res != XFormat::I24_1 && s.res != XFormat::F32) || s.out != s.res)
                    return false;
                break;
            case KFamily::T3AddPair:
                if ((s.res != XFormat::I16_2 && s.res != XFormat::BF16) || s.out != s.res)
                    return false;
                break;
            default:
                return false;
        }
    }
    switch (s.family) {
        case KFamily::Q8FfnMulgate:
            return s.weight == KWeightCodec::Q8 && s.strip == 1 &&
                   s.cols % 4 == 0 && s.rows >= 1 && s.rows_per_frag == 2 &&
                   s.pack == KOutPack::SwigluPair && s.act == XFormat::I16_2 &&
                   kg_proj_ok(s.proj) && s.hs == 0 && !s.bias && s.xrow == "0.5";
        case KFamily::I16FfnMulgate:
            return s.weight == KWeightCodec::I16 && s.strip == 1 &&
                   s.rows >= 1 && s.rows_per_frag == 2 &&
                   s.pack == KOutPack::SwigluPair && s.act == XFormat::I16_2 &&
                   kg_proj_ok(s.proj) && !s.wrow && s.hs == 0 && !s.bias && s.xrow == "0.5";
        case KFamily::Q4FfnMulgate:
        case KFamily::Q4FfnMulgate4:
            return s.weight == KWeightCodec::Q4 && s.strip == 1 &&
                   s.cols % 32 == 0 && s.rows >= 1 && s.rows_per_frag == 2 &&
                   s.pack == KOutPack::SwigluPair && s.act == XFormat::I16_2 &&
                   kg_proj_ok(s.proj) && !s.wrow && s.hs == 0 && !s.bias && s.xrow == "0.5";
        case KFamily::Q8PairLogits:
            // An odd row count is a legitimate logits tile: the last fragment
            // writes row rows-1 and a phantom row past the end, exactly as the
            // builder did (the viewport is (rows+1)/2 wide and the reader stops
            // at rows).  Requiring an even count killed every container whose
            // vocabulary tile is odd (void1 259, opus/minecraft 489).
            return s.weight == KWeightCodec::Q8 &&
                   s.cols % 4 == 0 && s.rows >= 2 &&
                   s.rows_per_frag == 2 && s.pack == KOutPack::Q16Pair &&
                   (!s.bias || (s.act == XFormat::I16_2 && s.inline_decode)) &&
                   s.hs == 0 && s.xrow == "0.5";
        case KFamily::Q8PairSwishBias:
            return s.weight == KWeightCodec::Q8 && s.act == XFormat::I16_2 &&
                   s.out == XFormat::I16_2 && s.inline_decode &&
                   s.cols % 4 == 0 && s.rows >= 2 &&
                   s.rows_per_frag == 2 && s.pack == KOutPack::Q16Pair && s.bias &&
                   s.hs == 0 && s.xrow == "0.5";
        case KFamily::Q8TripleLogits:
            // Three rows a fragment, the pair store unchanged and the third row
            // in the depth buffer.  A row count that does not divide by 3 is
            // emittable since 2026-12-07: the pass draws ceil(rows/3) fragments
            // and the reader stops at `rows`, so the last fragment's phantom
            // rows fetch the last weight texel (CLAMP_TO_EDGE) and are never
            // read -- the same trick the pair family has always used for an odd
            // tile.
            //
            // The row-scale plane is refused, and the reason is measured rather
            // than assumed.  A fragment covering rows 3t, 3t+1, 3t+2 straddles
            // two texels of a plane packing rows (2t, 2t+1), so the epilogue has
            // to ask the WS sampler more than once.  probes/triple_wrow_probe
            // showed that repeated fetch is exact *in isolation* (0 of 1024 bad
            // at 1536 rows, a wrong texel failing 511/1024), and an arm was
            // shipped on that reading -- then measured in the kernel it exists
            // for, where it is wrong: on VC4 the repeated WS fetch inside a
            // fragment that also loops over W and X returns garbage from the
            // second tile on (feng q8: `on` reaches the +-128 q16 rail where
            // `off` stays inside +-9.5; a two-fetch variant keeps lane 0 exact
            // and loses lane 2, the second WS fetch, on 8 of 11 tiles).  The
            // probe's arms never combined a multi-fetch WS with the matvec
            // loop, which is the combination that fails.  wrow_probe's original
            // finding stands; only its trigger was mislocated.
            return s.weight == KWeightCodec::Q8 && s.act == XFormat::I16_2 &&
                   s.inline_decode && s.cols % 4 == 0 && s.rows >= 3 &&
                   s.rows_per_frag == 3 &&
                   s.pack == KOutPack::Q16PairDepth && !s.wrow && !s.bias &&
                   s.hs == 0 && s.xrow == "0.5";
        case KFamily::Q8PairSwiglu:
            if (s.rows_per_frag == 4)
                return s.weight == KWeightCodec::Q8 && s.act == XFormat::I16_2 &&
                       s.cols % 4 == 0 && s.rows >= 4 && s.rows % 4 == 0 &&
                       s.pack == KOutPack::SwigluU8 && !s.wrow && !s.bias && s.hs >= 0 &&
                       s.hs <= 5 && s.xrow == "0.5" && s.inline_decode;
            return s.weight == KWeightCodec::Q8 &&
                   s.cols % 4 == 0 && s.rows >= 2 && s.rows_per_frag == 2 &&
                   s.pack == KOutPack::SwigluPair && !s.bias && s.hs >= 0 && s.hs <= 5 &&
                   s.xrow == "0.5" && !s.lowreg && !s.fold;
        case KFamily::Q8PairFused:
            return s.weight == KWeightCodec::Q8 &&
                   s.cols % 4 == 0 && s.rows >= 1 && s.rows_per_frag == 1 &&
                   s.pack == KOutPack::PairFused && !s.bias && s.hs == 0 &&
                   s.xrow == "0.5" && s.inline_decode;
        case KFamily::Q8Add:
            // The inline integer form is the (I16_2, I16_1, I16_1) triple; every
            // other activation/base/store combination is the builder's generic
            // arm (head + x_residual_glsl + X4Q + YST1Q/xs1), which the deleted
            // builder spelled for any residual-capable pair.
            return s.weight == KWeightCodec::Q8 &&
                   s.cols % 4 == 0 && s.rows >= 1 && s.rows_per_frag == 1 &&
                   s.pack == KOutPack::AddQ16 && kg_residual_ok(s.res, s.out) &&
                   !s.bias && s.hs == 0 && s.xrow == "0.5" && s.inline_decode;
        case KFamily::Q8AddXRow:
            return s.weight == KWeightCodec::Q8 && s.act == XFormat::I16_2 &&
                   s.cols % 4 == 0 && s.rows >= 1 && s.rows_per_frag == 1 &&
                   s.pack == KOutPack::AddRes && kg_residual_ok(s.res, s.out) &&
                   !s.bias && s.hs == 0 && s.xrow == "xr";
        case KFamily::Q8AddPair:
            return s.weight == KWeightCodec::Q8 &&
                   s.cols % 4 == 0 && s.rows >= 2 && s.rows_per_frag == 2 &&
                   s.pack == KOutPack::Q16Pair && s.hs == 0 &&
                   (s.xrow == "0.5" || s.xrow == "xr");
        case KFamily::Q8SingleRow:
            return s.weight == KWeightCodec::Q8 &&
                   s.cols % 4 == 0 && s.rows >= 1 && s.rows_per_frag == 1 &&
                   s.pack == KOutPack::Proj && kg_proj_ok(s.proj) && !s.bias &&
                   s.hs == 0 && s.xrow == "0.5";
        case KFamily::Q8BatchRow:
            // The activation format is not gated: the builder's generic fetch
            // spells I24_1 and I16_1 and falls through to the I8_4 form for
            // everything else, and the matrix compares that text too, so a gate
            // here would turn a byte comparison into an omission.
            return s.weight == KWeightCodec::Q8 &&
                   s.cols % 4 == 0 && s.rows >= 1 && s.rows_per_frag == 1 &&
                   s.pack == KOutPack::Proj && kg_proj_ok(s.proj) && !s.bias &&
                   s.hs == 0 && s.xrow == "0.5";
        case KFamily::I16Row:
            return s.weight == KWeightCodec::I16 && s.rows >= 1 && s.rows_per_frag == 1 &&
                   s.pack == KOutPack::Proj && kg_proj_ok(s.out) && !s.wrow && !s.bias &&
                   s.hs == 0 && s.xrow == "0.5";
        case KFamily::I16Add:
            return s.weight == KWeightCodec::I16 && s.rows >= 1 && s.rows_per_frag == 1 &&
                   s.pack == KOutPack::AddRes && kg_residual_ok(s.res, s.out) && !s.wrow &&
                   !s.bias && s.hs == 0 && s.xrow == "0.5";
        case KFamily::T3Row:
            return s.weight == KWeightCodec::T3 && s.cols % 8 == 0 && s.rows >= 1 &&
                   s.rows_per_frag == 1 && s.pack == KOutPack::Proj && kg_proj_ok(s.out) &&
                   s.t3_th > 0 && s.t3_tiles >= 1 && !s.bias && s.hs == 0 && s.xrow == "0.5";
        case KFamily::T3Add:
            return s.weight == KWeightCodec::T3 && s.cols % 8 == 0 && s.rows >= 1 &&
                   s.rows_per_frag == 1 && s.pack == KOutPack::AddRes &&
                   kg_residual_ok(s.res, s.out) && s.t3_th > 0 && s.t3_tiles >= 1 &&
                   !s.bias && s.hs == 0 && s.xrow == "0.5";
        case KFamily::T3Pair:
            return s.weight == KWeightCodec::T3 && s.cols % 8 == 0 && s.rows >= 1 &&
                   s.rows_per_frag == 2 && s.pack == KOutPack::Q16Pair &&
                   s.t3_th > 0 && s.t3_tiles >= 1 && !s.bias && s.hs == 0 &&
                   s.xrow == "0.5";
        case KFamily::T3AddPair:
            // res/out are not gated, exactly as Q4AddPair4's are not: the
            // builder emits x_pair2_glsl(out) + x_residual_glsl(res) for any
            // format pair and the matrix compares every one of them, so a gate
            // here would turn a byte comparison into an omission.
            return s.weight == KWeightCodec::T3 && s.cols % 8 == 0 && s.rows >= 1 &&
                   s.rows_per_frag == 2 && s.pack == KOutPack::Q16Pair &&
                   s.t3_th > 0 && s.t3_tiles >= 1 && !s.bias && s.hs == 0 &&
                   s.xrow == "0.5";
        case KFamily::T3PairSwiglu:
            return s.weight == KWeightCodec::T3 && s.cols % 8 == 0 && s.rows >= 2 &&
                   s.rows_per_frag == 2 && s.pack == KOutPack::SwigluPair &&
                   s.t3_th > 0 && s.t3_tiles >= 1 && !s.bias && s.hs >= 0 && s.hs <= 5 &&
                   s.xrow == "0.5";
        case KFamily::Q8PairSwigluMerged:
            // No strip axis: the merged main is two chunk loops, not one body a
            // step, and a K>1 spec would silently emit the K=1 text.
            // The second chunk may be empty (the builder's need_shape is
            // n1 + n2 > 0) and the matrix exercises that boundary; the first is
            // the spec's `rows`, which the global rows > 0 bound refuses.
            return s.weight == KWeightCodec::Q8 && s.strip == 1 && s.cols % 4 == 0 &&
                   s.rows >= 0 && s.rows2 >= 0 && s.rows + s.rows2 >= 1 &&
                   (!s.wrow || ((s.rows % 2 == 0) && (s.rows2 % 2 == 0))) &&
                   s.rows_per_frag == 2 &&
                   s.pack == KOutPack::SwigluPair && s.hs >= 0 && s.hs <= 5 &&
                   !s.bias && s.xrow == "0.5";
        case KFamily::Q8AddPairMerged:
            // The builder emits nothing outside the all-q16 triple (the caller's
            // gate refuses the other formats), so the spec is refused here for
            // the same reason: never substitute another kernel.
            // s.cols % 4 == 0 is the builder's need_shape(rows, 2*cols_half, 4).
            return s.weight == KWeightCodec::Q8 && s.strip == 1 && s.cols % 4 == 0 &&
                   s.rows >= 1 && s.rows_per_frag == 2 && s.pack == KOutPack::Q16Pair &&
                   s.act == XFormat::I16_2 && s.res == XFormat::I16_2 &&
                   s.out == XFormat::I16_2 && !s.bias && s.hs == 0 && s.xrow == "0.5";
        case KFamily::Q4Pair:
            // The packed-nibble pair gate has no inline-decode or strip axis:
            // matvec_i4_pair spells one body, and the q4 path stays at K=1.
            return s.weight == KWeightCodec::Q4 && s.strip == 1 && s.cols % 32 == 0 &&
                   s.rows >= 1 && s.rows_per_frag == 1 && s.pack == KOutPack::Q16Pair &&
                   !s.wrow && !s.bias && s.hs == 0 && s.xrow == "0.5";
        case KFamily::Q4PairSwiglu:
            return s.weight == KWeightCodec::Q4 && s.strip == 1 && s.cols % 32 == 0 &&
                   s.rows >= 2 && s.rows_per_frag == 2 && s.pack == KOutPack::SwigluPair &&
                   s.hs >= 0 && s.hs <= 5 && !s.wrow && !s.bias && s.xrow == "0.5";
        case KFamily::Q4AddPair:
            // res/out are not gated: the builder emits x_pair2_glsl(out) +
            // x_residual_glsl(res) for any pair, and the matrix compares every
            // one of them.
            return s.weight == KWeightCodec::Q4 && s.strip == 1 && s.cols % 32 == 0 &&
                   s.rows >= 1 && s.rows_per_frag == 2 && s.pack == KOutPack::Q16Pair &&
                   !s.wrow && !s.bias && s.hs == 0 && s.xrow == "0.5";
        case KFamily::Q4Row:
            return s.weight == KWeightCodec::Q4 && s.cols % 32 == 0 && s.rows >= 1 &&
                   s.rows_per_frag == 1 && s.pack == KOutPack::Proj && kg_proj_ok(s.out) &&
                   !s.wrow && !s.bias && s.hs == 0 && s.xrow == "0.5";
        case KFamily::Q4Add:
            return s.weight == KWeightCodec::Q4 && s.cols % 32 == 0 && s.rows >= 1 &&
                   s.rows_per_frag == 1 && s.pack == KOutPack::AddRes &&
                   kg_residual_ok(s.res, s.out) && !s.wrow && !s.bias && s.hs == 0 &&
                   s.xrow == "0.5";
        case KFamily::Q4Row4:
            return s.weight == KWeightCodec::Q4 && s.cols % 32 == 0 && s.rows >= 1 &&
                   s.rows_per_frag == 1 && s.pack == KOutPack::Proj && kg_proj_ok(s.out) &&
                   !s.wrow && !s.bias && s.hs == 0 && s.xrow == "0.5";
        case KFamily::Q4BatchRow:
        case KFamily::Q4BatchRow4:
            return s.weight == KWeightCodec::Q4 && s.cols % 32 == 0 && s.rows >= 1 &&
                   s.rows_per_frag == 1 && s.pack == KOutPack::Proj && kg_proj_ok(s.proj) &&
                   s.act != XFormat::I8_4 && !s.wrow && !s.bias && s.hs == 0 &&
                   s.xrow == "0.5" && !s.batched_y;
        case KFamily::Q4PairSwiglu4:
            return s.weight == KWeightCodec::Q4 && s.cols % 32 == 0 && s.rows >= 2 &&
                   s.rows_per_frag == 2 && s.pack == KOutPack::SwigluPair && !s.wrow &&
                   !s.bias && s.hs >= 0 && s.hs <= 5 && s.xrow == "0.5";
        case KFamily::Q4Add4:
            // One filter, the q4 4x4 single-row add: the store's format pair is
            // not gated (the builder emitted x_residual_glsl(res) +
            // x_store_glsl(out) for any pair and the matrix compares all 25).
            return s.weight == KWeightCodec::Q4 && s.strip == 1 && s.cols % 32 == 0 &&
                   s.rows >= 1 && s.rows_per_frag == 1 && s.pack == KOutPack::AddRes &&
                   !s.wrow && !s.bias && s.hs == 0 && s.xrow == "0.5";
        case KFamily::Q4AddPair4:
            // The res/out pair is not gated: the shipped builder emits
            // x_pair2_glsl(out) + x_residual_glsl(res) for any format pair and
            // the 4x4 matrix compares all 25 of them, so a gate here would turn
            // a byte comparison into an omission.
            return s.weight == KWeightCodec::Q4 && s.cols % 32 == 0 && s.rows >= 2 &&
                   s.rows_per_frag == 2 && s.pack == KOutPack::Q16Pair && !s.wrow &&
                   !s.bias && s.hs == 0 && s.xrow == "0.5";
        case KFamily::Q4PairLogits:
            return s.weight == KWeightCodec::Q4 && s.strip == 1 && s.cols % 32 == 0 &&
                   s.rows >= 1 && s.rows_per_frag == 2 && s.pack == KOutPack::Q16Pair &&
                   !s.wrow && !s.bias && s.hs == 0 && s.xrow == "0.5";
        case KFamily::Q4PairLogits4:
            return s.weight == KWeightCodec::Q4 && s.cols % 32 == 0 && s.rows >= 1 &&
                   s.rows_per_frag == 2 && s.pack == KOutPack::Q16Pair && !s.wrow &&
                   !s.bias && s.hs == 0 && s.xrow == "0.5";
    }
    return false;
}

}  // namespace

// The public form (kernel_gen.h): the same answer kg_matvec gives as an empty
// string.  A caller that must choose between two families before it builds
// either text asks here, so the choice and the emitter cannot disagree.
bool kg_supported(const KMatvec& s) { return kg_supported_impl(s); }

KMatvec kg_q8_pair_logits(int rows, int cols, bool wrow, bool bias) {
    KMatvec s;
    s.family = KFamily::Q8PairLogits;
    s.rows = rows;
    s.cols = cols;
    s.wrow = wrow;
    s.bias = bias;
    s.rows_per_frag = 2;
    s.pack = KOutPack::Q16Pair;
    return s;
}

KMatvec kg_q8_pair_swish_bias(int rows, int cols, bool wrow) {
    KMatvec s;
    s.family = KFamily::Q8PairSwishBias;
    s.rows = rows;
    s.cols = cols;
    s.wrow = wrow;
    s.bias = true;
    s.rows_per_frag = 2;
    s.pack = KOutPack::Q16Pair;
    return s;
}

KMatvec kg_q8_triple_logits(int rows, int cols, bool wrow) {
    KMatvec s;
    s.family = KFamily::Q8TripleLogits;
    s.rows = rows;
    s.cols = cols;
    s.wrow = wrow;
    s.rows_per_frag = 3;
    s.pack = KOutPack::Q16PairDepth;
    return s;
}

KMatvec kg_q8_ffn_mulgate(int rows, int cols, XFormat act, XFormat proj, bool wrow) {
    KMatvec s;
    s.family = KFamily::Q8FfnMulgate;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.proj = proj;
    s.wrow = wrow;
    s.rows_per_frag = 2;
    s.pack = KOutPack::SwigluPair;
    return s;
}

KMatvec kg_i16_ffn_mulgate(int rows, int cols, XFormat act, XFormat proj) {
    KMatvec s;
    s.family = KFamily::I16FfnMulgate;
    s.weight = KWeightCodec::I16;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.proj = proj;
    s.rows_per_frag = 2;
    s.pack = KOutPack::SwigluPair;
    return s;
}

KMatvec kg_q4_ffn_mulgate(int rows, int cols, XFormat act, XFormat proj, bool fmt4, bool q4_shift) {
    KMatvec s;
    s.family = fmt4 ? KFamily::Q4FfnMulgate4 : KFamily::Q4FfnMulgate;
    s.weight = KWeightCodec::Q4;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.proj = proj;
    s.q4_shift = q4_shift;
    s.rows_per_frag = 2;
    s.pack = KOutPack::SwigluPair;
    return s;
}

KMatvec kg_q8_pair_swiglu(int rows, int cols, bool wrow, int hs) {
    KMatvec s;
    s.family = KFamily::Q8PairSwiglu;
    s.rows = rows;
    s.cols = cols;
    s.wrow = wrow;
    s.hs = hs;
    s.rows_per_frag = 2;
    s.pack = KOutPack::SwigluPair;
    return s;
}

KMatvec kg_q8_pair_swiglu_lowreg(int rows, int cols, bool wrow, int hs) {
    KMatvec s = kg_q8_pair_swiglu(rows, cols, wrow, hs);
    s.lowreg = true;
    return s;
}

KMatvec kg_q8_pair_swiglu_fold(int rows, int cols, bool wrow, int hs) {
    KMatvec s = kg_q8_pair_swiglu(rows, cols, wrow, hs);
    s.fold = true;
    return s;
}

KMatvec kg_q8_pair_swiglu4(int rows, int cols, int hs) {
    KMatvec s;
    s.family = KFamily::Q8PairSwiglu;
    s.rows = rows;
    s.cols = cols;
    s.hs = hs;
    s.rows_per_frag = 4;
    s.pack = KOutPack::SwigluU8;
    return s;
}

KMatvec kg_q8_pair_fused(int rows, int cols, bool wrow) {
    KMatvec s;
    s.family = KFamily::Q8PairFused;
    s.rows = rows;
    s.cols = cols;
    s.wrow = wrow;
    s.rows_per_frag = 1;
    s.pack = KOutPack::PairFused;
    return s;
}

KMatvec kg_q8_pair_swiglu_merged(int n1, int n2, int cols, XFormat act, int hs,
                                  bool wrow) {
    KMatvec s;
    s.family = KFamily::Q8PairSwigluMerged;
    s.rows = n1;
    s.rows2 = n2;
    s.cols = cols;
    s.act = act;
    s.hs = hs;
    s.wrow = wrow;
    s.rows_per_frag = 2;
    s.pack = KOutPack::SwigluPair;
    return s;
}

KMatvec kg_q8_add_pair_merged(int rows, int cols_half, XFormat act, XFormat res, XFormat of,
                              bool wrow) {
    KMatvec s;
    s.family = KFamily::Q8AddPairMerged;
    s.rows = rows;
    s.cols = 2 * cols_half;   // the merged hidden plane spans both chunks
    s.act = act;
    s.res = res;
    s.out = of;
    s.wrow = wrow;
    s.rows_per_frag = 2;
    s.pack = KOutPack::Q16Pair;
    return s;
}

KMatvec kg_q8_add(int rows, int cols, bool wrow) {
    KMatvec s;
    s.family = KFamily::Q8Add;
    s.rows = rows;
    s.cols = cols;
    s.wrow = wrow;
    s.rows_per_frag = 1;
    s.res = XFormat::I16_1;
    s.out = XFormat::I16_1;
    s.pack = KOutPack::AddQ16;
    return s;
}

KMatvec kg_q8_add_pair(int rows, int cols, bool wrow, bool bias, const char* xrow) {
    KMatvec s;
    s.family = KFamily::Q8AddPair;
    s.rows = rows;
    s.cols = cols;
    s.wrow = wrow;
    s.bias = bias;
    s.xrow = xrow ? xrow : "0.5";
    s.rows_per_frag = 2;
    s.res = XFormat::I16_2;
    s.out = XFormat::I16_2;
    s.pack = KOutPack::Q16Pair;
    return s;
}

KMatvec kg_q8_add_xrow(int rows, int cols, bool wrow) {
    KMatvec s;
    s.family = KFamily::Q8AddXRow;
    s.rows = rows;
    s.cols = cols;
    s.wrow = wrow;
    s.xrow = "xr";
    s.rows_per_frag = 1;
    s.pack = KOutPack::AddRes;
    return s;
}

KMatvec kg_q8_single_row(int rows, int cols, XFormat proj, bool wrow) {
    KMatvec s;
    s.family = KFamily::Q8SingleRow;
    s.rows = rows;
    s.cols = cols;
    s.wrow = wrow;
    s.proj = proj;
    s.rows_per_frag = 1;
    s.pack = KOutPack::Proj;
    return s;
}

KMatvec kg_q8_batch(int rows, int cols, XFormat act, XFormat proj, bool wrow) {
    KMatvec s;
    s.family = KFamily::Q8BatchRow;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.proj = proj;
    s.wrow = wrow;
    s.rows_per_frag = 1;
    s.pack = KOutPack::Proj;
    return s;
}

KMatvec kg_q4_batch(int rows, int cols, XFormat act, XFormat proj, bool fmt4, bool inl,
                    bool q4_shift) {
    KMatvec s;
    s.family = fmt4 ? KFamily::Q4BatchRow4 : KFamily::Q4BatchRow;
    s.weight = KWeightCodec::Q4;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.proj = proj;
    s.inline_decode = inl;
    s.q4_shift = q4_shift;
    s.rows_per_frag = 1;
    s.pack = KOutPack::Proj;
    return s;
}

KMatvec kg_i16_row(int rows, int cols, XFormat act, XFormat of) {
    KMatvec s;
    s.family = KFamily::I16Row;
    s.weight = KWeightCodec::I16;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.out = of;
    s.rows_per_frag = 1;
    s.pack = KOutPack::Proj;
    return s;
}

KMatvec kg_i16_add(int rows, int cols, XFormat act, XFormat res, XFormat of) {
    KMatvec s;
    s.family = KFamily::I16Add;
    s.weight = KWeightCodec::I16;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.res = res;
    s.out = of;
    s.rows_per_frag = 1;
    s.pack = KOutPack::AddRes;
    return s;
}

KMatvec kg_t3_row(int rows, int cols, XFormat act, XFormat of, bool wrow, int th, int tiles) {
    KMatvec s;
    s.family = KFamily::T3Row;
    s.weight = KWeightCodec::T3;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.out = of;
    s.wrow = wrow;
    s.t3_th = th;
    s.t3_tiles = tiles;
    s.rows_per_frag = 1;
    s.pack = KOutPack::Proj;
    return s;
}

KMatvec kg_t3_add(int rows, int cols, XFormat act, XFormat res, XFormat of, bool wrow,
                  int th, int tiles) {
    KMatvec s;
    s.family = KFamily::T3Add;
    s.weight = KWeightCodec::T3;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.res = res;
    s.out = of;
    s.wrow = wrow;
    s.t3_th = th;
    s.t3_tiles = tiles;
    s.rows_per_frag = 1;
    s.pack = KOutPack::AddRes;
    return s;
}

KMatvec kg_t3_pair(int rows, int cols, XFormat act, bool wrow, int th, int tiles) {
    KMatvec s;
    s.family = KFamily::T3Pair;
    s.weight = KWeightCodec::T3;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.wrow = wrow;
    s.t3_th = th;
    s.t3_tiles = tiles;
    s.rows_per_frag = 2;
    s.pack = KOutPack::Q16Pair;
    return s;
}

KMatvec kg_t3_pair_swiglu(int rows, int cols, XFormat act, bool wrow, int hs, int th, int tiles) {
    KMatvec s;
    s.family = KFamily::T3PairSwiglu;
    s.weight = KWeightCodec::T3;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.wrow = wrow;
    s.hs = hs;
    s.t3_th = th;
    s.t3_tiles = tiles;
    s.rows_per_frag = 2;
    s.pack = KOutPack::SwigluPair;
    return s;
}

KMatvec kg_t3_add_pair(int rows, int cols, XFormat act, XFormat res, XFormat of, bool wrow,
                       int th, int tiles) {
    KMatvec s;
    s.family = KFamily::T3AddPair;
    s.weight = KWeightCodec::T3;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.res = res;
    s.out = of;
    s.wrow = wrow;
    s.t3_th = th;
    s.t3_tiles = tiles;
    s.rows_per_frag = 2;
    s.pack = KOutPack::Q16Pair;
    return s;
}

KMatvec kg_q4_row(int rows, int cols, XFormat act, XFormat of, bool inl, bool q4_shift) {
    KMatvec s;
    s.family = KFamily::Q4Row;
    s.weight = KWeightCodec::Q4;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.out = of;
    s.inline_decode = inl;
    s.q4_shift = q4_shift;
    s.rows_per_frag = 1;
    s.pack = KOutPack::Proj;
    return s;
}

KMatvec kg_q4_row4(int rows, int cols, XFormat act, XFormat of, bool inl) {
    KMatvec s;
    s.family = KFamily::Q4Row4;
    s.weight = KWeightCodec::Q4;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.out = of;
    s.inline_decode = inl;
    s.rows_per_frag = 1;
    s.pack = KOutPack::Proj;
    return s;
}

KMatvec kg_q4_pair_swiglu4(int rows, int cols, XFormat act, bool inl, int hs) {
    KMatvec s;
    s.family = KFamily::Q4PairSwiglu4;
    s.weight = KWeightCodec::Q4;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.inline_decode = inl;
    s.hs = hs;
    s.rows_per_frag = 2;
    s.pack = KOutPack::SwigluPair;
    return s;
}

KMatvec kg_q4_add4(int rows, int cols, XFormat act, XFormat res, XFormat of) {
    KMatvec s;
    s.family = KFamily::Q4Add4;
    s.weight = KWeightCodec::Q4;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.res = res;
    s.out = of;
    s.rows_per_frag = 1;
    s.pack = KOutPack::AddRes;
    return s;
}

KMatvec kg_q4_add_pair4(int rows, int cols, XFormat act, XFormat res, XFormat of, bool inl) {
    KMatvec s;
    s.family = KFamily::Q4AddPair4;
    s.weight = KWeightCodec::Q4;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.res = res;
    s.out = of;
    s.inline_decode = inl;
    s.rows_per_frag = 2;
    s.pack = KOutPack::Q16Pair;
    return s;
}

KMatvec kg_q4_pair(int rows, int cols, XFormat act, bool q4_shift) {
    KMatvec s;
    s.family = KFamily::Q4Pair;
    s.weight = KWeightCodec::Q4;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.q4_shift = q4_shift;
    s.rows_per_frag = 1;
    s.pack = KOutPack::Q16Pair;
    return s;
}

KMatvec kg_q4_pair_swiglu(int rows, int cols, XFormat act, bool inl, int hs, bool q4_shift) {
    KMatvec s;
    s.family = KFamily::Q4PairSwiglu;
    s.weight = KWeightCodec::Q4;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.inline_decode = inl;
    s.hs = hs;
    s.q4_shift = q4_shift;
    s.rows_per_frag = 2;
    s.pack = KOutPack::SwigluPair;
    return s;
}

KMatvec kg_q4_add_pair(int rows, int cols, XFormat act, XFormat res, XFormat of, bool inl,
                       bool q4_shift) {
    KMatvec s;
    s.family = KFamily::Q4AddPair;
    s.weight = KWeightCodec::Q4;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.res = res;
    s.out = of;
    s.inline_decode = inl;
    s.q4_shift = q4_shift;
    s.rows_per_frag = 2;
    s.pack = KOutPack::Q16Pair;
    return s;
}

KMatvec kg_q4_pair_logits(int rows, int cols, XFormat act, bool inl, bool q4_shift) {
    KMatvec s;
    s.family = KFamily::Q4PairLogits;
    s.weight = KWeightCodec::Q4;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.inline_decode = inl;
    s.q4_shift = q4_shift;
    s.rows_per_frag = 2;
    s.pack = KOutPack::Q16Pair;
    return s;
}

KMatvec kg_q4_pair_logits4(int rows, int cols, XFormat act, bool inl) {
    KMatvec s;
    s.family = KFamily::Q4PairLogits4;
    s.weight = KWeightCodec::Q4;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.inline_decode = inl;
    s.rows_per_frag = 2;
    s.pack = KOutPack::Q16Pair;
    return s;
}

KMatvec kg_q4_add(int rows, int cols, XFormat act, XFormat res, XFormat of, bool q4_shift) {
    KMatvec s;
    s.family = KFamily::Q4Add;
    s.weight = KWeightCodec::Q4;
    s.rows = rows;
    s.cols = cols;
    s.act = act;
    s.res = res;
    s.out = of;
    s.q4_shift = q4_shift;
    s.rows_per_frag = 1;
    s.pack = KOutPack::AddRes;
    return s;
}

int kg_matvec_steps(const KMatvec& s) { return kg_steps(s); }

std::string kg_matvec(const KMatvec& s) {
    if (!kg_supported_impl(s)) return std::string();
    // The merged FFN families have no strip axis and spell their whole main, so
    // they do not go through Emit's body-a-step loop.
    if (s.family == KFamily::Q8PairSwigluMerged) return emit_pair_swiglu_merged(s);
    if (s.family == KFamily::Q8AddPairMerged) return emit_add_pair_merged(s);
    const Emit e(s);
    return e.prelude() + e.prologue() + e.decls() + e.loop() + e.folds() + e.epilogue();
}

int kg_matvec_budget(const KMatvec& s) {
    if (!kg_supported_impl(s)) return 0;
    // Per strip step: four fetches, two coordinate evaluations, four decode
    // moves and eight multiply-adds (paired into four instructions) -- the
    // pair-logits reference the audit prints next to the measured exec cycles.
    // A planning number, not a measurement.
    return s.strip * 14 + 6;
}
