// Does the generator reproduce the shipped kernel, byte for byte?
//
// kernel_gen owns a matvec body once and takes its axes as values.  The only
// thing that makes that safe next to the shipped kernels is this: with the
// shipped axes every family must emit exactly the text the hand-written builder
// emits.  A refactor that changes a byte is a numerics change here, and the
// shader digests would not be able to tell the two apart.
//
// The strip is then checked structurally, not by a golden: K=2/4 must move the
// loop bound, declare one accumulator chain a column step and leave the output
// after the loop.  A spec the emitter does not know must return an empty string,
// never another kernel.
#include "checks.h"

#include "kernel_gen.h"
#include "shaders.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using std::string;
using std::to_string;

// shaders_q4.cpp asks the driver for the ES3 nibble split; the test supplies
// that axis itself so both branches can be compared with the shipped builder.
static bool g_q4_shift = false;
bool gpu_q4_shift() { return g_q4_shift; }

namespace {

int count_sub(const string& s, const string& needle) {
    int n = 0;
    for (size_t at = s.find(needle); at != string::npos; at = s.find(needle, at + needle.size()))
        ++n;
    return n;
}

// The index of the closing brace of the generated column loop.
size_t loop_end(const string& s) {
    size_t at = s.find("for(int q=0;q<");
    if (at == string::npos) at = s.find("for(int g=0;g<");
    if (at == string::npos) return string::npos;
    size_t i = s.find('{', at);
    if (i == string::npos) return string::npos;
    int depth = 0;
    for (; i < s.size(); ++i) {
        if (s[i] == '{') ++depth;
        else if (s[i] == '}' && --depth == 0) return i;
    }
    return string::npos;
}

void check_golden(const char* name, const KMatvec& s, const string& shipped) {
    const string gen = kg_matvec(s);
    if (gen.empty()) {
        checks::fail(__FILE__, __LINE__, string(name) + ": the generator emitted nothing");
        return;
    }
    if (gen == shipped) {
        printf("ok    %s: %zu bytes identical\n", name, gen.size());
        return;
    }
    size_t at = 0;
    while (at < gen.size() && at < shipped.size() && gen[at] == shipped[at]) ++at;
    checks::fail(__FILE__, __LINE__,
                 string(name) + ": text differs at byte " + to_string(at) + "\n  gen:     " +
                     checks::esc(gen.substr(at, 80)) + "\n  shipped: " +
                     checks::esc(shipped.substr(at, 80)));
}

void check_strip(const char* name, KMatvec s, const char* acc0, int nacc, int steps, int K) {
    s.strip = K;
    const string text = kg_matvec(s);
    if (text.empty()) {
        checks::fail(__FILE__, __LINE__, string(name) + ": strip emitted nothing");
        return;
    }
    const string bound_q = "for(int q=0;q<" + to_string(steps / K) + ";q++)";
    const string bound_g = "for(int g=0;g<" + to_string(steps / K) + ";g++)";
    if (text.find(bound_q) == string::npos && text.find(bound_g) == string::npos)
        checks::fail(__FILE__, __LINE__, string(name) + ": loop bound is not steps/K");
    const int chains = count_sub(text, "=0.0");
    if (chains != nacc * K)
        checks::fail(__FILE__, __LINE__, string(name) + ": " + to_string(chains) +
                                                 " accumulator chains, want " + to_string(nacc * K));
    const size_t end = loop_end(text);
    if (end == string::npos)
        checks::fail(__FILE__, __LINE__, string(name) + ": no closed column loop");
    else if (text.find("gl_FragColor") == string::npos || text.find("gl_FragColor") < end)
        checks::fail(__FILE__, __LINE__, string(name) + ": the output is not after the loop");
    if (text.find(string(acc0) + "_0") == string::npos)
        checks::fail(__FILE__, __LINE__, string(name) + ": the first chain is not suffixed");
    printf("ok    %s K=%d: %zu bytes, %d chains\n", name, K, text.size(), nacc * K);
}

void check_unsupported(const char* name, const KMatvec& s) {
    if (!kg_matvec(s).empty())
        checks::fail(__FILE__, __LINE__, string(name) + ": an unsupported spec must emit nothing");
    else
        printf("ok    %s: unsupported spec emits nothing\n", name);
}

}  // namespace

int main() {
    // The q4 builders read four pricing probes from the environment themselves;
    // the emitter only knows the shipped decode, so this golden runs unset.
    for (const char* e : {"Q4_NOMIN", "Q4_HFAST", "Q4_NOUNPACK", "Q4_BFAST", "Q4_MV4"})
        unsetenv(e);

    struct Shape { int rows, cols; };
    const Shape shapes[] = {{1536, 768}, {2432, 768}, {768, 2432}, {6400, 768}, {256, 128}};

    // The four q8 families, K=1: byte for byte the shipped builder.
    for (const Shape& sh : shapes) {
        check_golden("pair_logits", kg_pair_logits(sh.rows, sh.cols, false),
                     matvec_q8_pair_logits(sh.rows, sh.cols, XFormat::I16_2, false));
        check_golden("pair_swiglu", kg_pair_swiglu(sh.rows, sh.cols, false, 0),
                     matvec_q8_pair_swiglu(sh.rows, sh.cols, XFormat::I16_2, true, false, 0));
        check_golden("pair_fused", kg_pair_fused(sh.rows, sh.cols, false),
                     matvec_q8_pair_fused(sh.rows, sh.cols, XFormat::I16_2, false));
        check_golden("add", kg_add(sh.rows, sh.cols, false),
                     matvec_q8_add(sh.rows, sh.cols, XFormat::I16_2, XFormat::I16_1,
                                   XFormat::I16_1, false));
        check_golden("add_pair", kg_add_pair(sh.rows, sh.cols, false, false),
                     matvec_q8_add_pair(sh.rows, sh.cols, XFormat::I16_2, XFormat::I16_2,
                                        XFormat::I16_2, true, false, false));
        check_golden("single_row/i24", kg_single_row(sh.rows, sh.cols, XFormat::I24_1, false),
                     matvec_q8(sh.rows, sh.cols, XFormat::I16_2, XFormat::I24_1, false));
        check_golden("single_row/f32", kg_single_row(sh.rows, sh.cols, XFormat::F32, false),
                     matvec_q8(sh.rows, sh.cols, XFormat::I16_2, XFormat::F32, false));
    }

    // The axes inside a family: the row-scale plane, the hidden scale, the bias
    // fold and the batch X row are all text, so each has its own golden.
    check_golden("pair_logits/wrow", kg_pair_logits(1536, 768, true),
                 matvec_q8_pair_logits(1536, 768, XFormat::I16_2, true));
    check_golden("pair_swiglu/wrow/hs1", kg_pair_swiglu(1536, 768, true, 1),
                 matvec_q8_pair_swiglu(1536, 768, XFormat::I16_2, true, true, 1));
    check_golden("pair_fused/wrow", kg_pair_fused(1536, 768, true),
                 matvec_q8_pair_fused(1536, 768, XFormat::I16_2, true));
    check_golden("add/wrow", kg_add(1536, 768, true),
                 matvec_q8_add(1536, 768, XFormat::I16_2, XFormat::I16_1,
                               XFormat::I16_1, true));
    check_golden("add_pair/bias", kg_add_pair(1536, 768, false, true),
                 matvec_q8_add_pair(1536, 768, XFormat::I16_2, XFormat::I16_2,
                                    XFormat::I16_2, true, false, true));
    check_golden("add_pair/xrow", kg_add_pair(1536, 768, false, false, "xr"),
                 matvec_q8_add_pair(1536, 768, XFormat::I16_2, XFormat::I16_2,
                                    XFormat::I16_2, true, false, false, "xr"));
    check_golden("single_row/wrow", kg_single_row(1536, 768, XFormat::I24_1, true),
                 matvec_q8(1536, 768, XFormat::I16_2, XFormat::I24_1, true));

    check_golden("add_xrow", kg_add_xrow(1536, 768, false),
                 matvec_q8_add_xrow(1536, 768, XFormat::I16_2, XFormat::I16_2,
                                    XFormat::I16_2, false));
    check_golden("add_xrow/wrow", kg_add_xrow(1536, 768, true),
                 matvec_q8_add_xrow(1536, 768, XFormat::I16_2, XFormat::I16_2,
                                    XFormat::I16_2, true));

    // The i16 codec: q16 pairs a texel, one row, the projection store.
    for (const Shape& sh : shapes) {
        check_golden("i16_row/i24", kg_i16_row(sh.rows, sh.cols, XFormat::I16_2, XFormat::I24_1),
                     matvec_i16(sh.rows, sh.cols, XFormat::I16_2, XFormat::I24_1));
        check_golden("i16_row/f32", kg_i16_row(sh.rows, sh.cols, XFormat::I16_2, XFormat::F32),
                     matvec_i16(sh.rows, sh.cols, XFormat::I16_2, XFormat::F32));
        check_golden("i16_add", kg_i16_add(sh.rows, sh.cols, XFormat::I16_2,
                                           XFormat::I16_1, XFormat::I16_1),
                     matvec_i16_add(sh.rows, sh.cols, XFormat::I16_2, XFormat::I16_1,
                                    XFormat::I16_1));
    }

    // The t3 codec: 2-bit ternary weights, one row, the projection store.  The
    // tiled fetch and the row-scale plane are text axes and have their own
    // goldens.
    for (const Shape& sh : shapes) {
        check_golden("t3_row", kg_t3_row(sh.rows, sh.cols, XFormat::I16_2, XFormat::I24_1,
                                         false, sh.rows, 1),
                     matvec_t3(sh.rows, sh.cols, XFormat::I16_2, XFormat::I24_1,
                               false, sh.rows, 1));
        check_golden("t3_add", kg_t3_add(sh.rows, sh.cols, XFormat::I16_2, XFormat::I16_1,
                                         XFormat::I16_1, false, sh.rows, 1),
                     matvec_t3_add(sh.rows, sh.cols, XFormat::I16_2, XFormat::I16_1,
                                   XFormat::I16_1, false, sh.rows, 1));
    }
    check_golden("t3_row/wrow", kg_t3_row(1536, 768, XFormat::I16_2, XFormat::I24_1,
                                          true, 1536, 1),
                 matvec_t3(1536, 768, XFormat::I16_2, XFormat::I24_1, true, 1536, 1));
    check_golden("t3_row/tiled", kg_t3_row(1536, 768, XFormat::I16_2, XFormat::I24_1,
                                           false, 768, 2),
                 matvec_t3(1536, 768, XFormat::I16_2, XFormat::I24_1, false, 768, 2));
    check_golden("t3_add/tiled", kg_t3_add(1536, 768, XFormat::I16_2, XFormat::I16_1,
                                           XFormat::I16_1, false, 768, 2),
                 matvec_t3_add(1536, 768, XFormat::I16_2, XFormat::I16_1,
                               XFormat::I16_1, false, 768, 2));

    // The q4 codec: packed nibbles.  Both nibble decode spellings (the float
    // byte path and the ES3 bitwise split) and both activation forms have a
    // golden against the shipped builder.
    for (const Shape& sh : shapes) {
        g_q4_shift = false;
        check_golden("q4_row/inline", kg_q4_row(sh.rows, sh.cols, XFormat::I16_2,
                                                XFormat::I24_1, true, false),
                     matvec_i4(sh.rows, sh.cols, XFormat::I16_2, XFormat::I24_1, true));
        check_golden("q4_row/generic", kg_q4_row(sh.rows, sh.cols, XFormat::I16_2,
                                                 XFormat::I24_1, false, false),
                     matvec_i4(sh.rows, sh.cols, XFormat::I16_2, XFormat::I24_1, false));
        check_golden("q4_add", kg_q4_add(sh.rows, sh.cols, XFormat::I16_2,
                                         XFormat::I16_2, XFormat::I16_2, false),
                     matvec_i4_add(sh.rows, sh.cols, XFormat::I16_2, XFormat::I16_2,
                                   XFormat::I16_2));
        g_q4_shift = true;
        check_golden("q4_row/shift", kg_q4_row(sh.rows, sh.cols, XFormat::I16_2,
                                               XFormat::I24_1, true, true),
                     matvec_i4(sh.rows, sh.cols, XFormat::I16_2, XFormat::I24_1, true));
        check_golden("q4_add/shift", kg_q4_add(sh.rows, sh.cols, XFormat::I16_2,
                                               XFormat::I16_2, XFormat::I16_2, true),
                     matvec_i4_add(sh.rows, sh.cols, XFormat::I16_2, XFormat::I16_2,
                                   XFormat::I16_2));
        g_q4_shift = false;
    }

    // The residual/store axis: a float32 store differs from the q16 add base,
    // so the store helper and the YST1Q/xs1 choice are text and get a golden.
    check_golden("i16_add/f32", kg_i16_add(1536, 768, XFormat::I16_2, XFormat::F32,
                                           XFormat::F32),
                 matvec_i16_add(1536, 768, XFormat::I16_2, XFormat::F32, XFormat::F32));
    check_golden("t3_add/f32", kg_t3_add(1536, 768, XFormat::I16_2, XFormat::F32,
                                         XFormat::F32, false, 1536, 1),
                 matvec_t3_add(1536, 768, XFormat::I16_2, XFormat::F32, XFormat::F32,
                               false, 1536, 1));
    check_golden("q4_add/f32", kg_q4_add(1536, 768, XFormat::I16_2, XFormat::F32,
                                         XFormat::F32, false),
                 matvec_i4_add(1536, 768, XFormat::I16_2, XFormat::F32, XFormat::F32));
    // kg_add_xrow's factory defaults res/out to I16_2; the caller sets the
    // formats it reads, exactly as gpu_select's wrapper does.
    {
        KMatvec s = kg_add_xrow(1536, 768, false);
        s.res = XFormat::F32;
        s.out = XFormat::F32;
        check_golden("add_xrow/f32/spec", s,
                     matvec_q8_add_xrow(1536, 768, XFormat::I16_2, XFormat::F32,
                                        XFormat::F32, false));
    }

    // The strip axis: every emitted family, K=2 and K=4.
    for (int K : {2, 4}) {
        check_strip("pair_logits", kg_pair_logits(1536, 768, false), "s0", 2, 192, K);
        check_strip("pair_swiglu", kg_pair_swiglu(1536, 768, false, 0), "s10", 4, 192, K);
        check_strip("pair_fused", kg_pair_fused(1536, 768, false), "s1", 2, 192, K);
        check_strip("add", kg_add(1536, 768, false), "s", 1, 192, K);
        check_strip("add_xrow", kg_add_xrow(1536, 768, false), "s", 1, 192, K);
        check_strip("add_pair", kg_add_pair(1536, 768, false, false), "s0", 2, 192, K);
        check_strip("single_row", kg_single_row(1536, 768, XFormat::I24_1, false), "s", 1, 192, K);
        check_strip("i16_row", kg_i16_row(1536, 768, XFormat::I16_2, XFormat::I24_1), "s", 1, 384, K);
        check_strip("i16_add", kg_i16_add(1536, 768, XFormat::I16_2, XFormat::I16_1,
                                          XFormat::I16_1), "s", 1, 384, K);
        check_strip("t3_row", kg_t3_row(1536, 768, XFormat::I16_2, XFormat::I24_1,
                                        false, 1536, 1), "s", 1, 96, K);
        check_strip("t3_add", kg_t3_add(1536, 768, XFormat::I16_2, XFormat::I16_1,
                                        XFormat::I16_1, false, 1536, 1), "s", 1, 96, K);
        check_strip("q4_row", kg_q4_row(1536, 768, XFormat::I16_2, XFormat::I24_1,
                                        true, false), "s", 1, 24, K);
        check_strip("q4_add", kg_q4_add(1536, 768, XFormat::I16_2, XFormat::I16_2,
                                        XFormat::I16_2, false), "s", 1, 24, K);
    }

    // A spec the emitter does not know is empty, not another kernel.
    {
        KMatvec s = kg_pair_logits(1536, 768, false);
        s.act = XFormat::I8_4;
        check_unsupported("pair_logits/act=i8", s);
    }
    {
        KMatvec s = kg_pair_logits(1535, 768, false);
        check_unsupported("pair_logits/odd rows", s);
    }
    {
        KMatvec s = kg_pair_logits(1536, 770, false);
        check_unsupported("pair_logits/cols%4", s);
    }
    {
        KMatvec s = kg_pair_logits(1536, 768, false);
        s.strip = 5;
        check_unsupported("pair_logits/strip does not divide", s);
    }
    {
        KMatvec s = kg_pair_swiglu(1536, 768, false, 0);
        s.inline_decode = false;
        check_unsupported("pair_swiglu/generic decode", s);
    }
    {
        KMatvec s = kg_add(1536, 768, false);
        s.res = XFormat::I16_2;
        check_unsupported("add/res=i16_2", s);
    }
    {
        KMatvec s = kg_add(1536, 768, false);
        s.xrow = "xr";
        check_unsupported("add/xrow", s);
    }
    {
        KMatvec s = kg_add_pair(1536, 768, false, false);
        s.res = XFormat::F32;
        check_unsupported("add_pair/res=f32", s);
    }
    // PairLogits and SingleRow's builders have no inline/generic choice; the
    // axis is ignored rather than refusing the spec.
    {
        KMatvec s = kg_pair_logits(1536, 768, false);
        s.inline_decode = false;
        check_golden("pair_logits/ignores inline axis", s,
                     matvec_q8_pair_logits(1536, 768, XFormat::I16_2, false));
    }
    {
        KMatvec s = kg_single_row(1536, 768, XFormat::I24_1, false);
        s.inline_decode = false;
        check_golden("single_row/ignores inline axis", s,
                     matvec_q8(1536, 768, XFormat::I16_2, XFormat::I24_1, false));
    }
    {
        KMatvec s = kg_add(1536, 768, false);
        s.inline_decode = false;
        check_unsupported("add/generic decode", s);
    }
    {
        KMatvec s = kg_add_pair(1536, 768, false, false);
        s.inline_decode = false;
        check_unsupported("add_pair/generic decode", s);
    }
    {
        KMatvec s = kg_add_xrow(1536, 768, false);
        s.res = XFormat::I8_4;
        check_unsupported("add_xrow/res=i8", s);
    }
    {
        KMatvec s = kg_single_row(1536, 768, XFormat::I8_4, false);
        check_unsupported("single_row/proj=i8", s);
    }
    {
        KMatvec s = kg_i16_row(1536, 768, XFormat::I16_2, XFormat::I16_1);
        check_unsupported("i16_row/out=i16_1", s);
    }
    {
        KMatvec s = kg_i16_add(1536, 768, XFormat::I16_2, XFormat::I8_4, XFormat::I8_4);
        check_unsupported("i16_add/res=i8", s);
    }
    {
        KMatvec s = kg_t3_row(1536, 768, XFormat::I16_2, XFormat::I24_1, false, 1536, 1);
        s.pack = KOutPack::Q16Pair;
        check_unsupported("t3_row/pair pack", s);
    }
    {
        KMatvec s = kg_t3_add(1536, 768, XFormat::I16_2, XFormat::I16_1, XFormat::I16_1,
                              false, 1536, 1);
        s.strip = 7;
        check_unsupported("t3_add/strip does not divide", s);
    }
    {
        KMatvec s = kg_q4_row(1536, 768, XFormat::I16_2, XFormat::I24_1, true, false);
        s.pack = KOutPack::Q16Pair;
        check_unsupported("q4_row/pair pack", s);
    }
    {
        KMatvec s = kg_q4_add(1536, 768, XFormat::I16_2, XFormat::I16_2, XFormat::I16_2, false);
        s.res = XFormat::I8_4;
        check_unsupported("q4_add/res=i8", s);
    }

    printf("%s\n", checks::g_fail ? "kernel_gen: FAILED" : "kernel_gen: ok");
    return checks::g_fail ? 1 : 0;
}
