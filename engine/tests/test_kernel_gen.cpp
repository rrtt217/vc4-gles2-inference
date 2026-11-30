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
#include <string>

using std::string;
using std::to_string;

// shaders_q4.cpp asks the GPU; this test builds no q4 kernel.
bool gpu_q4_shift() { return false; }

namespace {

int count_sub(const string& s, const string& needle) {
    int n = 0;
    for (size_t at = s.find(needle); at != string::npos; at = s.find(needle, at + needle.size()))
        ++n;
    return n;
}

// The index of the closing brace of the generated column loop.
size_t loop_end(const string& s) {
    const size_t at = s.find("for(int q=0;q<");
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

void check_strip(const char* name, KMatvec s, const char* acc0, int nacc, int K) {
    s.strip = K;
    const string text = kg_matvec(s);
    if (text.empty()) {
        checks::fail(__FILE__, __LINE__, string(name) + ": strip emitted nothing");
        return;
    }
    const string bound = "for(int q=0;q<" + to_string(s.cols / 4 / K) + ";q++)";
    if (text.find(bound) == string::npos)
        checks::fail(__FILE__, __LINE__, string(name) + ": loop bound is not cols/4/K");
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
    struct Shape { int rows, cols; };
    const Shape shapes[] = {{1536, 768}, {2432, 768}, {768, 2432}, {6400, 768}, {256, 128}};

    // The four q8 families, K=1: byte for byte the shipped builder.
    for (const Shape& sh : shapes) {
        check_golden("pair_logits", kg_pair_logits(sh.rows, sh.cols, false),
                     matvec_q8_pair_logits(sh.rows, sh.cols, XFormat::I16_2, false));
        check_golden("pair_swiglu", kg_pair_swiglu(sh.rows, sh.cols, false, 0),
                     matvec_q8_pair_swiglu(sh.rows, sh.cols, XFormat::I16_2, true, false, 0));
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

    // The strip axis: the same four families, K=2 and K=4.
    for (int K : {2, 4}) {
        check_strip("pair_logits", kg_pair_logits(1536, 768, false), "s0", 2, K);
        check_strip("pair_swiglu", kg_pair_swiglu(1536, 768, false, 0), "s10", 4, K);
        check_strip("add", kg_add(1536, 768, false), "s", 1, K);
        check_strip("add_pair", kg_add_pair(1536, 768, false, false), "s0", 2, K);
        check_strip("single_row", kg_single_row(1536, 768, XFormat::I24_1, false), "s", 1, K);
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
    {
        KMatvec s = kg_single_row(1536, 768, XFormat::I8_4, false);
        check_unsupported("single_row/proj=i8", s);
    }

    printf("%s\n", checks::g_fail ? "kernel_gen: FAILED" : "kernel_gen: ok");
    return checks::g_fail ? 1 : 0;
}
