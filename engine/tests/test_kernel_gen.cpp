// Does the generator reproduce the shipped kernel, byte for byte?
//
// kernel_gen owns a matvec body once and takes its axes as values.  The only
// thing that makes that safe next to the shipped kernels is this: with the
// shipped axes (I16_2 activations, two rows a fragment, no strip, no row
// scale) the emitted text must equal matvec_q8_pair_logits() exactly.  A
// refactor that changes a byte is a numerics change here, and the shader
// digests would not be able to tell the two apart.
#include "checks.h"

#include "kernel_gen.h"
#include "shaders.h"

#include <cstdio>
#include <string>

using std::string;

// shaders_q4.cpp asks the GPU; this test builds no q4 kernel.
bool gpu_q4_shift() { return false; }

int main() {
    struct Shape { int rows, cols; };
    const Shape shapes[] = {{1536, 768}, {2432, 768}, {768, 2432}, {6400, 768}, {256, 128}};

    int failures = 0;
    for (const Shape& sh : shapes) {
        KMatvec s;
        s.rows = sh.rows;
        s.cols = sh.cols;
        s.act = XFormat::I16_2;
        const string gen = kg_matvec_pair(s);
        const string shipped = matvec_q8_pair_logits(sh.rows, sh.cols, XFormat::I16_2, false);
        if (gen.empty()) {
            printf("FAIL  %dx%d: the generator emitted nothing\n", sh.rows, sh.cols);
            ++failures;
            continue;
        }
        if (gen != shipped) {
            size_t at = 0;
            while (at < gen.size() && at < shipped.size() && gen[at] == shipped[at]) ++at;
            printf("FAIL  %dx%d: text differs at byte %zu\n  gen:     %.60s\n  shipped: %.60s\n",
                   sh.rows, sh.cols, at, gen.c_str() + at, shipped.c_str() + at);
            ++failures;
        } else {
            printf("ok    %dx%d: %zu bytes identical (budget %d)\n", sh.rows, sh.cols,
                   gen.size(), kg_matvec_budget(s));
        }
    }

    // A new axis must be an axis: strip 4 keeps the same pairs and the same
    // decode, and only the loop changes.
    KMatvec s;
    s.rows = 1536;
    s.cols = 768;
    s.strip = 4;
    const string k4 = kg_matvec_pair(s);
    if (k4.find("for(int q=0;q<48;q++)") == string::npos) {
        printf("FAIL  strip 4: the loop bound is not cols/4/4\n");
        ++failures;
    } else if (k4.find("float a3=0.0,b3=0.0;") == string::npos) {
        printf("FAIL  strip 4: the fourth accumulator chain is missing\n");
        ++failures;
    } else {
        printf("ok    strip 4: %d columns merged, budget %d\n", 4, kg_matvec_budget(s));
    }

    if (!kg_matvec_pair(KMatvec{1536, 768, XFormat::I8_4, 1, false}).empty()) {
        printf("FAIL  an unsupported codec must emit nothing, not something else\n");
        ++failures;
    }

    printf("%s\n", failures ? "kernel_gen: FAILED" : "kernel_gen: ok");
    return failures ? 1 : 0;
}
