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

// SHA-256 over the generated GLSL.  The strip text is not in the 204-program
// --dump-shaders table (that path calls the shipped builders, not mv_gen), so
// these digests are the gate for the generator's K=2/K=4 output.  Values were
// produced by running this test once on 2026-12-01 and pasting the printed
// "SHA <family> K=<K> <hex>" lines; the specs below are fixed (no env is read).
// A byte change to a strip body must move this digest and fail the test.
static const uint32_t kShaK[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};

static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }


struct StripSha { const char* name; int k; const char* hex; };
// Filled by the test's own output; see the comment above sha256_hex().
static const StripSha kStripSha[] = {
    {"pair_logits", 2, "b9e247eed5835136e8cbd7602f217da4c957e986e5b1fdcc61bda2c3f3cdf08c"},
    {"pair_swiglu", 2, "243e173e593bfdb504d8276a9b7297c9301b98c4ed6593a51900fbafe1afaa29"},
    {"pair_fused", 2, "e803d9b41a985382eea5765468aefe9d1285d8d97631d77b79587b8af663bc4d"},
    {"add", 2, "f4a15d30ade84c9c9c0909edbb43c01b9b17625c133960433ef2c08d29668744"},
    {"add_xrow", 2, "c4f4c0d738d883d74eefb224978e49ce013cd747ff268d43b27efaf36cafbba8"},
    {"add_pair", 2, "1f34c84b1fb761e7ca3fb99e55432a50c70257764dc592f61e74dd2306051b3a"},
    {"single_row", 2, "f5b607924800e933d16fd6586615c0f2af1e5ee0e179311f2598d71dc2566bee"},
    {"i16_row", 2, "a2363100530d6fc40d843737ce6d3edceb939d22767f8a08c8b7406ae17e1422"},
    {"i16_add", 2, "c158a857d8aac09e6004d13f49c14eacb280fc5041418f105060be25cdc74560"},
    {"t3_row", 2, "d35149688ddab25c72def4c1dd254045093fff6ce5000a3a21968ab8b9138bf4"},
    {"t3_add", 2, "9f3746455dc76adc76d9ac2a7654a17598daa840b0d9abf735e30d3baf710ab8"},
    {"q4_row", 2, "2fa0060215824688beee6e36e53feacd129ab3e11f025ddbab76bc28c1e5be04"},
    {"q4_add", 2, "10eca1c4f82b98ea7b401398d380d0d108672df6af5bb10aa3167154040ef833"},
    {"pair_logits", 4, "b454975216406f31c59fc779d04049eeba8dbd76428ef7f940a74bbaee565a9a"},
    {"pair_swiglu", 4, "bc8812dd9875693b6fb811a42884d8c7b7c806ffe32033ae839649b0af8269f8"},
    {"pair_fused", 4, "049e1efcec070cfc3ca5ffebcc07309683246c2ff47fed72fd489c98028d8832"},
    {"add", 4, "c379ce747acf24ff3644b6b09d7954f21f3116a8504d84b7f5f2f805879e7ecb"},
    {"add_xrow", 4, "1f8ce7ce33b1b48c13b1aeac69b48c00ebac4e842b71910390f51a6a16c08153"},
    {"add_pair", 4, "2f8ffe8c51822529275c631cfa24865046c6e8909a899a64624364b199ca07a6"},
    {"single_row", 4, "2f7f9718ea11d195d7105bc741b1814628f3eb62f252f7c72728ff25fd083267"},
    {"i16_row", 4, "c8f943af572909de002d167e2e89c2b5ddd42bd6f5b93ceac8df780b4b8defa1"},
    {"i16_add", 4, "9fcea44fc53b2de2debc368c3b69009db7e508cc541e25fc222e3be60e2f9d8b"},
    {"t3_row", 4, "42a06ea4276dc8dabe5109727a485456596b1f9a0a46a4c743e7b34f20e97d86"},
    {"t3_add", 4, "a2f2b606195f8e08ebede419b24a63b280502a0fbe6c928836a5953c20cca4ff"},
    {"q4_row", 4, "f0c8b6ad5ab16e840e7104c2e4104dc0748c541cdfe63bce22d095ce9fc2e30c"},
    {"q4_add", 4, "e8f0ef6cba774840373bf4e5e68fb2ff57d4a3b9e3e9fbacc239a28b0ce98d57"},
};

static const char* strip_sha_want(const char* name, int k) {
    for (const StripSha& e : kStripSha)
        if (e.k == k && string(e.name) == name) return e.hex;
    return nullptr;
}

static string sha256_hex(const string& s) {
    uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                     0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    string m = s;
    const uint64_t bits = (uint64_t)s.size() * 8;
    m += (char)0x80;
    while (m.size() % 64 != 56) m += (char)0;
    for (int i = 7; i >= 0; --i) m += (char)((bits >> (i * 8)) & 0xff);
    for (size_t off = 0; off < m.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t)(unsigned char)m[off + i * 4] << 24) |
                   ((uint32_t)(unsigned char)m[off + i * 4 + 1] << 16) |
                   ((uint32_t)(unsigned char)m[off + i * 4 + 2] << 8) |
                   (uint32_t)(unsigned char)m[off + i * 4 + 3];
        for (int i = 16; i < 64; ++i) {
            uint32_t a = w[i - 15], b = w[i - 2];
            uint32_t s0 = rotr(a, 7) ^ rotr(a, 18) ^ (a >> 3);
            uint32_t s1 = rotr(b, 17) ^ rotr(b, 19) ^ (b >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = hh + S1 + ch + kShaK[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    char out[65];
    for (int i = 0; i < 8; ++i) snprintf(out + i * 8, 9, "%08x", h[i]);
    return string(out, 64);
}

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

void check_gen_sha(const char* name, const string& text, const char* want) {
    const string h = sha256_hex(text);
    if (!want || !*want) {
        printf("GENSHA %s %s\n", name, h.c_str());
        fflush(stdout);
        checks::fail(__FILE__, __LINE__, string(name) + ": no generic sha pinned");
        return;
    }
    if (h != want) checks::fail(__FILE__, __LINE__, string(name) + ": sha " + h + " != " + want);
}

void check_strip(const char* name, KMatvec s, const char* acc0, int nacc, int steps, int K) {
    s.strip = K;
    const string text = kg_matvec(s);
    if (text.empty()) {
        checks::fail(__FILE__, __LINE__, string(name) + ": strip emitted nothing");
        return;
    }
    const string hash = sha256_hex(text);
    const char* want_hash = strip_sha_want(name, K);
    if (!want_hash) {
        printf("SHA %s K=%d %s\n", name, K, hash.c_str());
        fflush(stdout);
        checks::fail(__FILE__, __LINE__, string(name) + ": no strip sha256 pinned");
        return;
    }
    if (hash != want_hash) {
        checks::fail(__FILE__, __LINE__, string(name) + " K=" + to_string(K) +
                     ": strip sha256 " + hash + " != " + want_hash);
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

static void matrix_one(const char* name, const string& gen, const string& ship,
                        XFormat act, XFormat res, XFormat out, int inl) {
    size_t i = 0;
    while (i < gen.size() && i < ship.size() && gen[i] == ship[i]) ++i;
    const bool same = gen == ship;
    printf("MATRIX %-24s act=%-5s res=%-5s out=%-5s inl=%d same=%d size=%zu/%zu",
           name, x_format_name(act), x_format_name(res), x_format_name(out), inl,
           same ? 1 : 0, gen.size(), ship.size());
    if (!same) {
        printf(" first=%zu gen='%.24s' ship='%.24s'", i,
               gen.empty() ? "<empty>" : gen.c_str() + i,
               ship.empty() ? "<empty>" : ship.c_str() + i);
    }
    printf("\n");
}

static void shader_matrix() {
    const int R = 1536, C = 768;
    const XFormat acts[] = {XFormat::I16_2, XFormat::I8_4, XFormat::I16_1,
                            XFormat::F32, XFormat::BF16};
    const XFormat ios[] = {XFormat::I16_2, XFormat::F32, XFormat::BF16};
    for (XFormat a : acts) {
        KMatvec s = kg_pair_logits(R, C, false); s.act = a;
        matrix_one("PairLogits", kg_matvec(s), matvec_q8_pair_logits(R, C, a), a, a, a, 0);
    }
    for (XFormat a : acts) for (int inl = 0; inl < 2; ++inl) {
        KMatvec s = kg_pair_swiglu(R, C, false, 0); s.act = a; s.inline_decode = inl;
        matrix_one("PairSwiglu", kg_matvec(s),
                   matvec_q8_pair_swiglu(R, C, a, inl), a, a, a, inl);
    }
    {
        KMatvec s = kg_pair_swiglu(R, C, false, 1);
        matrix_one("PairSwiglu/hs1", kg_matvec(s),
                   matvec_q8_pair_swiglu(R, C, XFormat::I16_2, true, false, 1),
                   XFormat::I16_2, XFormat::I16_2, XFormat::I16_2, 1);
    }
    for (XFormat a : acts) {
        KMatvec s = kg_pair_fused(R, C, false); s.act = a;
        matrix_one("PairFused", kg_matvec(s), matvec_q8_pair_fused(R, C, a), a, a, a, 0);
    }
    for (XFormat a : acts) for (XFormat r : ios) for (XFormat o : ios) for (int inl = 0; inl < 2; ++inl) {
        KMatvec s = kg_add_pair(R, C, false, false);
        s.act = a; s.res = r; s.out = o; s.inline_decode = inl;
        matrix_one("AddPair", kg_matvec(s),
                   matvec_q8_add_pair(R, C, a, r, o, inl, false, false), a, r, o, inl);
    }
    {
        KMatvec s = kg_add_pair(R, C, false, true);
        matrix_one("AddPair/bias", kg_matvec(s),
                   matvec_q8_add_pair(R, C, XFormat::I16_2, XFormat::I16_2,
                                      XFormat::I16_2, true, false, true),
                   XFormat::I16_2, XFormat::I16_2, XFormat::I16_2, 1);
    }
    {
        KMatvec s = kg_add_pair(R, C, false, false, "xr");
        matrix_one("AddPair/xrow", kg_matvec(s),
                   matvec_q8_add_pair(R, C, XFormat::I16_2, XFormat::I16_2,
                                      XFormat::I16_2, true, false, false, "xr"),
                   XFormat::I16_2, XFormat::I16_2, XFormat::I16_2, 1);
    }
}

int main() {
    // The q4 builders read four pricing probes from the environment themselves;
    // the emitter only knows the shipped decode, so this golden runs unset.
    for (const char* e : {"Q4_NOMIN", "Q4_HFAST", "Q4_NOUNPACK", "Q4_BFAST", "Q4_MV4"})
        unsetenv(e);
    shader_matrix();

    struct Shape { int rows, cols; };
    const Shape shapes[] = {{1536, 768}, {2432, 768}, {768, 2432}, {6400, 768}, {256, 128}};

    // The four q8 families, K=1: byte for byte the shipped builder.
    for (const Shape& sh : shapes) {
        check_golden("pair_logits", kg_pair_logits(sh.rows, sh.cols, false),
                     matvec_q8_pair_logits(sh.rows, sh.cols, XFormat::I16_2, false));
        check_golden("pair_swiglu", kg_pair_swiglu(sh.rows, sh.cols, false, 0),
                     matvec_q8_pair_swiglu(sh.rows, sh.cols, XFormat::I16_2, true, false, 0));
        {
            KMatvec g = kg_pair_swiglu(sh.rows, sh.cols, false, 0);
            g.inline_decode = false;
            check_golden("pair_swiglu/generic", g,
                         matvec_q8_pair_swiglu(sh.rows, sh.cols, XFormat::I16_2, false, false, 0));
        }
        check_golden("pair_fused", kg_pair_fused(sh.rows, sh.cols, false),
                     matvec_q8_pair_fused(sh.rows, sh.cols, XFormat::I16_2, false));
        check_golden("add", kg_add(sh.rows, sh.cols, false),
                     matvec_q8_add(sh.rows, sh.cols, XFormat::I16_2, XFormat::I16_1,
                                   XFormat::I16_1, false));
        check_golden("add_pair", kg_add_pair(sh.rows, sh.cols, false, false),
                     matvec_q8_add_pair(sh.rows, sh.cols, XFormat::I16_2, XFormat::I16_2,
                                        XFormat::I16_2, true, false, false));
        {
            KMatvec g = kg_add_pair(sh.rows, sh.cols, false, false);
            g.inline_decode = false;
            check_golden("add_pair/generic", g,
                         matvec_q8_add_pair(sh.rows, sh.cols, XFormat::I16_2, XFormat::I16_2,
                                            XFormat::I16_2, false, false, false));
        }
        {
            KMatvec g = kg_pair_swiglu(2432, 768, false, 0);
            g.inline_decode = false;
            g.strip = 1;
            check_gen_sha("pair_swiglu/gen/2432x768", kg_matvec(g), "97df100cf1d51b499768dedfcd3dc71b7c79fe91e0b1e68d69dfad12ce70325a");
        }
        {
            KMatvec g = kg_add_pair(768, 768, false, false);
            g.inline_decode = false;
            g.strip = 1;
            check_gen_sha("add_pair/gen/768x768", kg_matvec(g), "f024035b29aecf794c3eb3b0c70f43813b3c4d4bbd1660ab230129e300fd4e38");
        }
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
        KMatvec s = kg_add(1536, 768, false);
        s.res = XFormat::I16_2;
        check_unsupported("add/res=i16_2", s);
    }
    {
        KMatvec s = kg_add(1536, 768, false);
        s.xrow = "xr";
        check_unsupported("add/xrow", s);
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
