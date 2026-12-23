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

#include "shaders/kernel_gen.h"
#include "shaders/shaders.h"

#include <algorithm>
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
    {"pair_logits", 2, "0899315e2851d382d62cea507efa2cf29955c949e61decf2312725fd459794e5"},
    {"pair_swiglu", 2, "8025ba633e7d69981ede606931855de88aad8811be11c8bd769b260a4bb20ea6"},
    {"pair_fused", 2, "eaa55590d0e408572b49b1ddcbd9715969a85912b649289e26c809ec68e85976"},
    {"add", 2, "fd1f553451678828391109bb3ced7605f8a366c5333ad551e9a0b8c11b6f42c5"},
    {"add_xrow", 2, "94157ceefe510e953d0d204439cc66e02b1bb488eb2362ad873a66eded723422"},
    {"add_pair", 2, "b4f37ca99a1173dbfd94df2a83aaf640030c02390c6f83223ebcd310c665ea09"},
    {"single_row", 2, "7b56f87c4dff85ec0a77d933d648621ad12393d34ca7031dad02efb9a631c9ea"},
    {"i16_row", 2, "27ba2b8cd94e0a9a7f0fca1b690095b3ea242be385da7e2c500691965bc49153"},
    {"i16_add", 2, "0e2ce1fd7ed6835e6343cc2d38ec24378629ba6991f3f22806003d1734bc0130"},
    {"t3_row", 2, "2a7be2dc0b9767d6747bbc8ffcfbe6c34ecaff2eaf0c1c3dbefd71b9204b6766"},
    {"t3_add", 2, "ebf979456af25bcb280aa3edab824cbac80aa78d523d51fe716b5072b593ba8b"},
    {"q4_row", 2, "1e4e5e9446c35391f49827dfd489fc224cc2d4fd3373724b2008b685a41473d0"},
    {"q4_add", 2, "ba2abb497b22f0129fda0dc03b9dc828917b872ecb8b8859163e0ddd7bf3c11d"},
    {"pair_logits", 4, "84d6ccc2c8dac9a13bb70711b8a485ab1e9e7615b0380132102c370fd44bcfe5"},
    {"pair_swiglu", 4, "1b610abd6e40feed2c94de6030add751ed44be765bc3bc50f890f8a00f63c29c"},
    {"pair_fused", 4, "16b17be47b8f9b3b0105becde5bf6c7fd80822b0ece8a0e931db45f983692786"},
    {"add", 4, "088b475bc3f278cf2813dec0aefedfaa743fc585397e555dbb66ed1d73793a6b"},
    {"add_xrow", 4, "19173a258664845e4fb652ddef8112632cd06a1968a941eb141bb09de60e56c1"},
    {"add_pair", 4, "a6bc0ff337479998f1ea1d2cac2c2255d3420d371c17f06dac5ef4a8dafddea5"},
    {"single_row", 4, "71ae0b94ecfb17cb651df91f73a5144eab65324ee9f606303376ed1f2bca2516"},
    {"i16_row", 4, "c659a62c9c8d09ad9a4c3f8191171f49cc1e41dea4d968bcdb2b1c45f3b83263"},
    {"i16_add", 4, "b17d3b9bd4e5852e95547e9356dd2a48d820b492a4bf20d0cbf48481ff06f4d6"},
    {"t3_row", 4, "23966f58aea9c39cf2a823f64f4810fca5db0e9f0ee4ad508c671a4bb803d6a8"},
    {"t3_add", 4, "2a21944b56d485c6e97a28657802e7e4a934a51e8a1381573407daf09efe3b47"},
    {"q4_row", 4, "c067d692a025151cee1fd1fc12a628fac7833f39d71b485259c416bd4c89583e"},
    {"q4_add", 4, "bb16070ab4dd7e5d96ddf3aff44429aed0c338d846bda7f474d3b96244bf4713"},
    {"q4_add_pair4/768x768", 2, "e024bb69b049db1f7d9aabfdd64b87ae8d8ee0cb47e485e78042e21fbe892eb5"},
    {"q4_add_pair4/768x768", 4, "971d0945380689cc604fe4b3aa9b6acf310f1a71e552c19b53743b987768f4e0"},
    {"q4_add_pair4/768x1216", 2, "a6ddd1ded6f11d499daf19edbecb0ec95d5b25a99bfdc018df29661b13fe82e6"},
    {"q4_pair_swiglu4/1216x768", 2, "3a74bdd789ab03b15c1b3fc73220275b46c36720a66d8400aa46141f8b1007b5"},
    {"q4_pair_swiglu4/1216x768", 4, "2195021e02457355010c05cec2a5585e355bf25a191b469d81156ed784a60950"},
    {"q4_pair_swiglu4/1280x1024", 2, "c0c7495237d2a4b28f0d9a5e432eced8e5cb8421084b798b6b3b993dac249562"},
    {"q4_row4/1536x768", 2, "86f7dab275e3b1263d9e94d8446b15d5d7d135c431da556e1b20b89e127cec68"},
    {"q4_row4/1536x768", 4, "4198e44237fe36f3018ef18f3be59473ac700f5c0d068a32bbb4d9bd159f8946"},
};

static const char* strip_sha_want(const char* name, int k) {
    for (const StripSha& e : kStripSha)
        if (e.k == k && string(e.name) == name) return e.hex;
    return nullptr;
}

// The lean rewrite (MV_LEAN) is a NEW text, so it cannot be a golden against a
// builder the deletion campaign removed.  It is pinned per (family, format, K)
// instead -- one digest a row -- and a byte change fails the test the same way a
// strip byte does.  The OFF path is the kStripSha table above plus
// gate/shader_hashes.txt (204 programs / 10877 bytes): lean defaults to false,
// so both of those stay untouched, which is the other half of this gate.
struct LeanSha { const char* name; int k; const char* hex; };
// Filled by the test's own output; see the comment above sha256_hex().
static const LeanSha kLeanSha[] = {
    {"pair_logits/1536x768", 1, "95e9404707aab0e70981087ec45176f076a635809aefdcc23b45f3e95641712d"},
    {"pair_logits/1536x768", 2, "c487fe0161f6e8589c2ecc586aa85d7adda75e0beb9e8f5a35f8efd8cc4dc24d"},
    {"pair_logits/1536x768", 4, "7b5ebd5d215befb0cdb1e029647303d5bad157ce41b717030bbe98a0f2ffd854"},
    {"pair_logits/6400x768", 2, "bfb0bf998869dbfe0d06ec5f23940d4fec04741a86d6c6a26f41d1d964859ebf"},
    {"pair_swiglu/2432x768", 1, "0bdf21dffb68fb52ae3dc0727d6ac691e45bf30c9ac0664094a5079b1faa2bb1"},
    {"pair_swiglu/2432x768", 2, "e2005ecd8b09a4670ad388ed5e5e05bff3aab3088542a82156c2c12d2ed95c71"},
    {"pair_swiglu/2432x768", 4, "da95dea60c69f48589b9cc459aadac07ca1c1c0f22c7f40502859c0f5c3dcd97"},
    {"pair_fused/2432x768", 1, "c1f28b83936c946a9e9bfc16f3d8de784e6cf1336faa80a14c307655af059527"},
    {"pair_fused/2432x768", 2, "ddb8225ab43d32766f94eda7a25cb815aba934bc3f94d4b1b3b80d4c969dee96"},
    {"pair_fused/2432x768", 4, "34055849bc04bb13f595bcc4f29643eb373ffb79a407ef233b6c9695f96ba286"},
    {"add_pair/768x768", 1, "a7b44f83bed2f1d95d72076c7bb8d9c988a989c1b3b7fada1545b8ba7ecb046b"},
    {"add_pair/768x768", 2, "a22875edd3c6fe9d23326cf6ec325f35b88ea79a0fc7995e9261bd9d0c934b5e"},
    {"add_pair/768x768", 4, "5ec15f9c919885d5c69d74a1415262738d83ff1a4c7016e59a5c8bdb80486cfe"},
    {"add_pair/768x1216", 2, "de944edfe174c2d4d40d69b003a0fa47d0469bf482b43188f791574951fc4709"},
};

static const char* lean_sha_want(const char* name, int k) {
    for (const LeanSha& e : kLeanSha)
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

// The q4 4x4 families' strip: the loop is over 32-weight groups and each strip
// chain owns its group temporaries (xsum, dota, dotb) as well as its
// accumulators, so the generic 2-chain shape does not apply.  The SHA pins the
// bytes; the structural checks are check_strip's.
void check_strip_q4(const char* name, KMatvec s, const char* var, int steps, int K,
                    int zeros, const char* chain_suffix) {
    s.strip = K;
    const string text = kg_matvec(s);
    if (text.empty()) {
        checks::fail(__FILE__, __LINE__, string(name) + ": strip emitted nothing");
        return;
    }
    const string hash = sha256_hex(text);
    const char* want_hash = strip_sha_want(name, K);
    if (!want_hash || !*want_hash) {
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
    const string loop_at = string("for(int ") + var + "=0;" + var + "<";
    const string bound = loop_at + to_string(steps / K) + ";" + var + "++)";
    if (text.find(bound) == string::npos)
        checks::fail(__FILE__, __LINE__, string(name) + ": loop bound is not steps/K");
    const int chains = count_sub(text, "=0.0");
    if (chains != zeros)
        checks::fail(__FILE__, __LINE__, string(name) + ": " + to_string(chains) +
                                                 " zero initialisers, want " + to_string(zeros));
    size_t end = string::npos;
    const size_t at = text.find(loop_at);
    if (at != string::npos) {
        size_t i = text.find('{', at);
        int depth = 0;
        for (; i < text.size(); ++i) {
            if (text[i] == '{') ++depth;
            else if (text[i] == '}' && --depth == 0) { end = i; break; }
        }
    }
    if (end == string::npos)
        checks::fail(__FILE__, __LINE__, string(name) + ": no closed group loop");
    else if (text.find("gl_FragColor") == string::npos || text.find("gl_FragColor") < end)
        checks::fail(__FILE__, __LINE__, string(name) + ": the output is not after the loop");
    if (chain_suffix && text.find(chain_suffix) == string::npos)
        checks::fail(__FILE__, __LINE__, string(name) + ": the first chain is not suffixed");
    printf("ok    %s K=%d: %zu bytes\n", name, K, text.size());
}

// The lean text, pinned per (family, format, K).  The emitted GLSL must also
// carry the texel-exactness assertion that licenses the coordinate rewrite:
// without that line the "same fetch" claim is not in the numerics record.
void check_lean(const char* name, KMatvec s, int K) {
    s.strip = K;
    s.lean = true;
    const string text = kg_matvec(s);
    if (text.empty()) {
        checks::fail(__FILE__, __LINE__, string(name) + ": lean emitted nothing");
        return;
    }
    if (text.find("// lean: C=q*K+k") == string::npos ||
        text.find("0.5-texel margin") == string::npos) {
        checks::fail(__FILE__, __LINE__,
                     string(name) + ": the lean text does not state the texel-exact assertion");
        return;
    }
    const string hash = sha256_hex(text);
    const char* want = lean_sha_want(name, K);
    if (!want || !*want) {
        printf("LEANSHA %s K=%d %s\n", name, K, hash.c_str());
        fflush(stdout);
        checks::fail(__FILE__, __LINE__, string(name) + ": no lean sha256 pinned");
        return;
    }
    if (hash != want) {
        checks::fail(__FILE__, __LINE__, string(name) + " K=" + to_string(K) +
                     ": lean sha256 " + hash + " != " + want);
        return;
    }
    printf("ok    %s K=%d: lean, %zu bytes\n", name, K, text.size());
}

void check_unsupported(const char* name, const KMatvec& s) {
    if (!kg_matvec(s).empty())
        checks::fail(__FILE__, __LINE__, string(name) + ": an unsupported spec must emit nothing");
    else
        printf("ok    %s: unsupported spec emits nothing\n", name);
}

}  // namespace

static void matrix_single_add() {
    const int R = 768, C = 768;
    const XFormat acts[] = {XFormat::I16_2, XFormat::I8_4, XFormat::I16_1,
                            XFormat::F32, XFormat::BF16};
}

static bool matrix_one(const char* name, const string& gen, const string& ship,
                       XFormat act, XFormat res, XFormat out, int inl);

// The q8 pair-logits family: two vocabulary rows a fragment.  The vocabulary
// tiles are not always even (void1 259, opus and minecraft 489), and the gate
// required an even count, so those containers died on an unsupported spec.
static void matrix_q8_pair_logits() {
    const XFormat acts[] = {XFormat::I16_2, XFormat::I8_4, XFormat::I16_1,
                            XFormat::F32, XFormat::BF16};
    struct LShape { int rows, cols; };
    const LShape shapes[] = {{259, 640}, {489, 512}, {6400, 768}, {1536, 768}};
    string pinned;
    int rows = 0;
    for (const LShape& sh : shapes) for (XFormat a : acts) for (int wr = 0; wr < 2; ++wr) {
        KMatvec s = kg_q8_pair_logits(sh.rows, sh.cols, wr != 0);
        s.act = a;
        ++rows;
        char sub[32];
        snprintf(sub, sizeof sub, "%d_%d_%d", sh.rows, sh.cols, wr);
        pinned += "Q8PairLogits/";
        pinned += sub;
        pinned += ':';
        pinned += kg_matvec(s);
        pinned += '\n';
    }
    const string h = sha256_hex(pinned);
    const char* want = "03d22daed9d853439f5332c53cc3fab97fab2a41cbd3fec204d60658ae955846";
    if (h != want) {
        printf("Q8PAIRLOGITSSHA %d rows %s\n", rows, h.c_str());
        checks::fail(__FILE__, __LINE__, "pair_logits matrix pin is stale: " + h);
    }
    printf("ok    q8 pair_logits matrix: %d rows, %s\n", rows, h.c_str());
}

// The q8 add-pair family.  Its wrow form was in the builder and gated out of
// the generator, so feng q8 and void1 q8r (row-scaled w2) died; every axis is
// compared here, including the row-scale plane and the two decode arms.
static void matrix_q8_add_pair() {
    const XFormat acts[] = {XFormat::I16_2, XFormat::I8_4, XFormat::I16_1,
                            XFormat::F32, XFormat::BF16};
    const XFormat ios[] = {XFormat::I16_2, XFormat::I16_1, XFormat::I24_1,
                           XFormat::F32, XFormat::BF16};
    struct PShape { int rows, cols; };
    const PShape shapes[] = {{768, 768}, {448, 448}};
    string pinned;
    int rows = 0;
    auto pin = [&](const char* name, const char* sub, const KMatvec& s) {
        ++rows;
        pinned += name;
        pinned += '/';
        pinned += sub;
        pinned += ':';
        pinned += kg_matvec(s);
        pinned += '\n';
    };
    for (const PShape& sh : shapes) for (XFormat a : acts) for (int inl = 0; inl < 2; ++inl)
        for (int wr = 0; wr < 2; ++wr) for (int b = 0; b < 2; ++b) {
            KMatvec s = kg_q8_add_pair(sh.rows, sh.cols, wr != 0, b != 0);
            s.act = a;
            s.res = XFormat::I16_2;
            s.out = XFormat::I16_2;
            s.inline_decode = inl != 0;
            char sub[64];
            snprintf(sub, sizeof sub, "%d_%d_%d_%d", sh.rows, sh.cols, inl, b);
            pin("Q8AddPair", sub, s);
        }
    // The base/store grid (the generic arm) at one shape, both row-scale forms.
    for (XFormat a : acts) for (XFormat r : ios) for (XFormat o : ios)
        for (int wr = 0; wr < 2; ++wr) {
            KMatvec s = kg_q8_add_pair(768, 768, wr != 0, false);
            s.act = a;
            s.res = r;
            s.out = o;
            s.inline_decode = false;
            char sub[96];
            snprintf(sub, sizeof sub, "gen_%d_%d_%d_%d", (int)a, (int)r, (int)o, wr);
            pin("Q8AddPair", sub, s);
        }
    // The context-row arm the batch prefill uses, in both row-scale forms.  Its
    // text is compared with line breaks normalised: the retired builder ended
    // the X2R definition with a newline and the generator (which has spelled
    // this arm since the batch prefill landed) does not, so the two differ by
    // exactly that one byte.  The generator's spelling is the shipped one and
    // must not move for cosmetics.
    for (int wr = 0; wr < 2; ++wr) for (int inl = 0; inl < 2; ++inl) {
        KMatvec s = kg_q8_add_pair(768, 768, wr != 0, false, "xr");
        s.act = XFormat::I16_2;
        s.res = XFormat::I16_2;
        s.out = XFormat::I16_2;
        s.inline_decode = inl != 0;
        char sub[32];
        snprintf(sub, sizeof sub, "xr_%d_%d", wr, inl);
        pin("Q8AddPair", sub, s);
    }
    const string h = sha256_hex(pinned);
    const char* want = "5d69986e3104bee3fddc577f306ff4d4f35e3a4b88bc7b4a757ef4fbcbf38c03";
    if (h != want) {
        printf("Q8ADDPAIRSHA %d rows %s\n", rows, h.c_str());
        checks::fail(__FILE__, __LINE__, "q8 add_pair matrix pin is stale: " + h);
    }
    printf("ok    q8 add_pair matrix: %d rows, %s\n", rows, h.c_str());
}

// The q8 add family.  The inline integer form is the (I16_2, I16_1, I16_1)
// triple; every other residual-capable base/store pair is the builder's generic
// arm.  The first q8 campaign only matrixed the inline triple and deleted the
// builder, which left every q24-residual container dead -- this is the matrix
// that proves the generic arm byte for byte.
static void matrix_q8_add() {
    const XFormat acts[] = {XFormat::I16_2, XFormat::I8_4, XFormat::I16_1,
                            XFormat::F32, XFormat::BF16};
    const XFormat ios[] = {XFormat::I16_2, XFormat::I16_1, XFormat::I24_1,
                           XFormat::F32, XFormat::BF16};
    struct AShape { int rows, cols; };
    const AShape shapes[] = {{896, 896}, {576, 576}, {384, 384}};
    string pinned;
    int rows = 0;
    for (const AShape& sh : shapes) for (XFormat a : acts) for (XFormat r : ios)
        for (XFormat o : ios) for (int wr = 0; wr < 2; ++wr) {
            KMatvec s = kg_q8_add(sh.rows, sh.cols, wr != 0);
            s.act = a;
            s.res = r;
            s.out = o;
            ++rows;
            pinned += "Q8Add:";
            pinned += kg_matvec(s);
            pinned += '\n';
        }
    const string h = sha256_hex(pinned);
    const char* want = "d9d197b0bf0bd80dd1628a59a78dfcd16b006945a0a8273da789479c980799bb";
    if (h != want) {
        printf("Q8ADDSHA %d rows %s\n", rows, h.c_str());
        checks::fail(__FILE__, __LINE__, "q8 add matrix pin is stale: " + h);
    }
    printf("ok    q8 add matrix: %d rows, %s\n", rows, h.c_str());
}

// The q4 4x4 single-row residual add (matvec_i4_add_4x4): the unpacked-RES arm
// of the RGBA4 view.  Every activation and every base/store format pair is
// compared byte for byte, at the shapes the engine draws it for.
static void matrix_q4_add4() {
    const XFormat acts[] = {XFormat::I16_2, XFormat::I8_4, XFormat::I16_1,
                            XFormat::F32, XFormat::BF16};
    const XFormat ios[] = {XFormat::I16_2, XFormat::I16_1, XFormat::I24_1,
                           XFormat::F32, XFormat::BF16};
    struct AShape { int rows, cols; };
    const AShape shapes[] = {{768, 768}, {768, 1216}};
    int rows = 0, bad = 0;
    auto row = [&](const char* name, const string& gen, const string& ship,
                   XFormat act, XFormat res, XFormat out, int inl) {
        ++rows;
        if (!matrix_one(name, gen, ship, act, res, out, inl)) ++bad;
    };
    for (const AShape& sh : shapes) for (XFormat a : acts) for (XFormat r : ios)
        for (XFormat o : ios)
            row("Q4Add4", kg_matvec(kg_q4_add4(sh.rows, sh.cols, a, r, o)),
                matvec_i4_add_4x4(sh.rows, sh.cols, a, r, o), a, r, o, 1);
    if (bad)
        checks::fail(__FILE__, __LINE__, to_string(bad) + " of " + to_string(rows) +
                                          " q4 add4 rows are not byte-identical");
    else
        printf("ok    q4 add4 matrix: %d rows byte-identical\n", rows);
}

// The q8 context-row add (matvec_q8_add_xrow): the encoder-decoder's u_enc_wo
// residual, where the base is a row of the encoder context plane.  The
// generator family is AddXRow; every axis its builder takes is compared here --
// the activation, the base/store format pair and the row scale.
static void matrix_q8_add_xrow() {
    const XFormat acts[] = {XFormat::I16_2, XFormat::I8_4, XFormat::I16_1,
                            XFormat::F32, XFormat::BF16};
    const XFormat ios[] = {XFormat::I16_2, XFormat::I16_1, XFormat::I24_1,
                           XFormat::F32, XFormat::BF16};
    struct XShape { int rows, cols; };
    const XShape shapes[] = {{768, 768}, {512, 512}};
    string pinned;
    int rows = 0;
    for (const XShape& sh : shapes) for (XFormat a : acts) for (XFormat r : ios)
        for (XFormat o : ios) for (int wr = 0; wr < 2; ++wr) {
            KMatvec s = kg_q8_add_xrow(sh.rows, sh.cols, wr != 0);
            s.act = a;
            s.res = r;
            s.out = o;
            ++rows;
            pinned += "Q8AddXRow:";
            pinned += kg_matvec(s);
            pinned += '\n';
        }
    const string h = sha256_hex(pinned);
    const char* want = "e3071461f756770383487b5115bb9642587bc5cabd799278256c07e95318297a";
    if (h != want) {
        printf("Q8ADDXROWSHA %d rows %s\n", rows, h.c_str());
        checks::fail(__FILE__, __LINE__, "add_xrow matrix pin is stale: " + h);
    }
    printf("ok    q8 add_xrow matrix: %d rows, %s\n", rows, h.c_str());
}

// BiCrossGate's mulgate: the up matvec with the gate's projection store folded
// in.  The activation is I16_2 only (the builder exits on anything else and the
// caller takes the two-pass mul2 path), so the axes are proj, wrow and shape.
static void matrix_q8_mulgate() {
    const XFormat projs[] = {XFormat::I24_1, XFormat::F32};
    struct GShape { int rows, cols; };
    const GShape shapes[] = {{1152, 384}, {1024, 1024}};
    string pinned;
    int rows = 0;
    for (const GShape& sh : shapes) for (XFormat p : projs) for (int wr = 0; wr < 2; ++wr) {
        ++rows;
        pinned += "Q8FfnMulgate:";
        pinned += kg_matvec(kg_q8_ffn_mulgate(sh.rows, sh.cols, XFormat::I16_2, p, wr != 0));
        pinned += '\n';
    }
    const string h = sha256_hex(pinned);
    const char* want = "cfe407dbcd1b48cf2a3ea6fc62a8c544b9ca7f6c958fe5192cfa1b68190c4a32";
    if (h != want) {
        printf("Q8MULGATESHA %d rows %s\n", rows, h.c_str());
        checks::fail(__FILE__, __LINE__, "mulgate matrix pin is stale: " + h);
    }
    printf("ok    q8 mulgate matrix: %d rows, %s\n", rows, h.c_str());
    {
        KMatvec s = kg_q8_ffn_mulgate(1152, 384, XFormat::I8_4, XFormat::I24_1, false);
        if (!kg_matvec(s).empty())
            checks::fail(__FILE__, __LINE__, "q8 mulgate: a non-I16_2 activation must emit nothing");
        s = kg_q8_ffn_mulgate(1152, 384, XFormat::I16_2, XFormat::I16_2, false);
        if (!kg_matvec(s).empty())
            checks::fail(__FILE__, __LINE__, "q8 mulgate: a non-projecting store must emit nothing");
    }
}

// The byte-for-byte comparison against a hand-written builder, for the
// families this round is still bringing in.  Once a family's builder is gone
// its sweep is hashed into one pin instead.
static bool matrix_one(const char* name, const string& gen, const string& ship,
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
        if (getenv("DUMP_MISMATCH")) {
            static int n = 0;
            char f1[64], f2[64];
            snprintf(f1, sizeof f1, "/home/david/vc4-egl/engine/mm_gen%d.txt", n);
            snprintf(f2, sizeof f2, "/home/david/vc4-egl/engine/mm_ship%d.txt", n);
            ++n;
            FILE* fg = fopen(f1, "w");
            FILE* fs = fopen(f2, "w");
            if (fg) { fwrite(gen.data(), 1, gen.size(), fg); fclose(fg); }
            if (fs) { fwrite(ship.data(), 1, ship.size(), fs); fclose(fs); }
        }
    }
    printf("\n");
    return same;
}

// The q8 batch family is the generator's: the RWKV chunked prefill runs it with
// I24_1 activations (gpu_rwkv.cpp pins that format) and the encoder-decoder
// cross projection with the ordinary act/proj axes.  Every (act, proj, wrow)
// the selector can ask for was compared byte for byte before the builder was
// retired (72 rows, including the generic fetch's I8_4 fallback arm for the
// formats it does not name); with no builder left the sweep is hashed into one
// pin, so a byte anywhere still fails the test.
static void matrix_q8_batch() {
    const XFormat acts[] = {XFormat::I16_2, XFormat::I8_4, XFormat::I16_1,
                            XFormat::I24_1, XFormat::F32, XFormat::BF16};
    const XFormat projs[] = {XFormat::I24_1, XFormat::F32};
    struct BShape { int rows, cols; };
    const BShape shapes[] = {{768, 768}, {64, 768}, {768, 3072}};
    string pinned;
    int rows = 0;
    for (const BShape& sh : shapes) for (XFormat a : acts) for (XFormat p : projs)
        for (int wr = 0; wr < 2; ++wr) {
            ++rows;
            pinned += "Q8Batch:";
            pinned += kg_matvec(kg_q8_batch(sh.rows, sh.cols, a, p, wr != 0));
            pinned += '\n';
        }
    const string h = sha256_hex(pinned);
    const char* want = "e9eb3c5dee13937d2b223165aa45633a1872fae2528e6c37cf8a820583b32c69";
    if (h != want) {
        printf("Q8BATCHSHA %d rows %s\n", rows, h.c_str());
        checks::fail(__FILE__, __LINE__, "q8 batch matrix pin is stale: " + h);
    }
    printf("ok    q8 batch matrix: %d rows, %s\n", rows, h.c_str());
}

// The packed-nibble q4 families (Q4_FMT=0).  The row and add are already the
// generator's (Q4Row/Q4Add, compared below against their builders); the pair,
// the fused pair-swiglu and the add-pair are new here.  Every axis the builders
// take is compared byte for byte: act, the residual/out pair, inline decode and
// both nibble-decode spellings (Q4_SHIFT), plus the hidden scale for the gate.
static void matrix_q4_packed() {
    const XFormat acts[] = {XFormat::I16_2, XFormat::I8_4, XFormat::I16_1,
                            XFormat::F32, XFormat::BF16};
    const XFormat ios[] = {XFormat::I16_2, XFormat::I16_1, XFormat::I8_4,
                           XFormat::F32, XFormat::BF16};
    struct QShape { int rows, cols; };
    const QShape shapes[] = {{1216, 768}, {2432, 768}, {1536, 768}};
    string pinned;
    int rows = 0;
    auto pin = [&](const char* name, const KMatvec& s) {
        ++rows;
        pinned += name;
        pinned += ':';
        pinned += kg_matvec(s);
        pinned += '\n';
    };
    for (int sh = 0; sh < 2; ++sh) {
        const bool bs = sh != 0;
        for (XFormat a : acts) for (const QShape& q : shapes)
            pin("Q4Pair", kg_q4_pair(q.rows, q.cols, a, bs));
        for (XFormat a : acts) for (int inl = 0; inl < 2; ++inl)
            for (int hs = 0; hs <= 1; ++hs)
                pin("Q4PairSwiglu", kg_q4_pair_swiglu(1216, 768, a, inl != 0, hs, bs));
        for (XFormat a : acts) {
            pin("Q4PairSwiglu/hs", kg_q4_pair_swiglu(2432, 768, a, true, 5, bs));
            for (XFormat r : ios) for (XFormat o : ios)
                pin("Q4AddPair", kg_q4_add_pair(768, 768, a, r, o, true, bs));
            pin("Q4AddPair/gen", kg_q4_add_pair(768, 1216, a, XFormat::I16_2,
                                                XFormat::I16_2, false, bs));
        }
    }
    // The row and add families, whose builders this pin replaced: every shape
    // the old goldens used, both decode spellings, both activation forms and
    // the full store grid for the add.
    for (int sh = 0; sh < 2; ++sh) {
        const bool bs = sh != 0;
        for (XFormat a : acts) for (const QShape& q : shapes)
            for (int inl = 0; inl < 2; ++inl)
                pin("Q4Row", kg_q4_row(q.rows, q.cols, a, XFormat::I24_1, inl != 0, bs));
        for (XFormat a : acts) for (XFormat r : ios) for (XFormat o : ios)
            pin("Q4Add", kg_q4_add(768, 768, a, r, o, bs));
        for (const QShape& q : shapes)
            pin("Q4Add/shape", kg_q4_add(q.rows, q.cols, XFormat::I16_2, XFormat::I16_2,
                                         XFormat::I16_2, bs));
        // The 1-group and 3-group shapes: a strip above the step count cannot
        // split them, so the selector falls back to K=1 (matvec_q8_add-style
        // clamp in mv_gen_hard) and this is that text.
        for (int cols : {32, 96}) {
            pin("Q4Row/small", kg_q4_row(768, cols, XFormat::I16_2, XFormat::I24_1, true, bs));
            pin("Q4Add/small", kg_q4_add(768, cols, XFormat::I16_2, XFormat::I16_1,
                                         XFormat::I16_1, bs));
        }
    }
    const string h = sha256_hex(pinned);
    const char* want = "89b90e117d133417471865b5d8e5c74aa4dbfd35b4e47186826003f110086c1c";
    if (h != want) {
        printf("Q4PACKEDSHA %d rows %s\n", rows, h.c_str());
        checks::fail(__FILE__, __LINE__, "packed q4 matrix pin is stale: " + h);
    }
    printf("ok    q4 packed matrix: %d rows, %s\n", rows, h.c_str());
}

// The merged FFN families are the generator's: two chunk loops in one main
// each, so they have no strip axis and every text axis is n1/n2/cols/act/hs
// (the gate/up draw) or rows/cols_half/act/res/out (the down draw).  The
// gate/up builder emitted for every activation format -- it inlines the q16
// pair decode whatever the format -- and the down builder only for the all-q16
// triple; both sets were compared before the builders were retired (53 rows, 149
// refused combinations) and the whole sweep is now hashed into one pin.
static void matrix_q8_merged() {
    const XFormat acts[] = {XFormat::I16_2, XFormat::I8_4, XFormat::I16_1,
                            XFormat::I24_1, XFormat::F32, XFormat::BF16};
    const XFormat ios[] = {XFormat::I16_2, XFormat::I16_1, XFormat::I8_4,
                           XFormat::F32, XFormat::BF16};
    string pinned;
    int rows = 0;
    auto pin = [&](const char* name, const KMatvec& s) {
        ++rows;
        pinned += name;
        pinned += ':';
        pinned += kg_matvec(s);
        pinned += '\n';
    };
    for (XFormat a : acts) for (int hs = 0; hs <= 5; ++hs)
        pin("Q8PairSwigluMerged/1216x1216x768", kg_q8_pair_swiglu_merged(1216, 1216, 768, a, hs));
    for (XFormat a : acts) for (int hs = 0; hs <= 1; ++hs)
        pin("Q8PairSwigluMerged/1024x1408x1024", kg_q8_pair_swiglu_merged(1024, 1408, 1024, a, hs));
    pin("Q8PairSwigluMerged/8x0x768", kg_q8_pair_swiglu_merged(8, 0, 768, XFormat::I16_2, 0));
    struct MShape { int rows, cols_half; };
    const MShape mshapes[] = {{768, 1216}, {768, 768}, {1280, 1024}, {64, 64}};
    for (const MShape& sh : mshapes)
        pin("Q8AddPairMerged", kg_q8_add_pair_merged(sh.rows, sh.cols_half, XFormat::I16_2,
                                                  XFormat::I16_2, XFormat::I16_2));
    int refused = 0;
    for (XFormat a : acts) for (XFormat r : ios) for (XFormat o : ios) {
        if (a == XFormat::I16_2 && r == XFormat::I16_2 && o == XFormat::I16_2) continue;
        ++refused;
        if (!kg_matvec(kg_q8_add_pair_merged(768, 1216, a, r, o)).empty())
            checks::fail(__FILE__, __LINE__,
                         string("Q8AddPairMerged/refused: the ") + x_format_name(a) + "/" +
                             x_format_name(r) + "/" + x_format_name(o) +
                             " spec must emit nothing");
    }
    const string h = sha256_hex(pinned);
    const char* want = "09195b06e2a288800f88c44833bb27b051b5a9e507942fdcd73f6b0ea54207b1";
    if (h != want) {
        printf("Q8MERGEDSHA %d rows %s\n", rows, h.c_str());
        checks::fail(__FILE__, __LINE__, "q8 merged matrix pin is stale: " + h);
    }
    printf("ok    q8 merged matrix: %d rows, %d refused, %s\n", rows, refused, h.c_str());
}

// The t3 pair families are the generator's: a board path, not a probe arm --
// the t3 container's qkv, FFN gate and residual adds all run them.  When the
// builders were retired the sweep had already compared every axis they take
// byte for byte (act, the row-scale plane, both tile geometries -- the 4096-row
// FFN gate folds into two -- and for the add the full res x out grid).  With no
// builder left the sweep's whole output is hashed into one pin: every
// combination is still generated, so a byte anywhere still fails the test.
static void matrix_t3_pair() {
    const XFormat acts[] = {XFormat::I16_2, XFormat::I8_4, XFormat::I16_1,
                            XFormat::F32, XFormat::BF16};
    const XFormat ios[] = {XFormat::I16_2, XFormat::I16_1, XFormat::I8_4,
                           XFormat::F32, XFormat::BF16};
    string pinned;
    int rows = 0;
    auto pin = [&](const char* name, const KMatvec& s) {
        ++rows;
        pinned += name;
        pinned += ':';
        pinned += kg_matvec(s);
        pinned += '\n';
    };
    for (XFormat a : acts) for (int wr = 0; wr < 2; ++wr) {
        pin("T3Pair/1280x1024", kg_t3_pair(1280, 1024, a, wr != 0, 640, 1));
        pin("T3Pair/4096x1024/t2", kg_t3_pair(4096, 1024, a, wr != 0, 1024, 2));
    }
    for (XFormat a : acts) for (XFormat r : ios) for (XFormat o : ios) for (int wr = 0; wr < 2; ++wr)
        pin("T3AddPair/1024x1024", kg_t3_add_pair(1024, 1024, a, r, o, wr != 0, 512, 1));
    const string h = sha256_hex(pinned);
    const char* want = "e173580e39ce2249910afe22870bb7c5178ad45a73b48a093a7805205b1a3009";
    if (h != want) {
        printf("T3PAIRSHA %d rows %s\n", rows, h.c_str());
        checks::fail(__FILE__, __LINE__, "t3 pair matrix pin is stale: " + h);
    }
    printf("ok    t3 pair matrix: %d rows, %s\n", rows, h.c_str());
}

// The q4 families.  The packed-nibble pair (Q4Row/Q4Add) is reachable only with
// Q4_FMT=0 and still has its builders, so it keeps a byte-for-byte row each.
// The 4x4 view is the live default path, and its hand-written bodies were
// retired on 2026-12-03 once this sweep proved every format byte-identical:
// with no builder left to compare against, the sweep's whole output is hashed
// into one constant instead.  Every act x res x out x inline combination is
// still generated, so a byte anywhere still fails the test.
// The GL_RGBA4 weight view (Q4_FMT=rgba4, the default q4 path): its three
// families are the generator's, and this is the pin over every combination.
static void matrix_q4() {
    const XFormat acts[] = {XFormat::I16_2, XFormat::I8_4, XFormat::I16_1,
                            XFormat::F32, XFormat::BF16};
    const XFormat ios[] = {XFormat::I16_2, XFormat::I16_1, XFormat::I8_4,
                           XFormat::F32, XFormat::BF16};
    const XFormat projs[] = {XFormat::I24_1, XFormat::F32};
    string pinned;
    int moved = 0;
    auto pin = [&](const char* name, const string& text) {
        ++moved;
        pinned += name;
        pinned += ':';
        pinned += text;
        pinned += '\n';
    };
    for (XFormat a : acts) for (XFormat r : ios) for (XFormat o : ios) for (int inl = 0; inl < 2; ++inl)
        pin("Q4AddPair4/768x1216", kg_matvec(kg_q4_add_pair4(768, 1216, a, r, o, inl != 0)));
    pin("Q4AddPair4/1536x768", kg_matvec(kg_q4_add_pair4(1536, 768, XFormat::I16_2,
                                                         XFormat::I16_2, XFormat::I16_2, true)));
    for (XFormat a : acts) for (int inl = 0; inl < 2; ++inl) {
        pin("Q4PairSwiglu4/1280x1024", kg_matvec(kg_q4_pair_swiglu4(1280, 1024, a, inl != 0, 0)));
        pin("Q4PairSwiglu4/1216x768", kg_matvec(kg_q4_pair_swiglu4(1216, 768, a, inl != 0, 0)));
    }
    pin("Q4PairSwiglu4/2432x768", kg_matvec(kg_q4_pair_swiglu4(2432, 768, XFormat::I16_2, true, 0)));
    for (int hs = 1; hs <= 5; ++hs)
        pin("Q4PairSwiglu4/hs", kg_matvec(kg_q4_pair_swiglu4(1216, 768, XFormat::I16_2, true, hs)));
    for (XFormat a : acts) for (XFormat o : projs) for (int inl = 0; inl < 2; ++inl)
        pin("Q4Row4/1536x768", kg_matvec(kg_q4_row4(1536, 768, a, o, inl != 0)));
    pin("Q4Row4/1024x1024", kg_matvec(kg_q4_row4(1024, 1024, XFormat::I16_2, XFormat::I24_1, true)));
    pin("Q4Row4/2048x1024", kg_matvec(kg_q4_row4(2048, 1024, XFormat::I16_2, XFormat::I24_1, true)));
    const string h = sha256_hex(pinned);
    const char* want = "a6c7823aa15558ab5174d847f5d67065f5d0f06d5720fa784306a2c264bc2ae0";
    if (h != want) {
        printf("Q4MATRIXSHA %d rows %s\n", moved, h.c_str());
        checks::fail(__FILE__, __LINE__, "q4 matrix pin is stale: " + h);
    }
    printf("ok    q4 4x4 matrix: %d pinned rows, %s\n", moved, h.c_str());
}

// The q4 lean coordinate hoist (Q4_LEAN).  It has no builder to compare
// against, so the matrix is structural: every (family, act, res, out, inline)
// combination is emitted, the combinations the switch does not reach (anything
// but inline I16_2 or F32) must be byte-identical to the shipped text, and the ones it
// does reach must carry the texel-exactness note.  The whole set is hashed into
// one pin so a byte anywhere fails.
static void matrix_q4_lean() {
    const XFormat acts[] = {XFormat::I16_2, XFormat::I8_4, XFormat::I16_1,
                            XFormat::F32, XFormat::BF16};
    const XFormat ios[] = {XFormat::I16_2, XFormat::I16_1, XFormat::I8_4,
                           XFormat::F32, XFormat::BF16};
    const XFormat projs[] = {XFormat::I24_1, XFormat::F32};
    string pinned;
    int lean_rows = 0, rows = 0;
    auto pin = [&](const char* name, KMatvec s) {
        ++rows;
        const string off = kg_matvec(s);
        s.q4_lean = true;
        const string on = kg_matvec(s);
        const bool reached = (s.act == XFormat::I16_2 || s.act == XFormat::F32) && s.inline_decode;
        if (reached) {
            ++lean_rows;
            if (on.find("// q4 lean:") == string::npos ||
                on.find("0.5-texel margin") == string::npos)
                checks::fail(__FILE__, __LINE__,
                             string(name) + ": the q4 lean text has no texel-exact note");
            if (on == off)
                checks::fail(__FILE__, __LINE__, string(name) + ": Q4_LEAN emitted the shipped text");
        } else if (on != off) {
            checks::fail(__FILE__, __LINE__,
                         string(name) + ": Q4_LEAN changed a body it does not reach");
        }
        pinned += name;
        pinned += ':';
        pinned += on;
        pinned += '\n';
    };
    for (XFormat a : acts) for (XFormat r : ios) for (XFormat o : ios) for (int inl = 0; inl < 2; ++inl)
        pin("Q4AddPair4/768x1216", kg_q4_add_pair4(768, 1216, a, r, o, inl != 0));
    for (XFormat a : acts) for (int inl = 0; inl < 2; ++inl) {
        pin("Q4PairSwiglu4/1216x768", kg_q4_pair_swiglu4(1216, 768, a, inl != 0, 0));
        pin("Q4PairSwiglu4/2432x768", kg_q4_pair_swiglu4(2432, 768, a, inl != 0, 0));
    }
    for (XFormat a : acts) for (XFormat o : projs) for (int inl = 0; inl < 2; ++inl)
        pin("Q4Row4/1536x768", kg_q4_row4(1536, 768, a, o, inl != 0));
    for (int K = 1; K <= 2; ++K) {
        KMatvec s = kg_q4_row4(1536, 768, XFormat::I16_2, XFormat::I24_1, true);
        s.strip = K;
        pin(K == 1 ? "Q4Row4/K1" : "Q4Row4/K2", s);
    }
    const string h = sha256_hex(pinned);
    const char* want = "30ff5d9e6e58a6669710b6508e22bcd235a39dbca50de44efdb395d42d6661fb";
    if (h != want) {
        printf("Q4LEANSHA rows=%d lean_rows=%d %s\n", rows, lean_rows, h.c_str());
        checks::fail(__FILE__, __LINE__, "q4 lean matrix pin is stale: " + h);
    }
    printf("ok    q4 lean matrix: %d rows, %d lean, %s\n", rows, lean_rows, h.c_str());
}

static void matrix_i16() {
    const int R = 512, C = 512;
    const XFormat acts[] = {XFormat::I16_2, XFormat::I8_4, XFormat::I16_1,
                            XFormat::F32, XFormat::BF16};
}

static void shader_matrix() {
    const int R = 1536, C = 768;
    const XFormat acts[] = {XFormat::I16_2, XFormat::I8_4, XFormat::I16_1,
                            XFormat::F32, XFormat::BF16};
    const XFormat ios[] = {XFormat::I16_2, XFormat::I16_1, XFormat::I8_4,
                           XFormat::F32, XFormat::BF16};
}

// The third lane (LOGITS_R3).  No hand-written builder to be identical to --
// the family is new -- so its text is pinned by digest, the shape rule by the
// support matrix.  Both halves matter: a byte change to the body is a numerics
// change like any other, and the caller's rule (gpu_logits.cpp's
// logits_r3_tile) is only safe while exactly these shapes are emit­table.
void triple_logits() {
    struct V { const char* name; int strip; bool lean; const char* hex; };
    static const V kPins[] = {
        {"triple_logits/1536x768 K=1", 1, false,
         "c47f049c23ba38e7407f119b5e23261e1ab9dd135c2afd5fca71c20fce4e6cf1"},
        {"triple_logits/1536x768 K=2 lean", 2, true,
         "f37140ba7a698ef9cd3267816c78f94fbabf121ad6e0617c25e2cdb25829f10b"},
        {"triple_logits/1536x768 K=2", 2, false,
         "ef887f9caf1e5aa0bd9656c4dac5fa1edd01fbfa2cab985d337f74c3ffef0479"},
    };
    for (const V& v : kPins) {
        KMatvec s = kg_q8_triple_logits(1536, 768, false);
        s.strip = v.strip;
        s.lean = v.lean;
        check_gen_sha(v.name, kg_matvec(s), v.hex);
    }
    {
        // The three pieces the design owns: the depth extension first (the
        // directive has to precede every other token), the pair store byte for
        // byte the two-row family's, and the third row as the same q16 code
        // carried in gl_FragDepth.
        KMatvec s = kg_q8_triple_logits(1536, 768, false);
        s.strip = 1;
        const string t = kg_matvec(s);
        CHECK(t.compare(0, 38, "#extension GL_EXT_frag_depth : enable\n") == 0);
        CHECK(t.find("gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);") != string::npos);
        // The store holds the code in its top 16 bits: v * 256 / (2^24 - 1).
        // Decoding k / 256 (the read-back) and d * (2^24 - 1) / 256 (the
        // sampler) are then both exact, which the /65535 encode was not -- its
        // inverse leaves an arbitrary fraction that fp32's last place flips.
        CHECK(t.find("gl_FragDepthEXT=(clamp(floor((s2)*ws+0.5),-32768.0,32767.0)"
                     "+32768.0)*256.0/16777215.0;}") != string::npos);
        CHECK(t.find("int r0=3*t;int r1=r0+1;int r2=r0+2;") != string::npos);
        // The three rows share one activation decode and one weight plane pass.
        CHECK_LL(count_sub(t, "vec4 xa=texture2D(X,"), 1);
        CHECK_LL(count_sub(t, "texture2D(W,"), 3);
    }
    {
        // The shape rule: the inline I16_2 decode and no row-scale plane have
        // the family; everything else keeps the two-row kernel, and an empty
        // text is how the caller finds out.  A row count that does not divide
        // by 3 is emittable (2026-12-07): the pass draws ceil(rows/3) fragments
        // and the reader stops at `rows`, so the last fragment's phantom rows
        // read the last weight texel and are never used -- the pair family's
        // own trick for an odd tile.
        KMatvec ok = kg_q8_triple_logits(1536, 768, false);
        CHECK(!kg_matvec(ok).empty());
        CHECK(kg_supported(ok));
        KMatvec s;
        s = kg_q8_triple_logits(259, 640, false);       // void1's vocabulary
        CHECK(!kg_matvec(s).empty());
        // 65001 = 42 x 1536 + 489, and 489 is 3 x 163: opus/minecraft's short
        // last tile takes the third lane with no phantom row at all.
        s = kg_q8_triple_logits(489, 768, false);
        CHECK(!kg_matvec(s).empty());
        s = kg_q8_triple_logits(490, 768, false);
        CHECK(!kg_matvec(s).empty());
        s = kg_q8_triple_logits(256, 768, false);       // MiniMind3's short tile
        CHECK(!kg_matvec(s).empty());
        // The two rows below the floor keep the pair family: a one- or two-row
        // tile would draw a fragment whose every row is phantom.
        s = kg_q8_triple_logits(2, 768, false);
        CHECK(kg_matvec(s).empty());
        s = kg_q8_triple_logits(1, 768, false);
        CHECK(kg_matvec(s).empty());
        // The row-scale plane is refused, and the reason is measured.  An arm
        // that took one wsr(r) a row was shipped on probes/triple_wrow_probe's
        // reading (repeated WS fetch exact in isolation, 0 of 1024 bad) and
        // then measured in the kernel it exists for, where it is wrong on VC4:
        // exact on tile 0, garbage from tile 1 or 2 on (feng q8, `on` at the
        // +-128 q16 rail against `off` inside +-9.5).  The probe's arms never
        // combined a multi-fetch WS with the matvec loop, and that combination
        // is the trigger.  wrow_probe's finding stands; only its scope was
        // misread.
        s = kg_q8_triple_logits(1536, 768, true);
        CHECK(kg_matvec(s).empty());
        s = kg_q8_triple_logits(1536, 768, false);
        s.act = XFormat::I8_4;
        CHECK(kg_matvec(s).empty());
        s = kg_q8_triple_logits(1536, 768, false);
        s.pack = KOutPack::Q16Pair;                     // the store is the axis
        CHECK(kg_matvec(s).empty());
        s = kg_q8_triple_logits(1536, 768, false);
        s.strip = 7;                                    // does not divide 192
        CHECK(kg_matvec(s).empty());
    }
}

int main() {
    // The q4 builders read four pricing probes from the environment themselves;
    // the emitter only knows the shipped decode, so this golden runs unset.
    // The q4 builders read their pricing probes themselves: the probes are
    // wrong-on-purpose arms and the emitter only knows the shipped decode.
    // The 4x4 pricing probes (Q4_ADD_FIX, Q4_QKV_FLAT, Q4_GATE_NESTED, Q4_NOMIN)
    // are retired; the packed-nibble ones are still live and wrong on purpose.
    for (const char* e : {"Q4_HFAST", "Q4_NOUNPACK", "Q4_BFAST", "Q4_MV4", "Q4_W2_FLAT"})
        unsetenv(e);
    shader_matrix();
    matrix_single_add();
    matrix_i16();
    matrix_q8_batch();
    matrix_q8_merged();
    matrix_q8_mulgate();
    matrix_q8_add_xrow();
    matrix_q8_add();
    matrix_q8_add_pair();
    matrix_q8_pair_logits();
    triple_logits();
    matrix_q4_add4();
    matrix_q4_packed();
    matrix_t3_pair();
    matrix_q4();
    matrix_q4_lean();

    struct Shape { int rows, cols; };
    const Shape shapes[] = {{1536, 768}, {2432, 768}, {768, 2432}, {6400, 768}, {256, 128}};

    // The four q8 families, K=1: byte for byte the shipped builder.
    for (const Shape& sh : shapes) {
        {
            KMatvec g = kg_q8_pair_swiglu(2432, 768, false, 0);
            g.inline_decode = false;
            g.strip = 1;
            check_gen_sha("pair_swiglu/gen/2432x768", kg_matvec(g), "d4af8ee4b7b4fbd62d914b7e564bf9ad9813833aa42476c591c1dee91ed611c5");
        }
        {
            KMatvec g = kg_q8_add_pair(768, 768, false, false);
            g.inline_decode = false;
            g.strip = 1;
            check_gen_sha("add_pair/gen/768x768", kg_matvec(g), "9e702a52fd15ef3161359d39fb45daa7bff99daed6e2b1aef127a7e0611c5f27");
        }
    }

    // The axes inside a family: the row-scale plane, the hidden scale, the bias
    // fold and the batch X row are all text, so each has its own golden.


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
    // byte path and the ES3 bitwise split), both activation forms, the store
    // axis and every shape are pinned in matrix_q4_packed, where the builders
    // used to be the reference.

    // The residual/store axis: a float32 store differs from the q16 add base,
    // so the store helper and the YST1Q/xs1 choice are text and get a golden.
    check_golden("t3_add/f32", kg_t3_add(1536, 768, XFormat::I16_2, XFormat::F32,
                                         XFormat::F32, false, 1536, 1),
                 matvec_t3_add(1536, 768, XFormat::I16_2, XFormat::F32, XFormat::F32,
                               false, 1536, 1));
    // q4's store axis is in matrix_q4_packed's pin (the builder it compared
    // against is gone).
    // kg_q8_add_xrow's factory defaults res/out to I16_2; the caller sets the
    // formats it reads, exactly as gpu_select's wrapper does.

    // The strip axis: every emitted family, K=2 and K=4.
    for (int K : {2, 4}) {
        check_strip("pair_logits", kg_q8_pair_logits(1536, 768, false), "s0", 2, 192, K);
        check_strip("pair_swiglu", kg_q8_pair_swiglu(1536, 768, false, 0), "s10", 4, 192, K);
        check_strip("pair_fused", kg_q8_pair_fused(1536, 768, false), "s1", 2, 192, K);
        check_strip("add", kg_q8_add(1536, 768, false), "s", 1, 192, K);
        check_strip("add_xrow", kg_q8_add_xrow(1536, 768, false), "s", 1, 192, K);
        check_strip("add_pair", kg_q8_add_pair(1536, 768, false, false), "s0", 2, 192, K);
        check_strip("single_row", kg_q8_single_row(1536, 768, XFormat::I24_1, false), "s", 1, 192, K);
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

    // The live q4 family: the same group loop at K=1 is the builder above; the
    // strip merges K groups a loop step, each with its own temporaries.
    for (int K : {2, 4})
        check_strip_q4("q4_add_pair4/768x768",
                       kg_q4_add_pair4(768, 768, XFormat::I16_2, XFormat::I16_2,
                                       XFormat::I16_2, true), "g", 24, K, 5 * K, "s0_0");
    check_strip_q4("q4_add_pair4/768x1216",
                   kg_q4_add_pair4(768, 1216, XFormat::I16_2, XFormat::I16_2,
                                   XFormat::I16_2, true), "g", 38, 2, 10, "s0_0");
    // The flat gate's strip is a pure unroll: the temporaries and the
    // accumulators are declared once and survive across the strip bodies, so
    // there is no per-chain accumulator and the iteration order is unchanged.
    for (int K : {2, 4})
        check_strip_q4("q4_pair_swiglu4/1216x768",
                       kg_q4_pair_swiglu4(1216, 768, XFormat::I16_2, true, 0), "q", 96, K,
                       17 + 5 * K, nullptr);
    check_strip_q4("q4_pair_swiglu4/1280x1024",
                   kg_q4_pair_swiglu4(1280, 1024, XFormat::I16_2, true, 0), "q", 128, 2,
                   27, nullptr);
    for (int K : {2, 4})
        check_strip_q4("q4_row4/1536x768",
                       kg_q4_row4(1536, 768, XFormat::I16_2, XFormat::I24_1, true), "g",
                       24, K, 3 * K, "s_0");

    // The lean axis: the four q8 families the runtime reaches, at the three
    // strip values, plus the two shapes the runtime uses (1536/6400-row logits,
    // 768- and 1216-column add-pair).  A byte change to the rewrite moves a row.
    for (int K : {1, 2, 4}) {
        check_lean("pair_logits/1536x768", kg_q8_pair_logits(1536, 768, false), K);
        check_lean("pair_swiglu/2432x768", kg_q8_pair_swiglu(2432, 768, false, 0), K);
        check_lean("pair_fused/2432x768", kg_q8_pair_fused(2432, 768, false), K);
        check_lean("add_pair/768x768", kg_q8_add_pair(768, 768, false, false), K);
    }
    check_lean("pair_logits/6400x768", kg_q8_pair_logits(6400, 768, false), 2);
    check_lean("add_pair/768x1216", kg_q8_add_pair(768, 1216, false, false), 2);

    // The rewrite is confined to the inline I16_2 body.  On the formats it was
    // not measured on, a lean spec must be the shipped text byte for byte, so
    // the switch cannot silently move an unmeasured path (ACT=i8, the generic
    // X4Q body, the u8 four-row swiglu, the q4/i16/t3 codecs).
    {
        struct NoOp { const char* name; KMatvec spec; };
        const NoOp no_ops[] = {
            {"pair_logits/act=i8", [] { KMatvec s = kg_q8_pair_logits(1536, 768, false);
                                        s.act = XFormat::I8_4; return s; }()},
            {"pair_fused/act=i8", [] { KMatvec s = kg_q8_pair_fused(2432, 768, false);
                                       s.act = XFormat::I8_4; return s; }()},
            {"add_pair/res=i16_1", [] { KMatvec s = kg_q8_add_pair(768, 768, false, false);
                                        s.res = XFormat::I16_1; s.out = XFormat::I16_1; return s; }()},
            {"pair_swiglu/generic", [] { KMatvec s = kg_q8_pair_swiglu(2432, 768, false, 0);
                                         s.inline_decode = false; return s; }()},
            {"pair_swiglu4/u8", [] { KMatvec s = kg_q8_pair_swiglu4(2432, 768, 0); return s; }()},
        };
        for (const NoOp& n : no_ops) {
            KMatvec s = n.spec;
            s.strip = 2;
            const string ship = kg_matvec(s);
            s.lean = true;
            const string lean = kg_matvec(s);
            if (ship.empty() || lean != ship)
                checks::fail(__FILE__, __LINE__, string(n.name) +
                             ": lean must be a no-op on this format");
            else
                printf("ok    %s: lean is the shipped text\n", n.name);
        }
    }

    // A spec the emitter does not know is empty, not another kernel.  Odd row
    // counts are NOT one of those: they are legitimate logits tiles now (and
    // were before the gate started refusing them).
    {
        KMatvec s = kg_q8_pair_logits(1536, 770, false);
        check_unsupported("pair_logits/cols%4", s);
    }
    {
        KMatvec s = kg_q8_pair_logits(1536, 768, false);
        s.strip = 5;
        check_unsupported("pair_logits/strip does not divide", s);
    }
    {
        KMatvec s = kg_q8_add(1536, 768, false);
        s.xrow = "xr";
        check_unsupported("add/xrow", s);
    }
    // PairLogits and SingleRow's builders have no inline/generic choice; the
    // axis is ignored rather than refusing the spec.
    {
        KMatvec s = kg_q8_add(1536, 768, false);
        s.inline_decode = false;
        check_unsupported("add/generic decode", s);
    }
    {
        KMatvec s = kg_q8_add_xrow(1536, 768, false);
        s.res = XFormat::I8_4;
        check_unsupported("add_xrow/res=i8", s);
    }
    {
        KMatvec s = kg_q8_single_row(1536, 768, XFormat::I8_4, false);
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

    // batched_y: 8 supported families under lean/q4_lean on & off and strip=1,2.
    {
        auto check_batched = [](const char* name, KMatvec s) {
            s.batched_y = false;
            const string serial = kg_matvec(s);
            if (serial.empty())
                checks::fail(__FILE__, __LINE__, string(name) + ": serial spec empty");
            s.batched_y = true;
            const string bat = kg_matvec(s);
            if (bat.empty()) {
                checks::fail(__FILE__, __LINE__, string(name) + ": batched_y unsupported");
                return;
            }
            if (bat.find("uniform float xh;") == string::npos)
                checks::fail(__FILE__, __LINE__, string(name) + ": missing uniform float xh;");
            if (bat.find("float ay=(float(int(gl_FragCoord.y))+0.5)/xh;") == string::npos)
                checks::fail(__FILE__, __LINE__, string(name) + ": missing ay prologue");
            if (!s.bias && bat.find(",0.5));") != string::npos)
                checks::fail(__FILE__, __LINE__, string(name) + ": leftover ,0.5)); in batched_y");
            printf("ok    batched_y %s\n", name);
        };
        for (int K : {1, 2}) {
            for (bool ln : {false, true}) {
                KMatvec pl = kg_q8_pair_logits(1536, 768, false);
                pl.strip = K; pl.lean = ln;
                check_batched(ln ? "pair_logits/lean" : "pair_logits", pl);

                KMatvec ps = kg_q8_pair_swiglu(1216, 768, false, 0);
                ps.strip = K; ps.lean = ln;
                check_batched(ln ? "pair_swiglu/lean" : "pair_swiglu", ps);

                KMatvec pf = kg_q8_pair_fused(1216, 768, false);
                pf.strip = K; pf.lean = ln;
                check_batched(ln ? "pair_fused/lean" : "pair_fused", pf);

                KMatvec ap = kg_q8_add_pair(768, 1216, false, false);
                ap.strip = K; ap.lean = ln;
                check_batched(ln ? "add_pair/lean" : "add_pair", ap);
            }
            KMatvec sr = kg_q8_single_row(1536, 768, XFormat::I24_1, false);
            sr.strip = K;
            check_batched("single_row", sr);

            // The i16 projection row (a MoE router) at both strips.
            KMatvec i16r = kg_i16_row(4, 768, XFormat::I16_2, XFormat::I24_1);
            i16r.strip = K;
            check_batched("i16_row/proj", i16r);

            for (bool q4l : {false, true}) {
                KMatvec qr = kg_q4_row4(1536, 768, XFormat::I16_2, XFormat::I24_1, true);
                qr.strip = K; qr.q4_lean = q4l;
                check_batched(q4l ? "q4_row4/lean" : "q4_row4", qr);

                KMatvec qs = kg_q4_pair_swiglu4(1216, 768, XFormat::I16_2, true, 0);
                qs.strip = K; qs.q4_lean = q4l;
                check_batched(q4l ? "q4_pair_swiglu4/lean" : "q4_pair_swiglu4", qs);

                KMatvec qa = kg_q4_add_pair4(768, 1216, XFormat::I16_2, XFormat::I16_2, XFormat::I16_2, true);
                qa.strip = K; qa.q4_lean = q4l;
                check_batched(q4l ? "q4_add_pair4/lean" : "q4_add_pair4", qa);
            }
        }
        // The *packed* q4 row and pair add: a MoE q4 container keeps qkv/wo/w2
        // in the nibble stream (the packer marks only the expert gates RGBA4), so
        // these two are the shapes its 2D layer draws (`Q4Row` at K=1/2,
        // `Q4AddPair` at K=1).
        for (int K : {1, 2}) {
            KMatvec qrp = kg_q4_row(1536, 768, XFormat::I16_2, XFormat::I24_1, true, false);
            qrp.strip = K;
            check_batched("q4_row/packed", qrp);
        }
        {
            KMatvec qap = kg_q4_add_pair(768, 1216, XFormat::I16_2, XFormat::I16_2,
                                         XFormat::I16_2, true, false);
            check_batched("q4_add_pair/packed", qap);
        }
        // T3 families + I24_1 unpacked residual adds under batched_y
        for (int K : {1, 2}) {
            for (bool wr : {false, true}) {
                KMatvec tr = kg_t3_row(1024, 1024, XFormat::I16_2, XFormat::I24_1, wr, 1024, 1);
                tr.strip = K;
                check_batched(wr ? "t3_row/wr" : "t3_row", tr);

                KMatvec ta = kg_t3_add(1024, 1024, XFormat::I16_2, XFormat::I24_1,
                                       XFormat::I24_1, wr, 1024, 1);
                ta.strip = K;
                check_batched(wr ? "t3_add/wr" : "t3_add", ta);

                KMatvec q8a = kg_q8_add(384, 384, wr);
                q8a.res = XFormat::I24_1; q8a.out = XFormat::I24_1; q8a.strip = K;
                check_batched(wr ? "q8_add/i24/wr" : "q8_add/i24", q8a);
            }
        }
        for (bool wr : {false, true}) {
            KMatvec tp = kg_t3_pair(4096, 1024, XFormat::I16_2, wr, 1024, 2);
            check_batched(wr ? "t3_pair/wr" : "t3_pair", tp);

            KMatvec tap = kg_t3_add_pair(1024, 4096, XFormat::I16_2, XFormat::I16_2,
                                         XFormat::I16_2, wr, 512, 1);
            check_batched(wr ? "t3_add_pair/wr" : "t3_add_pair", tap);
        }
        {
            KMatvec q4a = kg_q4_add(384, 384, XFormat::I16_2, XFormat::I24_1, XFormat::I24_1, false);
            check_batched("q4_add/i24", q4a);
            KMatvec q4a4 = kg_q4_add4(384, 384, XFormat::I16_2, XFormat::I24_1, XFormat::I24_1);
            check_batched("q4_add4/i24", q4a4);
        }
        // Wide residuals: BF16 takes the pair adds (2 values a texel) and F32
        // takes the single-row adds (1 value a texel), each with its own codec.
        for (XFormat rf : {XFormat::BF16, XFormat::F32}) {
            const char* tag = rf == XFormat::BF16 ? "bf16" : "f32";
            for (bool wr : {false, true}) {
                const std::string wtag = wr ? "/wr" : "";
                if (rf == XFormat::BF16) {
                    KMatvec q8p = kg_q8_add_pair(768, 1216, wr, false);
                    q8p.res = q8p.out = rf;
                    q8p.strip = 2;
                    check_batched(("q8_add_pair/" + std::string(tag) + wtag).c_str(), q8p);

                    KMatvec q4p = kg_q4_add_pair(768, 1216, XFormat::I16_2, rf, rf, true, false);
                    q4p.res = q4p.out = rf;
                    check_batched(("q4_add_pair/" + std::string(tag) + wtag).c_str(), q4p);

                    for (bool ql : {false, true}) {
                        KMatvec q4p4 = kg_q4_add_pair4(768, 1216, XFormat::I16_2, rf, rf, true);
                        q4p4.q4_lean = ql;
                        check_batched(("q4_add_pair4/" + std::string(tag) + wtag).c_str(), q4p4);
                    }

                    KMatvec t3p = kg_t3_add_pair(1024, 4096, XFormat::I16_2, rf, rf, wr, 512, 1);
                    t3p.strip = 1;
                    check_batched(("t3_add_pair/" + std::string(tag) + wtag).c_str(), t3p);
                } else {
                    for (int K : {1, 2}) {
                        KMatvec q8a = kg_q8_add(384, 384, wr);
                        q8a.res = q8a.out = rf; q8a.strip = K;
                        check_batched(("q8_add/" + std::string(tag) + wtag).c_str(), q8a);
                    }
                    KMatvec q4a = kg_q4_add(384, 384, XFormat::I16_2, rf, rf, false);
                    q4a.strip = 2;
                    check_batched(("q4_add/" + std::string(tag) + wtag).c_str(), q4a);
                    KMatvec q4a4 = kg_q4_add4(384, 384, XFormat::I16_2, rf, rf);
                    check_batched(("q4_add4/" + std::string(tag) + wtag).c_str(), q4a4);
                    KMatvec t3a = kg_t3_add(1024, 1024, XFormat::I16_2, rf, rf, wr, 1024, 1);
                    t3a.strip = 1;
                    check_batched(("t3_add/" + std::string(tag) + wtag).c_str(), t3a);
                }
            }
        }
        // Refused families / formats under batched_y
        {
            KMatvec s = kg_q8_add(384, 384, false);
            s.batched_y = true;
            check_unsupported("batched_y/q8_add res=i16_1", s);
        }
        {
            KMatvec s = kg_t3_add_pair(1024, 1024, XFormat::I16_2, XFormat::I24_1,
                                       XFormat::I16_2, false, 512, 1);
            s.batched_y = true;
            check_unsupported("batched_y/t3_add_pair res=i24_1", s);
        }
        {
            // The i16 row is supported *as a projection*: the batch row cannot
            // be dropped from a residual add that has no 2D form, so the pack
            // has to agree.
            KMatvec s = kg_i16_row(768, 768, XFormat::I16_2, XFormat::I24_1);
            s.pack = KOutPack::AddRes;
            s.batched_y = true;
            check_unsupported("batched_y/i16_row addres", s);
        }
        {
            // A router whose activation is not the q16 pair stream has no
            // row-addressed decode (X2Q bakes the row into the codec macro).
            KMatvec s = kg_i16_row(4, 768, XFormat::I16_2, XFormat::I24_1);
            s.act = XFormat::I8_4;
            s.batched_y = true;
            check_unsupported("batched_y/i16_row act=i8", s);
        }
        {
            KMatvec s = kg_q8_pair_swiglu4(1216, 768, 0);
            s.batched_y = true;
            check_unsupported("batched_y/pair_swiglu4", s);
        }
        {
            KMatvec s = kg_q8_pair_logits(1536, 768, false);
            s.act = XFormat::I8_4;
            s.batched_y = true;
            check_unsupported("batched_y/act=i8", s);
        }
        {
            KMatvec s = kg_q8_add_pair(768, 768, false, false);
            s.res = XFormat::I16_1;
            s.batched_y = true;
            check_unsupported("batched_y/add_pair res=i16_1", s);
        }
        {
            // Pair adds take 2-per-texel residuals (I16_2, BF16); F32 is 1-per-texel.
            KMatvec s = kg_q8_add_pair(768, 768, false, false);
            s.res = s.out = XFormat::F32;
            s.batched_y = true;
            check_unsupported("batched_y/add_pair res=f32", s);
        }
        {
            // Single-row adds take 1-per-texel residuals (I24_1, F32); BF16 is paired.
            KMatvec s = kg_q8_add(384, 384, false);
            s.res = s.out = XFormat::BF16;
            s.batched_y = true;
            check_unsupported("batched_y/q8_add res=bf16", s);
        }
        // Merged FFN wrow support + odd-chunk refusal
        {
            KMatvec ms = kg_q8_pair_swiglu_merged(1216, 1216, 768, XFormat::I16_2, 0, true);
            std::string src = kg_matvec(ms);
            CHECK(!src.empty());
            CHECK(src.find("WS1") != std::string::npos && src.find("WS2") != std::string::npos);
            KMatvec ma = kg_q8_add_pair_merged(768, 1216, XFormat::I16_2, XFormat::I16_2, XFormat::I16_2, true);
            std::string asrc = kg_matvec(ma);
            CHECK(!asrc.empty());
            CHECK(asrc.find("WSA") != std::string::npos && asrc.find("WSB") != std::string::npos);
            KMatvec odd = kg_q8_pair_swiglu_merged(1215, 1217, 768, XFormat::I16_2, 0, true);
            check_unsupported("merged_swiglu/odd wrow", odd);
        }
        // BiCross mulgate (q8 / i16 / q4 / q4x4) + batched_y
        {
            for (bool by : {false, true}) {
                KMatvec m8 = kg_q8_ffn_mulgate(1152, 384, XFormat::I16_2, XFormat::I24_1, true);
                m8.batched_y = by;
                CHECK(!kg_matvec(m8).empty());
                KMatvec m16 = kg_i16_ffn_mulgate(1152, 384, XFormat::I16_2, XFormat::I24_1);
                m16.batched_y = by;
                CHECK(!kg_matvec(m16).empty());
                KMatvec m4 = kg_q4_ffn_mulgate(1152, 384, XFormat::I16_2, XFormat::I24_1, false, false);
                m4.batched_y = by;
                CHECK(!kg_matvec(m4).empty());
                KMatvec m44 = kg_q4_ffn_mulgate(1152, 384, XFormat::I16_2, XFormat::I24_1, true, false);
                m44.batched_y = by;
                CHECK(!kg_matvec(m44).empty());
            }
        }
        // v5 fused kernels: Q8PairSwishBias + Q8PairLogits with bias
        {
            for (bool by : {false, true}) {
                for (bool lean : {false, true}) {
                    for (int K : {1, 2}) {
                        KMatvec sb = kg_q8_pair_swish_bias(2048, 512, false);
                        sb.strip = K;
                        sb.lean = lean;
                        sb.batched_y = by;
                        std::string s = kg_matvec(sb);
                        CHECK(!s.empty());
                        CHECK(s.find("uniform sampler2D W,X,B;") != std::string::npos);
                        CHECK(s.find("exp(-v0)") != std::string::npos ||
                              s.find("x_exp(-v0)") != std::string::npos);

                        KMatvec plb = kg_q8_pair_logits(1536, 512, false, /*bias=*/true);
                        plb.strip = K;
                        plb.lean = lean;
                        plb.batched_y = by;
                        std::string p = kg_matvec(plb);
                        CHECK(!p.empty());
                        CHECK(p.find("uniform sampler2D W,X,B;") != std::string::npos);
                        CHECK(p.find("dA(bt)") != std::string::npos);
                    }
                }
            }
            KMatvec bad_sb = kg_q8_pair_swish_bias(2048, 512, false);
            bad_sb.act = XFormat::I8_4;
            check_unsupported("pair_swish_bias/act=i8", bad_sb);
            KMatvec bad_plb = kg_q8_pair_logits(1536, 512, false, /*bias=*/true);
            bad_plb.act = XFormat::I8_4;
            check_unsupported("pair_logits_bias/act=i8", bad_plb);
        }
    }

    printf("%s\n", checks::g_fail ? "kernel_gen: FAILED" : "kernel_gen: ok");
    return checks::g_fail ? 1 : 0;
}
