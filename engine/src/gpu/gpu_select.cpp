#include <cstdlib>
// The program selectors: builder text -> a cached program.
//
// An x_* is a key plus x_prog().  They live together because a key is not a
// program text: causal, rope_none, qbatch, the activation/residual formats and
// the row-scale flag all change the emitted text, so each has to be in the key
// (x_score_batch records a real collision from getting this wrong).  The
// drivers that call them are split by mechanism.
#include "gpu/gpu.h"
#include "gpu_internal.h"
#include "gpu/glsl_io.h"
#include "shaders/kernel_gen.h"

// MV_LOOP_STRIP is read here, once: kernel_gen is a text emitter and owns no
// environment.  The program cache keys on the text as well as the key, so a run
// cannot mix two strip values; the key still carries K when the emitter
// actually replaced the text, and below K=1 the shipped builder is called, so
// the default path and every shader digest stay byte-identical.
static int mv_strip_k() {
    static const int k = [] {
        const int v = env_int("MV_LOOP_STRIP", 2);
        return v < 1 ? 1 : (v > 4 ? 4 : v);
    }();
    return k;
}

// MV_LEAN is read here for the same reason: kernel_gen is a text emitter and
// owns no environment.  It rewrites only the four q8 families' inline I16_2
// bodies, so it is a no-op on every other format; the program key carries it
// when on (the cache hashes the text too), and the default path is untouched.
// On since 2026-12-02: -8.4 ms a token (paired median, 6 of 6 pairs), for a
// +0.82% q8 PPL reassociation on the laptop and -1.29% on the board.  MV_LEAN=0
// restores the shipped body.
static bool mv_lean() {
    static const bool v = !env_zero("MV_LEAN");
    return v;
}

// KG_TRACE: one line a spec, when the generator is asked for text.  It exists
// to answer "which selectors are still live" without guessing from the source;
// off by default and it never changes what is emitted.
static void kg_trace(const KMatvec& s, const std::string& key, bool ok) {
    static const bool on = [] {
        const char* v = getenv("KG_TRACE");
        return v && *v && strcmp(v, "0") != 0;
    }();
    if (!on) return;
    fprintf(stderr, "KGSPEC key=%s family=%d weight=%d act=%d res=%d out=%d rows=%d cols=%d "
                    "rows_per_frag=%d strip=%d wrow=%d bias=%d inl=%d xrow=%s gen=%s\n",
            key.c_str(), (int)s.family, (int)s.weight, (int)s.act, (int)s.res, (int)s.out,
            s.rows, s.cols, s.rows_per_frag, s.strip, (int)s.wrow, (int)s.bias,
            (int)s.inline_decode, s.xrow.c_str(), ok ? "ok" : "unsupported");
}

static std::string mv_gen_hard(const KMatvec& s0, std::string& key) {
    KMatvec s = s0;
    // A strip must divide the body's step count or the emitter refuses the
    // spec.  The shipped text for such a matrix is the K=1 body (its step count
    // cannot be split), so the request is answered with 1 instead of aborting --
    // a 32-column q4 projection is one group, and MV_LOOP_STRIP=2 used to kill
    // the rwkv7 q4 container on it.
    if (s.strip > 1) {
        const int steps = kg_matvec_steps(s);
        if (steps <= 0 || steps % s.strip) s.strip = 1;
    }
    const std::string gen = kg_matvec(s);
    kg_trace(s, key, !gen.empty());
    if (gen.empty()) {
        fprintf(stderr, "kernel_gen: unsupported spec for %s\n", key.c_str());
        abort();
    }
    if (s.strip > 1) key += "_k" + std::to_string(s.strip);
    return gen;
}
// The generated body, or the shipped one when the emitter does not know the
// spec.  It never substitutes another kernel: an empty result is a fallback.
static std::string mv_gen(const KMatvec& s, std::string& key, const std::string& shipped) {
    if (s.strip <= 1) return shipped;
    const std::string gen = kg_matvec(s);
    kg_trace(s, key, !gen.empty());
    if (gen.empty()) return shipped;
    key += "_k" + std::to_string(s.strip);
    return gen;
}

// The shipped 4x4 (Q4_FMT=rgba4) bodies are the generator's since 2026-12-03:
// every hand-written 4x4 builder and its pricing probe (Q4_QKV_FLAT,
// Q4_ADD_FIX, Q4_GATE_NESTED, Q4_NOMIN) was retired once the q4 matrix showed
// every format byte-identical.  K=1 is the byte-identical text (the matrix in
// test_kernel_gen); the strip axis is the emitter's and is a measured arm, not
// this default.
// Q4_LEAN (on by default; Q4_LEAN=0 restores the shipped body): the coordinate
// half of the lean body on the three 4x4 families.  The q4 group plane has no
// zero point, so the q8 -128 fold has no q4 form; what ports is the running
// float the emitter asserts texel-exact.  Off, the text is byte-identical to
// the builder's, so the digest table and the matrix pin are the gate.
static bool q4_lean() {
    // On since 2026-12-03: -19.05 ms a token (paired median, 5 of 5 pairs) and
    // byte-exact on both machines, so it costs no numerics.  Q4_LEAN=0 restores
    // the shipped body.
    static const bool v = !env_zero("Q4_LEAN");
    return v;
}

// The shipped text for a family whose builder has been retired: K=1 (the strip
// axis is a measured arm, not this default) and a hard abort on a spec the
// emitter cannot spell.  A program key is not a program text, so the key still
// carries every axis the text does; the caller adds it.
static std::string mv_gen_k1(const KMatvec& s0, const std::string& key) {
    KMatvec s = s0;
    s.strip = 1;
    const std::string gen = kg_matvec(s);
    kg_trace(s, key, !gen.empty());
    if (gen.empty()) {
        fprintf(stderr, "kernel_gen: unsupported spec for %s\n", key.c_str());
        abort();
    }
    return gen;
}

static std::string mv_q4_gen(const KMatvec& s0, const std::string& key) {
    KMatvec s = s0;
    s.strip = 1;
    s.q4_lean = q4_lean();
    const std::string gen = kg_matvec(s);
    kg_trace(s, key, !gen.empty());
    if (gen.empty()) {
        fprintf(stderr, "kernel_gen: unsupported q4 spec for %s\n", key.c_str());
        abort();
    }
    return gen;
}
#include "shaders/shaders.h"
#include "core/xformat.h"

#include <string>

using std::string;
using std::to_string;

// VC4 (needs_finish()) silently miscompiles K>=2 loop stripping on
// 1-value-per-texel activations (e.g. I24_1 used by RWKV_GPU=1, where X4Q
// expands to 4 texture2D fetches and 12 int() casts per step -> 10 fetches per
// K=2 iteration, corrupting matvec output while passing the zero-texel
// selftest).  Clamp to K=1 on VC4 when x_per_texel(act) == 1 unless
// MV_LOOP_STRIP is explicitly set.
static int mv_strip_k_for(bool vc4, XFormat act) {
        if (vc4 && x_per_texel(act) == 1 && !getenv("MV_LOOP_STRIP")) return 1;
        return mv_strip_k();
}

GLuint GPU::x_q8(int rows, int cols, bool wrow){
        KMatvec s = kg_q8_single_row(rows, cols, proj_fmt_, wrow);
        s.act = act_fmt_;
        s.strip = mv_strip_k_for(needs_finish(), act_fmt_);
        std::string key = "xq8_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + "_" + x_format_name(proj_fmt_) +
                          (wrow ? "_wr" : "");
        return x_prog(key, mv_gen_hard(s, key));
    }

GLuint GPU::x_t3(const Mat& m, bool wrow){
        const int th = m.t3_tile_h > 0 ? m.t3_tile_h : m.rows;
        const int tiles = m.t3_tile_h > 0 ? m.t3_tiles() : 1;
        if (getenv("T3_GEOM"))
                fprintf(stderr, "T3GEOM mv rows=%d cols=%d tile_h=%d th=%d tiles=%d\n",
                        m.rows, m.cols, m.t3_tile_h, th, tiles);
        const int strip = mv_strip_k_for(needs_finish(), act_fmt_);
        uint64_t k = key64(0x52000001ull, (uint64_t)(uint32_t)m.rows);
        k = key64(k, (uint64_t)(uint32_t)m.cols);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)(uint32_t)proj_fmt_);
        k = key64(k, (uint64_t)wrow);
        k = key64(k, (uint64_t)(uint32_t)th);
        k = key64(k, (uint64_t)(uint32_t)tiles);
        k = key64(k, (uint64_t)(uint32_t)strip);
        auto make_key = [&]{
                return "xt3_" + to_string(m.rows) + "_" + to_string(m.cols) + "_" +
                       x_format_name(act_fmt_) + "_" + x_format_name(proj_fmt_) + "_" +
                       to_string(th) + (wrow ? "_wr" : "");
        };
        return x_prog_cached(k, make_key, [&]{
                KMatvec s = kg_t3_row(m.rows, m.cols, act_fmt_, proj_fmt_, wrow, th, tiles);
                s.strip = strip;
                std::string key = make_key();
                return mv_gen(s, key, matvec_t3(m.rows, m.cols, act_fmt_, proj_fmt_, wrow, th, tiles));
        });
    }

GLuint GPU::x_t3_add(const Mat& m, XFormat xf, XFormat rf, bool wrow){
        const int th = m.t3_tile_h > 0 ? m.t3_tile_h : m.rows;
        const int tiles = m.t3_tile_h > 0 ? m.t3_tiles() : 1;
        const int strip = mv_strip_k_for(needs_finish(), xf);
        uint64_t k = key64(0x52000002ull, (uint64_t)(uint32_t)m.rows);
        k = key64(k, (uint64_t)(uint32_t)m.cols);
        k = key64(k, (uint64_t)(uint32_t)xf);
        k = key64(k, (uint64_t)(uint32_t)rf);
        k = key64(k, (uint64_t)(uint32_t)res_fmt_);
        k = key64(k, (uint64_t)wrow);
        k = key64(k, (uint64_t)(uint32_t)th);
        k = key64(k, (uint64_t)(uint32_t)tiles);
        k = key64(k, (uint64_t)(uint32_t)strip);
        auto make_key = [&]{
                return "xt3a_" + to_string(m.rows) + "_" + to_string(m.cols) + "_" +
                       x_format_name(xf) + "_" + x_format_name(rf) + "_" +
                       x_format_name(res_fmt_) + "_" + to_string(th) + (wrow ? "_wr" : "");
        };
        return x_prog_cached(k, make_key, [&]{
                KMatvec s = kg_t3_add(m.rows, m.cols, xf, rf, res_fmt_, wrow, th, tiles);
                s.strip = strip;
                std::string key = make_key();
                return mv_gen(s, key, matvec_t3_add(m.rows, m.cols, xf, rf, res_fmt_, wrow, th, tiles));
        });
    }

GLuint GPU::x_q6(int rows, int cols, bool wrow){
        return x_prog("xq6_" + to_string(rows) + "_" + to_string(cols) + "_" +
                      x_format_name(act_fmt_) + "_" + x_format_name(proj_fmt_) +
                      (wrow ? "_wr" : ""),
                      matvec_q6(rows, cols, act_fmt_, proj_fmt_, wrow));
    }

GLuint GPU::x_q8_pair(int rows, int cols, bool wrow){
        return x_prog("xq8p_" + to_string(rows) + "_" + to_string(cols) + "_" + x_format_name(act_fmt_) +
                      (wrow ? "_wr" : ""),
                      matvec_q8_pair(rows, cols, act_fmt_, wrow));
    }

GLuint GPU::x_q8_pair_swiglu(int rows, int cols, bool wrow, int hs, bool h2){
        // Inline I16_2 decode is the default; FFN_SW_INLINE=0 restores the
        // generic X4Q form in the same binary, so both can be A/B-ed
        // interleaved on one binary.
        const char* v = getenv("FFN_SW_INLINE");
        const bool inl = !(v && strcmp(v, "0") == 0);
        const int strip = mv_strip_k();
        const bool lean = mv_lean();
        uint64_t k = key64(0x52000003ull, (uint64_t)(uint32_t)rows);
        k = key64(k, (uint64_t)(uint32_t)cols);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)inl);
        k = key64(k, (uint64_t)wrow);
        k = key64(k, (uint64_t)(uint32_t)hs);
        k = key64(k, (uint64_t)(uint32_t)strip);
        k = key64(k, (uint64_t)lean);
        k = key64(k, (uint64_t)h2);
        auto make_key = [&]{
                return "xq8ps_" + to_string(rows) + "_" + to_string(cols) + "_" +
                       x_format_name(act_fmt_) + (inl ? "" : "_gen") + (wrow ? "_wr" : "") +
                       (hs ? "_h" + to_string(hs) : "") + (lean ? "_lean" : "") +
                       (h2 ? "_h2" : "");
        };
        return x_prog_cached(k, make_key, [&]{
                KMatvec s = kg_q8_pair_swiglu(rows, cols, wrow, hs);
                s.act = act_fmt_;
                s.inline_decode = inl;
                s.strip = strip;
                s.lean = lean;
                s.h2 = h2;
                std::string key = make_key();
                return mv_gen_hard(s, key);
        });
    }

GLuint GPU::x_q8_ffn_mulgate(int rows, int cols, bool wrow, bool batched_y){
        // The generator's since 2026-12-03: the two formats are still in the key
        // because the text embeds both (the projection store's decoder and the
        // activation's), and K=1 is the retired builder's text byte for byte.
        std::string key = "xq8mg_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + "_" + x_format_name(proj_fmt_) +
                          (wrow ? "_wr" : "") + (batched_y ? "_2d" : "");
        KMatvec s = kg_q8_ffn_mulgate(rows, cols, act_fmt_, proj_fmt_, wrow);
        s.batched_y = batched_y;
        return x_prog(key, mv_gen_k1(s, key));
    }

GLuint GPU::x_i16_ffn_mulgate(int rows, int cols, bool batched_y){
        std::string key = "xi16mg_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + "_" + x_format_name(proj_fmt_) +
                          (batched_y ? "_2d" : "");
        KMatvec s = kg_i16_ffn_mulgate(rows, cols, act_fmt_, proj_fmt_);
        s.batched_y = batched_y;
        return x_prog(key, mv_gen_k1(s, key));
    }

GLuint GPU::x_q4_ffn_mulgate(int rows, int cols, bool fmt4, bool batched_y){
        std::string key = string(fmt4 ? "xq4mg4_" : "xq4mg_") + to_string(rows) + "_" +
                          to_string(cols) + "_" + x_format_name(act_fmt_) + "_" +
                          x_format_name(proj_fmt_) + (batched_y ? "_2d" : "");
        KMatvec s = kg_q4_ffn_mulgate(rows, cols, act_fmt_, proj_fmt_, fmt4, gpu_q4_shift());
        s.batched_y = batched_y;
        return x_prog(key, mv_q4_gen(s, key));
    }

GLuint GPU::x_q8_pair_fused(int rows, int cols, bool wrow){
        const int strip = mv_strip_k();
        const bool lean = mv_lean();
        uint64_t k = key64(0x52000004ull, (uint64_t)(uint32_t)rows);
        k = key64(k, (uint64_t)(uint32_t)cols);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)wrow);
        k = key64(k, (uint64_t)(uint32_t)strip);
        k = key64(k, (uint64_t)lean);
        auto make_key = [&]{
                return "xq8pf_" + to_string(rows) + "_" + to_string(cols) + "_" +
                       x_format_name(act_fmt_) + (wrow ? "_wr" : "") +
                       (lean ? "_lean" : "");
        };
        return x_prog_cached(k, make_key, [&]{
                KMatvec s = kg_q8_pair_fused(rows, cols, wrow);
                s.act = act_fmt_;
                s.strip = strip;
                s.lean = lean;
                std::string key = make_key();
                return mv_gen_hard(s, key);
        });
    }

GLuint GPU::x_i4_pair(int rows, int cols){
        const bool shift = gpu_q4_shift();
        uint64_t k = key64(0x52000005ull, (uint64_t)(uint32_t)rows);
        k = key64(k, (uint64_t)(uint32_t)cols);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)shift);
        auto make_key = [&]{
                return "xi4p_" + to_string(rows) + "_" + to_string(cols) + "_" +
                       x_format_name(act_fmt_);
        };
        return x_prog_cached(k, make_key, [&]{
                std::string key = make_key();
                return mv_q4_gen(kg_q4_pair(rows, cols, act_fmt_, shift), key);
        });
    }

GLuint GPU::x_i4_pair_swiglu(int rows, int cols, int hs, bool fmt4, bool h2){
        const bool inl = q4_inline("gate");
        const bool shift = fmt4 ? false : gpu_q4_shift();
        uint64_t k = key64(0x52000006ull, (uint64_t)(uint32_t)rows);
        k = key64(k, (uint64_t)(uint32_t)cols);
        k = key64(k, (uint64_t)(uint32_t)hs);
        k = key64(k, (uint64_t)fmt4);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)inl);
        k = key64(k, (uint64_t)shift);
        k = key64(k, (uint64_t)h2);
        auto make_key = [&]{
                const string tail = string(inl ? "" : "_gen") + (hs ? "_h" + to_string(hs) : "") +
                                    (h2 ? "_h2" : "");
                return string(fmt4 ? "xi4ps4_" : "xi4ps_") + to_string(rows) + "_" +
                       to_string(cols) + "_" + x_format_name(act_fmt_) + tail;
        };
        return x_prog_cached(k, make_key, [&]{
                std::string key = make_key();
                KMatvec s = fmt4 ? kg_q4_pair_swiglu4(rows, cols, act_fmt_, inl, hs)
                                 : kg_q4_pair_swiglu(rows, cols, act_fmt_, inl, hs, shift);
                s.h2 = h2;
                return mv_q4_gen(s, key);
        });
    }

static bool t3_lean() {
    static const bool v = !env_zero("T3_LEAN");
    return v;
}
static int t3_dec_mode() {
    static const int v = [] {
        const char* s = getenv("T3_DEC");
        if (!s || !*s || strcmp(s, "xor") == 0) return 1;
        if (strcmp(s, "sh24") == 0) return 2;
        return 0;  // "sb" or anything else -> shipped signbit
    }();
    return v;
}
static int t3_strip_k() {
    static const int k = [] {
        const int v = env_int("T3_STRIP", 2);
        return v < 1 ? 1 : (v > 4 ? 4 : v);
    }();
    return k;
}

static int t3_ffn_strip_k() {
    static const int k = [] {
        const int v = env_int("T3_FFN_STRIP", 1);
        return v < 1 ? 1 : (v > 4 ? 4 : v);
    }();
    return k;
}

GLuint GPU::x_t3_pair_swiglu(const Mat& w1, bool wrow, int hs, bool h2){
        const int th = w1.t3_tile_h > 0 ? w1.t3_tile_h : (w1.rows + 1) / 2;
        const int tiles = w1.t3_tiles();
        const bool lean = t3_lean();
        const int dec = t3_dec_mode();
        const int strip = t3_ffn_strip_k();
        uint64_t k = key64(0x52000077ull, (uint64_t)(uint32_t)w1.rows);
        k = key64(k, (uint64_t)(uint32_t)w1.cols);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)wrow);
        k = key64(k, (uint64_t)(uint32_t)hs);
        k = key64(k, (uint64_t)(uint32_t)th);
        k = key64(k, (uint64_t)(uint32_t)tiles);
        k = key64(k, (uint64_t)lean);
        k = key64(k, (uint64_t)(uint32_t)dec);
        k = key64(k, (uint64_t)(uint32_t)strip);
        k = key64(k, (uint64_t)h2);
        auto make_key = [&]{
                return "xt3ps_" + to_string(w1.rows) + "_" + to_string(w1.cols) + "_" +
                       x_format_name(act_fmt_) + "_" + to_string(th) + (wrow ? "_wr" : "") +
                       (hs ? "_h" + to_string(hs) : "") +
                       (lean ? "_l" : "") + (dec ? "_d" + to_string(dec) : "") +
                       (h2 ? "_h2" : "");
        };
        return x_prog_cached(k, make_key, [&]{
                std::string key = make_key();
                KMatvec s = kg_t3_pair_swiglu(w1.rows, w1.cols, act_fmt_, wrow, hs, th, tiles);
                s.t3_lean = lean;
                s.t3_dec = dec;
                s.strip = strip;
                s.h2 = h2;
                return mv_gen_hard(s, key);
        });
    }

GLuint GPU::x_t3_pair_swiglu_2d(const Mat& w1, bool wrow, int hs){
        const int th = w1.t3_tile_h > 0 ? w1.t3_tile_h : (w1.rows + 1) / 2;
        const int tiles = w1.t3_tiles();
        KMatvec s = kg_t3_pair_swiglu(w1.rows, w1.cols, act_fmt_, wrow, hs, th, tiles);
        s.batched_y = true;
        s.t3_lean = t3_lean();
        s.t3_dec = t3_dec_mode();
        s.strip = t3_ffn_strip_k();
        std::string key = "xt3ps_2d_" + to_string(w1.rows) + "_" + to_string(w1.cols) + "_" +
                          x_format_name(act_fmt_) + "_" + to_string(th) + (wrow ? "_wr" : "") +
                          (hs ? "_h" + to_string(hs) : "") +
                          (s.t3_lean ? "_l" : "") + (s.t3_dec ? "_d" + to_string(s.t3_dec) : "");
        return x_prog(key, mv_gen_hard(s, key));
}

GLuint GPU::x_t3_pair(const Mat& m, bool wrow){
        const int th = m.t3_tile_h > 0 ? m.t3_tile_h : (m.rows + 1) / 2;
        const int tiles = m.t3_tiles();
        const bool lean = t3_lean();
        const int dec = t3_dec_mode();
        const int strip = t3_strip_k();
        uint64_t k = key64(0x52000007ull, (uint64_t)(uint32_t)m.rows);
        k = key64(k, (uint64_t)(uint32_t)m.cols);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)wrow);
        k = key64(k, (uint64_t)(uint32_t)th);
        k = key64(k, (uint64_t)(uint32_t)tiles);
        k = key64(k, (uint64_t)lean);
        k = key64(k, (uint64_t)(uint32_t)dec);
        k = key64(k, (uint64_t)(uint32_t)strip);
        auto make_key = [&]{
                return "xt3p_" + to_string(m.rows) + "_" + to_string(m.cols) + "_" +
                       x_format_name(act_fmt_) + "_" + to_string(th) + (wrow ? "_wr" : "") +
                       (lean ? "_l" : "") + (dec ? "_d" + to_string(dec) : "");
        };
        return x_prog_cached(k, make_key, [&]{
                std::string key = make_key();
                KMatvec s = kg_t3_pair(m.rows, m.cols, act_fmt_, wrow, th, tiles);
                s.t3_lean = lean;
                s.t3_dec = dec;
                s.strip = strip;
                return mv_gen_hard(s, key);
        });
    }

GLuint GPU::x_t3_add_pair(const Mat& m, XFormat xf, XFormat rf, bool wrow, bool h2, bool x_h2){
        const int th = m.t3_tile_h > 0 ? m.t3_tile_h : (m.rows + 1) / 2;
        const int tiles = m.t3_tiles();
        const bool lean = t3_lean();
        const int dec = t3_dec_mode();
        const int strip = t3_strip_k();
        uint64_t k = key64(0x52000008ull, (uint64_t)(uint32_t)m.rows);
        k = key64(k, (uint64_t)(uint32_t)m.cols);
        k = key64(k, (uint64_t)(uint32_t)xf);
        k = key64(k, (uint64_t)(uint32_t)rf);
        k = key64(k, (uint64_t)(uint32_t)res_fmt_);
        k = key64(k, (uint64_t)wrow);
        k = key64(k, (uint64_t)(uint32_t)th);
        k = key64(k, (uint64_t)(uint32_t)tiles);
        k = key64(k, (uint64_t)lean);
        k = key64(k, (uint64_t)(uint32_t)dec);
        k = key64(k, (uint64_t)(uint32_t)strip);
        k = key64(k, (uint64_t)h2);
        k = key64(k, (uint64_t)x_h2);
        auto make_key = [&]{
                return "xt3ap_" + to_string(m.rows) + "_" + to_string(m.cols) + "_" +
                       x_format_name(xf) + "_" + x_format_name(rf) + "_" +
                       x_format_name(res_fmt_) + "_" + to_string(th) + (wrow ? "_wr" : "") +
                       (lean ? "_l" : "") + (dec ? "_d" + to_string(dec) : "") +
                       (h2 ? "_h2" : "") + (x_h2 ? "_xh2" : "");
        };
        return x_prog_cached(k, make_key, [&]{
                std::string key = make_key();
                KMatvec s = kg_t3_add_pair(m.rows, m.cols, xf, rf, res_fmt_, wrow, th, tiles);
                s.t3_lean = lean;
                s.t3_dec = dec;
                s.strip = strip;
                s.h2 = h2;
                s.x_h2 = x_h2;
                return mv_gen_hard(s, key);
        });
    }

GLuint GPU::x_q8_add(int rows, int cols, XFormat xf, XFormat rf, bool wrow, bool h2, bool x_h2){
        // `rf` is the base's format; the store is always the residual's.
        const int strip = mv_strip_k_for(needs_finish(), xf);
        // On VC4 (needs_finish()), single-row lean Q8Add fits in <=16 registers
        // and Mesa compiles it two-threaded (thrsw), hitting the vc4_qpu_schedule.c
        // mov tmu0_s -> thrsw -> load_tmu0 bug (docs/engine-internals.md) that
        // non-deterministically corrupts 8-pixel wavefronts. Keep Q8Add non-lean
        // on VC4 so it stays single-threaded.
        const bool lean = mv_lean() && !needs_finish() && xf == XFormat::I16_2 &&
                          rf == XFormat::I24_1 && res_fmt_ == XFormat::I24_1;
        uint64_t k = key64(0x5200001eull, (uint64_t)(uint32_t)rows);
        k = key64(k, (uint64_t)(uint32_t)cols);
        k = key64(k, (uint64_t)(uint32_t)xf);
        k = key64(k, (uint64_t)(uint32_t)rf);
        k = key64(k, (uint64_t)(uint32_t)res_fmt_);
        k = key64(k, (uint64_t)wrow);
        k = key64(k, (uint64_t)(uint32_t)strip);
        k = key64(k, (uint64_t)lean);
        k = key64(k, (uint64_t)h2);
        k = key64(k, (uint64_t)x_h2);
        auto make_key = [&]{
                return "xq8a_" + to_string(rows) + "_" + to_string(cols) + "_" +
                       x_format_name(xf) + "_" + x_format_name(rf) + "_" +
                       x_format_name(res_fmt_) + (wrow ? "_wr" : "") +
                       (lean ? "_lean" : "") + (h2 ? "_h2" : "") + (x_h2 ? "_xh2" : "");
        };
        return x_prog_cached(k, make_key, [&]{
                KMatvec s = kg_q8_add(rows, cols, wrow);
                s.act = xf;
                s.res = rf;
                s.out = res_fmt_;
                s.strip = strip;
                s.lean = lean;
                s.h2 = h2;
                s.x_h2 = x_h2;
                std::string key = make_key();
                return mv_gen_hard(s, key);
        });
    }

GLuint GPU::x_q8_add_xrow(int rows, int cols, XFormat xf, bool wrow){
        KMatvec s = kg_q8_add_xrow(rows, cols, wrow);
        s.act = xf;
        s.res = res_fmt_;
        s.out = res_fmt_;
        s.strip = mv_strip_k_for(needs_finish(), xf);
        std::string key = "xq8ax_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(xf) + "_" + x_format_name(res_fmt_) +
                          (wrow ? "_wr" : "");
        return x_prog(key, mv_gen_hard(s, key));
}

GLuint GPU::x_q8_add_pair_xrow(int rows, int cols, XFormat xf, bool wrow){
        KMatvec s = kg_q8_add_pair(rows, cols, wrow, /*bias=*/false, "xr");
        s.act = xf;
        s.res = res_fmt_;
        s.out = res_fmt_;
        s.strip = mv_strip_k();
        s.lean = mv_lean();
        std::string key = "xq8apx_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(xf) + "_" + x_format_name(res_fmt_) +
                          (wrow ? "_wr" : "") + (s.lean ? "_lean" : "");
        // The pair family has no wrow form (a row pair reads wsr2), so a wrow
        // pair spec is refused here instead of reusing the single-row context
        // kernel's text; the reachable arm has wrow = false.
        return x_prog(key, mv_gen_hard(s, key));
}

GLuint GPU::x_q8_add_pair(int rows, int cols, XFormat xf, XFormat rf, bool wrow, bool bias){
        // The inline I16_2 decode is the default; Q8AP_INLINE=0 restores the
        // generic X4Q form in the same binary, so the two can be A/B-ed
        // interleaved without a second build.
        const char* v = getenv("Q8AP_INLINE");
        const bool inl = !(v && strcmp(v, "0") == 0);
        const int strip = mv_strip_k();
        const bool lean = mv_lean();
        uint64_t k = key64(0x51000001ull, (uint64_t)(uint32_t)rows);
        k = key64(k, (uint64_t)(uint32_t)cols);
        k = key64(k, (uint64_t)(uint32_t)xf);
        k = key64(k, (uint64_t)(uint32_t)rf);
        k = key64(k, (uint64_t)(uint32_t)res_fmt_);
        k = key64(k, (uint64_t)inl);
        k = key64(k, (uint64_t)wrow);
        k = key64(k, (uint64_t)bias);
        k = key64(k, (uint64_t)(uint32_t)strip);
        k = key64(k, (uint64_t)lean);
        auto make_key = [&]{
                return "xq8ap_" + to_string(rows) + "_" + to_string(cols) + "_" +
                       x_format_name(xf) + "_" + x_format_name(rf) + (inl ? "" : "_gen") +
                       (wrow ? "_wr" : "") + (bias ? "_b" : "") +
                       (res_fmt_ == XFormat::I16_2
                            ? std::string()
                            : std::string("_") + x_format_name(res_fmt_)) +
                       (lean ? "_lean" : "");
        };
        return x_prog_cached(k, make_key, [&]{
                KMatvec s = kg_q8_add_pair(rows, cols, wrow, bias);
                s.act = xf;
                s.res = rf;
                s.out = res_fmt_;
                s.inline_decode = inl;
                s.strip = strip;
                s.lean = lean;
                std::string key = make_key();
                return mv_gen_hard(s, key);
        });
    }

GLuint GPU::x_i4_add_pair(int rows, int cols, XFormat xf, XFormat rf, bool fmt4){
        const bool inl = q4_inline("w2");
        const bool shift = fmt4 ? false : gpu_q4_shift();
        uint64_t k = key64(0x52000009ull, (uint64_t)(uint32_t)rows);
        k = key64(k, (uint64_t)(uint32_t)cols);
        k = key64(k, (uint64_t)(uint32_t)xf);
        k = key64(k, (uint64_t)(uint32_t)rf);
        k = key64(k, (uint64_t)(uint32_t)res_fmt_);
        k = key64(k, (uint64_t)fmt4);
        k = key64(k, (uint64_t)inl);
        k = key64(k, (uint64_t)shift);
        auto make_key = [&]{
                return string(fmt4 ? "xi4ap4_" : "xi4ap_") + to_string(rows) + "_" +
                       to_string(cols) + "_" + x_format_name(xf) + "_" +
                       x_format_name(rf) + "_" + x_format_name(res_fmt_) +
                       (inl ? "" : "_gen");
        };
        return x_prog_cached(k, make_key, [&]{
                std::string key = make_key();
                KMatvec s = fmt4 ? kg_q4_add_pair4(rows, cols, xf, rf, res_fmt_, inl)
                                 : kg_q4_add_pair(rows, cols, xf, rf, res_fmt_, inl, shift);
                return mv_q4_gen(s, key);
        });
    }

GLuint GPU::x_i16(int rows, int cols){
        KMatvec s = kg_i16_row(rows, cols, act_fmt_, proj_fmt_);
        s.strip = mv_strip_k_for(needs_finish(), act_fmt_);
        std::string key = "xi16_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + "_" + x_format_name(proj_fmt_);
        return x_prog(key, mv_gen_hard(s, key));
    }

GLuint GPU::x_i16_add(int rows, int cols, XFormat xf, XFormat rf){
        KMatvec s = kg_i16_add(rows, cols, xf, rf, res_fmt_);
        s.strip = mv_strip_k_for(needs_finish(), xf);
        std::string key = "xi16a_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(xf) + "_" + x_format_name(rf) + "_" +
                          x_format_name(res_fmt_);
        return x_prog(key, mv_gen_hard(s, key));
    }

GLuint GPU::x_i4(int rows, int cols, bool fmt4){
        const bool inl = q4_inline("qkv");
        const int strip = fmt4 ? 0 : mv_strip_k_for(needs_finish(), act_fmt_);
        const bool shift = fmt4 ? false : gpu_q4_shift();
        uint64_t k = key64(0x5200000aull, (uint64_t)(uint32_t)rows);
        k = key64(k, (uint64_t)(uint32_t)cols);
        k = key64(k, (uint64_t)fmt4);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)(uint32_t)proj_fmt_);
        k = key64(k, (uint64_t)inl);
        k = key64(k, (uint64_t)(uint32_t)strip);
        k = key64(k, (uint64_t)shift);
        auto make_key = [&]{
                return string(fmt4 ? "xi44_" : "xi4_") + to_string(rows) + "_" +
                       to_string(cols) + "_" + x_format_name(act_fmt_) + "_" +
                       x_format_name(proj_fmt_) + (inl ? "" : "_gen");
        };
        return x_prog_cached(k, make_key, [&]{
                std::string key = make_key();
                if (fmt4) {
                        KMatvec s = kg_q4_row4(rows, cols, act_fmt_, proj_fmt_, inl);
                        return mv_q4_gen(s, key);
                }
                KMatvec s = kg_q4_row(rows, cols, act_fmt_, proj_fmt_, inl, shift);
                s.strip = strip;
                return mv_gen_hard(s, key);
        });
    }

GLuint GPU::x_i4_add(int rows, int cols, XFormat xf, XFormat rf, bool fmt4, bool h2, bool x_h2){
        const int strip = fmt4 ? 0 : mv_strip_k_for(needs_finish(), xf);
        const bool shift = fmt4 ? false : gpu_q4_shift();
        const bool lean = fmt4 && q4_lean() && (xf == XFormat::I16_2 || xf == XFormat::F32);
        uint64_t k = key64(0x5200000bull, (uint64_t)(uint32_t)rows);
        k = key64(k, (uint64_t)(uint32_t)cols);
        k = key64(k, (uint64_t)(uint32_t)xf);
        k = key64(k, (uint64_t)(uint32_t)rf);
        k = key64(k, (uint64_t)(uint32_t)res_fmt_);
        k = key64(k, (uint64_t)fmt4);
        k = key64(k, (uint64_t)(uint32_t)strip);
        k = key64(k, (uint64_t)shift);
        k = key64(k, (uint64_t)lean);
        k = key64(k, (uint64_t)h2);
        k = key64(k, (uint64_t)x_h2);
        auto make_key = [&]{
                return string(fmt4 ? "xi4a4_" : "xi4a_") + to_string(rows) + "_" +
                       to_string(cols) + "_" + x_format_name(xf) + "_" +
                       x_format_name(rf) + "_" + x_format_name(res_fmt_) +
                       (lean ? "_lean" : "") + (h2 ? "_h2" : "") + (x_h2 ? "_xh2" : "");
        };
        return x_prog_cached(k, make_key, [&]{
                std::string key = make_key();
                if (fmt4) {
                        if (lean || h2 || x_h2) {
                                KMatvec s = kg_q4_add4(rows, cols, xf, rf, res_fmt_);
                                s.h2 = h2;
                                s.x_h2 = x_h2;
                                return mv_q4_gen(s, key);
                        }
                        return matvec_i4_add_4x4(rows, cols, xf, rf, res_fmt_);
                }
                KMatvec s = kg_q4_add(rows, cols, xf, rf, res_fmt_, shift);
                s.strip = strip;
                return mv_gen_hard(s, key);
        });
    }

GLuint GPU::x_swiglu_pair(int hidden, int hs){
        return x_prog("xswp_" + to_string(hidden) + "_" + x_format_name(ffn_fmt_) +
                          (hs ? "_h" + to_string(hs) : ""),
                      swiglu_pair(hidden, ffn_fmt_, hs));
    }

GLuint GPU::x_swiglu_2row(int hidden, int hs){
        return x_prog("xsw2_" + to_string(hidden) + "_" + x_format_name(ffn_fmt_) +
                          (hs ? "_h" + to_string(hs) : "") +
                          (proj_fmt_ == XFormat::F32 ? "_pf32" : ""),
                      ::swiglu_2row(hidden, ffn_fmt_, hs, proj_fmt_));
    }

GLuint GPU::x_swiglu(int hidden, bool fused, int hs){
        return x_prog(string("xsw_") + (fused ? "f_" : "s_") + to_string(hidden) + "_" +
                          x_format_name(ffn_fmt_) + (hs ? "_h" + to_string(hs) : "") +
                          (proj_fmt_ == XFormat::F32 ? "_pf32" : ""),
                      swiglu(hidden, fused, ffn_fmt_, hs, proj_fmt_));
    }

GLuint GPU::x_rms_split(){
        const bool rh2 = res_h2_ && (res_fmt_ == XFormat::I16_2 || res_fmt_ == XFormat::I24_1);
        const bool rf32 = rms_store_format() == XFormat::F32;
        uint64_t k = key64(0x5200000cull, (uint64_t)(uint32_t)att_dim_);
        k = key64(k, (uint64_t)(uint32_t)res_fmt_);
        k = key64(k, (uint64_t)rh2);
        if (rf32) k = key64(k, 1ull);
        return x_prog_cached(k,
            [&]{ return "xrmss_" + to_string(att_dim_) + "_" + x_format_name(res_fmt_) +
                        (rh2 ? "_h2" : "") + (rf32 ? "_rf32" : ""); },
            [&]{ return rms_stats_split(att_dim_, res_fmt_, rh2); });
    }

GLuint GPU::x_rms_reduce(){
        const bool rf32 = rms_store_format() == XFormat::F32;
        const uint64_t k = rf32 ? key64(0x5200000dull, 1ull) : 0x5200000dull;
        return x_prog_cached(k,
            [&]{ return std::string(rf32 ? "xrmsr_rf32" : "xrmsr"); },
            []{ return rms_stats_reduce(); });
}

GLuint GPU::x_rms_norm(bool use_eps_uniform){
        const bool fused = rms_fused() && act_fmt_ != XFormat::I8_4;
        const bool rh2 = res_h2_ && (res_fmt_ == XFormat::I16_2 || res_fmt_ == XFormat::I24_1) &&
                         act_fmt_ == XFormat::I16_2;
        const bool rf32 = rms_store_format() == XFormat::F32;
        uint64_t k = key64(0x5200000eull, (uint64_t)(uint32_t)att_dim_);
        k = key64(k, (uint64_t)(uint32_t)res_fmt_);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)fused);
        k = key64(k, (uint64_t)use_eps_uniform);
        k = key64(k, (uint64_t)rh2);
        if (rf32) k = key64(k, 1ull);
        return x_prog_cached(k,
            [&]{ return "xrmsn_" + to_string(att_dim_) + "_" + x_format_name(res_fmt_) + "_" +
                        x_format_name(act_fmt_) + (fused ? "_f" : "") +
                        (use_eps_uniform ? "_e" : "") + (rh2 ? "_h2" : "") +
                        (rf32 ? "_rf32" : ""); },
            [&]{ return rms_norm(att_dim_, res_fmt_, act_fmt_, fused, use_eps_uniform, rh2); });
    }

// Long context: one program a segment.  The key carries `segk` because the
// program text does (`SEGK`), and the program cache validates the text hash on
// every hit -- a shared key with two texts is the swap bug this cache already
// paid for once (docs/swap-drift.md).  segk == 0 keeps the shipped key, so the
// digest table and the cache behaviour do not move for a one-segment session.
static string seg_suffix(int k) { return k > 0 ? "_s" + to_string(k) : string(); }

GLuint GPU::x_v(int segk, bool accumulate){
        AttnConfig c = att_cfg(segk, accumulate);
        uint64_t k = key64(0x9e3779b97f4a7c15ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)(uint32_t)segk);
        k = key64(k, (uint64_t)accumulate);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        k = key64(k, (uint64_t)(uint32_t)c.qbatch);
        k = key64(k, (uint64_t)c.stats_batched);
        k = key64(k, (uint64_t)(uint32_t)c.stats_rows);
        k = key64(k, (uint64_t)c.v_batch);
        if (c.head_gate) k = key64(k, c.head_gate_fused ? (c.qkv_pair ? 3ull : 2ull) : 1ull);
        return x_prog_cached(k,
            [&]{ return "xv_" + to_string(att_dim_) + "_" + x_format_name(act_fmt_) +
                        seg_suffix(segk) + (accumulate ? "_add" : "") +
                        (c.head_gate ? (c.head_gate_fused ? (c.qkv_pair ? "_hgfp" : "_hgf") : "_hg") : ""); },
            [&]{ return ::att_v(c, act_fmt_); });
    }

GLuint GPU::x_v_fold(int n, bool accumulate, bool p2d){
        AttnConfig c = att_cfg();
        // Under p2d the partials are a plane and the fold reads the row from
        // gl_FragCoord.y (PREFILL_2D on a segmented session): a different text,
        // so a different key and name.
        c.p2d = p2d;
        uint64_t k = key64(0x9e3779b97f4a7c15ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)(uint32_t)n);
        k = key64(k, (uint64_t)accumulate);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        k = key64(k, (uint64_t)p2d);
        return x_prog_cached(k,
            [&]{ return "xvf_" + to_string(att_dim_) + "_" + x_format_name(act_fmt_) +
                        "_" + to_string(n) + (p2d ? "_2d" : "") +
                        (accumulate ? "_add" : ""); },
            [&]{ return att_v_fold_shader(c, act_fmt_, n, accumulate); });
    }

// ROW2 (init_attention): the qkv plane is two rows deep, pair p at (p/2, p&1).
// The target's height is the layout's single source of truth -- every program
// that samples it needs the other address, and the program key carries "_r2"
// because the text differs.  Every other construction (the prefill batch
// plane, the v5 bias front, the unpaired store) leaves the height at 1 and
// keeps the shipped text.

GLuint GPU::x_kv_rope(int segk, bool vmix){
        AttnConfig c = att_cfg(segk);
        c.value_mix = vmix;
        uint64_t k = key64(0x9e3779b97f4a7c15ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)(uint32_t)segk);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        k = key64(k, (uint64_t)c.qk_norm);
        k = key64(k, (uint64_t)(uint32_t)c.kv.texels);
        k = key64(k, (uint64_t)(uint32_t)c.kv.bits);
        k = key64(k, (uint64_t)(uint32_t)c.kv.codec);
        k = key64(k, (uint64_t)c.kv.vstep);
        if (vmix) k = key64(k, 1ull);
        return x_prog_cached(k,
            [&]{ return "xkv" + seg_suffix(segk) + (vmix ? "_vm" : ""); },
            [&]{ return att_kv_rope(c); });
    }

GLuint GPU::x_vscale(){
        AttnConfig c = att_cfg();
        uint64_t k = key64(0x9e3779b97f4a7c15ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        k = key64(k, (uint64_t)c.qk_norm);
        k = key64(k, (uint64_t)(uint32_t)c.kv.texels);
        k = key64(k, (uint64_t)(uint32_t)c.kv.bits);
        k = key64(k, (uint64_t)(uint32_t)c.kv.codec);
        k = key64(k, (uint64_t)c.kv.vstep);
        return x_prog_cached(k,
            [&]{ return std::string("xvscale") + ""; },
            [&]{ return ::att_vscale(c); });
    }

GLuint GPU::x_qnorm(){
        AttnConfig c = att_cfg();
        uint64_t k = key64(0x9e3779b97f4a7c15ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        k = key64(k, (uint64_t)c.qk_norm);
        return x_prog_cached(k,
            [&]{ return std::string("xqn") + ""; },
            [&]{ return att_qnorm_scale(c); });
    }

GLuint GPU::x_qrot(int segk){
        AttnConfig c = att_cfg(segk);
        uint64_t k = key64(0x9e3779b97f4a7c15ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)(uint32_t)segk);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        k = key64(k, (uint64_t)c.qk_norm);
        return x_prog_cached(k,
            [&]{ return "xqr" + seg_suffix(segk) + ""; },
            [&]{ return att_qrot(c); });
    }

GLuint GPU::x_score(int segk, bool q_from_qkv){
        AttnConfig c = att_cfg(segk);
        c.q_from_qkv = q_from_qkv;
        // The Q values live at the head of the projection's own target, whose
        // width is the qkv pair count (1536 rows -> 768), not dim/2.  Under
        // ROW2 that width is rows/4, which for kv_dim == dim/2 equals dim/2 --
        // so the height, not the width, says whether this target is the Q plane.
        c.q_width = q_from_qkv ? qkv_target_.w : c.dim / 2;
        uint64_t k = key64(0x9e3779b97f4a7c15ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)(uint32_t)segk);
        k = key64(k, (uint64_t)q_from_qkv);
        k = key64(k, (uint64_t)(uint32_t)c.q_width);
        k = key64(k, (uint64_t)(uint32_t)c.q_rows);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        k = key64(k, (uint64_t)c.qk_norm);
        return x_prog_cached(k,
            [&]{ return "xsc" + seg_suffix(segk) + (q_from_qkv ? "_qkvq" : "") +
                        ""; },
            [&]{ return att_score(c); });
    }

GLuint GPU::x_stats(int segk){
        AttnConfig c = att_cfg(segk);
        uint64_t k = key64(0x9e3779b97f4a7c15ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)(uint32_t)segk);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        return x_prog_cached(k,
            [&]{ return "xst" + seg_suffix(segk); },
            [&]{ return ::att_stats(c); });
    }

// The qbatch variants bake n into the shader text (QB) and take the position's
// row offset qrow0 as a uniform; the serial getters above stay qbatch = 1.
// A key is not a program: `causal` and `rope_none` both change the emitted
// text, so two modes that share a key get the first one's program for ever.  The
// encoder runs `xscb_<n>` bidirectionally and the decode loop asks for the same
// n, causal -- and got the encoder's text ("uniform 'pos' not found", because
// the bidirectional build prunes it).  The dump's labels are the registry's, not
// these, so the name is free to grow.
GLuint GPU::x_score_batch(int n, bool q_from_qkv){
        AttnConfig c = att_cfg(); c.qbatch = n;
        c.q_from_qkv = q_from_qkv;
        c.q_width = q_from_qkv ? qkv_batch_.w : c.dim / 2;
        c.q_rows = q_from_qkv ? qkv_batch_.h : n;
        return x_prog("xscb_" + to_string(n) + (c.causal ? "_c" : "_bi") +
                          (c.rope_none ? "_nr" : "") +
                          (q_from_qkv ? "_qkvq" : ""), att_score(c));
}

GLuint GPU::x_kv_batch(int n){
        (void)n;
        AttnConfig c = att_cfg(); c.qkv_batch = true;
        return x_prog("xkvqb_" + to_string(kv_.texels) + "_" + to_string((int)kv_.codec) +
                          (c.rope_none ? "_nr" : ""), att_kv_rope(c));
}

GLuint GPU::x_stats_row(int n){
        AttnConfig c = att_cfg(); c.qbatch = n;
        return x_prog("xstr_" + to_string(n) + (c.causal ? "_c" : "_bi") +
                          (c.rope_none ? "_nr" : ""), ::att_stats(c));
}

GLuint GPU::x_stats_batch(int n){
        AttnConfig c = att_cfg(); c.qbatch = n;
        c.stats_batched = true;
        c.stats_rows = att_seq_;
        return x_prog("xstb_" + to_string(n) + (c.causal ? "_c" : "_bi") +
                          (c.rope_none ? "_nr" : ""), ::att_stats(c));
}

GLuint GPU::x_v_batch(int n){
        AttnConfig c = att_cfg(); c.qbatch = n;
        c.v_batch = true;
        c.stats_batched = true;
        c.stats_rows = att_seq_;
        return x_prog("xvb_" + to_string(n) + "_" + x_format_name(act_fmt_) +
                          (c.causal ? "_c" : "_bi") + (c.rope_none ? "_nr" : ""),
                      ::att_v(c, act_fmt_));
}

GLuint GPU::x_v_row(int n, bool stats_batched){
        AttnConfig c = att_cfg(); c.qbatch = n;
        c.stats_batched = stats_batched;
        c.stats_rows = att_seq_;
        return x_prog("xvr_" + to_string(n) + "_" + x_format_name(act_fmt_) +
                          (c.causal ? "_c" : "_bi") + (c.rope_none ? "_nr" : "") +
                          (stats_batched ? "_sb" : ""),
                      ::att_v(c, act_fmt_));
}

GLuint GPU::x_prob(){
        AttnConfig c = att_cfg();
        uint64_t k = key64(0x51000005ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        k = key64(k, (uint64_t)(uint32_t)c.kv.texels);
        k = key64(k, (uint64_t)(uint32_t)c.kv.bits);
        k = key64(k, (uint64_t)(uint32_t)c.kv.codec);
        return x_prog_cached(k,
            []{ return std::string("xpr"); },
            [&]{ return att_prob(c); });
}

GLuint GPU::x_top2_fast(int rows, int chunk){
        return x_prog("xt2f_" + to_string(rows) + "_" + to_string(chunk) + "_" +
                          x_format_name(proj_fmt_),
                      top2_fast(rows, chunk, proj_fmt_));
    }

GLuint GPU::x_top2(int rows, int chunk){
        return x_prog("xt2_" + to_string(rows) + "_" + to_string(chunk) + "_" +
                          x_format_name(proj_fmt_),
                      top2(rows, chunk, proj_fmt_));
    }

GLuint GPU::x_i4_pair_logits(int rows, int cols, bool fmt4, bool h2){
        const bool inl = q4_inline("w2");
        const bool shift = fmt4 ? false : gpu_q4_shift();
        uint64_t k = key64(0x5200007full, (uint64_t)(uint32_t)rows);
        k = key64(k, (uint64_t)(uint32_t)cols);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)fmt4);
        k = key64(k, (uint64_t)inl);
        k = key64(k, (uint64_t)shift);
        k = key64(k, (uint64_t)h2);
        auto make_key = [&]{
                return string(fmt4 ? "xi4pl4_" : "xi4pl_") + to_string(rows) + "_" +
                       to_string(cols) + "_" + x_format_name(act_fmt_) +
                       (inl ? "" : "_gen") + (h2 ? "_h2" : "");
        };
        return x_prog_cached(k, make_key, [&]{
                std::string key = make_key();
                KMatvec s = fmt4 ? kg_q4_pair_logits4(rows, cols, act_fmt_, inl)
                                 : kg_q4_pair_logits(rows, cols, act_fmt_, inl, shift);
                s.h2 = h2;
                return mv_q4_gen(s, key);
        });
    }

GLuint GPU::x_i4_pair_logits_2d(int rows, int cols, bool fmt4){
        const bool inl = q4_inline("w2");
        const bool shift = fmt4 ? false : gpu_q4_shift();
        uint64_t k = key64(0x52000080ull, (uint64_t)(uint32_t)rows);
        k = key64(k, (uint64_t)(uint32_t)cols);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)fmt4);
        k = key64(k, (uint64_t)inl);
        k = key64(k, (uint64_t)shift);
        auto make_key = [&]{
                return string(fmt4 ? "xi4pl4_2d_" : "xi4pl_2d_") + to_string(rows) + "_" +
                       to_string(cols) + "_" + x_format_name(act_fmt_) +
                       (inl ? "" : "_gen");
        };
        return x_prog_cached(k, make_key, [&]{
                const std::string key = make_key();
                KMatvec s = fmt4 ? kg_q4_pair_logits4(rows, cols, act_fmt_, inl)
                                 : kg_q4_pair_logits(rows, cols, act_fmt_, inl, shift);
                s.batched_y = true;
                return mv_q4_gen(s, key);
        });
    }

GLuint GPU::x_q8_pair_logits(int rows, int cols, bool wrow, bool h2){
        (void)env_flag("PROG_CACHE");   // retired probe: x_prog_cached is always on
        const int strip = mv_strip_k();
        const bool lean = mv_lean();
        uint64_t k = key64(0x51000002ull, (uint64_t)(uint32_t)rows);
        k = key64(k, (uint64_t)(uint32_t)cols);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)wrow);
        k = key64(k, (uint64_t)(uint32_t)strip);
        k = key64(k, (uint64_t)lean);
        k = key64(k, (uint64_t)h2);
        auto make_key = [&]{
                return "xq8pl_" + to_string(rows) + "_" + to_string(cols) + "_" +
                       x_format_name(act_fmt_) + (wrow ? "_wr" : "") +
                       (lean ? "_lean" : "") + (h2 ? "_h2" : "");
        };
        return x_prog_cached(k, make_key, [&]{
                KMatvec s = kg_q8_pair_logits(rows, cols, wrow);
                s.act = act_fmt_;
                s.strip = strip;
                s.lean = lean;
                s.h2 = h2;
                std::string key = make_key();
                return mv_gen_hard(s, key);
        });
    }

GLuint GPU::x_q8_triple_logits(int rows, int cols, bool wrow){
        KMatvec s = kg_q8_triple_logits(rows, cols, wrow);
        s.act = act_fmt_;
        s.strip = mv_strip_k();
        s.lean = mv_lean();
        // mv_gen_hard answers K=1 for a strip that does not divide the body and
        // aborts on a spec the emitter does not know; the caller's rule
        // (logits_r3_tile) is the same predicate as kg_supported's triple case,
        // so a refusal here is a defect in that rule and not a fallback.
        std::string key = "xq8t3_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + (wrow ? "_wr" : "") +
                          (s.lean ? "_lean" : "");
        return x_prog(key, mv_gen_hard(s, key));
    }

// QKV_R3: the triple family at the qkv front's strip.  The front is pinned to
// K=1 (x_q8_pair_logits_k1), and that is the only form the board's measurement
// covers: three rows a fragment at K=1 is 1.94 ms a 1536x768 tile against the
// pair's 2.72 (probes/three_lane_probe, draws mode).
GLuint GPU::x_q8_triple_logits_k1(int rows, int cols){
        KMatvec s = kg_q8_triple_logits(rows, cols, false);
        s.act = act_fmt_;
        s.strip = 1;
        s.lean = mv_lean();
        std::string key = "xq8t31_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + (s.lean ? "_lean" : "");
        return x_prog(key, mv_gen_hard(s, key));
}

GLuint GPU::x_q8_pair_logits_k1(int rows, int cols, bool wrow, bool bias){
        const bool lean = mv_lean();
        uint64_t k = key64(0x51000003ull, (uint64_t)(uint32_t)rows);
        k = key64(k, (uint64_t)(uint32_t)cols);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)wrow);
        k = key64(k, (uint64_t)bias);
        k = key64(k, (uint64_t)lean);
        auto make_key = [&]{
                return "xq8pl1_" + to_string(rows) + "_" + to_string(cols) + "_" +
                       x_format_name(act_fmt_) + (wrow ? "_wr" : "") +
                       (bias ? "_b" : "") + (lean ? "_lean" : "");
        };
        return x_prog_cached(k, make_key, [&]{
                KMatvec s = kg_q8_pair_logits(rows, cols, wrow, bias);
                s.act = act_fmt_;
                s.strip = 1;   // pinned: the qkv front keeps its K=1 text and pins
                s.lean = lean;
                std::string key = make_key();
                return mv_gen_hard(s, key);
        });
    }

GLuint GPU::x_q8_pair_swish_bias(int rows, int cols, bool wrow, bool batched_y){
        const int strip = mv_strip_k();
        const bool lean = mv_lean();
        uint64_t k = key64(0x51000004ull, (uint64_t)(uint32_t)rows);
        k = key64(k, (uint64_t)(uint32_t)cols);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)wrow);
        k = key64(k, (uint64_t)batched_y);
        k = key64(k, (uint64_t)(uint32_t)strip);
        k = key64(k, (uint64_t)lean);
        auto make_key = [&]{
                return "xq8psb_" + to_string(rows) + "_" + to_string(cols) + "_" +
                       x_format_name(act_fmt_) + (wrow ? "_wr" : "") +
                       (lean ? "_lean" : "") + (batched_y ? "_2d" : "");
        };
        return x_prog_cached(k, make_key, [&]{
                KMatvec s = kg_q8_pair_swish_bias(rows, cols, wrow);
                s.act = act_fmt_;
                s.strip = strip;
                s.lean = lean;
                s.batched_y = batched_y;
                std::string key = make_key();
                return mv_gen_hard(s, key);
        });
    }

// The FFN_MERGE families: two chunk loops in one main each, so the emitter has
// no strip axis for them and K=1 is the only form.  The keys are the ones the
// callers built themselves before the families were the generator's.
GLuint GPU::x_ffn_merged_swiglu(int n1, int n2, int cols, int hs, bool wrow){
        std::string key = "xq8psm_" + to_string(n1) + "_" + to_string(n2) + "_" +
                          to_string(cols) + "_" + x_format_name(ffn_fmt_) +
                          (hs ? "_h" + to_string(hs) : "") + (wrow ? "_wr" : "");
        return x_prog(key, mv_gen_k1(kg_q8_pair_swiglu_merged(n1, n2, cols, ffn_fmt_, hs, wrow), key));
}

GLuint GPU::x_matvec_add_merged(int rows, int cols_half, XFormat xf, bool wrow){
        std::string key = "xq8am_" + to_string(rows) + "_" + to_string(cols_half) + "_" +
                          x_format_name(xf) + "_" + x_format_name(res_fmt_) +
                          (wrow ? "_wr" : "");
        return x_prog(key, mv_gen_k1(kg_q8_add_pair_merged(rows, cols_half, xf, res_fmt_,
                                                        res_fmt_, wrow), key));
}

GLuint GPU::x_top2_fast_packed(int rows, int chunk){
        return x_prog("xt2fp_" + to_string(rows) + "_" + to_string(chunk), top2_fast_packed(rows, chunk));
    }

GLuint GPU::x_top2_packed(int rows, int chunk){
        return x_prog("xt2p_" + to_string(rows) + "_" + to_string(chunk), top2_packed(rows, chunk));
    }

GLuint GPU::x_top1_group(int n){
        return x_prog("xt1g_" + to_string(n), top1_group(n));
    }

GLuint GPU::x_top1_final(int groups){
        return x_prog("xt1f_" + to_string(groups), top1_final(groups));
    }

GLuint GPU::x_q8_batch(int rows, int cols, bool wrow){
        // The generator's since 2026-12-03: K=1 is the retired builder's text
        // byte for byte (test_kernel_gen pins every act/proj/wrow row), and the
        // strip is a measured arm, not this default.
        std::string key = "xq8b_" + std::to_string(rows) + "_" + std::to_string(cols) + "_" +
                          x_format_name(act_fmt_) + "_" + x_format_name(proj_fmt_) +
                          (wrow ? "_wr" : "");
        return x_prog(key, mv_gen_k1(kg_q8_batch(rows, cols, act_fmt_, proj_fmt_, wrow), key));
}

GLuint GPU::x_q4_batch(int rows, int cols, bool fmt4){
        const bool inl = q4_inline("qkv");
        const int strip = fmt4 ? 1 : mv_strip_k_for(needs_finish(), act_fmt_);
        const bool shift = fmt4 ? false : gpu_q4_shift();
        std::string key = std::string(fmt4 ? "xq4b4_" : "xq4b_") + std::to_string(rows) + "_" +
                          std::to_string(cols) + "_" + x_format_name(act_fmt_) + "_" +
                          x_format_name(proj_fmt_) + (inl ? "" : "_gen");
        KMatvec s = kg_q4_batch(rows, cols, act_fmt_, proj_fmt_, fmt4, inl, shift);
        s.strip = strip;
        return x_prog(key, mv_gen_hard(s, key));
}

static bool ffn_sw_inline() {
        static const bool v = !env_zero("FFN_SW_INLINE");
        return v;
}

static bool q8_ap_inline() {
        static const bool v = !env_zero("Q8AP_INLINE");
        return v;
}

GLuint GPU::x_q8_2d(int rows, int cols, bool wrow){
        KMatvec s = kg_q8_single_row(rows, cols, proj_fmt_, wrow);
        s.act = act_fmt_;
        s.strip = mv_strip_k_for(needs_finish(), act_fmt_);
        s.batched_y = true;
        std::string key = "xq8_2d_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + "_" + x_format_name(proj_fmt_) +
                          (wrow ? "_wr" : "");
        return x_prog(key, mv_gen_hard(s, key));
}

// The projection row family (i16 weights) over a W x H batch: a MoE router.
// The serial selector is the same spec with the height axis off, so this is a
// new axis and not a second kernel.
GLuint GPU::x_i16_2d(int rows, int cols, XFormat proj){
        KMatvec s = kg_i16_row(rows, cols, act_fmt_, proj);
        s.strip = mv_strip_k_for(needs_finish(), act_fmt_);
        s.batched_y = true;
        std::string key = "xi16_2d_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + "_" + x_format_name(proj);
        return x_prog(key, mv_gen_hard(s, key));
}

// Both q4 views, like the serial selector: the RGBA4 one the dense path's qkv
// carries and the packed nibble one a MoE container's keeps (the packer marks
// only the expert gate/up planes RGBA4).
GLuint GPU::x_i4_2d(int rows, int cols, bool fmt4){
        const bool inl = q4_inline("qkv");
        const string key = string(fmt4 ? "xi44_2d_" : "xi4_2d_") + to_string(rows) + "_" +
                           to_string(cols) + "_" + x_format_name(act_fmt_) + "_" +
                           x_format_name(proj_fmt_) + (inl ? "" : "_gen");
        if (fmt4) {
                KMatvec s = kg_q4_row4(rows, cols, act_fmt_, proj_fmt_, inl);
                s.batched_y = true;
                return x_prog(key, mv_q4_gen(s, key));
        }
        // The packed row takes the same emitter path as the serial one: K=2
        // (mv_strip_k) and no q4_lean, which is the *summation order* the serial
        // qkv accumulates in.  Matching the header but not the loop grouping
        // moved the q4 logits.
        KMatvec s = kg_q4_row(rows, cols, act_fmt_, proj_fmt_, inl, gpu_q4_shift());
        s.batched_y = true;
        s.strip = mv_strip_k_for(needs_finish(), act_fmt_);
        std::string k = key;
        return x_prog(k, mv_gen_hard(s, k));
}

GLuint GPU::x_q8_pair_logits_k1_2d(int rows, int cols, bool wrow, bool bias){
        KMatvec s = kg_q8_pair_logits(rows, cols, wrow, bias);
        s.act = act_fmt_;
        s.strip = 1;
        s.lean = mv_lean();
        s.batched_y = true;
        std::string key = "xq8pl1_2d_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + (wrow ? "_wr" : "") +
                          (bias ? "_b" : "") + (s.lean ? "_lean" : "");
        return x_prog(key, mv_gen_hard(s, key));
}

GLuint GPU::x_q8_pair_swiglu_2d(int rows, int cols, bool wrow, int hs){
        const bool inl = ffn_sw_inline();
        KMatvec s = kg_q8_pair_swiglu(rows, cols, wrow, hs);
        s.act = act_fmt_;
        s.inline_decode = inl;
        s.strip = mv_strip_k();
        s.lean = mv_lean();
        s.batched_y = true;
        std::string key = "xq8ps_2d_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + (inl ? "" : "_gen") + (wrow ? "_wr" : "") +
                          (hs ? "_h" + to_string(hs) : "") + (s.lean ? "_lean" : "");
        return x_prog(key, mv_gen_hard(s, key));
}

GLuint GPU::x_i4_pair_swiglu_2d(int rows, int cols, int hs, bool fmt4){
        if (!fmt4) {
                fprintf(stderr, "x_i4_pair_swiglu_2d requires fmt4 (RGBA4)\n");
                abort();
        }
        const bool inl = q4_inline("gate");
        const string key = "xi4ps4_2d_" + to_string(rows) + "_" + to_string(cols) + "_" +
                           x_format_name(act_fmt_) + string(inl ? "" : "_gen") +
                           (hs ? "_h" + to_string(hs) : "");
        KMatvec s = kg_q4_pair_swiglu4(rows, cols, act_fmt_, inl, hs);
        s.batched_y = true;
        return x_prog(key, mv_q4_gen(s, key));
}

GLuint GPU::x_q8_add_pair_2d(int rows, int cols, XFormat xf, XFormat rf, bool wrow, bool bias){
        const bool inl = q8_ap_inline();
        KMatvec s = kg_q8_add_pair(rows, cols, wrow, bias);
        s.act = xf;
        s.res = rf;
        s.out = res_fmt_;
        s.inline_decode = inl;
        s.strip = mv_strip_k();
        s.lean = mv_lean();
        s.batched_y = true;
        std::string key = "xq8ap_2d_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(xf) + "_" + x_format_name(rf) + (inl ? "" : "_gen") +
                          (wrow ? "_wr" : "") + (bias ? "_b" : "") +
                          (res_fmt_ == XFormat::I16_2
                               ? std::string()
                               : std::string("_") + x_format_name(res_fmt_)) +
                          (s.lean ? "_lean" : "");
        return x_prog(key, mv_gen_hard(s, key));
}

GLuint GPU::x_i4_add_pair_2d(int rows, int cols, XFormat xf, XFormat rf, bool fmt4){
        // Both q4 views: the RGBA4 one that the dense FFN's w2 chunks carry, and
        // the packed nibble one that a MoE container's do (the packer marks only
        // w1/w3 as RGBA4 there).  The serial add makes the same choice, so a 2D
        // layer keeps whichever reconstruction its container was packed for.
        const bool inl = q4_inline("w2");
        const string key = string(fmt4 ? "xi4ap4_2d_" : "xi4ap_2d_") + to_string(rows) + "_" +
                           to_string(cols) + "_" + x_format_name(xf) + "_" +
                           x_format_name(rf) + "_" + x_format_name(res_fmt_) +
                           (inl ? "" : "_gen");
        KMatvec s = fmt4 ? kg_q4_add_pair4(rows, cols, xf, rf, res_fmt_, inl)
                         : kg_q4_add_pair(rows, cols, xf, rf, res_fmt_, inl, gpu_q4_shift());
        s.batched_y = true;
        return x_prog(key, mv_q4_gen(s, key));
}

GLuint GPU::x_q8_add_2d(int rows, int cols, XFormat xf, XFormat rf, bool wrow){
        const bool inl = q8_ap_inline();
        KMatvec s = kg_q8_add(rows, cols, wrow);
        s.act = xf;
        s.res = rf;
        s.out = res_fmt_;
        s.inline_decode = inl;
        s.strip = mv_strip_k_for(needs_finish(), xf);
        s.batched_y = true;
        std::string key = "xq8a_2d_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(xf) + "_" + x_format_name(rf) + "_" +
                          x_format_name(res_fmt_) + (inl ? "" : "_gen") + (wrow ? "_wr" : "");
        return x_prog(key, mv_gen_hard(s, key));
}

GLuint GPU::x_i4_add_2d(int rows, int cols, XFormat xf, XFormat rf, bool fmt4){
        const bool inl = q4_inline("w2");
        string key = string(fmt4 ? "xi4a4_2d_" : "xi4a_2d_") + to_string(rows) + "_" +
                           to_string(cols) + "_" + x_format_name(xf) + "_" +
                           x_format_name(rf) + "_" + x_format_name(res_fmt_) +
                           (inl ? "" : "_gen");
        KMatvec s = fmt4 ? kg_q4_add4(rows, cols, xf, rf, res_fmt_)
                         : kg_q4_add(rows, cols, xf, rf, res_fmt_, gpu_q4_shift());
        s.inline_decode = inl;
        s.batched_y = true;
        if (!fmt4 && res_fmt_ == XFormat::F32) {
                // Serial x_i4_add's packed-q4 F32 add uses mv_gen_hard with
                // mv_strip_k_for's strip (mv_q4_gen would force K=1 and change
                // the accumulator fold against serial prefill).
                s.strip = mv_strip_k_for(needs_finish(), xf);
                const string gen = mv_gen_hard(s, key);
                return x_prog(key, gen);
        }
        return x_prog(key, mv_q4_gen(s, key));
}

GLuint GPU::x_t3_2d(const Mat& m, bool wrow){
        const int th = m.t3_tile_h > 0 ? m.t3_tile_h : m.rows;
        const int tiles = m.t3_tile_h > 0 ? m.t3_tiles() : 1;
        KMatvec s = kg_t3_row(m.rows, m.cols, act_fmt_, proj_fmt_, wrow, th, tiles);
        s.strip = mv_strip_k_for(needs_finish(), act_fmt_);
        s.batched_y = true;
        std::string key = "xt3_2d_" + to_string(m.rows) + "_" + to_string(m.cols) + "_" +
                          x_format_name(act_fmt_) + "_" + x_format_name(proj_fmt_) + "_" +
                          to_string(th) + (wrow ? "_wr" : "");
        return x_prog(key, mv_gen_hard(s, key));
}

GLuint GPU::x_t3_add_2d(const Mat& m, XFormat xf, XFormat rf, bool wrow){
        const int th = m.t3_tile_h > 0 ? m.t3_tile_h : m.rows;
        const int tiles = m.t3_tile_h > 0 ? m.t3_tiles() : 1;
        KMatvec s = kg_t3_add(m.rows, m.cols, xf, rf, res_fmt_, wrow, th, tiles);
        s.strip = mv_strip_k_for(needs_finish(), xf);
        s.batched_y = true;
        std::string key = "xt3a_2d_" + to_string(m.rows) + "_" + to_string(m.cols) + "_" +
                          x_format_name(xf) + "_" + x_format_name(rf) + "_" +
                          x_format_name(res_fmt_) + "_" + to_string(th) + (wrow ? "_wr" : "");
        return x_prog(key, mv_gen_hard(s, key));
}

GLuint GPU::x_t3_pair_2d(const Mat& m, bool wrow){
        const int th = m.t3_tile_h > 0 ? m.t3_tile_h : (m.rows + 1) / 2;
        const int tiles = m.t3_tiles();
        KMatvec s = kg_t3_pair(m.rows, m.cols, act_fmt_, wrow, th, tiles);
        s.batched_y = true;
        s.t3_lean = t3_lean();
        s.t3_dec = t3_dec_mode();
        s.strip = t3_strip_k();
        std::string key = "xt3p_2d_" + to_string(m.rows) + "_" + to_string(m.cols) + "_" +
                          x_format_name(act_fmt_) + "_" + to_string(th) + (wrow ? "_wr" : "") +
                          (s.t3_lean ? "_l" : "") + (s.t3_dec ? "_d" + to_string(s.t3_dec) : "");
        return x_prog(key, mv_gen_hard(s, key));
}

GLuint GPU::x_t3_add_pair_2d(const Mat& m, XFormat xf, XFormat rf, bool wrow){
        const int th = m.t3_tile_h > 0 ? m.t3_tile_h : (m.rows + 1) / 2;
        const int tiles = m.t3_tiles();
        KMatvec s = kg_t3_add_pair(m.rows, m.cols, xf, rf, res_fmt_, wrow, th, tiles);
        s.batched_y = true;
        s.t3_lean = t3_lean();
        s.t3_dec = t3_dec_mode();
        s.strip = t3_strip_k();
        std::string key = "xt3ap_2d_" + to_string(m.rows) + "_" + to_string(m.cols) + "_" +
                          x_format_name(xf) + "_" + x_format_name(rf) + "_" +
                          x_format_name(res_fmt_) + "_" + to_string(th) + (wrow ? "_wr" : "") +
                          (s.t3_lean ? "_l" : "") + (s.t3_dec ? "_d" + to_string(s.t3_dec) : "");
        return x_prog(key, mv_gen_hard(s, key));
}

GLuint GPU::x_swiglu_pair2row_2d(int hidden, int hs){
        return x_prog("xswp2_2d_" + to_string(hidden) + "_" + x_format_name(ffn_fmt_) +
                          (hs ? "_h" + to_string(hs) : ""),
                      ::swiglu_pair2row_2d(hidden, ffn_fmt_, hs));
}

GLuint GPU::x_perm_row_2d(int tw, int H){
        std::string key = "perm_row_2d_" + to_string(tw) + "_" + to_string(H);
        return x_prog(key, ::perm_row_2d(tw, H));
}

GLuint GPU::x_rms_split_2d(){
        const bool rf32 = rms_store_format() == XFormat::F32;
        return x_prog("xrmss_2d_" + to_string(att_dim_) + "_" + x_format_name(res_fmt_) +
                          (rf32 ? "_rf32" : ""),
                      rms_stats_split_2d(att_dim_, res_fmt_));
}

GLuint GPU::x_rms_reduce_2d(){
        const bool rf32 = rms_store_format() == XFormat::F32;
        return x_prog(rf32 ? "xrmsr_2d_rf32" : "xrmsr_2d", rms_stats_reduce_2d());
}

GLuint GPU::x_rms_norm_2d(bool use_eps_uniform){
        const bool fused = rms_fused() && act_fmt_ != XFormat::I8_4;
        const bool rf32 = rms_store_format() == XFormat::F32;
        return x_prog("xrmsn_2d_" + to_string(att_dim_) + "_" + x_format_name(res_fmt_) + "_" +
                          x_format_name(act_fmt_) + (fused ? "_f" : "") +
                          (use_eps_uniform ? "_e" : "") + (rf32 ? "_rf32" : ""),
                      rms_norm_2d(att_dim_, res_fmt_, act_fmt_, fused, use_eps_uniform));
}

// The 2D attention programs a segmented session needs one of per slice: SEG is
// in the text (the rope plane, the V step plane and the score grid are a slice
// long) and so is SEGK, and a program that owns one slice binds one texture.
// `segk == 0` keeps every shipped key and name, so a one-slice session's cache
// behaviour and digests do not move.
GLuint GPU::x_kv_rope_2d(int segk, bool vmix){
        AttnConfig c = att_cfg(segk); c.p2d = true; c.qkv_triple = false;
        c.value_mix = vmix;
        uint64_t k = key64(0x517cc1b727220a95ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)(uint32_t)segk);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        k = key64(k, (uint64_t)c.qk_norm);
        k = key64(k, (uint64_t)c.qkv_pair);
        k = key64(k, (uint64_t)(uint32_t)c.kv.texels);
        k = key64(k, (uint64_t)(uint32_t)c.kv.bits);
        k = key64(k, (uint64_t)(uint32_t)c.kv.codec);
        k = key64(k, (uint64_t)c.kv.vstep);
        if (vmix) k = key64(k, 1ull);
        return x_prog_cached(k,
            [&]{ return std::string("xkv_2d") + seg_suffix(segk) + (vmix ? "_vm" : ""); },
            [&]{ return att_kv_rope(c); });
}

GLuint GPU::x_vscale_2d(){
        AttnConfig c = att_cfg(); c.p2d = true; c.qkv_triple = false;
        uint64_t k = key64(0x517cc1b727220a96ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)c.qkv_pair);
        k = key64(k, (uint64_t)c.kv.vstep);
        return x_prog_cached(k,
            [&]{ return std::string("xvscale_2d"); },
            [&]{ return ::att_vscale(c); });
}

GLuint GPU::x_qnorm_2d(){
        AttnConfig c = att_cfg(); c.p2d = true; c.qkv_triple = false;
        uint64_t k = key64(0x517cc1b727220a97ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)c.qkv_pair);
        k = key64(k, (uint64_t)c.qk_norm);
        return x_prog_cached(k,
            [&]{ return std::string("xqn_2d"); },
            [&]{ return att_qnorm_scale(c); });
}

GLuint GPU::x_qrot_2d(int segk){
        AttnConfig c = att_cfg(segk); c.p2d = true; c.qkv_triple = false;
        uint64_t k = key64(0x517cc1b727220a98ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)(uint32_t)segk);
        k = key64(k, (uint64_t)c.rope_none);
        k = key64(k, (uint64_t)c.qk_norm);
        k = key64(k, (uint64_t)c.qkv_pair);
        return x_prog_cached(k,
            [&]{ return std::string("xqr_2d") + seg_suffix(segk); },
            [&]{ return att_qrot(c); });
}

GLuint GPU::x_score_2d(int qb, bool q_from_qkv, int segk){
        AttnConfig c = att_cfg(segk); c.p2d = true; c.qkv_triple = false;
        c.qbatch = qb;
        c.q_from_qkv = q_from_qkv;
        c.q_width = q_from_qkv ? p2d_qkv_.w : c.dim / 2;
        c.q_rows = qb;
        uint64_t k = key64(0x517cc1b727220a99ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)(uint32_t)segk);
        k = key64(k, (uint64_t)(uint32_t)qb);
        k = key64(k, (uint64_t)q_from_qkv);
        k = key64(k, (uint64_t)(uint32_t)c.q_width);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        k = key64(k, (uint64_t)c.qk_norm);
        return x_prog_cached(k,
            [&]{ return "xsc_2d_" + to_string(qb) + (c.causal ? "_c" : "_bi") +
                        (c.rope_none ? "_nr" : "") + (q_from_qkv ? "_qkvq" : "") +
                        seg_suffix(segk); },
            [&]{ return att_score(c); });
}

GLuint GPU::x_stats_2d(int qb, int segk){
        AttnConfig c = att_cfg(segk); c.p2d = true; c.qkv_triple = false;
        c.qbatch = qb;
        c.stats_batched = true;
        c.stats_rows = qb;
        uint64_t k = key64(0x517cc1b727220a9aull, att_cfg_epoch_);
        k = key64(k, (uint64_t)(uint32_t)segk);
        k = key64(k, (uint64_t)(uint32_t)qb);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        return x_prog_cached(k,
            [&]{ return "xst_2d_" + to_string(qb) + (c.causal ? "_c" : "_bi") +
                        (c.rope_none ? "_nr" : "") + seg_suffix(segk); },
            [&]{ return ::att_stats(c); });
}

GLuint GPU::x_v_2d(int qb, int segk){
        AttnConfig c = att_cfg(segk); c.p2d = true; c.qkv_triple = false;
        c.qbatch = qb;
        c.v_batch = true;
        c.stats_batched = true;
        c.stats_rows = qb;
        uint64_t k = key64(0x517cc1b727220a9bull, att_cfg_epoch_);
        k = key64(k, (uint64_t)(uint32_t)segk);
        k = key64(k, (uint64_t)(uint32_t)qb);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        if (c.head_gate) k = key64(k, c.head_gate_fused ? (c.qkv_pair ? 3ull : 2ull) : 1ull);
        return x_prog_cached(k,
            [&]{ return "xv_2d_" + to_string(qb) + "_" + x_format_name(act_fmt_) +
                        (c.causal ? "_c" : "_bi") + (c.rope_none ? "_nr" : "") +
                        seg_suffix(segk) +
                        (c.head_gate ? (c.head_gate_fused ? (c.qkv_pair ? "_hgfp" : "_hgf") : "_hg") : ""); },
            [&]{ return ::att_v(c, act_fmt_); });
}

void GPU::precompile_rmsnorm(bool p2d){
        const bool fused_reduce = rms_fused() && act_fmt_ != XFormat::I8_4;
        if (p2d) {
                x_rms_split_2d();
                if (!fused_reduce) x_rms_reduce_2d();
                x_rms_norm_2d(rms_eps_stated_);
        } else {
                x_rms_split();
                if (!fused_reduce) x_rms_reduce();
                x_rms_norm(rms_eps_stated_);
        }
}

void GPU::precompile_matvec_to(const Mat& m, bool p2d){
        if (!wf_accepts(m.type, act_fmt_)) return;
        const bool wr = wf(m.type).wrow && m.has_row_scale();
        if (p2d) {
                switch (m.type) {
                    case WeightType::INT8: x_q8_2d(m.rows, m.cols, wr); break;
                    case WeightType::INT4: x_i4_2d(m.rows, m.cols, m.fmt4); break;
                    case WeightType::INT16: x_i16_2d(m.rows, m.cols, proj_fmt_); break;
                    case WeightType::T3: x_t3_2d(m, wr); break;
                    case WeightType::INT6:
                        break;
                }
                return;
        }
        switch (m.type) {
            case WeightType::INT8:  x_q8(m.rows, m.cols, wr); break;
            case WeightType::INT16: x_i16(m.rows, m.cols); break;
            case WeightType::INT4:  x_i4(m.rows, m.cols, m.fmt4); break;
            case WeightType::INT6:  x_q6(m.rows, m.cols, wr); break;
            case WeightType::T3:    x_t3(m, wr); break;
        }
}

void GPU::precompile_matvec_add(const Mat& m, XFormat xf, bool p2d, bool x_h2){
        if (!wf_accepts(m.type, xf)) return;
        const bool wr = wf(m.type).wrow && m.has_row_scale();
        if (p2d) {
                switch (m.type) {
                    case WeightType::INT4:
                        if (res_pack_) x_i4_add_pair_2d(m.rows, m.cols, xf, res_fmt_, m.fmt4);
                        else x_i4_add_2d(m.rows, m.cols, xf, res_fmt_, m.fmt4);
                        break;
                    case WeightType::INT8:
                        if (res_pack_) x_q8_add_pair_2d(m.rows, m.cols, xf, res_fmt_, wr, false);
                        else x_q8_add_2d(m.rows, m.cols, xf, res_fmt_, wr);
                        break;
                    case WeightType::T3:
                        if (res_pack_) x_t3_add_pair_2d(m, xf, res_fmt_, wr);
                        else x_t3_add_2d(m, xf, res_fmt_, wr);
                        break;
                    case WeightType::INT16:
                    case WeightType::INT6:
                        break;
                }
                return;
        }
        const bool h2_i24 = res_h2_ && !res_pack_ &&
                            ((m.type == WeightType::INT4 && m.fmt4) || m.type == WeightType::INT8) &&
                            xf == XFormat::I16_2 && res_fmt_ == XFormat::I24_1 && (m.rows % 2) == 0;
        switch (m.type) {
            case WeightType::INT8:
                if (res_pack_) x_q8_add_pair(m.rows, m.cols, xf, res_fmt_, wr, false);
                else x_q8_add(m.rows, m.cols, xf, res_fmt_, wr, h2_i24, h2_i24 && x_h2);
                break;
            case WeightType::INT16:
                x_i16_add(m.rows, m.cols, xf, res_fmt_);
                break;
            case WeightType::INT4:
                if (res_pack_) x_i4_add_pair(m.rows, m.cols, xf, res_fmt_, m.fmt4);
                else x_i4_add(m.rows, m.cols, xf, res_fmt_, m.fmt4, h2_i24, h2_i24 && x_h2);
                break;
            case WeightType::INT6:
                break;
            case WeightType::T3:
                if (res_pack_) x_t3_add_pair(m, xf, res_fmt_, wr);
                else x_t3_add(m, xf, res_fmt_, wr);
                break;
        }
}

void GPU::precompile_qkv(const Mat& qkv, bool p2d){
        if (p2d) {
                if (!wf_accepts(qkv.type, act_fmt_)) return;
                const bool pair = att_qkv_pair_ && wf_can(qkv.type, WStage::QkvPair);
                if (pair) {
                        if (qkv.type == WeightType::T3)
                                x_t3_pair_2d(qkv, qkv.has_row_scale());
                        else if (qkv.type == WeightType::INT4)
                                x_i4_pair_logits_2d(qkv.rows, qkv.cols, qkv.fmt4);
                        else
                                x_q8_pair_logits_k1_2d(qkv.rows, qkv.cols, qkv.has_row_scale());
                } else if (qkv.type == WeightType::INT4) {
                        x_i4_2d(qkv.rows, qkv.cols, qkv.fmt4);
                } else if (qkv.type == WeightType::INT8) {
                        const bool wr = wf(qkv.type).wrow && qkv.has_row_scale();
                        x_q8_2d(qkv.rows, qkv.cols, wr);
                } else if (qkv.type == WeightType::T3) {
                        x_t3_2d(qkv, wf(qkv.type).wrow && qkv.has_row_scale());
                }
                return;
        }
        if (att_qkv_pair_ && wf_can(qkv.type, WStage::QkvPair)) {
                const bool wr = qkv.has_row_scale();
                const bool triple_ok = !wr && qkv.rows % 3 == 0 &&
                                       (qkv.rows + 2) / 3 == qkv_target_.w;
                const bool triple = att_qkv_triple_ && triple_ok;
                if (qkv.type == WeightType::T3) x_t3_pair(qkv, wr);
                else if (qkv.type == WeightType::INT4) x_i4_pair_logits(qkv.rows, qkv.cols, qkv.fmt4, false);
                else if (triple) x_q8_triple_logits_k1(qkv.rows, qkv.cols);
                else x_q8_pair_logits_k1(qkv.rows, qkv.cols, wr);
        } else {
                precompile_matvec_to(qkv, false);
        }
}

void GPU::precompile_attention(int p2d_H){
        static const bool qn_inline_env = !env_zero("ATTN_FUSE");
        const bool qn_inline = att_qk_norm_ && !att_rope_none_ && qn_inline_env;
        if (p2d_H >= 2) {
                // A slice's programs are its own (SEG and SEGK are in the text)
                // and the batch in the last slice scans all of them, so compile
                // one of each kind per slice -- plus the fold that joins them.
                if (kv_.vstep) x_vscale_2d();
                if (att_qk_norm_ && !qn_inline) x_qnorm_2d();
                for (int sg = 0; sg < att_nseg_; ++sg) {
                        x_kv_rope_2d(sg, false);
                        if (att_value_residual_) x_kv_rope_2d(sg, true);
                        x_qrot_2d(sg);
                        x_score_2d(p2d_H, false, sg);
                        x_stats_2d(p2d_H, sg);
                        x_v_2d(p2d_H, sg);
                }
                if (att_has_canon_) {
                        const int qkv_rows = att_dim_ + 2 * att_kv_dim_;
                        uint64_t ck = key64(0x52c4a01100000002ull, (uint64_t)(uint32_t)qkv_rows);
                        ck = key64(ck, (uint64_t)(uint32_t)canon_w_);
                        ck = key64(ck, (uint64_t)att_qkv_pair_);
                        ck = key64(ck, (uint64_t)(uint32_t)proj_fmt_);
                        x_prog_cached(ck,
                            [&]{ return "att_canon_2d_" + to_string(qkv_rows) + "_" + to_string(canon_w_) + "_" +
                                        to_string((int)att_qkv_pair_) + "_" + x_format_name(proj_fmt_); },
                            [&]{ return att_canon_act_2d(qkv_rows, att_qkv_pair_, proj_fmt_, canon_w_); });
                        uint64_t rk = key64(0x52c4a01100000003ull, (uint64_t)(uint32_t)canon_w_);
                        x_prog_cached(rk,
                            [&]{ return "copy_raw_row_" + to_string(canon_w_); },
                            [&]{ return copy_raw_row_2d(canon_w_); });
                }
                if (att_nseg_ > 1) {
                        const int units = std::min(8, max_texture_units());
                        const int per_round = std::max(1, units - 1);
                        int round = 0;
                        for (int base = 0; base < att_nseg_; base += per_round, ++round) {
                                const int n = std::min(per_round, att_nseg_ - base);
                                x_v_fold(n, round > 0, true);
                        }
                }
                return;
        }
        if (kv_.vstep) x_vscale();
        for (int sg = 0; sg < att_nseg_; ++sg) {
                x_kv_rope(sg, false);
                if (att_value_residual_) x_kv_rope(sg, true);
        }
        if (att_has_canon_) {
                const int qkv_rows = att_dim_ + 2 * att_kv_dim_;
                uint64_t ck = key64(0x52c4a01100000001ull, (uint64_t)(uint32_t)qkv_rows);
                ck = key64(ck, (uint64_t)(uint32_t)canon_w_);
                ck = key64(ck, (uint64_t)att_qkv_pair_);
                ck = key64(ck, (uint64_t)(uint32_t)proj_fmt_);
                x_prog_cached(ck,
                    [&]{ return "att_canon_" + to_string(qkv_rows) + "_" + to_string(canon_w_) + "_" +
                                to_string((int)att_qkv_pair_) + "_" + x_format_name(proj_fmt_); },
                    [&]{ return att_canon_act(qkv_rows, att_qkv_pair_, proj_fmt_, canon_w_); });
        }
        if (att_qk_norm_ && !qn_inline) x_qnorm();
        const bool q_direct = att_rope_none_ && !att_qk_norm_ && !env_flag("QROT_COPY");
        if (!q_direct) {
                for (int sg = 0; sg < att_nseg_; ++sg) x_qrot(sg);
        }
        const bool q_plane = q_direct && (qkv_target_.w != att_dim_ / 2);
        for (int sg = 0; sg < att_nseg_; ++sg) {
                x_score(sg, q_plane);
                x_stats(sg);
                x_v(sg, false);
        }
        if (att_nseg_ > 1) {
                const int units = std::min(8, max_texture_units());
                const int per_round = std::max(1, units - 1);
                int round = 0;
                for (int base = 0; base < att_nseg_; base += per_round, ++round) {
                        const int n = std::min(per_round, att_nseg_ - base);
                        x_v_fold(n, round > 0);
                }
        }
}

void GPU::precompile_conv(bool p2d){
        if (p2d) {
                x_prog(string("conv_mul_2d_") + x_format_name(proj_fmt_) + "_" +
                           x_format_name(proj_fmt_),
                       mul_act_2d(att_dim_, act_fmt_, proj_fmt_, proj_fmt_));
                x_prog("conv3_2d", conv3_act_2d(att_dim_, act_fmt_));
                x_prog("conv_row_2d", copy_row_2d(att_dim_, act_fmt_));
                x_prog(string("conv_mul_2d_") + x_format_name(proj_fmt_) + "_" +
                           x_format_name(act_fmt_),
                       mul_act_2d(att_dim_, act_fmt_, proj_fmt_, act_fmt_));
                return;
        }
        x_prog(string("conv_mul_") + x_format_name(proj_fmt_) + "_" +
                   x_format_name(proj_fmt_),
               mul_act(att_dim_, act_fmt_, proj_fmt_, proj_fmt_));
        x_prog("conv3", conv3_act(att_dim_, act_fmt_));
        x_prog(string("conv_mul_") + x_format_name(proj_fmt_) + "_" +
                   x_format_name(act_fmt_),
               mul_act(att_dim_, act_fmt_, proj_fmt_, act_fmt_));
}

void GPU::precompile_conv_skip(){
        x_prog("conv_copy", copy_act(att_dim_, act_fmt_));
}

void GPU::precompile_ffn_2d(const Mat& w1, const Mat& w3, int rows, int hs){
        if (ffn_fmt_ != XFormat::I16_2 || w1.type != w3.type) return;
        if (w1.type == WeightType::INT4) {
                if (w1.fmt4 && w3.fmt4) x_i4_pair_swiglu_2d(rows, w1.cols, hs, w1.fmt4);
        } else if (w1.type == WeightType::INT8) {
                const bool wr = w1.has_row_scale() && w3.has_row_scale();
                x_q8_pair_swiglu_2d(rows, w1.cols, wr, hs);
        } else if (w1.type == WeightType::T3) {
                if (!env_zero("T3_FUSE") && w1.t3_tiles() == 1 && w3.t3_tiles() == 1 &&
                    w1.rows == w3.rows && w1.cols == w3.cols && (w1.rows & 1) == 0 &&
                    w1.has_row_scale() == w3.has_row_scale() && ffn_fmt_ == XFormat::I16_2) {
                        x_t3_pair_swiglu_2d(w1, w1.has_row_scale(), hs);
                } else {
                        x_t3_pair_2d(w1, w1.has_row_scale());
                        x_t3_pair_2d(w3, w3.has_row_scale());
                        x_swiglu_pair2row_2d(rows, hs);
                }
        }
}

void GPU::precompile_ffn_t3_pair(const Mat& w1, int hidden, int hs){
        if (!env_zero("T3_FUSE") && w1.t3_tiles() == 1 && (w1.rows & 1) == 0 &&
            ffn_fmt_ == XFormat::I16_2) {
                x_t3_pair_swiglu(w1, w1.has_row_scale(), hs);
                return;
        }
        x_t3_pair(w1, w1.has_row_scale());
        x_prog("xswp2_" + to_string(hidden) + "_" + x_format_name(ffn_fmt_) +
                   (hs ? "_h" + to_string(hs) : ""),
               ::swiglu_pair2row(hidden, ffn_fmt_, hs));
}

void GPU::precompile_ffn_fused_gate(const Mat& w1, const Mat& w3, int hidden, int hs){
        if (w1.type == WeightType::INT8) {
                x_q8_pair_swiglu(hidden, w1.cols, w1.has_row_scale() && w3.has_row_scale(), hs);
        } else if (w1.type == WeightType::INT4) {
                x_i4_pair_swiglu(hidden, w1.cols, hs, w1.fmt4);
        }
}

void GPU::precompile_ffn_pair(const Mat& w1, const Mat& w3, int hidden, int hs){
        const bool i4 = (w1.type == WeightType::INT4);
        if (i4 && w1.fmt4) return;
        if (i4) x_i4_pair(hidden, w1.cols);
        else x_q8_pair(hidden, w1.cols, w1.has_row_scale() && w3.has_row_scale());
        x_swiglu_pair(hidden, hs);
}

void GPU::precompile_ffn_serial(const Mat& w1, const Mat& w3, int hidden, int hs){
        precompile_matvec_to(w1, false);
        precompile_matvec_to(w3, false);
        x_swiglu_2row(hidden, hs);
}

void GPU::precompile_ffn_fused_w13(const Mat& w13, int hidden, int hs, bool pair){
        if (pair) {
                x_q8_pair_fused(hidden, w13.cols, w13.has_row_scale());
                x_swiglu_pair(hidden, hs);
        } else {
                precompile_matvec_to(w13, false);
                x_swiglu(hidden, true, hs);
        }
}

void GPU::precompile_ffn_merged(const Mat& w1a, const Mat& w2a, int n1, int n2, int hs,
                                XFormat in_fmt, bool gate_wrow, bool add_wrow){
        x_ffn_merged_swiglu(n1, n2, w1a.cols, hs, gate_wrow);
        x_matvec_add_merged(w2a.rows, w2a.cols, in_fmt, add_wrow);
}

void GPU::precompile_perm_row_2d(int tw, int H){
        x_perm_row_2d(tw, H);
}

GLuint GPU::x_rwkv_q8_pair_h2(int rows, int cols, bool wrow){
        uint64_t k = key64(0x51000010ull, (uint64_t)(uint32_t)rows);
        k = key64(k, (uint64_t)(uint32_t)cols);
        k = key64(k, (uint64_t)wrow);
        auto make_key = [&]{
                return "rwkv_q8ph2_" + to_string(rows) + "_" + to_string(cols) +
                       (wrow ? "_wr" : "");
        };
        return x_prog_cached(k, make_key, [&]{
                return rwkv_q8_pair_h2(rows, cols, wrow);
        });
}

GLuint GPU::x_rwkv_q4_pair_h2(int rows, int cols, bool fmt4){
        uint64_t k = key64(0x51000012ull, (uint64_t)(uint32_t)rows);
        k = key64(k, (uint64_t)(uint32_t)cols);
        k = key64(k, (uint64_t)fmt4);
        auto make_key = [&]{
                return "rwkv_q4ph2_" + to_string(rows) + "_" + to_string(cols) +
                       (fmt4 ? "_f4" : "");
        };
        return x_prog_cached(k, make_key, [&]{
                return rwkv_q4_pair_h2(rows, cols, fmt4);
        });
}

GLuint GPU::x_rwkv_q8_batch_h2(int rows, int cols, bool wrow){
        uint64_t k = key64(0x51000011ull, (uint64_t)(uint32_t)rows);
        k = key64(k, (uint64_t)(uint32_t)cols);
        k = key64(k, (uint64_t)wrow);
        auto make_key = [&]{
                return "rwkv_q8bh2_" + to_string(rows) + "_" + to_string(cols) +
                       (wrow ? "_wr" : "");
        };
        return x_prog_cached(k, make_key, [&]{
                return rwkv_q8_batch_h2(rows, cols, wrow);
        });
}

void GPU::precompile_logits(const vector<Mat>& tiles){
        if (tiles.empty()) return;
        if (logits_pair_ok(tiles)) {
                bool all_h2 = true;
                for (const Mat& t : tiles) {
                        if (t.type == WeightType::INT8) continue;
                        if (t.type == WeightType::INT4 && (t.cols & 31) == 0 && t.q4_param_tex != 0) continue;
                        all_h2 = false; break;
                }
                const bool r3_any = logits_r3_any(tiles);
                const bool h2 = !env_zero("RWKV_H2") && !r3_any &&
                                rwkv_dim_ > 0 && act_fmt_ == XFormat::F32 && all_h2;
                bool head_h2 = !r3_any && !h2 && !env_zero("HEAD_H2") &&
                               rwkv_dim_ == 0 && act_fmt_ == XFormat::I16_2;
                if (head_h2) {
                        for (const Mat& t : tiles) {
                                const bool ok8 = (t.type == WeightType::INT8 && (t.cols % 4) == 0);
                                const bool ok4 = (t.type == WeightType::INT4 && (t.cols % 32) == 0 && t.q4_param_tex != 0);
                                if ((!ok8 && !ok4) || t.rows < 4 || (t.rows % 4) != 0) {
                                        head_h2 = false; break;
                                }
                        }
                }
                for (const Mat& m : tiles) {
                        if (m.type == WeightType::INT4) {
                                if (h2) x_rwkv_q4_pair_h2(m.rows, m.cols, m.fmt4);
                                else x_i4_pair_logits(m.rows, m.cols, m.fmt4, head_h2);
                                continue;
                        }
                        const bool wr = m.has_row_scale();
                        if (h2) x_rwkv_q8_pair_h2(m.rows, m.cols, wr);
                        else if (head_h2) x_q8_pair_logits(m.rows, m.cols, wr, true);
                        else if (logits_r3_tile(m)) x_q8_triple_logits(m.rows, m.cols, wr);
                        else x_q8_pair_logits(m.rows, m.cols, wr);
                }
        } else {
                for (const Mat& m : tiles) precompile_matvec_to(m, false);
        }
        if (logits_argmax_ok(tiles)) {
                const int chunk = 16;
                int max_chunks = 0;
                for (const auto& t : tiles) {
                        x_top2_fast_packed(t.rows, chunk);
                        max_chunks = std::max(max_chunks, (t.rows + chunk - 1) / chunk);
                }
                const int groups = (max_chunks + 15) / 16;
                x_top1_group(max_chunks);
                x_top1_final(groups);
        }
}
