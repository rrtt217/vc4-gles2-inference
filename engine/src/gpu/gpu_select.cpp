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

GLuint GPU::x_q8(int rows, int cols, bool wrow){
        KMatvec s = kg_q8_single_row(rows, cols, proj_fmt_, wrow);
        s.act = act_fmt_;
        s.strip = mv_strip_k();
        std::string key = "xq8_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + "_" + x_format_name(proj_fmt_) +
                          (wrow ? "_wr" : "");
        return x_prog(key, mv_gen_hard(s, key));
    }

GLuint GPU::x_t3(const Mat& m, bool wrow){
        // The tile shape is part of the program key: a 4096-row body folds into
        // two tiles of 2048 and the same (rows, cols) drawn as one tile is a
        // different shader.
        // A Mat that has not been through the uploader has no tile shape yet;
        // one tile is the fallback and is what every fitting body uses.
        const int th = m.t3_tile_h > 0 ? m.t3_tile_h : m.rows;
        const int tiles = m.t3_tile_h > 0 ? m.t3_tiles() : 1;
        if (getenv("T3_GEOM"))
                fprintf(stderr, "T3GEOM mv rows=%d cols=%d tile_h=%d th=%d tiles=%d\n",
                        m.rows, m.cols, m.t3_tile_h, th, tiles);
        KMatvec s = kg_t3_row(m.rows, m.cols, act_fmt_, proj_fmt_, wrow, th, tiles);
        s.strip = mv_strip_k();
        std::string key = "xt3_" + to_string(m.rows) + "_" + to_string(m.cols) + "_" +
                          x_format_name(act_fmt_) + "_" + x_format_name(proj_fmt_) + "_" +
                          to_string(th) + (wrow ? "_wr" : "");
        return x_prog(key, mv_gen(s, key,
                                  matvec_t3(m.rows, m.cols, act_fmt_, proj_fmt_, wrow, th, tiles)));
    }

GLuint GPU::x_t3_add(const Mat& m, XFormat xf, XFormat rf, bool wrow){
        const int th = m.t3_tile_h > 0 ? m.t3_tile_h : m.rows;
        const int tiles = m.t3_tile_h > 0 ? m.t3_tiles() : 1;
        // `xf` is the format of the X texture, which is NOT always act_fmt_: a
        // w2 add reads the FFN hidden stream (FFN_HID), and the two axes differ
        // as soon as ACT=i8 leaves the hidden on q16.  The q8 selectors have
        // always taken xf for this reason; the t3 ones hardcoded act_fmt_ and
        // only worked while the two formats coincided (found 2026-11-21 with
        // ACT=i8 on the t3 body: layer 0's FFN was decoded as I8_4).
        KMatvec s = kg_t3_add(m.rows, m.cols, xf, rf, res_fmt_, wrow, th, tiles);
        s.strip = mv_strip_k();
        std::string key = "xt3a_" + to_string(m.rows) + "_" + to_string(m.cols) + "_" +
                          x_format_name(xf) + "_" + x_format_name(rf) + "_" +
                          x_format_name(res_fmt_) + "_" + to_string(th) + (wrow ? "_wr" : "");
        return x_prog(key, mv_gen(s, key,
                                  matvec_t3_add(m.rows, m.cols, xf, rf, res_fmt_, wrow, th, tiles)));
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

GLuint GPU::x_q8_pair_swiglu(int rows, int cols, bool wrow, int hs){
        // Inline I16_2 decode is the default; FFN_SW_INLINE=0 restores the
        // generic X4Q form in the same binary, so both can be A/B-ed
        // interleaved on one binary.
        const char* v = getenv("FFN_SW_INLINE");
        const bool inl = !(v && strcmp(v, "0") == 0);
        KMatvec s = kg_q8_pair_swiglu(rows, cols, wrow, hs);
        s.act = act_fmt_;
        s.inline_decode = inl;
        s.strip = mv_strip_k();
        s.lean = mv_lean();
        std::string key = "xq8ps_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + (inl ? "" : "_gen") + (wrow ? "_wr" : "") +
                          (hs ? "_h" + to_string(hs) : "") + (s.lean ? "_lean" : "");
        return x_prog(key, mv_gen_hard(s, key));
    }

GLuint GPU::x_q8_ffn_mulgate(int rows, int cols, bool wrow){
        // The generator's since 2026-12-03: the two formats are still in the key
        // because the text embeds both (the projection store's decoder and the
        // activation's), and K=1 is the retired builder's text byte for byte.
        std::string key = "xq8mg_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + "_" + x_format_name(proj_fmt_) +
                          (wrow ? "_wr" : "");
        return x_prog(key, mv_gen_k1(kg_q8_ffn_mulgate(rows, cols, act_fmt_, proj_fmt_,
                                                       wrow), key));
    }

GLuint GPU::x_q8_pair_fused(int rows, int cols, bool wrow){
        KMatvec s = kg_q8_pair_fused(rows, cols, wrow);
        s.act = act_fmt_;
        s.strip = mv_strip_k();
        s.lean = mv_lean();
        std::string key = "xq8pf_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + (wrow ? "_wr" : "") +
                          (s.lean ? "_lean" : "");
        return x_prog(key, mv_gen_hard(s, key));
    }

GLuint GPU::x_i4_pair(int rows, int cols){
        // The packed-nibble pair gate (Q4_FMT=0), the generator's since
        // 2026-12-03: K=1 is the retired builder's text byte for byte.
        const string key = "xi4p_" + to_string(rows) + "_" + to_string(cols) + "_" +
                           x_format_name(act_fmt_);
        return x_prog(key, mv_q4_gen(kg_q4_pair(rows, cols, act_fmt_, gpu_q4_shift()), key));
    }

GLuint GPU::x_i4_pair_swiglu(int rows, int cols, int hs, bool fmt4){
        const bool inl = q4_inline("gate");
        const string tail = string(inl ? "" : "_gen") + (hs ? "_h" + to_string(hs) : "");
        if (fmt4) {
                const string key = "xi4ps4_" + to_string(rows) + "_" + to_string(cols) + "_" +
                                   x_format_name(act_fmt_) + tail;
                KMatvec s = kg_q4_pair_swiglu4(rows, cols, act_fmt_, inl, hs);
                return x_prog(key, mv_q4_gen(s, key));
        }
        std::string key = "xi4ps_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + tail;
        return x_prog(key, mv_q4_gen(kg_q4_pair_swiglu(rows, cols, act_fmt_, inl, hs,
                                                       gpu_q4_shift()), key));
    }

GLuint GPU::x_t3_pair(const Mat& m, bool wrow){
        const int th = m.t3_tile_h > 0 ? m.t3_tile_h : (m.rows + 1) / 2;
        const int tiles = m.t3_tiles();
        std::string key = "xt3p_" + to_string(m.rows) + "_" + to_string(m.cols) + "_" +
                          x_format_name(act_fmt_) + "_" + to_string(th) +
                          (wrow ? "_wr" : "");
        return x_prog(key, mv_gen_k1(kg_t3_pair(m.rows, m.cols, act_fmt_, wrow, th, tiles), key));
    }

GLuint GPU::x_t3_add_pair(const Mat& m, XFormat xf, XFormat rf, bool wrow){
        const int th = m.t3_tile_h > 0 ? m.t3_tile_h : (m.rows + 1) / 2;
        const int tiles = m.t3_tiles();
        std::string key = "xt3ap_" + to_string(m.rows) + "_" + to_string(m.cols) + "_" +
                          x_format_name(xf) + "_" + x_format_name(rf) + "_" +
                          x_format_name(res_fmt_) + "_" + to_string(th) + (wrow ? "_wr" : "");
        return x_prog(key, mv_gen_k1(kg_t3_add_pair(m.rows, m.cols, xf, rf, res_fmt_, wrow,
                                                    th, tiles), key));
    }

GLuint GPU::x_q8_add(int rows, int cols, XFormat xf, XFormat rf, bool wrow){
        // `rf` is the base's format; the store is always the residual's.
        KMatvec s = kg_q8_add(rows, cols, wrow);
        s.act = xf;
        s.res = rf;
        s.out = res_fmt_;
        s.strip = mv_strip_k();
        std::string key = "xq8a_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(xf) + "_" + x_format_name(rf) + "_" +
                          x_format_name(res_fmt_) + (wrow ? "_wr" : "");
        return x_prog(key, mv_gen_hard(s, key));
    }

GLuint GPU::x_q8_add_xrow(int rows, int cols, XFormat xf, bool wrow){
        KMatvec s = kg_q8_add_xrow(rows, cols, wrow);
        s.act = xf;
        s.res = res_fmt_;
        s.out = res_fmt_;
        s.strip = mv_strip_k();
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
        // rf is the base's format and res_fmt_ the store's; both belong in the
        // key, and the fast path only applies when all three coincide.
        KMatvec s = kg_q8_add_pair(rows, cols, wrow, bias);
        s.act = xf;
        s.res = rf;
        s.out = res_fmt_;
        s.inline_decode = inl;
        s.strip = mv_strip_k();
        s.lean = mv_lean();
        std::string key = "xq8ap_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(xf) + "_" + x_format_name(rf) + (inl ? "" : "_gen") +
                          (wrow ? "_wr" : "") + (bias ? "_b" : "") +
                          (res_fmt_ == XFormat::I16_2
                               ? std::string()
                               : std::string("_") + x_format_name(res_fmt_)) +
                          (s.lean ? "_lean" : "");
        return x_prog(key, mv_gen_hard(s, key));
    }

GLuint GPU::x_i4_add_pair(int rows, int cols, XFormat xf, XFormat rf, bool fmt4){
        const bool inl = q4_inline("w2");
        // The base's and the store's formats are both part of the key: this
        // kernel writes two rows into one texel, so a bf16 residual and a q16
        // one are different texts.
        const string key = string(fmt4 ? "xi4ap4_" : "xi4ap_") + to_string(rows) + "_" +
                           to_string(cols) + "_" + x_format_name(xf) + "_" +
                           x_format_name(rf) + "_" + x_format_name(res_fmt_) +
                           (inl ? "" : "_gen");
        auto it = programs_.find(key);
        if (it != programs_.end()) return it->second;
        g_prog_key = key;
        string src;
        if (!fmt4) {
                KMatvec s = kg_q4_add_pair(rows, cols, xf, rf, res_fmt_, inl, gpu_q4_shift());
                src = mv_q4_gen(s, key);
        }
        else {
                KMatvec s = kg_q4_add_pair4(rows, cols, xf, rf, res_fmt_, inl);
                src = mv_q4_gen(s, key);
        }
        const string text = glsl_text(key, src);
        GLuint p = link_program(text);
        programs_[key] = p;
        return p;
    }

GLuint GPU::x_i16(int rows, int cols){
        KMatvec s = kg_i16_row(rows, cols, act_fmt_, proj_fmt_);
        s.strip = mv_strip_k();
        std::string key = "xi16_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + "_" + x_format_name(proj_fmt_);
        return x_prog(key, mv_gen_hard(s, key));
    }

GLuint GPU::x_i16_add(int rows, int cols, XFormat xf, XFormat rf){
        KMatvec s = kg_i16_add(rows, cols, xf, rf, res_fmt_);
        s.strip = mv_strip_k();
        std::string key = "xi16a_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(xf) + "_" + x_format_name(rf) + "_" +
                          x_format_name(res_fmt_);
        return x_prog(key, mv_gen_hard(s, key));
    }

GLuint GPU::x_i4(int rows, int cols, bool fmt4){
        const bool inl = q4_inline("qkv");
        std::string key = string(fmt4 ? "xi44_" : "xi4_") + to_string(rows) + "_" +
                           to_string(cols) + "_" + x_format_name(act_fmt_) + "_" +
                           x_format_name(proj_fmt_) + (inl ? "" : "_gen");
        if (fmt4) {
                KMatvec s = kg_q4_row4(rows, cols, act_fmt_, proj_fmt_, inl);
                return x_prog(key, mv_q4_gen(s, key));
        }
        KMatvec s = kg_q4_row(rows, cols, act_fmt_, proj_fmt_, inl, gpu_q4_shift());
        s.strip = mv_strip_k();
        return x_prog(key, mv_gen_hard(s, key));
    }

GLuint GPU::x_i4_add(int rows, int cols, XFormat xf, XFormat rf, bool fmt4){
        std::string key = string(fmt4 ? "xi4a4_" : "xi4a_") + to_string(rows) + "_" +
                           to_string(cols) + "_" + x_format_name(xf) + "_" +
                           x_format_name(rf) + "_" + x_format_name(res_fmt_);
        if (fmt4)
                return x_prog(key, matvec_i4_add_4x4(rows, cols, xf, rf, res_fmt_));
        KMatvec s = kg_q4_add(rows, cols, xf, rf, res_fmt_, gpu_q4_shift());
        s.strip = mv_strip_k();
        return x_prog(key, mv_gen_hard(s, key));
    }

GLuint GPU::x_swiglu_pair(int hidden, int hs){
        return x_prog("xswp_" + to_string(hidden) + "_" + x_format_name(ffn_fmt_) +
                          (hs ? "_h" + to_string(hs) : ""),
                      swiglu_pair(hidden, ffn_fmt_, hs));
    }

GLuint GPU::x_swiglu_2row(int hidden, int hs){
        return x_prog("xsw2_" + to_string(hidden) + "_" + x_format_name(ffn_fmt_) +
                          (hs ? "_h" + to_string(hs) : ""),
                      ::swiglu_2row(hidden, ffn_fmt_, hs));
    }

GLuint GPU::x_swiglu(int hidden, bool fused, int hs){
        return x_prog(string("xsw_") + (fused ? "f_" : "s_") + to_string(hidden) + "_" +
                          x_format_name(ffn_fmt_) + (hs ? "_h" + to_string(hs) : ""),
                      swiglu(hidden, fused, ffn_fmt_, hs));
    }

GLuint GPU::x_rms_split(){
        return x_prog("xrmss_" + to_string(att_dim_) + "_" + x_format_name(res_fmt_),
                      rms_stats_split(att_dim_, res_fmt_));
    }

GLuint GPU::x_rms_reduce(){ return x_prog("xrmsr", rms_stats_reduce()); }

GLuint GPU::x_rms_norm(bool use_eps_uniform){
        const bool fused = rms_fused() && act_fmt_ != XFormat::I8_4;
        return x_prog("xrmsn_" + to_string(att_dim_) + "_" + x_format_name(res_fmt_) + "_" +
                          x_format_name(act_fmt_) + (fused ? "_f" : "") +
                          (use_eps_uniform ? "_e" : ""),
                      rms_norm(att_dim_, res_fmt_, act_fmt_, fused, use_eps_uniform));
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
        return x_prog_cached(k,
            [&]{ return "xv_" + to_string(att_dim_) + "_" + x_format_name(act_fmt_) +
                        seg_suffix(segk) + (accumulate ? "_add" : ""); },
            [&]{ return ::att_v(c, act_fmt_); });
    }

GLuint GPU::x_v_fold(int n, bool accumulate){
        AttnConfig c = att_cfg();
        uint64_t k = key64(0x9e3779b97f4a7c15ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)(uint32_t)n);
        k = key64(k, (uint64_t)accumulate);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        return x_prog_cached(k,
            [&]{ return "xvf_" + to_string(att_dim_) + "_" + x_format_name(act_fmt_) +
                        "_" + to_string(n) + (accumulate ? "_add" : ""); },
            [&]{ return att_v_fold_shader(c, act_fmt_, n, accumulate); });
    }

// ROW2 (init_attention): the qkv plane is two rows deep, pair p at (p/2, p&1).
// The target's height is the layout's single source of truth -- every program
// that samples it needs the other address, and the program key carries "_r2"
// because the text differs.  Every other construction (the prefill batch
// plane, the v5 bias front, the unpaired store) leaves the height at 1 and
// keeps the shipped text.

GLuint GPU::x_kv_rope(int segk){
        AttnConfig c = att_cfg(segk);
        uint64_t k = key64(0x9e3779b97f4a7c15ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)(uint32_t)segk);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        k = key64(k, (uint64_t)c.qk_norm);
        k = key64(k, (uint64_t)(uint32_t)c.kv.texels);
        k = key64(k, (uint64_t)(uint32_t)c.kv.bits);
        k = key64(k, (uint64_t)(uint32_t)c.kv.codec);
        k = key64(k, (uint64_t)c.kv.vstep);
        return x_prog_cached(k,
            [&]{ return "xkv" + seg_suffix(segk) + ""; },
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

GLuint GPU::x_prob(){ return x_prog("xpr", att_prob(att_cfg())); }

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

GLuint GPU::x_q8_pair_logits(int rows, int cols, bool wrow){
        KMatvec s = kg_q8_pair_logits(rows, cols, wrow);
        s.act = act_fmt_;
        s.strip = mv_strip_k();
        s.lean = mv_lean();
        std::string key = "xq8pl_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + (wrow ? "_wr" : "") +
                          (s.lean ? "_lean" : "");
        // PROG_CACHE=1 (probe): a vocabulary head is one shape repeated over
        // every tile (only the last tile is short), yet each call regenerates
        // the full GLSL text and re-hashes it in x_prog.  The key names the
        // text, so a hit is the same program object.  Off by default.
        static const bool cache_on = env_flag("PROG_CACHE") &&
                                     !env_set("GLSL_OVERRIDE") && !env_set("GLSL_DUMP");
        std::string ckey = key;
        if (s.strip > 1) ckey += "_k" + to_string(s.strip);   // mv_gen_hard's suffix
        if (cache_on) {
                auto c = prog_cache_.find(ckey);
                if (c != prog_cache_.end()) return c->second;
        }
        GLuint p = x_prog(key, mv_gen_hard(s, key));
        if (cache_on) prog_cache_[ckey] = p;
        return p;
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

GLuint GPU::x_q8_pair_logits_k1(int rows, int cols, bool wrow){
        KMatvec s = kg_q8_pair_logits(rows, cols, wrow);
        s.act = act_fmt_;
        s.strip = 1;   // pinned: the qkv front keeps its K=1 text and pins
        s.lean = mv_lean();
        std::string key = "xq8pl1_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + (wrow ? "_wr" : "") +
                          (s.lean ? "_lean" : "");
        return x_prog(key, mv_gen_hard(s, key));
    }

// The FFN_MERGE families: two chunk loops in one main each, so the emitter has
// no strip axis for them and K=1 is the only form.  The keys are the ones the
// callers built themselves before the families were the generator's.
GLuint GPU::x_ffn_merged_swiglu(int n1, int n2, int cols, int hs){
        std::string key = "xq8psm_" + to_string(n1) + "_" + to_string(n2) + "_" +
                          to_string(cols) + "_" + x_format_name(ffn_fmt_) +
                          (hs ? "_h" + to_string(hs) : "");
        return x_prog(key, mv_gen_k1(kg_q8_pair_swiglu_merged(n1, n2, cols, ffn_fmt_, hs), key));
}

GLuint GPU::x_matvec_add_merged(int rows, int cols_half, XFormat xf){
        std::string key = "xq8am_" + to_string(rows) + "_" + to_string(cols_half) + "_" +
                          x_format_name(xf) + "_" + x_format_name(res_fmt_);
        return x_prog(key, mv_gen_k1(kg_q8_add_pair_merged(rows, cols_half, xf, res_fmt_,
                                                        res_fmt_), key));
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
        s.strip = mv_strip_k();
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
        s.strip = mv_strip_k();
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
        s.strip = mv_strip_k();
        std::string k = key;
        return x_prog(k, mv_gen_hard(s, k));
}

GLuint GPU::x_q8_pair_logits_k1_2d(int rows, int cols, bool wrow){
        KMatvec s = kg_q8_pair_logits(rows, cols, wrow);
        s.act = act_fmt_;
        s.strip = 1;
        s.lean = mv_lean();
        s.batched_y = true;
        std::string key = "xq8pl1_2d_" + to_string(rows) + "_" + to_string(cols) + "_" +
                          x_format_name(act_fmt_) + (wrow ? "_wr" : "") +
                          (s.lean ? "_lean" : "");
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

GLuint GPU::x_perm_row_2d(int tw, int H){
        std::string key = "perm_row_2d_" + to_string(tw) + "_" + to_string(H);
        return x_prog(key, ::perm_row_2d(tw, H));
}

GLuint GPU::x_rms_split_2d(){
        return x_prog("xrmss_2d_" + to_string(att_dim_) + "_" + x_format_name(res_fmt_),
                      rms_stats_split_2d(att_dim_, res_fmt_));
}

GLuint GPU::x_rms_reduce_2d(){
        return x_prog("xrmsr_2d", rms_stats_reduce_2d());
}

GLuint GPU::x_rms_norm_2d(bool use_eps_uniform){
        const bool fused = rms_fused() && act_fmt_ != XFormat::I8_4;
        return x_prog("xrmsn_2d_" + to_string(att_dim_) + "_" + x_format_name(res_fmt_) + "_" +
                          x_format_name(act_fmt_) + (fused ? "_f" : "") +
                          (use_eps_uniform ? "_e" : ""),
                      rms_norm_2d(att_dim_, res_fmt_, act_fmt_, fused, use_eps_uniform));
}

GLuint GPU::x_kv_rope_2d(){
        AttnConfig c = att_cfg(); c.p2d = true; c.qkv_triple = false;
        uint64_t k = key64(0x517cc1b727220a95ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        k = key64(k, (uint64_t)c.qk_norm);
        k = key64(k, (uint64_t)c.qkv_pair);
        k = key64(k, (uint64_t)(uint32_t)c.kv.texels);
        k = key64(k, (uint64_t)(uint32_t)c.kv.bits);
        k = key64(k, (uint64_t)(uint32_t)c.kv.codec);
        k = key64(k, (uint64_t)c.kv.vstep);
        return x_prog_cached(k,
            [&]{ return std::string("xkv_2d"); },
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

GLuint GPU::x_qrot_2d(){
        AttnConfig c = att_cfg(); c.p2d = true; c.qkv_triple = false;
        uint64_t k = key64(0x517cc1b727220a98ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)c.rope_none);
        k = key64(k, (uint64_t)c.qk_norm);
        k = key64(k, (uint64_t)c.qkv_pair);
        return x_prog_cached(k,
            [&]{ return std::string("xqr_2d"); },
            [&]{ return att_qrot(c); });
}

GLuint GPU::x_score_2d(int qb, bool q_from_qkv){
        AttnConfig c = att_cfg(); c.p2d = true; c.qkv_triple = false;
        c.qbatch = qb;
        c.q_from_qkv = q_from_qkv;
        c.q_width = q_from_qkv ? p2d_qkv_.w : c.dim / 2;
        c.q_rows = qb;
        uint64_t k = key64(0x517cc1b727220a99ull, att_cfg_epoch_);
        k = key64(k, (uint64_t)(uint32_t)qb);
        k = key64(k, (uint64_t)q_from_qkv);
        k = key64(k, (uint64_t)(uint32_t)c.q_width);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        k = key64(k, (uint64_t)c.qk_norm);
        return x_prog_cached(k,
            [&]{ return "xsc_2d_" + to_string(qb) + (c.causal ? "_c" : "_bi") +
                        (c.rope_none ? "_nr" : "") + (q_from_qkv ? "_qkvq" : ""); },
            [&]{ return att_score(c); });
}

GLuint GPU::x_stats_2d(int qb){
        AttnConfig c = att_cfg(); c.p2d = true; c.qkv_triple = false;
        c.qbatch = qb;
        c.stats_batched = true;
        c.stats_rows = qb;
        uint64_t k = key64(0x517cc1b727220a9aull, att_cfg_epoch_);
        k = key64(k, (uint64_t)(uint32_t)qb);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        return x_prog_cached(k,
            [&]{ return "xst_2d_" + to_string(qb) + (c.causal ? "_c" : "_bi") +
                        (c.rope_none ? "_nr" : ""); },
            [&]{ return ::att_stats(c); });
}

GLuint GPU::x_v_2d(int qb){
        AttnConfig c = att_cfg(); c.p2d = true; c.qkv_triple = false;
        c.qbatch = qb;
        c.v_batch = true;
        c.stats_batched = true;
        c.stats_rows = qb;
        uint64_t k = key64(0x517cc1b727220a9bull, att_cfg_epoch_);
        k = key64(k, (uint64_t)(uint32_t)qb);
        k = key64(k, (uint64_t)(uint32_t)act_fmt_);
        k = key64(k, (uint64_t)c.causal);
        k = key64(k, (uint64_t)c.rope_none);
        return x_prog_cached(k,
            [&]{ return "xv_2d_" + to_string(qb) + "_" + x_format_name(act_fmt_) +
                        (c.causal ? "_c" : "_bi") + (c.rope_none ? "_nr" : ""); },
            [&]{ return ::att_v(c, act_fmt_); });
}
