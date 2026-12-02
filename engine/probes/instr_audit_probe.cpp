// What does a matvec fragment actually cost on the QPU?
//
// kernel_gen's kg_matvec_budget() is a planning number: 14 instructions a
// column-strip step plus 6, for every family and both weight codecs.  The
// design record (docs/stack-redesign.md) turns that into "about 2.2
// instructions a weight" for a q8 matvec, and the wall clock turns out to be
// about 9.6 QPU cycles a weight -- so either the count or its unit is wrong,
// and the difference is what makes "obvious" optimisations measure as nothing.
//
// This probe measures the pair instead of arguing about it.  For each of the
// seven kernel shapes the runtime actually asks for -- and, for the five live
// q8 families, at every activation format the ACT axis can name (I16_2, I8_4,
// I16_1, F32, BF16) -- it:
//
//   time   runs one draw of the kernel's natural target size, best-of-N, and
//          prints ms a draw, fragments, ns a fragment and the hand prediction;
//   dump    compiles and draws each kernel once with a KERNEL marker before it,
//          so VC4_DEBUG=qpu output redirected to a file can be segmented and
//          parsed by the same binary ("parse");
//   parse  reads such a log, counts the 0x... lines of every
//          MESA_SHADER_FRAGMENT block, splits them into nop / alu / tmu /
//          uniform reads, and multiplies a rolled loop's body by its trip
//          count so "instructions a fragment" means "instructions one
//          invocation executes", not "lines in the listing".
//
// The instruction counts are the board's QPU disassembly; on the laptop the
// time columns are still meaningful and parse has nothing to read.
//
// build: make -C engine probes/instr_audit_probe
//        make -C engine probes/instr_audit_probe_pi CROSS_SYSROOT=<sysroot>
// run:   ./instr_audit_probe [time] [--reps N] [--iters N] [--strip K] [--only i]
//        VC4_DEBUG=qpu ./instr_audit_probe dump > dump.txt 2>&1
//        ./instr_audit_probe parse dump.txt
#include "egl_surfaceless.h"
#include "matvec_bench.h"

#include "kernel_gen.h"
#include "xformat.h"

#include <GLES2/gl2.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using std::string;
using std::to_string;
using std::vector;

// shaders_q4.cpp asks the GPU whether its vertex shader can do integer ops;
// no q4 kernel is built here.
bool gpu_q4_shift() { return false; }

static const int kDrawCap = 1024;  // gpu_internal.h: a draw never exceeds this
static const int kEmptyFrags = 1024;

// A weight plane taller than the driver's texture limit is clamped: the
// shader's row coordinates then clamp too, which is fine for the listing (the
// text and its instruction count do not depend on the height) and must be
// flagged for the time.  On VC4 the runtime does not ask for those shapes
// anyway: the logits are tiled at 1536 rows and the FFN hidden is split into
// 1216-row chunks, so the 6400-row logits and the 2432-row swiglu bodies are
// only executed on a driver whose limit is above them (Xe's is 16384).
static int g_max_tex = 2048;
static int plane_height(int rows) { return std::min(rows, g_max_tex); }

// The column iterations in the untiled body, mirrored from kernel_gen.cpp's
// Emit::steps(); the emitter does not export it.
static int body_steps(const KMatvec& s) {
    switch (s.family) {
        case KFamily::I16Row:
        case KFamily::I16Add:
            return (s.cols + 1) / 2;
        case KFamily::T3Row:
        case KFamily::T3Add:
            return (s.cols + 7) / 8;
        case KFamily::Q4Row:
        case KFamily::Q4Add:
            return (s.cols + 31) / 32;
        default:
            return s.cols / 4;
    }
}

// The activation formats the ACT axis can name (engine/src/switches.cpp), in
// the order the report reads them: the shipped default first.  Every one of
// them is a q8 family's accepted input (weight_format.h's kActAll), so the
// same kernel spec differs only in how it decodes X.
static const XFormat kActs[] = {XFormat::I16_2, XFormat::I8_4, XFormat::I16_1,
                                XFormat::F32, XFormat::BF16};
static const int kActCount = (int)(sizeof(kActs) / sizeof(kActs[0]));

// texture2D calls one X4Q -- four activations -- makes in a format.  The
// q8 bodies fetch a step's activations through X4Q, except I16_2, whose pair
// families read the same two texels by hand (2 calls too); either way the
// parser divides the body's TMU count by this to recover the compiler's unroll
// factor, so it has to be exact.
static int x_fetch4(XFormat f) {
    switch (f) {
        case XFormat::I8_4:  return 1;  // one texel, four bytes
        case XFormat::I16_2: return 2;  // two texels, two values each
        case XFormat::BF16:  return 2;  // two texels, two values each
        case XFormat::I16_1: return 4;  // one value a texel
        case XFormat::F32:   return 4;  // one value a texel
        default:             return 4;
    }
}

// Texture fetches one column step's GLSL makes: the activation decode plus the
// weight planes.  The parser uses it to tell how far the compiler unrolled a
// rolled loop: the body's fetch count divided by this is the unroll factor.
static int fetches_per_step(const KMatvec& s) {
    const int xf = x_fetch4(s.act);
    switch (s.family) {
        case KFamily::PairLogits:  // X + two weight rows
        case KFamily::AddPair:     // X + two weight rows
            return xf + 2;
        case KFamily::PairSwiglu:  // X + gate and up, two rows each
            // Four rows a fragment is one activation pair and eight weight
            // rows: gate and up at r0..r3 (body_pair_swiglu4).
            return s.rows_per_frag == 4 ? xf + 8 : xf + 4;
        case KFamily::PairFused:   // X + two weight rows
            return xf + 2;
        case KFamily::SingleRow:   // X + one weight row
        case KFamily::Add:         // X + one weight row
            return xf + 1;
        case KFamily::I16Row:      // X2Q fetches a pair; act is always I16_2 here
        case KFamily::I16Add:
            return 2;
        default:
            return 1;
    }
}

// ---- probe-local variant texts ---------------------------------------------
//
// The shipped emitter is never touched.  A variant rewrites the text
// kg_matvec() returns, in place, so the same binary measures the shipped body
// and one variation of it back to back on the board.  Every rewrite says
// whether it found its pattern: a variant whose text did not change is a
// measurement of the shipped text and would be a lie if it were labelled.
//
// The one shape the variants are defined on is the shipped q8 pair_logits
// body at XFormat::I16_2, which is the 124-instruction step this audit is
// about.  Any other case is emitted unchanged and says so.
static const char* g_variant = "";

static bool repl(string& s, const string& from, const string& to) {
    if (from.empty()) return false;
    const size_t at = s.find(from);
    if (at == string::npos) return false;
    s.replace(at, from.size(), to);
    return true;
}
static bool repl_all(string& s, const string& from, const string& to) {
    if (from.empty()) return false;
    bool any = false;
    for (size_t at = s.find(from); at != string::npos; at = s.find(from, at + to.size())) {
        s.replace(at, from.size(), to);
        any = true;
    }
    return any;
}

// The step's two scales: 1/384 (one X texel, two q16 values) and 1/192
// (one column step).  A variant rewrites the shipped text, so it has to spell
// the coordinates the emitter spelled: at strip K the loop variable is
// "(q*K+k)" and the body appears K times.
static string fnum(double v) {
    char b[40];
    snprintf(b, sizeof b, "%.16g", v);
    return string(b);
}
static string apply_variant(const KMatvec& s, string text) {
    const string v = g_variant;
    if (v.empty() || v == "shipped") return text;
    if (s.family != KFamily::PairLogits || s.act != XFormat::I16_2) return text;
    const string AXW = to_string(x_texels(s.cols, s.act));
    const string COLS4 = to_string(s.cols / 4);
    const string ROWS = to_string(s.rows);
    const int K = s.strip < 1 ? 1 : s.strip;
    const string wt0 = "(float(r0)+0.5)/float(" + ROWS + ")";
    const string wt1 = "(float(r1)+0.5)/float(" + ROWS + ")";

    const bool hoist = v == "hoist" || v == "strength" || v == "both";
    const bool strength = v == "strength" || v == "both";
    const bool fold = v == "foldzp" || v == "both";
    const bool noflag = v == "noflag";
    const bool whileq = v == "whileq";
    if (!hoist && !fold && !noflag && !whileq) {
        printf("VARIANT '%s' is not a variant this probe knows\n", v.c_str());
        return text;
    }

    struct Sub { string from, to; bool all; };
    vector<Sub> subs;
    string decl, tail;
    int want = 0;

    for (int k = 0; k < K; ++k) {
        const string Q = K == 1 ? string("q") : "(q*" + to_string(K) + "+" + to_string(k) + ")";
        const string x1 = "vec2((float(2*" + Q + ")+0.5)/float(" + AXW + "),0.5)";
        const string x2 = "vec2((float(2*" + Q + "+1)+0.5)/float(" + AXW + "),0.5)";
        const string ws_ = "(float(" + Q + ")+0.5)/float(" + COLS4 + ")";
        const string w0s = "vec2(" + ws_ + "," + wt0 + ")";
        const string w1s = "vec2(" + ws_ + "," + wt1 + ")";
        // step k of a strip iteration is column q*K+k, i.e. g + k/192
        const double kofs = k * (1.0 / 192.0);
        if (hoist) {
            subs.push_back({w0s, strength ? "vec2(g+" + fnum(kofs + 0.5 / 192.0) + ",wt0)"
                                          : "vec2(" + ws_ + ",wt0)", false});
            subs.push_back({w1s, strength ? "vec2(g+" + fnum(kofs + 0.5 / 192.0) + ",wt1)"
                                          : "vec2(" + ws_ + ",wt1)", false});
            want += 2;
        }
        if (strength) {
            subs.push_back({x1, "vec2(g+" + fnum(kofs + 0.5 / 384.0) + ",0.5)", false});
            subs.push_back({x2, "vec2(g+" + fnum(kofs + 1.5 / 384.0) + ",0.5)", false});
            want += 2;
        }
    }
    if (hoist) decl += "float wt0=" + wt0 + ",wt1=" + wt1 + ";";
    if (strength) {
        decl = "float g=0.0;" + decl;
        // g advances by K column steps an iteration
        tail = "g+=" + fnum(K * (1.0 / 192.0)) + ";";
    }
    if (fold) {
        subs.push_back({"c*255.0-128.0;", "c*255.0;", true});
        subs.push_back({"float a0=dA(xa),a1=dB(xa),a2=dA(xb),a3=dB(xb);",
                        "float a0=dA(xa),a1=dB(xa),a2=dA(xb),a3=dB(xb);xsum+=a0+a1+a2+a3;", true});
        subs.push_back({"vec2 p1=enc16(s0,", "vec2 p1=enc16(s0-128.0*xsum,", false});
        subs.push_back({"p2=enc16(s1,", "p2=enc16(s1-128.0*xsum,", false});
        decl = "float xsum=0.0;" + decl;
        want += 4;  // the decode statement repeats per strip chain, counted once
    }
    if (noflag) {
        // u is always an integer in [0,65535], so u -= 65536*floor((u+32768)/65536)
        // is the same number without touching the ALU flags.
        subs.push_back({"float u=c.x*65280.0+c.y*255.0;if(u>=32767.5)u-=65536.0;return u;",
                        "float u=c.x*65280.0+c.y*255.0;"
                        "u-=65536.0*floor((u+32768.0)/65536.0);return u;", false});
        want += 1;
    }
    if (whileq) {
        subs.push_back({"for(int q=0;q<" + to_string((s.cols / 4) / K) + ";q++){",
                        "int q=0;while(q<" + to_string((s.cols / 4) / K) + "){", false});
        tail = "q++;";
        want += 1;
    }

    int did = 0;
    for (const Sub& sub : subs) {
        if (sub.all ? repl_all(text, sub.from, sub.to) : repl(text, sub.from, sub.to)) ++did;
    }
    if (!decl.empty()) did += repl(text, "for(int q=0;", decl + "for(int q=0;") ? 1 : 0;
    if (!tail.empty()) {
        // after the last accumulate, i.e. the last statement of the last strip
        // chain -- the closing brace count differs with K, the statement does not
        const string last = "w.w*a3;";
        const size_t at = text.rfind(last);
        if (at != string::npos) {
            text.insert(at + last.size(), tail);
            ++did;
        }
    }
    printf("VARIANT %s K=%d %s (%d/%d rewrites matched)\n", v.c_str(), K,
           did >= want ? "APPLIED" : "INCOMPLETE", did, want);
    return text;
}

struct Case {
    string name;
    KMatvec spec;
    XFormat act = XFormat::I16_2;  // the activation decode this case measures
    int rows = 0, cols = 0;
    int rpf = 1;       // rows a fragment
    int strip = 1;
    int steps = 0;     // untiled column iterations
    int fetch = 0;     // texture fetches a step
    int frags = 0;     // fragments in the one draw (capped)
    string text;
    GLuint w1 = 0, w2 = 0, x = 0, r = 0;
};

// The five live q8 families, one factory per shape, with the activation
// format as the caller's parameter.  A caller that sets only act gets the
// shipped spec otherwise (res/out/proj stay the family's defaults).
static KMatvec spec_pair_logits(XFormat a) {
    KMatvec s = kg_pair_logits(1536, 768, false);
    s.act = a;
    return s;
}
static KMatvec spec_pair_logits_6400(XFormat a) {
    KMatvec s = kg_pair_logits(6400, 768, false);
    s.act = a;
    return s;
}
static KMatvec spec_pair_swiglu(XFormat a) {
    KMatvec s = kg_pair_swiglu(2432, 768, false, 0);
    s.act = a;
    return s;
}
static KMatvec spec_add_pair_768(XFormat a) {
    KMatvec s = kg_add_pair(768, 768, false, false);
    s.act = a;
    return s;
}
static KMatvec spec_add_pair_1216(XFormat a) {
    KMatvec s = kg_add_pair(768, 1216, false, false);
    s.act = a;
    return s;
}
static KMatvec spec_single_row(XFormat a) {
    KMatvec s = kg_single_row(1536, 768, XFormat::I24_1, false);
    s.act = a;
    return s;
}
static KMatvec spec_i16_row(XFormat a) {
    (void)a;
    return kg_i16_row(768, 512, XFormat::I16_2, XFormat::I24_1);
}

// The rows-a-fragment arms: the four shapes the audit table names, with the
// row count as the variable, plus the pair-swish shape at the height the
// runtime actually runs it on this board (the FFN hidden split, 1216 rows).
// This is the one structural lever that could cut the per-weight work: one
// decoded activation pair serving four weight rows instead of two.
//
// kg_supported() is the arbiter of which of them exist.  A fragment stores one
// RGBA8 texel (= two q16 values) and the GL path has one colour attachment, so
// a q16 family's four rows have nowhere to go and the emitter refuses the spec;
// the one 4-row store it has is PairSwiglu's SwigluU8 (one u8 a row, four rows
// a texel).  A refused arm is printed, never silently dropped.
struct RpfArm {
    const char* name;
    KMatvec spec;
};
static vector<RpfArm> rpf_arms(int rpf) {
    vector<RpfArm> a;
    {   KMatvec s = kg_pair_logits(1536, 768, false); s.rows_per_frag = rpf;
        a.push_back({"kg_pair_logits(1536,768)", s}); }
    {   KMatvec s = kg_add_pair(768, 768, false, false); s.rows_per_frag = rpf;
        a.push_back({"kg_add_pair(768,768)", s}); }
    {   KMatvec s = kg_add_pair(768, 1216, false, false); s.rows_per_frag = rpf;
        a.push_back({"kg_add_pair(768,1216)", s}); }
    {   KMatvec s = kg_single_row(1536, 768, XFormat::I24_1, false); s.rows_per_frag = rpf;
        a.push_back({"kg_single_row(1536,768)", s}); }
    // The control pair at one shape: 2 rows (q16 pair out, shipped) and 4 rows
    // (u8 out, the emitter's only 4-row store).
    a.push_back({"kg_pair_swiglu(1216,768)", kg_pair_swiglu(1216, 768, false, 0)});
    if (rpf == 4)
        a.push_back({"kg_pair_swiglu4(1216,768)", kg_pair_swiglu4(1216, 768, 0)});
    return a;
}

static vector<Case> make_cases(int strip, int rpf) {
    vector<Case> v;
    auto finish = [&](Case c) {
        c.rpf = c.spec.rows_per_frag > 0 ? c.spec.rows_per_frag : 1;
        c.act = c.spec.act;
        c.rows = c.spec.rows;
        c.cols = c.spec.cols;
        c.strip = strip;
        c.spec.strip = strip;
        c.steps = body_steps(c.spec);
        c.fetch = fetches_per_step(c.spec);
        c.frags = std::min((c.rows + c.rpf - 1) / c.rpf, kDrawCap);
        c.text = kg_matvec(c.spec);
        if (g_variant && *g_variant && strcmp(g_variant, "shipped")) {
            // The variant is a text rewrite of the shipped body: the spec, the
            // store, the loop trip count and the fetch count are unchanged, so
            // the parse table's exec/weight stays comparable.
            c.text = apply_variant(c.spec, c.text);
            c.name += string("/v=") + g_variant;
        }
        v.push_back(c);
    };
    if (rpf > 0) {
        for (const RpfArm& arm : rpf_arms(rpf)) {
            Case c;
            c.spec = arm.spec;
            c.spec.strip = strip;
            c.name = string(arm.name) + " rpf=" + std::to_string(c.spec.rows_per_frag);
            finish(c);
        }
        return v;
    }
    // A shape at every activation format the ACT axis offers, the default
    // first.  The name carries the format so the parse table is self-labelling.
    auto all_acts = [&](const char* name, KMatvec (*spec)(XFormat)) {
        for (int a = 0; a < kActCount; ++a) {
            Case c;
            c.spec = spec(kActs[a]);
            c.name = string(name) + "/" + x_format_name(kActs[a]);
            finish(c);
        }
    };

    all_acts("kg_pair_logits(1536,768)", spec_pair_logits);
    all_acts("kg_add_pair(768,768)", spec_add_pair_768);
    all_acts("kg_add_pair(768,1216)", spec_add_pair_1216);
    all_acts("kg_pair_swiglu(2432,768)", spec_pair_swiglu);
    all_acts("kg_single_row(1536,768)", spec_single_row);
    // Two shapes the audit measured that the format sweep does not cover, kept
    // at the default format so the previous table stays comparable.
    for (KMatvec (*spec)(XFormat) : {spec_pair_logits_6400, spec_i16_row}) {
        Case c;
        c.spec = spec(XFormat::I16_2);
        c.name = c.spec.rows == 6400 ? "kg_pair_logits(6400,768)/x16_2"
                                     : "kg_i16_row(768,512)/x16_2";
        finish(c);
    }
    return v;
}

static vector<unsigned char> pattern(size_t n, unsigned seed) {
    vector<unsigned char> b(n);
    for (size_t i = 0; i < n; ++i) b[i] = (unsigned char)((i * 37 + 11 + seed * 13) % 255);
    return b;
}

// The activation plane the kernel reads, in the format under test, with the
// engine's own packing.  The width is x_texels(cols, f) because that is the
// number the emitted text carries as its literal AXW; a wider or narrower
// texture would make the decode read the wrong texels (and the wrong lanes).
static GLuint upload_x(int cols, XFormat f) {
    vector<float> xv((size_t)cols);
    for (int i = 0; i < cols; ++i) xv[(size_t)i] = 0.9f * sinf((float)i * 0.37f);
    return mb_texture(x_texels(cols, f), 1, x_pack(xv, f));
}

// The residual a matvec adds into: the add pair's res/out stay at their
// factory default (the packed q16 pair) whatever the activation format does.
static GLuint upload_r(int rows) {
    vector<float> rv((size_t)rows);
    for (int i = 0; i < rows; ++i) rv[(size_t)i] = 0.25f * sinf((float)i * 0.11f);
    return mb_texture(x_texels(rows, XFormat::I16_2), 1, x_pack(rv, XFormat::I16_2));
}

// One weight plane in the family's format.  Correctness does not matter here
// (the times and the listing do); a deterministic byte pattern does.
static GLuint upload_w(const KMatvec& s) {
    const int h = plane_height(s.rows);
    if (s.weight == KWeightCodec::I16) {
        // two i16 weights a texel, texels = (cols+1)/2 by rows
        const int tw = (s.cols + 1) / 2;
        return mb_texture(tw, h, pattern((size_t)tw * h * 4, 1));
    }
    const int tw = s.cols / 4;  // four q8 weights an RGBA8 texel
    return mb_texture(tw, h, pattern((size_t)tw * h * 4, 0));
}

static void prepare(Case& c) {
    c.w1 = upload_w(c.spec);
    if (c.spec.family == KFamily::PairSwiglu) c.w2 = upload_w(c.spec);
    c.x = upload_x(c.cols, c.act);
    if (c.spec.family == KFamily::AddPair || c.spec.family == KFamily::Add)
        c.r = upload_r(c.rows);
}

// One sampler a unit, assigned per family; a uniform location of -1 is a name
// the text does not carry and is skipped.
static void set1i(GLuint prog, const char* name, int unit) {
    const GLint loc = glGetUniformLocation(prog, name);
    if (loc >= 0) glUniform1i(loc, unit);
}
static void set1f(GLuint prog, const char* name, float v) {
    const GLint loc = glGetUniformLocation(prog, name);
    if (loc >= 0) glUniform1f(loc, v);
}
static void bind_case(const Case& c, GLuint prog) {
    glUseProgram(prog);
    set1f(prog, "ws", 1.0f / 1024.0f);
    set1f(prog, "ws1", 1.0f / 1024.0f);
    set1f(prog, "ws2", 1.0f / 1024.0f);
    set1f(prog, "ps", 1.0f);
    set1f(prog, "uo", 1.0f);
    set1f(prog, "xr", 0.0f);
    auto unit = [&](int u, GLuint tex, const char* a, const char* b) {
        glActiveTexture(GL_TEXTURE0 + (GLenum)u);
        glBindTexture(GL_TEXTURE_2D, tex);
        set1i(prog, a, u);
        if (b) set1i(prog, b, u);
    };
    if (c.spec.family == KFamily::PairSwiglu) {
        unit(0, c.w1, "W1", nullptr);
        unit(1, c.w2, "W2", nullptr);
        unit(2, c.x, "X", nullptr);
    } else if (c.spec.family == KFamily::AddPair) {
        unit(0, c.w1, "W", nullptr);
        unit(1, c.x, "X", nullptr);
        unit(2, c.r, "R", nullptr);
    } else {
        unit(0, c.w1, "W", nullptr);
        unit(1, c.x, "X", nullptr);
        if (c.r) unit(2, c.r, "R", nullptr);
    }
    glActiveTexture(GL_TEXTURE0);
}

static bool drew_something(MbTarget& t) {
    vector<unsigned char> px = mb_read(t);
    if (px.size() < 16) return false;
    unsigned orv = 0, andv = 0xff;
    for (int i = 0; i < 16; ++i) { orv |= px[(size_t)i]; andv &= px[(size_t)i]; }
    printf("px=");
    for (int i = 0; i < 8; ++i) printf("%02x", px[(size_t)i]);
    printf("%s", (orv == 0 || andv == 0xff) ? " (uniform: draw may not have run)" : "");
    return !(orv == 0 || andv == 0xff);
}
static int weights_per_frag(const Case& c) {
    const int planes = c.spec.family == KFamily::PairSwiglu ? 2 : 1;
    return c.rpf * c.cols * planes;
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               MbClock::now().time_since_epoch()).count();
}

// Best-of-reps of iters draws a point.  The first draw is discarded, and
// each rep is timed end to end with a glFinish, so the number includes the job
// submit the engine pays too.
static double time_program(GLuint prog, const Case* c, MbTarget& out, int vw, int vh,
                           int iters, int reps) {
    glBindFramebuffer(GL_FRAMEBUFFER, out.fbo);
    glViewport(0, 0, vw, vh);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        glFinish();
        const double t0 = now_ms();
        for (int i = 0; i < iters; ++i) glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();
        best = std::min(best, (now_ms() - t0) / iters);
    }
    (void)c;
    (void)prog;
    return best;
}

// The engine's es3ify (gpu_prog.cpp): a bit-cast codec (F32, BF16) is ESSL
// 3.00 only, and the engine adds the #version line, renames the removed
// gl_FragColor and aliases texture2D whenever the text carries
// uintBitsToFloat/floatBitsToUint.  Mirrored here so the probe compiles the
// text the engine compiles, not a fallback of its own.
static string es3ify(const string& src) {
    string body = src;
    for (size_t at = body.find("gl_FragColor"); at != string::npos;
         at = body.find("gl_FragColor", at + 12))
        body.replace(at, 12, "frag_color");
    return "#version 300 es\nprecision highp float;\nout vec4 frag_color;\n"
           "#define texture2D texture\n#define textureCube texture\n" + body;
}

// mb_program, but with the vertex stage upgraded to the fragment stage's
// language: a program cannot link an ESSL 3.00 stage against an ESSL 1.00 one
// ("all shaders must use same shading language version"), which is why the
// engine's es3ify rewrites both.
static GLuint build_es3_program(const string& fs) {
    const string vs = "#version 300 es\n#define attribute in\n"
                      "attribute vec2 p; void main(){gl_Position=vec4(p,0.,1.);}";
    GLuint v = mb_compile(GL_VERTEX_SHADER, vs);
    GLuint f = mb_compile(GL_FRAGMENT_SHADER, es3ify(fs));
    if (!v || !f) return 0;
    GLuint p = glCreateProgram();
    glAttachShader(p, v);
    glAttachShader(p, f);
    glBindAttribLocation(p, 0, "p");
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[8192] = {0};
        glGetProgramInfoLog(p, sizeof(log) - 1, nullptr, log);
        printf("LINK FAIL: %s\n", log);
        return 0;
    }
    return p;
}

static GLuint build_program(const Case& c) {
    const bool es3 = c.text.find("uintBitsToFloat") != string::npos ||
                     c.text.find("floatBitsToUint") != string::npos;
    GLuint p = es3 ? build_es3_program(c.text) : mb_program(c.text);
    if (!p) {
        printf("PROGRAM FAIL %s\n", c.name.c_str());
        return 0;
    }
    return p;
}

static void draw_once(const Case& c, GLuint prog, MbTarget& out) {
    glBindFramebuffer(GL_FRAMEBUFFER, out.fbo);
    glViewport(0, 0, out.w, out.h);
    bind_case(c, prog);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();
}

// The instruction count the hand formula predicts for one fragment: the
// per-strip-step budget times the loop's steps.  kg_matvec_budget() is per
// strip step, so a kernel at K=1 pays steps * budget.
static int instr_predicted(const Case& c) {
    const int iters = c.steps / c.strip;
    return iters * kg_matvec_budget(c.spec);
}

static int run_time(vector<Case>& cases, int reps, int iters, int only) {
    // The empty draw: one fixed-cost datum for the whole table.  It is a
    // different program, so it is only timed here, never dumped.
    const string empty_src = "precision highp float;void main(){gl_FragColor=vec4(0.5);}";
    GLuint ep = mb_program(empty_src);
    MbTarget eout = mb_target(kEmptyFrags, 1);
    double empty_ms = 0;
    if (ep) {
        glUseProgram(ep);
        empty_ms = time_program(ep, nullptr, eout, kEmptyFrags, 1, iters, reps);
        glDeleteFramebuffers(1, &eout.fbo);
        glDeleteTextures(1, &eout.tex);
    }

    printf("\n%-38s %-6s %5s %5s %6s %6s %9s %9s %10s %9s %8s %8s\n",
           "kernel", "act", "rows", "cols", "strip", "frags", "ms/draw",
           "ns/frag", "instr_pred", "i/weight", "wplane", "loop");
    for (size_t i = 0; i < cases.size(); ++i) {
        if (only >= 0 && (int)i != only) continue;
        Case& c = cases[i];
        if (c.text.empty()) continue;  // refused by kg_supported, reported in main
        GLuint prog = build_program(c);
        if (!prog) continue;
        MbTarget out = mb_target(c.frags, 1);
        glUseProgram(prog);
        bind_case(c, prog);
        draw_once(c, prog, out);
        const double ms = time_program(prog, &c, out, c.frags, 1, iters, reps);
        printf("TIME %-3zu %-38s xfmt=%-6s rows=%-5d cols=%-4d strip=%d frags=%-5d ms=%.4f "
               "ns_frag=%.1f instr_pred=%-5d wpf=%d wplane=%d capped=%d net_ns_frag=%.1f ",
               i, c.name.c_str(), x_format_name(c.act), c.rows, c.cols, c.strip,
               c.frags, ms,
               ms * 1e6 / c.frags, instr_predicted(c), weights_per_frag(c),
               plane_height(c.rows), c.rows > g_max_tex ? 1 : 0,
               (ms - empty_ms) * 1e6 / c.frags);
        drew_something(out);
        printf("\n");
        glDeleteFramebuffers(1, &out.fbo);
        glDeleteTextures(1, &out.tex);
        glDeleteProgram(prog);
    }
    printf("EMPTY ms=%.4f frags=%d (fixed cost of one draw at %d fragments)\n",
           empty_ms, kEmptyFrags, kEmptyFrags);
    return 0;
}

static int run_dump(vector<Case>& cases, int only) {
    for (size_t i = 0; i < cases.size(); ++i) {
        if (only >= 0 && (int)i != only) continue;
        Case& c = cases[i];
        if (c.text.empty()) continue;  // refused by kg_supported, reported in main
        // The marker is what "parse" joins a MESA_SHADER_FRAGMENT block to.
        printf("KERNEL %zu %s xfmt=%s rows=%d cols=%d strip=%d steps=%d frags=%d "
               "wpf=%d fetch=%d wplane=%d\n",
               i, c.name.c_str(), x_format_name(c.act), c.rows, c.cols, c.strip,
               c.steps, c.frags, weights_per_frag(c), c.fetch, plane_height(c.rows));
        GLuint prog = build_program(c);
        if (!prog) continue;
        MbTarget out = mb_target(c.frags, 1);
        draw_once(c, prog, out);
        printf("DRAWN %zu\n", i);
        glDeleteFramebuffers(1, &out.fbo);
        glDeleteTextures(1, &out.tex);
        glDeleteProgram(prog);
    }
    printf("END\n");
    return 0;
}
// The emitted text, one statement a line.  Nothing else can answer "what is
// inside the loop?" -- the QPU listing is a schedule of it, and the emitter's
// own source is assembled from four string builders.
static void print_text(const string& t) {
    int depth = 0;
    for (size_t i = 0; i < t.size(); ++i) {
        const char c = t[i];
        putchar(c);
        if (c == '{') ++depth;
        if (c == '}') --depth;
        if (c == ';' || c == '{' || c == '}') {
            if (i + 1 < t.size() && t[i + 1] != '}') putchar('\n');
            for (int d = 0; d < depth && c != '}'; ++d) putchar(' ');
        }
    }
    putchar('\n');
}

static int run_text(vector<Case>& cases, int only) {
    for (size_t i = 0; i < cases.size(); ++i) {
        if (only >= 0 && (int)i != only) continue;
        const Case& c = cases[i];
        if (c.text.empty()) continue;
        printf("TEXT %zu %s xfmt=%s rows=%d cols=%d strip=%d steps=%d fetch=%d\n",
               i, c.name.c_str(), x_format_name(c.act), c.rows, c.cols, c.strip,
               c.steps, c.fetch);
        print_text(c.text);
        printf("ENDTEXT %zu\n", i);
    }
    return 0;
}

// ---- the QPU listing -------------------------------------------------------

// One MESA_SHADER_FRAGMENT prog block of a VC4_DEBUG=qpu log.  A line is
// "0x<16 hex> <add op> <dst>, ... ; <mul op> <dst>, ..." (or branch/load_imm),
// so the add/mul slots and the operand text are all the parser needs.
struct Insn {
    string text;
    bool branch = false, nop = false, tmu = false, alu = false, uni = false;
    bool setup = false;   // writes TMU0_S/TMU1_S: one per texture2D call
    long target = -1;     // absolute instruction index, from the relative branch
};

struct Block {
    int prog_id = -1, variant = 0;
    vector<Insn> ins;
};

struct Mark {
    int idx = -1;
    string name, act;
    int rows = 0, cols = 0, strip = 1, steps = 0, frags = 0, wpf = 0, fetch = 0;
};

static bool starts_with(const string& s, const char* p) {
    return s.compare(0, strlen(p), p) == 0;
}

static int kv_int(const string& line, const char* key) {
    const string k = string(key) + "=";
    const size_t p = line.find(k);
    return p == string::npos ? -1 : atoi(line.c_str() + p + k.size());
}

static string kv_str(const string& line, const char* key) {
    const string k = string(key) + "=";
    const size_t p = line.find(k);
    if (p == string::npos) return string();
    size_t e = p + k.size(), q = e;
    while (q < line.size() && line[q] != ' ') ++q;
    return line.substr(e, q - e);
}

// A branch's operand is a byte offset relative to the next instruction (8
// bytes an instruction), so a loop shows as a negative offset; the parser turns
// it into an absolute index in run_parse().
static void classify(Insn& in, long index) {
    const string& t = in.text;
    if (starts_with(t, "branch")) {
        in.branch = true;
        const size_t sp = t.rfind(' ');
        if (sp != string::npos) {
            const long off = strtol(t.c_str() + sp + 1, nullptr, 10);
            in.target = index + off / 8;
        }
        return;
    }
    in.setup = t.find("tmu0_s") != string::npos || t.find("tmu1_s") != string::npos;
    in.tmu = t.find("load_tmu") != string::npos || in.setup ||
             t.find("tmu0_t") != string::npos || t.find("tmu1_t") != string::npos;
    in.uni = t.find("uni") != string::npos;
    size_t semi = t.find(" ; ");
    string add = semi == string::npos ? t : t.substr(0, semi);
    string mul = semi == string::npos ? string() : t.substr(semi + 3);
    // A signal word is printed before the add opcode ("sig_switch nop ; nop").
    auto strip_sig = [](string s) {
        for (;;) {
            const size_t sp = s.find(' ');
            if (sp == string::npos) break;
            const string tok = s.substr(0, sp);
            if (starts_with(tok, "sig_") || starts_with(tok, "load_tmu"))
                s = s.substr(sp + 1);
            else
                break;
        }
        return s;
    };
    add = strip_sig(add);
    mul = strip_sig(mul);
    in.nop = starts_with(add, "nop") && (mul.empty() || starts_with(mul, "nop"));
    in.alu = !in.nop && !in.tmu;
}

static int run_parse(const string& path) {
    FILE* f = fopen(path.c_str(), "r");
    if (!f) {
        printf("parse: cannot open %s\n", path.c_str());
        return 2;
    }
    vector<Mark> marks;
    vector<Block> blocks;
    char buf[8192];
    while (fgets(buf, sizeof buf, f)) {
        string line(buf);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        // VC4_DEBUG=qpu prints through mesa_logi, so every line a message prefix.
        for (const char* pre : {"MESA: info: ", "MESA: error: "}) {
            if (starts_with(line, pre)) { line.erase(0, strlen(pre)); break; }
        }
        if (starts_with(line, "KERNEL ")) {
            Mark m;
            char name[256] = {0};
            if (sscanf(line.c_str(), "KERNEL %d %255s", &m.idx, name) == 2) m.name = name;
            m.act = kv_str(line, "xfmt");
            m.rows = kv_int(line, "rows");
            m.cols = kv_int(line, "cols");
            m.strip = kv_int(line, "strip");
            m.steps = kv_int(line, "steps");
            m.frags = kv_int(line, "frags");
            m.wpf = kv_int(line, "wpf");
            m.fetch = kv_int(line, "fetch");
            marks.push_back(m);
        } else if (starts_with(line, "MESA_SHADER_FRAGMENT prog ")) {
            Block b;
            if (sscanf(line.c_str(), "MESA_SHADER_FRAGMENT prog %d/%d", &b.prog_id,
                       &b.variant) != 2) {
                b.prog_id = (int)blocks.size();
            }
            blocks.push_back(b);
        } else if (starts_with(line, "0x") && line.size() > 18 && !blocks.empty()) {
            Insn in;
            in.text = line.size() > 19 ? line.substr(19) : line.substr(18);
            classify(in, (long)blocks.back().ins.size());
            blocks.back().ins.push_back(in);
        }
    }
    fclose(f);

    printf("== instr_audit_probe parse %s ==\n", path.c_str());
    printf("marks %zu  fragment blocks %zu\n", marks.size(), blocks.size());
    if (marks.size() != blocks.size())
        printf("WARN: marker/block counts differ; pairing by order, the tail is unpairable\n");

    printf("\n%-3s %-38s %-6s %6s %6s %6s %7s %7s %6s %7s %7s %7s %7s\n",
           "i", "kernel", "act", "total", "loop", "body", "iters", "unroll",
           "exec", "nop", "tmu", "alu", "uni");
    for (size_t i = 0; i < blocks.size() && i < marks.size(); ++i) {
        const Block& b = blocks[i];
        const Mark& m = marks[i];
        const int n = (int)b.ins.size();
        long loop_at = -1, loop_target = -1;
        for (int k = 0; k < n; ++k) {
            if (b.ins[(size_t)k].branch && b.ins[(size_t)k].target >= 0 &&
                b.ins[(size_t)k].target <= k) {
                loop_at = k;
                loop_target = b.ins[(size_t)k].target;
                break;
            }
        }
        long exec = n;
        long body = 0, iters = 0, unroll = 0;
        // Counting is over the executed stream, so the loop body is weighted by
        // its trip count and the prologue/epilogue once.
        long nops = 0, tmus = 0, alus = 0, unis = 0;
        auto count = [&](long from, long to, long weight) {
            for (long k = from; k <= to; ++k) {
                const Insn& in = b.ins[(size_t)k];
                if (in.tmu) tmus += weight;
                else if (in.nop) nops += weight;
                if (in.alu) alus += weight;
                if (in.uni) unis += weight;
            }
        };
        if (loop_at >= 0) {
            body = loop_at - loop_target + 1;
            // One texture2D call is one mov into TMU0_S; the step's fetch count
            // over that says how far the compiler unrolled the loop.
            long setup_body = 0;
            for (long k = loop_target; k <= loop_at; ++k)
                if (b.ins[(size_t)k].setup) ++setup_body;
            const long base_iters = m.strip > 0 ? m.steps / m.strip : 0;
            // A K>1 body carries K sub-bodies, so K steps' worth of fetches are
            // in one iteration before any compiler unrolling.
            const long per_iter_fetch = (long)m.fetch * (m.strip > 0 ? m.strip : 1);
            if (per_iter_fetch > 0 && setup_body > 0 && setup_body % per_iter_fetch == 0) {
                unroll = setup_body / per_iter_fetch;
                if (unroll < 1) unroll = 1;
            }
            iters = unroll > 0 ? base_iters / unroll : base_iters;
            if (iters < 1) iters = 1;
            exec = loop_target + iters * body + (n - 1 - loop_at);
            count(0, loop_target - 1, 1);
            count(loop_target, loop_at, iters);
            count(loop_at + 1, n - 1, 1);
        } else {
            count(0, n - 1, 1);
        }
        printf("%-3zu %-38s %-6s %6d %6ld %6ld %7ld %7ld %6ld %7ld %7ld %7ld %7ld\n", i,
               m.name.c_str(), m.act.c_str(), n, loop_at >= 0 ? 1L : 0L, body, iters,
               unroll, exec, nops, tmus, alus, unis);
        printf("    exec/frag=%ld instr/weight=%.4f nop_share=%.3f tmu_share=%.3f "
               "uni_share=%.3f",
               exec, m.wpf > 0 ? (double)exec / m.wpf : 0.0,
               exec > 0 ? (double)nops / exec : 0.0,
               exec > 0 ? (double)tmus / exec : 0.0,
               exec > 0 ? (double)unis / exec : 0.0);
        if (loop_target >= 0)
            printf(" loop=[%ld..%ld] of %d", loop_target, loop_at, n);
        printf("\n");
    }
    printf("\nexec is one fragment invocation's instruction count: a rolled loop's body\n"
           "times its trip count (steps/strip, divided by the compiler's unroll factor,\n"
           "which the body's TMU count over the step's fetch count gives).\n");
    return 0;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    string mode = "time", file;
    int reps = 5, iters = 5, strip = 1, rpf = 0, only = -1;
    for (int i = 1; i < argc; ++i) {
        const string a = argv[i];
        if (a == "time" || a == "dump" || a == "parse" || a == "text") mode = a;
        else if (a == "--reps" && i + 1 < argc) reps = atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = atoi(argv[++i]);
        else if (a == "--strip" && i + 1 < argc) strip = atoi(argv[++i]);
        else if (a == "--rpf" && i + 1 < argc) rpf = atoi(argv[++i]);
        else if (a == "--only" && i + 1 < argc) only = atoi(argv[++i]);
        else if (a == "--file" && i + 1 < argc) file = argv[++i];
        else if (a == "--variant" && i + 1 < argc) g_variant = argv[++i];
        else if (!a.empty() && a[0] != '-' && a != "time" && a != "dump" &&
                 a != "parse" && a != "text") {
            file = a;  // "parse <log>"
            mode = "parse";
        } else {
            printf("usage: %s [time|dump|parse|text] [--reps N] [--iters N] [--strip K] "
                   "[--rpf N] [--only i] [--file log] "
                   "[--variant shipped|hoist|strength|foldzp]\n", argv[0]);
            return 2;
        }
    }
    if (reps < 1) reps = 1;
    if (iters < 1) iters = 1;
    if (strip < 1) strip = 1;

    if (mode == "parse") return run_parse(file);

    // F32 and BF16 decode with a bit-cast, which is ESSL 3.00.  vc4 does not
    // advertise ES3 on its own, so offer the driver the same Mesa override the
    // engine does (gpu_gl.cpp) and ask for an ES3 context, falling back to ES2;
    // every other format's text is ESSL 1.00 and the context version alone is
    // measured not to move its code.
    setenv("MESA_GLES_VERSION_OVERRIDE", "3.0", 0);
    setenv("MESA_GLSL_VERSION_OVERRIDE", "300", 0);
    EglSurfaceless e = egl_surfaceless_init(3);
    if (!e.ok()) e = egl_surfaceless_init(2);
    if (!e.ok()) return 1;
    GLint max_tex = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_tex);
    g_max_tex = max_tex > 0 ? max_tex : 2048;
    printf("== instr_audit_probe ==\nmode %s\nrenderer %s\nversion %s\nglsl %s\n"
           "max texture %d\n",
           mode.c_str(), (const char*)glGetString(GL_RENDERER),
           (const char*)glGetString(GL_VERSION),
           (const char*)glGetString(GL_SHADING_LANGUAGE_VERSION), g_max_tex);
    mb_quad();

    vector<Case> cases = make_cases(strip, rpf);
    string arms = rpf > 0 ? " rows-a-fragment " + std::to_string(rpf) : string();
    printf("spec %zu kernels, strip %d%s\n", cases.size(), strip, arms.c_str());
    int refused = 0;
    for (Case& c : cases) {
        if (c.text.empty()) {
            // A forced row count that the emitter has no store for.  That is a
            // result, not a bad caller: report it and measure the rest.
            printf("REFUSED %s (kg_supported: no store for this rows-a-fragment; "
                   "kg_matvec returned an empty text)\n", c.name.c_str());
            ++refused;
            continue;
        }
        prepare(c);
    }
    // The shipped table must be fully emitted; only a forced row count may be
    // refused, and it says so above.
    if (refused && rpf <= 0) return 1;
    if (mode == "text") return run_text(cases, only);
    if (mode == "dump") return run_dump(cases, only);
    return run_time(cases, reps, iters, only);
}


