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
// seven kernel specs the runtime actually asks for it:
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

// Texture fetches one column step's GLSL makes.  The parser uses it to tell
// how far the compiler unrolled a rolled loop: the body's fetch count divided
// by this is the unroll factor.
static int fetches_per_step(const KMatvec& s) {
    switch (s.family) {
        case KFamily::PairLogits:  // 2 X + 2 W
        case KFamily::AddPair:     // 2 X + 2 W
            return 4;
        case KFamily::PairSwiglu:  // 2 X + 4 W (gate and up, two rows)
            return 6;
        case KFamily::PairFused:   // 2 X + 2 W
            return 4;
        case KFamily::SingleRow:   // 2 X + 1 W
        case KFamily::Add:         // 2 X + 1 W
            return 3;
        case KFamily::I16Row:      // 1 X (X2Q fetches a pair) + 1 W
        case KFamily::I16Add:
            return 2;
        default:
            return 1;
    }
}

struct Case {
    string name;
    KMatvec spec;
    int rows = 0, cols = 0;
    int rpf = 1;       // rows a fragment
    int strip = 1;
    int steps = 0;     // untiled column iterations
    int fetch = 0;     // texture fetches a step
    int frags = 0;     // fragments in the one draw (capped)
    string text;
    GLuint w1 = 0, w2 = 0, x = 0, r = 0;
};

static vector<Case> make_cases(int strip) {
    vector<Case> v;
    auto finish = [&](Case c) {
        c.rpf = c.spec.rows_per_frag > 0 ? c.spec.rows_per_frag : 1;
        c.rows = c.spec.rows;
        c.cols = c.spec.cols;
        c.strip = strip;
        c.spec.strip = strip;
        c.steps = body_steps(c.spec);
        c.fetch = fetches_per_step(c.spec);
        c.frags = std::min((c.rows + c.rpf - 1) / c.rpf, kDrawCap);
        c.text = kg_matvec(c.spec);
        v.push_back(c);
    };

    {
        Case c;
        c.name = "kg_pair_logits(1536,768)";
        c.spec = kg_pair_logits(1536, 768, false);
        c.spec.act = XFormat::I16_2;
        finish(c);
    }
    {
        Case c;
        c.name = "kg_pair_logits(6400,768)";
        c.spec = kg_pair_logits(6400, 768, false);
        c.spec.act = XFormat::I16_2;
        finish(c);
    }
    {
        Case c;
        c.name = "kg_pair_swiglu(2432,768)";
        c.spec = kg_pair_swiglu(2432, 768, false, 0);
        c.spec.act = XFormat::I16_2;
        finish(c);
    }
    {
        Case c;
        c.name = "kg_add_pair(768,768)";
        c.spec = kg_add_pair(768, 768, false, false);
        finish(c);
    }
    {
        Case c;
        c.name = "kg_add_pair(768,1216)";
        c.spec = kg_add_pair(768, 1216, false, false);
        finish(c);
    }
    {
        Case c;
        c.name = "kg_single_row(1536,768)";
        c.spec = kg_single_row(1536, 768, XFormat::I24_1, false);
        c.spec.act = XFormat::I16_2;
        finish(c);
    }
    {
        Case c;
        c.name = "kg_i16_row(768,512)";
        c.spec = kg_i16_row(768, 512, XFormat::I16_2, XFormat::I24_1);
        finish(c);
    }
    return v;
}

static vector<unsigned char> pattern(size_t n, unsigned seed) {
    vector<unsigned char> b(n);
    for (size_t i = 0; i < n; ++i) b[i] = (unsigned char)((i * 37 + 11 + seed * 13) % 255);
    return b;
}

// The activations and the residual the kernel reads: one signed vector each,
// the engine's own q16-pair packing.
static GLuint upload_x(int cols) {
    vector<float> xv((size_t)cols);
    for (int i = 0; i < cols; ++i) xv[(size_t)i] = 0.9f * sinf((float)i * 0.37f);
    return mb_texture(x_texels(cols, XFormat::I16_2), 1, x_pack(xv, XFormat::I16_2));
}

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
    c.x = upload_x(c.cols);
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

static GLuint build_program(const Case& c) {
    GLuint p = mb_program(c.text);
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

    printf("\n%-28s %5s %5s %6s %6s %9s %9s %10s %9s %8s %8s\n",
           "kernel", "rows", "cols", "strip", "frags", "ms/draw", "ns/frag",
           "instr_pred", "i/weight", "wplane", "loop");
    for (size_t i = 0; i < cases.size(); ++i) {
        if (only >= 0 && (int)i != only) continue;
        Case& c = cases[i];
        GLuint prog = build_program(c);
        if (!prog) continue;
        MbTarget out = mb_target(c.frags, 1);
        glUseProgram(prog);
        bind_case(c, prog);
        draw_once(c, prog, out);
        const double ms = time_program(prog, &c, out, c.frags, 1, iters, reps);
        printf("TIME %-3zu %-24s rows=%-5d cols=%-4d strip=%d frags=%-5d ms=%.4f "
               "ns_frag=%.1f instr_pred=%-5d wpf=%d wplane=%d capped=%d net_ns_frag=%.1f ",
               i, c.name.c_str(), c.rows, c.cols, c.strip, c.frags, ms,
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
        // The marker is what "parse" joins a MESA_SHADER_FRAGMENT block to.
        printf("KERNEL %zu %s rows=%d cols=%d strip=%d steps=%d frags=%d wpf=%d "
               "fetch=%d wplane=%d\n",
               i, c.name.c_str(), c.rows, c.cols, c.strip, c.steps, c.frags,
               weights_per_frag(c), c.fetch, plane_height(c.rows));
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
    string name;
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

    printf("\n%-3s %-24s %6s %6s %6s %7s %7s %6s %7s %7s %7s %7s\n",
           "i", "kernel", "total", "loop", "body", "iters", "unroll", "exec",
           "nop", "tmu", "alu", "uni");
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
        printf("%-3zu %-24s %6d %6ld %6ld %7ld %7ld %6ld %7ld %7ld %7ld %7ld\n", i,
               m.name.c_str(), n, loop_at >= 0 ? 1L : 0L, body, iters, unroll, exec,
               nops, tmus, alus, unis);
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
    int reps = 5, iters = 5, strip = 1, only = -1;
    for (int i = 1; i < argc; ++i) {
        const string a = argv[i];
        if (a == "time" || a == "dump" || a == "parse") mode = a;
        else if (a == "--reps" && i + 1 < argc) reps = atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = atoi(argv[++i]);
        else if (a == "--strip" && i + 1 < argc) strip = atoi(argv[++i]);
        else if (a == "--only" && i + 1 < argc) only = atoi(argv[++i]);
        else if (a == "--file" && i + 1 < argc) file = argv[++i];
        else if (!a.empty() && a[0] != '-' && a != "time" && a != "dump" && a != "parse") {
            file = a;  // "parse <log>"
            mode = "parse";
        } else {
            printf("usage: %s [time|dump|parse] [--reps N] [--iters N] [--strip K] "
                   "[--only i] [--file log]\n", argv[0]);
            return 2;
        }
    }
    if (reps < 1) reps = 1;
    if (iters < 1) iters = 1;
    if (strip < 1) strip = 1;

    if (mode == "parse") return run_parse(file);

    EglSurfaceless e = egl_surfaceless_init(2);
    if (!e.ok()) return 1;
    GLint max_tex = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_tex);
    g_max_tex = max_tex > 0 ? max_tex : 2048;
    printf("== instr_audit_probe ==\nmode %s\nrenderer %s\nversion %s\nmax texture %d\n",
           mode.c_str(), (const char*)glGetString(GL_RENDERER),
           (const char*)glGetString(GL_VERSION), g_max_tex);
    mb_quad();

    vector<Case> cases = make_cases(strip);
    printf("spec %zu kernels, strip %d\n", cases.size(), strip);
    for (Case& c : cases) {
        if (c.text.empty()) {
            printf("EMPTY TEXT for %s (kg_supported refused the spec)\n", c.name.c_str());
            return 1;
        }
        prepare(c);
    }
    if (mode == "dump") return run_dump(cases, only);
    return run_time(cases, reps, iters, only);
}


