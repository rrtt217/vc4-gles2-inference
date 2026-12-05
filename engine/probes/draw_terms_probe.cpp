// What is the 1.25 ms a draw in the shipped decode actually made of, and what
// does a merge of two stages remove?
//
// The engine issues 135 draws a token and one draw per job: every draw renders
// to its own FBO and samples a texture an earlier job wrote, so Mesa submits
// the previous job from inside this draw call (vc4_draw.c, predraw check) and
// creates a fresh job for this one (vc4_state.c, framebuffer change).  The
// board's PROFILE_CPU reads 722 us inside glDrawArrays and 524 us of setup for
// every draw, 47.35 ms of a 184.0 ms token in which the GPU has nothing
// resident.
//
// This probe prices the individual terms by changing one thing at a time
// around an otherwise identical draw, and then prices the merge: two
// independent stages that today are two jobs, rendered as two viewports of one
// FBO in one job.
//
//   phase terms   draws are independent: the CPU runs ahead, so an arm that
//                 does not serialise measures the state-change term alone.
//   phase chain   each draw samples the texture the previous draw wrote: the
//                 shape the engine has, where the submit cannot be hidden.
//   phase merge   a pair (or five) of independent stages, split across jobs as
//                 the engine has them today, against one job with viewports,
//                 with the consumer that reads them.
//
// Every number is a chain wall clock, median and minimum of --reps repeats.
// The draws are cheap (a fetch and a handful of ALU ops), so the merge arm
// measures the structural term a merge removes, not a stage's arithmetic; the
// engine's own FFN_MERGE/ATTN_FUSE A/B is what says how much of it survives
// real GPU work (docs/benchmarks.md, "the fused jobs are worth 3-5%").
//
// **Answered on VC4 (2026-12-02), 1216 fragments, 8 draws a chain, median of
// five, ms/draw:**
//
//   nothing changed (one job, one program)                         0.043
//   a uniform write a draw                                         0.081
//   a program switch a draw                                        0.173
//   a new FBO a draw (a new job and the full state re-emit)        0.149
//   FBO + program + uniform (the engine's per-draw state)          0.241
//   a glFlush a draw                                               0.598
//   a glFinish a draw                                              0.634
//   a draw that samples what the previous job wrote                0.679
//
// The state changes are cheap and the WAIT is the cost: 0.56 of the 0.68 is a
// submit that cannot start until the previous job retires, which is the buffer
// graph (the draw samples the previous job's output) and not the FBO switch.
// A dependency link also hides the state changes: a program switch adds 0.13 to
// a run-ahead chain and 0.09 to a serialised one.
//
// A merge of independent stages, 8 groups of a pair plus its consumer:
// 14.92 ms as 24 jobs against 12.63 as 16, i.e. **0.29 ms a job removed**; five
// logits-like stages 24.36 against 14.46 (0.31 a job); and nothing at all when
// the stage's own fragment work is longer than the wait (17.94 against 18.05
// with 608 fragments and an ALU loop).  The engine's own A/B agrees in size:
// ATTN_FUSE (8 jobs a token) -8.6 ms, FFN_MERGE (16) +1.0, both -7.3.
//
// build: make -C engine probes/draw_terms_probe[_pi]
// run:   ./draw_terms_probe [--frags 1216] [--draws 8] [--iters 10] [--reps 5]
//                           [--phase terms|chain|merge|all] [--pair 2|5] [--work N]

#include "egl_surfaceless.h"

#include <GLES2/gl2.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace std;

static int g_frags = 1216;   // fragments of the term/chain arms
static int g_draws = 8;      // draws a chain
static int g_iters = 10;     // chains a repeat
static int g_reps = 5;       // repeats an arm
static int g_work = 0;       // extra ALU loop a fragment (0 = a cheap draw)
static int g_pair = 2;       // independent stages a merge group has
static int g_pairw = 384;    // fragments a merge stage writes (the rope size)
static bool g_uni = true;    // write the per-draw uniforms (the "uniform" term)

static GLuint compile(GLenum type, const string& src, string& log) {
    GLuint h = glCreateShader(type);
    const char* p = src.c_str();
    glShaderSource(h, 1, &p, nullptr);
    glCompileShader(h);
    GLint ok = 0;
    glGetShaderiv(h, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char b[4096] = {0};
        glGetShaderInfoLog(h, sizeof(b) - 1, nullptr, b);
        log = b;
    }
    return ok ? h : 0;
}

struct Prog {
    GLuint p = 0;
    GLint sx = -1, sx2 = -1, twu = -1;   // source x offsets, texture width
    GLint s0 = -1, s1 = -1;              // the two sampler units
};

// One fragment: fetch the two source rows at their x offsets and mix, with an
// optional ALU loop so a heavy arm can price the same structure behind real
// work.  KEY is a comment, so two programs with the same arithmetic still have
// different text (a program switch is what that arm is about).
static string fs_text(int work, int key) {
    string s =
        "precision highp float;uniform sampler2D S0;uniform sampler2D S1;"
        "uniform float sx;uniform float sx2;uniform float tw;"
        "void main(){float w=tw;"
        "vec2 a=vec2((gl_FragCoord.x+sx)/w,0.5);"
        "vec2 b=vec2((gl_FragCoord.x+sx2)/w,0.5);"
        "vec4 v=texture2D(S0,a);vec4 u=texture2D(S1,b);"
        "v.x=v.x*0.999+u.x*0.001;";
    if (work > 0) {
        s += "for(int i=0;i<";
        s += to_string(work);
        s += ";i++){v.x=v.x*0.9999+0.0001;}";
    }
    s += "gl_FragColor=v;}\n// key ";
    s += to_string(key);
    return s;
}

static Prog build(const string& fs, string& log) {
    Prog r;
    const char* vs = "attribute vec2 A;void main(){gl_Position=vec4(A,0.0,1.0);}";
    GLuint v = compile(GL_VERTEX_SHADER, vs, log);
    if (!v) return r;
    GLuint f = compile(GL_FRAGMENT_SHADER, fs, log);
    if (!f) return r;
    GLuint pg = glCreateProgram();
    glAttachShader(pg, v);
    glAttachShader(pg, f);
    glBindAttribLocation(pg, 0, "A");
    glLinkProgram(pg);
    GLint ok = 0;
    glGetProgramiv(pg, GL_LINK_STATUS, &ok);
    if (!ok) {
        char b[4096] = {0};
        glGetProgramInfoLog(pg, sizeof(b) - 1, nullptr, b);
        log = b;
    }
    r.p = ok ? pg : 0;
    if (!r.p) return r;
    r.sx = glGetUniformLocation(pg, "sx");
    r.sx2 = glGetUniformLocation(pg, "sx2");
    r.twu = glGetUniformLocation(pg, "tw");
    r.s0 = glGetUniformLocation(pg, "S0");
    r.s1 = glGetUniformLocation(pg, "S1");
    return r;
}

struct Target2 { GLuint tex = 0, fbo = 0; int w = 0; };

static GLuint make_tex(int w, int h) {
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    vector<unsigned char> px((size_t)w * 4 * h, 0);
    for (size_t i = 0; i < px.size(); ++i) px[i] = (unsigned char)(i * 37u + 11u);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
    return t;
}

static Target2 make_target(int w, int h = 1) {
    Target2 t;
    t.w = w;
    t.tex = make_tex(w, h);
    glGenFramebuffers(1, &t.fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        printf("FBO incomplete (%dx%d)\n", w, h);
    return t;
}

// The one draw shape every arm uses: bind the target, set a viewport of
// "width" fragments at x, select a program, write the two offsets, sample the
// two source units.  That is the engine's own per-draw sequence (bind_fbo /
// viewport / use_program / bind_tex / uniform1f / draw_tri).
static void one_draw(const Target2& dst, int x, int width, const Prog& pr,
                     GLuint src0, GLuint src1, float sx, float sx2, float tw) {
    glBindFramebuffer(GL_FRAMEBUFFER, dst.fbo);
    glViewport(x, 0, width, 1);
    glUseProgram(pr.p);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, src0);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, src1);
    if (g_uni) {
        if (pr.s0 >= 0) glUniform1i(pr.s0, 0);
        if (pr.s1 >= 0) glUniform1i(pr.s1, 1);
        if (pr.sx >= 0) glUniform1f(pr.sx, sx);
        if (pr.sx2 >= 0) glUniform1f(pr.sx2, sx2);
        if (pr.twu >= 0) glUniform1f(pr.twu, tw);
    }
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

struct Stat { double med = 0, mn = 0; };

static int cmp_d(const void* x1, const void* y1) {
    double x = *(const double*)x1, y = *(const double*)y1;
    return x < y ? -1 : (x > y ? 1 : 0);
}

// fn() once is one chain.  Report ms a chain (median and minimum of --reps
// repeats) and ms a draw / ms a job, because the merge phase holds the draw
// count fixed and varies only the job count.
static Stat timeit(const char* name, int draws, int jobs, void (*fn)(void)) {
    vector<double> v;
    for (int r = 0; r < g_reps; ++r) {
        fn();                 // warm: compiles, uploads, then the same chain
        glFinish();
        auto t0 = chrono::steady_clock::now();
        for (int k = 0; k < g_iters; ++k) fn();
        glFinish();
        v.push_back(chrono::duration<double, milli>(
                        chrono::steady_clock::now() - t0).count() / g_iters);
    }
    qsort(v.data(), v.size(), sizeof(double), cmp_d);
    Stat s;
    s.mn = v.front();
    s.med = v[v.size() / 2];
    printf("%-22s %6d %5d %10.4f %10.4f %9.4f %9.4f\n", name, draws, jobs,
           s.med, s.mn, s.med / draws, s.med / jobs);
    return s;
}

static Prog g_prog[8];
static Target2 g_fixed;        // a source nothing renders to
static Target2 g_t[16];        // one target a draw (term and chain arms)
static Target2 g_p[2];         // merge: the stages' output, and the consumer
static Target2 g_s[8];         // merge: one target a stage, the split form
static GLuint g_prev = 0;      // merge: the texture the next group reads

struct TermCfg {
    bool fbo_switch = false;   // a different target a draw
    int prog_switch = 0;       // 0 = one program, n = n programs round-robin
    bool uniform = true;       // write the uniforms a draw
    int sync = 0;              // 0 none, 1 glFlush, 2 glFinish
    bool dep = false;          // draw d samples draw d-1's target
};
static TermCfg g_tc;

static void chain_terms() {
    for (int d = 0; d < g_draws; ++d) {
        const Target2& dst = g_tc.fbo_switch ? g_t[(size_t)d] : g_t[0];
        const int pi = g_tc.prog_switch > 0 ? d % g_tc.prog_switch : 0;
        const float sx = g_tc.uniform ? (float)(d * 3) : 0.0f;
        GLuint src = g_fixed.tex;
        if (g_tc.dep)
            src = (d == 0) ? g_fixed.tex : g_t[(size_t)(d - 1)].tex;
        one_draw(dst, 0, g_frags, g_prog[pi], src, src, sx, sx, (float)dst.w);
        if (g_tc.sync == 1) glFlush();
        else if (g_tc.sync == 2) glFinish();
    }
}

// One merge group: g_pair independent stages, then a consumer that reads all
// of them.  "merged" puts the stages in one job as g_pair viewports of one
// target; otherwise each stage is its own target and its own job.  The draw
// count and the fragment count are the same either way, so the difference is
// the job.
static void chain_merge(bool merged) {
    g_prev = g_fixed.tex;
    for (int gi = 0; gi < g_draws; ++gi) {
        const GLuint src = g_prev;
        if (merged) {
            for (int i = 0; i < g_pair; ++i)
                one_draw(g_p[0], i * g_pairw, g_pairw, g_prog[0], src, src,
                         (float)(i * g_pairw), (float)(i * g_pairw), (float)g_p[0].w);
            one_draw(g_p[1], 0, g_pairw, g_prog[1], g_p[0].tex, g_p[0].tex,
                     0.0f, (float)g_pairw, (float)g_p[1].w);
            g_prev = g_p[1].tex;
        } else {
            for (int i = 0; i < g_pair; ++i)
                one_draw(g_s[i], 0, g_pairw, g_prog[0], src, src, 0.0f, 0.0f,
                         (float)g_s[i].w);
            one_draw(g_p[1], 0, g_pairw, g_prog[1], g_s[0].tex,
                     g_pair > 1 ? g_s[1].tex : g_s[0].tex, 0.0f, 0.0f,
                     (float)g_p[1].w);
            g_prev = g_p[1].tex;
        }
    }
}

// ---- main ----------------------------------------------------------------

static void alloc_scene() {
    g_fixed = make_target(g_frags, 1);
    for (int i = 0; i < 16; ++i) g_t[i] = make_target(g_frags, 1);
    const int pw = g_pair * g_pairw;          // the merged pair's width
    g_p[0] = make_target(pw, 1);
    g_p[1] = make_target(g_pairw, 1);
    for (int i = 0; i < 8; ++i) g_s[i] = make_target(g_pairw, 1);
}

int main(int argc, char** argv) {
    const char* phase = "all";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--frags") && i + 1 < argc) g_frags = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--draws") && i + 1 < argc) g_draws = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) g_iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) g_reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--work") && i + 1 < argc) g_work = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pair") && i + 1 < argc) g_pair = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pairw") && i + 1 < argc) g_pairw = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--phase") && i + 1 < argc) phase = argv[++i];
        else { printf("usage: %s [--frags N] [--draws D] [--iters K] [--reps R]\n"
                      "          [--phase terms|chain|merge|all] [--pair P] [--pairw W]\n"
                      "          [--work N]\n", argv[0]); return 2; }
    }
    if (g_draws < 2 || g_draws > 16) { printf("--draws must be 2..16\n"); return 2; }
    if (g_pair < 1 || g_pair > 5) { printf("--pair must be 1..5\n"); return 2; }
    if (g_pair * g_pairw > 2048) {
        printf("--pair x --pairw must fit a 2048-wide target\n");
        return 2;
    }
    EglSurfaceless e = egl_surfaceless_init(2);
    if (!e.ok()) return 1;
    printf("== draw_terms_probe: %d fragments, %d draws a chain, %d iters, %d reps,"
           " work %d ==\n", g_frags, g_draws, g_iters, g_reps, g_work);
    printf("renderer %s\n", (const char*)glGetString(GL_RENDERER));

    string log;
    for (int i = 0; i < 8; ++i) {
        g_prog[i] = build(fs_text(g_work, i), log);
        if (!g_prog[i].p) { printf("program %d failed: %s\n", i, log.c_str()); return 1; }
    }
    const float tri[6] = {-1, -1, 3, -1, -1, 3};
    GLuint vb = 0;
    glGenBuffers(1, &vb);
    glBindBuffer(GL_ARRAY_BUFFER, vb);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    alloc_scene();

    const bool all = !strcmp(phase, "all");
    printf("\n%-22s %6s %5s %10s %10s %9s %9s\n", "arm", "draws", "jobs",
           "ms/chain", "ms/min", "ms/draw", "ms/job");

    if (all || !strcmp(phase, "terms")) {
        printf("-- terms: independent draws, the CPU runs ahead\n");
        struct A { const char* n; bool fbo; int prog; bool uni; int sync; };
        const A arms[] = {
            {"same",           false, 0, false, 0},
            {"uniform",        false, 0, true,  0},
            {"prog2",          false, 2, true,  0},
            {"prog8",          false, 8, true,  0},
            {"fbo8",           true,  0, false, 0},
            {"fbo8+prog2+uni", true,  2, true,  0},
            {"flush",          false, 0, true,  1},
            {"fbo8+flush",     true,  0, true,  1},
            {"finish",         false, 0, true,  2},
        };
        for (const A& a : arms) {
            g_tc.fbo_switch = a.fbo;
            g_tc.prog_switch = a.prog;
            g_tc.uniform = a.uni;
            g_tc.sync = a.sync;
            g_tc.dep = false;
            g_uni = a.uni;
            const int jobs = (a.fbo || a.sync) ? g_draws : 1;
            timeit(a.n, g_draws, jobs, chain_terms);
        }
    }

    if (all || !strcmp(phase, "chain")) {
        printf("-- chain: each draw samples what the previous draw wrote\n");
        struct C { const char* n; int prog; bool uni; int sync; };
        const C carms[] = {
            {"dep",        0, false, 0},
            {"dep+uni",    0, true,  0},
            {"dep+prog2",  2, true,  0},
            {"dep+finish", 0, true,  2},
        };
        for (const C& a : carms) {
            g_tc.fbo_switch = true;
            g_tc.dep = true;
            g_tc.prog_switch = a.prog;
            g_tc.uniform = a.uni;
            g_tc.sync = a.sync;
            g_uni = a.uni;
            timeit(a.n, g_draws, g_draws, chain_terms);
        }
    }

    if (all || !strcmp(phase, "merge")) {
        printf("-- merge: %d independent stages a group, then the consumer\n", g_pair);
        g_tc.fbo_switch = false;
        g_tc.prog_switch = 0;
        g_tc.uniform = true;
        g_tc.sync = 0;
        g_tc.dep = false;
        g_uni = true;
        const int draws = g_draws * (g_pair + 1);
        const int jm = g_draws * 2;
        char nm[64];
        snprintf(nm, sizeof nm, "split%d", g_pair);
        timeit(nm, draws, draws, []{ chain_merge(false); });
        snprintf(nm, sizeof nm, "merged%d", g_pair);
        timeit(nm, draws, jm, []{ chain_merge(true); });
    }
    return 0;
}
