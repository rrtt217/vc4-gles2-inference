// What is one draw's time on this board actually made of, as a sum of named
// terms?
//
// The repository has quoted five different "per-draw costs" -- 0.337 ms (the
// stage account's apportionment of the token's non-shading remainder),
// 0.72 ms (draw_cost_probe's dep+finish arm), 0.30 ms (draw_terms_probe's
// price of one removed job in a merge), 55 us (a slope between two models'
// totals) and 1.0 ms (a depth clear on a 1536x768 qkv draw).  None of them is
// a decomposition, and the number appears to change in every experiment
// because each one measured a different *sum* of different terms.
//
// This probe builds the decomposition instead: one program, one draw shape,
// one thing changed at a time, every arm measured the same way.  What runs for
// a draw, end to end, and where each part is paid:
//
//   per call    the engine's own bookkeeping (bind_fbo/use_program/uloc/
//               set_sampler cache checks) and the GL state it emits
//               (glBindFramebuffer, glViewport, glUseProgram, glBindTexture,
//               glUniform*) -- arms "state-*", and PROFILE_CPU's math+str vs
//               gl columns on the engine itself.
//   per job     Mesa's vc4 predraw (vc4_flush_jobs_writing_resource), the job
//               it makes for a new FBO (vc4_state.c: vc4->job = NULL, then
//               vc4->dirty = ~0), the uniform stream, and one
//               DRM_IOCTL_VC4_SUBMIT_CL -- arms "flush-*".
//   per chain   the buffer-graph wait: a job that samples a texture an
//               unsubmitted job wrote forces that job out and waits for it --
//               arms "dep-*".
//   per draw    a shadow copy Mesa makes when the draw's target texture is
//               still bound on a sampler unit (vc4_update_shadow_baselevel_
//               texture through vc4_predraw_check_textures): a whole-plane
//               blit inside the draw's job, charged as fragment-shading cycles
//               and NOT as executing instructions -- the qkv-r3 arm's
//               "+0.82 ms a draw while exec fell" is this term, measured at
//               +0.53 to +0.96 ms a draw (phases fb/store).
//   per tile    the RCL's tile setup, its clear, and its tile store (colour,
//               and ZS when a depth attachment is present) -- arms "tile*",
//               "clear*", "depth*".
//   per frag    the QPU launch (one per tile that has fragments) and the
//               shader's own work -- arms "work*", plus the V3D counters.
//
// The board exposes no timer query, so the wall column is the only total; the
// V3D counters (perfcnt.h) split off the part the QPU's cycle accounting sees.
// The three columns that matter are wall, frag (QPU fragment-shading ms) and
// wall - frag, which is where the RCL, the submit and the wait live -- and
// which of those it is, this probe's arms say one at a time.
//
// The depth plane, three ways, because they differ by two orders of magnitude:
// an attachment with the test off is 0.2-0.5 us a draw, a ZS plane stored in
// the same tile write as the colour is 10-14 us at 1.2 MB, a clear is 0.43 ms
// exposed plus the bytes (or 0.3-1.6 ms a MB), and a depth texture left bound
// as a sampler is 0.53-0.96 ms a draw (phase fb).  A "depth attachment costs
// 0.8 ms" reading is one of the last two, never the attachment.
//
// build: make -C engine -B probes/draw_model_probe[_pi]
// run:   ./draw_model_probe [--phase floor|state|tiles|area|clear|depth|work|all]
//                           [--frags 1216] [--draws 8] [--iters 10] [--reps 5]
//                           [--list-counters]
//
// Every arm: best-of---reps (median and minimum printed), --iters chains a
// repeat, --draws draws a chain.  Nothing is enabled unless asked for:
// PERFCNT=1 adds the counter pass, and unset leaves the wall table alone.

#include "egl_surfaceless.h"
#include "perfcnt.h"

#include <GLES2/gl2.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace std;

// ES2 spells the 24-bit depth format in an OES extension; the number is the
// same one the engine's make_depth_texture passes (three_lane_probe:90).
#ifndef GL_DEPTH_COMPONENT24
#define GL_DEPTH_COMPONENT24 0x81A6
#endif

// ---- options -------------------------------------------------------------
static int g_draws = 8;      // draws a chain
static int g_iters = 10;     // chains a repeat
static int g_reps = 5;       // repeats an arm (best-of)
static int g_frags = 1216;   // the state phase's draw width (the engine's chunk)

// ---- GL helpers ----------------------------------------------------------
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
    GLint sx = -1, tw = -1, s0 = -1, s1 = -1;
};

// One fragment: fetch two texels and mix them, optionally inside an ALU loop
// (the shader-work arm) and optionally with a depth output (the third-lane
// arm).  KEY is a trailing comment, so two programs with the same arithmetic
// still have different text -- a program switch is what that arm is about.
static string fs_text(int work, bool frag_depth, int key, bool fixed_uv, bool nofetch) {
    string s;
    // The extension directive has to be the shader's first token, before the
    // precision statement and before any other non-preprocessor text.
    if (frag_depth) {
        s += "#extension GL_EXT_frag_depth : enable\n";
        s += "#define DZ gl_FragDepthEXT\n";
    }
    // fixed_uv samples ONE texel for every fragment: the tile, area, clear and
    // depth sweeps change the target's shape, and a fetch whose cache footprint
    // grew with the width would be a second thing changing at once (it reads as
    // a 3x swing in waiting-TMU across the ladder).
    s += "precision highp float;\n#define USE_FIXED_UV ";
    s += fixed_uv ? "1" : "0";
    s += "\n";
    if (nofetch) {
        // A fragment that fetches nothing and stores four bytes: the only work
        // left is rasterise + tile store, which is what a store needs priced.
        s += "void main(){gl_FragColor=vec4(0.25,0.5,0.75,1.0);}\n// key ";
        s += to_string(key);
        return s;
    }
    s += "uniform sampler2D S0;uniform sampler2D S1;"
        "uniform float sx;uniform float tw;"
        "void main(){float w=tw;"
        "vec2 a=vec2((gl_FragCoord.x+sx)/w,0.5);"
        "if (USE_FIXED_UV>0) a=vec2(0.5,0.5);"
        "vec4 v=texture2D(S0,a);vec4 u=texture2D(S1,a);"
        "v.x=v.x*0.999+u.x*0.001;";
    if (work > 0) {
        s += "for(int i=0;i<" + to_string(work) + ";i++){v.x=v.x*0.9999+0.0001;}";
    }
    if (frag_depth) s += "DZ=v.x;";
    s += "gl_FragColor=v;}\n// key " + to_string(key);
    return s;
}

static Prog build(int work, bool frag_depth, int key, bool fixed_uv, bool nofetch,
                  string& log) {
    Prog r;
    const char* vs = "attribute vec2 A;void main(){gl_Position=vec4(A,0.0,1.0);}";
    GLuint v = compile(GL_VERTEX_SHADER, vs, log);
    if (!v) return r;
    GLuint f = compile(GL_FRAGMENT_SHADER, fs_text(work, frag_depth, key, fixed_uv, nofetch),
                       log);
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
    r.tw = glGetUniformLocation(pg, "tw");
    r.s0 = glGetUniformLocation(pg, "S0");
    r.s1 = glGetUniformLocation(pg, "S1");
    return r;
}

static Prog build_raw(const char* fs, string& log) {
    Prog r;
    const char* vs = "attribute vec2 A;void main(){gl_Position=vec4(A,0.0,1.0);}";
    GLuint v = compile(GL_VERTEX_SHADER, vs, log);
    if (!v) return r;
    GLuint f = compile(GL_FRAGMENT_SHADER, string(fs), log);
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
    return r;
}

struct Tgt {
    GLuint tex = 0, depth = 0, fbo = 0;
    int w = 1, h = 1;
    bool has_depth = false;
};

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

static Tgt make_target(int w, int h, bool with_depth) {
    Tgt t;
    t.w = w;
    t.h = h;
    t.has_depth = with_depth;
    t.tex = make_tex(w, h);
    glGenFramebuffers(1, &t.fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.tex, 0);
    if (with_depth) {
        glGenTextures(1, &t.depth);
        glBindTexture(GL_TEXTURE_2D, t.depth);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, w, h, 0,
                     GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, nullptr);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, t.depth, 0);
    }
    GLenum st = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (st != GL_FRAMEBUFFER_COMPLETE)
        printf("  FBO %dx%d depth=%d: 0x%04x (NOT COMPLETE)\n", w, h, (int)with_depth, st);
    return t;
}

// ---- scene and the one draw shape every arm uses -------------------------

struct Cfg {
    int w = 1216, h = 1;     // target size
    int vw = 0, vh = 0;      // viewport size (0 = the target's)
    bool depth = false;      // a DEPTH_COMPONENT24 attachment
    int depth_mode = 0;      // 0 test off (store dropped), 1 test+mask (write),
                             // 2 test+mask and the shader writes gl_FragDepth
    bool clear_c = false;    // glClear(GL_COLOR_BUFFER_BIT) a draw
    bool clear_d = false;    // glClear(GL_DEPTH_BUFFER_BIT) a draw
    bool fbo_switch = false; // a different target (and so a new job) a draw
    int prog_n = 1;          // n programs round-robin (a switch a draw)
    bool uni = false;        // write the per-draw uniforms
    int sync = 0;            // 0 none, 1 glFlush, 2 glFinish
    bool dep = false;        // draw d samples what draw d-1 wrote
    int work = 0;            // ALU iterations a fragment
    bool fixed_uv = false;   // sample one texel whatever the target's shape
    bool fb_self = false;    // bind the TARGET's own texture as the sampler:
                             // the qkv-r3 arm's pre-fix feedback loop
    bool nofetch = false;    // a shader with no texture fetch at all, so a tile
                             // store is what the draw is limited by
};

static Cfg g_cfg;
static bool g_nodraw = false;   // the state-only arm: the same calls, no draw
static Tgt g_dst[16];
static Tgt g_fixed;          // a source texture nothing renders to
static vector<Prog> g_progs;
static vector<long> g_prog_keys;

static int prog_for(int work, bool frag_depth, int key, bool fixed_uv, bool nofetch) {
    const long k = (long)work * 10000 + (frag_depth ? 1000 : 0) + (fixed_uv ? 100 : 0) +
                   (nofetch ? 50 : 0) + key;
    for (size_t i = 0; i < g_prog_keys.size(); ++i)
        if (g_prog_keys[i] == k) return (int)i;
    string log;
    Prog p = build(work, frag_depth, key, fixed_uv, nofetch, log);
    if (!p.p) { printf("program (work %d, key %d) failed: %s\n", work, key, log.c_str()); exit(1); }
    g_progs.push_back(p);
    g_prog_keys.push_back(k);
    return (int)g_progs.size() - 1;
}

// The engine's own per-draw sequence, with each term the Cfg turns on:
// bind_fbo / viewport / use_program / bind_tex x2 / uniform / draw_tri.
static void one_draw(const Cfg& c, int d) {
    Tgt& dst = c.fbo_switch ? g_dst[d] : g_dst[0];
    glBindFramebuffer(GL_FRAMEBUFFER, dst.fbo);
    glViewport(0, 0, c.vw ? c.vw : dst.w, c.vh ? c.vh : dst.h);
    const int pi = c.prog_n > 1 ? d % c.prog_n : 0;
    const Prog& pr =
        g_progs[(size_t)prog_for(c.work, c.depth_mode == 2, pi, c.fixed_uv, c.nofetch)];
    glUseProgram(pr.p);
    // fb_self is the pre-fix qkv-r3 shape: this draw's own target texture bound
    // as the sampler.  Mesa notices (vc4_draw.c:126, the attachment was written
    // and the sampler's shadow copy is stale) and refreshes the shadow with a
    // blit -- a whole-plane copy, inside the draw's job, that no counter charges
    // to the draw's own shader.
    GLuint src = (c.dep && d > 0) ? g_dst[(size_t)(d - 1)].tex : g_fixed.tex;
    if (c.fb_self) src = dst.tex;
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, src);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, src);
    if (c.uni) {
        if (pr.s0 >= 0) glUniform1i(pr.s0, 0);
        if (pr.s1 >= 0) glUniform1i(pr.s1, 1);
        if (pr.sx >= 0) glUniform1f(pr.sx, (float)(d * 3));
        if (pr.tw >= 0) glUniform1f(pr.tw, (float)dst.w);
    }
    if (c.clear_c || c.clear_d) {
        GLbitfield bits = 0;
        if (c.clear_c) bits |= GL_COLOR_BUFFER_BIT;
        if (c.clear_d) bits |= GL_DEPTH_BUFFER_BIT;
        glClear(bits);
    }
    if (!g_nodraw) glDrawArrays(GL_TRIANGLES, 0, 3);
    if (c.sync == 1) glFlush();
    else if (c.sync == 2) glFinish();
}

// The depth state an arm needs, set once (the engine sets it in its draw path
// and the driver caches it; a per-draw glEnable is a state-emission term, not a
// tile-store one, and it is not what these arms vary).
static void apply_depth_state(const Cfg& c) {
    if (c.depth && c.depth_mode > 0) {
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_ALWAYS);      // a real LESS against a cleared 1.0 would
                                     // drop the row whose code is -32768
        glDepthMask(GL_TRUE);
    } else {
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
    }
}

static void chain() {
    for (int d = 0; d < g_draws; ++d) one_draw(g_cfg, d);
}

// ---- targets a chain needs ----------------------------------------------
static void setup_scene(const Cfg& c) {
    const int n = (c.fbo_switch || c.dep) ? g_draws : 1;
    for (int i = 0; i < n; ++i) g_dst[i] = make_target(c.w, c.h, c.depth);
    if (!g_fixed.tex) g_fixed = make_target(g_frags, 1, false);
    apply_depth_state(c);
    glClearColor(0.f, 0.f, 0.f, 0.f);
    glClearDepthf(1.0f);
}

// ---- timing -------------------------------------------------------------
struct Stat { double med = 0, mn = 0; };

static int cmp_d(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

static vector<string> g_seen;
static vector<Stat> g_stat;
static vector<Cfg> g_cfgs;      // parallel to g_seen, for the counter pass
static PerfMon* g_pm = nullptr; // built after the context: it resolves the entry points

// fn() once is one chain.  Report ms a chain (median and minimum over --reps)
// and ms a draw, plus ms a job, because three of the terms are per job.
static Stat timeit(const char* name, int draws, int jobs, void (*fn)(void)) {
    vector<double> v;
    for (int r = 0; r < g_reps; ++r) {
        fn();                 // warm: the first chain allocates and links
        glFinish();
        auto t0 = chrono::steady_clock::now();
        for (int k = 0; k < g_iters; ++k) fn();
        glFinish();
        v.push_back(chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count() /
                    g_iters);
    }
    qsort(v.data(), v.size(), sizeof(double), cmp_d);
    Stat s;
    s.mn = v.front();
    s.med = v[v.size() / 2];
    printf("%-28s %5d %5d %10.4f %10.4f %9.4f %9.4f\n", name, draws, jobs, s.med, s.mn,
           s.med / draws, s.med / jobs);
    fflush(stdout);
    g_seen.push_back(name);
    g_stat.push_back(s);
    g_cfgs.push_back(g_cfg);
    return s;
}

static double look(const char* name) {
    for (size_t i = 0; i < g_seen.size(); ++i)
        if (g_seen[i] == name) return g_stat[i].mn;   // best-of, so two arms compose
    return -1.0;
}

// ---- one arm -------------------------------------------------------------
static void free_scene() {
    for (int i = 0; i < 16; ++i) {
        if (g_dst[i].fbo) glDeleteFramebuffers(1, &g_dst[i].fbo);
        if (g_dst[i].tex) glDeleteTextures(1, &g_dst[i].tex);
        if (g_dst[i].depth) glDeleteTextures(1, &g_dst[i].depth);
        g_dst[i] = Tgt();
    }
}

static bool g_uv_fixed = false;   // the sweeps that change the target's shape
static const char* g_only = nullptr;  // run one named arm (syscall counting needs one)

static void arm(const char* name, const Cfg& c, bool nodraw = false) {
    if (g_only && strcmp(g_only, name)) return;
    g_cfg = c;
    g_cfg.fixed_uv = c.fixed_uv || g_uv_fixed;
    setup_scene(c);
    const int jobs = (c.fbo_switch || c.dep || c.sync) ? g_draws : 1;
    g_nodraw = nodraw;
    timeit(name, g_draws, jobs, chain);
    free_scene();
}

// ---- the arms, one phase a term family --------------------------------
static void phase_floor() {
    printf("-- floor: what a submit costs before there is work in the draw\n");
    { Cfg c; c.w = 1216; c.h = 1; c.uni = true; arm("state-only-nodraw", c, true); }
    { Cfg c; c.w = 1; c.h = 1; arm("null-1x1", c); }
    { Cfg c; c.w = 1; c.h = 1; c.sync = 1; arm("null-1x1-flush", c); }
    { Cfg c; c.w = 1; c.h = 1; c.sync = 2; arm("null-1x1-finish", c); }
}

static void phase_state() {
    printf("-- state: the engine's per-draw terms, one at a time (%d fragments)\n", g_frags);
    Cfg b;
    b.w = g_frags;
    b.h = 1;
    { Cfg c = b; arm("same", c); }
    { Cfg c = b; c.uni = true; arm("same+uni", c); }
    { Cfg c = b; c.uni = true; c.prog_n = 2; arm("same+prog2", c); }
    { Cfg c = b; c.fbo_switch = true; arm("same+fbo", c); }
    { Cfg c = b; c.uni = true; c.prog_n = 2; c.fbo_switch = true; arm("same+fbo+prog+uni", c); }
    { Cfg c = b; c.uni = true; c.sync = 1; arm("flush", c); }
    { Cfg c = b; c.uni = true; c.sync = 2; arm("finish", c); }
    // The same submit with each draw in its own target: no write-after-write
    // hazard, so the flush below is the submit alone.  "flush" above submits
    // two jobs that write the same render target, which the kernel has to
    // serialise -- that arm is submit plus a WAW wait, not a submit.
    { Cfg c = b; c.uni = true; c.fbo_switch = true; c.sync = 1; arm("fbo+flush", c); }
    { Cfg c = b; c.uni = true; c.fbo_switch = true; c.sync = 2; arm("fbo+flush+fin", c); }
    { Cfg c = b; c.fbo_switch = true; c.dep = true; arm("dep", c); }
    { Cfg c = b; c.fbo_switch = true; c.dep = true; c.uni = true; arm("dep+uni", c); }
    { Cfg c = b; c.fbo_switch = true; c.dep = true; c.uni = true; c.sync = 2;
      arm("dep+finish", c); }
}

static void phase_tiles() {
    // Two ladders, both 64 pixels tall.  A 2-pixel-tall target is NOT a way to
    // hold fragments constant: 2048x2 stores 524 quads a draw against 4096
    // fragments' 1024, so half the pixels never reach the tile store and the
    // arm measures a driver quirk instead of a term (the probe's first version
    // did exactly that, and its "per tile" came out negative).
    //
    //   1 tile,  1k/2k/4k fragments   -> the fragment term alone
    //   1..32 tiles, 4096 fragments a tile -> the tile term, fragments removed
    printf("-- tiles: 1 tile at 1k/2k/4k fragments, then 1..32 tiles of 4096\n");
    g_uv_fixed = true;
    struct T { const char* n; int w, h; };
    const T t[] = {{"frag1k-1tile", 64, 16},      {"frag2k-1tile", 64, 32},
                   {"frag4096-1tile", 64, 64},    {"frag8k-2tile", 128, 64},
                   {"frag16k-4tile", 256, 64},    {"frag32k-8tile", 512, 64},
                   {"frag65k-16tile", 1024, 64},  {"frag131k-32tile", 2048, 64}};
    for (const T& x : t) {
        Cfg c;
        c.w = x.w;
        c.h = x.h;
        c.uni = true;
        arm(x.n, c);
    }
}

static void phase_area() {
    printf("-- area: fragment count and tile count apart\n");
    g_uv_fixed = true;
    { Cfg c; c.w = 512; c.h = 512; c.uni = true; arm("frag262k-64tile", c); }
    // The same 32768 fragments and the same 8 stored tiles, once as a 512x64
    // target and once as a 512x64 viewport of a 512x512 target whose other 56
    // tiles are empty: the difference is the RCL walking tiles that store
    // nothing.
    { Cfg c; c.w = 512; c.h = 512; c.vw = 512; c.vh = 64; c.uni = true;
      arm("frag32k-8tile-of-64", c); }
}

static void phase_clear() {
    printf("-- clear: a colour clear a draw, at 1 and 64 tiles\n");
    g_uv_fixed = true;
    { Cfg c; c.w = 64; c.h = 64; c.uni = true; c.clear_c = true; arm("clearC-1tile", c); }
    { Cfg c; c.w = 256; c.h = 256; c.uni = true; arm("frag65kA-16tile", c); }
    { Cfg c; c.w = 256; c.h = 256; c.uni = true; c.clear_c = true; arm("clearC-16tile", c); }
    { Cfg c; c.w = 512; c.h = 512; c.uni = true; c.clear_c = true;
      arm("clearC-64tile", c); }
    { Cfg c; c.w = 1024; c.h = 1024; c.uni = true; arm("frag1M-256tile", c); }
    { Cfg c; c.w = 1024; c.h = 1024; c.uni = true; c.clear_c = true;
      arm("clearC-256tile", c); }
}

static void phase_depth() {
    printf("-- depth: an attachment, a write and a clear, at 1 and 64 tiles\n");
    g_uv_fixed = true;
    struct D { const char* n; int w, h, mode; bool clr; };
    const D d[] = {
        {"depth-attach-1t", 64, 64, 0, false},   {"depth-write-1t", 64, 64, 1, false},
        {"depth-lane-1t", 64, 64, 2, false},     {"depth-clear-1t", 64, 64, 1, true},
        {"depth-attach-64t", 512, 512, 0, false}, {"depth-write-64t", 512, 512, 1, false},
        {"depth-clear-64t", 512, 512, 1, true},
    };
    for (const D& x : d) {
        Cfg c;
        c.w = x.w;
        c.h = x.h;
        c.uni = true;
        c.depth = true;
        c.depth_mode = x.mode;
        c.clear_d = x.clr;
        arm(x.n, c);
    }
}

static void phase_work() {
    printf("-- work: ALU iterations a fragment, tiles and fragments constant\n");
    g_uv_fixed = true;
    const int ws[] = {0, 8, 32, 128};
    char nm[32];
    for (int w : ws) {
        Cfg c;
        c.w = g_frags;
        c.h = 1;
        c.uni = true;
        c.work = w;
        snprintf(nm, sizeof nm, "work%d", w);
        arm(nm, c);
    }
}

// ---- the model, printed as coefficients ---------------------------------
// Every coefficient is a difference of two arms that issued the same number of
// draws and differ in one term, divided by the quantity that term is paid per
// (the raw table's best column, because a median of one arm and a median of
// another do not subtract cleanly when a run stalls)
// (a draw, a job, a tile, a fragment, an iteration).  A term whose arms were not
// run prints "n/a" rather than a plausible zero.
static void derived() {
    const double D = (double)g_draws;
    auto pd = [&](const char* n) {           // ms a draw, from a chain total
        double v = look(n);
        return v < 0 ? -1e9 : v / D;
    };
    auto d2 = [&](const char* a, const char* b) {   // ms a draw, a - b
        double x = look(a), y = look(b);
        return (x < 0 || y < 0) ? -1e9 : (x - y) / D;
    };
    auto show = [&](const char* what, double v, const char* unit) {
        if (v < -1e8) printf("%-46s %10s %s\n", what, "n/a", unit);
        else printf("%-46s %10.4f %s\n", what, v, unit);
    };
    printf("\n-- derived: one coefficient a term, %d draws a chain, %d chains a repeat\n", g_draws,
           g_iters);
    printf("%-46s %10s %s\n", "term", "coefficient", "units");
    show("engine bookkeeping + GL state, no draw", pd("state-only-nodraw") * 1000.0, "us/call");
    show("marginal draw in a live job (no state)", pd("same") * 1000.0, "us/draw");
    show("uniform write", d2("same+uni", "same") * 1000.0, "us/draw");
    show("program switch", d2("same+prog2", "same+uni") * 1000.0, "us/draw");
    show("new FBO = new job + full state re-emit", d2("same+fbo", "same") * 1000.0, "us/draw");
    show("the engine's per-draw state, total", pd("same+fbo+prog+uni") * 1000.0, "us/draw");
    show("glFlush a draw, same target: submit + WAW", d2("flush", "same+uni") * 1000.0,
         "us/submit");
    show("glFinish a draw = wait for the job", d2("finish", "flush") * 1000.0, "us/wait");
    show("the submit alone (new FBO, glFlush, no WAW)", d2("fbo+flush", "same+fbo") * 1000.0,
         "us/submit");
    show("the wait alone (new FBO, glFinish)", d2("fbo+flush+fin", "fbo+flush") * 1000.0,
         "us/wait");
    show("dependency on the previous job", d2("dep+uni", "same+fbo+prog+uni") * 1000.0,
         "us/link");
    show("dep+finish (draw_cost_probe's arm)", pd("dep+finish") * 1000.0, "us/draw");
    {
        // The fragment term from the 1-tile ladder (the tile count held at one)
        // and the tile term from the 4096-a-tile ladder with the fragment term
        // removed.  Each ladder changes exactly one of the two.
        const double a1 = look("frag1k-1tile"), a2 = look("frag2k-1tile");
        const double t1 = look("frag4096-1tile");
        const double cf1 = (t1 < 0 || a2 < 0) ? -1e9 : (t1 - a2) / D / 2048.0;
        const double cf2 = (a2 < 0 || a1 < 0) ? -1e9 : (a2 - a1) / D / 1024.0;
        const double cf = (cf1 < -1e8 || cf2 < -1e8) ? -1e9 : (cf1 + cf2) / 2.0;
        show("per fragment, 1 tile (2k -> 4k step)", cf1 < -1e8 ? -1e9 : cf1 * 1e6,
             "ns/fragment");
        show("per fragment, 1 tile (1k -> 2k step)", cf2 < -1e8 ? -1e9 : cf2 * 1e6,
             "ns/fragment");
        const double t32 = look("frag131k-32tile");
        const double tile = (t1 < 0 || t32 < 0 || cf < -1e8)
                                ? -1e9
                                : ((t32 - t1) / D - 31.0 * 4096.0 * cf) / 31.0;
        show("tile setup + store, per tile (1 -> 32)", tile * 1000.0, "us/tile");
        const double t8 = look("frag32k-8tile");
        show("tile setup + store, per tile (1 -> 8)",
             (t8 < 0 || t1 < 0 || cf < -1e8)
                 ? -1e9 : (((t8 - t1) / D - 7.0 * 4096.0 * cf) / 7.0) * 1000.0, "us/tile");
        const double t16 = look("frag65k-16tile");
        show("tile setup + store, per tile (1 -> 16)",
             (t16 < 0 || t1 < 0 || cf < -1e8)
                 ? -1e9 : (((t16 - t1) / D - 15.0 * 4096.0 * cf) / 15.0) * 1000.0,
             "us/tile");
        const double big = look("frag262k-64tile");
        show("tile setup + store, per tile (64 tiles, 262k frags)",
             (big < 0 || t1 < 0 || cf < -1e8)
                 ? -1e9 : (((big - t1) / D - 258048.0 * cf) / 63.0) * 1000.0, "us/tile");
        const double strip = look("frag32k-8tile-of-64");
        show("same 8 stored tiles, 64-tile RCL (control)", (strip < 0 || t8 < 0)
                 ? -1e9 : ((strip - t8) / D) * 1000.0, "us/draw");
    }
    {
        const double c1 = look("clearC-1tile"), b1 = look("frag4096-1tile");
        const double c64 = look("clearC-64tile"), b64 = look("frag262k-64tile");
        show("colour clear, per tile", (c64 < 0 || b64 < 0) ? -1e9
                                      : ((c64 - b64) / D / 64.0) * 1000.0, "us/tile");
        show("colour clear, a 1-tile draw", (c1 < 0 || b1 < 0) ? -1e9
              : ((c1 - b1) / D) * 1000.0, "us/draw");
        // Four attachment sizes against their own no-clear twin: the slope is
        // the clear's bytes, the intercept is the job it costs.
        const double c16 = look("clearC-16tile"), b16 = look("frag65kA-16tile");
        const double c256 = look("clearC-256tile"), b256 = look("frag1M-256tile");
        show("colour clear, 256 KB / 16 tiles", (c16 < 0 || b16 < 0) ? -1e9
              : ((c16 - b16) / D) * 1000.0, "us/draw");
        show("colour clear, 1 MB / 64 tiles", (c64 < 0 || b64 < 0) ? -1e9
              : ((c64 - b64) / D) * 1000.0, "us/draw");
        show("colour clear, 4 MB / 256 tiles", (c256 < 0 || b256 < 0) ? -1e9
              : ((c256 - b256) / D) * 1000.0, "us/draw");
        if (c16 > 0 && b16 > 0 && c256 > 0 && b256 > 0)
            show("colour clear, per MB (16 -> 256 tiles)",
                 ((c256 - b256) - (c16 - b16)) / D / 3.75 * 1000.0, "us/MB");
    }
    {
        const double a1 = look("depth-attach-1t"), w1 = look("depth-write-1t");
        const double l1 = look("depth-lane-1t"), k1 = look("depth-clear-1t");
        const double b1 = look("frag4096-1tile");
        const double a64 = look("depth-attach-64t"), w64 = look("depth-write-64t");
        const double k64 = look("depth-clear-64t"), b64 = look("frag262k-64tile");
        show("depth attachment only, 1 tile", (a1 < 0 || b1 < 0) ? -1e9
              : ((a1 - b1) / D) * 1000.0, "us/draw");
        show("depth write on, 1 tile", (w1 < 0 || a1 < 0) ? -1e9
              : ((w1 - a1) / D) * 1000.0, "us/draw");
        show("gl_FragDepth write (the third lane), 1 tile", (l1 < 0 || a1 < 0) ? -1e9
              : ((l1 - a1) / D) * 1000.0, "us/draw");
        show("depth clear a draw, 1 tile", (k1 < 0 || w1 < 0) ? -1e9
              : ((k1 - w1) / D) * 1000.0, "us/draw");
        show("depth attachment only, per tile", (a64 < 0 || b64 < 0) ? -1e9
              : ((a64 - b64) / D / 64.0) * 1000.0, "us/tile");
        show("depth write on, per tile", (w64 < 0 || a64 < 0) ? -1e9
              : ((w64 - a64) / D / 64.0) * 1000.0, "us/tile");
        show("depth clear, per tile", (k64 < 0 || w64 < 0) ? -1e9
              : ((k64 - w64) / D / 64.0) * 1000.0, "us/tile");
    }
    {
        const double w0 = look("work0"), w8 = look("work8"), w32 = look("work32");
        const double w128 = look("work128");
        show("8 ALU iterations a fragment (slope)", (w8 < 0 || w0 < 0) ? -1e9
              : ((w8 - w0) / D / (8.0 * g_frags)) * 1e6, "ns/iteration");
        show("32 ALU iterations a fragment (slope)", (w32 < 0 || w0 < 0) ? -1e9
              : ((w32 - w0) / D / (32.0 * g_frags)) * 1e6, "ns/iteration");
        show("128 ALU iterations a fragment (slope)", (w128 < 0 || w0 < 0) ? -1e9
              : ((w128 - w0) / D / (128.0 * g_frags)) * 1e6, "ns/iteration");
    }
    {
        // The feedback loop: same draw, same fragments, only the sampler's
        // texture changes to the target's own.
        const double f1 = look("fb-fixed-1216x1"), s1 = look("fb-self-1216x1");
        const double f2 = look("fb-fixed-1536x256"), s2 = look("fb-self-1536x256");
        show("feedback loop, 1216x1 target", (s1 < 0 || f1 < 0) ? -1e9
              : ((s1 - f1) / D) * 1000.0, "us/draw");
        show("feedback loop, 1536x256 target", (s2 < 0 || f2 < 0) ? -1e9
              : ((s2 - f2) / D) * 1000.0, "us/draw");
    }
    {
        // The store planes: a fetch-free fragment, so the tile write is exposed.
        const double c0 = look("storeC-qkv"), cz = look("storeC-ZS-qkv");
        const double t0 = look("storeC-64t"), tz = look("storeC-ZS-64t");
        const double at = look("storeC-attach-64t");
        show("ZS store, 1536x256 (1.5 MB C + 1.18 MB ZS)", (cz < 0 || c0 < 0) ? -1e9
              : ((cz - c0) / D) * 1000.0, "us/draw");
        show("ZS store, 512x512 (1 MB C + 0.79 MB ZS)", (tz < 0 || t0 < 0) ? -1e9
              : ((tz - t0) / D) * 1000.0, "us/draw");
        show("depth attachment with the test OFF", (at < 0 || t0 < 0) ? -1e9
              : ((at - t0) / D) * 1000.0, "us/draw");
        show("colour store alone, 1536x256", (c0 < 0) ? -1e9 : (c0 / D) * 1000.0, "us/draw");
        show("colour store alone, 512x512", (t0 < 0) ? -1e9 : (t0 / D) * 1000.0, "us/draw");
    }
}


// ---- the feedback loop and the ZS store ---------------------------------
// Two arm families that answer the qkv-r3 question directly.  "fb-self" is the
// arm's pre-fix configuration: the draw target's own texture left bound as the
// sampler.  "store*" is a fetch-free fragment, so the tile store is what the
// draw is limited by, and colour-only against colour+ZS prices the second plane.
static void phase_fb() {
    printf("-- feedback: the target's own texture bound as the sampler\n");
    { Cfg c; c.w = 1216; c.h = 1; c.uni = true; arm("fb-fixed-1216x1", c); }
    { Cfg c; c.w = 1216; c.h = 1; c.uni = true; c.fb_self = true; arm("fb-self-1216x1", c); }
    { Cfg c; c.w = 1536; c.h = 256; c.uni = true; c.fixed_uv = true;
      arm("fb-fixed-1536x256", c); }
    { Cfg c; c.w = 1536; c.h = 256; c.uni = true; c.fixed_uv = true; c.fb_self = true;
      arm("fb-self-1536x256", c); }
}

static void phase_store() {
    printf("-- store: a fetch-free fragment, colour against colour plus ZS\n");
    { Cfg c; c.w = 512; c.h = 512; c.uni = true; c.nofetch = true; arm("storeC-64t", c); }
    { Cfg c; c.w = 512; c.h = 512; c.uni = true; c.nofetch = true; c.depth = true;
      c.depth_mode = 0; arm("storeC-attach-64t", c); }
    { Cfg c; c.w = 512; c.h = 512; c.uni = true; c.nofetch = true; c.depth = true;
      c.depth_mode = 1; arm("storeC-ZS-64t", c); }
    { Cfg c; c.w = 1536; c.h = 256; c.uni = true; c.nofetch = true; arm("storeC-qkv", c); }
    { Cfg c; c.w = 1536; c.h = 256; c.uni = true; c.nofetch = true; c.depth = true;
      c.depth_mode = 1; arm("storeC-ZS-qkv", c); }
}


// ---- the depth lane against all 65536 codes ------------------------------
// Two draws: the first writes every q16 code into a 256x256 DEPTH24 plane as
// the encoder does (code in its own bucket), the second samples the plane and
// compares floor(d * 65536) with the code the fragment's own position implies.
// Mismatches are counted per code class and the worst |diff| is reported, so
// "the lane decodes exactly" is a measurement over the whole code space and
// not a spot check.  No engine code, no engine formulas invented: the encode is
// what engine/src/shaders_attn.cpp emits and the decode is what it reads.
static const char* kLaneWrite =
    "#extension GL_EXT_frag_depth : enable\n"
    "precision highp float;"
    "uniform float W;"
    "void main(){float i=floor(gl_FragCoord.y)*W+floor(gl_FragCoord.x);"
    "gl_FragColor=vec4(0.0);"
    "gl_FragDepthEXT=(i+0.5)/65536.0;}\n";
static const char* kLaneRead =
    "precision highp float;uniform sampler2D D;uniform float H;"
    "uniform float W;"
    "void main(){float i=floor(gl_FragCoord.y)*W+floor(gl_FragCoord.x);"
    "vec2 t=vec2((gl_FragCoord.x+0.5)/W,(gl_FragCoord.y+0.5)/H);"
    "float got=floor(texture2D(D,t).r*65536.0);"
    "float d=got-i;float a=abs(d);"
    // encode the signed difference in [0,255] with 128 = zero
    "float c=clamp(128.0+d,0.0,255.0);"
    "gl_FragColor=vec4(c/255.0,step(0.5,a),step(1.5,a),1.0);}\n";

static int g_lane_w = 256, g_lane_h = 256;

static void phase_lane() {
    printf("-- lane: every code through the depth sampler, %dx%d\n", g_lane_w, g_lane_h);
    Tgt t = make_target(g_lane_w, g_lane_h, true);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glViewport(0, 0, g_lane_w, g_lane_h);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);
    glDepthMask(GL_TRUE);
    string log;
    for (int pass = 0; pass < 2; ++pass) {
        Prog p = build_raw(pass == 0 ? kLaneWrite : kLaneRead, log);
        if (!p.p) { printf("lane program failed: %s\n", log.c_str()); return; }
        glUseProgram(p.p);
        glUniform1f(glGetUniformLocation(p.p, "W"), (float)g_lane_w);
        if (pass == 1) {
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, t.depth);
            glUniform1i(glGetUniformLocation(p.p, "D"), 0);
            glUniform1f(glGetUniformLocation(p.p, "H"), (float)g_lane_h);
        }
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();
        if (pass == 0) {
            // the read pass renders into the colour plane of the same FBO; the
            // depth test would then compare against the codes just written, so
            // it is disabled and the mask off -- this draw writes colour only.
            glDisable(GL_DEPTH_TEST);
            glDepthMask(GL_FALSE);
        }
    }
    vector<uint8_t> px((size_t)g_lane_w * g_lane_h * 4);
    glReadPixels(0, 0, g_lane_w, g_lane_h, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
    {
        vector<uint32_t> dw((size_t)g_lane_w * g_lane_h);
        glReadPixels(0, 0, g_lane_w, g_lane_h, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, dw.data());
        printf("  raw depth words 0..5:");
        for (int k = 0; k < 6 && k < (int)dw.size(); ++k) printf(" %u", dw[(size_t)k]);
        printf("   (k*256+128 for k=0..: 128 384 640)\n");
    }
    long mism = 0, worst = 0;
    long byclass[4] = {0, 0, 0, 0};
    for (int y = 0; y < g_lane_h; ++y)
        for (int x = 0; x < g_lane_w; ++x) {
            const uint8_t* q = &px[((size_t)y * g_lane_w + x) * 4];
            if (!q[1]) continue;              // step(0.5, |d|) == 0: exact
            ++mism;
            const int d = (int)q[0] - 128;
            const long ad = d < 0 ? -d : d;
            if (ad > worst) worst = ad;
            const int code = y * 256 + x;     // the unsigned code this fragment wrote
            byclass[code < 256 ? 0 : code % 256 == 0 ? 1 : 2] += 0;
            (void)code;
            byclass[3] += 1;
        }
    const double total = (double)g_lane_w * (double)g_lane_h;
    printf("  codes written %.0f, mismatching %ld (%.2f%%), worst |diff| %ld codes\n", total, mism,
           100.0 * (double)mism / total, worst);
    glDisable(GL_DEPTH_TEST);
    glDeleteFramebuffers(1, &t.fbo);
    glDeleteTextures(1, &t.tex);
    glDeleteTextures(1, &t.depth);
}


// Is a UNORM8 fetch the same float the shader gets from n/255.0?  The lane
// reader rebuilds its two bytes as hi/255, lo/255 and feeds them to the same
// x_q16raw_at the colour path uses on a *fetched* texel; if the fetch's
// conversion rounds differently from the division, the two paths differ by an
// ulp, and a q16 unit (1/256 of the fetched value) can flip on the next
// multiply.  One draw writes the 256 byte values, the next fetches them and
// reports | fetched - n/255 | in units of 1/65536.
static const char* kUvWrite =
    "precision highp float;"
    "void main(){float n=floor(gl_FragCoord.x);gl_FragColor=vec4(n/255.0,0.0,0.0,1.0);}\n";
static const char* kUvRead =
    "precision highp float;uniform sampler2D S;"
    "void main(){float n=floor(gl_FragCoord.x);"
    "float f=texture2D(S,vec2((n+0.5)/256.0,0.5)).r;"
    "float d=abs(f-n/255.0)*65536.0;"
    "gl_FragColor=vec4(clamp(d,0.0,255.0)/255.0,step(0.5,d),0.0,1.0);}\n";

static void phase_uv() {
    printf("-- uv: is a UNORM8 fetch n/255.0 exactly?\n");
    Tgt t = make_target(256, 1, false);
    string log;
    for (int pass = 0; pass < 2; ++pass) {
        Prog p = build_raw(pass == 0 ? kUvWrite : kUvRead, log);
        if (!p.p) { printf("uv program failed: %s\n", log.c_str()); return; }
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glViewport(0, 0, 256, 1);
        glUseProgram(p.p);
        if (pass == 1) {
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, t.tex);
            glUniform1i(glGetUniformLocation(p.p, "S"), 0);
        }
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();
    }
    vector<uint8_t> px(256 * 4);
    glReadPixels(0, 0, 256, 1, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
    long bad = 0, worst = 0;
    for (int n = 0; n < 256; ++n) {
        const uint8_t* q = &px[n * 4];
        if (!q[1]) continue;
        ++bad;
        if (q[0] > worst) worst = q[0];
    }
    printf("  256 byte values, %ld differ from n/255.0 (worst %ld of 1/65536)\n", bad, worst);
}


// ---- the two shapes the qkv lane changes, priced one at a time -----------
// A 512x1 plane is what the qkv front writes (1536 rows / 3).  Two things about
// it are new with the lane and neither is in the model: a DEPTH attachment on a
// ONE-ROW target, and a reader fragment that must choose between the colour
// plane and the depth plane.
static const char* kShapeFetch =
    "precision highp float;uniform sampler2D S;uniform float W;"
    "void main(){float i=floor(gl_FragCoord.x);"
    "gl_FragColor=texture2D(S,vec2((i+0.5)/W,0.5));}\n";
static const char* kShapePlain =
    "precision highp float;"
    "void main(){gl_FragColor=vec4(0.25,0.5,0.75,1.0);}\n";
// The reader: one fetch for a pair row, a second texture when the row is the
// lane.  Both fetches are in the text, as the engine's reader has them.
static const char* kShapeReader =
    "precision highp float;uniform sampler2D C;uniform sampler2D D;"
    "uniform float W;uniform float LANE;"
    "void main(){float i=floor(gl_FragCoord.x);"
    "vec2 y=vec2((floor(i/2.0)+0.5)/W,0.5);"
    "vec4 c=texture2D(C,y);"
    "float k=mod(i,3.0);"
    "vec4 d=texture2D(D,y);"
    "gl_FragColor=(k==2.0&&LANE>0.5)?d:c;}\n";

static bool g_toggle = false;   // set the depth state inside the loop, a draw
static bool g_flush = false;    // a submit a draw: one job a draw, as the engine runs

static bool g_alt = false;   // alternate two targets: every draw a new job and a cold tile

static void shape_arm(const char* name, int w, int frags, bool depth, int depth_mode,
                      const char* fs, float lane) {
    Tgt t = make_target(w, 1, depth);
    Tgt t2 = make_target(w, 1, depth);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glViewport(0, 0, frags, 1);
    if (depth && depth_mode > 0) {
        glEnable(GL_DEPTH_TEST); glDepthFunc(GL_ALWAYS); glDepthMask(GL_TRUE);
    } else {
        glDisable(GL_DEPTH_TEST); glDepthMask(GL_FALSE);
    }
    Tgt src = make_target(w, 1, false);
    string log;
    Prog p = build_raw(fs, log);
    if (!p.p) { printf("shape program failed: %s\n", log.c_str()); return; }
    glUseProgram(p.p);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, src.tex);
    glUniform1i(glGetUniformLocation(p.p, "S"), 0);
    glUniform1i(glGetUniformLocation(p.p, "C"), 0);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, depth ? t.depth : src.tex);
    glUniform1i(glGetUniformLocation(p.p, "D"), 1);
    glUniform1f(glGetUniformLocation(p.p, "W"), (float)w);
    glUniform1f(glGetUniformLocation(p.p, "LANE"), lane);
    vector<double> v;
    for (int r = 0; r < 5; ++r) {
        glFinish();
        auto t0 = chrono::steady_clock::now();
        for (int k = 0; k < 200; ++k) {
            if (g_alt) glBindFramebuffer(GL_FRAMEBUFFER, (k & 1) ? t2.fbo : t.fbo);
            if (g_toggle && depth && depth_mode > 0) {
                // What the engine does per draw: the depth state around the
                // draw, because a plane that is not the lane must not carry it.
                glEnable(GL_DEPTH_TEST); glDepthFunc(GL_ALWAYS); glDepthMask(GL_TRUE);
                glDrawArrays(GL_TRIANGLES, 0, 3);
                glDisable(GL_DEPTH_TEST); glDepthMask(GL_FALSE);
            } else {
                glDrawArrays(GL_TRIANGLES, 0, 3);
            }
            // The engine draws once into each plane and then submits; a loop of
            // 200 draws into one FBO is ONE job, so its tile (and its ZS tile)
            // is stored once.  A flush a draw is the only way this arm prices
            // what the engine pays.
            if (g_flush) glFlush();
        }
        glFinish();
        v.push_back(chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count() / 200);
    }
    qsort(v.data(), v.size(), sizeof(double), cmp_d);
    printf("%-34s %5d frags  %8.4f ms/draw (min %8.4f)\n", name, frags, v[v.size() / 2], v.front());
    glDisable(GL_DEPTH_TEST);
    glDeleteFramebuffers(1, &t.fbo); glDeleteTextures(1, &t.tex);
    if (t.depth) glDeleteTextures(1, &t.depth);
    glDeleteFramebuffers(1, &src.fbo); glDeleteTextures(1, &src.tex);
}

static const char* kShapeLong =
    "precision highp float;"
    "void main(){vec4 v=vec4(0.25,0.5,0.75,1.0);"
    "for(int i=0;i<128;i++){v.x=v.x*0.9999+0.0001;}"
    "gl_FragColor=v;}\n";

static void phase_shape() {
    printf("-- shape: a 512x1 plane with and without a depth attachment, and a lane reader\n");
    shape_arm("qkv-shape colour only", 512, 512, false, 0, kShapePlain, 0.0f);
    shape_arm("qkv-shape +attach test off", 512, 512, true, 0, kShapePlain, 0.0f);
    shape_arm("qkv-shape +ZS test on", 512, 512, true, 1, kShapePlain, 0.0f);
    shape_arm("qkv-shape +ZS, fetch", 512, 512, true, 1, kShapeFetch, 0.0f);
    g_toggle = true;
    shape_arm("qkv-shape +ZS toggle/draw", 512, 512, true, 1, kShapePlain, 0.0f);
    shape_arm("qkv-shape +ZS+fetch toggle/draw", 512, 512, true, 1, kShapeFetch, 0.0f);
    g_toggle = false;
    printf("-- one job a draw (a flush a draw), which is how the engine runs\n");
    g_flush = true;
    shape_arm("job/draw colour only", 512, 512, false, 0, kShapePlain, 0.0f);
    shape_arm("job/draw +attach test off", 512, 512, true, 0, kShapePlain, 0.0f);
    shape_arm("job/draw +ZS test on", 512, 512, true, 1, kShapePlain, 0.0f);
    shape_arm("job/draw +ZS+fetch", 512, 512, true, 1, kShapeFetch, 0.0f);
    shape_arm("job/draw colour only+fetch", 512, 512, false, 0, kShapeFetch, 0.0f);
    g_flush = true;
    g_alt = true;
    g_flush = true;
    printf("-- the same shape with a 128-iteration body: does the ZS store eat QPU time?\n");
    shape_arm("long/shader colour only", 512, 512, false, 0, kShapeLong, 0.0f);
    shape_arm("long/shader +attach test off", 512, 512, true, 0, kShapeLong, 0.0f);
    shape_arm("long/shader +ZS test on", 512, 512, true, 1, kShapeLong, 0.0f);
    printf("-- two targets alternating, a flush a draw: a cold job and cold tiles\n");
    shape_arm("alt colour only", 512, 512, false, 0, kShapePlain, 0.0f);
    shape_arm("alt +attach test off", 512, 512, true, 0, kShapePlain, 0.0f);
    shape_arm("alt +ZS test on", 512, 512, true, 1, kShapePlain, 0.0f);
    g_alt = false;
    g_flush = false;
    printf("-- reader: 384 fragments, one fetch against the lane's two\n");
    shape_arm("reader pair (1 fetch)", 512, 384, false, 0, kShapeReader, 0.0f);
    shape_arm("reader triple (2 fetches)", 512, 384, true, 1, kShapeReader, 1.0f);
    printf("-- reader at the V-writer's shape\n");
    shape_arm("reader pair 768 frags", 512, 768, false, 0, kShapeReader, 0.0f);
    shape_arm("reader triple 768 frags", 512, 768, true, 1, kShapeReader, 1.0f);
}


// ---- is the reader's cost the plane it samples, or the lane? ------------
// The engine's readers sample the qkv plane's DEPTH attachment right after the
// qkv draw wrote it.  Three arms, one writer draw each iteration and one reader
// draw after it, all with a flush between so every draw is its own job:
//
//   reader -> the live DEPTH attachment   (the lane's shape)
//   reader -> the live COLOUR attachment  (the pair shape)
//   reader -> a STALE plane of the same size, written once
//
// The depth arm minus the colour arm is the depth-specific term; the stale arm
// is the no-dependency floor.  A shadow/blit copy inside Mesa would land in the
// depth arm only, and -- unlike an ioctl count -- this measures it.
static const char* kReaderOne =
    "precision highp float;uniform sampler2D S;uniform float W;uniform float H;"
    "void main(){float i=floor(gl_FragCoord.x);"
    "vec2 y=vec2((i+0.5)/W,0.5);gl_FragColor=texture2D(S,y);}\n";

static void copy_arm(const char* name, int which) {   // 0 depth, 1 colour, 2 stale
    const int W = 598, H = 768;
    Tgt f = make_target(W, H, true);
    Tgt stale = make_target(W, H, false);
    Tgt dst = make_target(H, 1, false);
    string log;
    Prog pw = build_raw(kShapePlain, log);       // writes colour (+depth, test on)
    Prog pr = build_raw(kReaderOne, log);
    if (!pw.p || !pr.p) { printf("copy program failed: %s\n", log.c_str()); return; }
    // fill the stale plane once
    glBindFramebuffer(GL_FRAMEBUFFER, stale.fbo);
    glViewport(0, 0, W, H);
    glUseProgram(pw.p);
    glDisable(GL_DEPTH_TEST);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();
    GLuint src = which == 0 ? f.depth : which == 1 ? f.tex : stale.tex;
    vector<double> v;
    for (int r = 0; r < 5; ++r) {
        glFinish();
        auto t0 = chrono::steady_clock::now();
        for (int k = 0; k < 100; ++k) {
            // the writer: the whole plane, depth stored with colour
            glBindFramebuffer(GL_FRAMEBUFFER, f.fbo);
            glViewport(0, 0, W, H);
            glUseProgram(pw.p);
            glEnable(GL_DEPTH_TEST); glDepthFunc(GL_ALWAYS); glDepthMask(GL_TRUE);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glDisable(GL_DEPTH_TEST); glDepthMask(GL_FALSE);
            glFlush();
            // the reader: one texel a fragment, from whichever plane
            glBindFramebuffer(GL_FRAMEBUFFER, dst.fbo);
            glViewport(0, 0, H, 1);
            glUseProgram(pr.p);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, src);
            glUniform1i(glGetUniformLocation(pr.p, "S"), 0);
            glUniform1f(glGetUniformLocation(pr.p, "W"), (float)W);
            glUniform1f(glGetUniformLocation(pr.p, "H"), (float)H);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glFlush();
        }
        glFinish();
        v.push_back(chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count() / 100);
    }
    qsort(v.data(), v.size(), sizeof(double), cmp_d);
    printf("%-32s %8.4f ms a write+read (min %8.4f)\n", name, v[v.size() / 2], v.front());
    glDeleteFramebuffers(1, &f.fbo); glDeleteTextures(1, &f.tex); glDeleteTextures(1, &f.depth);
    glDeleteFramebuffers(1, &stale.fbo); glDeleteTextures(1, &stale.tex);
    glDeleteFramebuffers(1, &dst.fbo); glDeleteTextures(1, &dst.tex);
}

static void phase_copy() {
    printf("-- copy: the reader's plane, 598x768 written each iteration\n");
    copy_arm("reader -> live DEPTH (the lane)", 0);
    copy_arm("reader -> live COLOUR (the pair)", 1);
    copy_arm("reader -> STALE plane (no dep)", 2);
}


// ---- the starvation sweep -------------------------------------------------
// One kernel body, one fixed amount of work a fragment, and the draw's shape
// swept: a 1-row target (W x 1, so a tile holds 64 fragments = one warp) against
// a 64-wide target (64 x H, so one tile holds up to 4096 fragments = 64 warps).
// The counters, not the wall, because the question is idle: idle per fragment
// and idle as a share of the QPU's fragment time, at each point.
static const char* kSweepBody =
    "precision highp float;"
    "void main(){vec4 v=vec4(0.25,0.5,0.75,1.0);"
    "for(int i=0;i<32;i++){v.x=v.x*0.9999+0.0001;}"
    "gl_FragColor=v;}\n";

struct SweepRec { long idle, frag, exec, quads; };

static void sweep_arm(int w, int h, const char* label, SweepRec* out) {
    Tgt t = make_target(w, h, false);
    string log;
    Prog p = build_raw(kSweepBody, log);
    if (!p.p) { printf("sweep program failed: %s\n", log.c_str()); return; }
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glViewport(0, 0, w, h);
    glUseProgram(p.p);
    const int iters = 20;
    glDrawArrays(GL_TRIANGLES, 0, 3);   // warm
    glFinish();
    auto t0 = chrono::steady_clock::now();
    for (int k = 0; k < iters; ++k) { glDrawArrays(GL_TRIANGLES, 0, 3); glFlush(); }
    glFinish();
    const double wall = chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count() / iters;
    g_pm->begin();
    for (int k = 0; k < iters; ++k) { glDrawArrays(GL_TRIANGLES, 0, 3); glFlush(); }
    PerfMon::Sample s = g_pm->end();
    glFinish();
    long long v[4] = {0, 0, 0, 0};
    static const char* want[4] = {"idle-clk-cycles", "clk-cycles-fragment-shading",
                                  "executing-valid-instr", "quads"};
    for (size_t k = 0; k < s.value.size(); ++k) {
        const string& tag = g_pm->picked_name(k);
        for (int q = 0; q < 4; ++q) if (tag.find(want[q]) != string::npos) v[q] += (long long)s.value[k];
    }
    const double n = (double)iters;
    const double to_ms = 1.0 / (g_pm->qpus() * PERFCNT_CLOCK_MHZ * 1000.0) / n;
    const long frags = (long)w * h;
    const long tiles = (long)((w + 63) / 64) * ((h + 63) / 64);
    out->idle = (long)((double)v[0] * to_ms * 1e6);   // ns a draw
    out->frag = (long)((double)v[1] * to_ms * 1e6);
    out->exec = (long)((double)v[2] * to_ms * 1e6);
    out->quads = (long)(v[3] / (long long)n);
    const double idle_ms = (double)v[0] * to_ms, frag_ms = (double)v[1] * to_ms;
    printf("%-22s %5dx%-5d %6ld frags %4ld tiles %8.4f ms  frag %7.4f  idle %7.4f (%3.0f%%)  "
           "idle/frag %6.2f ns  exec %7.4f  quads %7ld\n",
           label, w, h, frags, tiles, wall, frag_ms, idle_ms,
           frag_ms > 0 ? 100.0 * idle_ms / frag_ms : 0.0,
           frags ? (double)v[0] * to_ms * 1e6 / (double)frags : 0.0, (double)v[2] * to_ms,
           out->quads);
    glDeleteFramebuffers(1, &t.fbo);
    glDeleteTextures(1, &t.tex);
}

static void phase_sweep() {
    printf("-- sweep: one body, 32 ALU iterations a fragment, a flush a draw\n");
    printf("%-22s %5s     %6s %4s %8s      %7s  %7s %6s  %6s       %7s  %7s\n", "arm", "shape",
           "frags", "tiles", "wall ms", "frag ms", "idle ms", "idle%", "ns/fr", "exec ms", "quads");
    printf("-- A: one row tall (a tile holds 64 fragments)\n");
    const int W[] = {64, 128, 256, 512, 768, 1024, 2048};
    for (int i = 0; i < 7; ++i) { SweepRec r; sweep_arm(W[i], 1, "A row", &r); }
    printf("-- B: 64 wide (one tile holds the whole column)\n");
    const int H[] = {1, 2, 4, 8, 16, 32, 64, 128, 512};
    for (int i = 0; i < 9; ++i) { SweepRec r; sweep_arm(64, H[i], "B column", &r); }
    printf("-- C: the lane's own two widths, one row tall\n");
    { SweepRec r; sweep_arm(512, 1, "C lane 512", &r); }
    { SweepRec r; sweep_arm(768, 1, "C pair 768", &r); }
}


// ---- the ZS store on a one-row tile --------------------------------------
// Every depth-store arm so far used full tiles.  The engine's qkv target is one
// row tall, so its tiles are 64x1 -- partial -- and this measures what a ZS
// store costs there against full-tile controls.  A fetch-free fragment, so the
// store is the critical path, and a flush a draw so every draw is its own job.
static void zs_arm(int w, int h, bool zs, const char* label) {
    Tgt t = make_target(w, h, zs);
    string log;
    Prog p = build_raw(kShapePlain, log);
    if (!p.p) { printf("zs program failed: %s\n", log.c_str()); return; }
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glViewport(0, 0, w, h);
    glUseProgram(p.p);
    if (zs) { glEnable(GL_DEPTH_TEST); glDepthFunc(GL_ALWAYS); glDepthMask(GL_TRUE); }
    else    { glDisable(GL_DEPTH_TEST); glDepthMask(GL_FALSE); }
    const int iters = 20;
    glDrawArrays(GL_TRIANGLES, 0, 3); glFinish();
    g_pm->begin();
    for (int k = 0; k < iters; ++k) { glDrawArrays(GL_TRIANGLES, 0, 3); glFlush(); }
    PerfMon::Sample s = g_pm->end();
    glFinish();
    long long v[4] = {0, 0, 0, 0};
    static const char* want[4] = {"idle-clk-cycles", "clk-cycles-fragment-shading",
                                  "executing-valid-instr", "quads"};
    for (size_t k = 0; k < s.value.size(); ++k) {
        const string& tag = g_pm->picked_name(k);
        for (int q = 0; q < 4; ++q) if (tag.find(want[q]) != string::npos) v[q] += (long long)s.value[k];
    }
    const double to_ms = 1.0 / (g_pm->qpus() * PERFCNT_CLOCK_MHZ * 1000.0) / iters;
    const double idle = (double)v[0] * to_ms, frag = (double)v[1] * to_ms;
    const long tiles = (long)((w + 63) / 64) * ((h + 63) / 64);
    printf("%-26s %5dx%-4d zs=%d %4ld tiles  frag %7.4f  idle %7.4f  idle/tile %8.2f us\n",
           label, w, h, (int)zs, tiles, frag, idle, tiles ? idle * 1000.0 / (double)tiles : 0.0);
    glDisable(GL_DEPTH_TEST);
    glDeleteFramebuffers(1, &t.fbo); glDeleteTextures(1, &t.tex);
    if (t.depth) glDeleteTextures(1, &t.depth);
}

// One job, one draw, many bins: the tile buffer is allocated per bin, and a
// depth attachment doubles a bin's footprint (4 KB colour against 8 KB
// colour+Z+S).  If the RCL's bin pipeline is limited by tile-buffer bytes the
// concurrency falls and idle rises inside the job -- which no earlier arm has
// looked at.  A linear 13 us a bin says the footprint is not the constraint.
static void phase_binjob() {
    printf("-- binjob: one job, one draw, many bins, fetch-free body\n");
    const int shapes[][2] = {{512, 512}, {1024, 1024}, {2048, 1024}};
    for (int i = 0; i < 3; ++i) {
        zs_arm(shapes[i][0], shapes[i][1], false, "one job colour");
        zs_arm(shapes[i][0], shapes[i][1], true, "one job colour+ZS");
    }
}

static void phase_zsrow() {
    printf("-- zsrow: a fetch-free fragment, colour only against colour+ZS\n");
    const int shapes[][2] = {{64, 1}, {512, 1}, {768, 1}, {1536, 1}, {512, 512}, {1536, 256}};
    for (int i = 0; i < 6; ++i) {
        zs_arm(shapes[i][0], shapes[i][1], false, "colour only");
        zs_arm(shapes[i][0], shapes[i][1], true, "colour + ZS");
    }
}


// ---- how many jobs in flight does a ZS plane allow? ----------------------
// Rotate draws over K targets so K jobs can be in flight, with and without a
// depth attachment: if the tile buffer's footprint per bin halves with ZS, the
// per-draw cost should step up at a lower K.  No flush inside the loop, so the
// CPU runs ahead exactly as it does in a block of dependent draws.
static void bins_arm(int w, int h, int K, bool zs, const char* label) {
    static Tgt ts[8][2];
    for (int i = 0; i < K; ++i) ts[i][zs ? 1 : 0] = make_target(w, h, zs);
    string log;
    Prog p = build_raw(kShapePlain, log);
    if (!p.p) { printf("bins program failed: %s\n", log.c_str()); return; }
    glUseProgram(p.p);
    if (zs) { glEnable(GL_DEPTH_TEST); glDepthFunc(GL_ALWAYS); glDepthMask(GL_TRUE); }
    else    { glDisable(GL_DEPTH_TEST); glDepthMask(GL_FALSE); }
    glViewport(0, 0, w, h);
    const int iters = 40;
    glBindFramebuffer(GL_FRAMEBUFFER, ts[0][zs ? 1 : 0].fbo);
    glDrawArrays(GL_TRIANGLES, 0, 3); glFinish();
    vector<double> v;
    for (int r = 0; r < 5; ++r) {
        glFinish();
        auto t0 = chrono::steady_clock::now();
        for (int k = 0; k < iters; ++k) {
            glBindFramebuffer(GL_FRAMEBUFFER, ts[k % K][zs ? 1 : 0].fbo);
            glDrawArrays(GL_TRIANGLES, 0, 3);
        }
        glFinish();
        v.push_back(chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count() / iters);
    }
    qsort(v.data(), v.size(), sizeof(double), cmp_d);
    printf("%-28s %4dx%-4d K=%d zs=%d  %7.4f ms/draw (min %7.4f)\n", label, w, h, K, (int)zs,
           v[v.size() / 2], v.front());
    glDisable(GL_DEPTH_TEST);
    for (int i = 0; i < K; ++i) {
        glDeleteFramebuffers(1, &ts[i][zs ? 1 : 0].fbo);
        glDeleteTextures(1, &ts[i][zs ? 1 : 0].tex);
        if (ts[i][zs ? 1 : 0].depth) glDeleteTextures(1, &ts[i][zs ? 1 : 0].depth);
        ts[i][zs ? 1 : 0] = Tgt();
    }
}

static void phase_bins() {
    printf("-- bins: draws rotated over K targets, no flush inside the loop\n");
    const int Ks[] = {2, 4, 6, 8};
    for (int i = 0; i < 4; ++i) {
        bins_arm(512, 1, Ks[i], false, "512x1 colour");
        bins_arm(512, 1, Ks[i], true, "512x1 colour+ZS");
    }
    for (int i = 0; i < 4; ++i) {
        bins_arm(1536, 256, Ks[i], false, "1536x256 colour");
        bins_arm(1536, 256, Ks[i], true, "1536x256 colour+ZS");
    }
}


// ---- warps against latency: the law's blind spot -------------------------
// The law (idle ~ 23.7 us + 1.93 us a tile) was measured with a compute-bound
// body: warps retire independently and a tile costs the same however many it
// holds.  A matvec body is TMU-latency bound: a warp that issues a fetch and
// waits cannot be replaced unless another warp is resident on that QPU.  This
// runs the same ladder with both bodies and prints idle against tiles AND
// against the warps the draw supplies (64 fragments a warp, four QPUs, so
// warps a QPU = fragments / 256).
static const char* kBodyAlu =
    "precision highp float;"
    "void main(){vec4 v=vec4(0.25,0.5,0.75,1.0);"
    "for(int i=0;i<32;i++){v.x=v.x*0.9999+0.0001;}"
    "gl_FragColor=v;}\n";
static const char* kBodyTmu =
    "precision highp float;uniform sampler2D S;uniform vec2 WH;"
    "void main(){vec2 uv=(gl_FragCoord.xy+vec2(0.5))/WH;float acc=0.0;"
    "for(int i=0;i<8;i++){vec4 c=texture2D(S,uv);acc+=c.x;"
    "uv=vec2(c.y,c.z)*0.5+uv*0.25;}"
    "gl_FragColor=vec4(acc);}\n";

static void warp_arm(int w, int h, bool tmu, GLuint src) {
    Tgt t = make_target(w, h, false);
    string log;
    Prog p = build_raw(tmu ? kBodyTmu : kBodyAlu, log);
    if (!p.p) { printf("warp program failed: %s\n", log.c_str()); return; }
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glViewport(0, 0, w, h);
    glUseProgram(p.p);
    if (tmu) {
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, src);
        glUniform1i(glGetUniformLocation(p.p, "S"), 0);
        glUniform2f(glGetUniformLocation(p.p, "WH"), (float)w, (float)h);
    }
    const int iters = 20;
    glDrawArrays(GL_TRIANGLES, 0, 3); glFinish();
    g_pm->begin();
    for (int k = 0; k < iters; ++k) { glDrawArrays(GL_TRIANGLES, 0, 3); glFlush(); }
    PerfMon::Sample s = g_pm->end();
    glFinish();
    long long v[3] = {0, 0, 0};
    (void)0;
    static const char* want[3] = {"idle-clk-cycles", "clk-cycles-fragment-shading",
                                  "executing-valid-instr"};
    for (size_t k = 0; k < s.value.size(); ++k) {
        const string& tag = g_pm->picked_name(k);
        for (int q = 0; q < 3; ++q) if (tag.find(want[q]) != string::npos) v[q] += (long long)s.value[k];
    }
    const double to_ms = 1.0 / (g_pm->qpus() * PERFCNT_CLOCK_MHZ * 1000.0) / iters;
    const double idle = (double)v[0] * to_ms, frag = (double)v[1] * to_ms;
    const long tiles = (long)((w + 63) / 64) * ((h + 63) / 64);
    const long warps = (long)w * h / 64;
    printf("%-5s %5dx%-5d %6ld frags %5ld tiles %5ld warps %6.2f w/QPU  frag %8.4f  idle %8.4f  "
           "idle/tile %8.2f us  idle/warp %8.2f us\n",
           tmu ? "tmu" : "alu", w, h, (long)w * h, tiles, warps, warps / 4.0, frag, idle,
           tiles ? idle * 1000.0 / (double)tiles : 0.0,
           warps ? idle * 1000.0 / (double)warps : 0.0);
    glDeleteFramebuffers(1, &t.fbo); glDeleteTextures(1, &t.tex);
}

static void phase_warps() {
    printf("-- warps: the same ladder, a compute-bound body and a fetch-bound one\n");
    Tgt src = make_target(512, 64, false);
    const int shapes[][2] = {{64, 1}, {128, 1}, {256, 1}, {512, 1}, {768, 1}, {1024, 1},
                             {2048, 1}, {64, 8}, {64, 32}, {64, 64}, {64, 128}, {64, 512}};
    for (int i = 0; i < 12; ++i) {
        warp_arm(shapes[i][0], shapes[i][1], false, src.tex);
        warp_arm(shapes[i][0], shapes[i][1], true, src.tex);
    }
    glDeleteFramebuffers(1, &src.fbo); glDeleteTextures(1, &src.tex);
}


// ---- the fetch burst: n independent loads a step --------------------------
// The pair kernel issues 4 requests a 4-column step (2 weights + 2
// activations) and the lane kernel 5 (3 weights + 2 activations).  The TMU
// keeps a bounded number of requests in flight per QPU, so a burst one wider
// than the queue would stall the sending warp: idle up, exec down, no
// dependence on warps or tiles.  One body, one shape, one plane as the source,
// n independent loads an iteration for n = 1..6, and n x iters fetches a
// fragment either way.
static string burst_text(int n, int iters) {
    string s =
        "precision highp float;uniform sampler2D S;uniform vec2 WH;"
        "void main(){vec2 uv=(gl_FragCoord.xy+0.5)/WH;float acc=0.0;"
        "for(int i=0;i<" + to_string(iters) + ";i++){float fi=float(i)*0.001;";
    for (int k = 0; k < n; ++k) {
        // Distinct constant offsets, so the loads are independent of one
        // another and cannot be commoned up, and the loop index keeps them from
        // being hoisted out of the loop.
        char off[32];
        snprintf(off, sizeof off, "%.4f", 0.0007 * (k + 1));
        s += "acc+=texture2D(S,uv+vec2(fi+" + string(off) + ",0.0)).x;";
    }
    s += "}gl_FragColor=vec4(acc);}\n";
    return s;
}

static void burst_arm(int w, int h, int n, int iters, GLuint src) {
    Tgt t = make_target(w, h, false);
    string log;
    Prog p = build_raw(burst_text(n, iters).c_str(), log);
    if (!p.p) { printf("burst n=%d failed: %s\n", n, log.c_str()); return; }
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glViewport(0, 0, w, h);
    glUseProgram(p.p);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, src);
    glUniform1i(glGetUniformLocation(p.p, "S"), 0);
    glUniform2f(glGetUniformLocation(p.p, "WH"), (float)w, (float)h);
    const int rep = 20;
    glDrawArrays(GL_TRIANGLES, 0, 3); glFinish();
    g_pm->begin();
    for (int k = 0; k < rep; ++k) { glDrawArrays(GL_TRIANGLES, 0, 3); glFlush(); }
    PerfMon::Sample s = g_pm->end();
    glFinish();
    long long v[3] = {0, 0, 0};
    static const char* want[3] = {"idle-clk-cycles", "clk-cycles-fragment-shading",
                                  "executing-valid-instr"};
    for (size_t k = 0; k < s.value.size(); ++k) {
        const string& tag = g_pm->picked_name(k);
        for (int q = 0; q < 3; ++q) if (tag.find(want[q]) != string::npos) v[q] += (long long)s.value[k];
    }
    const double to_ms = 1.0 / (g_pm->qpus() * PERFCNT_CLOCK_MHZ * 1000.0) / rep;
    const long tiles = (long)((w + 63) / 64) * ((h + 63) / 64);
    printf("n=%d %5dx%-4d %4ld tiles %4d iters %6d fetches/frag  frag %8.4f  idle %8.4f  "
           "exec %8.4f  idle/tile %7.2f us\n",
           n, w, h, tiles, iters, n * iters, (double)v[1] * to_ms, (double)v[0] * to_ms,
           (double)v[2] * to_ms, tiles ? (double)v[0] * to_ms * 1000.0 / (double)tiles : 0.0);
    glDeleteFramebuffers(1, &t.fbo); glDeleteTextures(1, &t.tex);
}

static void phase_burst() {
    printf("-- burst: n independent fetches an iteration, one plane, 512x1 and 768x1\n");
    Tgt src = make_target(512, 64, false);
    for (int n = 1; n <= 6; ++n) burst_arm(512, 1, n, 16, src.tex);
    for (int n = 1; n <= 6; ++n) burst_arm(768, 1, n, 16, src.tex);
    glDeleteFramebuffers(1, &src.fbo); glDeleteTextures(1, &src.tex);
}

// ---- the counter pass ---------------------------------------------------
// The eight counters that name a term rather than a symptom.  "store" is the
// one the tile-store claim rests on: TLB-quads-written-to-color-buffer is the
// RCL actually writing a tile's colour, counted the same way the QPU's cycles
// are, so a tile-store coefficient can be checked against it instead of being
// inferred from a wall delta.
struct CntPick { const char* want; const char* label; };
static const CntPick kPicks[] = {
    {"clk-cycles-fragment-shading", "frag"},
    {"QPU-total-idle-clk-cycles", "idle"},
    {"executing-valid-instr", "exec"},
    {"waiting-TMU", "tmustall"},
    {"TMU-total-text-quads-processed", "tmuq"},
    {"TLB-quads-written-to-color-buffer", "store"},
    {"TLB-quads-passing-z-and-stencil-test", "zpass"},
    {"FEP-valid-quads", "fepq"},
};
static const int kPicksN = (int)(sizeof(kPicks) / sizeof(kPicks[0]));
// One region an arm, in the same shape as the wall table.  A PERFCNT region
// ends with a finish of its own, so its wall is measured *before* the monitor
// starts: the wall column below and the wall column above are the same
// quantity, and nonshade = wall - frag is the part the QPU's cycle accounting
// cannot see (the RCL, the submit, the wait).
static void counted(const Cfg& c, const char* name) {
    g_nodraw = false;
    g_cfg = c;
    setup_scene(c);
    chain();
    glFinish();
    auto t0 = chrono::steady_clock::now();
    for (int k = 0; k < g_iters; ++k) chain();
    glFinish();
    const double wall = chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count() /
                        g_iters / g_draws;
    g_pm->begin();
    for (int k = 0; k < g_iters; ++k) chain();
    PerfMon::Sample s = g_pm->end();
    glFinish();
    long long v[kPicksN] = {0};
    for (size_t k = 0; k < s.value.size(); ++k) {
        const string& t = g_pm->picked_name(k);
        for (int p = 0; p < kPicksN; ++p)
            if (t.find(kPicks[p].want) != string::npos) v[p] += (long long)s.value[k];
    }
    const double n = (double)(g_draws * g_iters);
    const double to_ms = 1.0 / (g_pm->qpus() * PERFCNT_CLOCK_MHZ * 1000.0) / n;
    printf("CNT %-26s wall %8.4f frag %8.4f idle %7.4f exec %8.4f nonshade %8.4f", name, wall,
           (double)v[0] * to_ms, (double)v[1] * to_ms, (double)v[2] * to_ms,
           wall - (double)v[0] * to_ms);
    for (int p = 3; p < kPicksN; ++p) printf(" %s %.0f", kPicks[p].label, (double)v[p] / n);
    printf("\n");
    fflush(stdout);
    free_scene();
}

int main(int argc, char** argv) {
    const char* phase = "all";
    bool list_counters = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--draws") && i + 1 < argc) g_draws = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) g_iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) g_reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--frags") && i + 1 < argc) g_frags = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--phase") && i + 1 < argc) phase = argv[++i];
        else if (!strcmp(argv[i], "--list-counters")) list_counters = true;
        else if (!strcmp(argv[i], "--only") && i + 1 < argc) g_only = argv[++i];
        else if (!strcmp(argv[i], "--lane-w") && i + 1 < argc) g_lane_w = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lane-h") && i + 1 < argc) g_lane_h = atoi(argv[++i]);
        else {
            printf("usage: %s [--draws D] [--iters K] [--reps R] [--frags W]\n"
                   "          [--phase floor|state|tiles|area|clear|depth|work|all]\n"
                   "          [--list-counters]\n", argv[0]);
            return 2;
        }
    }
    if (g_draws < 2 || g_draws > 16) { printf("--draws must be 2..16\n"); return 2; }
    if (g_frags < 64 || g_frags > 2048) { printf("--frags must be 64..2048\n"); return 2; }
    EglSurfaceless e = egl_surfaceless_init(2);
    if (!e.ok()) return 1;
    printf("== draw_model_probe: %d draws a chain, %d chains a repeat, %d reps, %d fragments ==\n",
           g_draws, g_iters, g_reps, g_frags);
    printf("renderer %s | %s\n", (const char*)glGetString(GL_RENDERER),
           (const char*)glGetString(GL_VERSION));
    if (list_counters) {
        PerfMon lpm;
        if (lpm.missing()) return 0;
        lpm.list();
        return 0;
    }
    PerfMon pm;
    g_pm = &pm;
    const bool want_cnt = perfcnt_enabled();
    // Armed here, not at the counter pass: a phase that reads the counters
    // itself (sweep, lane) runs before it, and an unarmed monitor reports zeros
    // rather than failing, which is the kind of zero that reads as a result.
    bool cnt_ready = false;
    if (want_cnt && !pm.missing())
        cnt_ready = pm.pick({"clk-cycles-fragment-shading", "QPU-total-idle-clk-cycles",
                             "executing-valid-instr", "waiting-TMU", "TMU-total-text-quads-processed",
                             "TLB-quads-written-to-color-buffer",
                             "TLB-quads-passing-z-and-stencil-test", "FEP-valid-quads"});

    const float tri[6] = {-1, -1, 3, -1, -1, 3};
    GLuint vb = 0;
    glGenBuffers(1, &vb);
    glBindBuffer(GL_ARRAY_BUFFER, vb);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glClearColor(0.f, 0.f, 0.f, 0.f);
    glClearDepthf(1.0f);

    printf("\n%-28s %5s %5s %10s %10s %9s %9s\n", "arm", "draws", "jobs", "ms/chain",
           "ms/min", "ms/draw", "ms/job");
    const bool all = !strcmp(phase, "all");
    if (all || !strcmp(phase, "floor")) phase_floor();
    if (all || !strcmp(phase, "state")) phase_state();
    if (all || !strcmp(phase, "tiles")) phase_tiles();
    if (all || !strcmp(phase, "area")) phase_area();
    if (all || !strcmp(phase, "clear")) phase_clear();
    if (all || !strcmp(phase, "depth")) phase_depth();
    if (all || !strcmp(phase, "work")) phase_work();
    if (all || !strcmp(phase, "fb")) phase_fb();
    if (all || !strcmp(phase, "store")) phase_store();
    if (!strcmp(phase, "lane")) phase_lane();
    if (!strcmp(phase, "uv")) phase_uv();
    if (!strcmp(phase, "shape")) phase_shape();
    if (!strcmp(phase, "copy")) phase_copy();
    if (!strcmp(phase, "sweep")) phase_sweep();
    if (!strcmp(phase, "zsrow")) phase_zsrow();
    if (!strcmp(phase, "bins")) phase_bins();
    if (!strcmp(phase, "warps")) phase_warps();
    if (!strcmp(phase, "burst")) phase_burst();
    if (!strcmp(phase, "binjob")) phase_binjob();
    derived();

    if (want_cnt) {
        if (cnt_ready) {
            printf("\n-- counters: PERFCNT, %d QPU-equivalents at %d MHz, per draw\n", PERFCNT_QPUS,
                   PERFCNT_CLOCK_MHZ);
            for (size_t i = 0; i < g_cfgs.size(); ++i) counted(g_cfgs[i], g_seen[i].c_str());
        }
    }
    return 0;
}

