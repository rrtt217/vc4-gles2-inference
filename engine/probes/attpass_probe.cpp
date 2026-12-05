// What do the per-position attention passes cost as DRAWS?
//
// The attention block is seven dependent draws (qkv, rope write, qk-norm,
// qrot, scores, stats, v).  Four of them are tiny: their fragment work is a
// handful of instructions per head or per texel, so what they cost is the
// submit and the round trip -- which draw_cost_probe measured at 0.13 ms
// pipelined to 0.65 ms dependent, against 0.004-0.03 ms of shading.  This
// prices the three per-position ones (qk-norm, qrot, stats) with the engine
// text and the MiniMind3 shape, against a null draw measured the same way.
//
// What it answers: how much of a layer is left in these draws, i.e. the
// ceiling on what fusing them can return.  It does not attempt the fusion.
//
// build: make -C engine probes/attpass_probe[_pi]
// run:   ./attpass_probe [iters]   (default 20)
#include "egl_surfaceless.h"
#include "perfcnt.h"
#include "matvec_bench.h"

#include "shaders/shaders.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace std;

bool gpu_q4_shift() { return false; }

// The attention text is assembled by the engine for an ESSL 3.00 context
// (gpu_prog.cpp's wrapper: gl_FragColor renamed, texture2D aliased, the
// precision injected).  A probe has to do the same or it compiles the text as
// ES2 and fails.
static string es3_wrap(const string& src) {
    string body = src;
    for (size_t at = body.find("gl_FragColor"); at != string::npos;
         at = body.find("gl_FragColor", at + 12))
        body.replace(at, 12, "frag_color");
    return "#version 300 es\nprecision highp float;\nout vec4 frag_color;\n"
           "#define texture2D texture\n#define textureCube texture\n" + body;
}

// ES3 programs need both stages in ESSL 3.00; the engine renames the vertex
// attribute the same way (gpu_prog.cpp).
static GLuint es3_program(const string& frag) {
    const char* vs = "#version 300 es\nprecision highp float;\n#define attribute in\n"
                     "attribute vec2 p; void main(){gl_Position=vec4(p,0.,1.);}";
    GLuint v = mb_compile(GL_VERTEX_SHADER, vs);
    GLuint f = mb_compile(GL_FRAGMENT_SHADER, frag);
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

static GLuint null_prog() {
    return mb_program("precision highp float;void main(){gl_FragColor=vec4(0.0);}");
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int iters = 20;
    if (argc > 1) iters = atoi(argv[1]);

    // The attention text is ESSL 3.00 (the engine's own wrapper), so the context
    // must be one: VC4 grants it when asked, and an ES2 context rejects the
    // shader outright.
    // The engine turns ES3 on the same way (gpu_gl.cpp:165): Mesa's overrides
    // before EGL exists.  Without them the board reports ES 2.0 and refuses the
    // context no matter which renderable bit is asked for.
    setenv("MESA_GLES_VERSION_OVERRIDE", "3.0", 0);
    setenv("MESA_GLSL_VERSION_OVERRIDE", "300", 0);
    EglSurfaceless e = egl_surfaceless_init(3);
    if (!e.ok()) { printf("no EGL ES3 context; the attention text needs one\n"); return 1; }
    printf("== attpass_probe ==\nrenderer %s\n", (const char*)glGetString(GL_RENDERER));
    mb_quad();

    AttnConfig c;
    c.dim = 768; c.kv_dim = 384; c.heads = 12; c.kv_heads = 6; c.head_dim = 64;
    c.seq = 768; c.qk_norm = true; c.causal = true;
    c.kv.bits = 16;             // the engine's default KV=q16
    c.kv.texels = c.kv_dim / 2; // [K | V] row width in q16 pairs

    const int qkv_w = (c.dim / 2) + (c.kv_dim / 2) * 2;   // q + k + v, q16 pairs
    const vector<unsigned char> z((size_t)2048 * 4, 1);
    GLuint qkv = mb_texture(qkv_w, 1, vector<unsigned char>((size_t)qkv_w * 4, 3));
    GLuint rope = mb_texture(c.dim / 2, 2, vector<unsigned char>((size_t)c.dim / 2 * 8, 3));
    GLuint qnorm = mb_texture(c.dim, 1, vector<unsigned char>((size_t)c.dim * 4, 3));
    const int score_w = (c.seq + 1) / 2;
    GLuint scores = mb_texture(score_w, c.heads,
                               vector<unsigned char>((size_t)score_w * c.heads * 4, 3));
    (void)z;

    struct Pass { const char* name; GLuint prog; int w, h; vector<GLuint> tex; };
    vector<Pass> ps;
    ps.push_back({"null", null_prog(), c.heads, 1, {}});
    ps.push_back({"qk-norm", es3_program(es3_wrap(att_qnorm_scale(c))), c.heads, 1, {qkv}});
    ps.push_back({"qrot", es3_program(es3_wrap(att_qrot(c))), c.dim / 2, 1, {qkv, rope, qnorm}});
    ps.push_back({"stats", es3_program(es3_wrap(att_stats(c))), c.heads, 1, {scores}});

    printf("\n%-9s %9s %9s %10s %10s\n", "pass", "grid", "ms/draw", "QPU ms/d", "GPU %");
    for (size_t i = 0; i < ps.size(); ++i) {
        if (!ps[i].prog) { printf("%-9s SHADER FAILED\n", ps[i].name); continue; }
        MbTarget out = mb_target(ps[i].w, ps[i].h);
        glUseProgram(ps[i].prog);
        glUniform1f(glGetUniformLocation(ps[i].prog, "pos"), 100.0f);
        glUniform1f(glGetUniformLocation(ps[i].prog, "use_gmax"), 0.0f);
        for (size_t k = 0; k < ps[i].tex.size(); ++k) {
            glActiveTexture(GL_TEXTURE0 + (GLenum)k);
            glBindTexture(GL_TEXTURE_2D, ps[i].tex[k]);
        }
        // Sampler names: R for qkv, S for scores, the rope table and QN/QS
        // for qrot -- the engine's own bindings.
        const char* names[] = {"R", "RT", "QN", "QS", "S"};
        for (int k = 0; k < 5; ++k) {
            const GLint loc = glGetUniformLocation(ps[i].prog, names[k]);
            if (loc >= 0) glUniform1i(loc, k < 2 ? k : (k == 4 ? 0 : k));
        }
        const bool counters = perfcnt_enabled();
        PerfMon pm;
        if (counters && !pm.missing()) {
            pm.pick({"clk-cycles-fragment-shading", "executing-valid-instr"});
            pm.begin();
        }
        const double ms = mb_time(ps[i].prog, ps[i].tex, out, ps[i].w, ps[i].h, iters, 3);
        double gpu = 0;
        if (counters && pm.picked_count()) {
            PerfMon::Sample s = pm.end();
            for (size_t k = 0; k < s.value.size(); ++k)
                if (pm.picked_name(k).find("fragment-shading") != string::npos)
                    gpu = (double)s.value[k] / (pm.qpus() * PERFCNT_CLOCK_MHZ * 1000.0) / iters;
        }
        printf("%-9s %4dx%-4d %9.3f %10.3f %9.0f\n", ps[i].name, ps[i].w, ps[i].h, ms, gpu,
               ms > 0 ? 100.0 * gpu / ms : 0.0);
        glDeleteFramebuffers(1, &out.fbo);
        glDeleteTextures(1, &out.tex);
    }
    printf("\nQPU ms/d is the shading the counter sees; the rest is submit and round trip,\n");
    printf("which is what fusing a per-position draw would recover.\n");
    return 0;
}
