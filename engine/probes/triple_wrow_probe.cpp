// Can a three-row logits fragment carry a per-row scale plane?
//
// LOGITS_R3's third lane needs three scales for its rows 3t, 3t+1, 3t+2, and
// the row-scale plane packs two rows a texel (.rg = row 2t, .ba = row 2t+1).
// A triple fragment therefore straddles two texels of that plane, so it has to
// ask one sampler for two different texels -- and probes/wrow_probe measured
// exactly that shape returning undefined data on VC4 once the texture is tall
// (88 of 896 rows on the qkv shape, 40 of 259 on void.1's logits tile), which
// is why wrow_scale() packs a pair and why kg_supported refuses wrow for
// Q8TripleLogits today.
//
// This probe decides whether that refusal is still correct for the shape the
// head would actually ask for.  It does not argue from wrow_probe's older
// shapes: it drives the *triple* geometry at the *head's* plane size (4 wide,
// (rows+1)/2 tall -- 768 rows gives a 4x384 plane for LFM2.5's and BitCPM's
// 1536-row tiles), and it separates the two questions that matter:
//
//   one     one fetch of the texel holding row 3t.  The baseline: if this is
//           wrong, nothing below means anything.
//   two/one the two texels a triple fragment straddles, from ONE sampler --
//           the shape a wrow arm of the family would need.
//   two/two the same two texels through TWO samplers bound to the same
//           texture.  If this passes where two/one fails, the fault is the
//           repeated sampler and a two-sampler plane would be a way out; if
//           both pass, wrow_probe's constraint does not reach this shape at
//           all.  If both fail, the fault is the fetch count and no sampler
//           arrangement helps.
//   wsr     the engine's own wsr() spelling, three calls on one sampler, which
//           is what the emitter would actually have to write.
//
// Every arm is byte exact.  A fragment fetches both texels in one invocation --
// the fetch pattern under test is identical in every draw -- and a `sel` uniform
// chooses which of them is copied into the target, so two draws make both
// texels observable as raw bytes with no decode and no rounding in the way.
//
// build: make -C engine probes/triple_wrow_probe
//        make -C engine probes/triple_wrow_probe_pi CROSS_SYSROOT=<sysroot>
// run:   ./triple_wrow_probe [rows] [plane_width]
#include "shaders/shaders.h"
#include "core/xformat.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES2/gl2.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using std::string;
using std::vector;

// shaders_q4.cpp asks the GPU whether its vertex shader can do integer ops;
// this probe never builds a q4 kernel, so the answer is simply "no".
bool gpu_q4_shift() { return false; }

#ifndef EGL_PLATFORM_SURFACELESS_MESA
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#endif
// The second parameter is the native display, a void* the extension takes and
// this probe passes null for; the EGLint* spelling is a signature mismatch
// that segfaults on the first call.
typedef EGLDisplay (*PFNGPD)(EGLenum, void*, const EGLint*);
static PFNGPD p_get_platform_display = nullptr;

static int failures = 0;

static GLuint comp(GLenum t, const string& s) {
    GLuint h = glCreateShader(t);
    const char* p = s.c_str();
    glShaderSource(h, 1, &p, nullptr);
    glCompileShader(h);
    GLint ok = 0;
    glGetShaderiv(h, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[4096];
        glGetShaderInfoLog(h, sizeof(log), nullptr, log);
        printf("    compile error: %s\n", log);
    }
    return h;
}

static GLuint prog(const string& fs) {
    static const char* VS = "attribute vec2 p;void main(){gl_Position=vec4(p,0.,1.);}";
    GLuint p = glCreateProgram();
    glAttachShader(p, comp(GL_VERTEX_SHADER, VS));
    glAttachShader(p, comp(GL_FRAGMENT_SHADER, fs));
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[4096];
        glGetProgramInfoLog(p, sizeof(log), nullptr, log);
        printf("    link error: %s\n", log);
        return 0;
    }
    return p;
}

static GLuint tex(int w, int h, const vector<uint8_t>& px) {
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
    return t;
}

static void tri(GLuint p) {
    static GLuint vbo = 0;
    if (!vbo) {
        glGenBuffers(1, &vbo);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        float v[] = {-1, -1, 3, -1, -1, 3};
        glBufferData(GL_ARRAY_BUFFER, sizeof(v), v, GL_STATIC_DRAW);
    } else {
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
    }
    GLint loc = glGetAttribLocation(p, "p");
    glEnableVertexAttribArray((GLuint)loc);
    glVertexAttribPointer((GLuint)loc, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

// ---- the plane, exactly as GPU::upload() builds it --------------------------
// One 16-bit value a row, two rows a texel (.rg = row 2t, .ba = row 2t+1), and
// `width` texels wide so the texture is never the 1-texel-wide shape the board
// had never been asked for.  The two unused channels of each texel carry a
// marker no decode reads, so a fetch that returns a whole wrong texel is
// identifiable even when the two rows' codes happen to agree.
static vector<uint8_t> plane_bytes(int rows, int width) {
    const int np = (rows + 1) / 2;
    vector<uint8_t> px((size_t)np * width * 4, 0);
    for (int r = 0; r < rows; ++r) {
        const long q = 4096 + (long)((r * 97) % 60000);   // distinct per row
        uint8_t* o = &px[((size_t)(r / 2) * width) * 4];
        if ((r & 1) == 0) { o[0] = (uint8_t)(q >> 8); o[1] = (uint8_t)q; }
        else              { o[2] = (uint8_t)(q >> 8); o[3] = (uint8_t)q; }
    }
    return px;
}

static const uint8_t* texel_bytes(const vector<uint8_t>& px, int width, int t) {
    return &px[((size_t)t * width) * 4];
}

// ---- the arms ----------------------------------------------------------------
// The shader fetches the texel(s) under test and copies the one `sel` names
// straight into the target, so the comparison is byte exact.  Row 3t sits in
// texel 3t/2 and row 3t+2 in texel (3t+2)/2; those are the two texels a triple
// fragment straddles, and they differ whenever 3t is even.
static string arm_text(int rows, int width, int ntex, bool two_sampler) {
    const int np = (rows + 1) / 2;
    string fs = "precision highp float;uniform sampler2D WS;uniform float sel;";
    if (two_sampler) fs += "uniform sampler2D WS2;";
    fs += "const float NP=" + std::to_string(np) + ".0;"
          "const float U=" + std::to_string(0.5 / width) + ";"
          "void main(){int t=int(gl_FragCoord.x);int r0=3*t;int r2=r0+2;";
    if (ntex == 1) {
        fs += "vec4 a=texture2D(WS,vec2(U,(float(r0/2)+0.5)/NP));"
              "gl_FragColor=a;}";
    } else {
        // Both fetches happen on every invocation, whatever `sel` says: the
        // shape under test is "this fragment asks one sampler twice", not
        // "this fragment asks once and a later one asks again".
        const char* second = two_sampler ? "WS2" : "WS";
        fs += string("vec4 a=texture2D(WS,vec2(U,(float(r0/2)+0.5)/NP));") +
              "vec4 b=texture2D(" + second + ",vec2(U,(float(r2/2)+0.5)/NP));"
              "gl_FragColor=(sel<0.5?a:b);}";
    }
    return fs;
}

// The engine's own wsr() spelling, which is what a wrow arm would have to emit:
// three calls on one sampler.  wsr() returns a float, so this arm writes the
// decoded value and the comparison is numeric -- one q16 code's worth of
// precision per channel is plenty to tell rows apart, and the plane's codes are
// all distinct.
static string arm_wsr_text(int rows, int width) {
    (void)width;
    const string NP = std::to_string((rows + 1) / 2);
    // Transcribed from wrow_scale() (shaders_common.cpp) rather than included:
    // shaders_internal.h is scoped inside engine/src/shaders/ by rule, and a
    // probe must not reach into it.
    return string("precision highp float;uniform sampler2D WS;uniform float sel;") +
           "vec4 wsrp(int r){return texture2D(WS,vec2(0.125,(float(r/2)+0.5)/float(" + NP + ")));}"
           "float wsr(int r){vec4 c=wsrp(r);"
           "return (mod(float(r),2.0)<0.5?c.r*65280.0+c.g*255.0:c.b*65280.0+c.a*255.0)"
           "*(1.0/65536.0);}"
           "void main(){int t=int(gl_FragCoord.x);int r0=3*t;int r2=r0+2;"
           "float s0=wsr(r0),s1=wsr(r0+1),s2=wsr(r2);"
           "gl_FragColor=vec4(sel<0.5?s0:sel<1.5?s1:s2,0.0,0.0,1.0);}";
}

struct Arm {
    const char* name;
    int ntex;        // texels fetched per fragment
    bool two_sampler;
    bool numeric;    // writes a decoded value, not raw bytes
};

// One draw of the arm with `sel` set, read back as raw bytes.
static bool draw_sel(GLuint p, GLuint pl, GLuint ot, GLuint of, int frags,
                     float sel, bool two_sampler, vector<uint8_t>& got) {
    glBindFramebuffer(GL_FRAMEBUFFER, of);
    glViewport(0, 0, frags, 1);
    glUseProgram(p);
    GLint l0 = glGetUniformLocation(p, "WS");
    if (l0 >= 0) glUniform1i(l0, 0);
    GLint ls = glGetUniformLocation(p, "sel");
    if (ls >= 0) glUniform1f(ls, sel);
    if (two_sampler) {
        GLint l1 = glGetUniformLocation(p, "WS2");
        if (l1 >= 0) glUniform1i(l1, 1);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, pl);
    }
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, pl);
    tri(p);
    glFinish();
    got.assign((size_t)frags * 4, 0);
    glReadPixels(0, 0, frags, 1, GL_RGBA, GL_UNSIGNED_BYTE, got.data());
    return true;
}

static void run(const Arm& arm, int rows, int width) {
    const vector<uint8_t> px = plane_bytes(rows, width);
    const int np = (rows + 1) / 2;
    GLuint pl = tex(width, np, px);

    const string fs = arm.numeric ? arm_wsr_text(rows, width)
                                  : arm_text(rows, width, arm.ntex, arm.two_sampler);
    GLuint p = prog(fs);
    if (!p) { printf("  %-24s LINK_FAIL\n", arm.name); ++failures; return; }

    const int frags = (rows + 2) / 3;
    GLuint ot = 0, of = 0;
    glGenTextures(1, &ot);
    glBindTexture(GL_TEXTURE_2D, ot);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, frags, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glGenFramebuffers(1, &of);
    glBindFramebuffer(GL_FRAMEBUFFER, of);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ot, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        printf("  %-24s FBO incomplete\n", arm.name);
        ++failures;
        return;
    }

    // Which selections to run, and what each fragment must have read.  A byte
    // arm has one selection per texel; the wsr arm one per row.
    struct Sel { float sel; const char* what; };
    vector<Sel> sels;
    if (arm.numeric) {
        sels = {{0.0f, "row 3t"}, {1.0f, "row 3t+1"}, {2.0f, "row 3t+2"}};
    } else if (arm.ntex == 1) {
        sels = {{0.0f, "texel of 3t"}};
    } else {
        sels = {{0.0f, "texel of 3t"}, {1.0f, "texel of 3t+2"}};
    }

    int bad = 0, total = 0, first_frag = -1;
    string first_msg;
    for (const Sel& s : sels) {
        vector<uint8_t> got;
        draw_sel(p, pl, ot, of, frags, s.sel, arm.two_sampler, got);
        for (int t = 0; t < frags; ++t) {
            const int r0 = 3 * t, r2 = r0 + 2;
            if (r0 >= rows) break;
            if (arm.numeric) {
                const int r = s.sel < 0.5f ? r0 : (s.sel < 1.5f ? r0 + 1 : r2);
                if (r >= rows) continue;
                const long q = 4096 + (long)((r * 97) % 60000);
                // The decoded value goes out through an RGBA8 store, which
                // rounds to the nearest of 256 levels; a code whose scaled value
                // sits exactly on a .5 boundary (row 1195 is 233.5023) may round
                // either way, so the comparison is a one-level tolerance rather
                // than an exact byte.  A wrong-row fetch is far outside it: the
                // plane's codes are all distinct and no two rows are adjacent.
                const double want = (double)q / 65536.0 * 255.0;
                const int gotv = got[(size_t)t * 4];
                ++total;
                if (fabs((double)gotv - want) > 1.0) {
                    ++bad;
                    if (first_frag < 0) {
                        first_frag = t;
                        char b[256];
                        snprintf(b, sizeof b, "%s: frag %d row %d got %d want %.1f",
                                 s.what, t, r, gotv, want);
                        first_msg = b;
                    }
                }
            } else {
                const int texel = s.sel < 0.5f ? r0 / 2 : r2 / 2;
                if (s.sel >= 0.5f && r2 >= rows) continue;   // padded phantom
                if (texel >= np) continue;
                const uint8_t* want = texel_bytes(px, width, texel);
                ++total;
                if (memcmp(&got[(size_t)t * 4], want, 4) != 0) {
                    ++bad;
                    if (first_frag < 0) {
                        first_frag = t;
                        char b[256];
                        snprintf(b, sizeof b,
                                 "%s: frag %d texel %d got %d,%d,%d,%d want %d,%d,%d,%d",
                                 s.what, t, texel,
                                 got[(size_t)t * 4], got[(size_t)t * 4 + 1],
                                 got[(size_t)t * 4 + 2], got[(size_t)t * 4 + 3],
                                 want[0], want[1], want[2], want[3]);
                        first_msg = b;
                    }
                }
            }
        }
    }
    printf("  %-24s %s  bad=%d/%d", arm.name, bad ? "FAIL" : "PASS", bad, total);
    if (first_frag >= 0) printf("  %s", first_msg.c_str());
    printf("\n");
    if (bad) ++failures;
    glDeleteProgram(p);
    glDeleteTextures(1, &pl);
    glDeleteTextures(1, &ot);
    glDeleteFramebuffers(1, &of);
}

int main(int argc, char** argv) {
    // Default: the head's own geometry.  1536 rows is LFM2.5's and BitCPM's
    // tile, and its plane is 4 x 768 texels -- taller than either shape
    // wrow_probe measured as failing (4x448 on the qkv shape, 4x130 on void.1).
    const int rows = argc > 1 ? atoi(argv[1]) : 1536;
    const int width = argc > 2 ? atoi(argv[2]) : 4;
    setvbuf(stdout, nullptr, _IONBF, 0);

    p_get_platform_display = (PFNGPD)eglGetProcAddress("eglGetPlatformDisplayEXT");
    EGLDisplay d = EGL_NO_DISPLAY;
    if (p_get_platform_display)
        d = p_get_platform_display(EGL_PLATFORM_SURFACELESS_MESA, nullptr, nullptr);
    if (d == EGL_NO_DISPLAY) d = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (d == EGL_NO_DISPLAY) { printf("no EGL display\n"); return 1; }
    EGLint maj = 0, min = 0;
    if (!eglInitialize(d, &maj, &min)) { printf("eglInitialize failed\n"); return 1; }
    eglBindAPI(EGL_OPENGL_ES_API);
    const EGLint ca[] = {EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8,
                         EGL_ALPHA_SIZE, 8, EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
                         EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT, EGL_NONE};
    EGLConfig cfg;
    EGLint n = 0;
    if (!eglChooseConfig(d, ca, &cfg, 1, &n) || n < 1) { printf("eglChooseConfig n=%d\n", n); return 1; }
    const EGLint xa[] = {EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE};
    EGLContext ctx = eglCreateContext(d, cfg, EGL_NO_CONTEXT, xa);
    if (!ctx || !eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) {
        printf("context failed\n");
        return 1;
    }
    printf("triple_wrow_probe: can a three-row fragment carry a row-scale plane?\n");
    printf("renderer %s\n", (const char*)glGetString(GL_RENDERER));
    printf("version  %s\n", (const char*)glGetString(GL_VERSION));
    printf("rows %d, plane %d x %d texels, %d fragments\n\n",
           rows, width, (rows + 1) / 2, (rows + 2) / 3);

    const Arm arms[] = {
        {"one fetch (baseline)", 1, false, false},
        {"two texels, one sampler", 2, false, false},
        {"two texels, two samplers", 2, true, false},
        {"engine wsr x3", 3, false, true},
    };
    for (const Arm& a : arms) run(a, rows, width);

    printf("\n%s (%d failing)\n", failures ? "FAIL" : "ALL PASS", failures);
    printf("two/one FAIL with two/two PASS names the repeated sampler as the fault,\n"
           "and a two-sampler row-scale plane would then be a way out.\n"
           "Both PASS means wrow_probe's constraint does not reach this shape.\n"
           "Both FAIL means the fetch count is the fault and no sampler split helps.\n");
    return failures ? 1 : 0;
}
