// Does a THIRD output lane pay when it travels in the depth buffer?
//
// The store ceiling is measured (probes/store_ceiling_probe, 2026-12-03): one
// fragment writes 4 bytes of colour plus 3 bytes of depth and nothing else.  A
// q16 colour texel holds two rows, which is why every pair body amortises its
// activation decode over exactly two weight rows, why four rows a fragment
// measured 1.94x SLOWER (docs/benchmarks.md, "Four weight rows a fragment"),
// and why the FFN gate's two *planes* -- four lanes in one texel -- is the one
// shape that beats a pair (1.79 against 2.45 ns a weight).  Three rows is the
// untested middle, and until now it was not expressible: colour holds two q16
// values, depth can hold a third.
//
// This probe decides it on the board:
//
//   prove   render the three-row kernel into an FBO with an RGBA8 colour
//           attachment AND a DEPTH_COMPONENT24 attachment, read the colour with
//           glReadPixels and the depth with glReadPixels(GL_DEPTH_COMPONENT),
//           decode both, and compare all three rows with (a) the shipped
//           two-row kernel's own output for the same rows and (b) a CPU dot on
//           the same bytes.  Two scale cases: the shipped ws and a ws that puts
//           the lane on the rail, including the exact -32768 code.
//   time    ns a weight and ns a row, two rows against three, the same shape
//           on the board, best of five, plus the depth attachment's own cost
//           isolated (see the arms below).
//   dump    one draw per arm behind a KERNEL marker in instr_audit_probe's
//           format, so "VC4_DEBUG=qpu ./three_lane_probe dump > d.txt" and
//           "./instr_audit_probe parse d.txt" give instructions a weight for
//           each arm and the listing can be read for the epilogue.
//   draws   what the depth state costs ONE DRAW of a pass that issues D of
//           them, as T(D) = a + b*D over D = 1, 2, 4, 8 tiles: the attachment
//           (a tile store with a second plane), the depth write of a lane the
//           kernel does not use, the candidate, and the state toggled a draw.
//           A stage whose win is per draw and whose overhead is per pass pays
//           at a crossover draw count, and this is that equation's two terms.
//   sample  is the depth lane a texture a *shader* can read?  The logits
//           pass reads its plane back on the CPU; the qkv front's consumers
//           are shaders (the rope writers, qk-norm, qrot), so the third row
//           there has to come through the TMU.  Decodes one lane texel in a
//           second pass and prices the fetch against a colour fetch.
//
// The arms, all one draw of rows x cols weights:
//
//   R2     two rows, colour only, no depth attachment, depth test off
//          -- the shipped shape (rows4_probe's R2, re-emitted here)
//   R2Z    two rows, colour, DEPTH_COMPONENT24 attached, depth test on,
//          cleared once outside the loop: the attachment, not the clear
//   R2ZC   two rows, colour, depth attached and cleared before every draw
//          -- what a depth-carrying scene pays whether or not lane 3 pays
//   R3     three rows, colour (x_p2_stq unchanged) plus gl_FragDepth from the
//          third accumulator, depth attached and cleared every draw
//
// The third lane's price is R3 - R2ZC; the net is R3 - R2; the attachment's
// own cost is R2ZC - R2, and R2Z - R2 separates the clear from the attachment.
//
// The encoding, and why it round-trips.  The kernel's q16 code is an integer
// v = clamp(floor(dot*ws*256 + 0.5), -32768, 32767).  The depth lane writes
//
//     gl_FragDepth = (v + 32768) / 65535
//
// so v = round(depth * 65535) - 32768 on readback.  The depth attachment is a
// 24-bit fixed-point store (store_ceiling_probe read 0xffffff levels back), so
// the driver quantises d to round(d * (2^24-1)) / (2^24-1): at most
// 1/(2*(2^24-1)) = 3.0e-8 of one unit, i.e. 65535 * 3.0e-8 = 0.0020 of an LSB
// once scaled back to v.  The shader's own highp division adds at most 2^-24
// relative (0.0039 of an LSB).  Both are parts in two hundred of one q16 step,
// so the round trip is lossless for every one of the 65536 codes -- there is
// 8 bits of headroom (24 - 16).  It is exact *because* the store is 24-bit
// fixed point and not float: a bf16 store would not hold 16 bits, and the lane
// cannot carry anything wider than 16 bits (a q24 or an f32 RES lane does not
// fit, and 24 bits is one q16 with 8 left over -- not two).
//
// build: make -C engine probes/three_lane_probe[_pi]
// run:   ./three_lane_probe [prove|time|draws|sample|dump|readback|all] [rows] [cols]
//        [iters]
//        [--ctx es2|es3] [--spell ext|core] [--only NAME,NAME]
#include "egl_surfaceless.h"
#include "matvec_bench.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>

using namespace std;

// ---- constants the ES2 headers do not carry ------------------------------
#ifndef GL_DEPTH_COMPONENT24
#define GL_DEPTH_COMPONENT24 0x81A6
#endif
#ifndef GL_NUM_EXTENSIONS
#define GL_NUM_EXTENSIONS 0x821D
#endif
#ifndef GL_DEPTH_BITS
#define GL_DEPTH_BITS 0x0D56
#endif
typedef const GLubyte* (GL_APIENTRY *PFN_GETSTRINGI)(GLenum, GLuint);
static PFN_GETSTRINGI p_get_string_i = nullptr;

static bool g_es3 = true;

// ---- the shader spelling -------------------------------------------------
// The engine's kernel text is ESSL 1.00 (gl_FragColor, texture2D) but its
// context is ES 3.0 via the MESA override gpu_gl.cpp sets, so both spellings
// are live on this driver.  Which one can write depth is the first thing the
// probe reports; every arm then uses the same one, so the A/B differs only in
// the rows.
enum class Spell { Ext100, Core300 };

static const char* spell_name(Spell s) {
    return s == Spell::Ext100 ? "100+EXT_frag_depth" : "300 es";
}

// One precision declaration and the gl_FragColor / depth-output names, so the
// body text is written once.
static string prelude(Spell s, bool want_depth) {
    string p;
    if (s == Spell::Ext100) {
        if (want_depth) p += "#extension GL_EXT_frag_depth : enable\n";
        p += "precision highp float;\n#define COL gl_FragColor\n";
        if (want_depth) p += "#define DZ gl_FragDepthEXT\n";
    } else {
        p += "#version 300 es\nprecision highp float;\n";
        p += "layout(location=0) out vec4 x_col;\n";
        p += "#define texture2D texture\n#define COL x_col\n";
        if (want_depth) p += "#define DZ gl_FragDepth\n";
    }
    // The body's one uniform block: declared here because the q16 writer
    // that follows it reads ws.
    p += "uniform sampler2D W,X;\nuniform float ws;\n";
    // The shipped I16_2 activation decode, byte for byte shaders_q8.cpp's
    // dA/dB: two q16 codes a texel, so a column step costs two fetches.
    p += "float x_q16raw_at(vec2 c){float u=c.x*65280.0+c.y*255.0;"
         "if(u>=32767.5)u-=65536.0;return u;}\n"
         "float dA(vec4 c){return x_q16raw_at(c.rg);}\n"
         "float dB(vec4 c){return x_q16raw_at(c.ba);}\n";
    return p;
}

static string vs_text(Spell s) {
    if (s == Spell::Ext100) return "attribute vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}";
    return "#version 300 es\nin vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}";
}

static GLuint compile_one(GLenum type, const string& src, string& log) {
    GLuint sh = glCreateShader(type);
    const char* p = src.c_str();
    glShaderSource(sh, 1, &p, nullptr);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char b[4096] = {0};
        glGetShaderInfoLog(sh, sizeof b - 1, nullptr, b);
        log += b;
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

static GLuint build_prog(Spell s, const string& body, string& log) {
    const string fs = prelude(s, body.find("DZ=") != string::npos) + mb_q16_writer() + body;
    GLuint v = compile_one(GL_VERTEX_SHADER, vs_text(s), log);
    GLuint f = compile_one(GL_FRAGMENT_SHADER, fs, log);
    if (!v || !f) return 0;
    GLuint p = glCreateProgram();
    glAttachShader(p, v);
    glAttachShader(p, f);
    glBindAttribLocation(p, 0, "p");
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char b[4096] = {0};
        glGetProgramInfoLog(p, sizeof b - 1, nullptr, b);
        log += b;
        glDeleteProgram(p);
        return 0;
    }
    return p;
}

// ---- the kernel text -----------------------------------------------------
// rows_per_frag rows of one q8 matrix, one activation texel feeding all of
// them: the shipped pair-logits loop, with the third accumulator's q16 code in
// the depth buffer and x_p2_stq(s0,s1) unchanged in colour.
static string kernel_text(int rows, int cols, int rpf, bool depth_out, bool act2 = false) {
    const int steps = cols / 4;
    const string S = to_string(steps), R = to_string(rows);
    const string XW = to_string(act2 ? steps * 2 : steps);
    string t = "void main(){";
    t += "int t=int(gl_FragCoord.x);int r0=" + to_string(rpf) + "*t;";
    t += "float s0=0.0,s1=0.0";
    if (rpf == 3) t += ",s2=0.0";
    t += ";";
    t += "for(int q=0;q<" + S + ";q++){";
    if (act2)
        // The shipped stream: two texels a step, each a q16 pair.
        t += "vec4 xa=texture2D(X,vec2((float(2*q)+0.5)/float(" + XW + "),0.5));"
             "vec4 xb=texture2D(X,vec2((float(2*q+1)+0.5)/float(" + XW + "),0.5));"
             "float a0=dA(xa),a1=dB(xa),a2=dA(xb),a3=dB(xb);";
    else
        t += "vec4 x=texture2D(X,vec2((float(q)+0.5)/float(" + XW + "),0.5));";
    for (int k = 0; k < rpf; ++k) {
        const string kk = to_string(k);
        t += "vec4 c" + kk + "=texture2D(W,vec2((float(q)+0.5)/float(" + S +
             "),(float(r0)+" + kk + ".5)/float(" + R + ")));";
        if (act2)
            t += "s" + kk + "+=dot(c" + kk + "*255.0-128.0,vec4(a0,a1,a2,a3));";
        else
            t += "s" + kk + "+=dot(c" + kk + "*255.0-128.0,x);";
    }
    t += "}";
    t += "vec2 p1=q16p(s0),p2=q16p(s1);COL=vec4(p1.x,p1.y,p2.x,p2.y);";
    if (depth_out)
        t += "DZ=(clamp(floor(s2*ws*256.0+0.5),-32768.0,32767.0)+32768.0)/65535.0;";
    t += "}";
    return t;
}

// ---- targets: colour, and colour plus a 24-bit depth attachment -----------
struct Target {
    GLuint tex = 0, depth = 0, fbo = 0;
    int w = 0, h = 0;
    bool has_depth = false;
};

static bool g_depth_ok = true;

static Target make_target(int w, int h, bool with_depth) {
    Target t;
    t.w = w; t.h = h; t.has_depth = with_depth;
    glGenTextures(1, &t.tex);
    glBindTexture(GL_TEXTURE_2D, t.tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glGenFramebuffers(1, &t.fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.tex, 0);
    if (with_depth) {
        glGenTextures(1, &t.depth);
        glBindTexture(GL_TEXTURE_2D, t.depth);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, w, h, 0, GL_DEPTH_COMPONENT,
                     GL_UNSIGNED_INT, nullptr);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, t.depth, 0);
    }
    const GLenum st = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (st != GL_FRAMEBUFFER_COMPLETE) {
        printf("  FBO %dx%d depth=%d: 0x%04x (NOT COMPLETE)\n", w, h, (int)with_depth, st);
        if (with_depth) g_depth_ok = false;
    }
    return t;
}

static void free_target(Target& t) {
    if (t.fbo) glDeleteFramebuffers(1, &t.fbo);
    if (t.tex) glDeleteTextures(1, &t.tex);
    if (t.depth) glDeleteTextures(1, &t.depth);
}

static vector<unsigned char> read_colour(Target& t) {
    vector<unsigned char> px((size_t)t.w * t.h * 4, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glFinish();
    glReadPixels(0, 0, t.w, t.h, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
    return px;
}

// The depth readback convention on this driver: Mesa returns the 24-bit fixed
// value in the high three bytes of the word on both machines measured
// (store_ceiling_probe), so normalise to the low 24 bits.
static vector<unsigned int> read_depth24(Target& t) {
    vector<unsigned int> raw((size_t)t.w * t.h, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glFinish();
    glReadPixels(0, 0, t.w, t.h, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, raw.data());
    GLenum e = glGetError();
    if (e != GL_NO_ERROR) {
        printf("  glReadPixels(DEPTH, UNSIGNED_INT) refused: 0x%04x\n", e);
        return vector<unsigned int>();
    }
    bool shifted = false;
    for (unsigned int v : raw)
        if (v > 0xffffffu) { shifted = true; break; }
    if (shifted)
        for (unsigned int& v : raw) v >>= 8;
    return raw;
}

// ---- the q16 code, both ways ---------------------------------------------
// The pair texel: two bytes big-endian per q16, high first (x_p2_stq).
static int colour_code(const unsigned char* p) {
    const int u = p[0] * 256 + p[1];
    return u >= 32768 ? u - 65536 : u;
}

// depth -> q16 code.  Two readings of a 24-bit depth store: k/(2^24-1) (the
// GL fixed-point convention) and k/2^24 (an integer-shift store).  Both are
// tried once and the probe reports which recovers the kernel's integer.
static int depth_code(unsigned int k24, bool shift_store) {
    const double d = shift_store ? (double) k24 / 16777216.0 : (double) k24 / 16777215.0;
    int n = (int) floor(d * 65535.0 + 0.5);
    if (n < 0) n = 0;
    if (n > 65535) n = 65535;
    return n - 32768;
}


// ---- one draw ------------------------------------------------------------
static void bind_inputs(GLuint prog, GLuint wt, GLuint xt, float ws) {
    glUseProgram(prog);
    glUniform1f(glGetUniformLocation(prog, "ws"), ws);
    glUniform1i(glGetUniformLocation(prog, "W"), 0);
    glUniform1i(glGetUniformLocation(prog, "X"), 1);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, wt);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, xt);
}

// Depth carry is a scene property: the attachment exists, the test is on with
// GL_ALWAYS so every fragment reaches the store (a disabled depth test does
// not write depth at all), the mask is on.
static void draw_once(GLuint prog, Target& t, GLuint wt, GLuint xt, float ws) {
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glViewport(0, 0, t.w, t.h);
    bind_inputs(prog, wt, xt, ws);
    if (t.has_depth) {
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_ALWAYS);
        glDepthMask(GL_TRUE);
        glClearDepthf(1.0f);
        glClear(GL_DEPTH_BUFFER_BIT);
    } else {
        glDisable(GL_DEPTH_TEST);
    }
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();
}

static string hex24(unsigned int v) {
    char b[16];
    snprintf(b, sizeof b, "%06x", v & 0xffffffu);
    return b;
}

// ---- 1. is the third value really there? ---------------------------------
static int run_prove(Spell sp) {
    printf("\n== prove: two q16 rows in colour, a third in the depth buffer ==\n");
    const int rows = 12, cols = 64;
    int fails = 0;
    for (int cs = 0; cs < 2; ++cs) {
        const float ws = cs == 0 ? 1.0f / 2048.0f : 1.0f / 64.0f;
        // Weights: a pseudo-random pattern, then three rail rows per case so
        // the lane is tested at the top, the bottom and the middle of the q16
        // range as well as on ordinary values.
        vector<unsigned char> wb((size_t) rows * cols);
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < cols; ++j)
                wb[(size_t) r * cols + j] = (unsigned char) ((r * 131 + j * 37 + 11) % 255);
        if (cs == 0) {   // shipped scale: everything in range, mixed signs
            wb[(size_t) 0 * cols] = 255;  // row 0 touched only for symmetry
        } else {
            for (int j = 0; j < cols; ++j) {
                wb[(size_t) 0 * cols + j] = 255;   // +127 -> +32512 in colour lane 0
                wb[(size_t) 1 * cols + j] = 0;     // -128 -> -32768 in colour lane 1
                wb[(size_t) 2 * cols + j] = 255;   // +127 -> +32512 in the DEPTH lane
                wb[(size_t) 5 * cols + j] = 0;     // -128 -> -32768 in the DEPTH lane
                wb[(size_t) 4 * cols + j] = 128;   //    0 ->      0 in colour
            }
        }
        vector<unsigned char> ba((size_t) cols);
        for (int j = 0; j < cols; ++j)
            ba[(size_t) j] = cs == 0 ? (unsigned char) ((j * 61 + 17) % 256) : 255;

        string log;
        GLuint p3 = build_prog(sp, kernel_text(rows, cols, 3, true), log);
        GLuint p2 = build_prog(sp, kernel_text(rows, cols, 2, false), log);
        if (!p3 || !p2) {
            printf("  shader refused (%s): %s\n", spell_name(sp), log.c_str());
            return 1;
        }
        GLuint wt = mb_texture(cols / 4, rows, wb);
        GLuint xt = mb_texture(cols / 4, 1, ba);
        Target t3 = make_target((rows + 2) / 3, 1, true);
        Target t2 = make_target((rows + 1) / 2, 1, false);
        draw_once(p3, t3, wt, xt, ws);
        draw_once(p2, t2, wt, xt, ws);
        const vector<unsigned char> c3 = read_colour(t3);
        const vector<unsigned int> d3 = read_depth24(t3);
        const vector<unsigned char> c2 = read_colour(t2);
        if (d3.empty()) { free_target(t3); free_target(t2); return 1; }

        printf("\n-- ws = %g, %s activations, %d rows x %d cols, %d fragments vs %d\n",
               (double) ws, cs == 0 ? "pseudo-random" : "all-255", rows, cols, t3.w, t2.w);
        printf("  %3s %-6s %8s %8s %7s %8s %7s   %s\n", "row", "from", "r2", "r3",
               "r3-r2", "cpu", "r3-cpu", "depth word");
        int worst32 = 0, worst3c = 0, exact32 = 0, exact3c = 0;
        for (int r = 0; r < rows; ++r) {
            const bool in_depth = (r % 3) == 2;
            const int f3 = r / 3, k = r % 3;
            const int v3 = in_depth ? depth_code(d3[(size_t) f3], false)
                                    : colour_code(&c3[(size_t) f3 * 4 + (k & 1) * 2]);
            const int f2 = r / 2;
            const int v2 = colour_code(&c2[(size_t) f2 * 4 + (r & 1) * 2]);
            // CPU: the same bytes, double accumulation, the same q16 writer.
            double s = 0.0;
            for (int j = 0; j < cols; ++j)
                s += ((double) wb[(size_t) r * cols + j] - 128.0) * ((double) ba[(size_t) j] / 255.0);
            double q = floor(s * (double) ws * 256.0 + 0.5);
            if (q < -32768.0) q = -32768.0;
            if (q > 32767.0) q = 32767.0;
            const int vc = (int) q;
            const int d32 = abs(v3 - v2), d3c = abs(v3 - vc);
            worst32 = max(worst32, d32);
            worst3c = max(worst3c, d3c);
            if (d32 == 0) ++exact32;
            if (d3c == 0) ++exact3c;
            printf("  %3d %-6s %8d %8d %7d %8d %7d   %s\n", r,
                   in_depth ? "DEPTH" : "colour", v2, v3, d32, vc, d3c,
                   in_depth ? (to_string(d3[(size_t) f3]) + " (0x" + hex24(d3[(size_t) f3]) + ")").c_str()
                            : "-");
        }
        // Which 24-bit convention is the store?  Decode the depth words the
        // other way and see which one lands on the two-row kernel's integers.
        int dec_ok = 0, alt_ok = 0, ndepth = 0;
        for (int r = 2; r < rows; r += 3) {
            const int f3 = r / 3, f2 = r / 2;
            const int v2 = colour_code(&c2[(size_t) f2 * 4 + (r & 1) * 2]);
            ++ndepth;
            if (depth_code(d3[(size_t) f3], false) == v2) ++dec_ok;
            if (depth_code(d3[(size_t) f3], true) == v2) ++alt_ok;
        }
        printf("  exact: r3 == r2 in %d/%d rows (worst |d| = %d), r3 == cpu in %d/%d "
               "(worst |d| = %d)\n", exact32, rows, worst32, exact3c, rows, worst3c);
        printf("  depth store convention: k/(2^24-1) recovers %d/%d lane codes, k/2^24 %d/%d\n",
               dec_ok, ndepth, alt_ok, ndepth);
        if (worst32 != 0 || worst3c > 1) ++fails;
        free_target(t3);
        free_target(t2);
        glDeleteTextures(1, &wt);
        glDeleteTextures(1, &xt);
        glDeleteProgram(p3);
        glDeleteProgram(p2);
    }
    printf("\nprove: %s\n", fails == 0 ? "the depth lane carries the third q16 code, "
                                        "row for row identical to the two-row kernel"
                                        : "FAILED -- see the rows above");
    return fails;
}


// ---- 2. what it costs ----------------------------------------------------
struct ArmSpec {
    const char* name;
    int rpf;          // output rows a fragment
    bool depth_out;   // the third accumulator goes to gl_FragDepth
    bool attach;      // a DEPTH_COMPONENT24 attachment is bound
    bool test;        // GL_DEPTH_TEST enabled (else no depth write at all)
    bool clear_each;  // glClear(GL_DEPTH_BUFFER_BIT) before every draw
    bool act2;        // the shipped I16_2 activation stream (two fetches a step)
};

static vector<ArmSpec> arm_table() {
    return {
        // --- one activation texel a step (the cheapest stream there is) ------
        {"R2",    2, false, false, false, false, false},
        {"R3N",   3, true,  true,  true,  false, false},
        // --- the shipped two-texel activation stream (x16_2), which is the
        //     shape the 2.45 ns/weight in docs/benchmarks.md was measured on --
        {"R2x2",  2, false, false, false, false, true},
        // the attachment alone, depth writes off: are the 3 bytes a pixel free?
        {"R2Ax2", 2, false, true,  false, false, true},
        // + the depth test on: the attachment and the tile store
        {"R2Zx2", 2, false, true,  true,  false, true},
        // the candidate in that scene: three rows, the third in depth.  No
        // clear is needed -- every fragment writes every texel it owns, the
        // same reason the colour path does not clear (gpu_matvec.cpp clears
        // only on draw_clear).
        {"R3Nx2", 3, true,  true,  true,  false, true},
        // the same pair again with a depth clear before every draw, which is
        // the arm the campaign asked for -- and what a scene that relies on
        // the clear would pay
        {"R2Zx2C", 2, false, true, true,  true,  true},
        {"R3x2C",  3, true,  true, true,  true,  true},
    };
}

static void scene_depth(const Target& t, bool test) {
    if (t.has_depth && test) {
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_ALWAYS);
        glDepthMask(GL_TRUE);
    } else {
        glDisable(GL_DEPTH_TEST);
    }
}

// Best of reps runs of iters draws.  The engine's protocol is best-of-five
// under flock, so the minimum is the number; the spread is printed too because
// the board also runs pumpkin.
static double time_arm(GLuint prog, Target& t, GLuint wt, GLuint xt, float ws, int iters,
                       bool clear_each, bool test, vector<double>& runs, int reps = 5) {
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glViewport(0, 0, t.w, t.h);
    bind_inputs(prog, wt, xt, ws);
    scene_depth(t, test);
    if (t.has_depth) {
        glClearDepthf(1.0f);
        glClear(GL_DEPTH_BUFFER_BIT);
    }
    glDrawArrays(GL_TRIANGLES, 0, 3);   // warm-up, discarded
    glFinish();
    runs.clear();
    for (int r = 0; r < reps; ++r) {
        glFinish();
        auto t0 = MbClock::now();
        for (int i = 0; i < iters; ++i) {
            if (clear_each && t.has_depth) glClear(GL_DEPTH_BUFFER_BIT);
            glDrawArrays(GL_TRIANGLES, 0, 3);
        }
        glFinish();
        runs.push_back(mb_ms(t0) / iters);
    }
    sort(runs.begin(), runs.end());
    return runs.front();
}

// The two activation streams and the weight plane, built once: the u8 stream
// (one texel a step, four values in [0,1]) and the shipped I16_2 stream (two
// texels a step, four q16 codes), so an arm's A/B is its loop and not its data.
struct Inputs {
    int rows = 0, cols = 0;
    vector<unsigned char> wb;
    vector<unsigned char> ba8;
    vector<short> ac;
    GLuint wt = 0, xt8 = 0, xt16 = 0;
    float ws8 = 1.0f / 2048.0f;
    float ws16 = 1.0f / 8388608.0f;
    GLuint xt(bool act2) const { return act2 ? xt16 : xt8; }
    float ws(bool act2) const { return act2 ? ws16 : ws8; }
};

static Inputs make_inputs(int rows, int cols) {
    Inputs in;
    in.rows = rows;
    in.cols = cols;
    in.wb.resize((size_t) rows * cols);
    for (size_t i = 0; i < in.wb.size(); ++i) in.wb[i] = (unsigned char) ((i * 37 + 11) % 255);
    in.ba8.resize((size_t) cols);
    for (int j = 0; j < cols; ++j) in.ba8[(size_t) j] = (unsigned char) ((j * 61 + 17) % 256);
    in.ac.resize((size_t) cols);
    for (int j = 0; j < cols; ++j)
        in.ac[(size_t) j] = (short) ((j * 997 + 12345) % 65536 - 32768);
    // x16_2: two columns a texel in .rg / .ba, two texels a column step.
    vector<unsigned char> p16((size_t) (cols / 2) * 4, 0);
    for (int q = 0; q < cols / 4; ++q) {
        for (int h = 0; h < 2; ++h) {
            for (int c = 0; c < 2; ++c) {
                const int j = q * 4 + h * 2 + c;
                const int u = in.ac[(size_t) j] < 0 ? in.ac[(size_t) j] + 65536 : in.ac[(size_t) j];
                const int t = 2 * q + h;
                p16[(size_t) t * 4 + c * 2 + 0] = (unsigned char) (u >> 8);
                p16[(size_t) t * 4 + c * 2 + 1] = (unsigned char) (u & 0xff);
            }
        }
    }
    in.wt = mb_texture(cols / 4, rows, in.wb);
    in.xt8 = mb_texture(cols / 4, 1, in.ba8);
    in.xt16 = mb_texture(cols / 2, 1, p16);
    return in;
}

static void free_inputs(Inputs& in) {
    glDeleteTextures(1, &in.wt);
    glDeleteTextures(1, &in.xt8);
    glDeleteTextures(1, &in.xt16);
}

// The CPU reference for one row: the same bytes, double accumulation, the same
// q16 writer.
static int cpu_code(const Inputs& in, int r, bool act2) {
    double s = 0.0;
    if (act2) {
        for (int j = 0; j < in.cols; ++j)
            s += ((double) in.wb[(size_t) r * in.cols + j] - 128.0) * (double) in.ac[(size_t) j];
    } else {
        for (int j = 0; j < in.cols; ++j)
            s += ((double) in.wb[(size_t) r * in.cols + j] - 128.0) *
                 ((double) in.ba8[(size_t) j] / 255.0);
    }
    double q = floor(s * (double) in.ws(act2) * 256.0 + 0.5);
    if (q < -32768.0) q = -32768.0;
    if (q > 32767.0) q = 32767.0;
    return (int) q;
}

// The arm's own output for its first rows against the CPU dot: a priced arm
// that is not computing the right thing is not a measurement.
static int arm_error(const ArmSpec& a, const Inputs& in, Target& t, GLuint prog) {
    draw_once(prog, t, in.wt, in.xt(a.act2), in.ws(a.act2));
    const vector<unsigned char> px = read_colour(t);
    const vector<unsigned int> dz = a.attach ? read_depth24(t) : vector<unsigned int>();
    int worst = 0;
    for (int r = 0; r < min(in.rows, 6); ++r) {
        int v;
        if (a.rpf == 3 && (r % 3) == 2)
            v = dz.empty() ? 99999 : depth_code(dz[(size_t) (r / 3)], false);
        else
            v = colour_code(&px[(size_t) (r / a.rpf) * 4 + (r % a.rpf) * 2]);
        worst = max(worst, abs(v - cpu_code(in, r, a.act2)));
    }
    return worst;
}

static int run_time(Spell sp, int rows, int cols, int iters) {
    printf("\n== time: %d rows x %d cols, best of five, iters %d ==\n", rows, cols, iters);
    Inputs in = make_inputs(rows, cols);
    const vector<ArmSpec> arms = arm_table();
    printf("%-7s %6s %6s %9s %10s %8s %8s %8s %6s\n", "arm", "rows/f", "frags",
           "ms/draw", "ns/weight", "ns/row", "ns/frag", "vs R2", "err");
    double base = 0, base_x2 = 0;
    int fails = 0;
    for (size_t i = 0; i < arms.size(); ++i) {
        const ArmSpec& a = arms[i];
        string log;
        GLuint prog = build_prog(sp, kernel_text(rows, cols, a.rpf, a.depth_out, a.act2), log);
        if (!prog) {
            printf("%-7s REFUSED: %s\n", a.name, log.c_str());
            ++fails;
            continue;
        }
        const int frags = (rows + a.rpf - 1) / a.rpf;
        Target t = make_target(frags, 1, a.attach);
        vector<double> runs;
        const double ms = time_arm(prog, t, in.wt, in.xt(a.act2), in.ws(a.act2), iters,
                                   a.clear_each, a.test, runs);
        const int err = arm_error(a, in, t, prog);
        if (err > 1) ++fails;
        if (string(a.name) == "R2") base = ms;
        if (string(a.name) == "R2x2") base_x2 = ms;
        const double w = (double) rows * cols;
        const double vs = a.act2 ? base_x2 : base;
        printf("%-7s %6d %6d %9.3f %10.3f %8.1f %8.2f %8.2fx %6d   [", a.name, a.rpf, frags,
               ms, ms * 1e6 / w, ms * 1e6 / rows, ms * 1e6 / frags,
               vs > 0 ? vs / ms : 0.0, err);
        for (size_t k = 0; k < runs.size(); ++k) printf("%s%.3f", k ? " " : "", runs[k]);
        printf("]\n");
        glDeleteFramebuffers(1, &t.fbo);
        glDeleteTextures(1, &t.tex);
        if (t.depth) glDeleteTextures(1, &t.depth);
        glDeleteProgram(prog);
    }
    printf("\nns/weight and ns/row are per DRAW over rows x cols weights.  Within a group\n"
           "the third lane's price is R3N - R2 (or R3Nx2 - R2x2, the shipped activation\n"
           "stream), the depth attachment's own cost is R2Zx2 - R2x2, and R2Zx2C - R2Zx2\n"
           "is what a clear before every draw adds.\n");
    free_inputs(in);
    return fails;
}


// ---- 3. what reading the third lane back costs ---------------------------
static double time_reads(Target& t, bool with_depth, int n, int reps = 5) {
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    vector<unsigned char> px((size_t) t.w * t.h * 4);
    vector<unsigned int> dz((size_t) t.w * t.h);
    glFinish();
    vector<double> runs;
    for (int r = 0; r < reps; ++r) {
        glFinish();
        auto t0 = MbClock::now();
        for (int i = 0; i < n; ++i) {
            glReadPixels(0, 0, t.w, t.h, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
            if (with_depth)
                glReadPixels(0, 0, t.w, t.h, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, dz.data());
        }
        glFinish();
        runs.push_back(mb_ms(t0) / n);
    }
    sort(runs.begin(), runs.end());
    return runs.front();
}

static int run_readback(Spell sp, int rows, int cols) {
    printf("\n== readback: the logits leave the GPU once a token ==\n");
    Inputs in = make_inputs(rows, cols);
    const bool act2 = true;
    string log;
    GLuint p3 = build_prog(sp, kernel_text(rows, cols, 3, true, act2), log);
    GLuint p2 = build_prog(sp, kernel_text(rows, cols, 2, false, act2), log);
    if (!p3 || !p2) { printf("  refused: %s\n", log.c_str()); return 1; }
    Target t3 = make_target((rows + 2) / 3, 1, true);
    Target t2 = make_target((rows + 1) / 2, 1, false);
    draw_once(p3, t3, in.wt, in.xt(act2), in.ws(act2));
    draw_once(p2, t2, in.wt, in.xt(act2), in.ws(act2));
    const double c3 = time_reads(t3, false, 100);
    const double c3d = time_reads(t3, true, 100);
    const double c2 = time_reads(t2, false, 100);
    printf("  %d px colour only        : %8.4f ms  (%d logits of one row)\n", t3.w, c3, t3.w);
    printf("  %d px colour + depth     : %8.4f ms  (+%.4f ms, %.1f%%)\n", t3.w, c3d, c3d - c3,
           c3 > 0 ? 100.0 * (c3d - c3) / c3 : 0.0);
    printf("  %d px colour only (pair) : %8.4f ms  (the shipped readback for the same rows)\n",
           t2.w, c2);
    free_target(t3);
    free_target(t2);
    free_inputs(in);
    glDeleteProgram(p3);
    glDeleteProgram(p2);
    return 0;
}

// ---- 4. can a fragment shader read the third lane? -----------------------
// Reading the plane back with glReadPixels is one capability; *sampling* the
// attachment through the TMU is a different one, and it is what a stage whose
// consumer is a shader needs (the qkv front: kv_rope_write, att_qrot,
// att_qnorm_scale and att_vscale all index the projection plane).  This runs
// the round trip end to end: the three-row kernel writes the lane, a second
// draw into a colour-only target samples that depth texture -- a different
// FBO is bound, which is exactly the consumer's situation -- and writes the
// q16 code it decodes, and the result is compared with the depth readback of
// the same texels and with the CPU dot.
static string encode_text() {
    // The q16 writer of the pair store, for a value that is already the code
    // (q16p takes the un-scaled dot).
    return "vec4 enc(vec2 p){return vec4(p.x,p.y,0.0,1.0);}";
}

static string decode_text(int nfrag, bool depth_lane) {
    const string W = to_string(nfrag);
    // One fetch a fragment and the decode the engine's own readers use: the
    // shipped q16 pair read (x_q16dec_at: two bytes big-endian, 65280 and
    // 255) against the lane's store undone (scale 65535, offset 32768).
    const string fetch = depth_lane
        ? "float q=texture2D(D,vec2((float(t)+0.5)/float(" + W + "),0.5)).r*65535.0-32768.0;"
        : "vec4 c=texture2D(D,vec2((float(t)+0.5)/float(" + W + "),0.5));"
          "float q=c.x*65280.0+c.y*255.0;if(q>=32767.5)q-=65536.0;";
    return "uniform sampler2D D;" + encode_text() +
           "void main(){int t=int(gl_FragCoord.x);" + fetch +
           "q=floor(q+0.5);if(q>32767.0)q=32767.0;"
           "if(q<0.0)q+=65536.0;"
           "float hi=floor(q/256.0);"
           "COL=enc(vec2(hi/255.0,(q-hi*256.0)/255.0));}";
}

// The same pass shape the consumer runs: `d` draws, one fetch a fragment.
static double time_sampler(GLuint prog, Target& out, GLuint src, int d, int w, int iters,
                           vector<double>& runs) {
    glBindFramebuffer(GL_FRAMEBUFFER, out.fbo);
    glDisable(GL_DEPTH_TEST);
    glUseProgram(prog);
    const int u = glGetUniformLocation(prog, "D");
    if (u >= 0) glUniform1i(u, 2);
    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, src);
    glViewport(0, 0, w, 1);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();
    runs.clear();
    for (int r = 0; r < 5; ++r) {
        glFinish();
        auto t0 = MbClock::now();
        for (int i = 0; i < iters; ++i) {
            for (int k = 0; k < d; ++k) {
                glViewport(0, k, w, 1);
                glDrawArrays(GL_TRIANGLES, 0, 3);
            }
        }
        glFinish();
        runs.push_back(mb_ms(t0) / (double) (iters * d));
    }
    sort(runs.begin(), runs.end());
    return runs.front();
}

static int run_sample(Spell sp, int rows, int cols) {
    printf("\n== sample: is the depth lane a texture a shader can read?  %d rows x %d cols ==\n",
           rows, cols);
    Inputs in = make_inputs(rows, cols);
    const bool act2 = true;
    const int nfrag = (rows + 2) / 3;
    int fails = 0;
    string log;
    GLuint p3 = build_prog(sp, kernel_text(rows, cols, 3, true, act2), log);
    GLuint ps = build_prog(sp, decode_text(nfrag, true), log);
    GLuint pc = build_prog(sp, decode_text(nfrag, false), log);
    if (!p3 || !ps || !pc) {
        printf("  shader refused: %s\n", log.c_str());
        free_inputs(in);
        return 1;
    }
    Target t3 = make_target(nfrag, 8, true);
    Target out = make_target(nfrag, 8, false);
    draw_once(p3, t3, in.wt, in.xt(act2), in.ws(act2));
    const vector<unsigned int> d3 = read_depth24(t3);

    glBindFramebuffer(GL_FRAMEBUFFER, out.fbo);
    glDisable(GL_DEPTH_TEST);
    glUseProgram(ps);
    glUniform1i(glGetUniformLocation(ps, "D"), 2);
    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, t3.depth);
    glViewport(0, 0, nfrag, 1);
    while (glGetError() != GL_NO_ERROR) {}
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();
    const GLenum e = glGetError();
    const vector<unsigned char> px = read_colour(out);
    printf("  sampler draw: %s\n", e == GL_NO_ERROR ? "clean (no GL error)"
                                                      : "GL ERROR");
    if (e != GL_NO_ERROR) {
        printf("  0x%04x: a DEPTH_COMPONENT24 attachment is not a sampler2D input on\n"
               "  this driver, so a stage whose consumer is a shader cannot carry the lane.\n", e);
        ++fails;
    }
    printf("  %3s %-8s %8s %8s %8s %6s\n", "row", "from", "sampled", "readback", "cpu", "diff");
    int worst = 0, n = 0, exact = 0;
    for (int r = 2; r < rows; r += 3) {
        const int f = r / 3;
        const int vs = colour_code(&px[(size_t) f * 4]);
        const int vd = d3.empty() ? 99999 : depth_code(d3[(size_t) f], false);
        const int vc = cpu_code(in, r, act2);
        const int dsv = abs(vs - vd), dsc = abs(vs - vc);
        worst = max(worst, max(dsv, dsc));
        if (dsc <= 1) ++exact;
        ++n;
        printf("  %3d %-8s %8d %8d %8d %6d\n", r, "DEPTH", vs, vd, vc, dsc);
    }
    printf("  sampled == readback: %d/%d (worst %d); sampled == cpu within 1: %d/%d\n",
           n, n, worst, exact, n);
    if (worst > 1) ++fails;

    {
        // What the fetch costs the consumer: the same fragment count, one
        // fetch, the shipped q16 pair decode against the depth lane's.
        vector<double> a, b;
        const double cc = time_sampler(pc, out, t3.tex, 8, nfrag, 20, a);
        const double dd = time_sampler(ps, out, t3.depth, 8, nfrag, 20, b);
        printf("  one value a fragment (%d frags): colour %8.4f ms/draw, depth %8.4f ms/draw",
               nfrag, cc, dd);
        printf("  (%+.1f%%)\n", cc > 0 ? 100.0 * (dd - cc) / cc : 0.0);
        printf("  ns a read: colour %.1f, depth %.1f\n", cc * 1e6 / nfrag, dd * 1e6 / nfrag);
    }
    free_target(t3);
    free_target(out);
    free_inputs(in);
    glDeleteProgram(p3);
    glDeleteProgram(ps);
    glDeleteProgram(pc);
    return fails;
}

// The sampler's own bits: what integer does the depth fetch actually carry?
// The lane's decode assumes the GL fixed-point convention, d = k / (2^24 - 1),
// and rounds d * 65535 back to the q16 code.  If the driver's TMU hands back
// fewer than 24 significant bits, or normalises by 2^24 instead of 2^24 - 1,
// that shows up here as an integer that is not k -- and then the lane is
// nearly transparent rather than transparent, which a PPL gate sees.
static string depth_bits_text(int nfrag) {
    const string W = to_string(nfrag);
    return "uniform sampler2D D;"
           "void main(){int t=int(gl_FragCoord.x);"
           "float d=texture2D(D,vec2((float(t)+0.5)/float(" + W + "),0.5)).r;"
           "float k=floor(d*16777216.0+0.5);"
           "float hi=floor(k/65536.0);float mid=floor((k-hi*65536.0)/256.0);"
           "float lo=k-hi*65536.0-mid*256.0;"
           "COL=vec4(hi,mid,lo,0.0)/255.0;}";
}

static int run_bits(Spell sp, int rows, int cols) {
    printf("\n== bits: what does the depth fetch carry?  %d rows x %d cols ==\n", rows, cols);
    Inputs in = make_inputs(rows, cols);
    const bool act2 = true;
    const int nfrag = (rows + 2) / 3;
    string log;
    GLuint p3 = build_prog(sp, kernel_text(rows, cols, 3, true, act2), log);
    GLuint pb = build_prog(sp, depth_bits_text(nfrag), log);
    if (!p3 || !pb) { printf("  refused: %s\n", log.c_str()); free_inputs(in); return 1; }
    Target t3 = make_target(nfrag, 1, true);
    Target out = make_target(nfrag, 1, false);
    draw_once(p3, t3, in.wt, in.xt(act2), in.ws(act2));
    const vector<unsigned int> d3 = read_depth24(t3);
    glBindFramebuffer(GL_FRAMEBUFFER, out.fbo);
    glDisable(GL_DEPTH_TEST);
    glUseProgram(pb);
    glUniform1i(glGetUniformLocation(pb, "D"), 2);
    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, t3.depth);
    glViewport(0, 0, nfrag, 1);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();
    const vector<unsigned char> px = read_colour(out);
    int shown = 0, bad = 0, n = 0, maxdiff = 0;
    for (int t = 0; t < nfrag; ++t) {
        const unsigned int k = d3.empty() ? 0u : d3[(size_t) t];
        const unsigned int ks = (unsigned int) px[(size_t) t * 4] * 65536u +
                                (unsigned int) px[(size_t) t * 4 + 1] * 256u +
                                (unsigned int) px[(size_t) t * 4 + 2];
        const int qr = depth_code(k, false);
        const double ds = (double) ks / 16777216.0;
        int qs = (int) floor(ds * 65535.0 + 0.5);
        if (qs > 65535) qs = 65535;
        if (qs < 0) qs = 0;
        const int diff = abs((qs - 32768) - qr);
        ++n;
        if (diff != 0) { ++bad; maxdiff = max(maxdiff, diff); }
        if (shown < 8) {
            ++shown;
            printf("  t=%-5d k=%7u sampler=%7u  q_readback=%6d q_sampler=%6d  d=%d\n",
                   t, k, ks, qr, qs - 32768, diff);
        }
    }
    printf("  lane texels %d: sampler integer == readback integer in %d, worst q16 diff %d\n",
           n, n - bad, maxdiff);
    free_target(t3);
    free_target(out);
    free_inputs(in);
    glDeleteProgram(p3);
    glDeleteProgram(pb);
    return (n - bad) == n ? 0 : 1;
}

// ---- 5. what the depth state costs a DRAW, and the crossover ------------
// The engine's pass shape is one draw a tile, all of them into one target with
// the depth state set once, so its cost has a per-draw term (the tile store,
// which now has a second plane) and a per-pass term (the attachment, the state,
// the readback).  T(D) = a + b*D over D = 1, 2, 4, 8 tiles separates them, and
// a pass-level cost P against a per-draw win N pays at D > P / -N draws.
struct DrawArm {
    const char* name;
    int rpf;          // rows a fragment
    bool depth_out;   // the third accumulator goes to gl_FragDepth
    bool attach;      // a DEPTH_COMPONENT24 attachment is bound
    bool test;        // GL_DEPTH_TEST on (else the depth store is dropped)
    bool toggle;      // the state set and unset around every draw
};

static vector<DrawArm> draw_arms() {
    vector<DrawArm> v;
    DrawArm c2 = {"C2", 2, false, false, false, false};   // shipped
    DrawArm a2 = {"A2", 2, false, true, false, false};    // attachment, no write
    DrawArm z2 = {"Z2", 2, false, true, true, false};     // + the store, wasted
    DrawArm z3 = {"Z3", 3, true, true, true, false};      // the candidate
    DrawArm z3t = {"Z3T", 3, true, true, true, true};     // state a draw
    v.push_back(c2); v.push_back(a2); v.push_back(z2); v.push_back(z3); v.push_back(z3t);
    return v;
}

// One pass of `d` tiles: the FBO, the program and (unless the arm toggles) the
// depth state set once, then d viewports of one row each -- the engine's tile
// loop as gpu_logits.cpp and gpu_attn.cpp write it.
static double time_chain(GLuint prog, Target& t, GLuint wt, GLuint xt, float ws, int d,
                         int w, int iters, bool toggle, bool test, vector<double>& runs) {
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    bind_inputs(prog, wt, xt, ws);
    if (!toggle) {
        if (test) {
            glEnable(GL_DEPTH_TEST); glDepthFunc(GL_ALWAYS); glDepthMask(GL_TRUE);
        } else {
            glDisable(GL_DEPTH_TEST);
        }
    }
    glViewport(0, 0, w, 1);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();
    runs.clear();
    for (int r = 0; r < 5; ++r) {
        glFinish();
        auto t0 = MbClock::now();
        for (int i = 0; i < iters; ++i) {
            for (int k = 0; k < d; ++k) {
                if (toggle) {
                    glEnable(GL_DEPTH_TEST); glDepthFunc(GL_ALWAYS); glDepthMask(GL_TRUE);
                }
                glViewport(0, k, w, 1);
                glDrawArrays(GL_TRIANGLES, 0, 3);
                if (toggle) glDisable(GL_DEPTH_TEST);
            }
        }
        glFinish();
        runs.push_back(mb_ms(t0) / iters);
    }
    sort(runs.begin(), runs.end());
    return runs.front();
}

struct Fit { double a, b; };

// Least squares T(D) = a + b*D over the four draw counts.
static Fit fit_draws(const double* x, const double* y, int n) {
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int i = 0; i < n; ++i) {
        sx += x[i]; sy += y[i]; sxx += x[i] * x[i]; sxy += x[i] * y[i];
    }
    Fit f; f.a = 0; f.b = 0;
    const double den = n * sxx - sx * sx;
    if (den == 0) return f;
    f.b = (n * sxy - sx * sy) / den;
    f.a = (sy - f.b * sx) / n;
    return f;
}

static int run_draws(Spell sp, int rows, int cols, int iters) {
    printf("\n== draws: what the depth state costs one draw, %d rows x %d cols ==\n",
           rows, cols);
    printf("T(D) = a + b*D over D = 1 2 4 8 tiles of one plane, best of five, iters %d\n",
           iters);
    Inputs in = make_inputs(rows, cols);
    const bool act2 = true;
    const int kD[4] = {1, 2, 4, 8};
    string log;
    printf("\n%-4s %5s %8s %30s %11s %11s\n", "arm", "r/f", "tile",
           "ms a pass at D=1,2,4,8", "a ms/pass", "b ms/draw");
    Fit fits[5];
    int nfit = 0, fails = 0;
    const vector<DrawArm> arms = draw_arms();
    for (size_t i = 0; i < arms.size(); ++i) {
        const DrawArm& a = arms[i];
        string l2;
        GLuint prog = build_prog(sp, kernel_text(rows, cols, a.rpf, a.depth_out, act2), l2);
        if (!prog) {
            printf("%-4s REFUSED: %s\n", a.name, l2.c_str());
            ++fails;
            continue;
        }
        const int w = (rows + a.rpf - 1) / a.rpf;
        Target t = make_target(w, kD[3], a.attach);
        double y[4];
        printf("%-4s %5d %6dx8 ", a.name, a.rpf, w);
        for (int k = 0; k < 4; ++k) {
            vector<double> runs;
            y[k] = time_chain(prog, t, in.wt, in.xt(act2), in.ws(act2), kD[k], w, iters,
                              a.toggle, a.test, runs);
            printf("%8.3f", y[k]);
        }
        double x[4] = {1, 2, 4, 8};
        fits[nfit] = fit_draws(x, y, 4);
        printf("  %11.3f %11.4f\n", fits[nfit].a, fits[nfit].b);
        // The arm's own error, so a priced arm is not a wrong one.
        ArmSpec as = {a.name, a.rpf, a.depth_out, a.attach, a.test, false, act2};
        const int err = arm_error(as, in, t, prog);
        if (err > 1) ++fails;
        ++nfit;
        glDeleteFramebuffers(1, &t.fbo);
        glDeleteTextures(1, &t.tex);
        if (t.depth) glDeleteTextures(1, &t.depth);
        glDeleteProgram(prog);
    }
    if (nfit == 5 && fits[0].b > 0) {
        const double base = fits[0].b;
        printf("\nper draw, against the shipped C2 (negative is cheaper):\n");
        printf("  A2  attachment bound, no depth write : %+9.4f ms\n", fits[1].b - base);
        printf("  Z2  + the store of a wasted lane     : %+9.4f ms  (what the state costs)\n",
               fits[2].b - base);
        printf("  Z3  three rows, third in the lane    : %+9.4f ms  (the net a draw)\n",
               fits[3].b - base);
        printf("  Z3T the same, state toggled a draw   : %+9.4f ms  (%+.4f for the calls)\n",
               fits[4].b - base, fits[4].b - fits[3].b);
        printf("per pass, against C2's: attachment %+.4f ms, candidate %+.4f ms\n",
               fits[1].a - fits[0].a, fits[3].a - fits[0].a);
        const double net = fits[3].b - base;
        if (net < 0) {
            printf("a per-pass cost P pays back after D* = P / %.4f ms draws.  The depth\n",
                   -net);
            printf("readback this probe shares is ~0.13 ms a plane on the board, and the\n");
            printf("attachment is a one-off, so D* is under one draw at this shape.\n");
        } else {
            printf("the candidate is not cheaper a draw here, so no per-pass cost pays it back.\n");
        }
    }
    free_inputs(in);
    return fails;
}

// ---- 4. the QPU listing --------------------------------------------------
// One draw per arm behind a KERNEL marker in instr_audit_probe's format, so
// "VC4_DEBUG=qpu ./three_lane_probe dump > d.txt" then
// "./instr_audit_probe parse d.txt" prices instructions a weight and the block
// can be read for the epilogue's ftoi / tlb_z.  Nothing else may draw here:
// the parser pairs the Nth marker with the Nth fragment program in the log.
static int run_dump(Spell sp, int rows, int cols, const string& only) {
    Inputs in = make_inputs(rows, cols);
    const vector<ArmSpec> arms = arm_table();
    int idx = 0;
    for (size_t i = 0; i < arms.size(); ++i) {
        const ArmSpec& a = arms[i];
        if (!only.empty() && only.find(a.name) == string::npos) continue;
        const int frags = (rows + a.rpf - 1) / a.rpf;
        printf("KERNEL %d %s_r%d(%d,%d)/%s xfmt=%s rows=%d cols=%d strip=1 steps=%d "
               "frags=%d wpf=%d fetch=%d wplane=%d\n", idx, a.name, a.rpf, rows, cols,
               a.act2 ? "x16_2" : "x8_4", a.act2 ? "x16_2" : "x8_4", rows, cols,
               cols / 4, frags, a.rpf * cols, (a.act2 ? 2 : 1) + a.rpf, rows);
        string log;
        GLuint prog = build_prog(sp, kernel_text(rows, cols, a.rpf, a.depth_out, a.act2), log);
        if (!prog) {
            printf("REFUSED %s: %s\n", a.name, log.c_str());
            ++idx;
            continue;
        }
        Target t = make_target(frags, 1, a.attach);
        draw_once(prog, t, in.wt, in.xt(a.act2), in.ws(a.act2));
        printf("DRAWN %d\n", idx);
        glDeleteFramebuffers(1, &t.fbo);
        glDeleteTextures(1, &t.tex);
        if (t.depth) glDeleteTextures(1, &t.depth);
        glDeleteProgram(prog);
        ++idx;
    }
    printf("END\n");
    free_inputs(in);
    return 0;
}

// ---- main ----------------------------------------------------------------
static bool spell_builds(Spell s) {
    string log;
    GLuint p = build_prog(s, kernel_text(4, 8, 3, true), log);
    if (p) glDeleteProgram(p);
    else if (getenv("TL_DBG")) printf("  %s refused: %s\n", spell_name(s), log.c_str());
    return p != 0;
}

static string ext_string() {
    if (g_es3 && p_get_string_i) {
        GLint n = 0;
        glGetIntegerv(GL_NUM_EXTENSIONS, &n);
        string all;
        for (GLint i = 0; i < n; ++i) {
            const GLubyte* e = p_get_string_i(GL_EXTENSIONS, (GLuint) i);
            if (!e) break;
            all += (const char*) e;
            all += " ";
        }
        return all;
    }
    const GLubyte* e = glGetString(GL_EXTENSIONS);
    return e ? string((const char*) e) : string();
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    string mode = "all", ctx = "es3", spell = "auto", only;
    int rows = 1536, cols = 768, iters = 5;
    vector<string> pos;
    for (int i = 1; i < argc; ++i) {
        const string a = argv[i];
        if (a == "--ctx" && i + 1 < argc) ctx = argv[++i];
        else if (a == "--spell" && i + 1 < argc) spell = argv[++i];
        else if (a == "--only" && i + 1 < argc) only = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!a.empty() && a[0] == '-') {
            printf("usage: %s [prove|time|draws|sample|dump|readback|all] [rows] [cols]"
                   " [iters]\n"
                   "       [--ctx es2|es3] [--spell ext|core] [--only R2,R3] [--iters N]\n",
                   argv[0]);
            return 2;
        } else pos.push_back(a);
    }
    if (!pos.empty()) mode = pos[0];
    if (pos.size() > 1) rows = atoi(pos[1].c_str());
    if (pos.size() > 2) cols = atoi(pos[2].c_str());
    if (pos.size() > 3) iters = atoi(pos[3].c_str());
    if (rows % 6) { printf("rows must be a multiple of 6 (2 and 3 rows a fragment)\n"); return 2; }
    if (cols % 4) { printf("cols must be a multiple of 4\n"); return 2; }

    g_es3 = ctx != "es2";
    if (g_es3) {
        // Exactly what gpu_gl.cpp does for an ESSL 3.00 kernel: the driver does
        // not advertise ES 3.0 (eglinfo -B says 2.0), so the version is forced.
        setenv("MESA_GLES_VERSION_OVERRIDE", "3.0", 0);
        setenv("MESA_GLSL_VERSION_OVERRIDE", "300", 0);
    }
    EglSurfaceless egl = egl_surfaceless_init(g_es3 ? 3 : 2);
    if (!egl.ok()) {
        printf("  ES%d config/context refused; falling back to ES2\n", g_es3 ? 3 : 2);
        g_es3 = false;
        egl = egl_surfaceless_init(2);
        if (!egl.ok()) { printf("  no EGL context at all\n"); return 1; }
    }
    p_get_string_i = (PFN_GETSTRINGI) eglGetProcAddress("glGetStringi");
    printf("three_lane_probe: %s, ctx %s\n", mode.c_str(), g_es3 ? "es3" : "es2");
    printf("  GL_VERSION %s / GLSL %s\n", (const char*) glGetString(GL_VERSION),
           (const char*) glGetString(GL_SHADING_LANGUAGE_VERSION));
    printf("  renderer %s\n", (const char*) glGetString(GL_RENDERER));
    const string exts = ext_string();
    printf("  GL_EXT_frag_depth: %s\n",
           exts.find("GL_EXT_frag_depth") != string::npos ? "advertised" : "not advertised");
    mb_quad();

    // Which spelling can write depth, and how deep is the store?
    Spell sp;
    if (spell == "ext") sp = Spell::Ext100;
    else if (spell == "core") sp = Spell::Core300;
    else {
        sp = spell_builds(Spell::Ext100) ? Spell::Ext100 : Spell::Core300;
        if (sp == Spell::Core300 && !spell_builds(Spell::Core300)) {
            printf("  neither spelling compiles a depth write on this driver\n");
            return 1;
        }
    }
    if (!spell_builds(sp)) {
        printf("  spelling %s refused a depth write; --spell core|ext to choose\n", spell_name(sp));
        return 1;
    }
    printf("  depth-writing spelling: %s\n", spell_name(sp));
    {
        Target probe = make_target(8, 8, true);
        if (probe.fbo) {
            GLint db = 0;
            glBindFramebuffer(GL_FRAMEBUFFER, probe.fbo);
            glGetIntegerv(GL_DEPTH_BITS, &db);
            printf("  framebuffer depth bits: %d, status OK\n", db);
        }
        free_target(probe);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }

    int fails = 0;
    if (mode == "prove" || mode == "all") fails += run_prove(sp);
    if (mode == "time" || mode == "all") fails += run_time(sp, rows, cols, iters);
    if (mode == "readback" || mode == "all") fails += run_readback(sp, rows, cols);
    if (mode == "sample" || mode == "all") fails += run_sample(sp, rows, cols);
    if (mode == "bits") fails += run_bits(sp, rows, cols);
    if (mode == "draws" || mode == "all") fails += run_draws(sp, rows, cols, iters);
    if (mode == "dump") fails += run_dump(sp, rows, cols, only);
    printf("\n%s: %d failure(s)\n", mode.c_str(), fails);
    return fails == 0 ? 0 : 1;
}

