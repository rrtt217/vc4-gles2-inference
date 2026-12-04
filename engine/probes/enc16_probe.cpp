// Does the q16 encoder want to stay in the integer domain?
//
// `x_q16enc_at` -- the store under every elementwise pass (rms_norm's x_st2,
// the swiglu, the rope writer, the residual add) -- is fp32 end to end:
//
//   float q=clamp(floor(v*s+0.5),-32768.0,32767.0);if(q<0.0)q+=65536.0;
//   float hi=floor(q/256.0),lo=q-hi*256.0;return vec2(hi/255.0,lo/255.0);
//
// and `floor` is not one instruction here: `vc4_program.c:596-611`
// (ntq_ffloor) emits FTOI + ITOF + FSUB (flag) + a predicated FSUB + MOV,
// five instructions, because FTOI truncates toward zero.  Two floors, two
// divides by 255 and the q/256 split put the encoder at about twenty
// instructions a value; `hi = u >> 8` and `lo = u & 255` are one each.
//
// The catch is the same truncation: `int q = int(v*s+0.5)` is floor only for
// positive arguments, so variant I1 (no floor) must be *tested*, not assumed --
// it is here precisely to price the mistake.  Variant I2 keeps the floor and
// takes the tail into ints, which is the ~10 the accounting suggests.
//
//   prove  every one of the 65536 codes through all three encoders, plus the
//          real-valued case at the passes' own scales.
//   time   the four elementwise bodies the encoder lives in -- rms_norm (two
//          and four values a fragment), the swiglu, the rope writer and the
//          residual add -- with each encoder, best of five, on the board.
//
// build: make -C engine probes/enc16_probe[_pi]
// run:   ./enc16_probe [prove|time|all] [dim]
#include "egl_surfaceless.h"
#include "matvec_bench.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace std;

// ---- the three encoders, as shader text --------------------------------
// F is the shipped one, byte for byte as x_scaled_glsl() spells it.
static const char* kEncF =
    "vec2 encF(float v,float s){float q=clamp(floor(v*s+0.5),-32768.0,32767.0);"
    "if(q<0.0)q+=65536.0;float hi=floor(q/256.0),lo=q-hi*256.0;"
    "return vec2(hi/255.0,lo/255.0);}\n";
// I1: the naive integer form.  FTOI truncates toward zero, so this is floor
// only on the positive half -- the probe reports how many codes it breaks.
static const char* kEncI1 =
    "vec2 encI1(float v,float s){int q=int(clamp(v*s+0.5,-32768.0,32767.0));"
    "int u=q<0?q+65536:q;return vec2(float(u>>8),float(u&255))/255.0;}\n";
// I2: the floor stays, the tail is integer.  This is the candidate.
static const char* kEncI2 =
    "vec2 encI2(float v,float s){float f=floor(v*s+0.5);"
    "int q=int(clamp(f,-32768.0,32767.0));int u=q<0?q+65536:q;"
    "return vec2(float(u>>8),float(u&255))/255.0;}\n";

static const char* enc_text(const char* which) {
    if (!strcmp(which, "F")) return kEncF;
    if (!strcmp(which, "I1")) return kEncI1;
    return kEncI2;
}

// The store both arms share: four values as two q16 pairs.
static const char* kStore =
    "vec4 st4(vec2 a,vec2 b){return vec4(a.x,a.y,b.x,b.y);}\n";


// The q16 pair read every body needs: the engine's decoder, two multiplies.
static const char* kDec =
    "float q16(vec2 c){float u=c.x*65280.0+c.y*255.0;"
    "if(u>=32767.5)u-=65536.0;return u*(1.0/256.0);}\n";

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

// Both arms are spelled in ESSL 3.00: the integer forms need its int, shift
// and mask, and an A/B where one arm is 1.00 would price the prelude rather
// than the encoder.  The engine's own kernels are 1.00 text under the same
// forced 3.0 context, so the absolute numbers are not the engine's.
static string prelude3() {
    return "#version 300 es\nprecision highp float;\n"
           "layout(location=0) out vec4 x_col;\n"
           "#define texture2D texture\n#define COL x_col\n";
}

static GLuint build(const string& fs_body, string& log) {
    const char* vs = "#version 300 es\nin vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}";
    GLuint v = compile_one(GL_VERTEX_SHADER, vs, log);
    GLuint f = compile_one(GL_FRAGMENT_SHADER, fs_body, log);
    if (!v || !f) return 0;
    GLuint p = glCreateProgram();
    glAttachShader(p, v); glAttachShader(p, f);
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


// ---- targets and read-back ---------------------------------------------
struct Target { GLuint tex = 0, fbo = 0; int w = 0, h = 0; };

static Target mk_target(int w, int h) {
    Target t; t.w = w; t.h = h;
    glGenTextures(1, &t.tex);
    glBindTexture(GL_TEXTURE_2D, t.tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glGenFramebuffers(1, &t.fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        printf("  FBO incomplete %dx%d\n", w, h);
    return t;
}

static vector<unsigned char> read_back(Target& t) {
    vector<unsigned char> px((size_t) t.w * t.h * 4, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glFinish();
    glReadPixels(0, 0, t.w, t.h, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
    return px;
}

// Best of five of `iters` draws, the engine's protocol.
static double time_draw(GLuint prog, Target& t, int iters) {
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glViewport(0, 0, t.w, t.h);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();
    vector<double> runs;
    for (int r = 0; r < 5; ++r) {
        glFinish();
        auto t0 = MbClock::now();
        for (int i = 0; i < iters; ++i) glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();
        runs.push_back(mb_ms(t0) / iters);
    }
    sort(runs.begin(), runs.end());
    return runs.front();
}


// ---- 1. is the integer form the same bytes, for every code? -------------
// One fragment a code, three sweeps of the rounding boundary and two scales.
// The fragment writes |F-I1| and |F-I2| scaled to 0..255, so a non-zero byte
// is a disagreement of at least one unit.
static int run_prove(int width) {
    printf("\n== prove: all 65536 codes, the shipped encoder against the two integer ones ==\n");
    const int height = 65536 / width;
    string log;
    GLuint p = 0;
    {
        // F's two bytes in RG, the arm under test in BA: the CPU compares the
        // *integers* the store would hold, so a disagreement is visible in both
        // components (a difference in the low byte alone used to hide here).
        string fs = prelude3() + string(kEncF) + kEncI1 + kEncI2 +
                     "uniform float s;uniform float off;uniform int which;"
                     "void main(){int idx=int(gl_FragCoord.x)+int(gl_FragCoord.y)*" +
                     to_string(width) + ";"
                     "int code=idx-32768;float v=(float(code)+off)/s;"
                     "vec2 a=encF(v,s);"
                     "vec2 b=(which==1)?encI1(v,s):encI2(v,s);"
                     "COL=vec4(a.x,a.y,b.x,b.y);}";
        p = build(fs, log);
        if (!p) { printf("  refused: %s\n", log.c_str()); return 1; }
    }
    Target t = mk_target(width, height);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glViewport(0, 0, width, height);
    glUseProgram(p);
    const float scales[2] = {64.0f, 256.0f};
    const float offs[3] = {0.0f, 0.49f, -0.49f};
    const char* oname[3] = {"centre", "near top", "near bottom"};
    int fails = 0;
    for (int si = 0; si < 2; ++si) {
        for (int oi = 0; oi < 3; ++oi) {
            glUniform1f(glGetUniformLocation(p, "s"), scales[si]);
            glUniform1f(glGetUniformLocation(p, "off"), offs[oi]);
            int bad[2] = {0, 0};
            for (int which = 1; which <= 2; ++which) {
                glUniform1i(glGetUniformLocation(p, "which"), which);
                glDrawArrays(GL_TRIANGLES, 0, 3);
                glFinish();
                const vector<unsigned char> px = read_back(t);
                int shown = 0;
                for (int i = 0; i < 65536; ++i) {
                    const unsigned char* q = &px[(size_t) i * 4];
                    if (q[0] == q[2] && q[1] == q[3]) continue;
                    ++bad[which - 1];
                    if (shown < 3) {
                        ++shown;
                        printf("    %s code %6d: F %3d,%3d  %s %3d,%3d\n",
                               which == 1 ? "I1" : "I2", i - 32768, q[0], q[1],
                               which == 1 ? "I1" : "I2", q[2], q[3]);
                    }
                }
            }
            printf("  s=%-4g %-11s  I1 disagrees on %5d codes, I2 on %5d\n",
                   (double) scales[si], oname[oi], bad[0], bad[1]);
            if (bad[1] != 0) ++fails;
        }
    }
    if (fails == 0) printf("  I2 is byte-identical to the shipped encoder on every code\n");
    glDeleteFramebuffers(1, &t.fbo);
    glDeleteTextures(1, &t.tex);
    glDeleteProgram(p);
    return fails;
}


// ---- 2. what it costs in the passes the encoder lives in ----------------
// Four elementwise bodies, the encoder the only difference between the arms.
// The reads are the passes' own shapes: rms_norm's 32-way lane scan and two
// weight texels, the swiglu's exp, the rope writer's table, the add's two
// planes.  Every body stores two q16 codes -- one x_st2 -- so `nenc` is 2.
struct Kind { const char* name; int frags; const char* body; };

static const char* kBodyRms =
    "float ss=0.0;for(int p=0;p<32;p++){ss+=q16(texture2D(S,vec2((float(p)+0.5)/32.0,0.5)).rg);}"
    "float inv=inversesqrt(ss/float(DIM)+0.00001);"
    "vec4 wa=texture2D(W,vec2((float(t)+0.5)/float(TW),0.5));"
    "vec4 wb=texture2D(W,vec2((float(t)+0.5)/float(TW),0.5));"
    "float v0=Y1(2*t)*inv*q16(wa.rg),v1=Y1(2*t+1)*inv*q16(wb.ba);";
static const char* kBodySwiglu =
    "vec4 a=texture2D(X,vec2((float(t)+0.5)/float(TW),0.5));"
    "vec4 b=texture2D(W,vec2((float(t)+0.5)/float(TW),0.5));"
    "float g=q16(a.rg),u=q16(a.ba);"
    "float sg=g/(1.0+exp(-g));"
    "float v0=sg*u*q16(b.rg),v1=sg*u*q16(b.ba);";
static const char* kBodyRope =
    "float x0=Y1(2*t),x1=Y1(2*t+1);"
    "vec4 rc=texture2D(R,vec2((float(2*t)+0.5)/float(2*TW),0.5));"
    "vec4 rs=texture2D(R,vec2((float(2*t+1)+0.5)/float(2*TW),0.5));"
    "float co=q16(rc.rg),sn=q16(rs.rg);"
    "float v0=x0*co-x1*sn,v1=x1*co+x0*sn;";
static const char* kBodyAdd =
    "float b0=Y1(2*t),b1=Y1(2*t+1);"
    "vec4 r=texture2D(W,vec2((float(t)+0.5)/float(TW),0.5));"
    "float v0=b0+q16(r.rg),v1=b1+q16(r.ba);";

static string pass_text(const char* enc, const char* body, int dim) {
    const string D = to_string(dim), TW = to_string(dim / 2);
    return prelude3() + string(enc_text(enc)) + kDec +
           "#define DIM " + D + "\n#define TW " + TW + "\n" +
           "uniform sampler2D X,W,S,R;uniform float sc,off;"
           "float Y1(int i){vec4 c=texture2D(X,vec2((float(i/2)+0.5)/float(" + TW + "),0.5));"
           "return q16(((i-2*(i/2))==0)?c.rg:c.ba);}\n"
           "void main(){int t=int(gl_FragCoord.x);" + body +
           "vec2 p=" + string("enc") + enc + "(v0,sc),q=" + string("enc") + enc + "(v1,sc);"
           "COL=vec4(p.x,p.y,q.x,q.y);}";
}

static int run_time(int dim, int iters) {
    printf("\n== time: the four elementwise bodies, %d columns, best of five, iters %d ==\n",
           dim, iters);
    const Kind kinds[4] = {
        {"rms_norm", dim / 2, kBodyRms},
        {"swiglu", dim, kBodySwiglu},
        {"rope", dim / 2, kBodyRope},
        {"add", dim, kBodyAdd},
    };
    // Inputs: a q16 activation plane, a weight plane, the lane sums and the
    // rope table, all in the passes' own layouts.
    const int tw = dim / 2;
    vector<unsigned char> xa((size_t) tw * 4), wb((size_t) tw * 4), sb(32 * 4);
    vector<unsigned char> rb((size_t) tw * 2 * 4);
    for (size_t i = 0; i < xa.size(); ++i) xa[i] = (unsigned char) ((i * 37 + 11) % 255);
    for (size_t i = 0; i < wb.size(); ++i) wb[i] = (unsigned char) ((i * 53 + 7) % 255);
    for (int i = 0; i < 32; ++i) {
        const int u = (int) ((i * 997 + 12345) % 65536);
        sb[(size_t) i * 4] = (unsigned char) (u >> 8);
        sb[(size_t) i * 4 + 1] = (unsigned char) (u & 255);
    }
    for (size_t i = 0; i < rb.size(); ++i) rb[i] = (unsigned char) ((i * 29 + 3) % 255);
    GLuint tx = mb_texture(tw, 1, xa);
    GLuint twt = mb_texture(tw, 1, wb);
    GLuint tst = mb_texture(32, 1, sb);
    GLuint trp = mb_texture(tw * 2, 1, rb);
    printf("\n%-9s %6s %10s %10s %10s %8s %8s %9s %6s\n", "pass", "frags", "F ms", "I1 ms",
           "I2 ms", "I1/F", "I2/F", "ns/frag", "bytes");
    int fails = 0;
    for (int k = 0; k < 4; ++k) {
        const Kind& kd = kinds[k];
        double ms[3] = {0, 0, 0};
        bool kd_differ = false;
        vector<unsigned char> ref;
        const char* arms[3] = {"F", "I1", "I2"};
        for (int a = 0; a < 3; ++a) {
            string log;
            const string fs = pass_text(arms[a], kd.body, dim);
            GLuint p = build(fs, log);
            if (!p) { printf("%-9s %s REFUSED: %s\n", kd.name, arms[a], log.c_str()); ++fails; break; }
            // A pass is one row, but a row's per-draw overhead buries the
            // fragment work on this board; 64 rows of the same body measure the
            // per-fragment cost, which is what an instruction count changes.
            Target t = mk_target(kd.frags, 64);
            glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
            glViewport(0, 0, t.w, t.h);
            glUseProgram(p);
            glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, tx);
            glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, twt);
            glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, tst);
            glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D, trp);
            glUniform1i(glGetUniformLocation(p, "X"), 0);
            glUniform1i(glGetUniformLocation(p, "W"), 1);
            glUniform1i(glGetUniformLocation(p, "S"), 2);
            glUniform1i(glGetUniformLocation(p, "R"), 3);
            glUniform1f(glGetUniformLocation(p, "sc"), 1.0f / 2048.0f);
            ms[a] = time_draw(p, t, iters);
            const vector<unsigned char> px = read_back(t);
            if (a == 0) ref = px;
            else {
                int nd = 0;
                for (size_t i = 0; i < px.size(); ++i) if (px[i] != ref[i]) ++nd;
                if (nd) { if (a == 2) { ++fails; kd_differ = true; }
                          printf("%-9s %s: %d bytes differ from F\n", kd.name, arms[a], nd); }
            }
            glDeleteFramebuffers(1, &t.fbo);
            glDeleteTextures(1, &t.tex);
            glDeleteProgram(p);
        }
        const double nf = (double) kd.frags * 64.0;
        printf("%-9s %6d %10.4f %10.4f %10.4f %8.3f %8.3f %9.2f %6s\n", kd.name, kd.frags,
               ms[0], ms[1], ms[2], ms[0] > 0 ? ms[1] / ms[0] : 0.0,
               ms[0] > 0 ? ms[2] / ms[0] : 0.0, ms[2] * 1e6 / nf, kd_differ ? "DIFF" : "same");
    }
    glDeleteTextures(1, &tx); glDeleteTextures(1, &twt);
    glDeleteTextures(1, &tst); glDeleteTextures(1, &trp);
    printf("\nI1 is the naive FTOI form (no floor); it is here to price the floor, not to ship.\n");
    return fails;
}


// ---- main ---------------------------------------------------------------
int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    string mode = "all";
    int dim = 768, iters = 20;
    vector<string> pos;
    for (int i = 1; i < argc; ++i) {
        const string a = argv[i];
        if (!a.empty() && a[0] == '-') {
            printf("usage: %s [prove|time|all] [dim] [iters]\n", argv[0]);
            return 2;
        }
        pos.push_back(a);
    }
    if (!pos.empty()) mode = pos[0];
    if (pos.size() > 1) dim = atoi(pos[1].c_str());
    if (pos.size() > 2) iters = atoi(pos[2].c_str());
    if (dim < 64 || (dim % 4)) { printf("dim must be a multiple of 4\n"); return 2; }
    // The integer arms need ESSL 3.00's int, shift and mask: exactly the
    // context the engine forces (gpu_gl.cpp) and the same fact the q4 and
    // direct-f32 stores rest on.
    setenv("MESA_GLES_VERSION_OVERRIDE", "3.0", 0);
    setenv("MESA_GLSL_VERSION_OVERRIDE", "300", 0);
    EglSurfaceless egl = egl_surfaceless_init(3);
    if (!egl.ok()) { printf("  no ES3 context\n"); return 1; }
    printf("enc16_probe: %s, dim %d\n", mode.c_str(), dim);
    printf("  GL_VERSION %s / GLSL %s\n", (const char*) glGetString(GL_VERSION),
           (const char*) glGetString(GL_SHADING_LANGUAGE_VERSION));
    printf("  renderer %s\n", (const char*) glGetString(GL_RENDERER));
    mb_quad();
    int fails = 0;
    if (mode == "prove" || mode == "all") fails += run_prove(2048);
    if (mode == "time" || mode == "all") fails += run_time(dim, iters);
    printf("\n%s: %d failure(s)\n", mode.c_str(), fails);
    return fails == 0 ? 0 : 1;
}

