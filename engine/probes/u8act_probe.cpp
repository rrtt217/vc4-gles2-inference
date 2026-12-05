// What does the activation codec cost inside the real q8 matvec body?
//
// The thorough redesign stores every activation stream as u8 with a static
// per-channel scale folded into the consumer's weights, so the hot loop has no
// decode at all.  That is a big claim, and it is priced here against the two
// codecs the engine already ships, on the same weights, the same two-row pair
// kernel and the same shape (1536x768, the qkv projection):
//
//   q16pair  I16_2, the default: two texel fetches and a ~5-op decode a value
//   i8_4     I8_4, ACT8: four values a texel, bit-cast decode
//   u8fold   the proposal: four values a texel, texture2D() *is* n/255
//
// Two of the three arms are the engine's own text (matvec_q8_pair); the third
// is the same loop with the decode replaced by the raw fetch, because no such
// format exists in xformat yet.  Every arm is checked against a CPU dot built
// from x_unpack() of the same bytes, so a broken arm is named instead of timed.
//
// build: make -C engine probes/u8act_probe[_pi]
// run:   ./u8act_probe [rows] [cols] [iters]   (default 1536 768 5)
#include "egl_surfaceless.h"
#include "perfcnt.h"
#include "matvec_bench.h"

#include "shaders/shaders.h"
#include "core/xformat.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace std;

// shaders_q4.cpp asks the GPU whether the vertex shader can do integer ops;
// this probe builds no q4 kernel.
bool gpu_q4_shift() { return false; }

static GLuint upload_q8(int rows, int cols, const vector<unsigned char>& bytes) {
    const int tw = cols / 4;
    vector<unsigned char> px((size_t)tw * rows * 4);
    for (size_t i = 0; i < px.size(); ++i) px[i] = bytes[i];
    return mb_texture(tw, rows, px);
}

// The u8-folded stream: four values a texel, each n/255 of a value in [0,1].
static vector<unsigned char> pack_u8(const vector<float>& x) {
    vector<unsigned char> b(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        int q = (int)lrintf(x[i] * 255.0f);
        b[i] = (unsigned char)(q < 0 ? 0 : (q > 255 ? 255 : q));
    }
    return b;
}

static string u8fold_prog(int rows, int cols) {
    const int c4 = cols / 4, r2 = rows / 2;
    char buf[2048];
    snprintf(buf, sizeof buf,
        "precision highp float;uniform sampler2D W,X;uniform float ws;"
        "%s"
        "void main(){int t=int(gl_FragCoord.x);int r0=2*t;int r1=r0+1;"
        "float s0=0.0,s1=0.0;"
        "for(int q=0;q<%d;q++){"
        "vec4 x=texture2D(X,vec2((float(q)+0.5)/float(%d),0.5));"
        "vec4 c=texture2D(W,vec2((float(q)+0.5)/float(%d),(float(r0)+0.5)/float(%d)));"
        "s0+=dot(c*255.0-128.0,x);"
        "c=texture2D(W,vec2((float(q)+0.5)/float(%d),(float(r1)+0.5)/float(%d)));"
        "s1+=dot(c*255.0-128.0,x);}"
        "vec2 p1=q16p(s0),p2=q16p(s1);"
        "gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);}",
        mb_q16_writer().c_str(), c4, c4, c4, rows, c4, rows);
    (void)r2;
    return buf;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int rows = 1536, cols = 768, iters = 5;
    if (argc > 1) rows = atoi(argv[1]);
    if (argc > 2) cols = atoi(argv[2]);
    if (argc > 3) iters = atoi(argv[3]);

    EglSurfaceless e = egl_surfaceless_init(2);
    if (!e.ok()) return 1;
    printf("== u8act_probe ==\nrenderer %s\nversion %s\n%d x %d, iters %d\n",
           (const char*)glGetString(GL_RENDERER), (const char*)glGetString(GL_VERSION),
           rows, cols, iters);
    mb_quad();

    // Weights: q8 bytes, four a texel (c = w + 128).
    vector<unsigned char> wb((size_t)(cols / 4) * rows * 4);
    for (size_t i = 0; i < wb.size(); ++i) wb[i] = (unsigned char)(((i * 37 + 11) % 255));
    GLuint wt = upload_q8(rows, cols, wb);

    // One activation vector, signed in [-0.9, 0.9]; the u8 stream stores it as
    // (x + 1) / 2 so it fits [0,1], and its CPU check uses that same shift.
    vector<float> xv(cols);
    for (int i = 0; i < cols; ++i) xv[i] = 0.9f * sinf((float)i * 0.37f);
    vector<float> xu(cols);
    for (int i = 0; i < cols; ++i) xu[i] = 0.5f * (xv[i] + 1.0f);

    const vector<unsigned char> b16 = x_pack(xv, XFormat::I16_2);
    const vector<unsigned char> b8 = x_pack(xv, XFormat::I8_4);
    const vector<unsigned char> bu = pack_u8(xu);
    GLuint t16 = mb_texture(x_texels(cols, XFormat::I16_2), 1, b16);
    GLuint t8 = mb_texture(x_texels(cols, XFormat::I8_4), 1, b8);
    GLuint tu = mb_texture(cols / 4, 1, bu);

    struct Arm { const char* name; XFormat f; GLuint tex; string text; };
    vector<Arm> arms;
    arms.push_back({"q16pair", XFormat::I16_2, t16, matvec_q8_pair_logits(rows, cols, XFormat::I16_2, false)});
    arms.push_back({"i8_4", XFormat::I8_4, t8, matvec_q8_pair_logits(rows, cols, XFormat::I8_4, false)});
    arms.push_back({"u8fold", XFormat::I8_4, tu, u8fold_prog(rows, cols)});

    // CPU reference per arm, from the same bytes the texture holds.
    auto cpu_dot = [&](const Arm& a, int r) -> double {
        double s = 0;
        for (int j = 0; j < cols; ++j) {
            const int w = (int)wb[(size_t)r * cols + j] - 128;
            double x;
            if (a.name == string("u8fold")) x = (double)bu[(size_t)j] / 255.0;
            else if (a.name == string("i8_4")) x = x_unpack(b8.data(), j, XFormat::I8_4);
            else x = x_unpack(b16.data(), j, XFormat::I16_2);
            s += w * x;
        }
        return s;
    };

    printf("\n%-9s %10s %9s %10s %8s\n", "arm", "ms/draw", "ns/MAC", "vs q16", "err");
    double base = 0;
    for (size_t i = 0; i < arms.size(); ++i) {
        if (getenv("U8ACT_DBG"))
            printf("dbg text[%s] len=%zu head=%.300s\n", arms[i].name, arms[i].text.size(),
                   arms[i].text.c_str());
        GLuint prog = mb_program(arms[i].text);
        if (!prog) return 1;
        MbTarget out = mb_target(rows / 2, 1);
        const float ws = 1.0f / 1024.0f;
        glUseProgram(prog);
        glUniform1f(glGetUniformLocation(prog, "ws"), ws);
        glUniform1i(glGetUniformLocation(prog, "W"), 0);
        glUniform1i(glGetUniformLocation(prog, "W1"), 0);
        glUniform1i(glGetUniformLocation(prog, "X"), 1);
        glUniform1i(glGetUniformLocation(prog, "W2"), 1);
        const double ms = mb_time(prog, {wt, arms[i].tex}, out, rows / 2, 1, iters);
        vector<unsigned char> px = mb_read(out);
        if (getenv("U8ACT_DBG"))
            printf("dbg %s px=%d,%d,%d,%d cpu0=%.2f gpu0=%.2f loc_ws=%d\n", arms[i].name,
                   px[0], px[1], px[2], px[3], cpu_dot(arms[i], 0),
                   mb_q16(px.data(), ws), glGetUniformLocation(prog, "ws"));
        // Worst relative error over the first eight rows, against the CPU dot.
        double err = 0;
        for (int r = 0; r < 8; ++r) {
            const double gpu = mb_q16(&px[(size_t)(r / 2) * 4 + (r & 1) * 2], ws);
            const double cpu = cpu_dot(arms[i], r);
            const double denom = fabs(cpu) > 1e-3 ? fabs(cpu) : 1e-3;
            err = std::max(err, fabs(gpu - cpu) / denom);
        }
        if (i == 0) base = ms;
        const double macs = (double)rows * cols;
        printf("%-9s %10.3f %9.3f %9.2fx %8.2e\n", arms[i].name, ms,
               ms * 1e6 / macs, base / ms, err);
        glDeleteFramebuffers(1, &out.fbo);
        glDeleteTextures(1, &out.tex);
    }
    printf("\nerr is the worst relative error over rows 0-7 (q16 output step is ws = 1/4).\n");
    return 0;
}