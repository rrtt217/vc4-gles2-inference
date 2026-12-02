// Is an indirect uniform read cheaper than a texture fetch plus a q16 decode?
//
// The design record proposes raw f32 for the small vectors (the rope table, the
// qk-norm scale) on the grounds that a uniform read is one instruction with no
// TMU latency and no format conversion.  Mesa reaches that path through
// vc4_program.c:97 indirect_uniform_load, so it exists -- but whether it is one
// instruction or a clamp-then-compare fallback decides whether the idea is
// worth anything.
//
//   U  uniform float u[N], read at a dynamic index
//   T  the same N values in a texture, read with the engine's q16 decode
//
// Both arms read eight values a fragment and accumulate them with the same
// arithmetic, so the difference is the fetch.  N sweeps 16..128 because the
// uniform stream resets above its window (vc4_qir_emit_uniform_stream_resets),
// and the reset is where a bigger table would start to cost.
//
// The dynamic index needs ESSL 3.00: GLSL ES 1.00 will not index a uniform
// array with a non-constant expression in a fragment shader.  vc4 grants 3.00,
// so the context is created at ES3 and the shaders say "#version 300 es".
//
// build: make -C engine probes/uniform_indirect_probe[_pi]
// run:   ./uniform_indirect_probe [fragments] [iters]
#include "egl_surfaceless.h"
#include "matvec_bench.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace std;

bool gpu_q4_shift() { return false; }


// A 300 es program: the bench helper's vertex shader is ESSL 1.00 and the two
// stages of one program must agree on the version.
static GLuint prog_es3(const string& fs) {
    const char* vs = "#version 300 es\nin vec2 p;void main(){gl_Position=vec4(p,0.,1.);}";
    GLuint v = mb_compile(GL_VERTEX_SHADER, vs);
    GLuint f = mb_compile(GL_FRAGMENT_SHADER, fs);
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
        printf("LINK FAIL: %s\\n", log);
        return 0;
    }
    return p;
}

static string arm_u(int n) {
    string s = "#version 300 es\nprecision highp float;\n";
    s += "uniform float u[" + to_string(n) + "];\nout vec4 fragColor;\n";
    s += "void main(){int i=int(gl_FragCoord.x)&" + to_string(n - 1) + ";float s=0.0;";
    s += "for(int j=0;j<8;j++){s+=u[(i+j)&" + to_string(n - 1) + "];}";
    s += "fragColor=vec4(s*0.125,0.0,0.0,1.0);}\n";
    return s;
}

static string arm_t(int n) {
    string s = "#version 300 es\nprecision highp float;\n";
    s += "uniform sampler2D X;uniform float ws;\nout vec4 fragColor;\n";
    // The engine's q16 pair decode: two bytes, high then low, scaled by ws.
    s += "void main(){int i=int(gl_FragCoord.x)&" + to_string(n - 1) + ";float s=0.0;";
    s += "for(int j=0;j<8;j++){int k=(i+j)&" + to_string(n - 1) + ";";
    s += "vec2 c=texture2D(X,vec2((float(k)+0.5)/float(" + to_string(n) + "),0.5)).rg;";
    s += "float v=(c.r*256.0+c.g)*ws;s+=v*4096.0;}";
    s += "fragColor=vec4(s*0.125,0.0,0.0,1.0);}\n";
    return s;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int frags = 262144, iters = 5;
    if (argc > 1) frags = atoi(argv[1]);
    if (argc > 2) iters = atoi(argv[2]);

    // The dynamic uniform index is ESSL 3.00 only; the overrides below are what
    // the engine itself sets (gpu_gl.cpp:165) so the context matches.
    setenv("MESA_GLES_VERSION_OVERRIDE", "3.0", 0);
    setenv("MESA_GLSL_VERSION_OVERRIDE", "300", 0);
    EglSurfaceless e = egl_surfaceless_init(3);
    if (!e.ok()) return 1;
    printf("== uniform_indirect_probe ==\nrenderer %s\n%d fragments, iters %d\n",
           (const char*)glGetString(GL_RENDERER), frags, iters);
    mb_quad();

    const int sizes[] = {16, 32, 64, 128};
    printf("\n%-5s %-10s %10s %10s %10s %8s\n", "N", "arm", "ms/draw", "ns/frag", "vs other", "check");
    for (int si = 0; si < 4; ++si) {
        const int n = sizes[si];
        vector<float> vals((size_t)n);
        for (int i = 0; i < n; ++i) vals[i] = 0.5f + 0.001f * (float)i;
        // The texture holds the same values as q16 pairs, so both arms read the
        // same numbers: the decode is what arm T pays and arm U does not.
        vector<unsigned char> q((size_t)n * 4, 0);
        const float ws = 1.0f / 4096.0f;
        for (int i = 0; i < n; ++i) {
            int v = (int)(vals[i] * 4096.0f + 0.5f);
            if (v < 0) v += 65536;
            q[(size_t)i * 4 + 0] = (unsigned char)(v / 256);
            q[(size_t)i * 4 + 1] = (unsigned char)(v % 256);
        }
        GLuint tex = mb_texture(n, 1, q);
        double ms_u = 0, ms_t = 0;
        for (int arm = 0; arm < 2; ++arm) {
            const string text = arm ? arm_t(n) : arm_u(n);
            GLuint prog = prog_es3(text);
            if (!prog) { printf("%-5d %-10s compile failed\n", n, arm ? "T texture" : "U uniform"); return 1; }
            glUseProgram(prog);
            if (arm == 0) {
                glUniform1fv(glGetUniformLocation(prog, "u"), n, vals.data());
            } else {
                glUniform1f(glGetUniformLocation(prog, "ws"), ws);
                glUniform1i(glGetUniformLocation(prog, "X"), 0);
            }
            const int W = 1024, H = frags / W;
            MbTarget out = mb_target(W, H);
            const double ms = mb_time(prog, {tex}, out, W, H, iters);
            vector<unsigned char> px = mb_read(out);
            unsigned sum = 0;
            for (size_t k = 0; k < px.size(); k += 4) sum += px[k];
            if (arm == 0) ms_u = ms; else ms_t = ms;
            printf("%-5d %-10s %10.4f %10.3f %9s  %08x\n", n, arm ? "T texture" : "U uniform", ms,
                   ms * 1e6 / frags, "", sum);
            glDeleteFramebuffers(1, &out.fbo);
            glDeleteTextures(1, &out.tex);
        }
        printf("%-5d %-10s %10.4f %10.3f %8.2fx\n", n, "T/U", ms_t - ms_u, (ms_t - ms_u) * 1e6 / frags,
               ms_u > 0 ? ms_t / ms_u : 0.0);
        glDeleteTextures(1, &tex);
    }
    printf("\nU faster than T means the indirect uniform read is real; equal means it is not.\n");
    return 0;
}