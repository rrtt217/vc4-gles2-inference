// I8_4 (int8 activation) on this driver: the two conversion functions, byte
// by byte.  Step 1 of the VC4 fix: measure, do not guess.
//
//   make -C engine probes/i8fmt_probe        (host)
//   make -C engine probes/i8fmt_probe_pi CROSS_SYSROOT=...  (board)
//
// WRITE  b -> stored(b): render f = b/255 into an RGBA8 target, read the bytes
//        back.  Tells whether the float->RGBA8 conversion is round, floor, trunc
//        or piecewise.
// READ   b -> sampled(b): upload a byte ramp as a texture (no FBO involved),
//        sample it, and write c*255 back with 16-bit precision (hi/lo in two
//        channels) so the float shape is visible, not just its rounded byte.
#include "egl_surfaceless.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

static const char* VS =
    "attribute vec2 p;varying vec2 uv;"
    "void main(){uv=p*0.5+0.5;gl_Position=vec4(p,0.0,1.0);}";

// f = b/255, straight from gl_FragCoord.x
static const char* FS_WRITE =
    "precision highp float;void main(){"
    "float b=floor(gl_FragCoord.x);"         // gl_FragCoord.x is 0.5,1.5,...
    "gl_FragColor=vec4(b/255.0,0.0,0.0,1.0);}";

// sample the uploaded ramp, output c*255*256 as (hi,lo) bytes
static const char* FS_READ =
    "precision highp float;varying vec2 uv;uniform sampler2D T;void main(){"
    "float i=floor(uv.x*256.0);"
    "float c=texture2D(T,vec2((i+0.5)/256.0,0.5)).r;"
    "float v=floor(c*65280.0+0.5);"          // c*255*256
    "float hi=floor(v/256.0);float lo=v-hi*256.0;"
    "gl_FragColor=vec4(hi/255.0,lo/255.0,0.0,1.0);}";

static GLuint mk(const char* fs) {
    GLuint v = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(v, 1, &VS, nullptr); glCompileShader(v);
    GLuint f = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(f, 1, &fs, nullptr); glCompileShader(f);
    GLint ok = 0; glGetShaderiv(f, GL_COMPILE_STATUS, &ok);
    if (!ok) { char log[2048]; GLsizei n = 0; glGetShaderInfoLog(f, 2048, &n, log);
               printf("compile failed: %.*s\n", (int)n, log); exit(2); }
    GLuint p = glCreateProgram(); glAttachShader(p, v); glAttachShader(p, f);
    glBindAttribLocation(p, 0, "p"); glLinkProgram(p);
    return p;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    EglSurfaceless egl = egl_surfaceless_init(2);
    if (!egl.ok()) { printf("no context\n"); return 1; }
    printf("# renderer: %s\n", (const char*)glGetString(GL_RENDERER));
    printf("# version : %s\n", (const char*)glGetString(GL_VERSION));

    GLuint quad = 0; glGenBuffers(1, &quad); glBindBuffer(GL_ARRAY_BUFFER, quad);
    const float P[6] = {-1,-1, 3,-1, -1,3};
    glBufferData(GL_ARRAY_BUFFER, sizeof(P), P, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);

    // ---------- WRITE ----------
    GLuint t = 0; glGenTextures(1, &t); glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 256, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    GLuint fbo = 0; glGenFramebuffers(1, &fbo); glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        printf("# fbo incomplete\n"); return 1;
    }
    GLuint pw = mk(FS_WRITE);
    glUseProgram(pw); glViewport(0, 0, 256, 1);
    glDrawArrays(GL_TRIANGLES, 0, 3); glFinish();
    std::vector<unsigned char> st(256 * 4);
    glReadPixels(0, 0, 256, 1, GL_RGBA, GL_UNSIGNED_BYTE, st.data());
    printf("# WRITE b -> stored(b)  (f=b/255 through RGBA8)\n");
    for (int b = 0; b < 256; ++b) printf("W %3d %3d\n", b, st[b*4]);

    // ---------- READ ----------
    std::vector<unsigned char> ramp(256 * 4);
    for (int b = 0; b < 256; ++b) { ramp[b*4] = (unsigned char)b; ramp[b*4+3] = 255; }
    GLuint ts = 0; glGenTextures(1, &ts); glBindTexture(GL_TEXTURE_2D, ts);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 256, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, ramp.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    GLuint to = 0; glGenTextures(1, &to); glBindTexture(GL_TEXTURE_2D, to);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 256, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, to, 0);
    GLuint pr = mk(FS_READ);
    glUseProgram(pr);
    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, ts);
    glUniform1i(glGetUniformLocation(pr, "T"), 0);
    glDrawArrays(GL_TRIANGLES, 0, 3); glFinish();
    std::vector<unsigned char> sm(256 * 4);
    glReadPixels(0, 0, 256, 1, GL_RGBA, GL_UNSIGNED_BYTE, sm.data());
    printf("# READ  b -> sampled(b)*255*256 as v; c255 = v/256\n");
    for (int b = 0; b < 256; ++b) {
        const int v = (int)sm[b*4] * 256 + (int)sm[b*4+1];
        printf("R %3d %5d %10.6f\n", b, v, v / 256.0);
    }
    return 0;
}

