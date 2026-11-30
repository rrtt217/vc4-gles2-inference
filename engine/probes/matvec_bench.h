// The harness the matvec-body probes share: context, program, target, upload,
// a timed loop and a readback.  It decides nothing -- each probe owns its arms.
#pragma once

#include <GLES2/gl2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using std::string;
using std::vector;
using MbClock = std::chrono::steady_clock;

static inline double mb_ms(MbClock::time_point t) {
    return std::chrono::duration<double, std::milli>(MbClock::now() - t).count();
}

static inline GLuint mb_compile(GLenum type, const string& src) {
    GLuint s = glCreateShader(type);
    const char* p = src.c_str();
    glShaderSource(s, 1, &p, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[8192] = {0};
        glGetShaderInfoLog(s, sizeof(log) - 1, nullptr, log);
        printf("SHADER FAIL: %s\n", log);
        return 0;
    }
    return s;
}

static inline GLuint mb_program(const string& fs) {
    const char* vs = "attribute vec2 p; void main(){gl_Position=vec4(p,0.,1.);}";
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
        printf("LINK FAIL: %s\n", log);
        return 0;
    }
    return p;
}

struct MbTarget { GLuint tex = 0, fbo = 0; int w = 0, h = 0; };

static inline MbTarget mb_target(int w, int h) {
    MbTarget t;
    t.w = w; t.h = h;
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
        printf("FBO incomplete %dx%d\n", w, h);
    return t;
}

static inline GLuint mb_texture(int w, int h, const vector<unsigned char>& px) {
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

static inline void mb_quad() {
    const float tri[6] = {-1, -1, 3, -1, -1, 3};
    GLuint vb = 0;
    glGenBuffers(1, &vb);
    glBindBuffer(GL_ARRAY_BUFFER, vb);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
}

static inline vector<unsigned char> mb_read(MbTarget& t) {
    vector<unsigned char> px((size_t)t.w * t.h * 4, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glFinish();
    glReadPixels(0, 0, t.w, t.h, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
    return px;
}

// Median of `runs` timed loops of `iters` draws, after one discarded draw.
static inline double mb_time(GLuint prog, const vector<GLuint>& inputs, MbTarget& out,
                             int vw, int vh, int iters, int runs = 3) {
    glBindFramebuffer(GL_FRAMEBUFFER, out.fbo);
    glViewport(0, 0, vw, vh);
    glUseProgram(prog);
    for (size_t i = 0; i < inputs.size(); ++i) {
        glActiveTexture(GL_TEXTURE0 + (GLenum)i);
        glBindTexture(GL_TEXTURE_2D, inputs[i]);
    }
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();
    vector<double> ms;
    for (int r = 0; r < runs; ++r) {
        glFinish();
        auto t0 = MbClock::now();
        for (int i = 0; i < iters; ++i) glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();
        ms.push_back(mb_ms(t0) / iters);
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

// The engine's q16 output encoding (x_st2q / enc16).
static inline double mb_q16(const unsigned char* p, float ws) {
    const double u = p[0] * 256.0 + p[1];
    const double v = u >= 32768.0 ? u - 65536.0 : u;
    return v / (ws * 256.0);
}

static inline string mb_q16_writer() {
    return "vec2 q16p(float s){float v=clamp(floor(s*ws*256.0+0.5),-32768.0,32767.0);"
           "if(v<0.0)v+=65536.0;float hi=floor(v/256.0);return vec2(hi,v-hi*256.0)/255.0;}\n";
}