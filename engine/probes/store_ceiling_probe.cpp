// Can one fragment produce more than four bytes of output on VC4 -- and if
// not, which hardware fact and which driver line enforce it?
//
// Every optimisation this project has closed (four rows a fragment, four
// weight lanes on qkv, P>2 in a prefill fragment, the u8 swiglu store) died on
// "one fragment writes one RGBA8 texel".  This probe exhausts the routes that
// could contradict that, on the board, with the ES3 context the engine asks
// for (MESA_GLES_VERSION_OVERRIDE=3.0 + an ES3 renderable/config, gpu_gl.cpp):
//
//   limits    every GL_MAX_* the question names, plus the full extension list
//   mrt       two colour attachments: attach, completeness, glDrawBuffers(2),
//             an ESSL 3.00 program with layout(location=0/1) out vec4, an
//             ESSL 1.00 program with gl_FragData[1] (with and without
//             GL_EXT_draw_buffers), then a draw and a readback of both
//             attachments -- what compiles, what links, what draws, what lands
//   formats   render into RGBA8 / RGB565 / RGBA4444 / RGB5_A1 / RGB8 /
//             SRGB8_ALPHA8 / R8 / RG8 / RGB10_A2 / RGBA16F / RGBA32F /
//             R11F_G11F_B10F, texture and renderbuffer, and report creation,
//             completeness, the draw, glGetError and the bytes that land
//   msaa      4x RGBA8 renderbuffer: is there per-sample storage, and what
//             does a resolve give back (bytes a fragment)
//   viewport  GL_MAX_VIEWPORTS, glViewportIndexedf, two regions in two draws,
//             and two regions in one draw (a gl_FragCoord branch)
//   mask      glColorMask RG then BA in two passes, readback, and what the
//             driver lowers a mask to (vc4_nir_lower_blend.c)
//   fetch     GL_EXT_shader_framebuffer_fetch: is it advertised, does
//             gl_LastFragData[0] compile in 1.00 and in 3.00, and does a
//             read-modify-write of the fragment's own texel work
//   depth     gl_FragDepth: a second, 24-bit channel out of the same fragment
//
// Nothing here changes the engine: a probe is a probe.  The shader text is
// deliberately trivial so a QPU listing (VC4_DEBUG=qpu) is about the *store*,
// not the arithmetic.
//
//   build: make -C engine probes/store_ceiling_probe[_pi]
//   run:   ./store_ceiling_probe [--ctx es2|es3] [--only limits,mrt,...]
//          VC4_DEBUG=qpu ./store_ceiling_probe --only mrt 2> qpu.txt
//
// The ES3 context is the one the engine asks for, and it is not what vc4
// advertises on its own (eglinfo -B: "OpenGL ES 2.0"); --ctx es3 sets the two
// Mesa overrides gpu_gl.cpp sets and requests an ES3 config/context, and the
// probe prints which context it actually got.

#include "egl_surfaceless.h"

#include <GLES2/gl2.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace std;

// ---- constants the ES2 headers do not carry ------------------------------
#ifndef GL_MAX_DRAW_BUFFERS
#define GL_MAX_DRAW_BUFFERS 0x8824
#endif
#ifndef GL_MAX_COLOR_ATTACHMENTS
#define GL_MAX_COLOR_ATTACHMENTS 0x8CDF
#endif
#ifndef GL_MAX_VIEWPORTS
#define GL_MAX_VIEWPORTS 0x825B
#endif
#ifndef GL_MAX_RENDERBUFFER_SIZE
#define GL_MAX_RENDERBUFFER_SIZE 0x84E8
#endif
#ifndef GL_MAX_FRAGMENT_UNIFORM_VECTORS
#define GL_MAX_FRAGMENT_UNIFORM_VECTORS 0x8DFD
#endif
#ifndef GL_MAX_VARYING_VECTORS
#define GL_MAX_VARYING_VECTORS 0x8DFC
#endif
#ifndef GL_MAX_VERTEX_ATTRIBS
#define GL_MAX_VERTEX_ATTRIBS 0x8869
#endif
#ifndef GL_MAX_TEXTURE_IMAGE_UNITS
#define GL_MAX_TEXTURE_IMAGE_UNITS 0x8872
#endif
#ifndef GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS
#define GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS 0x8B4C
#endif
#ifndef GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS
#define GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS 0x8B4D
#endif
#ifndef GL_MAX_SAMPLES
#define GL_MAX_SAMPLES 0x8D57
#endif
#ifndef GL_NUM_EXTENSIONS
#define GL_NUM_EXTENSIONS 0x821D
#endif
#ifndef GL_COLOR_ATTACHMENT1
#define GL_COLOR_ATTACHMENT1 0x8CE1
#endif
#ifndef GL_COLOR_ATTACHMENT2
#define GL_COLOR_ATTACHMENT2 0x8CE2
#endif
#ifndef GL_FRAMEBUFFER
#define GL_FRAMEBUFFER 0x8D40
#endif
#ifndef GL_RENDERBUFFER
#define GL_RENDERBUFFER 0x8D41
#endif
#ifndef GL_RGBA8
#define GL_RGBA8 0x8058
#endif
#ifndef GL_RGB8
#define GL_RGB8 0x8051
#endif
#ifndef GL_R8
#define GL_R8 0x8229
#endif
#ifndef GL_RG8
#define GL_RG8 0x822B
#endif
#ifndef GL_SRGB8_ALPHA8
#define GL_SRGB8_ALPHA8 0x8C43
#endif
#ifndef GL_RGBA16F
#define GL_RGBA16F 0x881A
#endif
#ifndef GL_RGBA32F
#define GL_RGBA32F 0x8814
#endif
#ifndef GL_R11F_G11F_B10F
#define GL_R11F_G11F_B10F 0x8C3A
#endif
#ifndef GL_RGB10_A2
#define GL_RGB10_A2 0x8059
#endif
#ifndef GL_DEPTH_COMPONENT24
#define GL_DEPTH_COMPONENT24 0x81A6
#endif
#ifndef GL_DEPTH_COMPONENT16
#define GL_DEPTH_COMPONENT16 0x81A5
#endif
#ifndef GL_DEPTH_STENCIL
#define GL_DEPTH_STENCIL 0x84F9
#endif
#ifndef GL_UNSIGNED_INT_24_8
#define GL_UNSIGNED_INT_24_8 0x84FA
#endif
#ifndef GL_HALF_FLOAT
#define GL_HALF_FLOAT 0x140B
#endif
#ifndef GL_UNSIGNED_INT_2_10_10_10_REV
#define GL_UNSIGNED_INT_2_10_10_10_REV 0x8368
#endif
#ifndef GL_UNSIGNED_INT_10F_11F_11F_REV
#define GL_UNSIGNED_INT_10F_11F_11F_REV 0x8C3B
#endif
#ifndef GL_RED
#define GL_RED 0x1903
#endif
#ifndef GL_RG
#define GL_RG 0x8227
#endif
#ifndef GL_READ_FRAMEBUFFER
#define GL_READ_FRAMEBUFFER 0x8CA8
#endif
#ifndef GL_DRAW_FRAMEBUFFER
#define GL_DRAW_FRAMEBUFFER 0x8CA9
#endif

typedef void (GL_APIENTRY *PFN_DRAWBUFFERS)(GLsizei, const GLenum*);
typedef void (GL_APIENTRY *PFN_READBUFFER)(GLenum);
typedef void (GL_APIENTRY *PFN_RENDERBUFFERSTORAGEMULTISAMPLE)(GLenum, GLsizei, GLenum, GLsizei, GLsizei);
typedef void (GL_APIENTRY *PFN_VIEWPORTINDEXEDF)(GLuint, GLfloat, GLfloat, GLfloat, GLfloat);
typedef const GLubyte* (GL_APIENTRY *PFN_GETSTRINGI)(GLenum, GLuint);
typedef void (GL_APIENTRY *PFN_BLITFRAMEBUFFER)(GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum);

static PFN_DRAWBUFFERS p_draw_buffers = nullptr;
static PFN_READBUFFER p_read_buffer = nullptr;
static PFN_RENDERBUFFERSTORAGEMULTISAMPLE p_rb_ms = nullptr;
static PFN_VIEWPORTINDEXEDF p_viewport_indexedf = nullptr;
static PFN_GETSTRINGI p_get_string_i = nullptr;
static PFN_BLITFRAMEBUFFER p_blit = nullptr;

static int g_fail = 0;

// One glGetError, printed when set.  Every call site names the step, because
// "GL_INVALID_OPERATION" without the step is how a driver question turns into
// a guess.
static void err(const char* step) {
    GLenum e = glGetError();
    if (e != GL_NO_ERROR) {
        printf("    glGetError after %s: 0x%04x\n", step, (unsigned) e);
        g_fail++;
    }
}

static const char* err_name(GLenum e) {
    switch (e) {
    case GL_NO_ERROR: return "NO_ERROR";
    case GL_INVALID_ENUM: return "INVALID_ENUM";
    case GL_INVALID_VALUE: return "INVALID_VALUE";
    case GL_INVALID_OPERATION: return "INVALID_OPERATION";
    case GL_INVALID_FRAMEBUFFER_OPERATION: return "INVALID_FRAMEBUFFER_OPERATION";
    case GL_OUT_OF_MEMORY: return "OUT_OF_MEMORY";
    default: return "?";
    }
}

static const char* fbo_name(GLenum s) {
    switch (s) {
    case GL_FRAMEBUFFER_COMPLETE: return "COMPLETE";
    case GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT: return "INCOMPLETE_ATTACHMENT";
    case GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT: return "INCOMPLETE_MISSING_ATTACHMENT";
    case GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS: return "INCOMPLETE_DIMENSIONS";
    case GL_FRAMEBUFFER_UNSUPPORTED: return "UNSUPPORTED";
    default: return "other";
    }
}
// ---- shader plumbing ------------------------------------------------------

struct Prog {
    GLuint p = 0;
    GLint ok = 0;
    string log;
};

static Prog build(const char* fs, const char* vs_extra = nullptr) {
    Prog r;
    const char* vs_src =
        "attribute vec2 a_pos;void main(){gl_Position=vec4(a_pos,0.0,1.0);}";
    (void) vs_extra;
    GLuint v = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(v, 1, &vs_src, nullptr);
    glCompileShader(v);
    GLint vok = 0;
    glGetShaderiv(v, GL_COMPILE_STATUS, &vok);
    if (!vok) {
        char b[2048] = {0};
        glGetShaderInfoLog(v, sizeof b - 1, nullptr, b);
        r.log += string("vs: ") + b + " ";
    }
    GLuint f = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(f, 1, &fs, nullptr);
    glCompileShader(f);
    GLint fok = 0;
    glGetShaderiv(f, GL_COMPILE_STATUS, &fok);
    if (!fok) {
        char b[4096] = {0};
        glGetShaderInfoLog(f, sizeof b - 1, nullptr, b);
        r.log += string("fs: ") + b;
    }
    r.ok = vok && fok;
    if (r.ok) {
        r.p = glCreateProgram();
        glAttachShader(r.p, v);
        glAttachShader(r.p, f);
        glBindAttribLocation(r.p, 0, "a_pos");
        glLinkProgram(r.p);
        GLint lok = 0;
        glGetProgramiv(r.p, GL_LINK_STATUS, &lok);
        if (!lok) {
            char b[4096] = {0};
            glGetProgramInfoLog(r.p, sizeof b - 1, nullptr, b);
            r.log += string("link: ") + b;
            r.ok = 0;
        }
    }
    glDeleteShader(v);
    glDeleteShader(f);
    if (!r.ok) printf("    shader refused: %s\n", r.log.c_str());
    return r;
}

// The same plumbing with a #version 300 es vertex shader, for the ESSL 3.00
// programs: a 3.00 fragment shader cannot be paired with a 1.00 vertex shader.
static Prog build_es3(const char* fs) {
    Prog r;
    const char* vs_src =
        "#version 300 es\nin vec2 a_pos;void main(){gl_Position=vec4(a_pos,0.0,1.0);}";
    GLuint v = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(v, 1, &vs_src, nullptr);
    glCompileShader(v);
    GLint vok = 0;
    glGetShaderiv(v, GL_COMPILE_STATUS, &vok);
    GLuint f = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(f, 1, &fs, nullptr);
    glCompileShader(f);
    GLint fok = 0;
    glGetShaderiv(f, GL_COMPILE_STATUS, &fok);
    if (!fok) {
        char b[4096] = {0};
        glGetShaderInfoLog(f, sizeof b - 1, nullptr, b);
        r.log = b;
    }
    r.ok = vok && fok;
    if (r.ok) {
        r.p = glCreateProgram();
        glAttachShader(r.p, v);
        glAttachShader(r.p, f);
        glBindAttribLocation(r.p, 0, "a_pos");
        glLinkProgram(r.p);
        GLint lok = 0;
        glGetProgramiv(r.p, GL_LINK_STATUS, &lok);
        if (!lok) {
            char b[4096] = {0};
            glGetProgramInfoLog(r.p, sizeof b - 1, nullptr, b);
            r.log += b;
            r.ok = 0;
        }
    }
    glDeleteShader(v);
    glDeleteShader(f);
    if (!r.ok) printf("    shader refused: %s\n", r.log.c_str());
    return r;
}

// A full-target pair of triangles.  The vertex data is clip space, so the
// viewport is the only thing that decides where it lands.
static GLuint g_quad_vbo = 0;
static void quad_init() {
    static const float verts[12] = { -1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1 };
    glGenBuffers(1, &g_quad_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, g_quad_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof verts, verts, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, (const void*) 0);
}

static void draw_quad() { glDrawArrays(GL_TRIANGLES, 0, 6); }

// ---- render targets -------------------------------------------------------

struct Target {
    GLuint fbo = 0;
    GLuint tex = 0;       // colour texture (0 when a renderbuffer is used)
    GLuint rb = 0;        // colour renderbuffer
    int w = 0, h = 0;
    GLenum internal = 0;
    int cpp = 0;          // bytes a texel of this target's storage is
};

static GLuint make_fbo() {
    GLuint f = 0;
    glGenFramebuffers(1, &f);
    return f;
}

// One colour texture target, attached to COLOR_ATTACHMENT0.
static Target make_tex_target(GLenum internal, GLenum format, GLenum type,
                              int w, int h, int cpp) {
    Target t;
    t.w = w; t.h = h; t.internal = internal; t.cpp = cpp;
    glGenTextures(1, &t.tex);
    glBindTexture(GL_TEXTURE_2D, t.tex);
    glTexImage2D(GL_TEXTURE_2D, 0, internal, w, h, 0, format, type, nullptr);
    GLenum e = glGetError();
    if (e != GL_NO_ERROR) {
        printf("    texImage2D 0x%04x: %s\n", internal, err_name(e));
        g_fail++;
    }
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    t.fbo = make_fbo();
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.tex, 0);
    return t;
}

static Target make_rb_target(GLenum internal, int w, int h, int cpp, int samples = 0) {
    Target t;
    t.w = w; t.h = h; t.internal = internal; t.cpp = cpp;
    glGenRenderbuffers(1, &t.rb);
    glBindRenderbuffer(GL_RENDERBUFFER, t.rb);
    if (samples > 1 && p_rb_ms)
        p_rb_ms(GL_RENDERBUFFER, samples, internal, w, h);
    else
        glRenderbufferStorage(GL_RENDERBUFFER, internal, w, h);
    err("renderbufferStorage");
    t.fbo = make_fbo();
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, t.rb);
    return t;
}

// RGBA8 readback of a rectangle.  glReadPixels is the only channel the app has
// from the tile buffer to memory, so every "bytes landed" claim is one of these.
static bool g_es3;
static vector<unsigned char> read_rgba8(int w, int h, GLenum attachment = GL_COLOR_ATTACHMENT0) {
    if (p_read_buffer && g_es3) {
        p_read_buffer(attachment);
        GLenum e = glGetError();
        if (e != GL_NO_ERROR)
            printf("    glReadBuffer(0x%04x): %s\n", attachment, err_name(e));
    }
    vector<unsigned char> buf((size_t) w * h * 4, 0);
    glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, buf.data());
    err("glReadPixels");
    return buf;
}

// How many of the four bytes of pixel 0 differ between two readbacks, and the
// pixel's value -- the "bytes a fragment lands" number, printed as bytes.
static void report_pixel(const char* what, const vector<unsigned char>& a,
                         const vector<unsigned char>& b) {
    if (a.empty() || b.empty()) { printf("    %s: no readback\n", what); return; }
    int changed = 0;
    for (size_t i = 0; i < 4 && i < a.size(); i++)
        if (a[i] != b[i]) changed++;
    printf("    %s: before %02x %02x %02x %02x  after %02x %02x %02x %02x  bytes changed %d\n",
           what, a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], changed);
}

static void clear_target(float r, float g, float b, float a) {
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glClearColor(r, g, b, a);
    glClear(GL_COLOR_BUFFER_BIT);
}

// ---- 1. the limits, printed ----------------------------------------------

static void section_limits(bool es3) {
    printf("\n== limits (%s context) ==\n", es3 ? "ES3" : "ES2");
    printf("  GL_VENDOR    %s\n", (const char*) glGetString(GL_VENDOR));
    printf("  GL_RENDERER  %s\n", (const char*) glGetString(GL_RENDERER));
    printf("  GL_VERSION   %s\n", (const char*) glGetString(GL_VERSION));
    printf("  GLSL         %s\n", (const char*) glGetString(GL_SHADING_LANGUAGE_VERSION));
    struct Q { const char* name; GLenum e; int es3_only; };
    static const Q qs[] = {
        {"GL_MAX_DRAW_BUFFERS", GL_MAX_DRAW_BUFFERS, 1},
        {"GL_MAX_COLOR_ATTACHMENTS", GL_MAX_COLOR_ATTACHMENTS, 1},
        {"GL_MAX_VIEWPORTS", GL_MAX_VIEWPORTS, 1},
        {"GL_MAX_TEXTURE_SIZE", GL_MAX_TEXTURE_SIZE, 0},
        {"GL_MAX_RENDERBUFFER_SIZE", GL_MAX_RENDERBUFFER_SIZE, 0},
        {"GL_MAX_FRAGMENT_UNIFORM_VECTORS", GL_MAX_FRAGMENT_UNIFORM_VECTORS, 1},
        {"GL_MAX_VARYING_VECTORS", GL_MAX_VARYING_VECTORS, 1},
        {"GL_MAX_VERTEX_ATTRIBS", GL_MAX_VERTEX_ATTRIBS, 0},
        {"GL_MAX_TEXTURE_IMAGE_UNITS", GL_MAX_TEXTURE_IMAGE_UNITS, 0},
        {"GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS", GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS, 0},
        {"GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS", GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS, 0},
        {"GL_MAX_SAMPLES", GL_MAX_SAMPLES, 1},
        {"GL_NUM_EXTENSIONS", GL_NUM_EXTENSIONS, 1},
    };
    while (glGetError() != GL_NO_ERROR) {}
    for (const Q& q : qs) {
        GLint v = -12345;
        glGetIntegerv(q.e, &v);
        GLenum e = glGetError();
        if (e != GL_NO_ERROR)
            printf("  %-36s (0x%04x) -- %s\n", q.name, (unsigned) q.e, err_name(e));
        else
            printf("  %-36s %d\n", q.name, (int) v);
    }
    printf("  extensions:\n");
    if (es3 && p_get_string_i) {
        GLint n = 0;
        glGetIntegerv(GL_NUM_EXTENSIONS, &n);
        for (int i = 0; i < n; i++)
            printf("    %s\n", (const char*) p_get_string_i(GL_EXTENSIONS, (GLuint) i));
    } else {
        const char* s = (const char*) glGetString(GL_EXTENSIONS);
        string all = s ? s : "";
        size_t i = 0;
        while (i < all.size()) {
            size_t j = all.find(' ', i);
            if (j == string::npos) j = all.size();
            printf("    %s\n", all.substr(i, j - i).c_str());
            i = j + 1;
        }
    }
    const char* fbs[] = {"GL_EXT_shader_framebuffer_fetch", "GL_ARM_shader_framebuffer_fetch",
                         "GL_BRCM_shader_framebuffer_fetch", "GL_EXT_draw_buffers",
                         "GL_EXT_color_buffer_half_float", "GL_EXT_color_buffer_float",
                         "GL_EXT_sRGB", "GL_EXT_multisampled_render_to_texture",
                         "GL_EXT_frag_depth", "GL_OES_texture_half_float",
                         "GL_EXT_texture_rg", "GL_OES_texture_float"};
    printf("  named:\n");
    for (const char* n : fbs) {
        const char* e = (const char*) glGetString(GL_EXTENSIONS);
        bool has = false;
        if (es3 && p_get_string_i) {
            GLint cnt = 0;
            glGetIntegerv(GL_NUM_EXTENSIONS, &cnt);
            for (int i = 0; i < cnt && !has; i++)
                has = strcmp((const char*) p_get_string_i(GL_EXTENSIONS, (GLuint) i), n) == 0;
        } else if (e) {
            has = strstr(e, n) != nullptr;
        }
        printf("    %-44s %s\n", n, has ? "yes" : "no");
    }
}
// ---- 2. more than one colour attachment -----------------------------------

static void section_mrt(bool es3) {
    (void) es3;
    printf("\n== multiple render targets ==\n");
    while (glGetError() != GL_NO_ERROR) {}
    GLint maxdb = 0, maxca = 0;
    glGetIntegerv(GL_MAX_DRAW_BUFFERS, &maxdb);
    glGetIntegerv(GL_MAX_COLOR_ATTACHMENTS, &maxca);
    err("GL_MAX_DRAW_BUFFERS / GL_MAX_COLOR_ATTACHMENTS");
    printf("  max draw buffers %d, max colour attachments %d, proc glDrawBuffers %s\n",
           (int) maxdb, (int) maxca, p_draw_buffers ? "yes" : "no");

    const int W = 32, H = 32;
    GLuint tex[2] = {0, 0};
    for (int i = 0; i < 2; i++) {
        glGenTextures(1, &tex[i]);
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }
    err("two RGBA8 textures");
    GLuint fbo = make_fbo();
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[0], 0);
    err("attach COLOR_ATTACHMENT0");
    printf("  status with one attachment:  %s\n", fbo_name(glCheckFramebufferStatus(GL_FRAMEBUFFER)));
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, tex[1], 0);
    {
        GLenum e = glGetError();
        printf("  attach COLOR_ATTACHMENT1:     %s\n", e == GL_NO_ERROR ? "accepted" : err_name(e));
        if (e != GL_NO_ERROR) g_fail++;
    }
    printf("  status with two attachments:  %s\n", fbo_name(glCheckFramebufferStatus(GL_FRAMEBUFFER)));
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, tex[1], 0);
    {
        GLenum e = glGetError();
        printf("  attach COLOR_ATTACHMENT2:     %s\n", e == GL_NO_ERROR ? "accepted" : err_name(e));
    }
    // Leave exactly {0,1} attached for the draw tests below.
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, 0, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, tex[1], 0);
    glGetError();

    if (p_draw_buffers) {
        const GLenum both[2] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1 };
        p_draw_buffers(2, both);
        {
            GLenum e = glGetError();
            printf("  glDrawBuffers(2, {0,1}):      %s\n",
                   e == GL_NO_ERROR ? "accepted" : err_name(e));
        }
        const GLenum one[1] = { GL_COLOR_ATTACHMENT0 };
        p_draw_buffers(1, one);
        err("glDrawBuffers(1, {0})");
        p_draw_buffers(2, both);          // leave it as the shader test wants it
        glGetError();
    }

    // The three shader spellings a two-output fragment has.
    {
        Prog p = build_es3("#version 300 es\nprecision highp float;\n"
                           "layout(location=0) out vec4 c0;\n"
                           "layout(location=1) out vec4 c1;\n"
                           "void main(){c0=vec4(1.0,0.0,0.0,1.0);c1=vec4(0.0,1.0,0.0,1.0);}\n");
        printf("  ESSL 3.00 layout(location=0/1) out vec4: %s\n", p.ok ? "compiled and linked" : "REFUSED");
    }
    {
        Prog p = build_es3("#version 300 es\nprecision highp float;\n"
                           "layout(location=1) out vec4 c1;\n"
                           "void main(){c1=vec4(0.0,1.0,0.0,1.0);}\n");
        printf("  ESSL 3.00 layout(location=1) only:        %s\n", p.ok ? "compiled and linked" : "REFUSED");
        if (p.ok) {
            // Where does a location=1-only output land?  Draw it and look.
            glUseProgram(p.p);
            clear_target(0, 0, 0, 0);
            draw_quad();
            err("draw with location=1 only");
            vector<unsigned char> a0 = read_rgba8(W, H, GL_COLOR_ATTACHMENT0);
            vector<unsigned char> a1 = read_rgba8(W, H, GL_COLOR_ATTACHMENT1);
            printf("    attachment 0 reads %02x %02x %02x %02x, attachment 1 reads %02x %02x %02x %02x\n",
                   a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]);
        }
    }
    {
        Prog p = build("#extension GL_EXT_draw_buffers : require\n"
                       "precision highp float;\n"
                       "void main(){gl_FragData[0]=vec4(1.0,0.0,0.0,1.0);"
                       "gl_FragData[1]=vec4(0.0,1.0,0.0,1.0);}\n");
        printf("  ESSL 1.00 gl_FragData[1], EXT_draw_buffers: %s\n", p.ok ? "compiled and linked" : "REFUSED");
    }
    {
        Prog p = build("precision highp float;\n"
                       "void main(){gl_FragData[0]=vec4(1.0,0.0,0.0,1.0);"
                       "gl_FragData[1]=vec4(0.0,1.0,0.0,1.0);}\n");
        printf("  ESSL 1.00 gl_FragData[1], no extension:     %s\n", p.ok ? "compiled and linked" : "REFUSED");
    }

    // What lands.  If the two-output program linked it is the decisive test;
    // if it did not, the one-output program is, and attachment 1 can only stay
    // at its clear value.
    Prog multi = build_es3("#version 300 es\nprecision highp float;\n"
                           "layout(location=0) out vec4 c0;\n"
                           "layout(location=1) out vec4 c1;\n"
                           "void main(){c0=vec4(0.25,0.5,0.75,1.0);c1=vec4(0.5,0.25,0.0,1.0);}\n");
    Prog single = build("precision highp float;\n"
                        "void main(){gl_FragColor=vec4(0.25,0.5,0.75,1.0);}\n");
    Prog& use = multi.ok ? multi : single;
    if (use.ok) {
        glUseProgram(use.p);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glViewport(0, 0, W, H);
        clear_target(0, 0, 0, 0);
        draw_quad();
        err("draw into a two-attachment FBO");
        vector<unsigned char> a0 = read_rgba8(W, H, GL_COLOR_ATTACHMENT0);
        vector<unsigned char> a1 = read_rgba8(W, H, GL_COLOR_ATTACHMENT1);
        printf("  with the %s program: attachment 0 %02x %02x %02x %02x, attachment 1 "
               "%02x %02x %02x %02x (attachment 1 was cleared to 0)\n",
               multi.ok ? "two-output" : "one-output (the only one that linked)",
               a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}


// ---- 3. how wide a texel a render target can be ---------------------------

static void section_formats() {
    printf("\n== render target formats ==\n");
    printf("  (cpp = bytes of storage a texel of that format is)\n");
    printf("  %-18s %-4s %-24s %-28s %s\n", "internal", "cpp", "framebuffer", "pixel", "draw");
    struct Fmt { const char* name; GLenum internal; GLenum format; GLenum type; int cpp; bool fp; };
    static const Fmt fmts[] = {
        {"GL_RGBA8",        GL_RGBA8,         GL_RGBA, GL_UNSIGNED_BYTE, 4, false},
        {"GL_RGB565",       GL_RGB565,        GL_RGB,  GL_UNSIGNED_SHORT_5_6_5, 2, false},
        {"GL_RGBA4",        GL_RGBA4,         GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4, 2, false},
        {"GL_RGB5_A1",      GL_RGB5_A1,       GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1, 2, false},
        {"GL_RGB8",         GL_RGB8,          GL_RGB,  GL_UNSIGNED_BYTE, 3, false},
        {"GL_SRGB8_ALPHA8", GL_SRGB8_ALPHA8,  GL_RGBA, GL_UNSIGNED_BYTE, 4, false},
        {"GL_R8",           GL_R8,            GL_RED,  GL_UNSIGNED_BYTE, 1, false},
        {"GL_RG8",          GL_RG8,           GL_RG,   GL_UNSIGNED_BYTE, 2, false},
        {"GL_RGB10_A2",     GL_RGB10_A2,      GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, 4, false},
        {"GL_R11F_G11F_B10F", GL_R11F_G11F_B10F, GL_RGB, GL_UNSIGNED_INT_10F_11F_11F_REV, 4, true},
        {"GL_RGBA16F",      GL_RGBA16F,       GL_RGBA, GL_HALF_FLOAT, 8, true},
        {"GL_RGBA32F",      GL_RGBA32F,       GL_RGBA, GL_FLOAT, 16, true},
    };
    Prog p = build("precision highp float;\n"
                   "void main(){gl_FragColor=vec4(0.25,0.5,0.75,1.0);}\n");
    if (!p.ok) return;
    glUseProgram(p.p);
    const int W = 16, H = 16;
    for (const Fmt& f : fmts) {
        while (glGetError() != GL_NO_ERROR) {}
        Target t = make_tex_target(f.internal, f.format, f.type, W, H, f.cpp);
        GLenum st = glCheckFramebufferStatus(GL_FRAMEBUFFER);
        glViewport(0, 0, W, H);
        clear_target(0, 0, 0, 0);
        vector<unsigned char> before;
        GLenum rbe = GL_NO_ERROR;
        if (!f.fp && st == GL_FRAMEBUFFER_COMPLETE) {
            before = read_rgba8(W, H);
            rbe = glGetError();
        }
        GLenum de = GL_NO_ERROR;
        if (st == GL_FRAMEBUFFER_COMPLETE) {
            draw_quad();
            de = glGetError();
        }
        char pix[96] = "?";
        bool read_ok = false;
        if (f.fp) {
            float v[4] = {0, 0, 0, 0};
            glReadPixels(0, 0, 1, 1, GL_RGBA, GL_FLOAT, v);
            rbe = glGetError();
            if (rbe == GL_NO_ERROR) {
                read_ok = true;
                snprintf(pix, sizeof pix, "%.3f %.3f %.3f %.3f", v[0], v[1], v[2], v[3]);
            }
        } else if (st == GL_FRAMEBUFFER_COMPLETE) {
            vector<unsigned char> after = read_rgba8(W, H);
            rbe = glGetError();
            if (rbe == GL_NO_ERROR) {
                read_ok = true;
                snprintf(pix, sizeof pix, "%02x%02x%02x%02x", after[0], after[1], after[2], after[3]);
                if (st == GL_FRAMEBUFFER_COMPLETE && de == GL_NO_ERROR)
                    report_pixel("    readback", before, after);
            }
        }
        if (!read_ok)
            snprintf(pix, sizeof pix, st == GL_FRAMEBUFFER_COMPLETE ? "readback %s" : "-",
                     err_name(rbe));
        char drw[32];
        if (st != GL_FRAMEBUFFER_COMPLETE) snprintf(drw, sizeof drw, "skipped");
        else if (de != GL_NO_ERROR) snprintf(drw, sizeof drw, "%s", err_name(de));
        else snprintf(drw, sizeof drw, "ok");
        printf("  %-18s %-4d %-24s %-28s %s\n", f.name, f.cpp, fbo_name(st), pix, drw);
        glDeleteTextures(1, &t.tex);
        glDeleteFramebuffers(1, &t.fbo);
    }

    // The renderbuffer route: the same formats, no texture object.
    printf("  renderbuffers:\n");
    struct RB { const char* name; GLenum internal; int cpp; };
    static const RB rbs[] = {
        {"GL_RGBA8", GL_RGBA8, 4}, {"GL_RGB565", GL_RGB565, 2},
        {"GL_RGBA4", GL_RGBA4, 2}, {"GL_RGB5_A1", GL_RGB5_A1, 2},
        {"GL_RGB8", GL_RGB8, 3},   {"GL_RGB10_A2", GL_RGB10_A2, 4},
        {"GL_RGBA16F", GL_RGBA16F, 8},
    };
    for (const RB& b : rbs) {
        while (glGetError() != GL_NO_ERROR) {}
        Target t = make_rb_target(b.internal, W, H, b.cpp);
        GLenum st = glCheckFramebufferStatus(GL_FRAMEBUFFER);
        printf("    %-16s %-4d %s\n", b.name, b.cpp, fbo_name(st));
        glDeleteRenderbuffers(1, &t.rb);
        glDeleteFramebuffers(1, &t.fbo);
    }
}
// ---- 3b. is there per-sample storage? -------------------------------------

static void section_msaa() {
    printf("\n== multisample ==\n");
    while (glGetError() != GL_NO_ERROR) {}
    GLint maxs = 0;
    glGetIntegerv(GL_MAX_SAMPLES, &maxs);
    err("GL_MAX_SAMPLES");
    printf("  max samples %d, proc glRenderbufferStorageMultisample %s\n",
           (int) maxs, p_rb_ms ? "yes" : "no");
    const int W = 16, H = 16;
    for (int samples : {4}) {
        Target t = make_rb_target(GL_RGBA8, W, H, 4, samples);
        GLenum st = glCheckFramebufferStatus(GL_FRAMEBUFFER);
        printf("  RGBA8 %dx renderbuffer: %s\n", samples, fbo_name(st));
        if (st == GL_FRAMEBUFFER_COMPLETE) {
            Prog p = build("precision highp float;\n"
                           "void main(){gl_FragColor=vec4(0.25,0.5,0.75,1.0);}\n");
            if (p.ok) {
                glUseProgram(p.p);
                glViewport(0, 0, W, H);
                clear_target(0, 0, 0, 0);
                draw_quad();
                err("draw into a 4x RGBA8 renderbuffer");
                // An MSAA renderbuffer cannot be read directly; blit to a
                // single-sample texture first, which is also the only way an
                // app sees its contents (the resolve).
                GLuint rt = 0, rf = make_fbo();
                glGenTextures(1, &rt);
                glBindTexture(GL_TEXTURE_2D, rt);
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
                glBindFramebuffer(GL_FRAMEBUFFER, rf);
                glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, rt, 0);
                if (p_blit) {
                    glBindFramebuffer(GL_READ_FRAMEBUFFER, t.fbo);
                    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, rf);
                    p_blit(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                    err("glBlitFramebuffer(resolve)");
                    glBindFramebuffer(GL_FRAMEBUFFER, rf);
                    vector<unsigned char> pix = read_rgba8(W, H);
                    printf("    resolved readback %02x %02x %02x %02x (%d storage bytes a pixel, "
                           "4 resolved)\n", pix[0], pix[1], pix[2], pix[3], t.cpp * samples);
                } else {
                    printf("    no glBlitFramebuffer: an MSAA target cannot be read at all\n");
                }
                glDeleteTextures(1, &rt);
                glDeleteFramebuffers(1, &rf);
            }
        }
        glDeleteRenderbuffers(1, &t.rb);
        glDeleteFramebuffers(1, &t.fbo);
    }
}


// ---- 4. viewports ---------------------------------------------------------

static void section_viewport() {
    printf("\n== viewports ==\n");
    while (glGetError() != GL_NO_ERROR) {}
    GLint nvp = 0;
    glGetIntegerv(GL_MAX_VIEWPORTS, &nvp);
    GLenum e = glGetError();
    printf("  GL_MAX_VIEWPORTS: %s\n",
           e == GL_NO_ERROR ? to_string((int) nvp).c_str() : err_name(e));
    printf("  glViewportIndexedf: %s\n", p_viewport_indexedf ? "resolved" : "not present");
    const int W = 32, H = 8;
    Target t = make_tex_target(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, W, H, 4);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    printf("  framebuffer: %s\n", fbo_name(glCheckFramebufferStatus(GL_FRAMEBUFFER)));
    Prog red = build("precision highp float;\nvoid main(){gl_FragColor=vec4(1.0,0.0,0.0,1.0);}\n");
    Prog grn = build("precision highp float;\nvoid main(){gl_FragColor=vec4(0.0,1.0,0.0,1.0);}\n");
    if (!red.ok || !grn.ok) return;
    clear_target(0, 0, 0, 0);
    glUseProgram(red.p);
    glViewport(0, 0, W / 2, H);
    draw_quad();
    glUseProgram(grn.p);
    glViewport(W / 2, 0, W / 2, H);
    draw_quad();
    err("two draws, two viewports");
    {
        vector<unsigned char> pix = read_rgba8(W, H);
        printf("  two draws, two viewports: left %02x%02x%02x  right %02x%02x%02x  (2 draws)\n",
               pix[0], pix[1], pix[2], pix[(W / 2) * 4 + 0], pix[(W / 2) * 4 + 1], pix[(W / 2) * 4 + 2]);
    }
    Prog split = build("precision highp float;\n"
                       "void main(){float x=gl_FragCoord.x;"
                       "gl_FragColor=(x<16.0)?vec4(1.0,0.0,0.0,1.0):vec4(0.0,1.0,0.0,1.0);}\n");
    if (split.ok) {
        clear_target(0, 0, 0, 0);
        glUseProgram(split.p);
        glViewport(0, 0, W, H);
        draw_quad();
        err("one draw, a gl_FragCoord branch");
        vector<unsigned char> pix = read_rgba8(W, H);
        printf("  one draw, gl_FragCoord branch: left %02x%02x%02x  right %02x%02x%02x  (1 draw, "
               "one viewport)\n",
               pix[0], pix[1], pix[2], pix[(W / 2) * 4 + 0], pix[(W / 2) * 4 + 1], pix[(W / 2) * 4 + 2]);
    }
    if (p_viewport_indexedf) {
        clear_target(0, 0, 0, 0);
        p_viewport_indexedf(0, 0, 0, W / 2, H);
        p_viewport_indexedf(1, W / 2, 0, W / 2, H);
        e = glGetError();
        printf("  glViewportIndexedf(0/1): %s\n", e == GL_NO_ERROR ? "accepted" : err_name(e));
        glUseProgram(red.p);
        draw_quad();
        err("one draw after two glViewportIndexedf calls");
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}


// ---- 5. channel masking as a packing route --------------------------------

static void section_mask() {
    printf("\n== glColorMask as a packing route ==\n");
    const int W = 16, H = 16;
    Target t = make_tex_target(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, W, H, 4);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    printf("  framebuffer: %s\n", fbo_name(glCheckFramebufferStatus(GL_FRAMEBUFFER)));
    Prog a = build("precision highp float;\n"
                   "void main(){gl_FragColor=vec4(0.2,0.4,0.9,0.9);}\n");
    Prog b = build("precision highp float;\n"
                   "void main(){gl_FragColor=vec4(0.1,0.3,0.6,0.8);}\n");
    if (!a.ok || !b.ok) return;
    glViewport(0, 0, W, H);
    clear_target(0, 0, 0, 0);
    vector<unsigned char> zero = read_rgba8(W, H);
    glUseProgram(a.p);
    glColorMask(GL_TRUE, GL_TRUE, GL_FALSE, GL_FALSE);
    draw_quad();
    err("pass 1 (RG)");
    vector<unsigned char> rg = read_rgba8(W, H);
    glUseProgram(b.p);
    glColorMask(GL_FALSE, GL_FALSE, GL_TRUE, GL_TRUE);
    draw_quad();
    err("pass 2 (BA)");
    vector<unsigned char> rgba = read_rgba8(W, H);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    report_pixel("pass 1, RG only", zero, rg);
    report_pixel("pass 2, BA only", rg, rgba);
    printf("  after two passes the texel is %02x %02x %02x %02x (4 bytes, 2 draws)\n",
           rgba[0], rgba[1], rgba[2], rgba[3]);
    // And the honest control: one pass, the same four bytes.
    Prog c = build("precision highp float;\n"
                   "void main(){gl_FragColor=vec4(0.2,0.4,0.6,0.8);}\n");
    if (c.ok) {
        clear_target(0, 0, 0, 0);
        glUseProgram(c.p);
        draw_quad();
        vector<unsigned char> one = read_rgba8(W, H);
        printf("  one pass writes all four:  %02x %02x %02x %02x (4 bytes, 1 draw)\n",
               one[0], one[1], one[2], one[3]);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}


// ---- 6. framebuffer fetch -------------------------------------------------

static void section_fetch(bool es3) {
    printf("\n== framebuffer fetch / read-modify-write ==\n");
    const int W = 16, H = 16;
    Target t = make_tex_target(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, W, H, 4);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    printf("  framebuffer: %s\n", fbo_name(glCheckFramebufferStatus(GL_FRAMEBUFFER)));
    glViewport(0, 0, W, H);
    // 1.00 spelling: gl_LastFragData is a varying array declared by the
    // extension; GL_EXT_shader_framebuffer_fetch is required for it.
    Prog p1 = build("#extension GL_EXT_shader_framebuffer_fetch : require\n"
                    "precision highp float;\n"
                    "void main(){gl_FragColor=gl_LastFragData[0]+vec4(0.25,0.0,0.0,0.0);}\n");
    printf("  ESSL 1.00 gl_LastFragData[0]:        %s\n", p1.ok ? "compiled and linked" : "REFUSED");
    Prog p3 = build_es3("#version 300 es\n"
                        "#extension GL_EXT_shader_framebuffer_fetch : require\n"
                        "precision highp float;\n"
                        "layout(location=0) inout vec4 frag_color;\n"
                        "void main(){frag_color=frag_color+vec4(0.25,0.0,0.0,0.0);}\n");
    printf("  ESSL 3.00 inout vec4:                %s\n", p3.ok ? "compiled and linked" : "REFUSED");
    Prog p3b = build_es3("#version 300 es\n"
                         "#extension GL_EXT_shader_framebuffer_fetch : require\n"
                         "precision highp float;\n"
                         "void main(){gl_FragColor=gl_LastFragData[0]+vec4(0.25,0.0,0.0,0.0);}\n");
    printf("  ESSL 3.00 gl_LastFragData[0]:        %s\n", p3b.ok ? "compiled and linked" : "REFUSED");
    if (p1.ok) {
        clear_target(0.25f, 0.5f, 0.75f, 1.0f);
        vector<unsigned char> before = read_rgba8(W, H);
        glUseProgram(p1.p);
        draw_quad();
        err("draw with gl_LastFragData");
        vector<unsigned char> after = read_rgba8(W, H);
        report_pixel("read-modify-write", before, after);
    }
    if (p3.ok) {
        clear_target(0.25f, 0.5f, 0.75f, 1.0f);
        vector<unsigned char> before = read_rgba8(W, H);
        glUseProgram(p3.p);
        draw_quad();
        err("draw with inout vec4");
        vector<unsigned char> after = read_rgba8(W, H);
        report_pixel("inout read-modify-write", before, after);
    }
    (void) es3;
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}


// ---- 7. the depth buffer as a second channel ------------------------------

static void section_depth() {
    printf("\n== gl_FragDepth ==\n");
    const int W = 16, H = 16;
    GLuint tex = 0, depth = 0, fbo = make_fbo();
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glGenTextures(1, &depth);
    glBindTexture(GL_TEXTURE_2D, depth);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, W, H, 0, GL_DEPTH_COMPONENT,
                 GL_UNSIGNED_INT, nullptr);
    GLenum de = glGetError();
    printf("  DEPTH_COMPONENT24 texture: %s\n", de == GL_NO_ERROR ? "accepted" : err_name(de));
    if (de != GL_NO_ERROR) return;
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depth, 0);
    printf("  framebuffer: %s\n", fbo_name(glCheckFramebufferStatus(GL_FRAMEBUFFER)));
    // The 3.00 spelling; 1.00 only has gl_FragDepth through EXT_frag_depth.
    Prog p = build_es3("#version 300 es\nprecision highp float;\n"
                       "layout(location=0) out vec4 c;\n"
                       "void main(){c=vec4(0.5);gl_FragDepth=0.75;}\n");
    if (!p.ok) return;
    glViewport(0, 0, W, H);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);
    glDepthMask(GL_TRUE);
    glClearDepthf(0.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glUseProgram(p.p);
    draw_quad();
    err("draw with gl_FragDepth");
    glDisable(GL_DEPTH_TEST);
    // ES 3.0 reads depth as DEPTH_COMPONENT / UNSIGNED_INT; FLOAT is the
    // portable second reading, so print both and the raw word.
    vector<unsigned int> dv((size_t) W * H, 0);
    glReadPixels(0, 0, W, H, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, dv.data());
    GLenum dre = glGetError();
    if (dre == GL_NO_ERROR)
        // Mesa returns the 24-bit depth in the high three bytes of the word
        // on both drivers measured (Xe and VC4), so decode both ways.
        printf("  depth readback as uint:  0x%08x  (24-bit value 0x%06x = %.6f)\n",
               dv[0], dv[0] >> 8, (double) (dv[0] >> 8) / 16777215.0);
    else
        printf("  depth readback as uint refused: %s\n", err_name(dre));
    vector<float> df((size_t) W * H, 0.0f);
    glReadPixels(0, 0, W, H, GL_DEPTH_COMPONENT, GL_FLOAT, df.data());
    dre = glGetError();
    if (dre == GL_NO_ERROR)
        printf("  depth readback as float: %f (%u of 0x%06x; 0.75 asked for) -- 24 bits\n",
               df[0], (unsigned) (df[0] * 16777215.0f + 0.5f), 0xffffffu);
    else
        printf("  depth readback as float refused: %s\n", err_name(dre));
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteTextures(1, &tex);
    glDeleteTextures(1, &depth);
    glDeleteFramebuffers(1, &fbo);
}
// ---- main ----------------------------------------------------------------

static bool want(const string& only, const char* name) {
    return only.empty() || only.find(name) != string::npos;
}

int main(int argc, char** argv) {
    string ctx = "es3";       // the context the engine asks for
    string only;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = argv[++i];
        else if (!strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
        else {
            printf("usage: %s [--ctx es2|es3] [--only limits,mrt,formats,msaa,viewport,mask,fetch,depth]\n",
                   argv[0]);
            return 2;
        }
    }
    g_es3 = ctx == "es3";
    if (g_es3) {
        // Exactly what gpu_gl.cpp does for an ESSL 3.00 kernel: the driver does
        // not advertise ES 3.0 (eglinfo -B says 2.0), so the version is forced.
        setenv("MESA_GLES_VERSION_OVERRIDE", "3.0", 0);
        setenv("MESA_GLSL_VERSION_OVERRIDE", "300", 0);
    }
    printf("store_ceiling_probe: context requested %s%s\n", ctx.c_str(),
           g_es3 ? " (MESA_GLES_VERSION_OVERRIDE=3.0, MESA_GLSL_VERSION_OVERRIDE=300)" : "");
    EglSurfaceless egl = egl_surfaceless_init(g_es3 ? 3 : 2);
    if (!egl.ok()) {
        printf("  ES3 config/context refused; falling back to ES2 (the engine's fallback)\n");
        egl = egl_surfaceless_init(2);
        if (!egl.ok()) { printf("  no EGL context at all\n"); return 1; }
    }
    printf("  got GL_VERSION %s / GLSL %s\n",
           (const char*) glGetString(GL_VERSION),
           (const char*) glGetString(GL_SHADING_LANGUAGE_VERSION));

    p_draw_buffers = (PFN_DRAWBUFFERS) eglGetProcAddress("glDrawBuffers");
    p_read_buffer = (PFN_READBUFFER) eglGetProcAddress("glReadBuffer");
    p_rb_ms = (PFN_RENDERBUFFERSTORAGEMULTISAMPLE) eglGetProcAddress("glRenderbufferStorageMultisample");
    p_viewport_indexedf = (PFN_VIEWPORTINDEXEDF) eglGetProcAddress("glViewportIndexedf");
    p_get_string_i = (PFN_GETSTRINGI) eglGetProcAddress("glGetStringi");
    p_blit = (PFN_BLITFRAMEBUFFER) eglGetProcAddress("glBlitFramebuffer");
    printf("  procs: glDrawBuffers %s, glReadBuffer %s, glRenderbufferStorageMultisample %s, "
           "glViewportIndexedf %s, glGetStringi %s\n",
           p_draw_buffers ? "yes" : "no", p_read_buffer ? "yes" : "no",
           p_rb_ms ? "yes" : "no", p_viewport_indexedf ? "yes" : "no",
           p_get_string_i ? "yes" : "no");

    quad_init();
    if (want(only, "limits"))   section_limits(g_es3);
    if (want(only, "mrt"))      section_mrt(g_es3);
    if (want(only, "formats"))  section_formats();
    if (want(only, "msaa"))     section_msaa();
    if (want(only, "viewport")) section_viewport();
    if (want(only, "mask"))     section_mask();
    if (want(only, "fetch"))    section_fetch(g_es3);
    if (want(only, "depth"))    section_depth();

    while (glGetError() != GL_NO_ERROR) {}
    printf("\n(sections reported %d GL errors that were not the measurement itself)\n", g_fail);
    return 0;
}
