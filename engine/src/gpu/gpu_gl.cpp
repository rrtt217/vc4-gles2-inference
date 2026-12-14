// The GL context and the read-back primitives: everything that talks to
// EGL/GLES2 directly, plus the bind cache the rest of the GPU code goes through.
// The projection draw is in gpu_matvec.cpp; logits read-back in gpu_logits.cpp.
//
// Split out of gpu.cpp (2026-11-14, P2-1 of the 2026-11-13 audit).  `init_egl`
// carries the two rules that were paid for on VC4: the surfaceless context and the
// MESA_GLES_VERSION_OVERRIDE dance for the q4 kernels (docs/engine-internals.md).

#include "gpu/gpu.h"
#include "core/switches.h"
#include "gpu_internal.h"
#include "core/xformat.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <EGL/egl.h>
#include <EGL/eglext.h>

#ifndef EGL_OPENGL_ES3_BIT_KHR
#define EGL_OPENGL_ES3_BIT_KHR 0x00000040
#endif
#ifndef EGL_PLATFORM_DEVICE_EXT
#define EGL_PLATFORM_DEVICE_EXT 0x313F
#endif
#include <GLES2/gl2.h>

vector<uint8_t> GPU::read_bytes(Target& t, int w, int h){
        bind_fbo(t.fbo);
        viewport(0, 0, t.w, t.h);
        vector<uint8_t> b((size_t)w * h * 4);
        note_sync();
        glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, b.data());
        return b;
    }

void GPU::check_program_runs(GLuint p, const string& key){
        if (getenv("NO_SHADER_SELFTEST")) return;
        if (probe_.tex == 0) probe_ = make_target(1, 1);
        if (probe_zero_tex_ == 0) {
                const uint8_t z[4] = {0, 0, 0, 0};
                probe_zero_tex_ = make_texture(1, 1, z);
        }
        bind_fbo(probe_.fbo);
        viewport(0, 0, 1, 1);
        glClearColor(0.2f, 0.4f, 0.6f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        // Newly linked programs default all samplers to unit 0; ensure unit 0
        // holds a zeroed 1x1 texture rather than probe_.tex (which make_target
        // left bound), so residual-add / copy shaders cannot read and echo the
        // sentinel clear back.
        bind_tex(0, probe_zero_tex_);
        use_program(p);
        setup_attrib(p);
        draw_tri();
        glFinish();
        vector<uint8_t> b = read_bytes(probe_, 1, 1);
        glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
        if (b.size() == 4 && b[0] == 51 && b[1] == 102 && b[2] == 153) {
                cerr << "program '" << key << "' did not draw: the driver skipped the\n"
                        "  draw call, most likely because vc4's register allocator failed\n"
                        "  (run with MESA_DEBUG=1 to see it).  Refusing to continue with a\n"
                        "  kernel that would silently return stale data.\n";
                exit(1);
        }
    }

void GPU::bind_tex(int unit, GLuint tex) {
        if (unit < 0 || unit > 7 || g_bound_tex[unit] == tex) return;
        const bool prof = cpu_prof();
        const unsigned long long t0 = prof ? cpu_ns_now() : 0;
        glActiveTexture(GL_TEXTURE0 + unit);
        glBindTexture(GL_TEXTURE_2D, tex);
        g_bound_tex[unit] = tex;
        if (prof) {
            cpu_cat_gl_ns_[cpu_cat_] += cpu_ns_now() - t0;
            ++gl_calls_[cpu_cat_][GL_BIND];
        }
    }

// Bind a texture for a *client upload*.  `bind_tex()` skips the glActiveTexture
// when the unit already holds that texture, which is right for a draw and wrong
// here: glTexSubImage2D writes into the texture bound on the *active* unit, and
// the active unit is whatever the last bind left.  A caller that uploaded the
// same texture twice in a row (the decoder's residual, then the cross-attention
// context) therefore wrote the second upload into the previous unit's texture
// and kept reading the old bytes.
void GPU::bind_upload_tex(GLuint tex) {
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, tex);
        g_bound_tex[0] = tex;
}

GLuint GPU::bound_tex(int u) { return (u >= 0 && u < 8) ? g_bound_tex[u] : 0; }

void GPU::bind_fbo(GLuint fbo) {
        if (g_cur_fbo == fbo) return;
        const bool attn_prof = cpu_prof_on_ && cpu_cat_ == CPU_ATTN;
        const unsigned long long t0 = attn_prof ? cpu_ns_now() : 0;
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        g_cur_fbo = fbo;
        if (attn_prof) attn_fbo_ns_ += cpu_ns_now() - t0;
    }

void GPU::use_program(GLuint prog) {
        if (g_cur_prog == prog) return;
        const bool prof = cpu_prof();
        const unsigned long long t0 = prof ? cpu_ns_now() : 0;
        glUseProgram(prog);
        g_cur_prog = prog;
        if (prof) {
            cpu_cat_gl_ns_[cpu_cat_] += cpu_ns_now() - t0;
            ++gl_calls_[cpu_cat_][GL_PROG];
        }
    }

void GPU::set_sampler(GLuint prog, const char* name, int unit) {
        // Usually a sampler keeps one unit for the life of its program, so the
        // uniform is written once; the q4 kernels re-point R from unit 2 to 3, so
        // the cached unit is verified rather than assumed.
        if (prog != sampler_prog_ || !sampler_tab_) {
            sampler_tab_ = &sampler_set_[prog];
            sampler_prog_ = prog;
        }
        auto& v = *sampler_tab_;
        for (auto& e : v) {
            if (e.name != name) continue;
            if (e.unit == unit) return;
            e.unit = unit;
            uniform1i(uloc(prog, name), unit);
            return;
        }
        uniform1i(uloc(prog, name), unit);
        v.push_back({name, unit});
    }

void GPU::setup_attrib(GLuint prog) {
        // GLES2 has no VAOs, so the single "p" attribute is context state: set it
        // once per (distinct) location instead of three calls per draw.
        GLint loc = aloc(prog, "p");
        if (loc < 0) return;
        if (attrib_ready_ && loc == attrib_p_) return;
        glEnableVertexAttribArray((GLuint)loc);
        glVertexAttribPointer((GLuint)loc, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
        if (cpu_prof()) ++gl_calls_[cpu_cat_][GL_ATTR];
        attrib_p_ = loc;
        attrib_ready_ = true;
    }

GLint GPU::uloc(GLuint prog, const char* name) {
        // PROF_ATTN_SPLIT's b term: the lookup itself, only while the attention
        // family is the current category.  The lambda books it on every return.
        const bool attn_prof = cpu_prof_on_ && cpu_cat_ == CPU_ATTN;
        const unsigned long long attn_t0 = attn_prof ? cpu_ns_now() : 0;
        auto done = [&](GLint loc) {
                if (attn_prof) attn_uloc_ns_ += cpu_ns_now() - attn_t0;
                return loc;
        };
        // The cache key is the name itself, not its address: several callers
        // pass the .c_str() of a temporary ("V" + to_string(k)), and a pointer
        // comparison then either misses every time or, worse, matches a stale
        // entry that a freed string's address was reused for.
        if (prog != uloc_prog_ || !uloc_tab_) {
            uloc_tab_ = &uloc_cache_[prog];
            uloc_prog_ = prog;
        }
        for (const auto& e : *uloc_tab_) if (e.name == name) return done(e.loc);
        GLint loc = glGetUniformLocation(prog, name);
        // -1 is what a misspelt name and a name the compiler dropped both look
        // like, and glUniform* then silently does nothing: the kernel runs with
        // whatever the uniform held (0), which is a wrong number, not an error.
        if (loc < 0)
                fprintf(stderr, "program '%s': uniform '%s' not found (typo, or the "
                                "compiler removed it)\n", g_prog_key.c_str(), name);
        uloc_tab_->push_back({name, loc});
        return done(loc);
    }

static bool egl_extension_listed(const char* list, const char* name){
        if (!list || !name) return false;
        const size_t n = strlen(name);
        for (const char* p = list; (p = strstr(p, name)); p += n)
                if ((p == list || p[-1] == ' ') && (p[n] == '\0' || p[n] == ' ')) return true;
        return false;
}

void GPU::init_egl(){
        // Q4_SHIFT emits ESSL 3.00 kernels, and Mesa only accepts those when the
        // front end is told the context is ES 3.0.  The overrides change the
        // version the *compiler* is offered, not the driver's capabilities (vc4
        // still has no MRT, no integer textures, and no fround_even), so they
        // are set here, before eglInitialize, and never overwrite a value the
        // caller picked.  Q4_SHIFT_MESA=0 skips this for an A/B.
        // Q4_SHIFT's nibble split and RWKV_GPU's bit-cast f32 state kernels both
        // need the ESSL 3.00 compiler, so either one requests the MESA override.
        const char* rf = sw_enum("RES");
        const char* af = sw_enum("ACT");
        const char* hf = sw_enum("FFN_HID");
        const char* rs = sw_enum("RMS_STORE");
        // The two bit-cast formats need the same compiler as Q4_SHIFT's nibble
        // split: f32 streams (uintBitsToFloat) and bf16 streams (which rebuild
        // a float from its top 16 bits the same way).  bf16 was missing from
        // this test -- it worked only because Q4_SHIFT is on by default, so
        // Q4_SHIFT=0 turned every bf16 axis into a compile error.
        const auto es3_fmt = [](const char* v) {
                return v && (!strcmp(v, "f32") || !strcmp(v, "bf16"));
        };
        const bool bitcast_axes = es3_fmt(rf) || es3_fmt(af) || es3_fmt(hf) || es3_fmt(rs);
        if ((q4_shift_wanted() || rwkv_gpu_wanted() || bitcast_axes) && !getenv("Q4_SHIFT_NO_MESA")) {
                setenv("MESA_GLES_VERSION_OVERRIDE", "3.0", 0);
                setenv("MESA_GLSL_VERSION_OVERRIDE", "300", 0);
        }
        auto get_platform_display = (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
        dpy_ = EGL_NO_DISPLAY;
        bool egl_initialized = false;
        // EGL_PLATFORM_SURFACELESS_MESA is Mesa's platform.  The vendor-neutral
        // EGL_EXT_platform_device enumerates EGLDevices (eglQueryDevicesEXT);
        // NVIDIA's headless EGL is reached that way, and its CUDA-capable
        // device advertises EGL_NV_device_cuda.  EGL_PLATFORM_DEVICE is the
        // opt-in for this path -- a plain Mesa machine has no such device and
        // keeps the surfaceless display below.  Colab needs an egl_vendor.d
        // JSON for libEGL_nvidia.so.0 or glvnd will hide the device.
        if (sw_flag("EGL_PLATFORM_DEVICE")) {
                auto query_devices = (PFNEGLQUERYDEVICESEXTPROC)eglGetProcAddress("eglQueryDevicesEXT");
                auto query_device_string = (PFNEGLQUERYDEVICESTRINGEXTPROC)eglGetProcAddress("eglQueryDeviceStringEXT");
                EGLint n_dev = 0;
                if (query_devices && query_device_string &&
                    query_devices(0, nullptr, &n_dev) && n_dev > 0) {
                        vector<EGLDeviceEXT> devices((size_t)n_dev);
                        if (query_devices(n_dev, devices.data(), &n_dev)) {
                                for (EGLint i = 0; i < n_dev; ++i) {
                                        const char* dev_ext = query_device_string(devices[(size_t)i], EGL_EXTENSIONS);
                                        if (!egl_extension_listed(dev_ext, "EGL_NV_device_cuda")) continue;
                                        EGLDisplay d = get_platform_display(EGL_PLATFORM_DEVICE_EXT, devices[(size_t)i], nullptr);
                                        if (d == EGL_NO_DISPLAY) continue;
                                        EGLint major = 0, minor = 0;
                                        if (eglInitialize(d, &major, &minor)) {
                                                dpy_ = d;
                                                egl_initialized = true;
                                                break;
                                        }
                                }
                        }
                }
        }
        if (dpy_ == EGL_NO_DISPLAY)
                dpy_ = get_platform_display(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
        EGLint major = 0, minor = 0;
        if (!egl_initialized && !eglInitialize(dpy_, &major, &minor)) { cerr << "eglInitialize failed\n"; exit(1); }
        eglBindAPI(EGL_OPENGL_ES_API);
        // Ask for an ES 3.0 context first, and fall back to 2.0.
        //
        // The ESSL 3.00 kernels (the bit-cast f32 streams, the q4 nibble split,
        // bf16 when it lands) need an ES 3.00 compiler, and *requesting* one is
        // the only portable way to get it: the Mesa version overrides above are
        // a Mesa-only prerequisite (vc4 does not advertise ES 3.0 on its own),
        // and on a driver that is not Mesa there is no such variable to lean on.
        // An ES 3.0 context still accepts ESSL 1.00 shaders -- backward
        // compatibility is in the specification -- so every kernel that does not
        // ask for ES3 keeps its text and its numerics (measured: the context
        // version alone costs nothing; docs/benchmarks.md 2026-11-18).
        EGLint attrs3[] = {
            EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
            EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR,
            EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
            EGL_NONE
        };
        EGLint attrs2[] = {
            EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
            EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
            EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
            EGL_NONE
        };
        EGLConfig cfg = nullptr; EGLint n = 0;
        const EGLint want3[] = { EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE };
        const EGLint want2[] = { EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE };
        EGLContext ctx = EGL_NO_CONTEXT;
        if (eglChooseConfig(dpy_, attrs3, &cfg, 1, &n) && n > 0)
                ctx = eglCreateContext(dpy_, cfg, EGL_NO_CONTEXT, want3);
        if (ctx == EGL_NO_CONTEXT) {
                cfg = nullptr; n = 0;
                eglChooseConfig(dpy_, attrs2, &cfg, 1, &n);
                ctx = eglCreateContext(dpy_, cfg, EGL_NO_CONTEXT, want2);
        }
        if (ctx == EGL_NO_CONTEXT || !eglMakeCurrent(dpy_, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) {
            cerr << "EGL context creation failed\n"; exit(1);
        }
        ctx_ = ctx;
        gpu_dmabuf_init(dpy_);
        // GL_AUDIT=1: see GPU::audit_draw().  Latching, default off.
        if (const char* a = getenv("GL_AUDIT"); a && a[0] && strcmp(a, "0") != 0) audit_begin();
        // PROFILE_CPU=1: latched here so encdec/rwkv (which skip init_persistent) also see it.
        cpu_prof_on_ = env_flag("PROFILE_CPU");
        const char* r = (const char*)glGetString(GL_RENDERER);
        renderer_ = r ? r : "";
        needs_finish_cache_ = -1;   // the renderer string just became known
        // A software rasteriser is not a machine the pins apply to: the golden
        // strings and PPL are per GPU, and llvmpipe means the sandbox lost
        // /dev/dri (2026-11-15).  Say it once, loudly, so a green gate cannot be
        // read as a hardware run.  scripts/regression.sh greps this line.
        if (renderer_.find("llvmpipe") != string::npos ||
            renderer_.find("softpipe") != string::npos ||
            renderer_.find("swrast") != string::npos)
            fprintf(stderr, "renderer: %s -- software rasteriser: timings and machine pins "
                            "do not apply\n", renderer_.c_str());
        {
                const char* glsl = (const char*)glGetString(GL_SHADING_LANGUAGE_VERSION);
                g_es3_ok = glsl && strncmp(glsl, "OpenGL ES GLSL ES 3", 19) == 0;
                g_q4_shift_ok = g_es3_ok && q4_shift_wanted();
                if (q4_shift_wanted()) {
                        if (g_q4_shift_ok) {
                                if (getenv("SHADER_TIME") || getenv("Q4_SHIFT_VERBOSE"))
                                        fprintf(stderr, "Q4_SHIFT: integer nibble split on %s (ESSL %s)\n",
                                                renderer_.c_str(), glsl + 18);
                        } else
                                fprintf(stderr, "Q4_SHIFT: %s offers %s; using the float q4 decode\n",
                                        renderer_.c_str(), glsl ? glsl : "(unknown)");
                }
                if (rwkv_gpu_wanted() && !g_es3_ok)
                        fprintf(stderr, "RWKV_GPU: %s offers no ESSL 3.00; the WKV state falls back to CPU f32\n",
                                renderer_.c_str());
        }
    }

void GPU::init_gl(){
        glGenBuffers(1, &vbo_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        float verts[] = { -1, -1, 3, -1, -1, 3 };
        glBufferData(GL_ARRAY_BUFFER, sizeof(verts), verts, GL_STATIC_DRAW);
    }


vector<int32_t> GPU::read_i32_rows(Target& t, int w, int y, int h){
        bind_fbo(t.fbo);
        viewport(0, 0, t.w, t.h);
        vector<uint8_t> b((size_t)w * h * 4);
        note_sync();
        glReadPixels(0, y, w, h, GL_RGBA, GL_UNSIGNED_BYTE, b.data());
        vector<int32_t> out((size_t)w * h);
        for (int i = 0; i < w * h; ++i) {
                const int j = i * 4;
                int64_t v = (int64_t)b[j] * 16777216 + (int64_t)b[j + 1] * 65536 +
                            (int64_t)b[j + 2] * 256 + b[j + 3] - 8388608;
                out[(size_t)i] = (int32_t)v;
        }
        return out;
}
// The depth attachment, as the integers the driver stores.  This is the third
// lane's read-back (LOGITS_R3): the shader wrote (q16 + 32768) / 65535, the
// store is 24-bit fixed point, and gpu_logits.cpp decodes
// round(k / (2^24-1) * 65535) - 32768.  Mesa returns the 24-bit value in the
// high three bytes of the word on both machines measured
// (probes/store_ceiling_probe), so the low 24 bits are normalised here once and
// no caller has to know which convention the driver used.
vector<uint32_t> GPU::read_depth(Target& t, int w, int h){
        bind_fbo(t.fbo);
        viewport(0, 0, t.w, t.h);
        vector<uint32_t> d((size_t)w * h);
        note_sync();
        while (glGetError() != GL_NO_ERROR) {}
        glReadPixels(0, 0, w, h, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, d.data());
        if (GLenum e = glGetError()) {
                fprintf(stderr, "read_depth: glReadPixels(GL_DEPTH_COMPONENT, GL_UNSIGNED_INT) "
                                "refused on %dx%d (0x%04x)\n", w, h, e);
                exit(1);
        }
        bool shifted = false;
        for (size_t i = 0; i < d.size(); ++i)
                if (d[i] > 0xffffffu) { shifted = true; break; }
        if (shifted)
                for (size_t i = 0; i < d.size(); ++i) d[i] >>= 8;
        return d;
}

vector<float> GPU::read_proj(Target& t, int w, int h){
        switch (proj_fmt_) {
            case XFormat::F32: {
                bind_fbo(t.fbo);
                viewport(0, 0, t.w, t.h);
                vector<uint8_t> b((size_t)w * h * 4);
                note_sync();
                glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, b.data());
                vector<float> out((size_t)w * h);
                for (int i = 0; i < w * h; ++i) {
                        const uint32_t u = ((uint32_t)b[(size_t)i * 4] << 24) |
                                           ((uint32_t)b[(size_t)i * 4 + 1] << 16) |
                                           ((uint32_t)b[(size_t)i * 4 + 2] << 8) |
                                           (uint32_t)b[(size_t)i * 4 + 3];
                        memcpy(&out[(size_t)i], &u, 4);
                }
                return out;
            }
            case XFormat::I24_1:
                break;
            case XFormat::I16_2:
            case XFormat::I16_1:
            case XFormat::BF16:
            case XFormat::S24_1:
            case XFormat::I8_4:
                fprintf(stderr, "read_proj: unsupported projection format %s\n", x_format_name(proj_fmt_));
                abort();
        }
        vector<int32_t> raw = read_i32(t, w, h);
        vector<float> out((size_t)w * h);
        for (int i = 0; i < w * h; ++i) {
                int v = raw[(size_t)i];
                if (v >= 32768) v -= 65536;
                out[(size_t)i] = (float)v / ACT_SCALE;
        }
        return out;
}

vector<int32_t> GPU::read_i32(Target& t, int w, int h){
        bind_fbo(t.fbo);
        viewport(0, 0, t.w, t.h);
        vector<uint8_t> b((size_t)w * h * 4);
        note_sync();
        glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, b.data());
        vector<int32_t> out((size_t)w * h);
        for (int i = 0; i < w * h; ++i) {
            int j = i * 4;
            int64_t v = (int64_t)b[j] * 16777216 + (int64_t)b[j + 1] * 65536 +
                        (int64_t)b[j + 2] * 256 + b[j + 3] - 8388608;
            out[i] = (int32_t)v;
        }
        return out;
    }

// One row-sized full-target draw of an already-bound program (viewport w x h).
void GPU::draw_row(GLuint prog, int w, int h){
        setup_attrib(prog);
        if (needs_finish()) {
            // VC4 silently drops a single draw wider than kDrawCap (the sqrelu of
            // a 1536-wide chunked cm hidden left its target at the clear color).
            // Split into strips; gl_FragCoord.x is absolute, so the shader is
            // unchanged.  Xe drives the wide draw in one piece (its own rounding).
            for (int x0 = 0; x0 < w; x0 += kDrawCap) {
                viewport(x0, 0, std::min(kDrawCap, w - x0), h);
                draw_tri();
            }
        } else {
            viewport(0, 0, w, h);
            draw_tri();
        }
}
