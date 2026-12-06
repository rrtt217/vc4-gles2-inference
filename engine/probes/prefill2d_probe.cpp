// M0 hardware probe for Tier 2 2D height-batched prefill (`W x B`).
//
// Evaluates running the engine's actual `kernel_gen` matvec bodies on `W x B`
// targets (`B = 1, 2, 4, 8`) where `gl_FragCoord.y` selects the token row
// `ay = (float(int(gl_FragCoord.y)) + 0.5) / xh` from stacked `W_x x B`
// activation (and `W_r x B` residual) textures:
//
//   Section 1: Batch scaling (`B = 1, 2, 4, 8`) on 4 MiniMind3 kernels
//     - q8_pair_swiglu  (1216 x 768, W=608, strip=2, lean=true)
//     - q8_add_pair     ( 768 x1216, W=384, strip=2, lean=true)
//     - q8_pair_logits  (1536 x 768, W=768, strip=2, lean=true)
//     - q4_pair_swiglu4 (1216 x 768, W=608, strip=1, q4_lean=true, dma-buf RGBA4)
//     Checks byte-exactness vs unmodified B=1 baseline, B=1 patched vs baseline
//     overhead, wall ms/tok (with per-draw glFinish), and PERFCNT=1 counters.
//
//   Section 2: VC4 kDrawCap (= 1024) / strip_w behaviour on 2D targets (`W x B`)
//     - Test A: q8_pair_swiglu 608 x B (B=4, 8): full vs strip 1024/B (nofin/fin)
//     - Test B: q8_pair_logits 1024 x B (B=1, 4, 8): full vs strip 1024/B (nofin)
//     - Test C: q8_single_row 1536 x B (B=1, 4, 8, W>1024): full vs 1024 vs 1024/B
//
// build: make -C engine probes/prefill2d_probe[_pi]
// run:   PERFCNT=1 ./probes/prefill2d_probe[_pi]
#include "egl_surfaceless.h"
#include "matvec_bench.h"
#include "perfcnt.h"

#include "core/xformat.h"
#include "gpu/gpu_internal.h"
#include "shaders/kernel_gen.h"

#include <GLES2/gl2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using std::string;
using std::vector;

bool gpu_q4_shift() { return false; }
void gl_state_forget_bindings() {}

namespace {

constexpr int kProbeDrawCap = 1024;
constexpr int kMaxB = 8;

struct Q4Tex {
    GLuint tex = 0;
    bool dmabuf = false;
};

Q4Tex make_q4_tex(int w, int h, const vector<uint16_t>& words, const char* tag) {
    Q4Tex out;
    if (GLuint imp = gpu_dmabuf_texture(w, h, words.data())) {
        out.tex = imp;
        out.dmabuf = true;
        printf("  [q4] %s (%dx%d): dma-buf tiled RGBA4 import\n", tag, w, h);
        return out;
    }
    GLuint t = 0;
    glGenTextures(1, &t);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, t);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4,
                 words.data());
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    out.tex = t;
    out.dmabuf = false;
    printf("  [q4] %s (%dx%d): glTexImage2D RGBA4444 fallback\n", tag, w, h);
    return out;
}

string patch_batched_y(const string& src, int expected_repl, const char* name) {
    const string main_hdr = "void main(){";
    const size_t pos = src.find(main_hdr);
    if (pos == string::npos) {
        fprintf(stderr, "patch_batched_y(%s): missing 'void main(){'\n", name);
        abort();
    }
    string out = src;
    out.insert(pos + main_hdr.size(), "float ay=(float(int(gl_FragCoord.y))+0.5)/xh;");
    out.insert(pos, "uniform float xh;");
    const string from = ",0.5));";
    const string to = ",ay));";
    int count = 0;
    for (size_t at = out.find(from); at != string::npos; at = out.find(from, at + to.size())) {
        out.replace(at, from.size(), to);
        ++count;
    }
    if (count != expected_repl) {
        fprintf(stderr, "patch_batched_y(%s): expected %d replacements of ',0.5));', got %d\n",
                name, expected_repl, count);
        abort();
    }
    return out;
}

void clear_sentinel(MbTarget& out) {
    glBindFramebuffer(GL_FRAMEBUFFER, out.fbo);
    glViewport(0, 0, out.w, out.h);
    glClearColor(0.13f, 0.27f, 0.41f, 0.55f);
    glClear(GL_COLOR_BUFFER_BIT);
    glFinish();
}

struct DiffInfo {
    int mismatches = 0;
    int first_b = -1;
    int first_x = -1;
    int first_c = -1;
    uint8_t got_byte = 0;
    uint8_t exp_byte = 0;
};

DiffInfo check_rows(const vector<uint8_t>& got, const vector<vector<uint8_t>>& refs, int w, int B) {
    DiffInfo d;
    const size_t row_bytes = (size_t)w * 4;
    for (int b = 0; b < B; ++b) {
        const uint8_t* gp = got.data() + (size_t)b * row_bytes;
        const uint8_t* rp = refs[(size_t)b].data();
        for (int x = 0; x < w; ++x) {
            for (int c = 0; c < 4; ++c) {
                const size_t idx = (size_t)x * 4 + (size_t)c;
                if (gp[idx] != rp[idx]) {
                    if (d.mismatches == 0) {
                        d.first_b = b;
                        d.first_x = x;
                        d.first_c = c;
                        d.got_byte = gp[idx];
                        d.exp_byte = rp[idx];
                    }
                    ++d.mismatches;
                }
            }
        }
    }
    return d;
}

double nonzero_frac(const vector<uint8_t>& buf) {
    size_t nz = 0;
    for (uint8_t v : buf)
        if (v != 0) ++nz;
    return buf.empty() ? 0.0 : (double)nz / (double)buf.size();
}

struct PerfStats {
    bool valid = false;
    double frag_ms_tok = 0;
    double exec_ms_tok = 0;
    double idle_ms_tok = 0;
    double tmu_ms_tok = 0;
    double quads_tok = 0;
    double fep_q_tok = 0;
};

void bind_and_draw_strips(GLuint prog, const vector<GLuint>& texs, MbTarget& out,
                          int w, int B, int strip_w, bool finish_each_strip) {
    glBindFramebuffer(GL_FRAMEBUFFER, out.fbo);
    glUseProgram(prog);
    const GLint xh_loc = glGetUniformLocation(prog, "xh");
    if (xh_loc >= 0) glUniform1f(xh_loc, (float)B);
    for (size_t i = 0; i < texs.size(); ++i) {
        glActiveTexture(GL_TEXTURE0 + (GLenum)i);
        glBindTexture(GL_TEXTURE_2D, texs[i]);
    }
    for (int x0 = 0; x0 < w; x0 += strip_w) {
        const int sw = std::min(strip_w, w - x0);
        glViewport(x0, 0, sw, B);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        if (finish_each_strip) glFinish();
    }
    if (!finish_each_strip) glFinish();
}

double measure_wall(GLuint prog, const vector<GLuint>& texs, MbTarget& out,
                    int w, int B, int strip_w, bool finish_each_strip,
                    int iters = 4, int runs = 3) {
    bind_and_draw_strips(prog, texs, out, w, B, strip_w, finish_each_strip);
    vector<double> ms;
    ms.reserve((size_t)runs);
    for (int r = 0; r < runs; ++r) {
        glFinish();
        auto t0 = MbClock::now();
        for (int i = 0; i < iters; ++i)
            bind_and_draw_strips(prog, texs, out, w, B, strip_w, finish_each_strip);
        ms.push_back(mb_ms(t0) / (double)iters);
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

PerfStats measure_perf(PerfMon& pm, bool pm_ok, GLuint prog, const vector<GLuint>& texs,
                       MbTarget& out, int w, int B, int strip_w, bool finish_each_strip,
                       int iters = 4) {
    PerfStats ps;
    if (!pm_ok) return ps;
    glFinish();
    pm.begin();
    for (int i = 0; i < iters; ++i)
        bind_and_draw_strips(prog, texs, out, w, B, strip_w, finish_each_strip);
    PerfMon::Sample s = pm.end();
    if (s.value.size() != pm.picked_count()) return ps;

    const double to_ms_tok = 1.0 / (pm.qpus() * PERFCNT_CLOCK_MHZ * 1000.0) / (double)(iters * B);
    const double tok_div = (double)(iters * B);
    ps.valid = true;
    for (size_t k = 0; k < pm.picked_count(); ++k) {
        const string& n = pm.picked_name(k);
        const double v = (double)s.value[k];
        if (n.find("clk-cycles-fragment-shading") != string::npos) ps.frag_ms_tok = v * to_ms_tok;
        else if (n.find("executing-valid-instr") != string::npos) ps.exec_ms_tok = v * to_ms_tok;
        else if (n.find("idle-clk-cycles") != string::npos) ps.idle_ms_tok = v * to_ms_tok;
        else if (n.find("waiting-TMU") != string::npos) ps.tmu_ms_tok = v * to_ms_tok;
        else if (n.find("text-quads-processed") != string::npos) ps.quads_tok = v / tok_div;
        else if (n.find("FEP-valid-quads") != string::npos) ps.fep_q_tok = v / tok_div;
    }
    return ps;
}

void print_arm_row(const char* label, int w, int B, int draws, double ms_draw,
                   double base_ms_tok, const DiffInfo& diff, const PerfStats& ps) {
    const double ms_tok = ms_draw / (double)B;
    const double spd = (ms_tok > 0.0 && base_ms_tok > 0.0) ? (base_ms_tok / ms_tok) : 0.0;
    printf("  %-14s %4dx%-2d d=%-3d wall=%7.3f/d %7.3f/tok (%5.2fx)",
           label, w, B, draws, ms_draw, ms_tok, spd);
    if (ps.valid) {
        printf(" frag=%6.3f exec=%6.3f idle=%6.3f tmu=%6.3f q=%.0f fep=%.0f",
               ps.frag_ms_tok, ps.exec_ms_tok, ps.idle_ms_tok, ps.tmu_ms_tok,
               ps.quads_tok, ps.fep_q_tok);
    }
    if (diff.mismatches == 0) {
        printf("  EXACT\n");
    } else {
        printf("  MISMATCH(%d @ b=%d x=%d c=%d got=0x%02x exp=0x%02x)\n",
               diff.mismatches, diff.first_b, diff.first_x, diff.first_c,
               diff.got_byte, diff.exp_byte);
    }
}

void set_common_samplers(GLuint p, const char* const* names, int n) {
    glUseProgram(p);
    for (int i = 0; i < n; ++i)
        glUniform1i(glGetUniformLocation(p, names[i]), i);
}

struct KernelSpec {
    const char* name;
    int W;
    int cols;
    string base_src;
    string batch_src;
    vector<GLuint> weight_texs;  // W1/W2/P1/P2 (before X, R)
    bool has_res = false;
    vector<const char*> sampler_names;
    int n_samplers = 0;
    float s1 = 0.0f;
    float s2 = 0.0f;
    const char* u1 = nullptr;
    const char* u2 = nullptr;
};

void apply_uniforms(GLuint p, const KernelSpec& k) {
    set_common_samplers(p, k.sampler_names.data(), k.n_samplers);
    if (k.u1) glUniform1f(glGetUniformLocation(p, k.u1), k.s1);
    if (k.u2) glUniform1f(glGetUniformLocation(p, k.u2), k.s2);
}

GLuint make_stacked_x_tex(const vector<vector<float>>& xv, int cols, int B) {
    const int tx = x_texels(cols, XFormat::I16_2);
    vector<uint8_t> buf((size_t)tx * 4 * (size_t)B);
    for (int b = 0; b < B; ++b) {
        vector<float> slice(xv[(size_t)b].begin(), xv[(size_t)b].begin() + cols);
        vector<uint8_t> row = x_pack(slice, XFormat::I16_2);
        memcpy(buf.data() + (size_t)b * (size_t)tx * 4, row.data(), (size_t)tx * 4);
    }
    return mb_texture(tx, B, buf);
}

GLuint make_stacked_r_tex(const vector<vector<float>>& rv, int rows, int B) {
    const int tr = x_texels(rows, XFormat::I16_2);
    vector<uint8_t> buf((size_t)tr * 4 * (size_t)B);
    for (int b = 0; b < B; ++b) {
        vector<float> slice(rv[(size_t)b].begin(), rv[(size_t)b].begin() + rows);
        vector<uint8_t> row = x_pack(slice, XFormat::I16_2);
        memcpy(buf.data() + (size_t)b * (size_t)tr * 4, row.data(), (size_t)tr * 4);
    }
    return mb_texture(tr, B, buf);
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    EglSurfaceless e = egl_surfaceless_init(2);
    if (!e.ok()) return 1;
    gpu_dmabuf_init(e.dpy);

    printf("== prefill2d_probe ==\nrenderer: %s\nversion:  %s\n",
           (const char*)glGetString(GL_RENDERER), (const char*)glGetString(GL_VERSION));
    mb_quad();

    PerfMon pm;
    bool pm_ok = false;
    if (perfcnt_enabled()) {
        if (!pm.missing()) {
            pm_ok = pm.pick({
                "clk-cycles-fragment-shading",
                "executing-valid-instr",
                "idle-clk-cycles",
                "waiting-TMU",
                "text-quads-processed",
                "FEP-valid-quads",
            });
            printf("PERFCNT: active (%zu counters)\n", pm.picked_count());
        }
    }

    // Generate 8 distinct activation vectors (max cols = 1216) and 8 distinct
    // residual vectors (max rows = 768).
    vector<vector<float>> xv(kMaxB, vector<float>(1216));
    vector<vector<float>> rv(kMaxB, vector<float>(768));
    for (int b = 0; b < kMaxB; ++b) {
        for (int i = 0; i < 1216; ++i) {
            xv[(size_t)b][(size_t)i] =
                0.8f * sinf((float)(i + 1) * (0.29f + 0.07f * (float)b) + 0.5f * (float)b);
        }
        for (int i = 0; i < 768; ++i) {
            rv[(size_t)b][(size_t)i] =
                0.75f * cosf((float)(i + 1) * (0.19f + 0.05f * (float)b) + 0.3f * (float)b);
        }
    }

    // Shared synthetic weights:
    // - 1216 x 768 q8 (for q8_pair_swiglu W1, W2, and subset 768x1216 for q8_add_pair)
    // - 1536 x 768 q8 (for q8_pair_logits and q8_single_row)
    // - 2048 x 768 q8 (for Test B draw-cap at max VC4 texture height)
    auto make_q8_buf = [](int rows, int cols, uint32_t mul, uint32_t add) {
        vector<uint8_t> buf((size_t)(cols / 4) * (size_t)rows * 4);
        for (size_t i = 0; i < buf.size(); ++i)
            buf[i] = (uint8_t)((i * mul + add) % 255u);
        return buf;
    };

    const GLuint w_1216x768_a = mb_texture(768 / 4, 1216, make_q8_buf(1216, 768, 37, 11));
    const GLuint w_1216x768_b = mb_texture(768 / 4, 1216, make_q8_buf(1216, 768, 53, 7));
    const GLuint w_768x1216 = mb_texture(1216 / 4, 768, make_q8_buf(768, 1216, 41, 19));
    const GLuint w_1536x768 = mb_texture(768 / 4, 1536, make_q8_buf(1536, 768, 29, 23));
    const GLuint w_2048x768 = mb_texture(768 / 4, 2048, make_q8_buf(2048, 768, 31, 17));

    // q4 weights & group params for 1216 x 768:
    // W1, W2 are 192 x 1216 RGBA4 (uint16_t); P1, P2 are 24 x 1216 RGBA8.
    vector<uint16_t> q4_w1((size_t)(768 / 4) * 1216);
    vector<uint16_t> q4_w2((size_t)(768 / 4) * 1216);
    for (size_t i = 0; i < q4_w1.size(); ++i) {
        const uint16_t n0 = (uint16_t)((i * 7 + 3) & 0xF);
        const uint16_t n1 = (uint16_t)((i * 11 + 5) & 0xF);
        const uint16_t n2 = (uint16_t)((i * 13 + 1) & 0xF);
        const uint16_t n3 = (uint16_t)((i * 5 + 9) & 0xF);
        q4_w1[i] = (uint16_t)(n0 | (n1 << 4) | (n2 << 8) | (n3 << 12));
        const uint16_t m0 = (uint16_t)((i * 3 + 7) & 0xF);
        const uint16_t m1 = (uint16_t)((i * 9 + 2) & 0xF);
        const uint16_t m2 = (uint16_t)((i * 15 + 4) & 0xF);
        const uint16_t m3 = (uint16_t)((i * 6 + 11) & 0xF);
        q4_w2[i] = (uint16_t)(m0 | (m1 << 4) | (m2 << 8) | (m3 << 12));
    }
    const Q4Tex q4t1 = make_q4_tex(768 / 4, 1216, q4_w1, "q4_w1");
    const Q4Tex q4t2 = make_q4_tex(768 / 4, 1216, q4_w2, "q4_w2");

    auto make_q4_param_tex = [](int groups, int rows, uint32_t salt) {
        vector<uint8_t> p((size_t)groups * (size_t)rows * 4);
        for (int idx = 0; idx < groups * rows; ++idx) {
            const uint8_t sg = (uint8_t)(20 + ((idx + (int)salt) % 40));
            const int mn_i16 = -((int)sg * 7 + (int)sg / 2) + (((idx + (int)salt) % 17) - 8);
            const uint16_t mn_u = (uint16_t)(int16_t)mn_i16;
            p[(size_t)idx * 4 + 0] = 0;
            p[(size_t)idx * 4 + 1] = sg;
            p[(size_t)idx * 4 + 2] = (uint8_t)(mn_u >> 8);
            p[(size_t)idx * 4 + 3] = (uint8_t)(mn_u & 0xFF);
        }
        return mb_texture(groups, rows, p);
    };
    const GLuint p1_tex = make_q4_param_tex(768 / 32, 1216, 0);
    const GLuint p2_tex = make_q4_param_tex(768 / 32, 1216, 13);

    // Pre-build stacked X and R textures for B in {1, 2, 4, 8}
    const int Bs[] = {1, 2, 4, 8};
    GLuint x768_tex[9] = {};
    GLuint x1216_tex[9] = {};
    GLuint r768_tex[9] = {};
    for (int B : Bs) {
        x768_tex[B] = make_stacked_x_tex(xv, 768, B);
        x1216_tex[B] = make_stacked_x_tex(xv, 1216, B);
        r768_tex[B] = make_stacked_r_tex(rv, 768, B);
    }
    vector<GLuint> x768_b1_each(kMaxB), x1216_b1_each(kMaxB), r768_b1_each(kMaxB);
    for (int b = 0; b < kMaxB; ++b) {
        vector<vector<float>> one_x = {xv[(size_t)b]};
        vector<vector<float>> one_r = {rv[(size_t)b]};
        x768_b1_each[(size_t)b] = make_stacked_x_tex(one_x, 768, 1);
        x1216_b1_each[(size_t)b] = make_stacked_x_tex(one_x, 1216, 1);
        r768_b1_each[(size_t)b] = make_stacked_r_tex(one_r, 768, 1);
    }

    // Build the 4 Section-1 kernel specs
    vector<KernelSpec> specs;
    {
        KMatvec s = kg_q8_pair_swiglu(1216, 768, false, 0);
        s.act = XFormat::I16_2;
        s.strip = 2;
        s.lean = true;
        KernelSpec k;
        k.name = "q8_pair_swiglu";
        k.W = 608;
        k.cols = 768;
        k.base_src = kg_matvec(s);
        k.batch_src = patch_batched_y(k.base_src, 4, k.name);
        k.weight_texs = {w_1216x768_a, w_1216x768_b};
        k.sampler_names = {"W1", "W2", "X"};
        k.n_samplers = 3;
        k.u1 = "ws1"; k.u2 = "ws2";
        k.s1 = 1.0f / 16.0f; k.s2 = 1.0f / 16.0f;
        specs.push_back(std::move(k));
    }
    {
        KMatvec s = kg_q8_add_pair(768, 1216, false, false);
        s.act = XFormat::I16_2;
        s.res = XFormat::I16_2;
        s.out = XFormat::I16_2;
        s.strip = 2;
        s.lean = true;
        KernelSpec k;
        k.name = "q8_add_pair";
        k.W = 384;
        k.cols = 1216;
        k.base_src = kg_matvec(s);
        k.batch_src = patch_batched_y(k.base_src, 5, k.name);
        k.weight_texs = {w_768x1216};
        k.has_res = true;
        k.sampler_names = {"W", "X", "R"};
        k.n_samplers = 3;
        k.u1 = "ws";
        k.s1 = 1.0f / 16.0f;
        specs.push_back(std::move(k));
    }
    {
        KMatvec s = kg_q8_pair_logits(1536, 768, false);
        s.act = XFormat::I16_2;
        s.strip = 2;
        s.lean = true;
        KernelSpec k;
        k.name = "q8_pair_logits";
        k.W = 768;
        k.cols = 768;
        k.base_src = kg_matvec(s);
        k.batch_src = patch_batched_y(k.base_src, 4, k.name);
        k.weight_texs = {w_1536x768};
        k.sampler_names = {"W", "X"};
        k.n_samplers = 2;
        k.u1 = "ws";
        k.s1 = 1.0f / 16.0f;
        specs.push_back(std::move(k));
    }
    {
        KMatvec s = kg_q4_pair_swiglu4(1216, 768, XFormat::I16_2, true, 0);
        s.strip = 1;
        s.q4_lean = true;
        KernelSpec k;
        k.name = "q4_pair_swiglu4";
        k.W = 608;
        k.cols = 768;
        k.base_src = kg_matvec(s);
        k.batch_src = patch_batched_y(k.base_src, 4, k.name);
        k.weight_texs = {q4t1.tex, q4t2.tex, p1_tex, p2_tex};
        k.sampler_names = {"W1", "W2", "X", "P1", "P2"};
        k.n_samplers = 5;
        k.u1 = "ps1"; k.u2 = "ps2";
        k.s1 = 1.0f / 8.0f; k.s2 = 1.0f / 8.0f;
        specs.push_back(std::move(k));
    }

    // Store compiled progs & reference rows for Section 2 reuse
    vector<GLuint> base_progs(specs.size()), batch_progs(specs.size());
    vector<vector<vector<uint8_t>>> all_refs(specs.size(), vector<vector<uint8_t>>(kMaxB));
    bool any_mismatch = false;

    printf("\n=== Section 1: Batch scaling (W x B single draw, glFinish per draw) ===\n");
    for (size_t si = 0; si < specs.size(); ++si) {
        const KernelSpec& k = specs[si];
        if (k.base_src.empty() || k.batch_src.empty()) {
            fprintf(stderr, "empty shader for %s\n", k.name);
            return 1;
        }
        const GLuint p_base = mb_program(k.base_src);
        const GLuint p_batch = mb_program(k.batch_src);
        if (!p_base || !p_batch) return 1;
        base_progs[si] = p_base;
        batch_progs[si] = p_batch;

        auto make_tex_list = [&](GLuint xtex, GLuint rtex) {
            vector<GLuint> ts;
            if (strcmp(k.name, "q4_pair_swiglu4") == 0) {
                ts = {k.weight_texs[0], k.weight_texs[1], xtex, k.weight_texs[2], k.weight_texs[3]};
            } else {
                ts = k.weight_texs;
                ts.push_back(xtex);
                if (k.has_res) ts.push_back(rtex);
            }
            return ts;
        };

        // Compute unmodified B=1 reference for each b=0..7
        MbTarget ref_t = mb_target(k.W, 1);
        apply_uniforms(p_base, k);
        for (int b = 0; b < kMaxB; ++b) {
            const GLuint x1 = (k.cols == 1216) ? x1216_b1_each[(size_t)b] : x768_b1_each[(size_t)b];
            const GLuint r1 = r768_b1_each[(size_t)b];
            clear_sentinel(ref_t);
            bind_and_draw_strips(p_base, make_tex_list(x1, r1), ref_t, k.W, 1, k.W, true);
            all_refs[si][(size_t)b] = mb_read(ref_t);
        }
        const bool distinct = (all_refs[si][0] != all_refs[si][1]);
        const double nz = nonzero_frac(all_refs[si][0]);
        printf("\n[%s] W=%d cols=%d ref0!=ref1=%s nz=%.1f%%\n",
               k.name, k.W, k.cols, distinct ? "YES" : "NO", nz * 100.0);
        if (!distinct || nz < 0.05) {
            fprintf(stderr, "WARNING: %s reference output appears trivial!\n", k.name);
        }

        // Measure unmodified B=1 baseline
        const vector<GLuint> ts_b1 = make_tex_list(
            k.cols == 1216 ? x1216_tex[1] : x768_tex[1], r768_tex[1]);
        clear_sentinel(ref_t);
        bind_and_draw_strips(p_base, ts_b1, ref_t, k.W, 1, k.W, true);
        const DiffInfo d_base = check_rows(mb_read(ref_t), all_refs[si], k.W, 1);
        const double base_ms = measure_wall(p_base, ts_b1, ref_t, k.W, 1, k.W, true);
        const PerfStats base_ps = measure_perf(pm, pm_ok, p_base, ts_b1, ref_t, k.W, 1, k.W, true);
        print_arm_row("base_B1", k.W, 1, 1, base_ms, base_ms, d_base, base_ps);
        glDeleteFramebuffers(1, &ref_t.fbo);
        glDeleteTextures(1, &ref_t.tex);

        // Measure batched shader for B = 1, 2, 4, 8
        apply_uniforms(p_batch, k);
        for (int B : Bs) {
            MbTarget out = mb_target(k.W, B);
            const vector<GLuint> ts = make_tex_list(
                k.cols == 1216 ? x1216_tex[B] : x768_tex[B], r768_tex[B]);
            clear_sentinel(out);
            bind_and_draw_strips(p_batch, ts, out, k.W, B, k.W, true);
            const vector<uint8_t> got = mb_read(out);
            const DiffInfo d = check_rows(got, all_refs[si], k.W, B);
            if (d.mismatches > 0) any_mismatch = true;
            const double ms = measure_wall(p_batch, ts, out, k.W, B, k.W, true);
            const PerfStats ps = measure_perf(pm, pm_ok, p_batch, ts, out, k.W, B, k.W, true);
            char lbl[32];
            snprintf(lbl, sizeof lbl, B == 1 ? "b1_2d" : "batch_B%d", B);
            print_arm_row(lbl, k.W, B, 1, ms, base_ms, d, ps);
            glDeleteFramebuffers(1, &out.fbo);
            glDeleteTextures(1, &out.tex);
        }
    }

    printf("\n=== Section 2: kDrawCap / strip_w on 2D targets (W x B) ===\n");

    // Test A: q8_pair_swiglu (1216 x 768, W = 608) at B = 4 (2432 frags) and B = 8 (4864 frags)
    {
        const KernelSpec& k = specs[0];
        const GLuint p = batch_progs[0];
        apply_uniforms(p, k);
        printf("\n[Test A: q8_pair_swiglu W=%d]\n", k.W);
        for (int B : {4, 8}) {
            MbTarget out = mb_target(k.W, B);
            const vector<GLuint> ts = {w_1216x768_a, w_1216x768_b, x768_tex[B]};
            const int cap_w = kProbeDrawCap / B;
            const int cap_draws = (k.W + cap_w - 1) / cap_w;

            // full
            clear_sentinel(out);
            bind_and_draw_strips(p, ts, out, k.W, B, k.W, false);
            DiffInfo d0 = check_rows(mb_read(out), all_refs[0], k.W, B);
            if (d0.mismatches) any_mismatch = true;
            double ms0 = measure_wall(p, ts, out, k.W, B, k.W, false);
            PerfStats ps0 = measure_perf(pm, pm_ok, p, ts, out, k.W, B, k.W, false);
            char lbl0[32]; snprintf(lbl0, sizeof lbl0, "A_B%d_full", B);
            print_arm_row(lbl0, k.W, B, 1, ms0, ms0 / (double)B, d0, ps0);

            // cap_nofin
            clear_sentinel(out);
            bind_and_draw_strips(p, ts, out, k.W, B, cap_w, false);
            DiffInfo d1 = check_rows(mb_read(out), all_refs[0], k.W, B);
            if (d1.mismatches) any_mismatch = true;
            double ms1 = measure_wall(p, ts, out, k.W, B, cap_w, false);
            PerfStats ps1 = measure_perf(pm, pm_ok, p, ts, out, k.W, B, cap_w, false);
            char lbl1[32]; snprintf(lbl1, sizeof lbl1, "A_B%d_cap_nf", B);
            print_arm_row(lbl1, k.W, B, cap_draws, ms1, ms0 / (double)B, d1, ps1);

            // cap_fin
            clear_sentinel(out);
            bind_and_draw_strips(p, ts, out, k.W, B, cap_w, true);
            DiffInfo d2 = check_rows(mb_read(out), all_refs[0], k.W, B);
            if (d2.mismatches) any_mismatch = true;
            double ms2 = measure_wall(p, ts, out, k.W, B, cap_w, true);
            PerfStats ps2 = measure_perf(pm, pm_ok, p, ts, out, k.W, B, cap_w, true);
            char lbl2[32]; snprintf(lbl2, sizeof lbl2, "A_B%d_cap_fin", B);
            print_arm_row(lbl2, k.W, B, cap_draws, ms2, ms0 / (double)B, d2, ps2);

            glDeleteFramebuffers(1, &out.fbo);
            glDeleteTextures(1, &out.tex);
        }
    }

    // Test B: q8_pair_logits (2048 x 768, W = 1024) at B = 1, 4, 8
    {
        KMatvec sb = kg_q8_pair_logits(2048, 768, false);
        sb.act = XFormat::I16_2;
        sb.strip = 2;
        sb.lean = true;
        const string src_b_base = kg_matvec(sb);
        const string src_b_batch = patch_batched_y(src_b_base, 4, "TestB");
        const GLuint pb_base = mb_program(src_b_base);
        const GLuint pb_batch = mb_program(src_b_batch);
        if (!pb_base || !pb_batch) return 1;
        const int W = 1024;
        const char* sn[] = {"W", "X"};
        set_common_samplers(pb_base, sn, 2);
        glUniform1f(glGetUniformLocation(pb_base, "ws"), 1.0f / 16.0f);
        vector<vector<uint8_t>> refs_b(kMaxB);
        MbTarget rt = mb_target(W, 1);
        for (int b = 0; b < kMaxB; ++b) {
            clear_sentinel(rt);
            bind_and_draw_strips(pb_base, {w_2048x768, x768_b1_each[(size_t)b]}, rt, W, 1, W, true);
            refs_b[(size_t)b] = mb_read(rt);
        }
        glDeleteFramebuffers(1, &rt.fbo);
        glDeleteTextures(1, &rt.tex);

        set_common_samplers(pb_batch, sn, 2);
        glUniform1f(glGetUniformLocation(pb_batch, "ws"), 1.0f / 16.0f);
        printf("\n[Test B: q8_pair_logits 2048x768 W=%d]\n", W);
        double base_b1_tok = 0.0;
        for (int B : {1, 4, 8}) {
            MbTarget out = mb_target(W, B);
            const vector<GLuint> ts = {w_2048x768, x768_tex[B]};
            const int cap_w = kProbeDrawCap / B;
            const int cap_draws = (W + cap_w - 1) / cap_w;

            clear_sentinel(out);
            bind_and_draw_strips(pb_batch, ts, out, W, B, W, false);
            DiffInfo d0 = check_rows(mb_read(out), refs_b, W, B);
            if (d0.mismatches) any_mismatch = true;
            double ms0 = measure_wall(pb_batch, ts, out, W, B, W, false);
            PerfStats ps0 = measure_perf(pm, pm_ok, pb_batch, ts, out, W, B, W, false);
            if (B == 1) base_b1_tok = ms0;
            char lbl0[32]; snprintf(lbl0, sizeof lbl0, "B_B%d_full", B);
            print_arm_row(lbl0, W, B, 1, ms0, base_b1_tok, d0, ps0);

            if (B > 1) {
                clear_sentinel(out);
                bind_and_draw_strips(pb_batch, ts, out, W, B, cap_w, false);
                DiffInfo d1 = check_rows(mb_read(out), refs_b, W, B);
                if (d1.mismatches) any_mismatch = true;
                double ms1 = measure_wall(pb_batch, ts, out, W, B, cap_w, false);
                PerfStats ps1 = measure_perf(pm, pm_ok, pb_batch, ts, out, W, B, cap_w, false);
                char lbl1[32]; snprintf(lbl1, sizeof lbl1, "B_B%d_cap_nf", B);
                print_arm_row(lbl1, W, B, cap_draws, ms1, base_b1_tok, d1, ps1);
            }
            glDeleteFramebuffers(1, &out.fbo);
            glDeleteTextures(1, &out.tex);
        }
    }

    // Test C: q8_single_row (1536 x 768, W = 1536 > 1024) at B = 1, 4, 8
    {
        KMatvec sc = kg_q8_single_row(1536, 768, XFormat::I24_1, false);
        sc.act = XFormat::I16_2;
        sc.strip = 2;
        const string src_c_base = kg_matvec(sc);
        const string src_c_batch = patch_batched_y(src_c_base, 4, "TestC");
        const GLuint pc_base = mb_program(src_c_base);
        const GLuint pc_batch = mb_program(src_c_batch);
        if (!pc_base || !pc_batch) return 1;
        const int W = 1536;
        const char* sn[] = {"W", "X"};
        set_common_samplers(pc_base, sn, 2);
        glUniform1f(glGetUniformLocation(pc_base, "ws"), 1.0f / 1024.0f);
        vector<vector<uint8_t>> refs_c(kMaxB);
        MbTarget rt = mb_target(W, 1);
        for (int b = 0; b < kMaxB; ++b) {
            clear_sentinel(rt);
            bind_and_draw_strips(pc_base, {w_1536x768, x768_b1_each[(size_t)b]}, rt,
                                 W, 1, kProbeDrawCap, true);
            refs_c[(size_t)b] = mb_read(rt);
        }
        glDeleteFramebuffers(1, &rt.fbo);
        glDeleteTextures(1, &rt.tex);

        set_common_samplers(pc_batch, sn, 2);
        glUniform1f(glGetUniformLocation(pc_batch, "ws"), 1.0f / 1024.0f);
        printf("\n[Test C: q8_single_row 1536x768 W=%d (>kDrawCap)]\n", W);
        double base_c1_tok = 0.0;
        for (int B : {1, 4, 8}) {
            MbTarget out = mb_target(W, B);
            const vector<GLuint> ts = {w_1536x768, x768_tex[B]};
            const int cap_w = kProbeDrawCap / B;
            const int cap_draws = (W + cap_w - 1) / cap_w;

            // full_1536 (1 draw)
            clear_sentinel(out);
            bind_and_draw_strips(pc_batch, ts, out, W, B, W, false);
            DiffInfo d0 = check_rows(mb_read(out), refs_c, W, B);
            if (d0.mismatches) any_mismatch = true;
            double ms0 = measure_wall(pc_batch, ts, out, W, B, W, false);
            PerfStats ps0 = measure_perf(pm, pm_ok, pc_batch, ts, out, W, B, W, false);

            // w1024_nofin (2 strips)
            clear_sentinel(out);
            bind_and_draw_strips(pc_batch, ts, out, W, B, kProbeDrawCap, false);
            DiffInfo d1 = check_rows(mb_read(out), refs_c, W, B);
            if (d1.mismatches) any_mismatch = true;
            double ms1 = measure_wall(pc_batch, ts, out, W, B, kProbeDrawCap, false);
            PerfStats ps1 = measure_perf(pm, pm_ok, pc_batch, ts, out, W, B, kProbeDrawCap, false);
            if (B == 1) base_c1_tok = ms1;

            // w1024_fin (2 strips)
            clear_sentinel(out);
            bind_and_draw_strips(pc_batch, ts, out, W, B, kProbeDrawCap, true);
            DiffInfo d2 = check_rows(mb_read(out), refs_c, W, B);
            if (d2.mismatches) any_mismatch = true;
            double ms2 = measure_wall(pc_batch, ts, out, W, B, kProbeDrawCap, true);
            PerfStats ps2 = measure_perf(pm, pm_ok, pc_batch, ts, out, W, B, kProbeDrawCap, true);

            char lbl0[32], lbl1[32], lbl2[32];
            snprintf(lbl0, sizeof lbl0, "C_B%d_full", B);
            snprintf(lbl1, sizeof lbl1, "C_B%d_w1024_nf", B);
            snprintf(lbl2, sizeof lbl2, "C_B%d_w1024_fn", B);
            print_arm_row(lbl0, W, B, 1, ms0, base_c1_tok, d0, ps0);
            print_arm_row(lbl1, W, B, 2, ms1, base_c1_tok, d1, ps1);
            print_arm_row(lbl2, W, B, 2, ms2, base_c1_tok, d2, ps2);

            if (B > 1) {
                clear_sentinel(out);
                bind_and_draw_strips(pc_batch, ts, out, W, B, cap_w, false);
                DiffInfo d3 = check_rows(mb_read(out), refs_c, W, B);
                if (d3.mismatches) any_mismatch = true;
                double ms3 = measure_wall(pc_batch, ts, out, W, B, cap_w, false);
                PerfStats ps3 = measure_perf(pm, pm_ok, pc_batch, ts, out, W, B, cap_w, false);
                char lbl3[32]; snprintf(lbl3, sizeof lbl3, "C_B%d_cap_nf", B);
                print_arm_row(lbl3, W, B, cap_draws, ms3, base_c1_tok, d3, ps3);
            }
            glDeleteFramebuffers(1, &out.fbo);
            glDeleteTextures(1, &out.tex);
        }
    }

    gpu_dmabuf_release_all();
    printf("\nSUMMARY: %s\n", any_mismatch ? "SOME MISMATCHES" : "ALL ARMS EXACT");
    return any_mismatch ? 1 : 0;
}
