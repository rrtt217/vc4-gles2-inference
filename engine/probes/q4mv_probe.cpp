// Synthetic INT4 kernels, no model: the plain matvec (matvec_i4) at 64x64 and
// the fused FFN gate (matvec_i4_pair_swiglu) at 304-2048 rows x 768 cols,
// timed and hashed.  The row sweep is the instrument behind WORKLOG 8b/8c:
// the engine issues two 1216-row chunk draws per layer, and the sweep prices
// a single larger draw against them up to this driver GL_MAX_TEXTURE_SIZE
// (2048) - a matrix taller than that cannot be uploaded, so the sweep must
// stop there and the probe must check the upload.  Q4_MV4 selects the vec4
// tap/dot form (default off; it measured 21% slower at 2432 rows, which was
// an empty-texture draw - see docs/performance.md 8c).
// It started as the test for WORKLOG item 0 (Q4_EXACTFAST): with the integer
// unpack the gate ran 0.24 ms instead of 11.92 ms with 16/32 bytes different,
// i.e. the vc4 backend dropped the loop and the result was wrong.  The engine
// no longer has that path; the probe stays as a kernel-level timing and
// determinism check and as the evidence for that result.
#include "gpu/gpu.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace std;

static unsigned rng = 12345u;
static unsigned next() { rng = rng * 1103515245u + 12345u; return rng >> 8; }

static Mat make_mat(int rows, int cols) {
    Mat m;
    m.rows = rows;
    m.cols = cols;
    m.type = WeightType::INT4;
    m.group = 32;
    m.groups = (cols + m.group - 1) / m.group;
    m.q4.assign((size_t)rows * cols / 2, 0);
    for (size_t i = 0; i < m.q4.size(); ++i) m.q4[i] = (uint8_t)next();
    m.q4_scale.resize((size_t)rows * m.groups);
    m.q4_min.resize((size_t)rows * m.groups);
    for (size_t i = 0; i < m.q4_scale.size(); ++i) {
        m.q4_scale[i] = (int16_t)(next() & 0x7fff);
        m.q4_min[i] = (int16_t)(next() & 0x7fff);
    }
    m.q4_param_scale = 1.0f / 4096.0f;
    m.scale = 1.0f;
    return m;
}

static Mat make_mat8(int rows, int cols) {
    Mat m;
    m.rows = rows;
    m.cols = cols;
    m.type = WeightType::INT8;
    m.q8.assign((size_t)rows * cols, 0);
    for (size_t i = 0; i < m.q8.size(); ++i) m.q8[i] = (int8_t)(next() & 0xff);
    m.scale = 1.0f / 2048.0f;
    return m;
}

int main() {
    GPU gpu;
    // 1. plain matvec, 64x64
    {
        Mat m = make_mat(64, 64);
        gpu.upload(m);
        vector<float> x(64);
        for (int i = 0; i < 64; ++i) x[i] = sinf(i * 0.37f) * 2.0f;
        vector<float> y = gpu.matvec(m, x);
        for (int r = 0; r < 64; ++r) printf("M %d %.9g\n", r, y[r]);
    }
    // 2. fused FFN gate: throughput (20 pipelined draws) and latency (one
    // glFinish per draw, the engine regime) against fragment count.  The
    // engine issues two 1216-row chunk draws per layer.
    //
    // The sweep stops at 2048 rows because that is this driver max texture
    // side and a weight matrix costs one texel row per output row: a
    // 2432-row gate matrix cannot exist, so it cannot be timed either.  Step
    // 8b swept to 2432 without checking the upload; that point measured a
    // draw over an empty texture and its hash was uninitialised target
    // memory, not kernel output.  The GL error check below is what makes the
    // difference visible, and nz counts the bytes the draw actually wrote.
    {
        const int cols = 768;
        const int sizes[] = {304, 608, 1216, 2048};
        GLint max_tex = 0;
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_tex);
        vector<float> x(cols);
        for (int i = 0; i < cols; ++i) x[i] = sinf(i * 0.37f);
        GLuint xt = gpu.upload_input(x);
        // Two views of the same bytes: packed nibbles, and the 4-bit texel view
        // the engine now defaults to (Q4_FMT=rgba4).  The token-level replay
        // probes cannot resolve the difference (their spread is ~10 ms); this
        // runs 2000 pipelined draws and prints ms/draw.
        for (int fi = 0; fi < 3; ++fi)
        for (int si = 0; si < 4; ++si) {
            const int rows = sizes[si];
            Mat w1 = fi == 2 ? make_mat8(rows, cols) : make_mat(rows, cols);
            Mat w3 = fi == 2 ? make_mat8(rows, cols) : make_mat(rows, cols);
            w1.fmt4 = w3.fmt4 = (fi == 1);
            Target out;
            // One draw, so the three views can share the timing loops below.
            auto draw_once = [&]() {
                if (fi == 2) gpu.ffn_pair_swiglu_chunk(w1, w3, xt, rows, out);
                else gpu.ffn_pair_i4_swiglu_chunk(w1, w3, xt, rows, out);
            };
            while (glGetError() != GL_NO_ERROR) {}
            gpu.upload(w1);
            GLenum e1 = glGetError();
            gpu.upload(w3);
            GLenum e2 = glGetError();
            if (e1 || e2 || rows > max_tex) {
                printf("GATE rows %d SKIP upload err w1=0x%x w3=0x%x max_tex %d\n",
                       rows, e1, e2, max_tex);
                continue;
            }
            for (int i = 0; i < 2; ++i) draw_once();
            glFinish();
            // 20 iterations is 2 ms on Xe, where the same draw is 0.1 ms, so the
            // arm-to-arm noise swamps the decode difference the probe exists to
            // price.  Q4MV_ITERS raises the pipelined loop (the latency loop
            // stays short: it pays a glFinish per draw and is not the ALU
            // instrument).
            const char* ie = getenv("Q4MV_ITERS");
            const int iters = ie ? atoi(ie) : 20, liters = iters < 50 ? iters : 50;
            const int frags = (rows + 1) / 2;
            Clock::time_point t0 = Clock::now();
            for (int i = 0; i < iters; ++i) draw_once();
            glFinish();
            const double thr = elapsed_ms(t0, Clock::now()) / iters;
            t0 = Clock::now();
            for (int i = 0; i < liters; ++i) {
                draw_once();
                glFinish();
            }
            const double lat = elapsed_ms(t0, Clock::now()) / liters;
            vector<uint8_t> b = gpu.read_bytes(out, frags, 1);
            unsigned h = 2166136261u;
            size_t nz = 0;
            for (size_t i = 0; i < b.size(); ++i) { h ^= b[i]; h *= 16777619u; nz += b[i] != 0; }
            printf("GATE%s rows %d frags %d thr %.3f lat %.3f bytes %zu nz %zu hash %08x\n",
                   fi == 1 ? "-4x4" : fi == 2 ? "-q8" : "", rows, frags, thr, lat, b.size(), nz, h);
            if (getenv("Q4MV_ALL"))
                for (size_t i = 0; i < b.size(); ++i) printf("D %d %zu %u\n", rows, i, b[i]);
        }
    }
    return 0;
}
