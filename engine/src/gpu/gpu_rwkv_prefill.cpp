// RWKV-7's chunked prefill: the batched matvec (docs/rwkv7.md).
//
// A prefill is the same layer loop over N tokens, and the only thing that makes
// it 512 serial passes is that every projection is drawn and read back once per
// token.  The projections are independent across tokens (only the elementwise
// chain and the WKV7 recurrence are sequential), so N inputs can share one draw
// per weight -- matvec_q8_batch reads its input row from gl_FragCoord.y -- and
// the whole block comes back with one glReadPixels.
//
// Two things make the result bit-identical to the serial path rather than
// merely close:
//
//  * the kernel text is matvec_q8's, with the row substituted: same weight
//    fetch, same decode, same loop order, same q24 encode, same scale uniform;
//  * the serial path's per-input 2^k normalisation (Session::rwkv_mv) is kept
//    per input.  k differs between inputs of one batch, so the inputs are
//    grouped by k: one draw per distinct k, each with the matrix's scale
//    pre-multiplied by its own 2^k -- exactly the uniform the serial path binds.
//    (A single k for the whole batch would coarsen the input grid of the rows
//    that needed a smaller k, and the q24 output grid is one 256th of a unit,
//    so that difference is visible in the last bits and would compound through
//    12 layers.)
//
// What this does *not* change: the MAC count, the per-input host work (packing,
// the 2^k scale, the read-back decode) and every layer's arithmetic.  Only the
// number of draws and host syncs drops, by the batch size.

#include "gpu/gpu.h"
#include "gpu_internal.h"
#include "core/xformat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// One input row's own 2^k, the rule Session::rwkv_mv uses: put the row's peak in
// 32..63 on the q16 grid.  k <= 0 means "no normalisation" (the serial path
// calls matvec() unscaled in that case, and so does the batch: k = 0 below).
static int rwkv_row_k(const std::vector<float>& x){
        float mx = 0.0f;
        for (float v : x) mx = std::max(mx, std::fabs(v));
        if (!(mx > 0.0f)) return 0;
        int e = 0;
        std::frexp(mx, &e);              // mx = f * 2^e, f in [0.5, 1)
        const int k = e - 6;
        return k > 0 ? k : 0;
}

vector<vector<vector<float>>> GPU::matvec_batch_group(const vector<MvBatch>& groups){
        const size_t G = groups.size();
        vector<vector<vector<float>>> out(G);
        if (G == 0) return out;
        size_t N = 0;
        int rows_max = 0, in_w = 0;
        bool all_batch = true;
        bool all_q8 = true;
        for (const MvBatch& g : groups) {
                // Batched prefill supports every format advertising WStage::Batch
                // (q8 and q4, including mixed groups).  prefill_batch_ok() asks
                // the same table; this is the belt-and-braces arm: answer from
                // the serial path per input rather than from a kernel that cannot
                // decode the weights.
                if (!wf_can(g.m->type, WStage::Batch) || !wf_accepts(g.m->type, act_fmt_))
                        all_batch = false;
                if (g.m->type != WeightType::INT8) all_q8 = false;
                N = std::max(N, g.xs->size());
                rows_max = std::max(rows_max, g.m->rows);
                for (const vector<float>* x : *g.xs)
                        in_w = std::max(in_w, x_texels((int)x->size(), act_fmt_));
        }
        if (N == 0) return out;
        out.assign(G, vector<vector<float>>(N));
        if (!all_batch) {
                for (size_t i = 0; i < G; ++i)
                        for (size_t b = 0; b < groups[i].xs->size(); ++b)
                                out[i][b] = matvec(*groups[i].m, *(*groups[i].xs)[b]);
                return out;
        }

        // One block of N rows per matrix, in the same order in the input texture
        // and in the read-back target, so a fragment's y is its input's row
        // without a second uniform: matrix i's input b sits at row i*N + b.
        //
        // RWKV_PREFILL_H2: two output rows a fragment (the logits kernel's pair
        // form).  The output plane is then ceil(rows_max/4) wide and 2*bh tall,
        // and the staging plane is unchanged -- the fragment's own y/2 is the
        // batch row and its low bit the row parity.  On by default: the board
        // measures 1.88x on draw and 3.09x on the read-back, Xe 2.35x on draw,
        // and both machines' logits are bit-identical to the H=1 body.
        //
        // The pair body reads its input row through x_q24raw, like every other
        // rwkv_* builder, so it speaks I24_1 and nothing else -- while the
        // staging below packs act_fmt_, the format the serial path reads.  Under
        // the fused loop GPU::init_rwkv() has already made those the same
        // format; on the CPU loop (RWKV_GPU=0) it has not run and act_fmt_ is
        // the container's own, so the pair body must not be selected there: it
        // would read a staging it cannot decode (measured: every output row
        // saturated at the q16 rail).  The H=1 body is generated for act_fmt_
        // and stays correct, which is why this is a capability of the pair form
        // and not a fallback.
        static const bool h2_wanted = !env_zero("RWKV_PREFILL_H2");
        const bool h2 = h2_wanted && all_q8 && rwkv_dim_ > 0 && act_fmt_ == XFormat::F32;
        const int bh = (int)G * (int)N;
        const int pw = h2 ? (rows_max + 1) / 2 : rows_max;
        const int th = h2 ? 2 * bh : bh;
        // Both textures grow monotonically and are never shrunk: a per-call
        // make_target would put a texture in the scene ledger per matrix per
        // batch (392 of them for a 445-token prompt at n=16) and free none until
        // the model is released.  The row stride is therefore the texture's own
        // width (tin.w), which is what the kernel's xw uniform carries.
        Target& tin = rwkv_batch_in_;
        if (tin.tex == 0 || tin.w < in_w || tin.h < bh)
                tin = make_target(std::max(in_w, tin.w), std::max(bh, tin.h));
        Target& tout = rwkv_batch_out_;
        if (tout.tex == 0 || tout.w < pw || tout.h < th)
                tout = make_target(std::max(pw, tout.w), std::max(th, tout.h));
        const bool bprof = rwkv_prof_on();
        const auto tp0 = bprof ? Clock::now() : Clock::time_point{};
        const int tstride = tin.w;
        const size_t stride = (size_t)tstride * 4;
        const size_t in_bytes = stride * (size_t)bh;
        if (rwkv_batch_in_buf_.size() < in_bytes) rwkv_batch_in_buf_.resize(in_bytes);
        uint8_t* in_ptr = rwkv_batch_in_buf_.data();
        // Per matrix: the order its rows are packed in (sorted by k, so equal k
        // runs are contiguous and one viewport covers each group), and the k of
        // each texture row.
        vector<vector<int>> order(G);
        vector<int> krow((size_t)bh, 0);
        vector<float> scaled;
        for (size_t i = 0; i < G; ++i) {
                const vector<const vector<float>*>& xs = *groups[i].xs;
                order[i].resize(xs.size());
                vector<int> ks(xs.size());
                for (size_t b = 0; b < xs.size(); ++b) {
                        order[i][b] = (int)b;
                        ks[b] = (act_fmt_ == XFormat::F32) ? 0 : rwkv_row_k(*xs[b]);
                }
                if (act_fmt_ != XFormat::F32) {
                        std::stable_sort(order[i].begin(), order[i].end(),
                                         [&](int a, int b) { return ks[a] > ks[b]; });
                }
                for (size_t b = 0; b < xs.size(); ++b) {
                        const int src = order[i][b];
                        const int k = ks[src];
                        krow[i * (size_t)N + b] = k;
                        const vector<float>& x = *xs[src];
                        const float inv = k > 0 ? std::ldexp(1.0f, -k) : 1.0f;
                        const size_t row = i * N + b;
                        uint8_t* dst = in_ptr + row * stride;
                        if (act_fmt_ == XFormat::F32) {
                                const size_t n = std::min(x.size(), (size_t)tstride);
                                const float* xp = x.data();
                                for (size_t j = 0; j < n; ++j) {
                                        uint32_t u = 0;
                                        std::memcpy(&u, &xp[j], 4);
                                        dst[4 * j + 0] = (uint8_t)(u >> 24);
                                        dst[4 * j + 1] = (uint8_t)(u >> 16);
                                        dst[4 * j + 2] = (uint8_t)(u >> 8);
                                        dst[4 * j + 3] = (uint8_t)u;
                                }
                                if (n * 4 < stride)
                                        std::memset(dst + n * 4, 0, stride - n * 4);
                        } else if (act_fmt_ == XFormat::I24_1) {
                                const size_t n = std::min(x.size(), (size_t)tstride);
                                const float scale = inv * 256.0f;
                                const float* xp = x.data();
                                for (size_t j = 0; j < n; ++j) {
                                        long q = std::lrintf(xp[j] * scale);
                                        if (q < -8388608L) q = -8388608L;
                                        else if (q > 8388607L) q = 8388607L;
                                        q += 8388608L;
                                        dst[4 * j + 0] = 0;
                                        dst[4 * j + 1] = (uint8_t)((q >> 16) & 0xFF);
                                        dst[4 * j + 2] = (uint8_t)((q >> 8) & 0xFF);
                                        dst[4 * j + 3] = (uint8_t)(q & 0xFF);
                                }
                                if (n * 4 < stride)
                                        std::memset(dst + n * 4, 0, stride - n * 4);
                        } else {
                                scaled.resize(x.size());
                                for (size_t j = 0; j < x.size(); ++j) scaled[j] = x[j] * inv;
                                vector<uint8_t> bytes = x_pack(scaled, act_fmt_);
                                const size_t cp = std::min(stride, bytes.size());
                                std::memcpy(dst, bytes.data(), cp);
                                if (cp < stride) std::memset(dst + cp, 0, stride - cp);
                        }
                }
        }
        if (bprof) rwkv_batch_prof.pack_ms += elapsed_ms(tp0, Clock::now());

        // The staging upload must not run with the texture attached to the bound
        // FBO: make_target() leaves its own framebuffer bound, so name the
        // output's before writing the input's.
        const auto tu0 = bprof ? Clock::now() : Clock::time_point{};
        bind_fbo(tout.fbo);
        bind_upload_tex(tin.tex);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, tstride, bh, GL_RGBA, GL_UNSIGNED_BYTE, in_ptr);
        if (needs_finish()) { glFlush(); glFinish(); }
        if (bprof) rwkv_batch_prof.upload_ms += elapsed_ms(tu0, Clock::now());

        const auto td0 = bprof ? Clock::now() : Clock::time_point{};
        const long d0 = bprof ? (long)draws() : 0;

        // VC4's draw cap: on VC4 (needs_finish()), strip_cap is a per-draw
        // fragment budget (width * batch_rows <= strip_cap).  Benchmarked on
        // Pi Zero: 24,576 frags/draw (1536x16 at strip_cap=32768) hits the VC4
        // DRM hangcheck, while kDrawCap * 12 (12,288 frags/draw) keeps 768x16
        // in 1 draw and splits 1536x16 into 2 safe draws.  RWKV_PREFILL_STRIP
        // overrides the cap for tuning.
        static const char* strip_env = getenv("RWKV_PREFILL_STRIP");
        const int default_cap = needs_finish() ? kDrawCap * 12 : kDrawCap;
        const int strip_cap = (strip_env && atoi(strip_env) > 0) ? atoi(strip_env) : default_cap;
        for (size_t i = 0; i < G; ++i) {
                const Mat& m = *groups[i].m;
                const vector<const vector<float>*>& xs = *groups[i].xs;
                if (xs.empty()) continue;
                const bool wrow = wf(m.type).wrow && wf_can(m.type, WStage::Batch) && m.has_row_scale();
                GLuint p = 0;
                switch (m.type) {
                    case WeightType::INT8:
                        p = h2 ? x_rwkv_q8_batch_h2(m.rows, m.cols, wrow)
                               : x_q8_batch(m.rows, m.cols, wrow);
                        break;
                    case WeightType::INT4:
                        p = x_q4_batch(m.rows, m.cols, m.fmt4);
                        break;
                    case WeightType::INT16:
                    case WeightType::INT6:
                    case WeightType::T3:
                        wf_no_kernel("matvec_batch_group", m.type);
                }
                bind_fbo(tout.fbo);
                use_program(p);
                bind_tex(0, m.tex);
                set_sampler(p, "W", 0);
                bind_tex(1, tin.tex);
                set_sampler(p, "X", 1);
                if (m.type == WeightType::INT4) {
                        bind_tex(2, m.q4_param_tex);
                        set_sampler(p, "P", 2);
                } else if (wrow) {
                        bind_tex(3, m.row_scale_tex);
                        set_sampler(p, "WS", 3);
                }
                // The kernel indexes its input row as (row + 0.5) / xh, i.e. in
                // the *texture's* normalized space: both divisors are the
                // texture's own dimensions, not the logical block.  They differ
                // once the staging texture has grown past this call's block (a
                // 1-matrix call after a 4-matrix one), and using the logical
                // height there reads row (b+0.5)/bh*tin.h instead of row b --
                // every row of every later batch off by a stretch, which is
                // exactly what RWKV_PREFILL_CHECK reports on a 100-token prompt
                // while a short prompt (one block size) looks clean.
                uniform1f(uloc(p, "xh"), (float)tin.h);
                uniform1f(uloc(p, "xw"), (float)tstride);
                if (m.type == WeightType::INT4)
                        uniform1f(uloc(p, "ps"), m.q4_param_scale);
                else
                        uniform1f(uloc(p, "ws"), m.scale);
                setup_attrib(p);
                int b = 0;
                while (b < (int)xs.size()) {
                        const int k = krow[i * (size_t)N + b];
                        int b1 = b + 1;
                        while (b1 < (int)xs.size() && krow[i * (size_t)N + b1] == k) ++b1;
                        // The serial path's Mat view: the same matrix with its
                        // scale pre-multiplied by this group's 2^k.  A power of
                        // two, so the multiply the kernel does is exact.
                        if (m.type == WeightType::INT4)
                                uniform1f(uloc(p, "ps"), k > 0 ? std::ldexp(m.q4_param_scale, k) : m.q4_param_scale);
                        else
                                uniform1f(uloc(p, "ws"), k > 0 ? std::ldexp(m.scale, k) : m.scale);
                        const int yn = (int)i * (int)N + b;
                        const int cols_px = h2 ? (m.rows + 1) / 2 : m.rows;
                        const int rows_px = h2 ? 2 * (b1 - b) : (b1 - b);
                        int strip = std::min(strip_cap, cols_px);
                        if (needs_finish())
                                strip = std::max(1, std::min({strip, kDrawCap, strip_cap / rows_px}));
                        for (int x0 = 0; x0 < cols_px; x0 += std::max(1, strip)) {
                                const int w = std::min(std::max(1, strip), cols_px - x0);
                                viewport(x0, h2 ? 2 * yn : yn, w, rows_px);
                                draw_tri();
                        }
                        b = b1;
                }
        }
        if (needs_finish()) { glFlush(); glFinish(); }
        if (bprof) {
                rwkv_batch_prof.draw_ms += elapsed_ms(td0, Clock::now());
                rwkv_batch_prof.draws += (long)draws() - d0;
                ++rwkv_batch_prof.calls;
        }
        const auto tr0 = bprof ? Clock::now() : Clock::time_point{};
        const bool read_f32 = !h2 && proj_fmt_ == XFormat::F32;
        const vector<float> rawf = read_f32 ? read_proj(tout, rows_max, bh) : vector<float>();
        const vector<int32_t> raw1 = (!h2 && !read_f32) ? read_i32(tout, rows_max, bh) : vector<int32_t>();
        const vector<uint8_t> raw2 = h2 ? read_bytes(tout, pw, th) : vector<uint8_t>();
        if (bprof) rwkv_batch_prof.read_ms += elapsed_ms(tr0, Clock::now());
        // H=2 interleaved layout carries 1 exact big-endian IEEE-754 f32 row per
        // texel (row = 2*px + fy across a (rows/2) x 2*bh strip).  That
        // permutation does not depend on T, so it is one table per call and the
        // unpack loop keeps the indexed read the H=1 plane gets.
        vector<size_t> rowoff;
        if (h2) {
                rowoff.resize((size_t)rows_max);
                for (int j = 0; j < rows_max; ++j) {
                        const int px = j / 2, fy = j - 2 * px;
                        rowoff[(size_t)j] = ((size_t)fy * (size_t)pw + (size_t)px) * 4;
                }
        }
        auto q24 = [&](int T, int j) -> int {
                if (read_f32) return (int)lrintf(rawf[(size_t)T * (size_t)rows_max + (size_t)j] * ACT_SCALE);
                if (!h2) return raw1[(size_t)T * (size_t)rows_max + (size_t)j];
                const size_t o = (size_t)T * 2 * (size_t)pw * 4 + rowoff[(size_t)j];
                const uint32_t u = ((uint32_t)raw2[o] << 24) | ((uint32_t)raw2[o + 1] << 16)
                                 | ((uint32_t)raw2[o + 2] << 8) | (uint32_t)raw2[o + 3];
                float fv = 0.0f;
                std::memcpy(&fv, &u, 4);
                return (int)lrintf(fv * ACT_SCALE);
        };
        // RWKV_PREFILL_CHECK: the batched block against the single-input path,
        // in the same process and the same run (the shape of the RWKV_GROUP_CHECK
        // bisect that found the grouped read-back's VC4 quirk).  A difference
        // here is a kernel/plumbing defect, not a model drift, so it names the
        // member, the row and the magnitude instead of leaving a PPL move.
        const bool self_check = env_flag("RWKV_PREFILL_CHECK");
        const auto tq0 = bprof ? Clock::now() : Clock::time_point{};
        for (size_t i = 0; i < G; ++i) {
                const int rows = groups[i].m->rows;
                const vector<const vector<float>*>& xs = *groups[i].xs;
                for (size_t b = 0; b < xs.size(); ++b) {
                        const int dst = order[i][b];        // texture row -> input
                        vector<float>& o = out[i][dst];
                        o.resize((size_t)rows);
                        const int T = (int)i * (int)N + (int)b;
                        // No 2^k correction: the draw's ws uniform already
                        // carries this row's 2^k (the serial path folds it
                        // into the Mat view the same way), so the kernel's
                        // integer *is* the final q24 value.
                        if (read_f32) {
                                const float* src = rawf.data() + (size_t)T * (size_t)rows_max;
                                std::memcpy(o.data(), src, (size_t)rows * sizeof(float));
                        } else if (!h2) {
                                const int32_t* src = raw1.data() + (size_t)T * (size_t)rows_max;
                                for (int j = 0; j < rows; ++j) {
                                        int v = src[j];
                                        if (v >= 32768) v -= 65536;
                                        o[(size_t)j] = (float)v / ACT_SCALE;
                                }
                        } else {
                                const uint8_t* src = raw2.data() + (size_t)T * 2 * (size_t)pw * 4;
                                const size_t* off = rowoff.data();
                                for (int j = 0; j < rows; ++j) {
                                        const uint8_t* p = src + off[j];
                                        const uint32_t u = ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16)
                                                         | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
                                        std::memcpy(&o[(size_t)j], &u, 4);
                                }
                        }
                }
        }
        if (bprof) rwkv_batch_prof.unpack_ms += elapsed_ms(tq0, Clock::now());
        if (self_check) {
                static int nprinted = 0;
                for (size_t i = 0; i < G; ++i) {
                        const vector<const vector<float>*>& xs = *groups[i].xs;
                        for (size_t b = 0; b < xs.size(); ++b) {
                                const int k = (act_fmt_ == XFormat::F32) ? 0 : rwkv_row_k(*xs[b]);
                                vector<float> scaled(xs[b]->size());
                                const float inv = k > 0 ? std::ldexp(1.0f, -k) : 1.0f;
                                for (size_t j = 0; j < scaled.size(); ++j) scaled[j] = (*xs[b])[j] * inv;
                                Mat view = *groups[i].m;   // a view: borrowed bytes are not copied
                                if (k > 0) {
                                        if (wf(view.type).scale_modes & kWScaleGroupMinMax) view.q4_param_scale = std::ldexp(view.q4_param_scale, k);
                                        else view.scale = std::ldexp(view.scale, k);
                                }
                                const vector<float> one = matvec(view, scaled);
                                const vector<float>& got = out[i][b];
                                int ndiff = 0, first = -1;
                                float mx = 0.0f;
                                for (size_t j = 0; j < one.size() && j < got.size(); ++j) {
                                        const float d = std::fabs(one[j] - got[j]);
                                        if (d > 0.0f) { if (first < 0) first = (int)j; ++ndiff; mx = std::max(mx, d); }
                                }
                                if (ndiff && nprinted++ < 12) {
                                        std::fprintf(stderr, "RWKV_PREFILL_CHECK member=%zu rows=%d cols=%d ndiff=%d/%d maxdiff=%g first=%d\n",
                                                     i, groups[i].m->rows, groups[i].m->cols, ndiff,
                                                     (int)one.size(), (double)mx, first);
                                        std::fprintf(stderr, "  values texx=%u k=%d x0=%g x1=%g | batch:",
                                                     groups[i].m->tex, k, (double)(*xs[b])[0],
                                                     (double)(*xs[b])[1]);
                                        for (int j = 0; j < 6; ++j) std::fprintf(stderr, " %d", q24((int)i * (int)N + (int)b, j));
                                        std::fprintf(stderr, " | single:");
                                        // The single path's own q24 integers, so an offset in the
                                        // read-back is visible as a shift, not only as a diff.
                                        for (int j = 0; j < 6; ++j) std::fprintf(stderr, " %d", (int)lrintf(one[j] * ACT_SCALE));
                                        std::fprintf(stderr, "\n");
                                }
                        }
                }
        }
        return out;
}
