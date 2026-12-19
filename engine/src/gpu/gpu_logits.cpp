// The vocabulary projection: tiles -> logits, candidates and the greedy argmax.
//
// The weight kernel is q8's paired logits builder (gpu_select.cpp); this file is
// the pass, the read-back and the top-k reductions that follow it.
#include "gpu/gpu.h"
#include "gpu_internal.h"
#include "core/logits_grid.h"
#include "core/xformat.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// LOGITS_R3: the logits plane's third lane (docs/test-hooks.md).  Off by
// default, and latching: the draw, the read-back and the two GPU reductions must
// agree for a whole run, and the target's attachments are chosen once.
bool logits_r3_on(){
    static const bool on = env_flag("LOGITS_R3");
    return on;
}

// A depth word back to the q16 code the shader wrote.  The store is 24-bit
// fixed point, so the value is round(k / (2^24-1) * 65535) - 32768; 8 bits of
// headroom over a 16-bit code means every one of the 65536 codes survives
// (probes/three_lane_probe checked 12 of 12 rows, rails included).
// The store holds the code in its top 16 bits: the shader wrote
// (code + 32768) * 256 / (2^24 - 1), so k / 256 is that code.  Rounding to the
// nearest 256-word absorbs the last place of the store (k can land one below a
// multiple of 256), and -- the reason for the whole encoding -- it makes the
// inverse exact through a *sampler* as well, which the qkv front needs
// (docs/engine-internals.md, "The third lane").
int depth_code(uint32_t k24){
    int n = (int)((k24 + 128u) / 256u);
    if (n < 0) n = 0;
    if (n > 65535) n = 65535;
    return n - 32768;
}

}  // namespace

bool GPU::logits_pair() const{
        if (getenv("LOGITS_SPLIT")) return false;
        return act_fmt_ != XFormat::I8_4;
    }

bool GPU::logits_pair_ok(const vector<Mat>& tiles) const{
        if (!logits_pair()) return false;
        for (size_t i = 0; i < tiles.size(); ++i)
            if (!wf_can(tiles[i].type, WStage::LogitsPair)) return false;
        return true;
    }

// Three rows a fragment, or the shipped two: the one rule, evaluated by the
// draw and by the read-back so they cannot disagree.  Any activation that is
// not I16_2 keeps the pair family -- the third lane's reader assumes the triple
// layout and only that shape has it.
//
// Neither a row count that does not divide by 3 nor a per-row scale plane is a
// reason to fall back any more (2026-12-07).  The pass draws ceil(rows/3)
// fragments, so the last one covers up to two rows past the end; those phantom
// rows fetch the last texel of the weight plane (GL_CLAMP_TO_EDGE, GL_NEAREST
// -- gpu_state.cpp's make_texture) and write a finite value nobody reads, which
// is exactly how the pair family has always handled an odd tile.  The reader
// stops at `rows`, and the last real row maps to a column the draw wrote:
// n-1 = 3t+k with t <= ceil(n/3)-1, and k is 0 or 1 (colour) whenever the tile
// has a phantom row, so no real row depends on a phantom depth lane.
//
// A per-row scale plane still keeps the pair family.  The epilogue would have to
// ask the WS sampler more than once, and while probes/triple_wrow_probe measured
// that repeated fetch as exact in isolation, the same fetch inside the kernel's
// matvec loop is not: LOGITS_R3=1 on a row-scale head returns exact logits for
// tile 0 and garbage from tile 1 or 2 on (feng q8, 2026-12-08, `on` reaching the
// +-128 q16 rail where `off` stays inside +-9.5).  That is why both
// large-vocabulary heads -- LFM2.5 and BitCPM, whose --head-dedup tiles are
// embedding views with one scale a row -- cannot take the third lane, and the
// switch stays off for them by construction rather than by default.
bool GPU::logits_r3_tile(const Mat& m) const{
        return logits_r3_on() && m.type == WeightType::INT8 && act_fmt_ == XFormat::I16_2 &&
               m.cols % 4 == 0 && m.rows >= 3 && !m.has_row_scale();
}

bool GPU::logits_r3_any(const vector<Mat>& tiles) const{
        for (size_t i = 0; i < tiles.size(); ++i)
                if (logits_r3_tile(tiles[i])) return true;
        return false;
}

void GPU::logits_pass(const vector<Mat>& tiles, GLuint x){
        CpuScope cs(this, CPU_LOGITS);   // PROFILE_CPU
        const int rows = (int)tiles.size();
        if (logits_pair_ok(tiles)) {
            // The plane's shape in fragments.  A pair tile is (rows+1)/2 wide
            // and a triple tile (rows+2)/3, and they share one target (and so
            // one depth attachment).
            //
            // With the third lane off the width is kLogitsGridPacked exactly as
            // before: the Top-K kernels divide the vocabulary index by that
            // stride, so it may not shrink.  With it on, that constraint is
            // gone -- r3 already routes both GPU reductions to the full
            // read-back (logits_candidates_from returns early, logits_argmax_ok
            // refuses), so nothing samples the colour plane at the pair stride
            // -- and the width is the widest tile actually drawn.  Every tile
            // triple means 512 columns instead of 768, and both read-backs are
            // a third narrower: read_depth is 2.2x colour per byte on VC4, so
            // that third is the whole read-back penalty (2026-12-07).
            bool r3 = false;
            int tw = 0;
            for (int i = 0; i < rows; ++i) {
                const int n = tiles[i].rows;
                const bool t3 = logits_r3_tile(tiles[i]);
                r3 = r3 || t3;
                tw = std::max(tw, t3 ? (n + 2) / 3 : (n + 1) / 2);
            }
            bool all_h2 = true;
            for (const Mat& t : tiles) {
                if (t.type == WeightType::INT8) continue;
                if (t.type == WeightType::INT4 && (t.cols & 31) == 0 && t.q4_param_tex != 0) continue;
                all_h2 = false; break;
            }
            const bool h2 = !r3 && !env_zero("RWKV_H2") &&
                            rwkv_dim_ > 0 && act_fmt_ == XFormat::F32 && all_h2;
            logits_h2_ = h2;
            if (h2) {
                int tw2 = 0;
                for (int i = 0; i < rows; ++i)
                    tw2 = std::max(tw2, (tiles[i].rows + 3) / 4);
                logits_r3_w_ = 0;
                logits_r3_ = false;
                if (logits_target_.tex == 0 || logits_target_.h != rows * 2 || logits_target_.w != tw2)
                    logits_target_ = make_target(tw2, rows * 2);
                logits_packed_ = true;
                for (int i = 0; i < rows; ++i) {
                    const Mat& m = tiles[i];
                    if (m.type == WeightType::INT4) {
                        GLuint p = x_rwkv_q4_pair_h2(m.rows, m.cols, m.fmt4);
                        bind_fbo(logits_target_.fbo);
                        use_program(p);
                        bind_tex(0, m.tex); set_sampler(p, "W", 0);
                        bind_tex(1, x); set_sampler(p, "X", 1);
                        bind_tex(2, m.q4_param_tex); set_sampler(p, "P", 2);
                        uniform1f(uloc(p, "ps"), m.q4_param_scale);
                        setup_attrib(p);
                        viewport(0, i * 2, (m.rows + 3) / 4, 2);
                        draw_tri();
                        continue;
                    }
                    const bool wr = m.has_row_scale();
                    GLuint p = x_rwkv_q8_pair_h2(m.rows, m.cols, wr);
                    bind_fbo(logits_target_.fbo);
                    use_program(p);
                    bind_tex(0, m.tex); set_sampler(p, "W", 0);
                    bind_tex(1, x); set_sampler(p, "X", 1);
                    uniform1f(uloc(p, "ws"), m.scale);
                    if (wr) { bind_tex(2, m.row_scale_tex); set_sampler(p, "WS", 2); }
                    setup_attrib(p);
                    viewport(0, i * 2, (m.rows + 3) / 4, 2);
                    draw_tri();
                }
                return;
            }
            bool all_head_h2 = !r3 && !h2 && !env_zero("HEAD_H2") &&
                               rwkv_dim_ == 0 && act_fmt_ == XFormat::I16_2;
            if (all_head_h2) {
                for (const Mat& t : tiles) {
                    const bool ok8 = (t.type == WeightType::INT8 && (t.cols % 4) == 0);
                    const bool ok4 = (t.type == WeightType::INT4 && (t.cols % 32) == 0 && t.q4_param_tex != 0);
                    if ((!ok8 && !ok4) || t.rows < 4 || (t.rows % 4) != 0) {
                        all_head_h2 = false; break;
                    }
                }
            }
            if (all_head_h2) {
                int tw2 = 0;
                for (int i = 0; i < rows; ++i)
                    tw2 = std::max(tw2, (tiles[i].rows + 3) / 4);
                logits_r3_w_ = 0;
                logits_r3_ = false;
                logits_h2_ = true;
                if (logits_target_.tex == 0 || logits_target_.h != rows * 2 || logits_target_.w != tw2)
                    logits_target_ = make_target(tw2, rows * 2);
                logits_packed_ = true;
                for (int i = 0; i < rows; ++i) {
                    const Mat& m = tiles[i];
                    if (m.type == WeightType::INT4) {
                        GLuint p = x_i4_pair_logits(m.rows, m.cols, m.fmt4, /*h2=*/true);
                        bind_fbo(logits_target_.fbo);
                        use_program(p);
                        bind_tex(0, m.tex); set_sampler(p, "W", 0);
                        bind_tex(1, x); set_sampler(p, "X", 1);
                        bind_tex(2, m.q4_param_tex); set_sampler(p, "P", 2);
                        uniform1f(uloc(p, "ps"), m.q4_param_scale);
                        setup_attrib(p);
                        viewport(0, i * 2, (m.rows + 3) / 4, 2);
                        draw_tri();
                        continue;
                    }
                    const bool wr = m.has_row_scale();
                    GLuint p = x_q8_pair_logits(m.rows, m.cols, wr, /*h2=*/true);
                    bind_fbo(logits_target_.fbo);
                    use_program(p);
                    bind_tex(0, m.tex); set_sampler(p, "W", 0);
                    bind_tex(1, x); set_sampler(p, "X", 1);
                    uniform1f(uloc(p, "ws"), m.scale);
                    if (wr) { bind_tex(2, m.row_scale_tex); set_sampler(p, "WS", 2); }
                    setup_attrib(p);
                    viewport(0, i * 2, (m.rows + 3) / 4, 2);
                    draw_tri();
                }
                return;
            }
            if (!r3) tw = kLogitsGridPacked;
            // The read-back reads the depth plane only over the triple columns
            // (read_logits_full), which is this target's width when every tile
            // is triple and the pair fallback's half-width otherwise.
            logits_r3_w_ = r3 ? tw : 0;
            logits_r3_ = r3;
            if (logits_target_.tex == 0 || logits_target_.h != rows || logits_target_.w != tw ||
                (r3 && logits_target_.depth == 0))
                logits_target_ = make_target(tw, rows, r3);
            logits_packed_ = true;
            // The depth state is load-bearing, not decoration: with the test
            // disabled the driver drops every depth store (the same shader, 15%
            // faster, no third row), so GL_DEPTH_TEST + GL_ALWAYS + a true mask
            // are what make the lane exist.  GL_ALWAYS rather than a real test
            // because the row whose code is -32768 must still reach the store.
            // There is no depth clear: every fragment writes every texel it
            // owns, which is also why the colour path does not clear, and a
            // clear costs 0.9-1.0 ms a draw.
            if (r3) { glEnable(GL_DEPTH_TEST); glDepthFunc(GL_ALWAYS); glDepthMask(GL_TRUE); }
            for (int i = 0; i < rows; ++i) {
                const Mat& m = tiles[i];
                if (m.type == WeightType::INT4) {
                    GLuint p = x_i4_pair_logits(m.rows, m.cols, m.fmt4);
                    bind_fbo(logits_target_.fbo);
                    use_program(p);
                    bind_tex(0, m.tex); set_sampler(p, "W", 0);
                    bind_tex(1, x); set_sampler(p, "X", 1);
                    bind_tex(2, m.q4_param_tex); set_sampler(p, "P", 2);
                    uniform1f(uloc(p, "ps"), m.q4_param_scale);
                    setup_attrib(p);
                    viewport(0, i, (m.rows + 1) / 2, 1);
                    draw_tri();
                    continue;
                }
                const bool wr = m.has_row_scale();
                const bool t3 = logits_r3_tile(m);
                GLuint p = t3 ? x_q8_triple_logits(m.rows, m.cols, wr)
                              : x_q8_pair_logits(m.rows, m.cols, wr);
                bind_fbo(logits_target_.fbo);
                use_program(p);
                bind_tex(0, m.tex); set_sampler(p, "W", 0);
                bind_tex(1, x); set_sampler(p, "X", 1);
                uniform1f(uloc(p, "ws"), m.scale);
                if (wr) { bind_tex(2, m.row_scale_tex); set_sampler(p, "WS", 2); }
                setup_attrib(p);
                viewport(0, i, t3 ? (m.rows + 2) / 3 : (m.rows + 1) / 2, 1);
                draw_tri();
            }
            if (r3) glDisable(GL_DEPTH_TEST);
            return;
        }
        if (logits_target_.tex == 0 || logits_target_.h != rows || logits_target_.w != kLogitsGrid)
            logits_target_ = make_target(kLogitsGrid, rows);
        logits_packed_ = false;
        for (int i = 0; i < rows; ++i) draw(tiles[i], x, logits_target_, i);
    }

vector<float> GPU::logits(const vector<Mat>& tiles, const vector<float>& x){
        GLuint xt = upload_activations(x);
        logits_pass(tiles, xt);
        if (needs_finish()) { glFlush(); glFinish(); }
        return read_logits_full(tiles);

    }

CandidateResult GPU::logits_candidates(const vector<Mat>& tiles, const vector<float>& x,
                                      int topk, float temp, float top_p){
        return logits_candidates_from(tiles, upload_activations(x), topk, temp, top_p);
    }

CandidateResult GPU::logits_candidates_from(const vector<Mat>& tiles, GLuint xt,
                                           int topk, float temp, float top_p){
        const int rows = (int)tiles.size();
        logits_pass(tiles, xt);
        // The candidate pass samples logits_target_ as a texture.  On VC4 the
        // tile pipeline does not order that sample after the FBO renders, so
        // finish the logits pass before starting Top-K.
        if (needs_finish()) { glFlush(); glFinish(); }

        // The third lane leaves a third of the vocabulary in the depth plane,
        // and both reductions below sample the *colour* plane as a
        // two-rows-a-texel texture.  Rather than teach them a second sampler,
        // the candidate path answers "not complete": chat.cpp then samples the
        // full read-back, which knows the plane's layout.  Greedy and --ppl
        // already take the full read-back, so only top-k sampling pays this, and
        // only with the switch on.
        if (logits_r3_ || logits_h2_) {
            CandidateResult res;
            res.full = read_logits_full(tiles);
            return res;
        }

        if (getenv("TOPK_FAST")) {
            const int chunk = 16;
            int max_chunks = 0;
            for (auto& t : tiles) max_chunks = max(max_chunks, (t.rows + chunk - 1) / chunk);
            const int out_w = max_chunks * 2;
            if (candidate_target_.tex == 0 || candidate_target_.w != out_w || candidate_target_.h != rows)
                candidate_target_ = make_target(out_w, rows);
            for (int i = 0; i < rows; ++i) {
                int chunks = (tiles[i].rows + chunk - 1) / chunk;
                GLuint p = logits_packed_ ? x_top2_fast_packed(tiles[i].rows, chunk)
                          : x_top2_fast(tiles[i].rows, chunk);
                bind_fbo(candidate_target_.fbo);
                viewport(0, i, chunks * 2, 1);
                use_program(p);
                bind_tex(0, logits_target_.tex);
                set_sampler(p, "L", 0);
                uniform1f(uloc(p, "tr"), (float)i);
                uniform1f(uloc(p, "nr"), (float)rows);
                setup_attrib(p);
                draw_tri();
            }
            if (needs_finish()) { glFlush(); glFinish(); }
            vector<uint8_t> raw = read_bytes(candidate_target_, out_w, rows);
            vector<Candidate> cand;
            for (int r = 0; r < rows; ++r) {
                int M = tiles[r].rows;
                int chunks = (M + chunk - 1) / chunk;
                for (int c = 0; c < chunks * 2; ++c) {
                    int o = ((size_t)r * out_w + c) * 4;
                    int value = (int)raw[o] * 256 + raw[o + 1];
                    if (value >= 32768) value -= 65536;
                    int idx = (int)raw[o + 2] * 256 + raw[o + 3];
                    if (idx < M) cand.push_back({(float)value / ACT_SCALE, r * kLogitsGrid + idx});
                }
            }
            sort(cand.begin(), cand.end(), [](const Candidate& a, const Candidate& b) { return a.value > b.value; });
            if ((int)cand.size() > topk) cand.resize(topk);
            CandidateResult res; res.cand = cand; res.complete = true; res.strict = false;
            return res;
        }

        const int chunk = 16;
        int max_chunks = 0;
        for (auto& t : tiles) max_chunks = max(max_chunks, (t.rows + chunk - 1) / chunk);
        const int out_w = max_chunks * 3;
        if (candidate_target_.tex == 0 || candidate_target_.w != out_w || candidate_target_.h != rows)
            candidate_target_ = make_target(out_w, rows);
        for (int i = 0; i < rows; ++i) {
            int chunks = (tiles[i].rows + chunk - 1) / chunk;
            GLuint p = logits_packed_ ? x_top2_packed(tiles[i].rows, chunk)
                          : x_top2(tiles[i].rows, chunk);
            bind_fbo(candidate_target_.fbo);
            viewport(0, i, chunks * 3, 1);
            use_program(p);
            bind_tex(0, logits_target_.tex);
            set_sampler(p, "L", 0);
            uniform1f(uloc(p, "tr"), (float)i);
            uniform1f(uloc(p, "nr"), (float)rows);
            uniform1f(uloc(p, "invt"), 1.0f / max(0.0001f, temp));
            setup_attrib(p);
            draw_tri();
        }
        if (needs_finish()) { glFlush(); glFinish(); }
        vector<uint8_t> raw = read_bytes(candidate_target_, out_w, rows);
        vector<Candidate> cand;
        vector<vector<float>> cmax(rows), csum(rows);
        float gmax = -1e30f;
        for (int r = 0; r < rows; ++r) {
            int M = tiles[r].rows;
            int chunks = (M + chunk - 1) / chunk;
            cmax[r].assign(chunks, -1e30f);
            csum[r].assign(chunks, 0.0f);
            for (int c = 0; c < chunks; ++c) {
                for (int rank = 0; rank < 3; ++rank) {
                    int o = ((size_t)r * out_w + c * 3 + rank) * 4;
                    if (rank < 2) {
                        int value = (int)raw[o] * 256 + raw[o + 1];
                        if (value >= 32768) value -= 65536;
                        int idx = (int)raw[o + 2] * 256 + raw[o + 3];
                        if (idx < M) {
                            float v = (float)value / ACT_SCALE;
                            cand.push_back({v, r * kLogitsGrid + idx});
                            cmax[r][c] = max(cmax[r][c], v);
                            gmax = max(gmax, v);
                        }
                    } else {
                        int value = (int)raw[o] * 256 + raw[o + 1];
                        if (value >= 32768) value -= 65536;
                        int sumq = (int)raw[o + 2] * 256 + raw[o + 3];
                        float mx = (float)value / ACT_SCALE;
                        cmax[r][c] = max(cmax[r][c], mx);
                        csum[r][c] = (float)sumq / 2048.0f;
                        gmax = max(gmax, mx);
                    }
                }
            }
        }
        sort(cand.begin(), cand.end(), [](const Candidate& a, const Candidate& b) { return a.value > b.value; });
        float denom = 0;
        for (int r = 0; r < rows; ++r)
            for (size_t c = 0; c < cmax[r].size(); ++c)
                denom += csum[r][c] * expf((cmax[r][c] - gmax) / max(0.0001f, temp));

        if ((int)cand.size() > topk) cand.resize(topk);
        float cum = 0;
        for (auto& c : cand) cum += expf((c.value - gmax) / max(0.0001f, temp)) / denom;

        CandidateResult res;
        res.cand = cand; res.logsumexp = logf(denom) + gmax / max(0.0001f, temp); res.denom = denom; res.strict = true;
        res.max_logit = gmax;
        if (cum + 1e-6f >= top_p) {
            res.complete = true;
            return res;
        }
        res.cand.clear();
        res.full = read_logits_full(tiles);
        return res;
    }

vector<float> GPU::logits_from(const vector<Mat>& tiles, GLuint x){
        // LOGITS_PERFCNT=1 reports the QPU cycles the logits pass really runs.
        // Its wall time (the RBT finish line) cannot separate work from
        // waiting, and a per-tile wall lap cannot either: every lap needs its
        // own finish, which costs more than the tile it measures.  The monitor
        // injects no finish -- its results appear once the draws retire.
        unsigned long long li = 0, lf = 0, le = 0, lq = 0;
        const bool lc = pc_available() && getenv("LOGITS_PERFCNT");
        if (lc) pc_stage_begin();
        logits_pass(tiles, x);
        if (lc) {
            pc_stage_end(li, lf, le, lq);
            const double to_ms = 1.0 / (pc_qpus() * (double)pc_mhz() * 1000.0);
            fprintf(stderr, "LOGITS gpu=%.3f exec=%.3f idle=%.3f quads=%llu\n",
                    (double)lf * to_ms, (double)le * to_ms, (double)li * to_ms, lq);
        }
        const bool rt = getenv("READBACK_TIME");
        auto t0 = Clock::now();
        if (needs_finish()) { glFlush(); glFinish(); }
        auto t1 = Clock::now();
        vector<float> out = read_logits_full(tiles);
        if (rt) fprintf(stderr, "RBT finish %.3f ms readback %.3f ms (%zu floats)\n",
                        elapsed_ms(t0, t1), elapsed_ms(t1, Clock::now()), out.size());
        return out;
    }

bool GPU::logits_argmax_ok(const vector<Mat>& tiles) const{
        // Opt-in (GPU_ARGMAX=1); the full read-back is the default because
        // the reduction is a measured net LOSS on VC4.  READBACK_TIME (Pi
        // Zero, 2026-11-15) puts the hybrid's read-back at ~6 ms a token
        // (258 KiB), not the ~57 ms the PASS_DUP replay suggested -- that
        // figure was the finish waiting on the replayed logits draw, which
        // is unavoidable GPU work, not transfer.  The chunk pass re-reads
        // the whole logits texture on-GPU (~the same fetches) and adds three
        // pipeline drains, ~14 ms in all, so it cannot beat the 6 ms
        // read-back; the interleaved A/B agrees (hybrid ~+8 ms/token, dense
        // ~+2).  Kept as a byte-identical measurement arm -- it may pay
        // where glReadPixels is dearer -- and for the VC4 rolled-loop
        // finding its bring-up produced (docs/vc4-glsl-costs.md §6).
        // Only the packed q16 layout is reduced on the GPU: there the stored
        // bytes are the exact integers the CPU compares, so the winner is
        // byte-identical.  The unpacked (i16-weight / ACT8) layout keeps the
        // read-back even when the flag is set.
        const char* v = getenv("GPU_ARGMAX");
        if (!(v && strcmp(v, "1") == 0)) return false;
        // The reduction reads the colour plane at the pair layout, so a plane
        // with any three-row tile in it has no GPU argmax; the caller falls back
        // to read_logits_full + max_element, which is what greedy already does.
        if (logits_r3_any(tiles)) return false;
        if (!env_zero("RWKV_H2") &&
            rwkv_dim_ > 0 && act_fmt_ == XFormat::F32) return false;
        if (!env_zero("HEAD_H2") && rwkv_dim_ == 0 && act_fmt_ == XFormat::I16_2 &&
            !logits_r3_any(tiles)) {
            bool all_head_h2 = true;
            for (const Mat& t : tiles) {
                const bool ok8 = (t.type == WeightType::INT8 && (t.cols % 4) == 0);
                const bool ok4 = (t.type == WeightType::INT4 && (t.cols % 32) == 0 && t.q4_param_tex != 0);
                if ((!ok8 && !ok4) || t.rows < 4 || (t.rows % 4) != 0)
                    { all_head_h2 = false; break; }
            }
            if (all_head_h2) return false;
        }
        return logits_pair_ok(tiles);
    }

int GPU::logits_argmax_from(const vector<Mat>& tiles, GLuint x){
        const int rows = (int)tiles.size();
        const bool rt = getenv("READBACK_TIME");
        auto t0 = Clock::now();
        auto lap = [&](const char* n) { if (rt) { fprintf(stderr, "RBT %s %.3f ms\n", n, elapsed_ms(t0, Clock::now())); t0 = Clock::now(); } };
        unsigned long long lc_idle = 0, lc_frag = 0, lc_exec = 0, lc_quads = 0;
        const bool lc_on = pc_available() && getenv("LOGITS_PERFCNT");
        if (lc_on) pc_stage_begin();
        logits_pass(tiles, x);
        // Same VC4 rule as logits_candidates_from: the reduction samples the
        // logits target as a texture, and the tile pipeline does not order
        // that sample after the FBO renders on its own.
        if (needs_finish()) { glFlush(); glFinish(); }
        if (lc_on) {
            pc_stage_end(lc_idle, lc_frag, lc_exec, lc_quads);
            const double to_ms = 1.0 / (pc_qpus() * (double)pc_mhz() * 1000.0);
            fprintf(stderr, "LOGITS gpu=%.3f exec=%.3f idle=%.3f quads=%llu\n",
                    (double)lc_frag * to_ms, (double)lc_exec * to_ms,
                    (double)lc_idle * to_ms, lc_quads);
        }
        lap("logits+finish");

        const int chunk = 16;
        int max_chunks = 0;
        for (auto& t : tiles) max_chunks = max(max_chunks, (t.rows + chunk - 1) / chunk);
        // Stage 1 reuses the proven top2_fast_packed kernel verbatim (two
        // ranks per chunk; only rank 0 is read afterwards).  A dedicated
        // single-rank text lost the index updates on VC4 -- see the comment
        // in shaders_attn.cpp -- so the reduction stays on the kernel the
        // candidate path already verifies on this board.
        const int cw = max_chunks * 2;
        if (argmax_chunk_.tex == 0 || argmax_chunk_.w != cw || argmax_chunk_.h != rows)
            argmax_chunk_ = make_target(cw, rows);
        // Clear to the sentinel texel (-32768, 65535): the short last tile's
        // trailing chunks keep it, so the group reduce needs no break (a
        // runtime-bound break kept the loop rolled, and VC4 loses the index
        // updates of a rolled loop -- see top1_group).  The sentinel is the
        // smallest q16 value and can never win.  Stage 1 draws only each
        // tile's real chunks (the TOPK_FAST viewport), so nothing overwrites
        // the trailing sentinels; re-cleared every token because the target
        // is reused and a fresh one is zero-filled, not sentinel.
        bind_fbo(argmax_chunk_.fbo);
        glClearColor(128.0f / 255.0f, 0.0f, 1.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = 0; i < rows; ++i) {
            GLuint p = x_top2_fast_packed(tiles[i].rows, chunk);
            bind_fbo(argmax_chunk_.fbo);
            viewport(0, i, ((tiles[i].rows + chunk - 1) / chunk) * 2, 1);
            use_program(p);
            bind_tex(0, logits_target_.tex);
            set_sampler(p, "L", 0);
            uniform1f(uloc(p, "tr"), (float)i);
            uniform1f(uloc(p, "nr"), (float)rows);
            setup_attrib(p);
            draw_tri();
        }
        if (needs_finish()) { glFlush(); glFinish(); }
        lap("stage1");

        // ARGMAX_DUMP=1: print the reduction chain next to the CPU argmax of
        // the same logits, so a wrong winner can be located stage by stage.
        const bool dbg = getenv("ARGMAX_DUMP");
        if (dbg) {
            vector<uint8_t> c = read_bytes(argmax_chunk_, cw, rows);
            for (int r = 0; r < min(rows, 2); ++r) {
                fprintf(stderr, "ARGMAX chunk row %d:", r);
                for (int j = 0; j < min(max_chunks, 6); ++j) {
                    const size_t o = ((size_t)r * cw + j * 2) * 4;
                    int v = (int)c[o] * 256 + c[o + 1]; if (v >= 32768) v -= 65536;
                    int idx = (int)c[o + 2] * 256 + c[o + 3];
                    fprintf(stderr, " (%d,%d)", v, idx);
                }
                fprintf(stderr, "\n");
            }
        }

        // Stage 2a: one fragment per (tile, group of 16 chunk winners),
        // then stage 2b: one fragment per tile.  Both loops stay at the
        // VC4-proven length (see top1_group); a single 96-iteration reduce
        // lost the index updates on this board.
        const int groups = (max_chunks + 15) / 16;
        if (argmax_group_.tex == 0 || argmax_group_.w != groups || argmax_group_.h != rows)
            argmax_group_ = make_target(groups, rows);
        {
            GLuint p = x_top1_group(max_chunks);
            bind_fbo(argmax_group_.fbo);
            viewport(0, 0, groups, rows);
            use_program(p);
            bind_tex(0, argmax_chunk_.tex);
            set_sampler(p, "L", 0);
            uniform1f(uloc(p, "nr"), (float)rows);
            setup_attrib(p);
            draw_tri();
        }
        if (needs_finish()) { glFlush(); glFinish(); }
        lap("group");
        if (argmax_tile_.tex == 0 || argmax_tile_.w != 1 || argmax_tile_.h != rows)
            argmax_tile_ = make_target(1, rows);
        {
            GLuint p = x_top1_final(groups);
            bind_fbo(argmax_tile_.fbo);
            viewport(0, 0, 1, rows);
            use_program(p);
            bind_tex(0, argmax_group_.tex);
            set_sampler(p, "L", 0);
            uniform1f(uloc(p, "nr"), (float)rows);
            setup_attrib(p);
            draw_tri();
        }
        if (needs_finish()) { glFlush(); glFinish(); }
        lap("final");

        // Read back one texel per tile (rows * 4 bytes) and keep the first
        // maximum across tiles -- the same tie rule as max_element, applied
        // at every level of the reduction.
        vector<uint8_t> raw = read_bytes(argmax_tile_, 1, rows);
        float best = -1e30f;
        int token = -1;
        for (int r = 0; r < rows; ++r) {
            const size_t o = (size_t)r * 4;
            int value = (int)raw[o] * 256 + raw[o + 1];
            if (value >= 32768) value -= 65536;
            int idx = (int)raw[o + 2] * 256 + raw[o + 3];
            if (dbg) fprintf(stderr, "ARGMAX tile %d: (%d,%d)%s\n", r, value, idx,
                             idx >= tiles[r].rows ? " INVALID" : "");
            if (idx >= tiles[r].rows) continue;
            float v = (float)value / ACT_SCALE;
            if (v > best) { best = v; token = r * kLogitsGrid + idx; }
        }
        lap("readback");
        if (dbg) {
            vector<float> lg = read_logits_full(tiles);
            int cpu = -1; float cb = -1e30f;
            for (size_t i = 0; i < lg.size(); ++i)
                if (lg[i] > cb) { cb = lg[i]; cpu = (int)i; }
            fprintf(stderr, "ARGMAX gpu=%d cpu=%d %s\n", token, cpu,
                    token == cpu ? "MATCH" : "MISMATCH");
            // Per-chunk winners of tile 0, GPU against CPU, to localise a
            // wrong index to the stage that produced it.
            vector<uint8_t> c = read_bytes(argmax_chunk_, cw, rows);
            const int M = tiles[0].rows;
            for (int ch = 0; ch < max_chunks; ++ch) {
                const size_t o = (size_t)ch * 2 * 4;
                int gv = (int)c[o] * 256 + c[o + 1]; if (gv >= 32768) gv -= 65536;
                int gi = (int)c[o + 2] * 256 + c[o + 3];
                float bv = -1e30f; int bi = -1;
                for (int k = 0; k < chunk; ++k) {
                    int idx = ch * chunk + k; if (idx >= M) break;
                    float v = lg[(size_t)idx];
                    if (v > bv) { bv = v; bi = idx; }
                }
                int cv = (int)(bv * ACT_SCALE);
                if (gv != cv || gi != bi)
                    fprintf(stderr, "ARGMAX ch%02d gpu=(%d,%d) cpu=(%d,%d) DIFF\n",
                            ch, gv, gi, cv, bi);
            }
        }
        return token;
    }

void GPU::logits_pass_only(const vector<Mat>& tiles, GLuint x){
        CpuScope cs(this, CPU_LOGITS);   // PROFILE_CPU
        logits_pass(tiles, x);
    }


vector<float> GPU::read_logits_full(const vector<Mat>& tiles){
        const int rows = (int)tiles.size();
        vector<float> out;
        out.reserve((size_t)rows * kLogitsGrid);
        if (logits_packed_ && logits_h2_) {
            const int w = logits_target_.w;
            bind_fbo(logits_target_.fbo);
            vector<uint8_t> b((size_t)w * (size_t)(rows * 2) * 4);
            note_sync();
            glReadPixels(0, 0, w, rows * 2, GL_RGBA, GL_UNSIGNED_BYTE, b.data());
            for (int i = 0; i < rows; ++i) {
                const int n = tiles[i].rows;
                for (int j = 0; j < n; ++j) {
                    const int p = j / 2, half = j - p * 2;
                    const int px = p / 2, fy = p - px * 2;
                    const size_t o = ((size_t)(i * 2 + fy) * (size_t)w + (size_t)px) * 4 + (half ? 2 : 0);
                    int v = (int)b[o] * 256 + b[o + 1];
                    if (v >= 32768) v -= 65536;
                    out.push_back((float)v / ACT_SCALE);
                }
            }
            return out;
        }
        if (logits_packed_) {
            const int w = logits_target_.w;
            bind_fbo(logits_target_.fbo);
            vector<uint8_t> b((size_t)w * rows * 4);
            note_sync();
            glReadPixels(0, 0, w, rows, GL_RGBA, GL_UNSIGNED_BYTE, b.data());
            // The third lane's rows leave through the depth attachment, one
            // depth read for the whole plane.  A tile that the pass drew as a
            // pair is read from colour exactly as before, which is what keeps
            // an odd vocabulary working.
            //
            // The depth read is narrower than the colour read: the lane only
            // lives in the triple columns, so a plane whose pair tile is the
            // widest one still only has (rows+2)/3 depth columns worth reading
            // -- and depth is 2.2x colour per byte on VC4 (three_lane_probe
            // readback: 0.1212 ms against 0.0994 ms for 512 px), so the
            // columns a mixed plane does not use are the expensive ones to
            // skip.  The rows are contiguous, so a single narrower read covers
            // every tile's triple prefix.
            vector<uint32_t> d;
            int dw = 0;
            if (logits_r3_ && logits_target_.depth) {
                for (int i = 0; i < rows; ++i)
                    if (logits_r3_tile(tiles[i]))
                        dw = std::max(dw, (tiles[i].rows + 2) / 3);
                if (dw > 0) d = read_depth(logits_target_, dw, rows);
            }
            for (int i = 0; i < rows; ++i) {
                const int n = tiles[i].rows;
                const bool r3 = !d.empty() && logits_r3_tile(tiles[i]);
                for (int j = 0; j < n; ++j) {
                    int v;
                    if (r3) {
                        // Rows 3t, 3t+1 in the colour texel, 3t+2 in the depth
                        // texel of the same fragment.  The depth plane was read
                        // dw wide, so its stride is dw and not the target's.
                        const int t = j / 3, k = j - 3 * t;
                        if (k == 2) {
                            v = depth_code(d[(size_t)i * dw + t]);
                        } else {
                            const size_t o = ((size_t)i * w + t) * 4 + k * 2;
                            v = (int)b[o] * 256 + b[o + 1];
                            if (v >= 32768) v -= 65536;
                        }
                    } else {
                        const int t = j / 2, half = j - t * 2;
                        const size_t o = ((size_t)i * w + t) * 4 + (half ? 2 : 0);
                        v = (int)b[o] * 256 + b[o + 1];
                        if (v >= 32768) v -= 65536;
                    }
                    out.push_back((float)v / ACT_SCALE);
                }
            }
            return out;
        }
        // The unpacked target is a projection store; read_proj owns its two
        // encodings (i24 at 1/256, or an f32 bit-cast under PROJ=f32).
        if (proj_fmt_ == XFormat::F32) {
            vector<float> f = read_proj(logits_target_, kLogitsGrid, rows);
            for (int i = 0; i < rows; ++i)
                for (int j = 0; j < tiles[i].rows; ++j)
                    out.push_back(f[(size_t)i * kLogitsGrid + j]);
            return out;
        }
        vector<int32_t> raw = read_i32(logits_target_, kLogitsGrid, rows);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < tiles[i].rows; ++j) {
                int v = raw[(size_t)i * kLogitsGrid + j];
                if (v >= 32768) v -= 65536;
                out.push_back((float)v / ACT_SCALE);
            }
        }
        return out;
    }

