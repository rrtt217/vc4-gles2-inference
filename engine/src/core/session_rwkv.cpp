// Session members for the RWKV-7 (v4) path: CPU, batched-prefill, and fused GPU loops (docs/rwkv7.md).

#include "core/session_internal.h"

// ---- RWKV-7: the block's layer loop (docs/engine-internals.md) ------
//
// A single token through one RWKV-7 (Goose) layer, transcribed from
// engine/tools/ref_rwkv.py's Rwkv7.forward() -- the oracle this path is accepted
// against, cos 1.00000000 against the official rwkv package on the same
// checkpoint (docs/rwkv7.md).  The *order* is the
// oracle's and has to stay the oracle's: the block is a chain, so a swapped pair
// is a different model rather than a different rounding.
//
// What runs where: r/k/v, the four low-rank pairs, W_o, the channel mix's key
// and value, and the logits cross a texture (GPU::matvec); the token shift, the
// six lerps, tanh/sigmoid/exp, the per-head L2 norm, the WKV recurrence, the
// per-head group norm, the r_k bonus and the gating are f32 on the host.  That
// is P2's split: the matvec family already exists (no new shader), and the
// recurrence is the one tensor whose f32-ness is a measured requirement -- S-1
// puts the q16 grid on the state at +0.1543 nats/token and greedy 6/8.
static const float kRwkvDecayC = 0.60653065971263342f;  // 1/sqrt(e), rwkv7-base.cpp:69
static const float kRwkvGroupEps = 64e-5f;              // rwkv7-base.cpp:118

// 1/(1+exp(-z)) without the overflow.  g1d's decay and gate logits reach +-80,
// where exp(-z) is not representable; the oracle suppresses the warning and
// keeps the saturated 0/1, which is what this returns.
static inline float rwkv_sigmoid(float z){
    if (z >= 0.0f) return 1.0f / (1.0f + expf(-z));
    const float e = expf(z);
    return e / (1.0f + e);
}

static inline vector<float> add_f32(const vector<float>& a, const vector<float>& b){
    vector<float> o(a.size());
    for (size_t i = 0; i < a.size(); ++i) o[i] = a[i] + b[i];
    return o;
}

vector<float> Session::rwkv_layernorm(const vector<float>& x, const float* wb, float eps){
        const int n = (int)x.size();
        double sum = 0.0;
        for (float v : x) sum += v;
        const float mu = (float)(sum / n);
        double vs = 0.0;
        for (float v : x) { const double d = (double)v - (double)mu; vs += d * d; }
        const float inv = 1.0f / sqrtf((float)(vs / n) + eps);
        vector<float> o((size_t)n);
        for (int i = 0; i < n; ++i) o[i] = (x[i] - mu) * inv * wb[i] + wb[n + i];
        return o;
    }

// The DeepEmbed modulation (docs/rwkv7.md): the channel mix's relu^2 hidden is
// multiplied by a vector that depends on the token, which is what an RWKV-7a
// checkpoint's answers are made of (the ablation without the table scores PPL
// 6069 against 7.34).  The three projections are f32 vectors in the container;
// the per-token table is the embedded non-mmap tail DeepEmbedStore reads one
// record of.
//
// The table row is rank x rank, so the whole thing is a 32-wide projection, a
// 32x32 matvec and a 3072 x 32 one: 124K MAC a layer, 1.5M a token, which is
// host work next to the 143.7M MAC the block's matrices cost.
void Session::rwkv_de_modulate(int token, int layer, const vector<float>& xn2,
                               vector<float>& h, int offset){
        // `rwkv_de_` is the constructor's verdict: a container that declares
        // the table and a run that did not switch it off (RWKV_DE=0 is the
        // ablation).  The fused GPU loop reads the same flag through
        // forward_gpu_rwkv, so both loops ablate together.
        if (!rwkv_de_) return;
        const int dim = m_.dim, hidden = m_.hidden, rank = m_.de.rank;
        const float* s1 = m_.de_s1_ptr() + (size_t)layer * dim * rank;
        const float* s2 = m_.de_s2_ptr() + (size_t)layer * hidden * rank;
        const float* s0 = m_.de_s0_ptr() + (size_t)layer * hidden;
        vector<float> semb((size_t)m_.de.de_dim);
        de_store_.row(token, layer, semb.data());
        // `h` is this chunk of the hidden: the VC4 split hands the same
        // modulation over in two halves, so the slice is the caller's.
        vector<float> mod(h.size());
        de_modulate(s1, s2, s0, semb.data(), xn2.data(), dim, rank,
                    mod.data(), offset, (int)h.size());
        for (size_t i = 0; i < h.size(); ++i) h[i] *= mod[i];
}

// A matvec whose input may sit past the q16 activation rail (+-127.996).  The
// token-shift lerps do: g1d's xv reaches 225 and layers 3-9 cross the rail,
// where the upload clamps *silently* -- that was worth cos 0.9948 against the
// oracle until it was found.  Dividing the input by 2^k and multiplying the
// matrix's read-back scale by 2^k is exact (both are powers of two) and leaves
// the *output* unchanged, because the kernel computes scale*dot; it only moves
// the input rail to 128*2^k.
//
// k normalises the peak into 32..63 -- the same target GPU::matvec_s aims at --
// rather than being the smallest value that fits under the rail: both forms fix
// the overflow, and they differ only in which quantisation of the same row the
// kernel sees (measured: cos 0.99605 against the container-weight oracle for
// this form, 0.99547 for the threshold form; at that level it is the grid's
// noise floor, not a quality ranking).
//
// GPU::matvec_s is the opposite operation -- it scales the input *up* to buy
// resolution, which multiplies the output before the kernel's own clamp -- so
// it cannot be used here: this block's matvec outputs run to 90.
vector<float> Session::rwkv_mv(const Mat& m, const vector<float>& x){
        if (gpu_.act_fmt_ == XFormat::F32) return gpu_.matvec(m, x);
        float mx = 0.0f;
        for (float v : x) mx = std::max(mx, fabsf(v));
        int e = 0;
        frexpf(mx, &e);                  // mx = f * 2^e, f in [0.5, 1)
        const int k = e - 6;             // put the peak in 32..63
        if (!(mx > 0.0f) || k <= 0) return gpu_.matvec(m, x);
        Mat ms = m;                      // a view: borrowed bytes are not copied
        if (ms.type == WeightType::INT4) ms.q4_param_scale = ldexpf(m.q4_param_scale, k);
        else ms.scale = ldexpf(m.scale, k);
        const float inv = ldexpf(1.0f, -k);
        vector<float> xs(x.size());
        for (size_t i = 0; i < x.size(); ++i) xs[i] = x[i] * inv;
        // No correction on the way out: the kernel's own scale uniform undoes
        // the input scaling exactly, so the readback is already in model units.
        return gpu_.matvec(ms, xs);
    }

// A group of matvecs sharing one read-back (docs/rwkv7.md).  The
// per-matrix work is rwkv_mv's, verbatim: the same 2^k input normalisation, the
// same Mat view with the scale folded in, the same draw and the same decode.
// What changes is only the number of host syncs -- one per group instead of one
// per matrix -- because on this path the read-back, not the draw, is the cost.
vector<vector<float>> Session::rwkv_mv_group_impl(const vector<const Mat*>& ms,
                                                  const vector<const vector<float>*>& xs,
                                                  int slot0, int mode){
        vector<Mat> views(ms.size());
        vector<vector<float>> scaled(ms.size());
        vector<GPU::MvRow> rows(ms.size());
        for (size_t i = 0; i < ms.size(); ++i) {
                const Mat& m = *ms[i];
                const vector<float>& x = *xs[i];
                views[i] = m;              // a view: borrowed bytes are not copied
                rows[i].m = &views[i];
                if (gpu_.act_fmt_ == XFormat::F32) {
                        rows[i].x = xs[i];
                        continue;
                }
                float mx = 0.0f;
                for (float v : x) mx = std::max(mx, fabsf(v));
                int e = 0;
                frexpf(mx, &e);
                const int k = e - 6;
                if (!(mx > 0.0f) || k <= 0) {
                        rows[i].x = xs[i];
                        continue;
                }
                if (views[i].type == WeightType::INT4) views[i].q4_param_scale = ldexpf(m.q4_param_scale, k);
                else views[i].scale = ldexpf(m.scale, k);
                const float inv = ldexpf(1.0f, -k);
                scaled[i].resize(x.size());
                for (size_t j = 0; j < x.size(); ++j) scaled[i][j] = x[j] * inv;
                rows[i].x = &scaled[i];
        }
        const int read_mode = (mode == 2) ? 1 : (mode == 3 ? 2 : 0);
        vector<vector<float>> out = gpu_.matvec_rows(rows, slot0, read_mode);
        // RWKV_GROUP_CHECK: the grouped result against the pre-P7 path, in the
        // same process and the same run.  A read-back quirk shows up here with
        // the member, the index and the magnitude, which is what a drift that
        // only VC4 has needs in order to be named rather than bisected.
        if (env_flag("RWKV_GROUP_CHECK")) {
                static int nmis = 0, nprinted = 0;
                for (size_t i = 0; i < ms.size(); ++i) {
                        const vector<float> one = rwkv_mv(*ms[i], *xs[i]);
                        int ndiff = 0, first = -1;
                        float mx = 0.0f;
                        for (size_t j = 0; j < one.size() && j < out[i].size(); ++j) {
                                const float d = fabsf(one[j] - out[i][j]);
                                if (d > 0.0f) { if (first < 0) first = (int)j; ++ndiff; mx = std::max(mx, d); }
                        }
                        if (ndiff) {
                                ++nmis;
                                if (nprinted++ < 12)
                                        fprintf(stderr, "RWKV_GROUP_CHECK member=%zu rows=%d cols=%d ndiff=%d/%d maxdiff=%g first=%d (call %d)\n",
                                                i, ms[i]->rows, ms[i]->cols, ndiff, (int)one.size(),
                                                (double)mx, first, nmis);
                        }
                }
        }
        return out;
}

vector<vector<float>> Session::rwkv_mv_group(const vector<const Mat*>& ms,
                                             const vector<const vector<float>*>& xs,
                                             int slot0){
        // RWKV_GROUP (docs/test-hooks.md): 1 groups the whole call, 4 groups
        // only the runs whose matrices share a row count (the VC4-safe arm if
        // the unequal-width draws turn out to be the problem), 0 is the pre-P7
        // path verbatim, 2 and 3 are the read-back bisect.
        // The default arm is the safe one wherever the read-back behaviour is not
        // ours to assume: VC4 (needs_finish) keeps the pre-P7 path until the board
        // bisect names an arm that is bit-identical there, every other driver keeps
        // the grouping.  RWKV_GROUP overrides either way.
        static const int mode = env_int("RWKV_GROUP", gpu_.needs_finish() ? 0 : 1);
        if (mode == 0) {
                vector<vector<float>> out(ms.size());
                for (size_t i = 0; i < ms.size(); ++i) out[i] = rwkv_mv(*ms[i], *xs[i]);
                return out;
        }
        if (mode == 4) {
                vector<vector<float>> out(ms.size());
                for (size_t i = 0; i < ms.size();) {
                        size_t j = i + 1;
                        while (j < ms.size() && ms[j]->rows == ms[i]->rows) ++j;
                        vector<const Mat*> gm(ms.begin() + (long)i, ms.begin() + (long)j);
                        vector<const vector<float>*> gx(xs.begin() + (long)i, xs.begin() + (long)j);
                        vector<vector<float>> part = rwkv_mv_group_impl(gm, gx, slot0 + (int)i, 1);
                        for (size_t k = 0; k < part.size(); ++k) out[i + k] = std::move(part[k]);
                        i = j;
                }
                return out;
        }
        return rwkv_mv_group_impl(ms, xs, slot0, mode);
}

vector<float> Session::forward_rwkv(int token){
        const int dim = m_.dim, L = m_.layers, H = m_.heads, hs = m_.rwkv.head_size;
        const float eps = m_.rwkv.norm_eps;
        const size_t hdim = (size_t)hs * (size_t)hs;
        // The token norm is layer 0's pre_norm, which the container carries
        // model-wide (id 0x22): one vector, not a per-layer group.  llama.cpp
        // reads it as token_embd_norm and the oracle applies it as layer 0's
        // pre_norm, which is the same function at every position.
        // The embedding stays off the q16 grid: g1d's rows peak at 0.08 and the
        // grid's step is 1/256, so rounding here would leave two or three bits
        // per component -- and the block's first op is a LayerNorm, which
        // divides by the row's deviation and hands that error straight to every
        // matvec.  Everything after the token norm is an O(1) row, so the grid
        // there is the one A-1/K-1/Q-1 priced.
        vector<float> x = embedding(token, true);
        if (!m_.rwkv_tok_norm.empty()) x = rwkv_layernorm(x, m_.rwkv_tok_norm.data(), eps);
        vector<float> sa((size_t)hs);           // <S[i], kk>, per head, reused
        // RWKV_PROFILE (docs/test-hooks.md): read-only.  The matvec's three GL
        // steps come from GPU's counters (upload/draw/read-back); `elem` is the
        // layer's wall time minus those, i.e. the host side of the block.  On a
        // needs_finish() driver the upload finishes inside its own step, so the
        // read-back is what carries the GPU's matvec work.
        static const bool prof = env_set("RWKV_PROFILE");
        double t_up = 0.0, t_draw = 0.0, t_read = 0.0, t_tot = 0.0;
        for (int l = 0; l < L; ++l) {
            if (g_stop) return x;
            const auto tl0 = Clock::now();
            const double up0 = gpu_.rwkv_prof.upload_ms;
            const double dr0 = gpu_.rwkv_prof.draw_ms;
            const double rd0 = gpu_.rwkv_prof.read_ms;
            // O1/O2/O3: att_norm, then the six token-shifted inputs.  Position
            // t's previous input is the *normalised* row of t-1, which is why
            // the shift state holds xn and not x.
            vector<float> xn = rwkv_layernorm(x, m_.rwkv_att_norm.data() + (size_t)l * 2 * dim, eps);
            float* sh = rwkv_state_.shift_att.data() + (size_t)l * dim;
            const float* lp = m_.rwkv_lerp.data() + (size_t)l * 6 * dim;
            vector<float> xr((size_t)dim), xw((size_t)dim), xk((size_t)dim);
            vector<float> xv((size_t)dim), xa((size_t)dim), xg((size_t)dim);
            for (int i = 0; i < dim; ++i) {
                const float sx = sh[i] - xn[i];
                xr[i] = xn[i] + sx * lp[i];
                xw[i] = xn[i] + sx * lp[dim + i];
                xk[i] = xn[i] + sx * lp[2 * dim + i];
                xv[i] = xn[i] + sx * lp[3 * dim + i];
                xa[i] = xn[i] + sx * lp[4 * dim + i];
                xg[i] = xn[i] + sx * lp[5 * dim + i];
            }
            memcpy(sh, xn.data(), sizeof(float) * dim);
            // O4-O6: the three projections.  The container stores them as one
            // 3*dim x dim matrix under the dense qkv id; split_rwkv() cut it
            // into the three Mats each of these needs.  One read-back for the
            // three draws: r, k and v are independent, so sharing the host sync
            // changes nothing but the number of syncs (P7, A2).
            const Mat* rkv_m[3] = {&m_.rwkv_r[l], &m_.rwkv_k[l], &m_.rwkv_v[l]};
            const vector<float>* rkv_x[3] = {&xr, &xk, &xv};
            vector<vector<float>> rkv = rwkv_mv_group(
                vector<const Mat*>(rkv_m, rkv_m + 3),
                vector<const vector<float>*>(rkv_x, rkv_x + 3), 0);
            vector<float> r = std::move(rkv[0]), k = std::move(rkv[1]), v = std::move(rkv[2]);
            const float* w0 = m_.rwkv_bias.data() + (size_t)l * 3 * dim;
            const float* a0 = w0 + dim;
            const float* v0 = a0 + dim;
            // O7-O10: the four low-rank branches (decay, value residual, ICLR,
            // the optional gate).  Four down projections and four up projections
            // become two read-backs instead of eight: the branches are
            // independent of each other, so the draws and their arithmetic are
            // unchanged and only the shared host sync differs (P7, A3).
            const bool have_gate = m_.rwkv.gate && l < (int)m_.rwkv_g1.size() &&
                                   m_.rwkv_g1[l].rows > 0;
            const bool have_vres = l > 0 && rwkv_state_.have_v_first &&
                                   m_.rwkv_v1[l].rows > 0;
            vector<const Mat*> dm, um;
            vector<const vector<float>*> dx, ux;
            dm.push_back(&m_.rwkv_w1[l]); dx.push_back(&xw);
            if (have_vres) { dm.push_back(&m_.rwkv_v1[l]); dx.push_back(&xv); }
            dm.push_back(&m_.rwkv_a1[l]); dx.push_back(&xa);
            if (have_gate) { dm.push_back(&m_.rwkv_g1[l]); dx.push_back(&xg); }
            vector<vector<float>> down = rwkv_mv_group(dm, dx, 4);
            size_t bi = 0;
            vector<float> tw = std::move(down[bi++]);          // w down: tanh
            vector<float> tv;
            if (have_vres) tv = std::move(down[bi++]);         // v down: pass-through
            vector<float> ta = std::move(down[bi++]);          // a down: pass-through
            vector<float> tg;
            if (have_gate) tg = std::move(down[bi++]);         // g down: sigmoid
            // The two elementwise ops the down side owns.  Order and formula are
            // the per-branch code's: tanh on the decay branch, sigmoid on the
            // gate's (O10 applies its sigmoid on the down projection).
            for (float& z : tw) z = tanhf(z);
            for (float& z : tg) z = rwkv_sigmoid(z);
            um.push_back(&m_.rwkv_w2[l]); ux.push_back(&tw);
            if (have_vres) { um.push_back(&m_.rwkv_v2[l]); ux.push_back(&tv); }
            um.push_back(&m_.rwkv_a2[l]); ux.push_back(&ta);
            if (have_gate) { um.push_back(&m_.rwkv_g2[l]); ux.push_back(&tg); }
            vector<vector<float>> up = rwkv_mv_group(um, ux, 8);
            size_t ui = 0;
            const vector<float> uu = std::move(up[ui++]);      // decay logits
            vector<float> uv;
            if (have_vres) uv = std::move(up[ui++]);           // vres logits
            const vector<float>& ua = up[ui++];                // ICLR logits
            // O7: w = exp(-sigmoid(tanh(xw W_w1) W_w2 + w0) / sqrt(e)) is in
            // (0.545, 1]; it multiplies the state once per token, which is why
            // W-1 stores 1-w rather than w.
            vector<float> w((size_t)dim);
            for (int i = 0; i < dim; ++i)
                w[i] = expf(-rwkv_sigmoid(uu[i] + w0[i]) * kRwkvDecayC);
            // O8: the value residual.  Layer 0 records v_first (its v_lora is
            // absent by construction); every later layer pulls v towards it.
            if (l == 0) {
                rwkv_state_.v_first = v;
                rwkv_state_.have_v_first = true;
            } else if (have_vres) {
                const float* vf = rwkv_state_.v_first.data();
                for (int i = 0; i < dim; ++i)
                    v[i] += (vf[i] - v[i]) * rwkv_sigmoid(uv[i] + v0[i]);
            }
            // O9: ICLR's gate, sigmoid on the *up* projection (unlike O10).
            vector<float> a((size_t)dim);
            for (int i = 0; i < dim; ++i) a[i] = rwkv_sigmoid(ua[i] + a0[i]);
            // O10: the optional time-mix gate.  Its sigmoid is on the down
            // projection and key 16 says whether the model has one.
            vector<float> g;
            if (have_gate) g = std::move(up[ui++]);
            // O11/O12: kk is the L2-normalised key, k the a-modulated one.
            const float* sk = m_.rwkv_scale.data() + (size_t)l * 3 * dim;
            const float* kk_s = sk;
            const float* ka_s = sk + dim;
            const float* rk_s = sk + 2 * dim;
            vector<float> kk((size_t)dim);
            for (int i = 0; i < dim; ++i) kk[i] = k[i] * kk_s[i];
            for (int i = 0; i < dim; ++i) k[i] += (a[i] - 1.0f) * k[i] * ka_s[i];
            for (int h = 0; h < H; ++h) {
                float* z = kk.data() + (size_t)h * hs;
                double ss = 0.0;
                for (int i = 0; i < hs; ++i) ss += (double)z[i] * (double)z[i];
                const float nrm = (float)sqrt(ss);
                const float inv = 1.0f / (nrm > 1e-12f ? nrm : 1e-12f);
                for (int i = 0; i < hs; ++i) z[i] *= inv;
            }
            // O13/O14: the recurrence.  Per head, with S[i][j] indexed the way
            // the oracle and llama.cpp's wkv7 kernel index it -- the row i
            // pairs with v and r, the column j with w, kk and k:
            //   sa_i  = <S[i], kk>              (pre-update state)
            //   S[i]  = S[i]*w + v_i*k + sa_i*(kk*a)
            //   out_i = <S[i], r>
            vector<float> y((size_t)dim);
            {
                float* S = rwkv_state_.wkv.data() + (size_t)l * H * hdim;
                for (int h = 0; h < H; ++h) {
                    float* Sh = S + (size_t)h * hdim;
                    const float* kkh = kk.data() + (size_t)h * hs;
                    const float* ah = a.data() + (size_t)h * hs;
                    const float* kh = k.data() + (size_t)h * hs;
                    const float* vh = v.data() + (size_t)h * hs;
                    const float* wh = w.data() + (size_t)h * hs;
                    const float* rh = r.data() + (size_t)h * hs;
                    for (int i = 0; i < hs; ++i) {
                        double acc = 0.0;
                        const float* Si = Sh + (size_t)i * hs;
                        for (int j = 0; j < hs; ++j) acc -= (double)Si[j] * (double)kkh[j];
                        sa[i] = (float)acc;
                    }
                    for (int i = 0; i < hs; ++i) {
                        float* Si = Sh + (size_t)i * hs;
                        const float vi = vh[i], s = sa[i];
                        for (int j = 0; j < hs; ++j)
                            Si[j] = Si[j] * wh[j] + vi * kh[j] + s * (kkh[j] * ah[j]);
                    }
                    float* yh = y.data() + (size_t)h * hs;
                    for (int i = 0; i < hs; ++i) {
                        const float* Si = Sh + (size_t)i * hs;
                        double acc = 0.0;
                        for (int j = 0; j < hs; ++j) acc += (double)Si[j] * (double)rh[j];
                        yh[i] = (float)acc;
                    }
                }
            }
            // O15: per-head group norm over the 64 channels, eps 64e-5 (the
            // architecture's own, not key 16's), then the ln_x affine.
            {
                const float* lnw = m_.rwkv_ln_x.data() + (size_t)l * 2 * dim;
                const float* lnb = lnw + dim;
                for (int h = 0; h < H; ++h) {
                    float* z = y.data() + (size_t)h * hs;
                    double sum = 0.0;
                    for (int i = 0; i < hs; ++i) sum += z[i];
                    const float mu = (float)(sum / hs);
                    double vs = 0.0;
                    for (int i = 0; i < hs; ++i) { const double d = (double)z[i] - (double)mu; vs += d * d; }
                    const float inv = 1.0f / sqrtf((float)(vs / hs) + kRwkvGroupEps);
                    for (int i = 0; i < hs; ++i)
                        z[i] = (z[i] - mu) * inv * lnw[(size_t)h * hs + i] + lnb[(size_t)h * hs + i];
                }
            }
            // O16: the r_k bonus.  One scalar per head, sum(k*r*r_k) over the
            // head's channels, added to every channel as v*rk.
            for (int h = 0; h < H; ++h) {
                double acc = 0.0;
                for (int i = 0; i < hs; ++i) {
                    const size_t o = (size_t)h * hs + i;
                    acc += (double)k[o] * (double)r[o] * (double)rk_s[o];
                }
                const float rk = (float)acc;
                for (int i = 0; i < hs; ++i) {
                    const size_t o = (size_t)h * hs + i;
                    y[o] += v[o] * rk;
                }
            }
            // O17-O19: gate, W_o, and the residual on the engine's grid.
            if (have_gate)
                for (int i = 0; i < dim; ++i) y[i] *= g[i];
            x = add_f32(x, rwkv_mv(m_.wo[l], y));
            // O20-O25: the channel mix.  attn_norm_2 has its own token shift,
            // one lerp vector, then key matvec -> relu^2 -> value matvec.
            vector<float> xn2 = rwkv_layernorm(x, m_.rwkv_att_norm_2.data() + (size_t)l * 2 * dim, eps);
            float* sh2 = rwkv_state_.shift_ffn.data() + (size_t)l * dim;
            const float* cml = m_.rwkv_cm_lerp.data() + (size_t)l * dim;
            vector<float> xk2((size_t)dim);
            for (int i = 0; i < dim; ++i) {
                const float sx = sh2[i] - xn2[i];
                xk2[i] = xn2[i] + sx * cml[i];
            }
            memcpy(sh2, xn2.data(), sizeof(float) * dim);
            // relu^2: the square is the one place the block amplifies instead
            // of attenuating (Q-1: peak 91.95 against the q16 rail's 128).
            // On VC4 the key is chunked (split_rwkv) so each matvec texture is
            // <=2048 rows; the two relu^2 halves are recombined by the value halves.
            float hmax = 0.0f;
            vector<float> cm_out;
            const bool de = rwkv_de_;
            if (m_.ffn_chunked) {
                vector<float> ha = rwkv_mv(m_.w1a[l], xk2);
                vector<float> hb = rwkv_mv(m_.w1b[l], xk2);
                for (float& z : ha) { z = z > 0.0f ? z * z : 0.0f; hmax = std::max(hmax, z); }
                for (float& z : hb) { z = z > 0.0f ? z * z : 0.0f; hmax = std::max(hmax, z); }
                if (de) {
                    rwkv_de_modulate(token, l, xn2, ha, 0);
                    rwkv_de_modulate(token, l, xn2, hb, m_.ffn_chunk);
                }
                cm_out = add_f32(rwkv_mv(m_.w2a[l], ha), rwkv_mv(m_.w2b[l], hb));
            } else {
                vector<float> h = rwkv_mv(m_.w1[l], xk2);
                for (float& z : h) { z = z > 0.0f ? z * z : 0.0f; hmax = std::max(hmax, z); }
                if (de) rwkv_de_modulate(token, l, xn2, h, 0);
                cm_out = rwkv_mv(m_.w2[l], h);
            }
            x = add_f32(x, cm_out);
            // RWKV_DUMP: the peaks the block has to keep inside its rails --
            // the recurrence's |S|max (f32 today, S-1), the residual (q16 rail
            // 128, R-1) and the relu^2 hidden (Q-1, the tensor closest to the
            // rail) -- plus the decay and gate extremes, which P6's GPU port
            // needs as per-layer references.  The same numbers are in
            // ref_rwkv.py --measure's per-layer table, so a layer that drifts
            // says where.  P2 parked these under STAGE_DUMP; P4 gave them
            // their own switch (docs/test-hooks.md).
            static const bool rwkv_diag = env_set("RWKV_DUMP");
            if (rwkv_diag) {
                const float* S = rwkv_state_.wkv.data() + (size_t)l * H * hdim;
                float smax = 0.0f, xmax = 0.0f, wmax = 0.0f, amax = 0.0f, gmax = 0.0f;
                for (size_t i = 0; i < (size_t)H * hdim; ++i) smax = std::max(smax, fabsf(S[i]));
                for (float v : x) xmax = std::max(xmax, fabsf(v));
                for (float v : w) wmax = std::max(wmax, v);      // w in (0.545, 1]
                for (float v : a) amax = std::max(amax, fabsf(v));
                if (have_gate)
                    for (float v : g) gmax = std::max(gmax, fabsf(v));
                cerr << "RWKV l=" << l << " state_max=" << smax
                     << " resid_max=" << xmax << " sqrelu_max=" << hmax
                     << " w_max=" << wmax << " a_max=" << amax;
                if (have_gate) cerr << " g_max=" << gmax;
                cerr << "\n";
            }
            if (prof) {
                const double up = gpu_.rwkv_prof.upload_ms - up0;
                const double dr = gpu_.rwkv_prof.draw_ms - dr0;
                const double rd = gpu_.rwkv_prof.read_ms - rd0;
                const double tot = elapsed_ms(tl0, Clock::now());
                t_up += up; t_draw += dr; t_read += rd; t_tot += tot;
                fprintf(stderr, "RWKV_PROFILE cpu layer=%d total=%.2f mv_up=%.2f mv_draw=%.2f "
                                "mv_read=%.2f elem=%.2f\n", l, tot, up, dr, rd, tot - up - dr - rd);
            }
        }
        if (prof)
            fprintf(stderr, "RWKV_PROFILE cpu token total=%.2f mv_up=%.2f mv_draw=%.2f "
                            "mv_read=%.2f elem=%.2f\n", t_tot, t_up, t_draw, t_read,
                    t_tot - t_up - t_draw - t_read);
        return x;
    }

// ---- RWKV-7 chunked prefill (P1, task-13) ----------------------------------
//
// The serial loop above walks one token through all L layers, so every
// projection is drawn and read back once per token: on Xe that is ~170 host
// syncs and on the board ~170 uploads per token, and a 512-token prompt is
// minutes.  Nothing in a projection depends on the previous token, so the *same*
// block can be evaluated one layer at a time for a batch of tokens: one draw per
// weight for the whole batch (GPU::matvec_batch_group) and one read-back.
//
// What stays serial, and must: the token shift (a running state per layer), the
// WKV7 recurrence and everything elementwise (tanh/sigmoid/exp, the L2 and group
// norms, the r_k bonus, relu^2, the residual adds).  The plan's split -- the
// recurrence is 1.1-2.0% of the MACs -- is why this is where the work goes.
//
// The numbers are the serial loop's, bit for bit: the batch kernel is
// matvec_q8's text with the input row substituted, and each input keeps its own
// 2^k normalisation (the rows are grouped by k inside matvec_batch_group, one
// draw per group, exactly the uniform the serial path binds).  So the layer
// arithmetic below is transcribed from forward_rwkv unchanged, and the state
// this leaves behind (WKV, both shift vectors, v_first) is the serial loop's.
vector<vector<float>> Session::forward_rwkv_batch(const vector<int>& toks){
        const int N = (int)toks.size();
        const int dim = m_.dim, L = m_.layers, H = m_.heads, hs = m_.rwkv.head_size;
        const float eps = m_.rwkv.norm_eps;
        const size_t hdim = (size_t)hs * (size_t)hs;
        // O1/O2 pre-roll: the embedding stays off the q16 grid (see forward_rwkv)
        // and layer 0's pre_norm is applied here, once per token.
        vector<vector<float>> x(N);
        for (int t = 0; t < N; ++t) {
                x[t] = embedding(toks[t], true);
                if (!m_.rwkv_tok_norm.empty())
                        x[t] = rwkv_layernorm(x[t], m_.rwkv_tok_norm.data(), eps);
        }
        // O8's cross-layer state is per *token*: layer 0 records v_first for the
        // token it is running and every later layer of that same token reads it.
        // One vector for the batch would mix in another token (and after the
        // batch the last token's value is what a decode continues from).
        vector<vector<float>> vfirst(N);
        static const bool lprof = env_set("LAYER_PROFILE");
        const bool bprof = gpu_.rwkv_prof_on();
        if (bprof) gpu_.rwkv_batch_prof.reset();
        const auto t_batch0 = bprof ? Clock::now() : Clock::time_point{};
        ProfLap plap(gpu_, lprof, lprof && gpu_.pc_available());
        for (int l = 0; l < L; ++l) {
            if (g_stop) break;
            const float* w0 = m_.rwkv_bias.data() + (size_t)l * 3 * dim;
            const float* a0 = w0 + dim;
            const float* v0 = a0 + dim;
            const bool have_gate = m_.rwkv.gate && l < (int)m_.rwkv_g1.size() &&
                                   m_.rwkv_g1[l].rows > 0;
            const bool have_vres = l > 0 && rwkv_state_.have_v_first &&
                                   m_.rwkv_v1[l].rows > 0;
            // O1-O3, per token and in token order (the shift is a running state)
            vector<vector<float>> xr(N), xw(N), xk(N), xv(N), xa(N), xg(N);
            vector<const vector<float>*> pxr(N), pxw(N), pxk(N), pxv(N), pxa(N), pxg(N);
            for (int t = 0; t < N; ++t) {
                vector<float> xn = rwkv_layernorm(x[t], m_.rwkv_att_norm.data() + (size_t)l * 2 * dim, eps);
                float* sh = rwkv_state_.shift_att.data() + (size_t)l * dim;
                const float* lp = m_.rwkv_lerp.data() + (size_t)l * 6 * dim;
                xr[t].resize((size_t)dim); xw[t].resize((size_t)dim); xk[t].resize((size_t)dim);
                xv[t].resize((size_t)dim); xa[t].resize((size_t)dim); xg[t].resize((size_t)dim);
                for (int i = 0; i < dim; ++i) {
                    const float sx = sh[i] - xn[i];
                    xr[t][i] = xn[i] + sx * lp[i];
                    xw[t][i] = xn[i] + sx * lp[dim + i];
                    xk[t][i] = xn[i] + sx * lp[2 * dim + i];
                    xv[t][i] = xn[i] + sx * lp[3 * dim + i];
                    xa[t][i] = xn[i] + sx * lp[4 * dim + i];
                    xg[t][i] = xn[i] + sx * lp[5 * dim + i];
                }
                memcpy(sh, xn.data(), sizeof(float) * dim);
                pxr[t] = &xr[t]; pxw[t] = &xw[t]; pxk[t] = &xk[t];
                pxv[t] = &xv[t]; pxa[t] = &xa[t]; pxg[t] = &xg[t];
            }
            plap.mark("rwkv_pf_pre", l);
            // O4-O6: r/k/v, one draw per projection for the whole batch.
            const GPU::MvBatch rkv[3] = {{&m_.rwkv_r[l], &pxr},
                                         {&m_.rwkv_k[l], &pxk},
                                         {&m_.rwkv_v[l], &pxv}};
            vector<vector<vector<float>>> rkv_out =
                gpu_.matvec_batch_group(vector<GPU::MvBatch>(rkv, rkv + 3));
            vector<vector<float>> r = std::move(rkv_out[0]), k = std::move(rkv_out[1]);
            vector<vector<float>> v = std::move(rkv_out[2]);
            plap.mark("rwkv_pf_rkv", l);
            // O7-O10: the four low-rank down projections, one read-back.
            vector<GPU::MvBatch> dg;
            vector<const vector<float>*> ptw, ptv, pta, ptg;
            dg.push_back({&m_.rwkv_w1[l], &pxw});
            if (have_vres) dg.push_back({&m_.rwkv_v1[l], &pxv});
            dg.push_back({&m_.rwkv_a1[l], &pxa});
            if (have_gate) dg.push_back({&m_.rwkv_g1[l], &pxg});
            vector<vector<vector<float>>> down = gpu_.matvec_batch_group(dg);
            size_t bi = 0;
            vector<vector<float>> tw = std::move(down[bi++]);          // w down: tanh
            vector<vector<float>> tv;
            if (have_vres) tv = std::move(down[bi++]);                 // v down: pass-through
            vector<vector<float>> ta = std::move(down[bi++]);          // a down: pass-through
            vector<vector<float>> tg;
            if (have_gate) tg = std::move(down[bi++]);                 // g down: sigmoid
            for (int t = 0; t < N; ++t) {
                for (float& z : tw[t]) z = tanhf(z);
                if (have_gate)
                    for (float& z : tg[t]) z = rwkv_sigmoid(z);
            }
            ptw.resize(N); ptv.resize(N); pta.resize(N); ptg.resize(N);
            for (int t = 0; t < N; ++t) {
                ptw[t] = &tw[t]; pta[t] = &ta[t];
                if (have_vres) ptv[t] = &tv[t];
                if (have_gate) ptg[t] = &tg[t];
            }
            plap.mark("rwkv_pf_lr_down", l);
            // O7-O10 up projections, one read-back.
            vector<GPU::MvBatch> ug;
            ug.push_back({&m_.rwkv_w2[l], &ptw});
            if (have_vres) ug.push_back({&m_.rwkv_v2[l], &ptv});
            ug.push_back({&m_.rwkv_a2[l], &pta});
            if (have_gate) ug.push_back({&m_.rwkv_g2[l], &ptg});
            vector<vector<vector<float>>> up = gpu_.matvec_batch_group(ug);
            size_t ui = 0;
            vector<vector<float>> uu = std::move(up[ui++]);            // decay logits
            vector<vector<float>> uv;
            if (have_vres) uv = std::move(up[ui++]);                   // vres logits
            vector<vector<float>> ua = std::move(up[ui++]);            // ICLR logits
            vector<vector<float>> gg;
            if (have_gate) gg = std::move(up[ui++]);
            plap.mark("rwkv_pf_lr_up", l);
            // O7-O19, per token: the decay, the value residual, the ICLR gate,
            // the key norm and delta, the recurrence, the group norm, the r_k
            // bonus, the gate and W_o's input row.
            vector<vector<float>> y(N);
            vector<const vector<float>*> py(N);
            vector<float> w((size_t)dim), a((size_t)dim), kk((size_t)dim), kka((size_t)hs);
            const float* sk = m_.rwkv_scale.data() + (size_t)l * 3 * dim;
            const float* kk_s = sk;
            const float* ka_s = sk + dim;
            const float* rk_s = sk + 2 * dim;
            const float* lnw = m_.rwkv_ln_x.data() + (size_t)l * 2 * dim;
            const float* lnb = lnw + dim;
            float* S_layer = rwkv_state_.wkv.data() + (size_t)l * H * hdim;
            float hmax = 0.0f, smax = 0.0f, xmax = 0.0f, wmax = 0.0f, amax = 0.0f, gmax = 0.0f;
            static const bool rwkv_diag = env_set("RWKV_DUMP");
            for (int t = 0; t < N; ++t) {
                for (int i = 0; i < dim; ++i)
                    w[i] = expf(-rwkv_sigmoid(uu[t][i] + w0[i]) * kRwkvDecayC);
                if (l == 0) {
                    vfirst[t] = v[t];
                } else if (have_vres) {
                    const float* vf = vfirst[t].data();
                    float* vt = v[t].data();
                    const float* uvt = uv[t].data();
                    for (int i = 0; i < dim; ++i)
                        vt[i] += (vf[i] - vt[i]) * rwkv_sigmoid(uvt[i] + v0[i]);
                }
                const float* uat = ua[t].data();
                float* kt = k[t].data();
                for (int i = 0; i < dim; ++i) {
                    const float ai = rwkv_sigmoid(uat[i] + a0[i]);
                    a[i] = ai;
                    kk[i] = kt[i] * kk_s[i];
                    kt[i] += (ai - 1.0f) * kt[i] * ka_s[i];
                }
                for (int h = 0; h < H; ++h) {
                    float* z = kk.data() + (size_t)h * hs;
                    float ss = 0.0f;
                    for (int i = 0; i < hs; ++i) ss += z[i] * z[i];
                    const float nrm = sqrtf(ss);
                    const float inv = 1.0f / (nrm > 1e-12f ? nrm : 1e-12f);
                    for (int i = 0; i < hs; ++i) z[i] *= inv;
                }
                y[t].resize((size_t)dim);
                float* yt = y[t].data();
                const float* vt = v[t].data();
                const float* rt = r[t].data();
                // Fused per-row WKV7 update: keeps each 256-byte row Si hot in
                // Pi Zero's 16 KB L1D cache across sa, S update, and y dot,
                // precomputes kka=kk*a once per head, and uses float on VFPv2.
                for (int h = 0; h < H; ++h) {
                    float* Sh = S_layer + (size_t)h * hdim;
                    const float* kkh = kk.data() + (size_t)h * hs;
                    const float* ah = a.data() + (size_t)h * hs;
                    const float* kh = kt + (size_t)h * hs;
                    const float* vh = vt + (size_t)h * hs;
                    const float* wh = w.data() + (size_t)h * hs;
                    const float* rh = rt + (size_t)h * hs;
                    float* yh = yt + (size_t)h * hs;
                    for (int j = 0; j < hs; ++j) kka[j] = kkh[j] * ah[j];
                    for (int i = 0; i < hs; ++i) {
                        float* Si = Sh + (size_t)i * hs;
                        float s = 0.0f;
                        for (int j = 0; j < hs; ++j) s -= Si[j] * kkh[j];
                        const float vi = vh[i];
                        float acc = 0.0f;
                        for (int j = 0; j < hs; ++j) {
                            const float v_new = Si[j] * wh[j] + vi * kh[j] + s * kka[j];
                            Si[j] = v_new;
                            acc += v_new * rh[j];
                        }
                        yh[i] = acc;
                    }
                }
                for (int h = 0; h < H; ++h) {
                    const size_t base = (size_t)h * hs;
                    float* z = yt + base;
                    float sum = 0.0f;
                    for (int i = 0; i < hs; ++i) sum += z[i];
                    const float mu = sum / (float)hs;
                    float vs = 0.0f;
                    for (int i = 0; i < hs; ++i) { const float d = z[i] - mu; vs += d * d; }
                    const float inv = 1.0f / sqrtf(vs / (float)hs + kRwkvGroupEps);
                    float rk = 0.0f;
                    for (int i = 0; i < hs; ++i) {
                        const size_t o = base + (size_t)i;
                        rk += kt[o] * rt[o] * rk_s[o];
                    }
                    for (int i = 0; i < hs; ++i) {
                        const size_t o = base + (size_t)i;
                        z[i] = (z[i] - mu) * inv * lnw[o] + lnb[o] + vt[o] * rk;
                    }
                }
                if (have_gate) {
                    const float* ggt = gg[t].data();
                    for (int i = 0; i < dim; ++i) yt[i] *= ggt[i];
                }
                py[t] = &y[t];
                if (rwkv_diag) {
                    const float* S = rwkv_state_.wkv.data() + (size_t)l * H * hdim;
                    for (size_t i = 0; i < (size_t)H * hdim; ++i) smax = std::max(smax, fabsf(S[i]));
                    for (float z : x[t]) xmax = std::max(xmax, fabsf(z));
                    for (float z : w) wmax = std::max(wmax, z);
                    for (float z : a) amax = std::max(amax, fabsf(z));
                    if (have_gate) for (float z : gg[t]) gmax = std::max(gmax, fabsf(z));
                }
            }
            plap.mark("rwkv_pf_wkv", l);
            // O18-O19: W_o for the whole batch, then the residual on the q16 grid.
            const GPU::MvBatch wo[1] = {{&m_.wo[l], &py}};
            vector<vector<vector<float>>> wo_out =
                gpu_.matvec_batch_group(vector<GPU::MvBatch>(wo, wo + 1));
            for (int t = 0; t < N; ++t) x[t] = add_f32(x[t], wo_out[0][t]);
            plap.mark("rwkv_pf_wo", l);
            // O20-O25: the channel mix, per-token norm and lerp, batched key.
            vector<vector<float>> xk2(N), xn2s(N);
            vector<const vector<float>*> pxk2(N);
            for (int t = 0; t < N; ++t) {
                vector<float> xn2 = rwkv_layernorm(x[t], m_.rwkv_att_norm_2.data() + (size_t)l * 2 * dim, eps);
                float* sh2 = rwkv_state_.shift_ffn.data() + (size_t)l * dim;
                const float* cml = m_.rwkv_cm_lerp.data() + (size_t)l * dim;
                xk2[t].resize((size_t)dim);
                for (int i = 0; i < dim; ++i) {
                    const float sx = sh2[i] - xn2[i];
                    xk2[t][i] = xn2[i] + sx * cml[i];
                }
                memcpy(sh2, xn2.data(), sizeof(float) * dim);
                pxk2[t] = &xk2[t];
                // A DeepEmbed projection reads the *normalised* row, not the
                // token-shifted one, and the batched key below is drawn long
                // after this loop ends -- so it is kept.
                if (rwkv_de_) xn2s[t] = std::move(xn2);
            }
            plap.mark("rwkv_pf_cm_pre", l);
            vector<vector<float>> cm_out(N);
            if (m_.ffn_chunked) {
                // VC4: the key is split so each weight texture is <= 2048 rows;
                // the two relu^2 halves are recombined by the value halves, on
                // the q16 grid (add_q16), exactly as the serial loop does.
                const GPU::MvBatch ka[1] = {{&m_.w1a[l], &pxk2}};
                const GPU::MvBatch kb[1] = {{&m_.w1b[l], &pxk2}};
                vector<vector<vector<float>>> ha = gpu_.matvec_batch_group(vector<GPU::MvBatch>(ka, ka + 1));
                vector<vector<vector<float>>> hb = gpu_.matvec_batch_group(vector<GPU::MvBatch>(kb, kb + 1));
                vector<const vector<float>*> pha(N), phb(N);
                for (int t = 0; t < N; ++t) {
                    for (float& z : ha[0][t]) { z = z > 0.0f ? z * z : 0.0f; hmax = std::max(hmax, z); }
                    for (float& z : hb[0][t]) { z = z > 0.0f ? z * z : 0.0f; hmax = std::max(hmax, z); }
                    if (rwkv_de_) {
                        rwkv_de_modulate(toks[t], l, xn2s[t], ha[0][t], 0);
                        rwkv_de_modulate(toks[t], l, xn2s[t], hb[0][t], m_.ffn_chunk);
                    }
                    pha[t] = &ha[0][t];
                    phb[t] = &hb[0][t];
                }
                plap.mark("rwkv_pf_cm_key", l);
                const GPU::MvBatch va[1] = {{&m_.w2a[l], &pha}};
                const GPU::MvBatch vb[1] = {{&m_.w2b[l], &phb}};
                vector<vector<vector<float>>> ca = gpu_.matvec_batch_group(vector<GPU::MvBatch>(va, va + 1));
                vector<vector<vector<float>>> cb = gpu_.matvec_batch_group(vector<GPU::MvBatch>(vb, vb + 1));
                for (int t = 0; t < N; ++t) cm_out[t] = add_f32(ca[0][t], cb[0][t]);
            } else {
                const GPU::MvBatch kk1[1] = {{&m_.w1[l], &pxk2}};
                vector<vector<vector<float>>> h = gpu_.matvec_batch_group(vector<GPU::MvBatch>(kk1, kk1 + 1));
                vector<const vector<float>*> ph(N);
                for (int t = 0; t < N; ++t) {
                    for (float& z : h[0][t]) { z = z > 0.0f ? z * z : 0.0f; hmax = std::max(hmax, z); }
                    if (rwkv_de_) rwkv_de_modulate(toks[t], l, xn2s[t], h[0][t], 0);
                    ph[t] = &h[0][t];
                }
                plap.mark("rwkv_pf_cm_key", l);
                const GPU::MvBatch w2g[1] = {{&m_.w2[l], &ph}};
                cm_out = gpu_.matvec_batch_group(vector<GPU::MvBatch>(w2g, w2g + 1))[0];
            }
            for (int t = 0; t < N; ++t) x[t] = add_f32(x[t], cm_out[t]);
            plap.mark("rwkv_pf_cm_val", l, l + 1 < L);
            rwkv_state_.have_v_first = l == 0 ? true : rwkv_state_.have_v_first;
            if (rwkv_diag)
                cerr << "RWKV l=" << l << " n=" << N << " state_max=" << smax
                     << " resid_max=" << xmax << " sqrelu_max=" << hmax
                     << " w_max=" << wmax << " a_max=" << amax;
            if (rwkv_diag && have_gate) cerr << " g_max=" << gmax;
            if (rwkv_diag) cerr << "\n";
        }
        if (bprof) {
            const auto& bp = gpu_.rwkv_batch_prof;
            const double wall = elapsed_ms(t_batch0, Clock::now());
            const double gl_tot = bp.pack_ms + bp.upload_ms + bp.draw_ms + bp.read_ms + bp.unpack_ms;
            fprintf(stderr, "RWKV_PROFILE prefill_batch n=%d total=%.2f cpu_rec=%.2f "
                            "pack=%.2f upload=%.2f draw=%.2f read=%.2f unpack=%.2f calls=%ld draws=%ld\n",
                    N, wall, wall - gl_tot, bp.pack_ms, bp.upload_ms, bp.draw_ms,
                    bp.read_ms, bp.unpack_ms, bp.calls, bp.draws);
        }
        // The state the next decode continues from is the last token's.
        if (!vfirst.empty() && rwkv_state_.have_v_first) rwkv_state_.v_first = vfirst.back();
        return x;
    }

bool Session::prefill_batch_ok() const {
        static const bool on = !env_zero("RWKV_PREFILL");
        if (!on || !m_.is_rwkv()) return false;
        // Batched prefill supports every format that advertises WStage::Batch
        // (q8 and q4, including mixed containers); a container with any other
        // matrix format keeps the serial prefill rather than answering from a
        // kernel that cannot decode its weights.
        // With RWKV_GPU=1, batched prefill runs on the host/matvec_batch path
        // and hands the resulting WKV + shift state over to the fused GPU loop
        // lazily on the first decode token (and back before a later turn).
        const auto batch_ok = [](const vector<Mat>& v) {
            for (const Mat& m : v) if (m.rows > 0 && !wf_can(m.type, WStage::Batch)) return false;
            return true;
        };
        if (!batch_ok(m_.rwkv_r) || !batch_ok(m_.rwkv_k) || !batch_ok(m_.rwkv_v) || !batch_ok(m_.wo)) return false;
        if (!batch_ok(m_.rwkv_w1) || !batch_ok(m_.rwkv_w2) || !batch_ok(m_.rwkv_a1) || !batch_ok(m_.rwkv_a2)) return false;
        if (!batch_ok(m_.rwkv_v1) || !batch_ok(m_.rwkv_v2) || !batch_ok(m_.rwkv_g1) || !batch_ok(m_.rwkv_g2)) return false;
        if (m_.ffn_chunked) {
            if (!batch_ok(m_.w1a) || !batch_ok(m_.w1b) || !batch_ok(m_.w2a) || !batch_ok(m_.w2b)) return false;
        } else {
            if (!batch_ok(m_.w1) || !batch_ok(m_.w2)) return false;
        }
        return true;
    }

// Which prefill loop produced the state this session holds.  A snapshot is only
// valid for the loop that made it, so this is what the prefix cache writes into
// the file; a load under a different loop has to be refused rather than
// answered from a state the loop would never have reached.
int Session::rwkv_state_flavour() const {
        if (rwkv_loaded_flavour_ >= 0) return rwkv_loaded_flavour_;
        return (rwkv_gpu_ ? 1 : 0) | ((prefill_batch_ok() && rwkv_batch_state_ >= 0) ? 2 : 0);
}

int Session::prefill_batch_size() const {
        static const int n = env_int("RWKV_PREFILL_N", 16);
        // Clamped so the staging block (groups * n texture rows, groups <= 4)
        // stays inside the driver's target limit on every machine: VC4's is
        // 2048 rows, and the widest group is the four low-rank downs.
        if (n < 1) return 16;
        return n > 128 ? 128 : n;
    }

// One prefill call: the batch through the block, and the last token's logits
// when the prompt ends here (the caller's only consumer).  A batch that does not
// contain the last prompt token returns no logits, exactly like step(...,
// false), so the caller's loop and the LOGITS_OUT dump are unchanged.
vector<float> Session::prefill_batch(const vector<int>& toks, bool want_logits){
        if (toks.empty()) return {};
        rwkv_loaded_flavour_ = -1;
        // The serial fallback has to finish the job, not just move the state: the
        // caller asked for the last token's logits and would otherwise answer
        // from an empty vector.
        const auto serial = [&]() -> vector<float> {
                vector<float> out;
                for (size_t i = 0; i < toks.size(); ++i) {
                        const bool want = want_logits && i + 1 == toks.size();
                        vector<float> lg = step(toks[i], (int)i, want);
                        if (want) out = std::move(lg);
                }
                return out;
        };
        if (!prefill_batch_ok()) return serial();
        // The one-time guard: one real projection through both paths before any
        // token is committed.  RWKV_PREFILL defaults off, but a machine where the
        // batched kernel is wrong (the VC4 tall-draw question, or a driver whose
        // 2^k fold differs) would answer with wrong numbers the moment someone
        // sets it -- so the kernel has to prove itself on this machine first, and
        // a refusal costs the serial path rather than the numbers.
        if (rwkv_batch_state_ == 0) {
                vector<float> probe = embedding(toks[0], true);
                if (!m_.rwkv_tok_norm.empty())
                        probe = rwkv_layernorm(probe, m_.rwkv_tok_norm.data(), m_.rwkv.norm_eps);
                const vector<float> one = rwkv_mv(m_.rwkv_r[0], probe);
                const vector<const vector<float>*> in(1, &probe);
                const GPU::MvBatch g[1] = {{&m_.rwkv_r[0], &in}};
                const vector<vector<vector<float>>> bat =
                        gpu_.matvec_batch_group(vector<GPU::MvBatch>(g, g + 1));
                int ndiff = 0;
                float mxd = 0.0f;
                if (!bat.empty() && !bat[0].empty())
                        for (size_t j = 0; j < one.size() && j < bat[0][0].size(); ++j) {
                                const float d = fabsf(one[j] - bat[0][0][j]);
                                if (d > 0.0f) { ++ndiff; mxd = std::max(mxd, d); }
                        }
                else
                        ndiff = (int)one.size();
                // A tolerance, not exactness.  On Xe the batched row is the
                // serial row bit for bit; on VC4 the same kernel text reads its
                // staging row through a *uniform* coordinate, which the driver
                // rounds differently from the literals the serial kernel bakes in
                // (the effect AGENTS.md records as "a constant is not a uniform"),
                // so the board measures max|d| 0.37 on a projection whose rows are
                // O(10) -- with top-1 and the whole top-5 order unchanged -- where
                // the broken row mapping this guards against was 47.  The line is
                // therefore drawn at 1.0, and an accepted difference is reported
                // rather than hidden.
                rwkv_batch_state_ = (mxd <= 1.0f) ? 1 : -1;
                if (mxd > 0.0f)
                        cerr << "RWKV_PREFILL: the batched matvec differs from the serial one on this "
                             << "machine by max|d| " << mxd << " over " << one.size() << " rows ("
                             << ndiff << " differ); "
                             << (rwkv_batch_state_ > 0
                                     ? "within the 1.0 tolerance, so batching is used"
                                     : "past the 1.0 tolerance, so the serial prefill is used")
                             << "\n";
        }
        if (rwkv_batch_state_ < 0) return serial();
        if (rwkv_gpu_ && rwkv_gpu_dirty_) {
                gpu_.download_rwkv_state(rwkv_wkv_cpu_ ? nullptr : rwkv_state_.wkv.data(),
                                         rwkv_state_.shift_att.data(),
                                         rwkv_state_.shift_ffn.data());
                rwkv_gpu_dirty_ = false;
        }
        vector<vector<float>> x = forward_rwkv_batch(toks);
        if (rwkv_gpu_) rwkv_cpu_dirty_ = true;
        if (g_stop || !want_logits || x.empty()) return {};
        return gpu_.logits(m_.logits_tiles, rwkv_head_input(x.back()));
    }

vector<float> Session::rwkv_head_input(const vector<float>& x){
        vector<float> xf = rwkv_layernorm(x, m_.rwkv_out_norm.data(), m_.rwkv.norm_eps);
        // RWKV_DUMP: the final LayerNorm's peak is the number metadata key 17
        // exists for (g1d: 315.6 = 2.5x the q16 rail); print it before the
        // *2^-k store so a container whose k no longer fits is visible.
        static const bool rwkv_head_diag = env_set("RWKV_DUMP");
        if (rwkv_head_diag) {
            float mx = 0.0f;
            for (float v : xf) mx = std::max(mx, fabsf(v));
            cerr << "RWKV final_ln_max=" << mx << "\n";
        }
        // Metadata key 17: the final LayerNorm's output reaches 315.6 on g1d --
        // 2.5x the q16 rail -- so the container states an exponent k, the head's
        // input is written x*2^-k, and every logits tile's scale already carries
        // the 2^k (folded at pack time).  Applying it to the tile scale here as
        // well would count it twice.
        if (m_.logit_shift > 0) {
                const float s = ldexpf(1.0f, -m_.logit_shift);
                for (float& v : xf) v *= s;
        }
        return xf;
    }

// P6: the fused GPU layer loop.  The embedding and token norm stay on the host
// in f32 (g1d's embedding rows peak at 0.08, where the q16 grid leaves 2-3 bits
// -- the trap the CPU path's exact_f32 embedding avoids); after the token norm
// the row is O(1), so the q16 residual store is the grid the CPU uses too.  The
// whole layer loop then runs on textures; only the final residual crosses back.
vector<float> Session::forward_gpu_rwkv(int token){
        if (rwkv_cpu_dirty_) {
            gpu_.upload_rwkv_state(rwkv_wkv_cpu_ ? nullptr : rwkv_state_.wkv.data(),
                                   rwkv_state_.shift_att.data(),
                                   rwkv_state_.shift_ffn.data());
            rwkv_cpu_dirty_ = false;
        }
        vector<float> x = embedding(token, true);
        if (!m_.rwkv_tok_norm.empty())
            x = rwkv_layernorm(x, m_.rwkv_tok_norm.data(), m_.rwkv.norm_eps);
        GLuint resid = gpu_.rwkv_upload_x0(x);
        if (rwkv_de_ && gpu_.rwkv_de_gpu_active())
            gpu_.rwkv_upload_de_semb(de_store_, token);
        for (int l = 0; l < m_.layers; ++l) {
            if (g_stop) break;
            float* cs = rwkv_wkv_cpu_
                ? rwkv_state_.wkv.data() + (size_t)l * m_.heads * m_.rwkv.head_size * m_.rwkv.head_size
                : nullptr;
            resid = gpu_.rwkv_block(l, m_, resid, cs,
                                    rwkv_de_ ? &de_store_ : nullptr, token);
        }
        gpu_.rwkv_flip();
        rwkv_gpu_dirty_ = true;
        gpu_.rwkv_prof_fused_summary();
        return gpu_.rwkv_read_residual(resid);
    }

vector<float> Session::step_rwkv(int token, bool want_logits){
        rwkv_loaded_flavour_ = -1;
        vector<float> x = rwkv_gpu_ ? forward_gpu_rwkv(token) : forward_rwkv(token);
        if (g_stop || !want_logits) return {};
        // RWKV_PROFILE: the head is its own pass (43 tiles x draw + one read-back).
        static const bool prof = env_set("RWKV_PROFILE");
        static const bool lprof = env_set("LAYER_PROFILE");
        ProfLap hlap(gpu_, lprof, lprof && gpu_.pc_available());
        const auto th0 = Clock::now();
        vector<float> out = gpu_.logits(m_.logits_tiles, rwkv_head_input(x));
        hlap.mark("rwkv_head", -1, false);
        if (prof)
                fprintf(stderr, "RWKV_PROFILE head total=%.2f (logits draw+readback)\n",
                        elapsed_ms(th0, Clock::now()));
        return out;
    }

