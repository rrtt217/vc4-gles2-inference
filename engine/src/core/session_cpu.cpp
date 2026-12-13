// Session members for the CPU reference path: layer loop, host ops, and KV8_SIM.

#include "core/session_internal.h"


// KV8_SIM probe (default off): quantise the CPU float KV cache to 8 bits at
// read time.  The cache holds the same float K/V the GPU path quantises, and
// both paths consume the dequantised value, so this prices the grid without a
// GPU kernel.  Modes: 1 global scale on K and V, 2 per-head dynamic scale on
// both, 3 global K only, 4 global V only, 5 per-head V only, 6 per-head K only.
// KV8_SIM_SCALE sets the global grid (default 16, the KV_PACK=8 default).
static int kv8_sim_mode(){
    static const int m = env_int("KV8_SIM", 0);
    return m;
}
static float kv8_sim_scale(){
    static const float s = getenv("KV8_SIM_SCALE") ? (float)atof(getenv("KV8_SIM_SCALE")) : 16.0f;
    return s > 0.0f ? s : 16.0f;
}
static inline float kv8_round(float v, float s){
    float q = floorf(v * s + 0.5f);
    q = q > 127.0f ? 127.0f : (q < -128.0f ? -128.0f : q);
    return q / s;
}

vector<float> Session::forward(int token, int pos){
        vector<float> x = embedding(token);
        for (int l = 0; l < m_.layers; ++l) {
            if (g_stop) return x;
            vector<float> xb = getenv("CPU_RMS_GPU")
                    ? rms_gpu(x, l, false)
                    : rms_norm(x, m_.rms_att.data() + (size_t)l * m_.dim);
            if (getenv("STAGE_DUMP")) gpu_.dump_cpu_row(xb, gpu_.act_fmt_, "xb", 4096);
            vector<float> wo;
            if (m_.is_conv(l)) {
                // LFM2 conv block: in_proj -> gate -> depthwise causal conv
                // (k taps, state in conv_state_) -> gate -> out_proj.  Every
                // stage that the GPU stores as q16 is quantised here too, so
                // this is the reference the GPU kernel must reproduce.
                const int dim = m_.dim, k = m_.conv_k;
                vector<float> gb = gpu_.matvec_s(m_.conv_in_b[l], xb);
                vector<float> gc = gpu_.matvec_s(m_.conv_in_c[l], xb);
                vector<float> gx = gpu_.matvec_s(m_.conv_in_x[l], xb);
                vector<float> gated(dim), cv(dim);
                for (int i = 0; i < dim; ++i)
                    gated[i] = act_f32() ? gb[i] * gx[i] : quantize_act_f(gb[i] * gx[i]);
                vector<float>& st = conv_state_[l];
                for (int i = 0; i < dim; ++i) {
                    float acc = 0.0f;
                    for (int j = 0; j < k; ++j) {
                        const float v = (j + 1 < k) ? st[(size_t)j * dim + i] : gated[i];
                        acc += m_.conv_w[l][(size_t)i * k + j] * v;
                    }
                    cv[i] = act_f32() ? acc : quantize_act_f(acc);
                }
                if (k > 1) {
                    for (int j = 0; j + 2 < k; ++j)
                        memcpy(st.data() + (size_t)j * dim, st.data() + (size_t)(j + 1) * dim,
                               sizeof(float) * dim);
                    memcpy(st.data() + (size_t)(k - 2) * dim, gated.data(), sizeof(float) * dim);
                }
                vector<float> y(dim);
                for (int i = 0; i < dim; ++i)
                    y[i] = act_f32() ? gc[i] * cv[i] : quantize_act_f(gc[i] * cv[i]);
                if (getenv("CONV_DEBUG") && l == 0) {
                    cerr << "CV pos=" << pos << " xb";
                    for (int i = 0; i < 5; ++i) cerr << " " << xb[i];
                    cerr << " | B";
                    for (int i = 0; i < 5; ++i) cerr << " " << gb[i];
                    cerr << " | C";
                    for (int i = 0; i < 3; ++i) cerr << " " << gc[i];
                    cerr << " | x";
                    for (int i = 0; i < 3; ++i) cerr << " " << gx[i];
                    cerr << " | gated";
                    for (int i = 0; i < 5; ++i) cerr << " " << gated[i];
                    cerr << " | cv";
                    for (int i = 0; i < 5; ++i) cerr << " " << cv[i];
                    cerr << " | y";
                    for (int i = 0; i < 5; ++i) cerr << " " << y[i];
                    cerr << " | w0..2 " << m_.conv_w[l][0] << " " << m_.conv_w[l][1]
                         << " " << m_.conv_w[l][2] << "\n";
                }
                if (getenv("STAGE_DUMP")) gpu_.dump_cpu_row(gated, gpu_.act_fmt_, "cvg", 4096);
                wo = gpu_.matvec_s(m_.conv_out[l], y);
            } else if (gpu_attn_) {
                GLuint xtex = gpu_.upload_input(xb);
                GLuint atex = gpu_.attention_block(m_.qkv[l], xtex, l, pos);
                if (getenv("CPU_ADD_GPU")) {
                        // Probe: the attention output's residual add with the
                        // fused arithmetic (one rounding), like matvec_add.
                        GLuint r = gpu_.upload_hidden(x);
                        gpu_.matvec_add(m_.wo[l], atex, r, gpu_.hidden_a_, gpu_.ffn_fmt_);
                        wo = read_hidden(gpu_.hidden_a_);
                        wo.resize(x.size());
                        x = wo;                     // already x + wo
                        wo.assign(x.size(), 0.0f);
                } else {
                        wo = gpu_.matvec_from(m_.wo[l], atex);
                }
            } else {
                vector<float> qkv = gpu_.matvec_s(m_.qkv[l], xb);
                vector<float> q(qkv.begin(), qkv.begin() + m_.dim);
                vector<float> k(qkv.begin() + m_.dim, qkv.begin() + m_.dim + m_.kv_dim);
                vector<float> v(qkv.begin() + m_.dim + m_.kv_dim, qkv.begin() + m_.dim + 2 * m_.kv_dim);
                if (m_.qk_norm) {
                    q = head_rms_norm(q, m_.heads, m_.q_norm.data() + (size_t)l * m_.head_dim);
                    k = head_rms_norm(k, m_.kv_heads, m_.k_norm.data() + (size_t)l * m_.head_dim);
                }
                q = rope(q, m_.heads, pos);
                k = rope(k, m_.kv_heads, pos);
                memcpy(kv_cache_k_[l].data() + (size_t)pos * m_.kv_dim, k.data(), m_.kv_dim * 4);
                memcpy(kv_cache_v_[l].data() + (size_t)pos * m_.kv_dim, v.data(), m_.kv_dim * 4);
                vector<float> att = attention(q, l, pos);
                vector<float> att_q16(att.size());
                for (size_t i = 0; i < att.size(); ++i)
                    att_q16[i] = act_f32() ? att[i] : quantize_act_f(att[i]);
                if (getenv("STAGE_DUMP")) gpu_.dump_cpu_row(att_q16, gpu_.act_fmt_, "att", 4096);
                wo = gpu_.matvec_s(m_.wo[l], att_q16);
            }
            vector<float> x1 = add_q16(x, wo);
            if (getenv("STAGE_DUMP")) gpu_.dump_cpu_row(x1, gpu_.act_fmt_, "x1", 4096);
            vector<float> xbf = getenv("CPU_RMS_GPU")
                    ? rms_gpu(x1, l, true)
                    : rms_norm(x1, m_.rms_ffn.data() + (size_t)l * m_.dim);
            if (getenv("STAGE_DUMP")) gpu_.dump_cpu_row(xbf, gpu_.act_fmt_, "xbf", 4096);
            vector<float> o2;
            int expert = -1;
            if (m_.is_moe() && getenv("MOE_FIXED")) {
                // Probe: skip the router and its read-back, pin one expert.
                expert = atoi(getenv("MOE_FIXED"));
            } else if (m_.is_moe()) {
                vector<float> gate = gpu_.matvec_s(m_.router[l], xbf);
                expert = pick_expert(gate);
                if (getenv("MOE_DUMP"))
                    cerr << "MOE l=" << l << " route=" << expert << " gate="
                         << gate[0] << "," << gate[1] << "," << gate[2] << "," << gate[3] << "\n";
            }
            const FfnMats f = ffn_mats(m_, l, expert);
            // Metadata key 15: the serial FFN kernels write the SwiGLU hidden
            // *2^-hs (and w2's scale was folded by 2^hs), so the CPU FFN path
            // divides the float hidden before its matvec upload.
            const int hs = m_.hid_shift(l);
            const float hsm = hs > 0 ? ldexpf(1.0f, -hs) : 1.0f;
            bool gpu_ffn = m_.is_moe() || !m_.w1.empty();
            if (getenv("CPU_FFN")) gpu_ffn = false;
            else if (getenv("GPU_FFN")) gpu_ffn = atoi(getenv("GPU_FFN")) != 0;
            if (!gpu_ffn && m_.is_bicross()) {
                // One block, one call: the CPU oracle for the fused path.
                o2 = bicross_ffn(xbf, l);
            } else if (!gpu_ffn) {
                vector<float> h;
                if (m_.ffn_chunked) {
                    vector<float> h1 = gpu_.matvec_s(*f.w1a, xbf);
                    vector<float> h3 = gpu_.matvec_s(*f.w3a, xbf);
                    vector<float> hh;
                    hh.reserve(2 * m_.ffn_chunk);
                    hh.insert(hh.end(), h1.begin(), h1.end());
                    hh.insert(hh.end(), h3.begin(), h3.end());
                    vector<float> ha = swiglu(hh, m_.ffn_chunk);
                    if (hs) for (float& v : ha) v *= hsm;
                    h1 = gpu_.matvec_s(*f.w1b, xbf);
                    h3 = gpu_.matvec_s(*f.w3b, xbf);
                    hh.clear(); hh.reserve(2 * (f.width - m_.ffn_chunk));
                    hh.insert(hh.end(), h1.begin(), h1.end());
                    hh.insert(hh.end(), h3.begin(), h3.end());
                    vector<float> hb = swiglu(hh, f.width - m_.ffn_chunk);
                    if (hs) for (float& v : hb) v *= hsm;
                    o2 = add_q16(gpu_.matvec_s(*f.w2a, ha), gpu_.matvec_s(*f.w2b, hb));
                } else {
                    if (f.w1 && f.w1->rows) {
                        vector<float> h1 = gpu_.matvec_s(*f.w1, xbf);
                        vector<float> h3 = gpu_.matvec_s(*f.w3, xbf);
                        h.reserve(2 * f.width);
                        h.insert(h.end(), h1.begin(), h1.end());
                        h.insert(h.end(), h3.begin(), h3.end());
                    } else {
                        h = gpu_.matvec_s(*f.w13, xbf);
                    }
                    vector<float> hid = swiglu(h);
                    if (hs) for (float& v : hid) v *= hsm;
                    o2 = gpu_.matvec_s(*f.w2, hid);
                }
            } else {
                GLuint xtex = gpu_.upload_input(xbf);
                GLuint htex = 0;
                if (m_.ffn_chunked) {
                    GLuint ha, hb;
                    gpu_.ffn_split_chunked(*f.w1a, *f.w3a, *f.w1b, *f.w3b, xtex,
                                           m_.ffn_chunk, f.width - m_.ffn_chunk, ha, hb, hs);
                    if (getenv("CPU_ADD_GPU")) {
                        // Probe: fold the residual the way the fused path does
                        // (one rounding per stage) instead of two read-backs
                        // plus a CPU add.
                        GLuint r1 = gpu_.upload_hidden(x1);
                        gpu_.matvec_add(*f.w2a, ha, r1, gpu_.hidden_a_, gpu_.ffn_fmt_);
                        gpu_.matvec_add(*f.w2b, hb, gpu_.hidden_a_.tex, gpu_.hidden_b_, gpu_.ffn_fmt_);
                        o2 = read_hidden(gpu_.hidden_b_);
                        o2.resize(x1.size());
                        x1 = o2;
                        o2.assign(x1.size(), 0.0f);
                    } else {
                        o2 = add_q16(gpu_.matvec_from(*f.w2a, ha), gpu_.matvec_from(*f.w2b, hb));
                    }
                }
                if (!m_.ffn_chunked) {
                    htex = ffn_hidden(f.w1 ? *f.w1 : Mat(), f.w3 ? *f.w3 : Mat(),
                                      f.w13 ? *f.w13 : Mat(), f.width, l, xtex, hs);
                    o2 = gpu_.matvec_from(*f.w2, htex);
                }
            }
            x = add_q16(x1, o2);
            if (getenv("HIDDEN_DUMP")) gpu_.dump_cpu_row(x, gpu_.act_fmt_, "hidA", 4096);
        }
        return x;
    }

vector<float> Session::rms_gpu(const vector<float>& x, int layer, bool ffn){
        // rmsnorm reads the residual layout (res_fmt_), not the activation one:
        // the fused path feeds it upload_hidden()'s texture.
        GLuint xt = gpu_.upload_hidden(x);
        Target& t = ffn ? gpu_.xbf_ : gpu_.xb_;
        gpu_.rmsnorm(xt, ffn ? gpu_.rms_ffn_tex_[layer] : gpu_.rms_att_tex_[layer], t);
        vector<uint8_t> b = gpu_.read_bytes(t, t.w, 1);
        vector<float> out(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
                const size_t o = (i / 2) * 4 + (i % 2) * 2;
                int u = (int)b[o] * 256 + (int)b[o + 1];
                if (u >= 32768) u -= 65536;
                out[i] = (float)u / ACT_SCALE;
        }
        return out;
}

vector<float> Session::rms_final_gpu(const vector<float>& x){
        GLuint xt = gpu_.upload_hidden(x);
        gpu_.rmsnorm(xt, gpu_.rms_final_tex_, gpu_.xf_);
        vector<uint8_t> b = gpu_.read_bytes(gpu_.xf_, gpu_.xf_.w, 1);
        vector<float> out(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
                const size_t o = (i / 2) * 4 + (i % 2) * 2;
                int u = (int)b[o] * 256 + (int)b[o + 1];
                if (u >= 32768) u -= 65536;
                out[i] = (float)u / ACT_SCALE;
        }
        return out;
}

vector<float> Session::rms_norm(const vector<float>& x, const float* w){
        float ss = 0;
        for (float v : x) ss += v * v;
        ss /= x.size();
        // The container states its eps in metadata key 11 and the GPU path
        // passes it to the shader (engine.cpp set_rms_eps); the CPU layer loop
        // used to hardcode 1e-5, which is 10x MiniMind3's 1e-6 and made
        // GPU_LAYER=0 disagree with the fused path by more than the activation
        // grid.  `rms_eps` defaults to 1e-5, so a container without the key
        // keeps the old arithmetic.
        const float eps = m_.rms_eps > 0.0f ? m_.rms_eps : 1e-5f;
        float r = 1.0f / sqrtf(ss + eps);
        vector<float> o(x.size());
        for (size_t i = 0; i < x.size(); ++i)
            o[i] = quantize_act_f(w[i] * (r * x[i]));
        return o;
    }

vector<float> Session::head_rms_norm(const vector<float>& v, int n_heads, const float* w){
        vector<float> o(v.size());
        const int hd = m_.head_dim;
        for (int h = 0; h < n_heads; ++h) {
            const int base = h * hd;
            float ss = 0;
            for (int i = 0; i < hd; ++i) { float x = v[base + i]; ss += x * x; }
            float r = 1.0f / sqrtf(ss / hd + 1e-6f);
            for (int i = 0; i < hd; ++i) o[base + i] = w[i] * (r * v[base + i]);
        }
        return o;
    }

vector<float> Session::rope(const vector<float>& v, int n_heads, int pos){
        vector<float> o = v;
        int half = m_.head_dim / 2;
        for (int h = 0; h < n_heads; ++h) {
            int base = h * m_.head_dim;
            if (m_.rope_half) {
                for (int i = 0; i < half; ++i) {
                    float c = rope_cos_[(size_t)pos * half + i];
                    float s = rope_sin_[(size_t)pos * half + i];
                    float a = o[base + i], b = o[base + i + half];
                    o[base + i] = a * c - b * s;
                    o[base + i + half] = a * s + b * c;
                }
            } else {
                for (int i = 0; i < half; ++i) {
                    float c = rope_cos_[(size_t)pos * half + i];
                    float s = rope_sin_[(size_t)pos * half + i];
                    float a = o[base + 2 * i], b = o[base + 2 * i + 1];
                    o[base + 2 * i] = a * c - b * s;
                    o[base + 2 * i + 1] = a * s + b * c;
                }
            }
        }
        return o;
    }

vector<float> Session::attention(const vector<float>& q, int layer, int pos){
        int group = m_.heads / m_.kv_heads;
        vector<float> out(m_.dim);
        vector<float> scores(pos + 1);
        const int qmode = kv8_sim_mode();
        const float qscale = kv8_sim_scale();
        vector<float> kbuf, vbuf;
        if (qmode) {
            kbuf.resize((size_t)(pos + 1) * m_.kv_dim);
            vbuf.resize((size_t)(pos + 1) * m_.kv_dim);
        }
        for (int h = 0; h < m_.heads; ++h) {
            int kvh = h / group;
            const float* kb = kv_cache_k_[layer].data() + (size_t)kvh * m_.head_dim;
            const float* vb = kv_cache_v_[layer].data() + (size_t)kvh * m_.head_dim;
            if (qmode) {
                const bool qk = qmode == 1 || qmode == 2 || qmode == 3 || qmode == 6;
                const bool qv = qmode == 1 || qmode == 2 || qmode == 4 || qmode == 5;
                const bool ph = qmode == 2 || qmode == 5 || qmode == 6;
                float kmx0 = 0.0f, vmx0 = 0.0f;
                for (int t = 0; t <= pos; ++t) {
                    float mk = 0.0f, mv = 0.0f;
                    for (int i = 0; i < m_.head_dim; ++i) {
                        mk = std::max(mk, fabsf(kb[(size_t)t * m_.kv_dim + i]));
                        mv = std::max(mv, fabsf(vb[(size_t)t * m_.kv_dim + i]));
                    }
                    if (t == 0) { kmx0 = mk; vmx0 = mv; }
                    const float sk = (ph && qk && mk > 0.0f) ? 127.0f / mk : qscale;
                    const float sv = (ph && qv && mv > 0.0f) ? 127.0f / mv : qscale;
                    for (int i = 0; i < m_.head_dim; ++i) {
                        const size_t o = (size_t)t * m_.kv_dim + i;
                        kbuf[o] = qk ? kv8_round(kb[o], sk) : kb[o];
                        vbuf[o] = qv ? kv8_round(vb[o], sv) : vb[o];
                    }
                }
                if (pos == 0 && getenv("KV8_STATS"))
                    cerr << "KV8STAT layer=" << layer << " head=" << kvh
                         << " kmax=" << kmx0 << " vmax=" << vmx0 << "\n";
                kb = kbuf.data();
                vb = vbuf.data();
            }
            float mx = -1e30f;
            for (int t = 0; t <= pos; ++t) {
                float s = 0;
                for (int i = 0; i < m_.head_dim; ++i)
                    s += q[h * m_.head_dim + i] * kb[(size_t)t * m_.kv_dim + i];
                s /= sqrtf((float)m_.head_dim);
                scores[t] = s;
                mx = max(mx, s);
            }
            float sum = 0;
            for (int t = 0; t <= pos; ++t) { scores[t] = expf(scores[t] - mx); sum += scores[t]; }
            for (int t = 0; t <= pos; ++t) scores[t] /= sum;
            for (int i = 0; i < m_.head_dim; ++i) {
                float s = 0;
                for (int t = 0; t <= pos; ++t)
                    s += scores[t] * vb[(size_t)t * m_.kv_dim + i];
                out[h * m_.head_dim + i] = s;
            }
        }
        return out;
    }

vector<float> Session::add_q16(const vector<float>& a, const vector<float>& b){
        vector<float> o(a.size());
        if (m_.res_q24) {
                // Same grid, 256x the range: the clamp moves from 128 to 32768.
                for (size_t i = 0; i < a.size(); ++i) {
                        float v = a[i] + b[i];
                        float q = roundf(v * 256.0f);
                        q = fmaxf(-8388608.0f, fminf(8388607.0f, q));
                        o[i] = q / 256.0f;
                }
                return o;
        }
        for (size_t i = 0; i < a.size(); ++i)
            o[i] = act_f32() ? a[i] + b[i] : quantize_act_f(a[i] + b[i]);
        return o;
    }

vector<float> Session::swiglu(const vector<float>& h, int n){
        vector<float> o(n);
        for (int i = 0; i < n; ++i) {
            float a = h[i], b = h[n + i];
            o[i] = act_f32() ? (a / (1.0f + expf(-a))) * b : quantize_act_f((a / (1.0f + expf(-a))) * b);
        }
        return o;
    }

vector<float> Session::swiglu(const vector<float>& h){
        return swiglu(h, m_.hidden);
}

// The BiCrossGate FFN, CPU.  This is the *oracle* for the fused path rather
// than a fast path: `GPU_LAYER=1` draws three new kernels for the block and
// CPU_FFN=1 has to be able to say whether they agree, so the arithmetic here is
// the reference's, in float.
//
//   q1,q2 = q(x).chunk(2); a = act1(q1*x); c = act2(q2*x)
//   y = down( gate(concat(a,c)) * up(x) )
//
// The gelu is the exact erf form (PyTorch's F.gelu default); the tanh
// approximation is a different function at this block's operand scale.
vector<float> Session::bicross_ffn(const vector<float>& x, int l){
    const int d = m_.dim, i = m_.hidden;
    const float* act = (const float*)(const void*)&m_.bicross_acts;
    (void)act;
    const int a1 = m_.bicross_acts & 0xFF, a2 = (m_.bicross_acts >> 8) & 0xFF;
    auto f = [](int code, float v) -> float {
        if (code == 2) return 0.5f * v * (1.0f + erff(v * 0.70710678f));
        return v / (1.0f + expf(-v));
    };
    // q(x) is one 2*dim draw; its halves feed the two activations.
    vector<float> q = gpu_.matvec_s(m_.bicross_q[l], x);
    vector<float> cat(2 * d), up(i);
    for (int k = 0; k < d; ++k) {
        cat[k]         = quantize_act_f(f(a1, q[k] * x[k]));
        cat[d + k]     = quantize_act_f(f(a2, q[d + k] * x[k]));
    }
    up = gpu_.matvec_s(m_.w1[l], x);                 // up(x), the w1 slot
    vector<float> gate = gpu_.matvec_s(m_.bicross_gate[l], cat);
    vector<float> hid(i);
    for (int k = 0; k < i; ++k) hid[k] = quantize_act_f(gate[k] * up[k]);
    return gpu_.matvec_s(m_.w2[l], hid);             // down(x), the w2 slot
}

