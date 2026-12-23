#include "core/session_internal.h"
#include "core/adapter.h"

// Default-off probe (PASS_DUP=embed,rms_att,rms_ffn,rms_final,logits,logits_draw
// or all): replay one fixed per-token pass.  Every shader involved is
// deterministic and writes the same target from unchanged inputs, so the replay
// reproduces the same texels and the output stays byte-identical; the end-to-end
// delta is that pass's true marginal cost.  Prices what is left after the
// matvec kernels: the fixed passes, the read-back and the per-token sync.
// Default-off probe (MATVEC_DUP=wo,ffn,w2 or all): replay one weight-matrix
// pass per layer.  It exists because ATTN_DUP and PASS_DUP between them leave
// the four matvec kernels as a single ~200 ms residual, and that residual is
// where the q4/q8 gap lives (FFN gate + w2 carry ~57 of the 102 ms).  Same
// contract as the other two: every shader involved is deterministic and writes
// the same target from unchanged inputs, so the replay reproduces the same
// texels and the output stays byte-identical; the end-to-end delta is that
// kernel's true marginal cost.  `ffn` prices the whole split-chunked FFN
// (gate + swiglu), `w2` prices both column halves.
static bool dup_env(const char* envname, const char* name){
    const char* e = getenv(envname);
    if (!e || !*e) return false;
    const std::string env(e), want(name);
    size_t p = 0;
    while (p <= env.size()) {
        const size_t q = env.find(",", p);
        const std::string tok = env.substr(p, q == std::string::npos ? std::string::npos : q - p);
        if (tok == want || tok == "all") return true;
        if (q == std::string::npos) break;
        p = q + 1;
    }
    return false;
}
static bool pass_dup(const char* name){ return dup_env("PASS_DUP", name); }

void Session::reset(){
        // Capture the referents, destroy, reconstruct in place: the references
        // cannot be rebound, and the two objects this points at outlive the
        // session (they are main()'s Model and GPU).
        Model* m = &m_;
        GPU* g = &gpu_;
        this->~Session();
        new (this) Session(*m, *g);
    }

Session::Session(Model& model, GPU& gpu) : m_(model), gpu_(gpu){
        // The format plan is decided from the model and the env, and the GPU
        // outlives the session: start from the defaults so a previous model's
        // choices (ACT8, RES_PACK) cannot leak into this one.
        gpu_.reset_format_plan();
        if (env_zero("GPU_LAYER")) {
                cerr << "GPU_LAYER=0 is retired: the fused GPU layer loop is the "
                        "only layer loop; unset GPU_LAYER or set GPU_LAYER=1\n";
                exit(2);
        }
        // RWKV-7 has no attention block, no FFN gate pair and no KV cache, so
        // none of the fused path's state applies: its layer loop is matvec +
        // host elementwise (docs/rwkv7.md), and everything
        // below -- the conv history, the KV caches, the rope tables, the
        // rmsnorm weight textures, init_attention() -- would be state nothing
        // reads.  RWKV-7 runs its own loop in both cases.
        if (m_.is_rwkv()) {
                // RWKV-7 keeps its recurrence in rwkv_state_ (the disk prefix
                // cache stores a WKV snapshot, version 6), never in the KV
                // textures, so init_attention() and the rope tables are skipped.
                // The recurrence and both token-shift vectors: zero here, and
                // again through reset() (the REPL's /model reconstructs the
                // session, which is what drops a previous model's state).
                zero_rwkv_state();
                // P6: the fused GPU layer loop is the default; RWKV_GPU=0
                // restores the CPU serial loop (the numeric reference).
                if (rwkv_gpu_wanted() && !gpu_es3_ok()) {
                    fprintf(stderr, "RWKV_GPU: driver offers no ESSL 3.00; falling back to the RWKV CPU loop\n");
                }
                rwkv_gpu_ = rwkv_gpu_wanted() && gpu_es3_ok();
                rwkv_wkv_cpu_ = env_flag("RWKV_WKV_CPU") || !gpu_es3_ok();
                // The ablation switch is read here, once, for all three paths:
                // the CPU loop, the batched prefill and the fused GPU loop read
                // `rwkv_de_`, so `RWKV_DE=0` cannot mean "only one of them".
                rwkv_de_ = m_.has_de() && !env_zero("RWKV_DE");
                if (m_.has_de()) {
                        // The per-token table lives in the container's embedded
                        // non-mmap tail section at `m_.de.tail_off`.  A container
                        // that declares the modulation and cannot open its tail
                        // does not run at all: the unmodulated channel mix answers
                        // from a different model (PPL 6069 against 7.34), and
                        // nothing downstream could tell.  Under RWKV_DE=0 the tail
                        // is validated without allocating cache or scale memory.
                        std::string err;
                        if (!de_store_.open(m_.container_path, m_.de, m_.layers, &err, !rwkv_de_)) {
                                cerr << "deepembed: " << err << "\n"
                                     << "deepembed: this container declares a DeepEmbed "
                                        "channel mix (metadata key 24) and cannot run "
                                        "without its table\n";
                                exit(1);
                        }
                        if (!rwkv_de_)
                                fprintf(stderr, "deepembed: tail @%llu validated (RWKV_DE=0 ablation, table disabled)\n",
                                        (unsigned long long)m_.de.tail_off);
                        else
                                fprintf(stderr, "deepembed: tail @%llu (%d tokens, rank %d, %zu B/record, "
                                                "%zu cache slot(s), scales %s)\n",
                                        (unsigned long long)m_.de.tail_off, m_.de.vocab, m_.de.rank,
                                        de_store_.slot_bytes(), de_store_.slots(),
                                        de_store_.scales_mode());
                }
                gpu_.init_rwkv_formats(m_.dim);
                if (rwkv_gpu_) gpu_.init_rwkv(m_, rwkv_de_);
                fprintf(stderr, "formats: rwkv act %s res %s ffn %s proj %s | kv none (recurrent)\n",
                        x_format_name(gpu_.act_fmt_), x_format_name(gpu_.res_fmt_),
                        x_format_name(gpu_.ffn_fmt_), x_format_name(gpu_.proj_fmt_));
                return;
        }
        // Both loops are correct for a hybrid model since 2026-11-12: the q8
        // conv block was reading its matvec output 256 too large (a q24 encode
        // bug in matvec_q8's I16_2 branch) and the i16 residual format was
        // decided from an empty wo.  No fallback is needed.
        if (m_.hybrid) {
            gpu_.init_conv(m_.layers, m_.dim);
            for (int l = 0; l < m_.layers; ++l)
                if (m_.is_conv(l))
                    gpu_.set_conv_kernel(l, m_.conv_w[l].data(), m_.dim, m_.conv_k);
        }
        // RWKV-7 keeps no KV cache and no RoPE: its cross-token state is the
        // fixed-size WKV matrix plus two shift vectors (RwkvState).  Allocating
        // seq*kv_dim KV rows and a seq*half RoPE table for it would waste RAM
        // (and startup time) for buffers no RWKV kernel ever reads.
        if (!m_.is_rwkv()) {
            const int half = m_.head_dim / 2;
            const int rdim = (m_.is_haidass() && m_.haidass.rope_dim > 0) ? m_.haidass.rope_dim : m_.head_dim;
            const int rhalf = rdim / 2;
            rope_cos_.resize((size_t)m_.seq * half);
            rope_sin_.resize((size_t)m_.seq * half);
            for (int p = 0; p < m_.seq; ++p) {
                for (int i = 0; i < half; ++i) {
                    if (i >= rhalf) {
                        rope_cos_[(size_t)p * half + i] = 1.0f;
                        rope_sin_[(size_t)p * half + i] = 0.0f;
                        continue;
                    }
                    float freq = 1.0f / powf(m_.rope_theta, (2.0f * i) / rdim);
                    // A `longrope` model scales pair i's angle by 1/factor_i
                    // (metadata key 18): 32 different bases on a 64-wide head.
                    // Empty for every plain-theta container.
                    if (!m_.rope_factors.empty()) freq /= m_.rope_factors[(size_t) i];
                    float a = p * freq;
                    rope_cos_[(size_t)p * half + i] = cosf(a);
                    rope_sin_[(size_t)p * half + i] = sinf(a);
                }
            }
        }
        // Paired qkv matvec: two output rows per fragment, half the activation
        // decode.  Only the int8 checkpoint uses it; QKV_PAIR=0 restores the
        // single-row kernel.  The int4 pair kernel was tried and rejected: it
        // shifts q4 PPL 325.3751 -> 331.6324 and decodes 1.2% slower.
        // Decided before the format block below because the v5 qkv bias is
        // uploaded in the qkv target's own layout, which this flag picks.
        bool qkv_pair = true;
        // QKV_R3: the three-row plane needs the int8 pair family (a t3 qkv
        // writes both rows of its pair in one texel, so it has no third lane),
        // a row count that divides by 3 -- a fragment writes rows 3t, 3t+1 and
        // 3t+2 -- and no row-scale plane (the family's two wsr fetches carry two
        // scales).  Off by default; init_attention ANDs this with the
        // configuration's own conditions.
        bool qkv_triple = env_flag("QKV_R3");
        for (const Mat& m : m_.qkv) {
            if (m.rows <= 0) continue;
            if (!wf_can(m.type, WStage::QkvPair) || (m.rows & 1))
                qkv_pair = false;
            if (m.type != WeightType::INT8 || (m.rows % 3) != 0 || m.has_row_scale())
                qkv_triple = false;
        }
        if (env_zero("QKV_PAIR")) qkv_pair = false;
        if (m_.has_canon()) qkv_triple = false;
        if (!qkv_pair) qkv_triple = false;
        // A stream's format is checked against the weight-format table, not
        // a hand-written "model family" list: `act_mask` owns which kernels
        // can read which XFormat, and a value it refuses stops the run with
        // the matrix's name.  The old rule ("qkv/wo/w2 all q8") also gated
        // FFN_HID on matrices that read a different stream, and it had no
        // record for the families it happened to allow or refuse.
        const auto refuse = [&](XFormat f, const char* stream, const char* label,
                                const Mat& m) {
            if (m.rows <= 0 || wf_accepts(m.type, f)) return;
            cerr << stream << ": " << label << " is " << wf(m.type).name
                 << ", which cannot read " << x_format_name(f) << "\n";
            exit(2);
        };
        const auto refusev = [&](XFormat f, const char* stream, const char* label,
                                 const vector<Mat>& v) {
            for (const Mat& m : v) refuse(f, stream, label, m);
        };
        XFormat act_want = XFormat::I16_2;
        if (const char* a = sw_enum("ACT")) {
            if (!strcmp(a, "f32")) act_want = XFormat::F32;
            else if (!strcmp(a, "bf16")) act_want = XFormat::BF16;
            else if (!strcmp(a, "i8")) act_want = XFormat::I8_4;
        }
        // Every matrix the ACT stream feeds.  w2 is here only for v5: its
        // post-norm FFN writes swish(fc1) in ACT and reads it back in ACT;
        // a dense w2 reads FFN_HID, the other axis.
        refusev(act_want, "ACT", "qkv", m_.qkv);
        refusev(act_want, "ACT", "wo", m_.wo);
        refusev(act_want, "ACT", "w13", m_.w13);
        refusev(act_want, "ACT", "w1", m_.w1);
        refusev(act_want, "ACT", "w3", m_.w3);
        refusev(act_want, "ACT", "w1a", m_.w1a);
        refusev(act_want, "ACT", "w1b", m_.w1b);
        refusev(act_want, "ACT", "w3a", m_.w3a);
        refusev(act_want, "ACT", "w3b", m_.w3b);
        refusev(act_want, "ACT", "router", m_.router);
        refusev(act_want, "ACT", "logits_tiles", m_.logits_tiles);
        refusev(act_want, "ACT", "conv_in", m_.conv_in);
        refusev(act_want, "ACT", "conv_in_b", m_.conv_in_b);
        refusev(act_want, "ACT", "conv_in_c", m_.conv_in_c);
        refusev(act_want, "ACT", "conv_in_x", m_.conv_in_x);
        refusev(act_want, "ACT", "conv_out", m_.conv_out);
        refusev(act_want, "ACT", "u_enc_qkv", m_.u_enc_qkv);
        refusev(act_want, "ACT", "u_enc_wo", m_.u_enc_wo);
        refusev(act_want, "ACT", "u_enc_w1", m_.u_enc_w1);
        refusev(act_want, "ACT", "u_enc_w2", m_.u_enc_w2);
        refusev(act_want, "ACT", "u_cross_q", m_.u_cross_q);
        refusev(act_want, "ACT", "u_cross_k", m_.u_cross_k);
        refusev(act_want, "ACT", "u_cross_v", m_.u_cross_v);
        refusev(act_want, "ACT", "u_cross_o", m_.u_cross_o);
        refusev(act_want, "ACT", "head_gate", m_.head_gate);
        if (m_.is_encdec()) {
            refusev(act_want, "ACT", "w2", m_.w2);
            refusev(act_want, "ACT", "w2a", m_.w2a);
            refusev(act_want, "ACT", "w2b", m_.w2b);
        }
        for (const auto& layer : m_.moe)
            for (const auto& e : layer) {
                refuse(act_want, "ACT", "moe.w1", e.w1);
                refuse(act_want, "ACT", "moe.w3", e.w3);
                refuse(act_want, "ACT", "moe.w1a", e.w1a);
                refuse(act_want, "ACT", "moe.w1b", e.w1b);
                refuse(act_want, "ACT", "moe.w3a", e.w3a);
                refuse(act_want, "ACT", "moe.w3b", e.w3b);
            }
        gpu_.act_fmt_ = act_want;
        // FFN_HID: the w2 input.  `f32` exists because the q16 grid rails at
        // +-128 and a model whose hidden state exceeds it loses the tail of
        // every FFN output -- MNN-Pocket peaks at 1005 (probe_residuals.py),
        // 8x the rail, which is why it is the first container to ask for it.
        // A v5 block's FFN hidden is the ACT stream (swish(fc1) -> fc2), so
        // the axis does not reach it; say that once rather than accept a
        // value that changes nothing.
        if (const char* fh = sw_enum("FFN_HID")) {
            XFormat want = XFormat::I16_2;
            if (!strcmp(fh, "i8")) want = XFormat::I8_4;
            else if (!strcmp(fh, "f32")) want = XFormat::F32;
            else if (!strcmp(fh, "bf16")) want = XFormat::BF16;
            if (m_.is_encdec()) {
                cerr << "FFN_HID=" << fh << " has no effect on a v5 container: "
                        "its FFN hidden is the ACT stream\n";
            } else {
                refusev(want, "FFN_HID", "w2", m_.w2);
                refusev(want, "FFN_HID", "w2a", m_.w2a);
                refusev(want, "FFN_HID", "w2b", m_.w2b);
                for (const auto& layer : m_.moe)
                    for (const auto& e : layer) {
                        refuse(want, "FFN_HID", "moe.w2", e.w2);
                        refuse(want, "FFN_HID", "moe.w2a", e.w2a);
                        refuse(want, "FFN_HID", "moe.w2b", e.w2b);
                    }
                gpu_.ffn_fmt_ = want;
            }
        }
        // Residual stream packed two int16 per texel: halves the fetch count in
        // every rmsnorm pass (stats and norm both read the residual) and lets
        // matvec_add produce two rows per fragment.  Measured -11% decode on
        // the q8 model, perplexity unchanged.  RES_PACK=0 opts out.
        // A hybrid model's layer 0 is a conv layer with no wo, so wo[0] is an
        // empty Mat whose type defaults to INT8.  Testing it claimed the q8/q4
        // packed residual for an i16 container, whose add kernels then wrote
        // one q16 per texel into a target the rmsnorm read as pairs -- the
        // LFM2 i16 packs answered with 0.996 constants (2026-11-12).  Use the
        // first attention layer's matrix, like the fused-loop check above.
        bool wo_packs = false;
        for (const Mat& w : m_.wo)
            if (w.rows > 0) {
                // A t3 matrix writes the packed pair too (matvec_t3_add_pair),
                // so it takes the same two-values-a-texel residual the q8 and
                // q4 paths use: half the fetch count in every rmsnorm pass.
                wo_packs = w.type == WeightType::INT8 || w.type == WeightType::INT4 ||
                           w.type == WeightType::T3;
                break;
            }
        // The residual axis, one value: `i16` keeps the default decision
        // (two q16 a texel where the wo kernels can pack, which halves the
        // fetch count in every rmsnorm pass: -11% decode on the q8 model,
        // perplexity unchanged), `i16_1` the one-a-texel q16 stream (what
        // RES_PACK=0 used to force), `i24` and `f32` the wide ones.
        // A container that declares a 24-bit residual gets one value per
        // texel (I24_1); an explicit RES overrides that with any residual
        // format (`bf16` packs two values per texel via `res_pack_`, `f32` is
        // one bit-cast float per texel).
        const char* res = sw_enum("RES");
        // bf16: f32's exponent range at q16's two bytes a value -- the rung
        // between "q16 rails at +-128" and "f32 costs 21% more decode"
        // (docs/benchmarks.md, 2026-11-18).
        if (res && !strcmp(res, "bf16")) gpu_.res_fmt_ = XFormat::BF16;
        else if (res && !strcmp(res, "f32")) gpu_.res_fmt_ = XFormat::F32;
        else if (res && !strcmp(res, "i24")) gpu_.res_fmt_ = XFormat::I24_1;
        else if (res && !strcmp(res, "i16_1")) gpu_.res_fmt_ = XFormat::I16_1;
        else if (m_.res_q24) gpu_.res_fmt_ = XFormat::I24_1;
        else gpu_.res_fmt_ = wo_packs ? XFormat::I16_2 : XFormat::I16_1;
        gpu_.res_pack_ = x_per_texel(gpu_.res_fmt_) == 2;
        if (res && strcmp(res, "i16") && m_.res_q24 && strcmp(res, "i24"))
            cerr << "RES overrides the container's q24 residual\n";
        // A projection's output: the single-value matvec store (the pair
        // kernels keep their packed q16).  `f32` is exact and costs the
        // same to decode (probes/codec_probe: 6.08 ns against 6.08) but
        // needs ESSL 3.00 for the bit-cast; `i24` is the shipped default.
        const char* proj = sw_enum("PROJ");
        if (proj && !strcmp(proj, "f32")) gpu_.proj_fmt_ = XFormat::F32;
        else gpu_.proj_fmt_ = XFormat::I24_1;
        if (gpu_.proj_fmt_ == XFormat::F32 && !gpu_es3_ok()) {
            cerr << "PROJ=f32: the projection store is a bit-cast and needs an "
                    "ESSL 3.00 context; this driver reports less\n";
            exit(2);
        }
        // The v5 bias and LayerNorm rows are packed *in the formats chosen
        // above*, so they cannot be uploaded before this block runs.  They
        // were uploaded from App::upload_weights(), i.e. while res_fmt_ was
        // still its I16_1 default: every row went out one-value-a-texel
        // (alpha = 255) and the row passes read the odd half of an I16_2
        // row as that alpha byte -- a constant +255/256 on every odd
        // component, which is what the "odd components are wrong" hunt was
        // chasing for six commits.
        if (m_.is_encdec()) {
            // The v5 LayerNorm's statistics are f32 (a bit-cast), so every
            // norm pass is an ESSL 3.00 kernel.  The ES 3.0 context request
            // and the Mesa override the q4 path sets normally provide it;
            // say it here rather than let the first layer die in a shader
            // compile with a line number.
            if (!gpu_es3_ok()) {
                cerr << "encoder-decoder: the v5 LayerNorm statistics are f32 and "
                        "need an ESSL 3.00 context; this driver reports less "
                        "(on Mesa, Q4_SHIFT=0 turns off the version override)\n";
                exit(2);
            }
            // Every v5 add reads its base as a *residual* stream (the
            // previous LayerNorm's output, see matvec_add_rf), so the
            // activation format has to be one the residual codec covers.
            // ACT=i8 does not, and without this it dies in a link error
            // ("no function with name Y1Q") at the first layer.
            if (!x_can_residual(gpu_.act_fmt_)) {
                cerr << "encoder-decoder: ACT=" << x_format_name(gpu_.act_fmt_)
                     << " cannot be a residual stream, and a v5 block adds into "
                        "the previous LayerNorm's output\n";
                exit(2);
            }
            // The qkv bias rides in the qkv target's own layout, which is
            // the pair it packs into or -- unpaired -- the projection's.
            gpu_.upload_v5_rows(m_, (qkv_pair && ((m_.dim + 2 * m_.kv_dim) % 2 == 0))
                                        ? XFormat::I16_2 : gpu_.proj_fmt_);
        }
        gpu_.init_attention(m_.dim, m_.kv_dim, m_.heads, m_.kv_heads, m_.head_dim,
                            m_.seq, m_.rope_half, m_.qk_norm, m_.layers,
                            m_.q_norm, m_.k_norm, rope_cos_, rope_sin_, qkv_pair,
                            m_.hybrid, m_.hybrid ? &m_.layer_type : nullptr,
                            /*rope_none=*/m_.is_encdec(), qkv_triple,
                            /*haidass=*/m_.is_haidass());
        if (m_.is_haidass()) gpu_.init_haidass(m_);
        // What this run actually asked the kernels for.  One line, because every
        // investigation here starts with "which stream is this texture in".
        {
            const char* kvs = gpu_.kv_.codec == KvCodec::Bf16 ? "bf16"
                            : gpu_.kv_.codec == KvCodec::F32 ? "f32"
                            : gpu_.kv_.bits == 16 ? "q16"
                            : gpu_.kv_.bits == 8 ? "q8" : "i24";
            // The *effective* store, not the switch.  Echoing `sw_str("RMS_STORE")`
            // reported `rms i24` on the board for a container whose key 19 says
            // f32 -- a line whose whole purpose is "say which stream this run
            // asked for" answering with the axis's unset value.  The container
            // wins over the switch, so the answer comes from the format itself,
            // and the one case where the two inputs disagree says so.
            const char* rms = x_format_name(rms_store_format());
            // qkv3 is QKV_R3's effective answer: the container's read ANDed
            // with the plane's conditions, so a run that asked for the third
            // lane and did not get it says so here rather than in a profile.
            fprintf(stderr, "formats: act %s res %s ffn %s proj %s | kv %s width %d | "
                            "qkv_pair %d qkv3 %d | rms %s%s\n",
                    x_format_name(gpu_.act_fmt_), x_format_name(gpu_.res_fmt_),
                    x_format_name(gpu_.ffn_fmt_), x_format_name(gpu_.proj_fmt_), kvs,
                    gpu_.kv_.texels, (int)gpu_.att_qkv_pair_, (int)gpu_.att_qkv_triple_, rms,
                    rms_store_f32_from_container() ? " (container key 19)" : "");
        }
        // A v5 container has no model-wide norm: every layer carries its own
        // LayerNorm inside the bias rows, so init_persistent would memcpy from
        // three empty vectors (and did: SIGSEGV in memmove).
        if (!m_.is_encdec())
            gpu_.init_persistent(m_.dim, m_.layers, m_.rms_att, m_.rms_ffn, m_.rms_final);
        if (!m_.is_rwkv() && !m_.is_encdec())
            rebuild_exec_plan();
    }

void Session::rebuild_exec_plan() {
        if (m_.is_rwkv() || m_.is_encdec()) return;
        ExecCaps caps = exec_caps_from_env(gpu_.act_fmt_, gpu_.res_fmt_,
                                           gpu_.ffn_fmt_, gpu_.proj_fmt_);
        caps.lora_gate_up = lora_active_ && gpu_.lora_needs_ffn_serial();
        const PlanDiag diag = plan_diag_from_env();
        exec_plan_ = build_exec_plan(m_, caps, diag);
        if (!exec_plan_.valid) {
            cerr << "ExecPlan build failed: " << exec_plan_.error << "\n";
            abort();
        }
        if (exec_plan_.diag.plan_dump) cerr << exec_plan_.format_plan();
}

bool Session::set_adapter(const Adapter* a, std::string* err) {
        rwkv_adapter_ = nullptr;
        lora_adapter_ = nullptr;
        auto fail_unmounted = [&]() -> bool {
            gpu_.clear_lora_adapter();
            lora_adapter_ = nullptr;
            lora_active_ = false;
            if (!m_.is_rwkv() && !m_.is_encdec()) rebuild_exec_plan();
            return false;
        };
        bool want_lora = false;
        if (a) {
            if (a->is_rwkv_state()) {
                if (!m_.is_rwkv()) {
                    if (err) *err = "an rwkv_state adapter requires an RWKV-7 base model";
                    return fail_unmounted();
                }
                if (!a->matches(m_, err)) return fail_unmounted();
                rwkv_adapter_ = a;
            } else if (a->is_lora()) {
                if (m_.is_rwkv() || m_.is_encdec() || m_.is_moe() || m_.is_bicross() || m_.is_haidass()) {
                    if (err) *err = "LoRA runtime supports dense transformer bases only";
                    return fail_unmounted();
                }
                if (m_.ffn_chunked) {
                    if (err) *err = "LoRA runtime does not support chunked-FFN containers";
                    return fail_unmounted();
                }
                if (!a->matches(m_, err)) return fail_unmounted();
                for (const AdapterModule& mod : a->modules()) {
                    if (mod.target_id > 6) {
                        if (err) *err = "LoRA conv in/out projection is not implemented";
                        return fail_unmounted();
                    }
                }
                lora_adapter_ = a;
                want_lora = true;
            } else {
                if (err) *err = "unknown adapter_type " + std::to_string(a->type());
                return fail_unmounted();
            }
        }
        if (!want_lora || env_zero("ADAPTER_ENABLE")) {
            gpu_.clear_lora_adapter();
            lora_active_ = false;
        } else {
            if (!gpu_.set_lora_adapter(a, err)) return fail_unmounted();
            lora_active_ = true;
        }
        if (!m_.is_rwkv() && !m_.is_encdec()) {
            rebuild_exec_plan();
            if (lora_active_ && precompile_wanted())
                gpu_.precompile_lora(m_, prefill_2d_ok());
        }
        return true;
}

uint64_t Session::active_adapter_fnv64() const {
        if (env_zero("ADAPTER_ENABLE")) return 0;
        if (m_.is_rwkv() && rwkv_adapter_ && rwkv_adapter_->is_rwkv_state() &&
            rwkv_adapter_->matches(m_, nullptr))
                return rwkv_adapter_->content_fnv64();
        if (!m_.is_rwkv() && lora_adapter_ && lora_active_ &&
            lora_adapter_->is_lora() && lora_adapter_->matches(m_, nullptr))
                return lora_adapter_->content_fnv64();
        return 0;
}

// The block's whole history: one head_size x head_size recurrence per head per
// layer (f32, see session.h) and the two token-shift rows per layer.  Sized from
// the model, so the constructor and any future caller agree.
void Session::zero_rwkv_state(){
        if (!m_.is_rwkv()) return;
        const size_t hs = (size_t)m_.rwkv.head_size;
        const bool use_adapter = rwkv_adapter_ && !env_zero("ADAPTER_ENABLE") &&
                rwkv_adapter_->is_rwkv_state() && rwkv_adapter_->matches(m_, nullptr) &&
                rwkv_adapter_->tensors().size() >= 1;
        if (use_adapter) {
                const auto& w = rwkv_adapter_->tensors()[0];
                const size_t wkv_n = (size_t)m_.layers * m_.heads * hs * hs;
                if (w.data.size() == wkv_n) {
                        rwkv_state_.wkv = w.data;
                        rwkv_state_.shift_att.assign((size_t)m_.layers * m_.dim, 0.0f);
                        rwkv_state_.shift_ffn.assign((size_t)m_.layers * m_.dim, 0.0f);
                        if (rwkv_adapter_->has_shift() && rwkv_adapter_->tensors().size() >= 2) {
                                const auto& sh = rwkv_adapter_->tensors()[1];
                                const size_t D = (size_t)m_.dim;
                                if (sh.data.size() == (size_t)m_.layers * 2 * D) {
                                        for (int l = 0; l < m_.layers; ++l) {
                                                std::copy(sh.data.begin() + (size_t)l * 2 * D,
                                                          sh.data.begin() + (size_t)l * 2 * D + D,
                                                          rwkv_state_.shift_att.begin() + (size_t)l * D);
                                                std::copy(sh.data.begin() + (size_t)l * 2 * D + D,
                                                          sh.data.begin() + (size_t)l * 2 * D + 2 * D,
                                                          rwkv_state_.shift_ffn.begin() + (size_t)l * D);
                                        }
                                }
                        }
                        rwkv_state_.v_first.assign(m_.dim, 0.0f);
                        rwkv_state_.have_v_first = false;
                        rwkv_gpu_dirty_ = false;
                        rwkv_cpu_dirty_ = rwkv_gpu_;
                        rwkv_loaded_flavour_ = -1;
                        return;
                }
        }
        rwkv_state_.wkv.assign((size_t)m_.layers * m_.heads * hs * hs, 0.0f);
        rwkv_state_.shift_att.assign((size_t)m_.layers * m_.dim, 0.0f);
        rwkv_state_.shift_ffn.assign((size_t)m_.layers * m_.dim, 0.0f);
        rwkv_state_.v_first.assign(m_.dim, 0.0f);
        rwkv_state_.have_v_first = false;
        rwkv_gpu_dirty_ = false;
        rwkv_cpu_dirty_ = false;
        rwkv_loaded_flavour_ = -1;
        if (rwkv_gpu_) gpu_.clear_rwkv_state();
}

void Session::zero_conv_state(){
        if (m_.hybrid) gpu_.clear_conv_state();
        if (m_.has_canon()) gpu_.clear_canon_state();
        if (m_.has_ngram()) { ngram_prev1_ = -1; ngram_prev2_ = -1; }
}

vector<float> Session::ngram_delta(int token){
        vector<float> out((size_t)m_.dim, 0.0f);
        if (!m_.has_ngram()) return out;
        const int64_t V = m_.vocab;
        const uint32_t oov = m_.haidass.ngram_oov_row;
        uint32_t bi = oov, tri = oov;
        if (ngram_prev1_ >= 0 && m_.haidass.ngram_bi_n > 0) {
                const int64_t key = (int64_t)ngram_prev1_ * V + (int64_t)token;
                const int64_t* ks = m_.ngram_bi_keys_ptr();
                const int64_t* end = ks + m_.haidass.ngram_bi_n;
                const int64_t* it = std::lower_bound(ks, end, key);
                if (it != end && *it == key)
                        bi = m_.ngram_bi_rows_ptr()[it - ks];
        }
        if (ngram_prev2_ >= 0 && ngram_prev1_ >= 0 && m_.haidass.ngram_tri_n > 0) {
                const int64_t key = ((int64_t)ngram_prev2_ * V + (int64_t)ngram_prev1_) * V + (int64_t)token;
                const int64_t* ks = m_.ngram_tri_keys_ptr();
                const int64_t* end = ks + m_.haidass.ngram_tri_n;
                const int64_t* it = std::lower_bound(ks, end, key);
                if (it != end && *it == key)
                        tri = m_.ngram_tri_rows_ptr()[it - ks];
        }
        const uint32_t row = (tri != oov) ? tri : bi;
        const int rank = m_.haidass.ngram_rank;
        vector<float> vec((size_t)rank, 0.0f);
        const size_t base = (size_t)row * (size_t)rank;
        if (m_.haidass.ngram_table_dtype == 2) {
                const int8_t* tab = m_.ngram_q8_ptr();
                const float s = m_.ngram_scale_ptr()[row];
                for (int r = 0; r < rank; ++r) vec[(size_t)r] = (float)tab[base + r] * s;
        } else if (m_.haidass.ngram_table_dtype == 1) {
                const int16_t* tab = m_.ngram_i16_ptr();
                const float s = m_.ngram_scale_ptr()[row];
                for (int r = 0; r < rank; ++r) vec[(size_t)r] = (float)tab[base + r] * s;
        } else {
                const float* tab = m_.ngram_f32_ptr();
                for (int r = 0; r < rank; ++r) vec[(size_t)r] = tab[base + r];
        }
        const int dim = m_.dim;
        const float* proj = m_.ngram_proj.data();
        for (int d = 0; d < dim; ++d) {
                const float* pr = proj + (size_t)d * (size_t)rank;
                float acc = 0.0f;
                for (int r = 0; r < rank; ++r) acc += pr[r] * vec[(size_t)r];
                out[(size_t)d] = acc;
        }
        if (m_.haidass_eos_resets() && token == m_.id_eos) {
                ngram_prev2_ = -1;
                ngram_prev1_ = -1;
        } else {
                ngram_prev2_ = ngram_prev1_;
                ngram_prev1_ = token;
        }
        return out;
}


vector<float> Session::embedding(int token, bool exact_f32){
        vector<float> x(m_.dim);
        auto q = [&](float v) { return exact_f32 ? v : quantize_act_f(v); };
        if (m_.has_i16_emb) {
            float s = m_.emb_scale[token];
            const int16_t* e = m_.emb_i16_ptr();
            for (int i = 0; i < m_.dim; ++i)
                x[i] = q((float)e[(size_t)token * m_.dim + i] * s);
        } else if (m_.has_q4_emb) {
            // q4 group-32 asymmetric tied embedding: nibbles + i16 scale + i16 min.
            const int gsz = 32;
            const int groups = m_.emb_q4_groups;
            const float ps = m_.emb_q4_param_scale;
            const uint8_t* p = m_.emb_q4_ptr() + (size_t)token * (m_.dim / 2);
            const int16_t* sc = m_.emb_q4_scale_ptr() + (size_t)token * groups;
            const int16_t* mn = m_.emb_q4_min_ptr() + (size_t)token * groups;
            for (int i = 0; i < m_.dim; ++i) {
                const int g = i / gsz;
                const int qv = (i & 1) ? (p[i / 2] >> 4) : (p[i / 2] & 15);
                const float v = (float)qv * ((float)sc[g] * ps) + (float)mn[g] * ps;
                x[i] = q(v);
            }
        } else if (m_.has_q6_emb) {
            // q6 row: 4-bit low plane, 2-bit high plane, both row-major.
            const float s = m_.emb_scale[token];
            const uint8_t* lo = m_.emb_q6_lo_ptr() + (size_t)token * (m_.dim / 2);
            const uint8_t* hi = m_.emb_q6_hi_ptr() + (size_t)token * (m_.dim / 4);
            for (int i = 0; i < m_.dim; ++i) {
                const int lb = (i & 1) ? (lo[i / 2] >> 4) : (lo[i / 2] & 15);
                const int hb = (hi[i / 4] >> (2 * (i & 3))) & 3;
                int v = lb | (hb << 4);
                if (v >= 32) v -= 64;
                x[i] = q((float)v * s);
            }
        } else if (m_.has_q8_emb) {
            float s = m_.emb_scale[token];
            const int8_t* e = m_.emb_q8_ptr();
            for (int i = 0; i < m_.dim; ++i)
                x[i] = q((float)e[(size_t)token * m_.dim + i] * s);
        } else {
            for (int i = 0; i < m_.dim; ++i)
                x[i] = q(m_.emb_f32[(size_t)token * m_.dim + i]);
        }
        return x;
    }


vector<float> Session::step(int token, int pos, bool want_logits){
        StepProf sp(gpu_, pos);
        // RWKV-7 runs its own loop.  There is no attention block to fuse and no
        // KV row to write per position, so the position only matters to the
        // caller's context limit; the block's history is the per-head state.
        if (m_.is_rwkv()) return step_rwkv(token, want_logits);
        GLuint xf = forward_gpu_hidden(token, pos, want_logits);
        if (g_stop || !want_logits) return {};
        auto a = Clock::now();
        vector<float> out = gpu_.logits_from(m_.logits_tiles, xf);
        if (pass_dup("logits_draw")) gpu_.logits_pass_only(m_.logits_tiles, xf);
        if (pass_dup("logits")) { vector<float> dup = gpu_.logits_from(m_.logits_tiles, xf); (void)dup; }
        if (getenv("LAYER_PROFILE")) {
            gpu_.sync();
            cerr << "PROF logits " << elapsed_ms(a, Clock::now()) << "\n";
        }
        return out;
    }

bool Session::greedy_fast_ok() const {
        return !m_.is_rwkv() && !m_.is_encdec() && gpu_.logits_argmax_ok(m_.logits_tiles);
    }

int Session::step_greedy(int token, int pos){
        if (greedy_fast_ok()) {
            GLuint xf = forward_gpu_hidden(token, pos, true);
            if (g_stop) return -1;
            int t = gpu_.logits_argmax_from(m_.logits_tiles, xf);
            if (t >= 0) return t;
            // The reduction found no valid winner (cannot happen for a real
            // vocabulary): the logits are already drawn, so read them back
            // rather than drawing them twice.
            vector<float> lg = gpu_.read_logits_full(m_.logits_tiles);
            return argmax_token(lg);
        }
        vector<float> lg = step(token, pos, true);
        if (g_stop || lg.empty()) return -1;
        return argmax_token(lg);
    }

int Session::step_group_greedy(const vector<int>& toks, int pos0) {
        const int n = (int)toks.size();
        if (n < 2 || !prefill_2d_ok()) {
                for (int b = 0; b + 1 < n; ++b) {
                        if (g_stop) return -1;
                        step(toks[b], pos0 + b, false);
                }
                return g_stop ? -1 : step_greedy(toks[n - 1], pos0 + n - 1);
        }
        // A group that crosses a KV/VS slice boundary is split into
        // runs (p2d_runs), and the GPU-argmax shortcut reads the logits
        // of one batch's last row; a split group takes the readback path,
        // which iterates the runs and asks for the final row's logits.
        if (!greedy_fast_ok() || p2d_runs(pos0, n).size() > 1) {
                vector<float> lg = step_2d(toks, pos0, true);
                if (g_stop || lg.empty()) return -1;
                return argmax_token(lg);
        }
        GLuint xf = step_2d_final_xf(toks, pos0, true);
        if (g_stop || !xf) return -1;
        int t = gpu_.logits_argmax_from(m_.logits_tiles, xf);
        if (t >= 0) return t;
        vector<float> lg = gpu_.read_logits_full(m_.logits_tiles);
        return argmax_token(lg);
}

CandidateResult Session::step_candidates(int token, int pos, int topk, float temp, float top_p){
        if (m_.is_rwkv()) {
                vector<float> x = rwkv_gpu_ ? forward_gpu_rwkv(token) : forward_rwkv(token);
                if (g_stop) return {};
                return gpu_.logits_candidates(m_.logits_tiles, rwkv_head_input(x), topk, temp, top_p);
        }
        GLuint xf = forward_gpu_hidden(token, pos, true);
        if (g_stop) return {};
        return gpu_.logits_candidates_from(m_.logits_tiles, xf, topk, temp, top_p);
    }

// One texture row as floats.  The layout is the *GPU's* residual format: a
// container whose wo is q8/q4 packs two q16 per texel (I16_2), a q8/i16
// checkpoint uses one q16 per texel (I16_1), and a q24 container carries the
// 24-bit encode.  Reading with the wrong width silently returns a shifted row,
// which is how a probe can "prove" a bug that is not there.
vector<float> decode_act_row(const vector<uint8_t>& b, int texels, XFormat f){
        const int per = x_per_texel(f);
        vector<float> out((size_t)texels * per);
        for (size_t i = 0; i < out.size(); ++i) {
                const size_t o = (i / per) * 4;
                if (f == XFormat::I16_2) {
                        const size_t q = o + (i % per) * 2;
                        int u = (int)b[q] * 256 + (int)b[q + 1];
                        if (u >= 32768) u -= 65536;
                        out[i] = (float)u / ACT_SCALE;
                } else if (f == XFormat::I16_1) {
                        int u = (int)b[o] * 256 + (int)b[o + 1];
                        if (u >= 32768) u -= 65536;
                        out[i] = (float)u / ACT_SCALE;
                } else if (f == XFormat::I24_1) {
                        int v = (int)b[o + 1] * 65536 + (int)b[o + 2] * 256 + (int)b[o + 3] - 8388608;
                        out[i] = (float)v / ACT_SCALE;
                } else if (f == XFormat::F32) {
                        uint32_t u = ((uint32_t)b[o] << 24) | ((uint32_t)b[o + 1] << 16) |
                                     ((uint32_t)b[o + 2] << 8) | (uint32_t)b[o + 3];
                        float v = 0.0f;
                        memcpy(&v, &u, 4);
                        out[i] = v;
                } else if (f == XFormat::BF16) {
                        out[i] = x_unpack(&b[0], (int)i, f);
                } else {
                        out[i] = ((float)b[o + (i % 4)] - 128.0f) / 16.0f;
                }
        }
        return out;
}

// Decode one texture with an explicit format: the debugging counterpart of
// read_hidden(), which is only right for a residual-format stream.
// Needs a Target with an FBO, so it cannot read a bare texture: the LN weights
// are one, which is why the dump below registers a throwaway target first.
vector<float> dump_tex(GPU& g, GLuint tex, int dim, XFormat f) {
        Target t;
        t.tex = tex; t.w = x_texels(dim, f); t.h = 1;
        g.attach_dump_fbo(t);
        vector<uint8_t> b = g.read_bytes(t, t.w, 1);
        return decode_act_row(b, t.w, f);
}

vector<float> Session::read_hidden(const Target& t){
        vector<uint8_t> b = gpu_.read_bytes(const_cast<Target&>(t), t.w, 1);
        return decode_act_row(b, t.w, gpu_.res_fmt_);
}
