// Session members for the fused GPU layer loop (forward_gpu_hidden and BiCrossGate).

#include "core/session_internal.h"

// Scratch destination for the w2 replays (see the note at the call site); the
// contents are never read, so one target serves every layer and token.
static Target w2_replay_;

GLuint Session::run_bicross_gpu(const Mat& up, int l, GLuint x, bool fused, bool dump){
    //   a = act1(q1*x), c = act2(q2*x)   (two draws into one 2*dim target)
    //   g = gate(concat(a,c))            (an ordinary matvec)
    //   y = g * up(x)                    (w1 is up; the two-stream multiply)
    // One draw: the kernel reads both halves of q(x) and writes
    // concat(act1(q1*x), act2(q2*x)) into the 2*dim target.
    // q(x) must be *drawn* first: bicross_act reads its 2*dim output, not
    // the weight matrix.  Passing the Mat and letting the kernel fetch
    // `q.tex` read the weights themselves -- every value then saturated and
    // the gate input was a pattern of 0 and 127.
    gpu_.matvec_to(m_.bicross_q[l], x, gpu_.bic_q_);
    // BICROSS_DUMP=1 prints every stage of the block in the format each one
    // is actually stored in.  It is the only way to bisect this FFN: the
    // three kernels feed each other, and a wrong intermediate shows up as a
    // bad PPL three stages later.
    if (dump) gpu_.dump_target(gpu_.bic_q_, "bicq", 16, gpu_.proj_fmt_);
    gpu_.bicross_act(gpu_.bic_q_.tex, x, m_.dim,
                     (m_.bicross_acts & 0xFF) | (((m_.bicross_acts >> 8) & 0xFF) << 8),
                     0, gpu_.bic_ac_);
    if (dump) gpu_.dump_target(gpu_.bic_ac_, "bicac", 16);
    gpu_.matvec_to(m_.bicross_gate[l], gpu_.bic_ac_.tex, gpu_.bic_g_);
    if (dump) gpu_.dump_target(gpu_.bic_g_, "bicg", 16, gpu_.proj_fmt_);
    if (fused) {
        GLuint r = gpu_.ffn_mulgate(up, x, gpu_.bic_g_.tex, m_.hidden, gpu_.bic_m_);
        if (dump) gpu_.dump_target(gpu_.bic_m_, "bichid", 16);
        return r;
    }
    gpu_.matvec_to(up, x, gpu_.bic_up_);
    if (dump) gpu_.dump_target(gpu_.bic_up_, "bicup", 16, gpu_.proj_fmt_);
    GLuint r = gpu_.mul2(gpu_.bic_g_.tex, gpu_.proj_fmt_, gpu_.bic_up_.tex,
                        gpu_.proj_fmt_, m_.hidden, gpu_.bic_m_);
    if (dump) gpu_.dump_target(gpu_.bic_m_, "bichid", 16);
    return r;
}

GLuint Session::run_bicross_gpu_2d(const Mat& up, int l, GLuint x, int H, int n, bool fused){
    gpu_.matvec_to_2d(m_.bicross_q[l], x, H, n, gpu_.p2d_bic_q_);
    gpu_.bicross_act_2d(gpu_.p2d_bic_q_.tex, x, m_.dim,
                        (m_.bicross_acts & 0xFF) | (((m_.bicross_acts >> 8) & 0xFF) << 8),
                        H, n, gpu_.p2d_bic_ac_);
    gpu_.matvec_to_2d(m_.bicross_gate[l], gpu_.p2d_bic_ac_.tex, H, n, gpu_.p2d_bic_g_);
    if (fused)
        return gpu_.ffn_mulgate(up, x, gpu_.p2d_bic_g_.tex, m_.hidden, gpu_.p2d_bic_m_, H, n);
    gpu_.matvec_to_2d(up, x, H, n, gpu_.p2d_bic_up_);
    return gpu_.mul2_2d(gpu_.p2d_bic_g_.tex, gpu_.proj_fmt_, gpu_.p2d_bic_up_.tex,
                        gpu_.proj_fmt_, m_.hidden, H, n, gpu_.p2d_bic_m_);
}

bool Session::bicross_fuse_ok(const Mat& up) const {
    static const bool fuse = !env_zero("BICROSS_FUSE");
    const bool wt_ok = up.type == WeightType::INT8 ||
                       up.type == WeightType::INT4 ||
                       up.type == WeightType::INT16;
    const bool proj_ok = gpu_.proj_fmt_ == XFormat::I24_1 || gpu_.proj_fmt_ == XFormat::F32;
    return fuse && wt_ok && proj_ok &&
           gpu_.act_fmt_ == XFormat::I16_2 && gpu_.ffn_fmt_ == XFormat::I16_2;
}

GLuint Session::forward_gpu_hidden(int token, int pos, bool want_logits){
        const PlanDiag& d = exec_plan_.diag;
        const bool prof = d.layer_profile;
        auto pt = Clock::now();
        // The laps print the draw count as well as the time: on VC4 a pass costs
        // a fixed ~1 ms of draw overhead before its arithmetic, so "which phase"
        // and "how many draws" are the same question when the profile says
        // attention is 45% of a block whose FLOPs are tiny.
        long draws_at_last_mark = (long)gpu_.draws();
        // One counter region per stage.  A mark already synchronises, so its ms
        // is QPU work plus submit plus finish; the counters split that into the
        // part an optimisation can reach (fragment cycles, TMU stalls) and the
        // part it cannot (the per-draw overhead).  A stage whose GPU share is
        // near zero is not slow, it is expensive to launch.
        const bool counters = prof && gpu_.pc_available();
        auto mark = [&](const char* name, int l) {
            if (!prof) return;
            gpu_.sync();
            auto now = Clock::now();
            const long dc = (long)gpu_.draws();
            const double ms = elapsed_ms(pt, now);
            unsigned long long idle = 0, frag = 0, exec = 0, quads = 0;
            bool have = false;
            if (counters) have = gpu_.pc_stage_end(idle, frag, exec, quads);
            cerr << "PROF l=" << l << " " << name << " " << ms
                 << " draws=" << (dc - draws_at_last_mark);
            if (have) {
                // cycles / (qpus * MHz) = ms; the divisor is measured, not
                // assumed (12 QPU-equivalents at 300 MHz on this board).
                const double to_ms = 1.0 / (GPU::pc_qpus() * (double)GPU::pc_mhz() * 1000.0);
                const double gpu_ms = (double)frag * to_ms;
                cerr << " gpu=" << gpu_ms
                     << " (" << (ms > 0 ? (int)(100.0 * gpu_ms / ms) : 0) << "%)"
                     << " exec=" << ((double)exec * to_ms)
                     << " idle=" << ((double)idle * to_ms)
                     << " quads=" << quads;
            }
            cerr << "\n";
            // Arranged so a stage's region covers that stage only: begin here,
            // after the current pipeline is drained.
            if (counters) gpu_.pc_stage_begin();
            draws_at_last_mark = dc;
            pt = now;
        };
        if (counters) gpu_.pc_stage_begin();

        // DUP_PROFILE=1 brackets each replay with its own counter region so the
        // marginal pass cost splits into QPU work vs sync overhead.
        const bool dup_counters = d.dup_profile && gpu_.pc_available();
        auto replay = [&](const char* name, int layer, auto&& fn) {
            if (!d.dup_profile) { fn(); return; }
            const auto t0 = Clock::now();
            gpu_.sync();
            if (dup_counters) gpu_.pc_stage_begin();
            fn();
            gpu_.sync();
            const double ms = elapsed_ms(t0, Clock::now());
            unsigned long long idle = 0, frag = 0, exec = 0, quads = 0;
            const bool have = dup_counters && gpu_.pc_stage_end(idle, frag, exec, quads);
            if (have) {
                const double to_ms = 1.0 / (GPU::pc_qpus() * (double)GPU::pc_mhz() * 1000.0);
                const double gpu_ms = (double)frag * to_ms;
                cerr << "DUP l=" << layer << " " << name << " wall=" << ms
                     << " gpu=" << gpu_ms
                     << " (" << (ms > 0 ? (int)(100.0 * gpu_ms / ms) : 0) << "%)"
                     << " exec=" << ((double)exec * to_ms)
                     << " idle=" << ((double)idle * to_ms)
                     << " quads=" << quads << "\n";
            } else {
                cerr << "DUP l=" << layer << " " << name << " wall=" << ms << "\n";
            }
        };

        auto slot_target = [&](Slot s) -> Target& {
            switch (s) {
                case Slot::HiddenA: return gpu_.hidden_a_;
                case Slot::HiddenB: return gpu_.hidden_b_;
                case Slot::Xb: return gpu_.xb_;
                case Slot::Xbf: return gpu_.xbf_;
                case Slot::AttOut: return gpu_.att_out_;
                case Slot::FfnH: return gpu_.ffn_h_;
                case Slot::FfnHa: return gpu_.ffn_h_a_;
                case Slot::FfnHb: return gpu_.ffn_h_b_;
                case Slot::FfnHm: return gpu_.ffn_hm_;
                case Slot::BicM: return gpu_.bic_m_;
                case Slot::Xf: return gpu_.xf_;
                case Slot::HiddenIn:
                case Slot::None:
                    break;
            }
            cerr << "ExecPlan: slot has no Target " << slot_name(s) << "\n";
            abort();
        };
        auto slot_tex = [&](Slot s) -> GLuint {
            if (s == Slot::HiddenIn) return gpu_.hidden_in_;
            return slot_target(s).tex;
        };

        const bool t3_h2 = [&]() {
            if (env_zero("T3_H2") || env_zero("T3_FUSE")) return false;
            if (d.stage_dump || d.hidden_dump || d.ffn_dump || gpu_.lora_active_) return false;
            if (!gpu_.res_pack_ || gpu_.act_fmt_ != XFormat::I16_2 ||
                gpu_.res_fmt_ != XFormat::I16_2 || gpu_.ffn_fmt_ != XFormat::I16_2) return false;
            if (!m_.ffn_chunked || (m_.dim % 4) != 0 || (m_.ffn_chunk % 4) != 0 ||
                ((m_.ffn_width() - m_.ffn_chunk) % 4) != 0 || m_.is_moe() || m_.is_bicross()) return false;
            for (const ExecOp& op : exec_plan_.ops) {
                if (op.kind == ExecOpKind::FfnSplitChunked && op.ffn_path != FfnPath::ChunkedT3Pair)
                    return false;
            }
            if (m_.wo.size() != (size_t)m_.layers || m_.w2a.size() != (size_t)m_.layers ||
                m_.w2b.size() != (size_t)m_.layers || m_.w1a.size() != (size_t)m_.layers ||
                m_.w3a.size() != (size_t)m_.layers || m_.w1b.size() != (size_t)m_.layers ||
                m_.w3b.size() != (size_t)m_.layers) return false;
            for (int l = 0; l < m_.layers; ++l) {
                if (m_.wo[l].type != WeightType::T3 || m_.w2a[l].type != WeightType::T3 ||
                    m_.w2b[l].type != WeightType::T3 || m_.w1a[l].t3_tiles() != 1 ||
                    m_.w3a[l].t3_tiles() != 1 || m_.w1b[l].t3_tiles() != 1 ||
                    m_.w3b[l].t3_tiles() != 1) return false;
            }
            return true;
        }();
        const bool dense_h2 = [&]() {
            if (t3_h2 || env_zero("RES_H2")) return false;
            if (!want_logits || d.stage_dump || d.hidden_dump || d.ffn_dump || gpu_.lora_active_)
                return false;
            if (gpu_.res_pack_ || gpu_.act_fmt_ != XFormat::I16_2 ||
                gpu_.res_fmt_ != XFormat::I24_1 || gpu_.ffn_fmt_ != XFormat::I16_2)
                return false;
            if ((m_.dim % 2) != 0 || m_.is_moe() || m_.is_bicross()) return false;
            for (const ExecOp& op : exec_plan_.ops) {
                switch (op.kind) {
                    case ExecOpKind::RmsNorm:
                    case ExecOpKind::NgramAdd:
                    case ExecOpKind::Attention:
                        break;
                    case ExecOpKind::MatvecAdd: {
                        const Mat* mat = nullptr;
                        if (op.mat_role == MatRole::Wo) {
                            mat = &m_.wo[op.layer];
                        } else {
                            const FfnMats f = ffn_mats(m_, op.layer, -1);
                            mat = (op.mat_role == MatRole::W2a) ? f.w2a
                                : (op.mat_role == MatRole::W2b) ? f.w2b : f.w2;
                        }
                        if (!mat) return false;
                        if (!(mat->type == WeightType::INT8 ||
                              (mat->type == WeightType::INT4 && mat->fmt4)))
                            return false;
                        break;
                    }
                    case ExecOpKind::FfnDense: {
                        if (op.ffn_path != FfnPath::SplitFusedGateInt4 &&
                            op.ffn_path != FfnPath::SplitFusedGateInt8)
                            return false;
                        if ((op.width % 4) != 0) return false;
                        const FfnMats f = ffn_mats(m_, op.layer, -1);
                        if (!f.w1 || !f.w3) return false;
                        if (op.ffn_path == FfnPath::SplitFusedGateInt4 && (!f.w1->fmt4 || !f.w3->fmt4))
                            return false;
                        break;
                    }
                    case ExecOpKind::FfnSplitChunked: {
                        if (op.ffn_path != FfnPath::ChunkedFusedGateInt4 &&
                            op.ffn_path != FfnPath::ChunkedFusedGateInt8)
                            return false;
                        if ((op.n1 % 4) != 0 || (op.n2 % 4) != 0) return false;
                        const FfnMats f = ffn_mats(m_, op.layer, -1);
                        if (!f.w1a || !f.w3a || !f.w1b || !f.w3b) return false;
                        if (op.ffn_path == FfnPath::ChunkedFusedGateInt4 &&
                            (!f.w1a->fmt4 || !f.w3a->fmt4 || !f.w1b->fmt4 || !f.w3b->fmt4))
                            return false;
                        break;
                    }
                    case ExecOpKind::ConvSkipCopy:
                    case ExecOpKind::ConvBlock:
                    case ExecOpKind::PickExpert:
                    case ExecOpKind::FfnMergedSwiglu:
                    case ExecOpKind::MatvecAddMerged:
                    case ExecOpKind::BicrossFfn:
                        return false;
                }
            }
            return true;
        }();
        const bool use_h2 = t3_h2 || dense_h2;
        gpu_.res_h2_ = use_h2;
        struct ResetH2 { GPU& g; ~ResetH2() { g.res_h2_ = false; } } reset_h2{gpu_};

        if (pos == 0 && (m_.has_canon() || m_.has_ngram())) zero_conv_state();
        vector<float> emb = embedding(token);
        GLuint h = gpu_.upload_hidden(emb);
        if (d.dup_embed) replay("embed", -1, [&]{ emb = embedding(token); h = gpu_.upload_hidden(emb); });
        mark("embed", -1);

        Slot active_h = Slot::HiddenIn;
        int cur_layer = -1;
        int expert = -1;

        for (const ExecOp& op : exec_plan_.ops) {
            if (op.layer != cur_layer) {
                cur_layer = op.layer;
                expert = -1;
                if (g_stop) return slot_tex(active_h);
            }
            switch (op.kind) {
                case ExecOpKind::RmsNorm: {
                    const GLuint rms_tex = (op.rms_kind == RmsKind::Att)
                        ? gpu_.rms_att_tex_[op.layer]
                        : (op.rms_kind == RmsKind::Ffn)
                            ? gpu_.rms_ffn_tex_[op.layer]
                            : gpu_.rms_final_tex_;
                    Target& dst = slot_target(op.dst_slot);
                    const GLuint in_tex = slot_tex(op.in_slot);
                    gpu_.rmsnorm(in_tex, rms_tex, dst);
                    if (op.rms_kind == RmsKind::Att) {
                        if (d.dup_rms_att) replay("rms_att", op.layer, [&]{ gpu_.rmsnorm(in_tex, rms_tex, dst); });
                        if (op.mark_after) mark("rms_att", op.layer);
                        if (d.stage_dump) {
                            vector<uint8_t> db = gpu_.read_bytes(dst, dst.w, 1);
                            gpu_.dump_cpu_row(decode_act_row(db, dst.w, gpu_.act_fmt_), gpu_.act_fmt_, "xb", 4096);
                        }
                    } else {
                        if (d.stage_dump) {
                            vector<uint8_t> db = gpu_.read_bytes(dst, dst.w, 1);
                            gpu_.dump_cpu_row(decode_act_row(db, dst.w, gpu_.act_fmt_), gpu_.act_fmt_, "xbf", 4096);
                        }
                        if (d.dup_rms_ffn) replay("rms_ffn", op.layer, [&]{ gpu_.rmsnorm(in_tex, rms_tex, dst); });
                        if (op.mark_after) mark("rms_ffn", op.layer);
                    }
                    break;
                }
                case ExecOpKind::ConvSkipCopy: {
                    gpu_.conv_copy(slot_tex(op.in_slot), slot_target(op.dst_slot));
                    active_h = op.dst_slot;
                    break;
                }
                case ExecOpKind::ConvBlock: {
                    Target& dst = slot_target(op.dst_slot);
                    // Under LAYER_PROFILE the block's own draws each close a
                    // stage, so the outer `conv` mark would double count them.
                    std::function<void(const char*)> sub;
                    if (prof) sub = [&](const char* name) { mark(name, op.layer); };
                    gpu_.conv_block(m_.conv_in_b[op.layer], m_.conv_in_c[op.layer],
                                    m_.conv_in_x[op.layer], m_.conv_out[op.layer],
                                    slot_tex(op.in_slot), slot_tex(op.res_slot),
                                    op.layer, dst, prof ? &sub : nullptr);
                    active_h = op.dst_slot;
                    if (d.stage_dump)
                        gpu_.dump_cpu_row(read_hidden(dst), gpu_.act_fmt_, "x1", 4096);
                    if (op.mark_after && !prof) mark("conv", op.layer);
                    break;
                }
                case ExecOpKind::NgramAdd: {
                    gpu_.res_add_vec(slot_tex(op.in_slot), ngram_delta(token), slot_target(op.dst_slot));
                    active_h = op.dst_slot;
                    if (op.mark_after) mark("ngram", op.layer);
                    break;
                }
                case ExecOpKind::Attention: {
                    gpu_.attention_block(m_.qkv[op.layer], slot_tex(op.in_slot), op.layer, pos,
                                         0, true, (m_.has_head_gate() && !m_.head_gate_fused) ? &m_.head_gate[op.layer] : nullptr);
                    if (d.stage_dump) {
                        Target& att_out = slot_target(op.dst_slot);
                        vector<uint8_t> db = gpu_.read_bytes(att_out, att_out.w, 1);
                        gpu_.dump_cpu_row(decode_act_row(db, att_out.w, gpu_.act_fmt_), gpu_.act_fmt_, "att", 4096);
                    }
                    if (op.mark_after) mark("attn", op.layer);
                    break;
                }
                case ExecOpKind::MatvecAdd: {
                    const Mat* mat = nullptr;
                    if (op.mat_role == MatRole::Wo) {
                        mat = &m_.wo[op.layer];
                    } else {
                        const FfnMats f = ffn_mats(m_, op.layer, op.uses_expert ? expert : -1);
                        mat = (op.mat_role == MatRole::W2a) ? f.w2a
                            : (op.mat_role == MatRole::W2b) ? f.w2b : f.w2;
                    }
                    const GLuint in_tex = slot_tex(op.in_slot);
                    GLuint res_tex = slot_tex(op.res_slot);
                    if (op.mat_role == MatRole::Wo && gpu_.lora_has(op.layer, 3)) {
                        gpu_.lora_add_residual(op.layer, 3, in_tex, res_tex, op.in_fmt);
                        res_tex = gpu_.lora_res_target().tex;
                    } else if (op.mat_role == MatRole::W2 && gpu_.lora_has(op.layer, 6)) {
                        gpu_.lora_add_residual(op.layer, 6, in_tex, res_tex, op.in_fmt);
                        res_tex = gpu_.lora_res_target().tex;
                    }
                    Target& dst = slot_target(op.dst_slot);
                    const bool x_h2 = use_h2 && op.mat_role != MatRole::Wo;
                    gpu_.matvec_add(*mat, in_tex, res_tex, dst, op.in_fmt, x_h2);
                    active_h = op.dst_slot;
                    if (op.mat_role == MatRole::Wo) {
                        if (d.dup_wo)
                            replay("wo", op.layer, [&]{ gpu_.matvec_add(*mat, in_tex, res_tex, dst, op.in_fmt); });
                        if (d.stage_dump)
                            gpu_.dump_cpu_row(read_hidden(dst), gpu_.act_fmt_, "x1", 4096);
                        if (op.mark_after) mark("wo", op.layer);
                    } else {
                        if (d.dup_w2) {
                            const char* label = (op.mat_role == MatRole::W2a) ? "w2a"
                                              : (op.mat_role == MatRole::W2b) ? "w2b" : "w2";
                            replay(label, op.layer, [&]{ gpu_.matvec_add(*mat, in_tex, res_tex, w2_replay_, op.in_fmt, x_h2); });
                        }
                        if (op.mark_after) mark("w2", op.layer);
                        if (op.dump_hidden_after && d.hidden_dump)
                            gpu_.dump_cpu_row(read_hidden(dst), gpu_.act_fmt_, "hidA", 4096);
                    }
                    break;
                }
                case ExecOpKind::PickExpert: {
                    if (op.fixed_expert >= 0) {
                        expert = op.fixed_expert;
                    } else {
                        vector<float> gate = gpu_.matvec_from(m_.router[op.layer], slot_tex(op.in_slot));
                        expert = pick_expert(gate);
                        if (d.moe_dump)
                            cerr << "MOE l=" << op.layer << " route=" << expert << " gate="
                                 << gate[0] << "," << gate[1] << "," << gate[2] << "," << gate[3] << "\n";
                    }
                    break;
                }
                case ExecOpKind::FfnMergedSwiglu: {
                    const FfnMats f = ffn_mats(m_, op.layer, op.uses_expert ? expert : -1);
                    gpu_.ffn_merged_swiglu(*f.w1a, *f.w3a, *f.w1b, *f.w3b,
                                           slot_tex(op.in_slot), op.n1, op.n2, op.hs);
                    if (d.ffn_dump && op.layer == 0) {
                        gpu_.sync();
                        gpu_.dump_target(gpu_.ffn_hm_, "hm", 8);
                    }
                    if (op.mark_after) mark("ffn", op.layer);
                    break;
                }
                case ExecOpKind::MatvecAddMerged: {
                    const FfnMats f = ffn_mats(m_, op.layer, op.uses_expert ? expert : -1);
                    Target& dst = slot_target(op.dst_slot);
                    gpu_.matvec_add_merged(*f.w2a, *f.w2b, slot_tex(op.in_slot),
                                           slot_tex(op.res_slot), dst, op.in_fmt);
                    active_h = op.dst_slot;
                    if (op.mark_after) mark("w2", op.layer);
                    if (op.dump_hidden_after && d.hidden_dump)
                        gpu_.dump_cpu_row(read_hidden(dst), gpu_.act_fmt_, "hidA", 4096);
                    break;
                }
                case ExecOpKind::FfnSplitChunked: {
                    const FfnMats f = ffn_mats(m_, op.layer, op.uses_expert ? expert : -1);
                    const GLuint in_tex = slot_tex(op.in_slot);
                    GLuint ha = 0, hb = 0;
                    auto run_chunked = [&]() {
                        switch (op.ffn_path) {
                            case FfnPath::ChunkedT3Pair:
                                gpu_.ffn_chunked_t3(*f.w1a, *f.w3a, *f.w1b, *f.w3b, in_tex, op.n1, op.n2, ha, hb, op.hs);
                                break;
                            case FfnPath::ChunkedFusedGateInt8:
                                gpu_.ffn_chunked_fused_i8(*f.w1a, *f.w3a, *f.w1b, *f.w3b, in_tex, op.n1, op.n2, ha, hb, op.hs);
                                break;
                            case FfnPath::ChunkedFusedGateInt4:
                                gpu_.ffn_chunked_fused_i4(*f.w1a, *f.w3a, *f.w1b, *f.w3b, in_tex, op.n1, op.n2, ha, hb, op.hs);
                                break;
                            case FfnPath::ChunkedPair:
                                gpu_.ffn_chunked_pair(*f.w1a, *f.w3a, *f.w1b, *f.w3b, in_tex, op.n1, op.n2, ha, hb, op.hs);
                                break;
                            case FfnPath::ChunkedSerial:
                                gpu_.ffn_chunked_serial(*f.w1a, *f.w3a, *f.w1b, *f.w3b, in_tex, op.n1, op.n2, ha, hb, op.hs);
                                break;
                            case FfnPath::None:
                            case FfnPath::Merged:
                            case FfnPath::BicrossFused:
                            case FfnPath::BicrossSplit:
                            case FfnPath::SplitFusedGateInt8:
                            case FfnPath::SplitFusedGateInt4:
                            case FfnPath::SplitPair:
                            case FfnPath::SplitSerial:
                            case FfnPath::FusedW13Pair:
                            case FfnPath::FusedW13Serial:
                                fprintf(stderr, "FfnChunked: unexpected ffn_path %d\n", (int)op.ffn_path);
                                abort();
                        }
                    };
                    run_chunked();
                    if (d.dup_ffn) replay("ffn", op.layer, run_chunked);
                    if (d.ffn_dump && op.layer == 0) {
                        gpu_.sync();
                        gpu_.dump_target(gpu_.ffn_h_a_, "ha", 8);
                        gpu_.dump_target(gpu_.ffn_h_b_, "hb", 8);
                    }
                    if (op.mark_after) mark("ffn", op.layer);
                    break;
                }
                case ExecOpKind::BicrossFfn: {
                    const FfnMats f = ffn_mats(m_, op.layer, -1);
                    run_bicross_gpu(*f.w1, op.layer, slot_tex(op.in_slot),
                                    op.ffn_path == FfnPath::BicrossFused, d.bicross_dump);
                    if (op.mark_after) mark("ffn", op.layer);
                    break;
                }
                case ExecOpKind::FfnDense: {
                    const FfnMats f = ffn_mats(m_, op.layer, op.uses_expert ? expert : -1);
                    const GLuint in_tex = slot_tex(op.in_slot);
                    switch (op.ffn_path) {
                        case FfnPath::SplitFusedGateInt8:
                            gpu_.ffn_pair_swiglu_chunk(*f.w1, *f.w3, in_tex, op.width, gpu_.ffn_h_a_, op.hs);
                            break;
                        case FfnPath::SplitFusedGateInt4:
                            gpu_.ffn_pair_i4_swiglu_chunk(*f.w1, *f.w3, in_tex, op.width, gpu_.ffn_h_a_, op.hs);
                            break;
                        case FfnPath::SplitPair:
                            gpu_.ffn_split_pair(*f.w1, *f.w3, in_tex, op.width, op.hs);
                            break;
                        case FfnPath::SplitSerial:
                            if (gpu_.lora_has(op.layer, 4) || gpu_.lora_has(op.layer, 5))
                                gpu_.lora_ffn_split_serial(*f.w1, *f.w3, in_tex, op.layer,
                                                           op.width, op.hs);
                            else
                                gpu_.ffn_split_serial(*f.w1, *f.w3, in_tex, op.width, op.hs);
                            break;
                        case FfnPath::FusedW13Pair:
                            gpu_.ffn_fused_pair(*f.w13, in_tex, op.width, op.hs);
                            break;
                        case FfnPath::FusedW13Serial:
                            gpu_.ffn_fused_serial(*f.w13, in_tex, op.width, op.hs);
                            break;
                        case FfnPath::None:
                        case FfnPath::Merged:
                        case FfnPath::ChunkedT3Pair:
                        case FfnPath::ChunkedFusedGateInt8:
                        case FfnPath::ChunkedFusedGateInt4:
                        case FfnPath::ChunkedPair:
                        case FfnPath::ChunkedSerial:
                        case FfnPath::BicrossFused:
                        case FfnPath::BicrossSplit:
                            fprintf(stderr, "FfnDense: unexpected ffn_path %d\n", (int)op.ffn_path);
                            abort();
                    }
                    if (op.mark_after) mark("ffn", op.layer);
                    break;
                }
            }
        }

        h = slot_tex(exec_plan_.final_hidden);
        if (!want_logits) return h;
        GLuint xf = gpu_.rmsnorm(h, gpu_.rms_final_tex_, gpu_.xf_);
        if (d.dup_rms_final) replay("rms_final", -1, [&]{ xf = gpu_.rmsnorm(h, gpu_.rms_final_tex_, gpu_.xf_); });
        mark("rms_final", -1);
        return xf;
    }
