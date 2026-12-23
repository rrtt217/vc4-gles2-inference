#include "core/exec_plan.h"

#include <cstdlib>
#include <sstream>

namespace {

struct LayerFfnView {
    const Mat* w1 = nullptr;
    const Mat* w3 = nullptr;
    const Mat* w2 = nullptr;
    const Mat* w13 = nullptr;
    const Mat* w1a = nullptr;
    const Mat* w3a = nullptr;
    const Mat* w2a = nullptr;
    const Mat* w1b = nullptr;
    const Mat* w3b = nullptr;
    const Mat* w2b = nullptr;
};

bool csv_has(const char* env, const char* name) {
    if (!env || !*env) return false;
    const std::string s(env), want(name);
    size_t p = 0;
    while (p <= s.size()) {
        const size_t q = s.find(',', p);
        const std::string tok = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
        if (tok == want || tok == "all") return true;
        if (q == std::string::npos) break;
        p = q + 1;
    }
    return false;
}

bool is_hidden_slot(Slot s) {
    return s == Slot::HiddenIn || s == Slot::HiddenA || s == Slot::HiddenB;
}

// Residual writes strictly alternate between HiddenA and HiddenB so no draw
// ever reads and writes the same texture (HiddenIn -> HiddenB -> HiddenA -> ...).
Slot next_hidden(Slot cur) {
    return (cur == Slot::HiddenB) ? Slot::HiddenA : Slot::HiddenB;
}

bool fail_plan(ExecPlan& plan, const std::string& msg) {
    plan.valid = false;
    plan.error = msg;
    return false;
}

bool collect_layer_ffns(const Model& m, int l, const ExecCaps& caps,
                        std::vector<LayerFfnView>& out, std::string& err) {
    out.clear();
    if (m.is_moe()) {
        if (m.experts <= 0) {
            err = "MoE model has experts <= 0";
            return false;
        }
        if ((size_t)l >= m.moe.size() || m.moe[l].size() != (size_t)m.experts) {
            err = "MoE expert table size mismatch at layer " + std::to_string(l);
            return false;
        }
        if (!caps.moe_fixed_set && (size_t)l >= m.router.size()) {
            err = "MoE router table missing layer " + std::to_string(l);
            return false;
        }
        if (caps.moe_fixed_set) {
            if (caps.moe_fixed_id < 0 || caps.moe_fixed_id >= m.experts) {
                err = "MOE_FIXED out of range at layer " + std::to_string(l);
                return false;
            }
            const Model::MoeExpert& e = m.moe[l][caps.moe_fixed_id];
            LayerFfnView v;
            v.w1 = &e.w1; v.w3 = &e.w3; v.w2 = &e.w2;
            v.w1a = &e.w1a; v.w3a = &e.w3a; v.w2a = &e.w2a;
            v.w1b = &e.w1b; v.w3b = &e.w3b; v.w2b = &e.w2b;
            out.push_back(v);
        } else {
            out.reserve((size_t)m.experts);
            for (int e_idx = 0; e_idx < m.experts; ++e_idx) {
                const Model::MoeExpert& e = m.moe[l][e_idx];
                LayerFfnView v;
                v.w1 = &e.w1; v.w3 = &e.w3; v.w2 = &e.w2;
                v.w1a = &e.w1a; v.w3a = &e.w3a; v.w2a = &e.w2a;
                v.w1b = &e.w1b; v.w3b = &e.w3b; v.w2b = &e.w2b;
                out.push_back(v);
            }
        }
        return true;
    }

    LayerFfnView v;
    if ((size_t)l < m.w1.size()) v.w1 = &m.w1[l];
    if ((size_t)l < m.w3.size()) v.w3 = &m.w3[l];
    if ((size_t)l < m.w2.size()) v.w2 = &m.w2[l];
    if ((size_t)l < m.w13.size()) v.w13 = &m.w13[l];
    if ((size_t)l < m.w1a.size()) v.w1a = &m.w1a[l];
    if ((size_t)l < m.w3a.size()) v.w3a = &m.w3a[l];
    if ((size_t)l < m.w2a.size()) v.w2a = &m.w2a[l];
    if ((size_t)l < m.w1b.size()) v.w1b = &m.w1b[l];
    if ((size_t)l < m.w3b.size()) v.w3b = &m.w3b[l];
    if ((size_t)l < m.w2b.size()) v.w2b = &m.w2b[l];
    out.push_back(v);
    return true;
}

template <typename Pred>
bool all_views(const std::vector<LayerFfnView>& views, Pred pred) {
    for (const LayerFfnView& v : views) {
        if (!pred(v)) return false;
    }
    return !views.empty();
}

FfnPath choose_chunked_path(const std::vector<LayerFfnView>& views,
                            const ExecCaps& caps, int n1, int n2) {
    const bool even_chunks = ((n1 & 1) == 0) && ((n2 & 1) == 0);
    const bool i16_all = caps.ffn_fmt == XFormat::I16_2 &&
                         caps.act_fmt == XFormat::I16_2 &&
                         caps.res_fmt == XFormat::I16_2;
    if (caps.ffn_merge && i16_all && even_chunks &&
        all_views(views, [](const LayerFfnView& v) {
            const bool gate_wr = v.w1a->has_row_scale();
            const bool add_wr = v.w2a->has_row_scale();
            return v.w1a->type == WeightType::INT8 && v.w3a->type == WeightType::INT8 &&
                   v.w1b->type == WeightType::INT8 && v.w3b->type == WeightType::INT8 &&
                   v.w2a->type == WeightType::INT8 && v.w2b->type == WeightType::INT8 &&
                   v.w3a->has_row_scale() == gate_wr && v.w1b->has_row_scale() == gate_wr &&
                   v.w3b->has_row_scale() == gate_wr && v.w2b->has_row_scale() == add_wr;
        }) &&
        all_views(views, [&](const LayerFfnView& v) {
            return v.w1a->has_row_scale() == views[0].w1a->has_row_scale() &&
                   v.w2a->has_row_scale() == views[0].w2a->has_row_scale();
        })) {
        return FfnPath::Merged;
    }

    if (caps.ffn_fmt == XFormat::I16_2 &&
        all_views(views, [](const LayerFfnView& v) {
            return v.w1a->type == WeightType::T3 && v.w3a->type == WeightType::T3 &&
                   v.w1b->type == WeightType::T3 && v.w3b->type == WeightType::T3;
        })) {
        return FfnPath::ChunkedT3Pair;
    }

    if (caps.ffn_pair && caps.ffn_fmt == XFormat::I16_2 &&
        all_views(views, [](const LayerFfnView& v) {
            return v.w1a->type == v.w3a->type && v.w1b->type == v.w3b->type &&
                   v.w1a->type == v.w1b->type &&
                   wf_can(v.w1a->type, WStage::FfnPair);
        })) {
        if (caps.ffn_fuse && even_chunks &&
            all_views(views, [](const LayerFfnView& v) {
                return wf_can(v.w1a->type, WStage::FfnFusedGate) &&
                       (v.w1a->type == WeightType::INT8 || v.w1a->type == WeightType::INT4);
            })) {
            const WeightType wt = views[0].w1a->type;
            const bool uniform_type = all_views(views, [wt](const LayerFfnView& v) {
                return v.w1a->type == wt;
            });
            if (uniform_type) {
                return (wt == WeightType::INT4)
                    ? FfnPath::ChunkedFusedGateInt4
                    : FfnPath::ChunkedFusedGateInt8;
            }
        }
        return FfnPath::ChunkedPair;
    }

    return FfnPath::ChunkedSerial;
}

FfnPath choose_split_path(const std::vector<LayerFfnView>& views,
                          const ExecCaps& caps, int width) {
    // A LoRA adapter's gate/up correction is added before SwiGLU; the paired
    // and fused FFN kernels hide those two projections inside one draw, so a
    // LoRA-gated layer uses the serial path whose pre-activation rows are
    // visible to lora_ffn_split_serial.
    if (caps.lora_gate_up) return FfnPath::SplitSerial;
    const bool pair_ok = caps.ffn_pair && caps.ffn_fmt == XFormat::I16_2 &&
                         all_views(views, [](const LayerFfnView& v) {
                             return v.w1->type == v.w3->type &&
                                    wf_can(v.w1->type, WStage::FfnPair);
                         });
    if (!pair_ok) return FfnPath::SplitSerial;
    if (caps.ffn_fuse && ((width & 1) == 0) &&
        all_views(views, [](const LayerFfnView& v) {
            return wf_can(v.w1->type, WStage::FfnFusedGate) &&
                   (v.w1->type == WeightType::INT8 || v.w1->type == WeightType::INT4);
        })) {
        const WeightType wt = views[0].w1->type;
        const bool uniform_type = all_views(views, [wt](const LayerFfnView& v) {
            return v.w1->type == wt;
        });
        if (uniform_type) {
            return (wt == WeightType::INT4)
                ? FfnPath::SplitFusedGateInt4
                : FfnPath::SplitFusedGateInt8;
        }
    }
    return FfnPath::SplitPair;
}

}  // namespace

const char* slot_name(Slot s) {
    switch (s) {
        case Slot::None: return "-";
        case Slot::HiddenIn: return "hidden_in";
        case Slot::HiddenA: return "hidden_a";
        case Slot::HiddenB: return "hidden_b";
        case Slot::Xb: return "xb";
        case Slot::Xbf: return "xbf";
        case Slot::AttOut: return "att_out";
        case Slot::FfnH: return "ffn_h";
        case Slot::FfnHa: return "ffn_ha";
        case Slot::FfnHb: return "ffn_hb";
        case Slot::FfnHm: return "ffn_hm";
        case Slot::BicM: return "bic_m";
        case Slot::Xf: return "xf";
    }
    return "?";
}

const char* exec_tier_name(ExecTier t) {
    switch (t) {
        case ExecTier::Tier1: return "T1";
        case ExecTier::Tier2: return "T2";
    }
    return "?";
}

const char* ffn_path_name(FfnPath p) {
    switch (p) {
        case FfnPath::None: return "-";
        case FfnPath::Merged: return "merged";
        case FfnPath::ChunkedT3Pair: return "chunked_t3";
        case FfnPath::ChunkedFusedGateInt8: return "chunked_fused_i8";
        case FfnPath::ChunkedFusedGateInt4: return "chunked_fused_i4";
        case FfnPath::ChunkedPair: return "chunked_pair";
        case FfnPath::ChunkedSerial: return "chunked_serial";
        case FfnPath::BicrossFused: return "bicross_fused";
        case FfnPath::BicrossSplit: return "bicross_split";
        case FfnPath::SplitFusedGateInt8: return "split_fused_i8";
        case FfnPath::SplitFusedGateInt4: return "split_fused_i4";
        case FfnPath::SplitPair: return "split_pair";
        case FfnPath::SplitSerial: return "split_serial";
        case FfnPath::FusedW13Pair: return "fused_w13_pair";
        case FfnPath::FusedW13Serial: return "fused_w13_serial";
    }
    return "?";
}

ExecTier ffn_path_tier(FfnPath p) {
    switch (p) {
        case FfnPath::Merged:
        case FfnPath::ChunkedT3Pair:
        case FfnPath::ChunkedFusedGateInt8:
        case FfnPath::ChunkedFusedGateInt4:
        case FfnPath::ChunkedPair:
        case FfnPath::BicrossFused:
        case FfnPath::SplitFusedGateInt8:
        case FfnPath::SplitFusedGateInt4:
        case FfnPath::SplitPair:
        case FfnPath::FusedW13Pair:
            return ExecTier::Tier2;
        case FfnPath::None:
        case FfnPath::ChunkedSerial:
        case FfnPath::BicrossSplit:
        case FfnPath::SplitSerial:
        case FfnPath::FusedW13Serial:
            return ExecTier::Tier1;
    }
    return ExecTier::Tier1;
}

const char* rms_kind_name(RmsKind k) {
    switch (k) {
        case RmsKind::Att: return "att";
        case RmsKind::Ffn: return "ffn";
        case RmsKind::Final: return "final";
    }
    return "?";
}

const char* mat_role_name(MatRole r) {
    switch (r) {
        case MatRole::Wo: return "wo";
        case MatRole::W2: return "w2";
        case MatRole::W2a: return "w2a";
        case MatRole::W2b: return "w2b";
    }
    return "?";
}

const char* exec_op_name(ExecOpKind k) {
    switch (k) {
        case ExecOpKind::RmsNorm: return "RmsNorm";
        case ExecOpKind::ConvSkipCopy: return "ConvSkipCopy";
        case ExecOpKind::ConvBlock: return "ConvBlock";
        case ExecOpKind::Attention: return "Attention";
        case ExecOpKind::MatvecAdd: return "MatvecAdd";
        case ExecOpKind::PickExpert: return "PickExpert";
        case ExecOpKind::FfnMergedSwiglu: return "FfnMergedSwiglu";
        case ExecOpKind::MatvecAddMerged: return "MatvecAddMerged";
        case ExecOpKind::FfnSplitChunked: return "FfnSplitChunked";
        case ExecOpKind::BicrossFfn: return "BicrossFfn";
        case ExecOpKind::FfnDense: return "FfnDense";
        case ExecOpKind::NgramAdd: return "NgramAdd";
    }
    return "?";
}

ExecCaps exec_caps_from_env(XFormat act, XFormat res, XFormat ffn, XFormat proj) {
    ExecCaps c;
    c.act_fmt = act;
    c.res_fmt = res;
    c.ffn_fmt = ffn;
    c.proj_fmt = proj;
    c.ffn_merge = env_flag("FFN_MERGE");
    c.ffn_pair = !env_zero("FFN_PAIR");
    c.ffn_fuse = !env_zero("FFN_FUSE");
    c.bicross_fuse = !env_zero("BICROSS_FUSE");
    c.conv_skip = getenv("CONV_SKIP") != nullptr;
    const char* mf = getenv("MOE_FIXED");
    if (mf) {
        c.moe_fixed_set = true;
        c.moe_fixed_id = atoi(mf);
    }
    return c;
}

PlanDiag plan_diag_from_env() {
    PlanDiag d;
    d.layer_profile = env_set("LAYER_PROFILE");
    d.dup_profile = env_set("DUP_PROFILE");
    d.stage_dump = getenv("STAGE_DUMP") != nullptr;
    d.hidden_dump = getenv("HIDDEN_DUMP") != nullptr;
    d.ffn_dump = getenv("FFN_DUMP") != nullptr;
    d.bicross_dump = env_set("BICROSS_DUMP");
    d.moe_dump = getenv("MOE_DUMP") != nullptr;
    d.plan_dump = env_flag("PLAN_DUMP");
    const char* pd = getenv("PASS_DUP");
    d.dup_embed = csv_has(pd, "embed");
    d.dup_rms_att = csv_has(pd, "rms_att");
    d.dup_rms_ffn = csv_has(pd, "rms_ffn");
    d.dup_rms_final = csv_has(pd, "rms_final");
    const char* md = getenv("MATVEC_DUP");
    d.dup_wo = csv_has(md, "wo");
    d.dup_ffn = csv_has(md, "ffn");
    d.dup_w2 = csv_has(md, "w2");
    return d;
}

bool validate_exec_plan(const ExecPlan& plan, std::string* err) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    if (plan.ops.empty()) return fail("ExecPlan has no ops");
    if (!is_hidden_slot(plan.final_hidden)) {
        return fail(std::string("final_hidden is not a hidden slot: ") +
                    slot_name(plan.final_hidden));
    }
    int prev_layer = -1;
    for (size_t i = 0; i < plan.ops.size(); ++i) {
        const ExecOp& op = plan.ops[i];
        if (op.layer < 0 || op.layer < prev_layer) {
            return fail("op " + std::to_string(i) + " has out-of-order layer " +
                        std::to_string(op.layer));
        }
        prev_layer = op.layer;
        if (op.kind == ExecOpKind::PickExpert) {
            if (op.dst_slot != Slot::None || op.dst_slot2 != Slot::None) {
                return fail("PickExpert must not name a dst_slot");
            }
            continue;
        }
        if (op.kind == ExecOpKind::NgramAdd &&
            (!is_hidden_slot(op.in_slot) || !is_hidden_slot(op.dst_slot))) {
            return fail("op " + std::to_string(i) + " (NgramAdd) must read/write hidden slots");
        }
        if (op.dst_slot == Slot::None) {
            return fail("op " + std::to_string(i) + " (" + exec_op_name(op.kind) +
                        ") has dst_slot=None");
        }
        if (op.dst_slot == op.in_slot || op.dst_slot == op.res_slot) {
            return fail("op " + std::to_string(i) + " (" + exec_op_name(op.kind) +
                        ") reads and writes same slot: " + slot_name(op.dst_slot));
        }
        if (op.dst_slot2 != Slot::None &&
            (op.dst_slot2 == op.in_slot || op.dst_slot2 == op.res_slot ||
             op.dst_slot2 == op.dst_slot)) {
            return fail("op " + std::to_string(i) + " (" + exec_op_name(op.kind) +
                        ") dst_slot2 hazard: " + slot_name(op.dst_slot2));
        }
    }
    return true;
}

ExecPlan build_exec_plan(const Model& m, const ExecCaps& caps, const PlanDiag& diag) {
    ExecPlan plan;
    plan.diag = diag;
    if (m.layers <= 0) {
        fail_plan(plan, "Model has layers <= 0");
        return plan;
    }

    Slot cur_h = Slot::HiddenIn;
    std::vector<LayerFfnView> ffn_views;
    std::string view_err;

    for (int l = 0; l < m.layers; ++l) {
        // 0. Optional Haidass N-gram residual injection before layer `ngram_insert_after`
        if (m.has_ngram() && l == m.haidass.ngram_insert_after) {
            Slot dst = next_hidden(cur_h);
            ExecOp op;
            op.kind = ExecOpKind::NgramAdd;
            op.layer = l;
            op.in_slot = cur_h;
            op.dst_slot = dst;
            op.tier = ExecTier::Tier1;
            op.mark_after = false;
            plan.ops.push_back(op);
            cur_h = dst;
        }

        // 1. Attention / conv input RMSNorm
        {
            ExecOp op;
            op.kind = ExecOpKind::RmsNorm;
            op.layer = l;
            op.in_slot = cur_h;
            op.dst_slot = Slot::Xb;
            op.rms_kind = RmsKind::Att;
            op.tier = ExecTier::Tier1;
            op.mark_after = true;
            plan.ops.push_back(op);
        }

        // 2. Conv block or Attention + Wo residual
        if (m.is_conv(l)) {
            if (caps.conv_skip) {
                Slot dst = next_hidden(cur_h);
                ExecOp op;
                op.kind = ExecOpKind::ConvSkipCopy;
                op.layer = l;
                op.in_slot = cur_h;
                op.dst_slot = dst;
                op.tier = ExecTier::Tier1;
                op.mark_after = false;
                plan.ops.push_back(op);
                cur_h = dst;
            } else {
                Slot dst = next_hidden(cur_h);
                ExecOp op;
                op.kind = ExecOpKind::ConvBlock;
                op.layer = l;
                op.in_slot = Slot::Xb;
                op.res_slot = cur_h;
                op.dst_slot = dst;
                op.tier = ExecTier::Tier1;
                op.mark_after = true;
                plan.ops.push_back(op);
                cur_h = dst;
            }
        } else {
            if ((size_t)l >= m.qkv.size() || (size_t)l >= m.wo.size()) {
                fail_plan(plan, "missing qkv/wo matrix at layer " + std::to_string(l));
                return plan;
            }
            {
                ExecOp op;
                op.kind = ExecOpKind::Attention;
                op.layer = l;
                op.in_slot = Slot::Xb;
                op.dst_slot = Slot::AttOut;
                op.tier = ExecTier::Tier1;
                op.mark_after = true;
                plan.ops.push_back(op);
            }
            {
                Slot dst = next_hidden(cur_h);
                ExecOp op;
                op.kind = ExecOpKind::MatvecAdd;
                op.layer = l;
                op.in_slot = Slot::AttOut;
                op.res_slot = cur_h;
                op.dst_slot = dst;
                op.in_fmt = caps.act_fmt;
                op.mat_role = MatRole::Wo;
                op.tier = ExecTier::Tier1;
                op.mark_after = true;
                plan.ops.push_back(op);
                cur_h = dst;
            }
        }

        // 3. FFN input RMSNorm
        {
            ExecOp op;
            op.kind = ExecOpKind::RmsNorm;
            op.layer = l;
            op.in_slot = cur_h;
            op.dst_slot = Slot::Xbf;
            op.rms_kind = RmsKind::Ffn;
            op.tier = ExecTier::Tier1;
            op.mark_after = true;
            plan.ops.push_back(op);
        }

        // 4. Optional MoE top-1 router
        if (m.is_moe()) {
            if (!collect_layer_ffns(m, l, caps, ffn_views, view_err)) {
                fail_plan(plan, view_err);
                return plan;
            }
            ExecOp op;
            op.kind = ExecOpKind::PickExpert;
            op.layer = l;
            op.in_slot = caps.moe_fixed_set ? Slot::None : Slot::Xbf;
            op.dst_slot = Slot::None;
            op.tier = ExecTier::Tier1;
            op.uses_expert = true;
            op.fixed_expert = caps.moe_fixed_set ? caps.moe_fixed_id : -1;
            plan.ops.push_back(op);
        } else if (!collect_layer_ffns(m, l, caps, ffn_views, view_err)) {
            fail_plan(plan, view_err);
            return plan;
        }

        // 5. FFN + W2 residual
        const int hs = m.hid_shift(l);
        const int width = m.ffn_width();
        const bool uses_expert = m.is_moe();

        if (m.ffn_chunked) {
            const int n1 = m.ffn_chunk;
            const int n2 = width - m.ffn_chunk;
            if (n1 <= 0 || n2 <= 0) {
                fail_plan(plan, "invalid chunk split n1=" + std::to_string(n1) +
                                " n2=" + std::to_string(n2) + " at layer " + std::to_string(l));
                return plan;
            }
            if (!all_views(ffn_views, [](const LayerFfnView& v) {
                    return v.w1a && v.w3a && v.w2a && v.w1b && v.w3b && v.w2b;
                })) {
                fail_plan(plan, "missing chunked FFN matrices at layer " + std::to_string(l));
                return plan;
            }
            const FfnPath path = choose_chunked_path(ffn_views, caps, n1, n2);
            const ExecTier tier = ffn_path_tier(path);
            if (path == FfnPath::Merged) {
                {
                    ExecOp op;
                    op.kind = ExecOpKind::FfnMergedSwiglu;
                    op.layer = l;
                    op.in_slot = Slot::Xbf;
                    op.dst_slot = Slot::FfnHm;
                    op.ffn_path = path;
                    op.tier = tier;
                    op.width = width;
                    op.n1 = n1;
                    op.n2 = n2;
                    op.hs = hs;
                    op.uses_expert = uses_expert;
                    op.mark_after = true;
                    plan.ops.push_back(op);
                }
                {
                    Slot dst = next_hidden(cur_h);
                    ExecOp op;
                    op.kind = ExecOpKind::MatvecAddMerged;
                    op.layer = l;
                    op.in_slot = Slot::FfnHm;
                    op.res_slot = cur_h;
                    op.dst_slot = dst;
                    op.in_fmt = caps.ffn_fmt;
                    op.ffn_path = path;
                    op.tier = tier;
                    op.uses_expert = uses_expert;
                    op.mark_after = true;
                    op.dump_hidden_after = true;
                    plan.ops.push_back(op);
                    cur_h = dst;
                }
            } else {
                {
                    ExecOp op;
                    op.kind = ExecOpKind::FfnSplitChunked;
                    op.layer = l;
                    op.in_slot = Slot::Xbf;
                    op.dst_slot = Slot::FfnHa;
                    op.dst_slot2 = Slot::FfnHb;
                    op.ffn_path = path;
                    op.tier = tier;
                    op.width = width;
                    op.n1 = n1;
                    op.n2 = n2;
                    op.hs = hs;
                    op.uses_expert = uses_expert;
                    op.mark_after = true;
                    plan.ops.push_back(op);
                }
                Slot d1 = next_hidden(cur_h);
                {
                    ExecOp op;
                    op.kind = ExecOpKind::MatvecAdd;
                    op.layer = l;
                    op.in_slot = Slot::FfnHa;
                    op.res_slot = cur_h;
                    op.dst_slot = d1;
                    op.in_fmt = caps.ffn_fmt;
                    op.mat_role = MatRole::W2a;
                    op.tier = ExecTier::Tier1;
                    op.uses_expert = uses_expert;
                    op.mark_after = false;
                    plan.ops.push_back(op);
                }
                Slot d2 = next_hidden(d1);
                {
                    ExecOp op;
                    op.kind = ExecOpKind::MatvecAdd;
                    op.layer = l;
                    op.in_slot = Slot::FfnHb;
                    op.res_slot = d1;
                    op.dst_slot = d2;
                    op.in_fmt = caps.ffn_fmt;
                    op.mat_role = MatRole::W2b;
                    op.tier = ExecTier::Tier1;
                    op.uses_expert = uses_expert;
                    op.mark_after = true;
                    op.dump_hidden_after = true;
                    plan.ops.push_back(op);
                }
                cur_h = d2;
            }
        } else if (m.is_bicross()) {
            if ((size_t)l >= m.bicross_q.size() || (size_t)l >= m.bicross_gate.size() ||
                !all_views(ffn_views, [](const LayerFfnView& v) { return v.w1 && v.w2; })) {
                fail_plan(plan, "missing BiCross matrices at layer " + std::to_string(l));
                return plan;
            }
            const bool proj_ok = caps.proj_fmt == XFormat::I24_1 || caps.proj_fmt == XFormat::F32;
            const bool fused = caps.bicross_fuse &&
                               proj_ok &&
                               caps.act_fmt == XFormat::I16_2 &&
                               caps.ffn_fmt == XFormat::I16_2 &&
                               all_views(ffn_views, [](const LayerFfnView& v) {
                                   return v.w1->type == WeightType::INT8 ||
                                          v.w1->type == WeightType::INT4 ||
                                          v.w1->type == WeightType::INT16;
                               });
            const FfnPath path = fused ? FfnPath::BicrossFused : FfnPath::BicrossSplit;
            {
                ExecOp op;
                op.kind = ExecOpKind::BicrossFfn;
                op.layer = l;
                op.in_slot = Slot::Xbf;
                op.dst_slot = Slot::BicM;
                op.ffn_path = path;
                op.tier = ffn_path_tier(path);
                op.width = width;
                op.hs = hs;
                op.mark_after = true;
                plan.ops.push_back(op);
            }
            {
                Slot dst = next_hidden(cur_h);
                ExecOp op;
                op.kind = ExecOpKind::MatvecAdd;
                op.layer = l;
                op.in_slot = Slot::BicM;
                op.res_slot = cur_h;
                op.dst_slot = dst;
                op.in_fmt = caps.ffn_fmt;
                op.mat_role = MatRole::W2;
                op.tier = ExecTier::Tier1;
                op.mark_after = true;
                op.dump_hidden_after = true;
                plan.ops.push_back(op);
                cur_h = dst;
            }
        } else if (all_views(ffn_views, [](const LayerFfnView& v) {
                       return v.w1 != nullptr && v.w1->rows > 0;
                   })) {
            if (!all_views(ffn_views, [](const LayerFfnView& v) {
                    return v.w3 != nullptr && v.w2 != nullptr;
                })) {
                fail_plan(plan, "missing split FFN w3/w2 matrix at layer " + std::to_string(l));
                return plan;
            }
            const FfnPath path = choose_split_path(ffn_views, caps, width);
            const Slot ffn_out = (path == FfnPath::SplitSerial) ? Slot::FfnH : Slot::FfnHa;
            {
                ExecOp op;
                op.kind = ExecOpKind::FfnDense;
                op.layer = l;
                op.in_slot = Slot::Xbf;
                op.dst_slot = ffn_out;
                op.ffn_path = path;
                op.tier = ffn_path_tier(path);
                op.width = width;
                op.hs = hs;
                op.uses_expert = uses_expert;
                op.mark_after = true;
                plan.ops.push_back(op);
            }
            {
                Slot dst = next_hidden(cur_h);
                ExecOp op;
                op.kind = ExecOpKind::MatvecAdd;
                op.layer = l;
                op.in_slot = ffn_out;
                op.res_slot = cur_h;
                op.dst_slot = dst;
                op.in_fmt = caps.ffn_fmt;
                op.mat_role = MatRole::W2;
                op.tier = ExecTier::Tier1;
                op.uses_expert = uses_expert;
                op.mark_after = true;
                op.dump_hidden_after = true;
                plan.ops.push_back(op);
                cur_h = dst;
            }
        } else {
            if (!all_views(ffn_views, [](const LayerFfnView& v) {
                    return v.w13 != nullptr && v.w13->rows > 0 && v.w2 != nullptr;
                })) {
                fail_plan(plan, "missing fused w13/w2 matrix at layer " + std::to_string(l));
                return plan;
            }
            const bool pair_ok = caps.ffn_fmt == XFormat::I16_2 &&
                                 all_views(ffn_views, [](const LayerFfnView& v) {
                                     return wf_can(v.w13->type, WStage::FfnFusedW13);
                                 });
            const FfnPath path = pair_ok ? FfnPath::FusedW13Pair : FfnPath::FusedW13Serial;
            const Slot ffn_out = (path == FfnPath::FusedW13Pair) ? Slot::FfnHa : Slot::FfnH;
            {
                ExecOp op;
                op.kind = ExecOpKind::FfnDense;
                op.layer = l;
                op.in_slot = Slot::Xbf;
                op.dst_slot = ffn_out;
                op.ffn_path = path;
                op.tier = ffn_path_tier(path);
                op.width = width;
                op.hs = hs;
                op.uses_expert = false;
                op.mark_after = true;
                plan.ops.push_back(op);
            }
            {
                Slot dst = next_hidden(cur_h);
                ExecOp op;
                op.kind = ExecOpKind::MatvecAdd;
                op.layer = l;
                op.in_slot = ffn_out;
                op.res_slot = cur_h;
                op.dst_slot = dst;
                op.in_fmt = caps.ffn_fmt;
                op.mat_role = MatRole::W2;
                op.tier = ExecTier::Tier1;
                op.uses_expert = false;
                op.mark_after = true;
                op.dump_hidden_after = true;
                plan.ops.push_back(op);
                cur_h = dst;
            }
        }
    }

    plan.final_hidden = cur_h;
    std::string val_err;
    if (!validate_exec_plan(plan, &val_err)) {
        fail_plan(plan, val_err);
        return plan;
    }
    plan.valid = true;
    return plan;
}

std::string ExecPlan::format_plan() const {
    std::ostringstream oss;
    size_t t1 = 0, t2 = 0;
    for (const ExecOp& op : ops) {
        if (op.tier == ExecTier::Tier2) ++t2;
        else ++t1;
    }
    oss << "EXEC_PLAN valid=" << (valid ? 1 : 0)
        << " ops=" << ops.size()
        << " T2=" << t2
        << " T1=" << t1
        << " final=" << slot_name(final_hidden) << "\n";
    if (!error.empty()) {
        oss << "  error: " << error << "\n";
    }
    for (const ExecOp& op : ops) {
        oss << "  l=" << op.layer << " " << exec_op_name(op.kind);
        if (op.kind == ExecOpKind::RmsNorm) {
            oss << "(" << rms_kind_name(op.rms_kind) << ")";
        } else if (op.kind == ExecOpKind::MatvecAdd) {
            oss << "(" << mat_role_name(op.mat_role) << ")";
        } else if (op.kind == ExecOpKind::PickExpert) {
            oss << "(fixed=" << op.fixed_expert << ")";
        }
        if (op.ffn_path != FfnPath::None) {
            oss << " [" << ffn_path_name(op.ffn_path) << "/" << exec_tier_name(op.tier) << "]";
        } else {
            oss << " [" << exec_tier_name(op.tier) << "]";
        }
        oss << " in=" << slot_name(op.in_slot);
        if (op.res_slot != Slot::None) oss << " res=" << slot_name(op.res_slot);
        oss << " -> " << slot_name(op.dst_slot);
        if (op.dst_slot2 != Slot::None) oss << "," << slot_name(op.dst_slot2);
        if (op.uses_expert && op.kind != ExecOpKind::PickExpert) oss << " moe=1";
        oss << "\n";
    }
    return oss.str();
}
