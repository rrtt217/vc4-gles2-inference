// ExecPlan compilation, Tier 1/2 lowering, ping-pong slot allocation,
// and validation checks on synthetic Model descriptions. No GPU, no model.
#include <cstdio>
#include <string>
#include <vector>

#include "checks.h"
#include "core/exec_plan.h"

namespace {

Mat make_mat(int rows, int cols, WeightType t, bool row_scale = false) {
    Mat m;
    m.rows = rows;
    m.cols = cols;
    m.type = t;
    if (row_scale) m.row_scale.assign((size_t)rows, 1.0f);
    return m;
}

Model make_base_model(int layers, int dim, int hidden) {
    Model m;
    m.layers = layers;
    m.dim = dim;
    m.hidden = hidden;
    m.heads = 4;
    m.kv_heads = 2;
    m.head_dim = dim / 4;
    m.kv_dim = m.kv_heads * m.head_dim;
    m.qkv.assign((size_t)layers, make_mat(dim + 2 * m.kv_dim, dim, WeightType::INT8));
    m.wo.assign((size_t)layers, make_mat(dim, dim, WeightType::INT8));
    return m;
}

Model make_chunked_model(int layers, int dim, int hidden, int chunk, WeightType wt,
                         bool row_scale = false) {
    Model m = make_base_model(layers, dim, hidden);
    m.ffn_chunked = true;
    m.ffn_chunk = chunk;
    const int n1 = chunk;
    const int n2 = hidden - chunk;
    m.w1a.assign((size_t)layers, make_mat(n1, dim, wt, row_scale));
    m.w3a.assign((size_t)layers, make_mat(n1, dim, wt, row_scale));
    m.w2a.assign((size_t)layers, make_mat(dim, n1, wt, row_scale));
    m.w1b.assign((size_t)layers, make_mat(n2, dim, wt, row_scale));
    m.w3b.assign((size_t)layers, make_mat(n2, dim, wt, row_scale));
    m.w2b.assign((size_t)layers, make_mat(dim, n2, wt, row_scale));
    return m;
}

const ExecOp* find_op(const ExecPlan& p, int layer, ExecOpKind kind) {
    for (const ExecOp& op : p.ops) {
        if (op.layer == layer && op.kind == kind) return &op;
    }
    return nullptr;
}

void assert_no_slot_hazard(const ExecPlan& p) {
    std::string err;
    CHECK(p.valid);
    CHECK(validate_exec_plan(p, &err));
    if (!err.empty()) {
        std::fprintf(stderr, "unexpected validate error: %s\n", err.c_str());
    }
    for (const ExecOp& op : p.ops) {
        if (op.dst_slot != Slot::None) {
            CHECK(op.dst_slot != op.in_slot);
            CHECK(op.dst_slot != op.res_slot);
        }
        if (op.dst_slot2 != Slot::None) {
            CHECK(op.dst_slot2 != op.in_slot);
            CHECK(op.dst_slot2 != op.res_slot);
            CHECK(op.dst_slot2 != op.dst_slot);
        }
    }
}

void test_dense_chunked_q8_pingpong() {
    Model m = make_chunked_model(3, 64, 128, 64, WeightType::INT8);
    ExecCaps caps;
    ExecPlan p = build_exec_plan(m, caps);
    assert_no_slot_hazard(p);

    const ExecOp* ffn0 = find_op(p, 0, ExecOpKind::FfnSplitChunked);
    CHECK(ffn0 != nullptr);
    if (ffn0) {
        CHECK_LL((int)ffn0->ffn_path, (int)FfnPath::ChunkedFusedGateInt8);
        CHECK_LL((int)ffn0->tier, (int)ExecTier::Tier2);
    }

    // Verify strict ping-pong across layer transitions:
    // l=0: HiddenIn -> wo writes HiddenB -> w2a HiddenA -> w2b HiddenB
    // l=1: HiddenB -> wo writes HiddenA -> w2a HiddenB -> w2b HiddenA
    // l=2: HiddenA -> wo writes HiddenB -> w2a HiddenA -> w2b HiddenB
    const ExecOp* rms0 = find_op(p, 0, ExecOpKind::RmsNorm);
    const ExecOp* wo0 = find_op(p, 0, ExecOpKind::MatvecAdd);
    const ExecOp* rms1 = find_op(p, 1, ExecOpKind::RmsNorm);
    const ExecOp* wo1 = find_op(p, 1, ExecOpKind::MatvecAdd);
    const ExecOp* wo2 = find_op(p, 2, ExecOpKind::MatvecAdd);
    CHECK(rms0 && wo0 && rms1 && wo1 && wo2);
    if (rms0 && wo0 && rms1 && wo1 && wo2) {
        CHECK_LL((int)rms0->in_slot, (int)Slot::HiddenIn);
        CHECK_LL((int)wo0->res_slot, (int)Slot::HiddenIn);
        CHECK_LL((int)wo0->dst_slot, (int)Slot::HiddenB);
        CHECK_LL((int)rms1->in_slot, (int)Slot::HiddenB);
        CHECK_LL((int)wo1->res_slot, (int)Slot::HiddenB);
        CHECK_LL((int)wo1->dst_slot, (int)Slot::HiddenA);
        CHECK_LL((int)wo2->dst_slot, (int)Slot::HiddenB);
    }
    CHECK_LL((int)p.final_hidden, (int)Slot::HiddenB);
}

void test_dense_chunked_q4_and_lowering() {
    Model m = make_chunked_model(2, 64, 128, 64, WeightType::INT4);
    {
        ExecCaps caps;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        const ExecOp* ffn = find_op(p, 0, ExecOpKind::FfnSplitChunked);
        CHECK(ffn != nullptr);
        if (ffn) {
            CHECK_LL((int)ffn->ffn_path, (int)FfnPath::ChunkedFusedGateInt4);
            CHECK_LL((int)ffn->tier, (int)ExecTier::Tier2);
        }
    }
    {
        ExecCaps caps;
        caps.ffn_fuse = false;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        const ExecOp* ffn = find_op(p, 0, ExecOpKind::FfnSplitChunked);
        CHECK(ffn && (int)ffn->ffn_path == (int)FfnPath::ChunkedPair);
        CHECK(ffn && ffn->tier == ExecTier::Tier2);
    }
    {
        ExecCaps caps;
        caps.ffn_pair = false;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        const ExecOp* ffn = find_op(p, 0, ExecOpKind::FfnSplitChunked);
        CHECK(ffn && (int)ffn->ffn_path == (int)FfnPath::ChunkedSerial);
        CHECK(ffn && ffn->tier == ExecTier::Tier1);
    }
    {
        ExecCaps caps;
        caps.ffn_fmt = XFormat::F32;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        const ExecOp* ffn = find_op(p, 0, ExecOpKind::FfnSplitChunked);
        CHECK(ffn && (int)ffn->ffn_path == (int)FfnPath::ChunkedSerial);
        CHECK(ffn && ffn->tier == ExecTier::Tier1);
    }
    {
        // Odd chunk sizes drop FusedGate down to ChunkedPair.
        Model odd = make_chunked_model(1, 64, 64, 33, WeightType::INT8);
        ExecCaps caps;
        ExecPlan p = build_exec_plan(odd, caps);
        assert_no_slot_hazard(p);
        const ExecOp* ffn = find_op(p, 0, ExecOpKind::FfnSplitChunked);
        CHECK(ffn && (int)ffn->ffn_path == (int)FfnPath::ChunkedPair);
    }
}

void test_ffn_merge_eligibility_and_lowering() {
    {
        Model m = make_chunked_model(2, 64, 128, 64, WeightType::INT8, false);
        ExecCaps caps;
        caps.ffn_merge = true;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        const ExecOp* fg = find_op(p, 0, ExecOpKind::FfnMergedSwiglu);
        const ExecOp* ma = find_op(p, 0, ExecOpKind::MatvecAddMerged);
        CHECK(fg && ma);
        if (fg && ma) {
            CHECK_LL((int)fg->ffn_path, (int)FfnPath::Merged);
            CHECK_LL((int)fg->tier, (int)ExecTier::Tier2);
            CHECK_LL((int)ma->in_slot, (int)Slot::FfnHm);
            CHECK_LL((int)ma->res_slot, (int)Slot::HiddenB);
            CHECK_LL((int)ma->dst_slot, (int)Slot::HiddenA);
        }
        CHECK_LL((int)p.final_hidden, (int)Slot::HiddenA);
    }
    {
        // Uniform row-scaled weights can use Merged.
        Model wr = make_chunked_model(1, 64, 128, 64, WeightType::INT8, true);
        ExecCaps caps;
        caps.ffn_merge = true;
        ExecPlan p = build_exec_plan(wr, caps);
        assert_no_slot_hazard(p);
        const ExecOp* fg = find_op(p, 0, ExecOpKind::FfnMergedSwiglu);
        const ExecOp* ma = find_op(p, 0, ExecOpKind::MatvecAddMerged);
        CHECK(fg && fg->ffn_path == FfnPath::Merged);
        CHECK(ma && ma->ffn_path == FfnPath::Merged);

        // Mixed row-scale within the gate lowers away from Merged.
        wr.w3a[0].row_scale.clear();
        ExecPlan p_mix = build_exec_plan(wr, caps);
        assert_no_slot_hazard(p_mix);
        CHECK(find_op(p_mix, 0, ExecOpKind::FfnMergedSwiglu) == nullptr);
        const ExecOp* ffn = find_op(p_mix, 0, ExecOpKind::FfnSplitChunked);
        CHECK(ffn && ffn->ffn_path == FfnPath::ChunkedFusedGateInt8);
    }
    {
        // Non-I16_2 residual format lowers away from Merged.
        Model m = make_chunked_model(1, 64, 128, 64, WeightType::INT8, false);
        ExecCaps caps;
        caps.ffn_merge = true;
        caps.res_fmt = XFormat::I24_1;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        CHECK(find_op(p, 0, ExecOpKind::FfnMergedSwiglu) == nullptr);
        CHECK(find_op(p, 0, ExecOpKind::FfnSplitChunked) != nullptr);
    }
    {
        // INT4 weights cannot use Merged; lowered to ChunkedFusedGateInt4.
        Model q4 = make_chunked_model(1, 64, 128, 64, WeightType::INT4, false);
        ExecCaps caps;
        caps.ffn_merge = true;
        ExecPlan p = build_exec_plan(q4, caps);
        assert_no_slot_hazard(p);
        const ExecOp* ffn = find_op(p, 0, ExecOpKind::FfnSplitChunked);
        CHECK(ffn && ffn->ffn_path == FfnPath::ChunkedFusedGateInt4);
    }
}

void test_t3_chunked_and_lowering() {
    Model m = make_chunked_model(2, 64, 128, 64, WeightType::T3);
    {
        ExecCaps caps;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        const ExecOp* ffn = find_op(p, 0, ExecOpKind::FfnSplitChunked);
        CHECK(ffn && ffn->ffn_path == FfnPath::ChunkedT3Pair);
        CHECK(ffn && ffn->tier == ExecTier::Tier2);
    }
    {
        ExecCaps caps;
        caps.ffn_fmt = XFormat::F32;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        const ExecOp* ffn = find_op(p, 0, ExecOpKind::FfnSplitChunked);
        CHECK(ffn && ffn->ffn_path == FfnPath::ChunkedSerial);
        CHECK(ffn && ffn->tier == ExecTier::Tier1);
    }
}

void test_hybrid_conv_attn() {
    Model m = make_chunked_model(4, 64, 128, 64, WeightType::INT4);
    m.hybrid = true;
    m.layer_type = {1, 0, 1, 0};
    m.conv_k = 3;
    m.conv_in_b.resize(4);
    m.conv_in_c.resize(4);
    m.conv_in_x.resize(4);
    m.conv_out.resize(4);
    for (int l : {0, 2}) {
        m.conv_in_b[l] = make_mat(64, 64, WeightType::INT4);
        m.conv_in_c[l] = make_mat(64, 64, WeightType::INT4);
        m.conv_in_x[l] = make_mat(64, 64, WeightType::INT4);
        m.conv_out[l] = make_mat(64, 64, WeightType::INT4);
    }
    {
        ExecCaps caps;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        CHECK(find_op(p, 0, ExecOpKind::ConvBlock) != nullptr);
        CHECK(find_op(p, 0, ExecOpKind::Attention) == nullptr);
        CHECK(find_op(p, 1, ExecOpKind::Attention) != nullptr);
        CHECK(find_op(p, 1, ExecOpKind::ConvBlock) == nullptr);
        CHECK(find_op(p, 2, ExecOpKind::ConvBlock) != nullptr);
        CHECK(find_op(p, 3, ExecOpKind::Attention) != nullptr);
    }
    {
        ExecCaps caps;
        caps.conv_skip = true;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        CHECK(find_op(p, 0, ExecOpKind::ConvSkipCopy) != nullptr);
        CHECK(find_op(p, 0, ExecOpKind::ConvBlock) == nullptr);
        CHECK(find_op(p, 1, ExecOpKind::Attention) != nullptr);
    }
}

void test_moe_dynamic_fixed_and_mixed() {
    Model m = make_base_model(2, 64, 128);
    m.ffn_chunked = true;
    m.ffn_chunk = 32;
    m.experts = 4;
    m.moe_hidden = 64;
    m.router.assign(2, make_mat(4, 64, WeightType::INT8));
    m.moe.resize(2);
    for (int l = 0; l < 2; ++l) {
        m.moe[l].resize(4);
        for (int e = 0; e < 4; ++e) {
            m.moe[l][e].w1a = make_mat(32, 64, WeightType::INT4);
            m.moe[l][e].w3a = make_mat(32, 64, WeightType::INT4);
            m.moe[l][e].w2a = make_mat(64, 32, WeightType::INT4);
            m.moe[l][e].w1b = make_mat(32, 64, WeightType::INT4);
            m.moe[l][e].w3b = make_mat(32, 64, WeightType::INT4);
            m.moe[l][e].w2b = make_mat(64, 32, WeightType::INT4);
        }
    }
    {
        ExecCaps caps;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        const ExecOp* pk = find_op(p, 0, ExecOpKind::PickExpert);
        const ExecOp* ffn = find_op(p, 0, ExecOpKind::FfnSplitChunked);
        CHECK(pk && pk->fixed_expert == -1 && pk->uses_expert);
        CHECK(ffn && ffn->uses_expert && ffn->ffn_path == FfnPath::ChunkedFusedGateInt4);
    }
    {
        ExecCaps caps;
        caps.moe_fixed_set = true;
        caps.moe_fixed_id = 2;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        const ExecOp* pk = find_op(p, 1, ExecOpKind::PickExpert);
        CHECK(pk && pk->fixed_expert == 2 && pk->in_slot == Slot::None);
    }
    {
        // Mixed-precision expert in layer 0 safely lowers dynamic MoE layer to Tier 1.
        m.moe[0][3].w1a.type = WeightType::INT16;
        m.moe[0][3].w3a.type = WeightType::INT16;
        ExecCaps caps;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        const ExecOp* ffn0 = find_op(p, 0, ExecOpKind::FfnSplitChunked);
        const ExecOp* ffn1 = find_op(p, 1, ExecOpKind::FfnSplitChunked);
        CHECK(ffn0 && ffn0->ffn_path == FfnPath::ChunkedSerial && ffn0->tier == ExecTier::Tier1);
        CHECK(ffn1 && ffn1->ffn_path == FfnPath::ChunkedFusedGateInt4 && ffn1->tier == ExecTier::Tier2);
    }
}

void test_bicross_fused_and_split() {
    Model m = make_base_model(2, 64, 128);
    m.bicross_acts = 0x0201;
    m.bicross_q.assign(2, make_mat(128, 64, WeightType::INT8));
    m.bicross_gate.assign(2, make_mat(128, 128, WeightType::INT8));
    m.w1.assign(2, make_mat(128, 64, WeightType::INT8));
    m.w2.assign(2, make_mat(64, 128, WeightType::INT8));
    // Note: m.w3 intentionally left empty (matches real BiCrossGate containers).
    {
        ExecCaps caps;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        const ExecOp* bf = find_op(p, 0, ExecOpKind::BicrossFfn);
        CHECK(bf && bf->ffn_path == FfnPath::BicrossFused && bf->tier == ExecTier::Tier2);
    }
    {
        Model mq4 = m;
        mq4.w1[0].type = WeightType::INT4;
        mq4.w1[1].type = WeightType::INT4;
        ExecCaps caps;
        ExecPlan p = build_exec_plan(mq4, caps);
        assert_no_slot_hazard(p);
        const ExecOp* bf = find_op(p, 0, ExecOpKind::BicrossFfn);
        CHECK(bf && bf->ffn_path == FfnPath::BicrossFused && bf->tier == ExecTier::Tier2);
    }
    {
        Model mi16 = m;
        mi16.w1[0].type = WeightType::INT16;
        mi16.w1[1].type = WeightType::INT16;
        ExecCaps caps;
        ExecPlan p = build_exec_plan(mi16, caps);
        assert_no_slot_hazard(p);
        const ExecOp* bf = find_op(p, 0, ExecOpKind::BicrossFfn);
        CHECK(bf && bf->ffn_path == FfnPath::BicrossFused && bf->tier == ExecTier::Tier2);
    }
    {
        ExecCaps caps;
        caps.bicross_fuse = false;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        const ExecOp* bf = find_op(p, 0, ExecOpKind::BicrossFfn);
        CHECK(bf && bf->ffn_path == FfnPath::BicrossSplit && bf->tier == ExecTier::Tier1);
    }
    {
        ExecCaps caps;
        caps.ffn_fmt = XFormat::F32;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        const ExecOp* bf = find_op(p, 0, ExecOpKind::BicrossFfn);
        CHECK(bf && bf->ffn_path == FfnPath::BicrossSplit && bf->tier == ExecTier::Tier1);
    }
}

void test_unchunked_split_and_fused_w13() {
    {
        Model split = make_base_model(1, 64, 128);
        split.w1.assign(1, make_mat(128, 64, WeightType::INT8));
        split.w3.assign(1, make_mat(128, 64, WeightType::INT8));
        split.w2.assign(1, make_mat(64, 128, WeightType::INT8));
        ExecCaps caps;
        ExecPlan p = build_exec_plan(split, caps);
        assert_no_slot_hazard(p);
        const ExecOp* ffn = find_op(p, 0, ExecOpKind::FfnDense);
        CHECK(ffn && ffn->ffn_path == FfnPath::SplitFusedGateInt8 && ffn->dst_slot == Slot::FfnHa);
        CHECK(ffn && ffn->tier == ExecTier::Tier2);

        ExecCaps no_fuse = caps;
        no_fuse.ffn_fuse = false;
        ExecPlan p_pair = build_exec_plan(split, no_fuse);
        assert_no_slot_hazard(p_pair);
        const ExecOp* ffn_p = find_op(p_pair, 0, ExecOpKind::FfnDense);
        CHECK(ffn_p && ffn_p->ffn_path == FfnPath::SplitPair && ffn_p->dst_slot == Slot::FfnHa);
        CHECK(ffn_p && ffn_p->tier == ExecTier::Tier2);

        split.w1[0].type = WeightType::INT4;
        split.w3[0].type = WeightType::INT4;
        ExecPlan p_i4 = build_exec_plan(split, caps);
        assert_no_slot_hazard(p_i4);
        const ExecOp* ffn_i4 = find_op(p_i4, 0, ExecOpKind::FfnDense);
        CHECK(ffn_i4 && ffn_i4->ffn_path == FfnPath::SplitFusedGateInt4 && ffn_i4->dst_slot == Slot::FfnHa);
        CHECK(ffn_i4 && ffn_i4->tier == ExecTier::Tier2);

        split.w1[0].type = WeightType::INT16;
        split.w3[0].type = WeightType::INT16;
        ExecPlan p_i16 = build_exec_plan(split, caps);
        assert_no_slot_hazard(p_i16);
        const ExecOp* ffn_s = find_op(p_i16, 0, ExecOpKind::FfnDense);
        CHECK(ffn_s && ffn_s->ffn_path == FfnPath::SplitSerial && ffn_s->dst_slot == Slot::FfnH);
        CHECK(ffn_s && ffn_s->tier == ExecTier::Tier1);
    }
    {
        Model w13 = make_base_model(1, 64, 128);
        w13.w13.assign(1, make_mat(256, 64, WeightType::INT8));
        w13.w2.assign(1, make_mat(64, 128, WeightType::INT8));
        ExecCaps caps;
        ExecPlan p = build_exec_plan(w13, caps);
        assert_no_slot_hazard(p);
        const ExecOp* ffn = find_op(p, 0, ExecOpKind::FfnDense);
        CHECK(ffn && ffn->ffn_path == FfnPath::FusedW13Pair && ffn->dst_slot == Slot::FfnHa);

        w13.w13[0].type = WeightType::INT16;
        ExecPlan p_i16 = build_exec_plan(w13, caps);
        assert_no_slot_hazard(p_i16);
        const ExecOp* ffn_s = find_op(p_i16, 0, ExecOpKind::FfnDense);
        CHECK(ffn_s && ffn_s->ffn_path == FfnPath::FusedW13Serial && ffn_s->dst_slot == Slot::FfnH);
    }
}

void test_validate_catches_slot_hazard_and_format_plan() {
    Model m = make_chunked_model(1, 64, 128, 64, WeightType::INT8);
    ExecCaps caps;
    ExecPlan p = build_exec_plan(m, caps);
    assert_no_slot_hazard(p);

    const std::string dump = p.format_plan();
    CHECK(dump.find("EXEC_PLAN valid=1") != std::string::npos);
    CHECK(dump.find("chunked_fused_i8/T2") != std::string::npos);

    ExecPlan broken = p;
    for (ExecOp& op : broken.ops) {
        if (op.kind == ExecOpKind::MatvecAdd) {
            op.dst_slot = op.res_slot;
            break;
        }
    }
    std::string err;
    CHECK(!validate_exec_plan(broken, &err));
    CHECK(err.find("reads and writes same slot") != std::string::npos);
}

void test_mixed_precision_plans_and_q4_fmt() {
    // 1. Cross-layer mixed precision (chunked): L0 & L2 Q8, L1 Q4;
    //    each layer independently gets its own Tier 2 fused gate path.
    {
        Model m = make_chunked_model(3, 64, 128, 64, WeightType::INT8);
        m.qkv[1].type = WeightType::INT4;
        m.wo[1].type = WeightType::INT4;
        m.w1a[1].type = WeightType::INT4;
        m.w3a[1].type = WeightType::INT4;
        m.w2a[1].type = WeightType::INT4;
        m.w1b[1].type = WeightType::INT4;
        m.w3b[1].type = WeightType::INT4;
        m.w2b[1].type = WeightType::INT4;

        ExecCaps caps;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        const ExecOp* f0 = find_op(p, 0, ExecOpKind::FfnSplitChunked);
        const ExecOp* f1 = find_op(p, 1, ExecOpKind::FfnSplitChunked);
        const ExecOp* f2 = find_op(p, 2, ExecOpKind::FfnSplitChunked);
        CHECK(f0 && f0->ffn_path == FfnPath::ChunkedFusedGateInt8 && f0->tier == ExecTier::Tier2);
        CHECK(f1 && f1->ffn_path == FfnPath::ChunkedFusedGateInt4 && f1->tier == ExecTier::Tier2);
        CHECK(f2 && f2->ffn_path == FfnPath::ChunkedFusedGateInt8 && f2->tier == ExecTier::Tier2);
    }

    // 2. Attn Q8 + FFN Q4 (unchunked) keeps Tier 2 Q4 fused gate, while
    //    heterogeneous w1/w3 within a layer safely lowers to Tier 1 SplitSerial.
    {
        Model m = make_base_model(2, 64, 128);
        m.w1.assign(2, make_mat(128, 64, WeightType::INT4));
        m.w3.assign(2, make_mat(128, 64, WeightType::INT4));
        m.w2.assign(2, make_mat(64, 128, WeightType::INT4));
        // Layer 1 has mismatched w1 (Q8) vs w3 (Q4).
        m.w1[1].type = WeightType::INT8;

        ExecCaps caps;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        const ExecOp* f0 = find_op(p, 0, ExecOpKind::FfnDense);
        const ExecOp* f1 = find_op(p, 1, ExecOpKind::FfnDense);
        CHECK(f0 && f0->ffn_path == FfnPath::SplitFusedGateInt4 && f0->tier == ExecTier::Tier2);
        CHECK(f1 && f1->ffn_path == FfnPath::SplitSerial && f1->tier == ExecTier::Tier1);
    }

    // 2b. A LoRA gate/up correction forces the visible pre-activation path
    // (SplitSerial, Tier 1) even when the base weights would fuse.
    {
        Model m = make_base_model(2, 64, 128);
        m.w1.assign(2, make_mat(128, 64, WeightType::INT8));
        m.w3.assign(2, make_mat(128, 64, WeightType::INT8));
        m.w2.assign(2, make_mat(64, 128, WeightType::INT8));
        ExecCaps caps;
        caps.lora_gate_up = true;
        ExecPlan p = build_exec_plan(m, caps);
        assert_no_slot_hazard(p);
        const ExecOp* f0 = find_op(p, 0, ExecOpKind::FfnDense);
        const ExecOp* f1 = find_op(p, 1, ExecOpKind::FfnDense);
        CHECK(f0 && f0->ffn_path == FfnPath::SplitSerial &&
              f0->tier == ExecTier::Tier1 && f0->dst_slot == Slot::FfnH);
        CHECK(f1 && f1->ffn_path == FfnPath::SplitSerial &&
              f1->tier == ExecTier::Tier1 && f1->dst_slot == Slot::FfnH);
    }

    // 3. apply_q4_fmt() marks INT4 matrices (and skips INT8) across RWKV-7 and v5.
    {
        Model rwkv;
        rwkv.layers = 2;
        rwkv.rwkv.arch = 1;
        rwkv.rwkv_r.push_back(make_mat(64, 64, WeightType::INT8));
        rwkv.rwkv_r.push_back(make_mat(64, 64, WeightType::INT4));
        rwkv.rwkv_k.push_back(make_mat(64, 64, WeightType::INT8));
        rwkv.rwkv_k.push_back(make_mat(64, 64, WeightType::INT4));
        rwkv.rwkv_v.push_back(make_mat(64, 64, WeightType::INT8));
        rwkv.rwkv_v.push_back(make_mat(64, 64, WeightType::INT4));
        rwkv.rwkv_w1.push_back(make_mat(32, 64, WeightType::INT8));
        rwkv.rwkv_w1.push_back(make_mat(32, 64, WeightType::INT4));
        rwkv.apply_q4_fmt();
        CHECK(!rwkv.rwkv_r[0].fmt4);
        CHECK(rwkv.rwkv_r[1].fmt4);
        CHECK(rwkv.rwkv_k[1].fmt4);
        CHECK(rwkv.rwkv_v[1].fmt4);
        CHECK(!rwkv.rwkv_w1[0].fmt4);
        CHECK(rwkv.rwkv_w1[1].fmt4);
    }
    {
        Model v5;
        v5.layers = 1;
        v5.u_enc_qkv.push_back(make_mat(192, 64, WeightType::INT4));
        v5.u_enc_wo.push_back(make_mat(64, 64, WeightType::INT8));
        v5.u_cross_q.push_back(make_mat(64, 64, WeightType::INT4));
        v5.apply_q4_fmt();
        CHECK(v5.u_enc_qkv[0].fmt4);
        CHECK(!v5.u_enc_wo[0].fmt4);
        CHECK(v5.u_cross_q[0].fmt4);
    }
}

void test_haidass_ngram_insert() {
    Model m = make_base_model(4, 512, 1664);
    m.haidass.version = 1;
    m.haidass.flags = 1 | 2 | 4 | 8 | 16;
    m.haidass.rope_dim = 32;
    m.haidass.canon_kernel = 3;
    m.haidass.ngram_insert_after = 2;
    m.haidass.ngram_rank = 64;
    m.haidass.ngram_rows = 16;
    for (int l = 0; l < m.layers; ++l) {
        m.qkv.push_back(make_mat(1536, 512, WeightType::INT8));
        m.wo.push_back(make_mat(512, 512, WeightType::INT8));
        m.w1.push_back(make_mat(1664, 512, WeightType::INT8));
        m.w3.push_back(make_mat(1664, 512, WeightType::INT8));
        m.w2.push_back(make_mat(512, 1664, WeightType::INT8));
    }
    ExecCaps caps;
    caps.res_fmt = XFormat::I24_1;
    ExecPlan plan = build_exec_plan(m, caps);
    CHECK(plan.valid);
    int ngram_hits = 0;
    for (size_t i = 0; i < plan.ops.size(); ++i) {
        if (plan.ops[i].kind == ExecOpKind::NgramAdd) {
            ++ngram_hits;
            CHECK(plan.ops[i].layer == 2);
            CHECK(plan.ops[i].dst_slot != plan.ops[i].in_slot);
            CHECK(i > 0 && plan.ops[i - 1].layer == 1);
            CHECK(i + 1 < plan.ops.size() && plan.ops[i + 1].kind == ExecOpKind::RmsNorm &&
                  plan.ops[i + 1].layer == 2 && plan.ops[i + 1].in_slot == plan.ops[i].dst_slot);
        }
    }
    CHECK(ngram_hits == 1);
}

}  // namespace

int main() {
    test_dense_chunked_q8_pingpong();
    test_dense_chunked_q4_and_lowering();
    test_ffn_merge_eligibility_and_lowering();
    test_t3_chunked_and_lowering();
    test_hybrid_conv_attn();
    test_moe_dynamic_fixed_and_mixed();
    test_bicross_fused_and_split();
    test_unchunked_split_and_fused_w13();
    test_validate_catches_slot_hazard_and_format_plan();
    test_mixed_precision_plans_and_q4_fmt();
    test_haidass_ngram_insert();
    if (checks::g_fail) return 1;
    std::printf("test_exec_plan: all checks passed\n");
    return 0;
}
