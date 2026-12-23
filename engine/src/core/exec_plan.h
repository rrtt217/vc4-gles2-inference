#pragma once

// ExecPlan: GL-free static execution plan for Session::forward_gpu_hidden().
//
// Built once per Session after weight upload and format planning settle,
// verified before first inference step, and executed linearly per token.
// Lowering decisions (Tier 2 fused kernels vs Tier 1 serial fallbacks) and
// residual ping-pong slot assignments live here in one inspectable table
// instead of ad-hoc per-layer conditionals.

#include "core/common.h"
#include "core/model.h"
#include "core/weight_format.h"
#include "core/xformat.h"

#include <cstdint>
#include <string>
#include <vector>

enum class Slot : uint8_t {
    None = 0,
    HiddenIn,
    HiddenA,
    HiddenB,
    Xb,
    Xbf,
    AttOut,
    FfnH,
    FfnHa,
    FfnHb,
    FfnHm,
    BicM,
    Xf,
};

enum class ExecTier : uint8_t {
    Tier1 = 1,   // general composable primitives (serial / mul2 / residual add)
    Tier2 = 2,   // specialized fused or paired fast-path kernels
};

enum class FfnPath : uint8_t {
    None = 0,
    Merged,
    ChunkedT3Pair,
    ChunkedFusedGateInt8,
    ChunkedFusedGateInt4,
    ChunkedPair,
    ChunkedSerial,
    BicrossFused,
    BicrossSplit,
    SplitFusedGateInt8,
    SplitFusedGateInt4,
    SplitPair,
    SplitSerial,
    FusedW13Pair,
    FusedW13Serial,
};

enum class RmsKind : uint8_t {
    Att = 0,
    Ffn,
    Final,
};

enum class MatRole : uint8_t {
    Wo = 0,
    W2,
    W2a,
    W2b,
};

enum class ExecOpKind : uint8_t {
    RmsNorm = 0,
    ConvSkipCopy,
    ConvBlock,
    Attention,
    MatvecAdd,
    PickExpert,
    FfnMergedSwiglu,
    MatvecAddMerged,
    FfnSplitChunked,
    BicrossFfn,
    FfnDense,
    NgramAdd,
};

struct ExecCaps {
    XFormat act_fmt = XFormat::I16_2;
    XFormat res_fmt = XFormat::I16_2;
    XFormat ffn_fmt = XFormat::I16_2;
    XFormat proj_fmt = XFormat::I24_1;
    bool ffn_merge = false;
    bool ffn_pair = true;
    bool ffn_fuse = true;
    bool bicross_fuse = true;
    bool lora_gate_up = false;   // MMAD LoRA has gate/up modules: expose pre-activation outputs
    bool conv_skip = false;
    bool moe_fixed_set = false;
    int moe_fixed_id = 0;
};

struct PlanDiag {
    bool layer_profile = false;
    bool dup_profile = false;
    bool stage_dump = false;
    bool hidden_dump = false;
    bool ffn_dump = false;
    bool bicross_dump = false;
    bool moe_dump = false;
    bool plan_dump = false;
    bool dup_embed = false;
    bool dup_rms_att = false;
    bool dup_rms_ffn = false;
    bool dup_rms_final = false;
    bool dup_wo = false;
    bool dup_ffn = false;
    bool dup_w2 = false;
};

struct ExecOp {
    ExecOpKind kind = ExecOpKind::RmsNorm;
    int layer = -1;
    Slot in_slot = Slot::None;
    Slot res_slot = Slot::None;
    Slot dst_slot = Slot::None;
    Slot dst_slot2 = Slot::None;
    XFormat in_fmt = XFormat::I16_2;
    RmsKind rms_kind = RmsKind::Att;
    MatRole mat_role = MatRole::Wo;
    FfnPath ffn_path = FfnPath::None;
    ExecTier tier = ExecTier::Tier1;
    int width = 0;
    int n1 = 0;
    int n2 = 0;
    int hs = 0;
    bool uses_expert = false;
    int fixed_expert = -1;
    bool mark_after = false;
    bool dump_hidden_after = false;
};

struct ExecPlan {
    std::vector<ExecOp> ops;
    Slot final_hidden = Slot::HiddenIn;
    PlanDiag diag;
    bool valid = false;
    std::string error;

    // Human-readable multi-line dump for PLAN_DUMP=1 and tests.
    std::string format_plan() const;
};

const char* slot_name(Slot s);
const char* exec_tier_name(ExecTier t);
const char* ffn_path_name(FfnPath p);
ExecTier ffn_path_tier(FfnPath p);
const char* rms_kind_name(RmsKind k);
const char* mat_role_name(MatRole r);
const char* exec_op_name(ExecOpKind k);

ExecCaps exec_caps_from_env(XFormat act, XFormat res, XFormat ffn, XFormat proj);
PlanDiag plan_diag_from_env();

ExecPlan build_exec_plan(const Model& m, const ExecCaps& caps, const PlanDiag& diag = {});
bool validate_exec_plan(const ExecPlan& plan, std::string* err = nullptr);
