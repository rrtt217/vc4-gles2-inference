#!/usr/bin/env python3
"""Declarative per-layer / per-component precision policy for mmcf_pack.py.

Stdlib-only so format gates and inspection tools can import and test it without
numpy.  Rules are evaluated in order (last match wins):

    --quant-rule "default=q4,attn=q8r"
    --quant-rule "default=q4,lora=q8r,layer:0=q8r,layer:-1=q8r"
    --quant-rule "default=q4,layer:0..1.ffn=q8r,logits=q8r"

Targets:
  default, all        matches every regular matrix
  attn                qkv/rkv, wo, conv_in, conv_out, cross_*, enc_qkv, enc_wo
  ffn                 w1, w3, w13, w2, bicross_q, bicross_gate, enc_w1, enc_w2
  lora                RWKV-7 time_mix_{w,v,a,g}{1,2}
  enc                 enc_qkv, enc_wo, enc_w1, enc_w2
  cross               cross_q, cross_k, cross_v, cross_o
  head                embedding + logits tiles
  emb                 embedding table
  logits              logits tiles (0x20)
  router              MoE router (0x16; stays i16 unless explicitly targeted)
  <matrix>            qkv (or rkv), wo, w1, w3, w13, w2, conv_in, conv_out,
                      rwkv_w, rwkv_v, rwkv_a, rwkv_g, rwkv_w1..rwkv_g2,
                      time_mix_w1..time_mix_g2, enc_qkv..enc_w2,
                      cross_q..cross_o, bicross_q, bicross_gate
  layer:<spec>[.<t>]  layer index or inclusive range (negative indices allowed,
                      e.g. layer:0, layer:-1, layer:0..3, layer:0.attn,
                      layer:-2..-1.ffn)

Precisions:
  matrices / logits:  i16, q8, q8r, q4, t3
  emb / head:         i16, q8, q8r (emb is per-row q8; logits is q8r), q6, q4
"""

from dataclasses import dataclass
import re
from typing import FrozenSet, Iterable, List, Optional, Tuple

_LAYER_SPEC_RE = re.compile(r"^(-?\d+(?:\.\.-?\d+)?)(?:\.([a-z0-9_]+))?$")

VALID_MAT_PRECS = ("i16", "q8", "q8r", "q4", "t3")
VALID_HEAD_PRECS = ("i16", "q8", "q8r", "q6", "q4")
VALID_PRESETS = ("light", "balanced")

# Special virtual target IDs for head/embedding rules.
T_EMB_TARGET = 0x01
T_LOGITS_TARGET = 0x20
T_ROUTER_TARGET = 0x16

ENC_KINDS = frozenset((0x31, 0x32, 0x33, 0x34))

# Target name -> frozenset of tensor kind bytes (low 8 bits of tid).
TARGET_KINDS = {
    # Component groups
    "attn": frozenset((0x10, 0x11, 0x17, 0x19, 0x31, 0x32, 0x35, 0x36, 0x37, 0x38)),
    "ffn": frozenset((0x12, 0x13, 0x14, 0x15, 0x33, 0x34, 0x3D, 0x3E)),
    "lora": frozenset((0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B)),
    "enc": ENC_KINDS,
    "cross": frozenset((0x35, 0x36, 0x37, 0x38)),
    "head": frozenset((T_EMB_TARGET, T_LOGITS_TARGET)),
    "emb": frozenset((T_EMB_TARGET,)),
    "embedding": frozenset((T_EMB_TARGET,)),
    "logits": frozenset((T_LOGITS_TARGET,)),
    "logits_tile": frozenset((T_LOGITS_TARGET,)),
    # Individual matrices
    "qkv": frozenset((0x10,)),
    "rkv": frozenset((0x10,)),
    "wo": frozenset((0x11,)),
    "w1": frozenset((0x12,)),
    "w3": frozenset((0x13,)),
    "w13": frozenset((0x14,)),
    "w2": frozenset((0x15,)),
    "router": frozenset((T_ROUTER_TARGET,)),
    "conv_in": frozenset((0x17,)),
    "conv_out": frozenset((0x19,)),
    "rwkv_w": frozenset((0x24, 0x25)),
    "rwkv_v": frozenset((0x26, 0x27)),
    "rwkv_a": frozenset((0x28, 0x29)),
    "rwkv_g": frozenset((0x2A, 0x2B)),
    "rwkv_w1": frozenset((0x24,)),
    "rwkv_w2": frozenset((0x25,)),
    "rwkv_v1": frozenset((0x26,)),
    "rwkv_v2": frozenset((0x27,)),
    "rwkv_a1": frozenset((0x28,)),
    "rwkv_a2": frozenset((0x29,)),
    "rwkv_g1": frozenset((0x2A,)),
    "rwkv_g2": frozenset((0x2B,)),
    "time_mix_w1": frozenset((0x24,)),
    "time_mix_w2": frozenset((0x25,)),
    "time_mix_v1": frozenset((0x26,)),
    "time_mix_v2": frozenset((0x27,)),
    "time_mix_a1": frozenset((0x28,)),
    "time_mix_a2": frozenset((0x29,)),
    "time_mix_g1": frozenset((0x2A,)),
    "time_mix_g2": frozenset((0x2B,)),
    "enc_qkv": frozenset((0x31,)),
    "enc_wo": frozenset((0x32,)),
    "enc_w1": frozenset((0x33,)),
    "enc_w2": frozenset((0x34,)),
    "cross_q": frozenset((0x35,)),
    "cross_k": frozenset((0x36,)),
    "cross_v": frozenset((0x37,)),
    "cross_o": frozenset((0x38,)),
    "bicross_q": frozenset((0x3D,)),
    "bicross_gate": frozenset((0x3E,)),
}

# Every regular per-layer matrix kind (router excluded unless explicitly named).
ALL_LAYER_MAT_KINDS = frozenset((
    0x10, 0x11, 0x12, 0x13, 0x14, 0x15,
    0x17, 0x19,
    0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B,
    0x31, 0x32, 0x33, 0x34,
    0x35, 0x36, 0x37, 0x38,
    0x3D, 0x3E,
))


@dataclass(frozen=True)
class QuantRule:
    raw: str
    target: str
    prec: str
    kinds: Optional[FrozenSet[int]]   # None means "default"/"all" (regular layer mats)
    layer_range: Optional[Tuple[int, int]]  # (lo, hi) inclusive, may be negative
    is_default: bool = False

    def matches_layer(self, layer: int, n_layers: int) -> bool:
        if self.layer_range is None:
            return True
        lo, hi = self.layer_range
        if lo < 0:
            lo += n_layers
        if hi < 0:
            hi += n_layers
        return lo <= layer <= hi

    def matches(self, kind: int, layer: int, n_layers: int,
                explicit_only: bool = False) -> bool:
        if explicit_only and self.is_default:
            return False
        if not self.matches_layer(layer, n_layers):
            return False
        if self.kinds is None:
            return kind in ALL_LAYER_MAT_KINDS
        return kind in self.kinds


def _parse_int(s: str, clause: str) -> int:
    try:
        return int(s)
    except ValueError:
        raise ValueError("quant rule %r: expected integer layer index, got %r"
                         % (clause, s))


def _parse_layer_spec(spec: str, clause: str) -> Tuple[int, int]:
    if ".." in spec:
        parts = spec.split("..", 1)
        if not parts[0] or not parts[1]:
            raise ValueError("quant rule %r: incomplete layer range %r"
                             % (clause, spec))
        return (_parse_int(parts[0], clause), _parse_int(parts[1], clause))
    idx = _parse_int(spec, clause)
    return (idx, idx)


class QuantPolicy:
    """Ordered list of QuantRule clauses with a base default precision."""

    def __init__(self, default_prec: str, rules: List[QuantRule]):
        self.default_prec = default_prec
        self.rules = list(rules)

    @property
    def is_active(self) -> bool:
        return bool(self.rules)

    @property
    def base_scheme(self) -> str:
        return "q8" if self.default_prec == "q8r" else self.default_prec

    def resolve(self, tid: int, layer: int, n_layers: int,
                n_enc_layers: int = 0) -> str:
        """Return the precision for a per-layer matrix kind."""
        kind = tid & 0xFF
        nl = n_enc_layers if (kind in ENC_KINDS and n_enc_layers > 0) else n_layers
        prec = self.default_prec
        for r in self.rules:
            if r.matches(kind, layer, nl, explicit_only=False):
                prec = r.prec
        return prec

    def resolve_explicit(self, tid: int, layer: int = 0,
                         n_layers: int = 1) -> Optional[str]:
        """Return precision only if a non-default rule explicitly matched."""
        kind = tid & 0xFF
        prec = None
        for r in self.rules:
            if r.matches(kind, layer, n_layers, explicit_only=True):
                prec = r.prec
        return prec

    def resolve_w13(self, layer: int, n_layers: int) -> Tuple[str, str, Optional[str]]:
        """Resolve (w1_prec, w3_prec, explicit_w13_prec) for a dense layer.

        If a rule targets `w13` later than `w1`/`w3`, `w13` overrides both.
        """
        p_w1 = self.default_prec
        p_w3 = self.default_prec
        p_w13 = None
        for r in self.rules:
            if not r.matches_layer(layer, n_layers):
                continue
            if r.kinds is None:
                p_w1 = r.prec
                p_w3 = r.prec
            else:
                if 0x14 in r.kinds:
                    p_w1 = r.prec
                    p_w3 = r.prec
                    p_w13 = r.prec
                if 0x12 in r.kinds:
                    p_w1 = r.prec
                if 0x13 in r.kinds:
                    p_w3 = r.prec
        return p_w1, p_w3, p_w13

    def resolve_head(self) -> Tuple[Optional[str], Optional[str]]:
        """Return (emb_prec, logits_prec) from explicit head/emb/logits rules."""
        emb = self.resolve_explicit(T_EMB_TARGET, 0, 1)
        logits = self.resolve_explicit(T_LOGITS_TARGET, 0, 1)
        return emb, logits

    def describe(self) -> str:
        if not self.rules:
            return self.default_prec
        return ", ".join(r.raw for r in self.rules)


def parse_quant_rules(specs: Iterable[str], default_scheme: str = "i16",
                      default_q8_row: bool = False) -> QuantPolicy:
    """Parse one or more comma-separated `--quant-rule` strings into a QuantPolicy."""
    base_default = "q8r" if (default_scheme == "q8" and default_q8_row) else default_scheme
    if base_default not in VALID_MAT_PRECS:
        raise ValueError("unknown base quant scheme %r" % base_default)
    rules: List[QuantRule] = []
    default_prec = base_default
    for spec in specs or ():
        for raw_clause in spec.split(","):
            clause = raw_clause.strip()
            if not clause:
                continue
            if "=" not in clause:
                raise ValueError("quant rule %r: expected TARGET=PREC" % clause)
            lhs, rhs = clause.split("=", 1)
            target = lhs.strip().lower()
            prec = rhs.strip().lower()
            if not target or not prec:
                raise ValueError("quant rule %r: empty target or precision" % clause)

            layer_range = None
            comp = target
            if target.startswith("layer:"):
                rest = target[len("layer:"):]
                m = _LAYER_SPEC_RE.match(rest)
                if not m:
                    raise ValueError(
                        "quant rule %r: invalid layer selector %r "
                        "(expected layer:<N>[..<M>][.<target>])" % (clause, target))
                lspec, comp = m.group(1), (m.group(2) or "all")
                layer_range = _parse_layer_spec(lspec, clause)

            is_default = (comp in ("default", "all") and layer_range is None)
            if comp in ("default", "all"):
                kinds = None
            else:
                kinds = TARGET_KINDS.get(comp)
                if kinds is None:
                    raise ValueError(
                        "quant rule %r: unknown target %r (known: default, all, "
                        "attn, ffn, lora, enc, cross, head, emb, logits, router, "
                        "qkv, wo, w1, w3, w13, w2, conv_in, conv_out, rwkv_*, "
                        "enc_*, cross_*, bicross_*, or layer:<N>[.<target>])"
                        % (clause, comp))
                if layer_range is not None and kinds & {T_EMB_TARGET, T_LOGITS_TARGET}:
                    raise ValueError(
                        "quant rule %r: layer selector does not apply to %r"
                        % (clause, comp))

            # Validate precision against target kind.
            is_head_only = kinds is not None and kinds <= {T_EMB_TARGET, T_LOGITS_TARGET}
            if is_head_only:
                if prec not in VALID_HEAD_PRECS:
                    raise ValueError(
                        "quant rule %r: precision %r not valid for %s (valid: %s)"
                        % (clause, prec, comp, ", ".join(VALID_HEAD_PRECS)))
                if comp in ("logits", "logits_tile") and prec == "q6":
                    raise ValueError(
                        "quant rule %r: q6 is only supported for tied head/emb "
                        "(use head=q6 or --head-q6)" % clause)
            else:
                if prec not in VALID_MAT_PRECS:
                    raise ValueError(
                        "quant rule %r: precision %r not valid for %s (valid: %s)"
                        % (clause, prec, comp, ", ".join(VALID_MAT_PRECS)))

            if is_default:
                default_prec = prec
            rules.append(QuantRule(
                raw=clause, target=target, prec=prec,
                kinds=kinds, layer_range=layer_range, is_default=is_default,
            ))
    return QuantPolicy(default_prec=default_prec, rules=rules)


def preset_rules(preset: str, arch: str = "dense") -> str:
    """Return the validated `--quant-rule` string for an architecture preset."""
    p = (preset or "").strip().lower()
    if p not in VALID_PRESETS:
        raise ValueError("unknown --quant-preset %r (valid: %s)"
                         % (preset, ", ".join(VALID_PRESETS)))
    a = (arch or "dense").strip().lower()
    if a == "rwkv7":
        if p == "light":
            return "default=q4,lora=q8r"
        return "default=q4,lora=q8r,attn=q8r,layer:0=q8r,layer:-1=q8r"
    if a == "marian":
        if p == "light":
            return "default=q4,cross=q8r"
        return "default=q4,cross=q8r,enc=q8r"
    # Dense Transformer, MoE, LFM2, BiCrossGate
    if p == "light":
        return "default=q4,layer:0=q8r,layer:-1=q8r"
    return "default=q4,attn=q8r,layer:0=q8r,layer:-1=q8r"


def q4_to_q8r_delta_bytes(rows: int, cols: int) -> int:
    """Net on-disk byte increase when upgrading a (rows, cols) matrix from q4 to q8r."""
    groups = (cols + 31) // 32
    q4_bytes = rows * (cols // 2) + 2 * rows * groups * 2
    q8r_bytes = rows * cols + rows * 4
    return max(0, q8r_bytes - q4_bytes)


def allocate_auto_budget(items, budget_extra_bytes: int):
    """Greedily upgrade sensitivity units from q4 to q8r within budget_extra_bytes.

    Each item is a dict:
        {
            "label": str,                  # human-readable name, e.g. "qkv.L0"
            "keys": [(tid, layer), ...],   # tensor (kind, layer) keys in this unit
            "err": float,                  # activation-weighted relative Q4 error
            "delta_bytes": int,            # net byte overhead of upgrading to q8r
            "must_q8r": bool,              # True if cols % 32 != 0 (cannot be q4)
            "score": float,                # priority score (higher = upgrade first)
        }
    Returns (selected_keys_set, used_bytes, chosen_items).
    """
    selected = set()
    chosen = []
    used = 0
    optional = []
    for it in items:
        if it.get("must_q8r"):
            selected.update(it["keys"])
            chosen.append(it)
            used += int(it["delta_bytes"])
        else:
            optional.append(it)
    optional.sort(key=lambda x: (x["score"], x["err"]), reverse=True)
    for it in optional:
        db = int(it["delta_bytes"])
        if used + db <= budget_extra_bytes:
            selected.update(it["keys"])
            chosen.append(it)
            used += db
    return selected, used, chosen


def format_auto_rules(selected_keys, kind_names, n_layers: int) -> str:
    """Compress a set of upgraded (kind, layer) keys into a `--quant-rule` string."""
    by_kind = {}
    for kind, layer in selected_keys:
        by_kind.setdefault(kind, set()).add(layer)
    clauses = ["default=q4"]
    for kind in sorted(by_kind):
        kname = kind_names.get(kind, "0x%02x" % kind)
        ls = sorted(by_kind[kind])
        if n_layers > 0 and len(ls) == n_layers:
            clauses.append("%s=q8r" % kname)
            continue
        # Compress contiguous layer runs into a..b ranges.
        i = 0
        while i < len(ls):
            j = i
            while j + 1 < len(ls) and ls[j + 1] == ls[j] + 1:
                j += 1
            if i == j:
                clauses.append("layer:%d.%s=q8r" % (ls[i], kname))
            else:
                clauses.append("layer:%d..%d.%s=q8r" % (ls[i], ls[j], kname))
            i = j + 1
    return ",".join(clauses)

