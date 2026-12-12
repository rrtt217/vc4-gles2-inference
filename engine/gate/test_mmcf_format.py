#!/usr/bin/env python3
"""The MMCF layout as the Python tools see it: round trips, and agreement with C++.

`engine/tools/mmcf_format.py` is now the only copy of the layout in the toolchain
(before 2026-11-14 three tools each carried their own magic, record size, `struct`
formats, TLV helper and dtype table -- and the dtype table had already drifted,
which is how P1-3 found q6 missing from one copy).  This proves the module two
ways:

  1. **round trip**: for every container under `models/`, the 64-byte header and
     the whole tensor-record table are parsed and rebuilt byte for byte.  A field
     the tools disagree about (dtype, the v2 reserved bytes, v3's `aux`) shows up
     here instead of as "the dump tool prints something odd for one model".
  2. **cross-language**: the magic, the header size and both record sizes match
     what `engine/src/core/model.cpp` reads.  Nothing else checks that the packer and
     the engine agree on the layout, and a packer that writes 64-byte records
     where the engine reads 48 produces a container nobody can load.

Reads headers and record tables only -- no weights, no GPU, no model.
"""

import os
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "engine/tools"))

import mmcf_format as fmt  # noqa: E402
import mmcf_quant as qrules  # noqa: E402


def containers():
    """Every container in the store; `MMCF_MODELS` overrides it (the board's gate
    tree has no models/, the runtime has them)."""
    base = os.environ.get("MMCF_MODELS")
    root = Path(base).expanduser().resolve() if base else (ROOT / "models")
    return sorted(root.rglob("*.mmcf"))


def cpp_constants():
    """The layout as `engine/src/core/model.cpp` reads it (names checked 2026-11-14)."""
    src = (ROOT / "engine/src/core/model.cpp").read_text(encoding="utf-8", errors="replace")
    out = {}
    for name in ("MMCF_REC_V2", "MMCF_REC_V3"):
        m = re.search(r"\b%s\s*=\s*(\d+)" % name, src)
        out[name] = int(m.group(1)) if m else None
    # `if (magic != 0x46434D4DU) ... // "MMCF"`
    m = re.search(r"!=\s*(0x[0-9A-Fa-f]{8})U?[^\n]*\"MMCF\"", src)
    out["magic"] = int(m.group(1), 16) if m else None
    # `if (rd16(h + 6) != 64)` -- the header-size field the reader insists on
    m = re.search(r"rd16\(h \+ 6\) != (\d+)", src)
    out["header_size"] = int(m.group(1)) if m else None
    return out


def check_container(path):
    """(ok, message) for one container."""
    rel = path.relative_to(ROOT) if ROOT in path.parents else path.name
    with path.open("rb") as f:
        head = f.read(fmt.HEADER_SIZE)
        try:
            h = fmt.parse_header(head)
        except ValueError as e:
            return False, "%s: %s" % (rel, e)
        # Only the header and the record table are read: a 200 MB MoE container
        # must not be slurped to check 64-byte records.
        f.seek(h.data_off - h.n_tensors * h.rec_size)
        table = f.read(h.n_tensors * h.rec_size)
    if h.pack() != head[:h.header_size]:
        return False, "%s: the header does not survive a parse/rebuild" % rel
    broken = 0
    for i in range(h.n_tensors):
        rec = table[i * h.rec_size:][:h.rec_size]
        if len(rec) < h.rec_size or fmt.pack_rec(*fmt.rec_unpack(rec), size=h.rec_size) != rec:
            broken += 1
    if broken:
        return False, "%s: %d of %d records do not survive a parse/rebuild" % (
            rel, broken, h.n_tensors)
    return True, "ok    %-52s v%d  %3d records" % (rel, h.version, h.n_tensors)


def check_alias(path):
    """(ok, message) for a container whose records share one blob.

    Aliasing is legal (`off` is per record and the reader only bounds-checks it)
    and a block with an FFN shared by layer pairs depends on it, but nothing else
    in the gate would notice a file that aliases *wrongly*: every record still
    carries the right id, shape and scale, and each CRC still matches its own
    bytes.  Two invariants are checkable from the table alone:

    - every offset is 16-byte aligned (the same rule a non-aliased record keeps),
      so a shared blob lands where the reader's copy path expects it;
    - two records with the same offset and length decode to the same kind of
      body, which catches an embedding aliased onto a matrix (both are bytes, so
      a CRC check cannot tell).
    """
    with path.open("rb") as f:
        head = f.read(fmt.HEADER_SIZE)
        h = fmt.parse_header(head)
        f.seek(h.data_off - h.n_tensors * h.rec_size)
        table = f.read(h.n_tensors * h.rec_size)
    by_off = {}
    for i in range(h.n_tensors):
        tid, dt, _flags, _group, _rows, _cols, off, blen, _crc, _scale, _aux = \
            fmt.rec_unpack(table[i * h.rec_size:][:h.rec_size])
        if off % 16:
            return False, "%s: record %d's offset %d is not 16-byte aligned" % (
                path.name, i, off)
        by_off.setdefault((off, blen), []).append((tid, dt))
    shared = {k: v for k, v in by_off.items() if len(v) > 1}
    for (_off, _blen), recs in shared.items():
        kinds = {tid & 0xFF for tid, _dt in recs}
        dts = {dt for _tid, dt in recs}
        if len(dts) > 1:
            return False, "%s: one blob is read as dtypes %s" % (path.name, sorted(dts))
        # A per-layer kind may only share with the same per-layer kind (a shared
        # FFN group at w1[l0]/w1[l1] is the intended case); anything else means
        # two different tensors were collapsed into one.
        per_layer = {k for k in kinds if k in fmt.PER_LAYER_KINDS}
        if per_layer and kinds - per_layer:
            return False, "%s: a per-layer matrix shares its blob with kind(s) %s" % (
                path.name, sorted(kinds - per_layer))
    return True, "  alias %-52s %d shared blob(s)" % (path.name, len(shared))


def check_bicross(path):
    """(ok, message) for a BiCrossGate FFN container (metadata key 23).

    The block is declared by a key and carried by two tensor kinds, and neither
    half alone is enough: the kinds without the key would run a SwiGLU over the
    w1/w2 slots and answer nonsense, and the key without the kinds has no `q` or
    `gate_proj` to read.  So a file that has one must have the other, and both
    kinds must cover every layer.

    Only the header, the metadata and the record table are read: a 200 MB MoE
    container must not be slurped to check 64-byte records (the first version of
    this did, and the gate went from seconds to minutes).
    """
    with path.open("rb") as f:
        head = f.read(fmt.HEADER_SIZE)
        h = fmt.parse_header(head)
        f.seek(h.meta_off)
        md = f.read(h.meta_size)
        f.seek(h.data_off - h.n_tensors * h.rec_size)
        table = f.read(h.n_tensors * h.rec_size)
    key23 = False
    layers = 0
    p = 0
    while p + 8 <= len(md):
        k, _t, ln = struct.unpack_from("<HHI", md, p)
        if k == 23:
            key23 = True
        elif k == 1 and ln >= 28:
            layers = struct.unpack_from("<7i", md, p + 8)[2]
        p += 8 + ln
    ks = {}
    for i in range(h.n_tensors):
        tid = fmt.rec_unpack(table[i * h.rec_size:][:h.rec_size])[0]
        if (tid >> 14) == 0:
            ks.setdefault(tid & 0xFF, set()).add((tid >> 8) & 0x3F)
    q, g = ks.get(0x3D, set()), ks.get(0x3E, set())
    if key23 and not (q and g):
        return False, "%s: key 23 declares a BiCrossGate FFN but the 0x3D/0x3E " \
                      "records are %s/%s" % (path.name, sorted(q), sorted(g))
    if not key23 and (q or g):
        return False, "%s: bicross tensor kinds without key 23, so a reader would " \
                      "run a SwiGLU over them" % path.name
    if key23 and layers and (len(q) != layers or len(g) != layers):
        return False, "%s: key 23 over %d layers but %d/%d bicross matrices" % (
            path.name, layers, len(q), len(g))
    if key23:
        return True, "  bicross %-48s key23, %d layers" % (path.name, len(q))
    return True, ""


def check_cpp():
    """(ok, messages) comparing the module's constants with model.cpp's."""
    cpp = cpp_constants()
    missing = [k for k, v in cpp.items() if v is None]
    if missing:
        return False, ["could not read %s out of engine/src/core/model.cpp" % ", ".join(missing)]
    checks = (("the magic", cpp["magic"], struct.unpack("<I", fmt.MAGIC)[0]),
              ("MMCF_REC_V2", cpp["MMCF_REC_V2"], fmt.REC_SIZE_V2),
              ("MMCF_REC_V3", cpp["MMCF_REC_V3"], fmt.REC_SIZE_V3),
              ("the header size", cpp["header_size"], fmt.HEADER_SIZE))
    bad = ["model.cpp's %s is %s, mmcf_format.py's is %s" % (n, got, want)
           for n, got, want in checks if got != want]
    return (not bad), bad


def check_quant_rules():
    """(ok, messages) unit-testing mmcf_quant.py (stdlib-only)."""
    errs = []

    def eq(label, got, want):
        if got != want:
            errs.append("quant_rules %s: got %r, want %r" % (label, got, want))

    # Empty rules preserve legacy defaults.
    p = qrules.parse_quant_rules([], default_scheme="q8", default_q8_row=True)
    eq("empty.active", p.is_active, False)
    eq("empty.qkv", p.resolve(0x10, 0, 12), "q8r")
    eq("empty.head", p.resolve_head(), (None, None))

    # Order-sensitive precedence + negative layer indexing + ranges.
    p = qrules.parse_quant_rules(
        ["default=q4,attn=q8r,layer:0=i16,layer:-1.ffn=q8r,layer:2..3.w2=q8"],
        default_scheme="i16")
    eq("mix.base", p.base_scheme, "q4")
    eq("mix.L0.qkv", p.resolve(0x10, 0, 12), "i16")
    eq("mix.L0.w1", p.resolve(0x12, 0, 12), "i16")
    eq("mix.L1.qkv", p.resolve(0x10, 1, 12), "q8r")
    eq("mix.L1.w1", p.resolve(0x12, 1, 12), "q4")
    eq("mix.L2.w2", p.resolve(0x15, 2, 12), "q8")
    eq("mix.L3.w2", p.resolve(0x15, 3, 12), "q8")
    eq("mix.L4.w2", p.resolve(0x15, 4, 12), "q4")
    eq("mix.L11.w1", p.resolve(0x12, 11, 12), "q8r")
    eq("mix.L11.qkv", p.resolve(0x10, 11, 12), "q8r")
    eq("mix.router.explicit", p.resolve_explicit(0x16, 0, 12), None)

    # RWKV lora + head/logits rules + w1/w3 mismatch detection.
    p2 = qrules.parse_quant_rules(
        ["default=q4,lora=q8r,head=q4,logits=q8r,layer:0.w1=q8r,router=q8r"],
        default_scheme="q4")
    eq("rwkv.w1_lora", p2.resolve(0x24, 5, 12), "q8r")
    eq("rwkv.g2_lora", p2.resolve(0x2B, 5, 12), "q8r")
    eq("head.pair", p2.resolve_head(), ("q4", "q8r"))
    eq("w13.L0", p2.resolve_w13(0, 12)[:2], ("q8r", "q4"))
    eq("w13.L1", p2.resolve_w13(1, 12)[:2], ("q4", "q4"))
    eq("router.explicit", p2.resolve_explicit(0x16, 0, 12), "q8r")

    # Invalid rules must raise ValueError.
    for bad_spec in ("bogus=q4", "attn=fp16", "layer:0.head=q4",
                     "logits=q6", "layer:x=q4", "no_equals"):
        try:
            qrules.parse_quant_rules([bad_spec])
            errs.append("quant_rules should reject %r" % bad_spec)
        except ValueError:
            pass

    # Presets + auto-budget allocator + rule compression.
    eq("preset.dense.bal", qrules.preset_rules("balanced", "dense"),
       "default=q4,attn=q8r,layer:0=q8r,layer:-1=q8r")
    eq("preset.rwkv.light", qrules.preset_rules("light", "rwkv7"),
       "default=q4,lora=q8r")
    items = [
        {"label": "must", "keys": [(0x10, 0)], "err": 1.0, "delta_bytes": 100, "must_q8r": True, "score": 1.0},
        {"label": "hi",   "keys": [(0x11, 0)], "err": 0.2, "delta_bytes": 200, "must_q8r": False, "score": 10.0},
        {"label": "mid",  "keys": [(0x11, 1)], "err": 0.1, "delta_bytes": 200, "must_q8r": False, "score": 5.0},
        {"label": "big",  "keys": [(0x12, 0)], "err": 0.3, "delta_bytes": 500, "must_q8r": False, "score": 2.0},
    ]
    sel, used, _ = qrules.allocate_auto_budget(items, budget_extra_bytes=550)
    eq("auto.used", used, 500)
    eq("auto.sel", sel, {(0x10, 0), (0x11, 0), (0x11, 1)})
    eq("auto.fmt", qrules.format_auto_rules(sel, fmt.KINDS, n_layers=2),
       "default=q4,layer:0.qkv=q8r,wo=q8r")
    return (not errs), errs


def check_specials():
    """Verify specials_from() defaults for RWKV-7, MiniMind3, ChatML, and CLI overrides."""
    import types
    import mmcf_pack as pack
    errs = []

    def eq(label, got, want):
        if got != want:
            errs.append("%s: got %r, want %r" % (label, got, want))

    def mkargs(**kw):
        d = dict(template="chatml", chat=True, bos=None, eos=None, stop=None)
        d.update(kw)
        return types.SimpleNamespace(**d)

    # RWKV-7 World vocab: id 0 = EOT/BOS, id 261 = "\n\n" (G1 chat EOT).
    rwkv_vocab = [""] * 262
    rwkv_vocab[0] = "<|rwkv_tokenizer_end_of_text|>"
    rwkv_vocab[261] = "\n\n"
    eq("rwkv.chat", pack.specials_from(b"", rwkv_vocab, mkargs(chat=True), meta={"rwkv": {"arch": 7}}),
       (0, 0, 261, -1, -1, -1))
    eq("rwkv.completion", pack.specials_from(b"", rwkv_vocab, mkargs(chat=False), meta={"rwkv": {"arch": 7}}),
       (0, 0, -1, -1, -1, -1))
    eq("rwkv.override", pack.specials_from(b"", rwkv_vocab, mkargs(bos=5, eos=6, stop=7), meta={"rwkv": {"arch": 7}}),
       (5, 6, 7, -1, -1, -1))

    # MiniMind3: <|im_start|> (id 1) is preserved as BOS; key 10 add_bos=0 handles chat.
    mm3_vocab = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    eq("mm3.default", pack.specials_from(b"", mm3_vocab, mkargs(template="minimind3")),
       (1, 0, 2, 0, -1, 1))

    # Qwen/generic chatml: keeps bos=-1 unless explicitly passed.
    eq("chatml.default", pack.specials_from(b"", mm3_vocab, mkargs(template="chatml")),
       (-1, 0, 2, 0, -1, 1))
    eq("chatml.override", pack.specials_from(b"", mm3_vocab, mkargs(template="chatml", bos=1)),
       (1, 0, 2, 0, -1, 1))
    return (not errs), errs


def main() -> int:
    bad = 0
    files = containers()
    if not files:
        print("SKIP  no containers (set MMCF_MODELS to a store; the C++ constants are "
              "still checked below)")
    for path in files:
        ok, msg = check_container(path)
        print(("ok    " if ok else "FAIL  ") + msg if not ok else "  " + msg)
        bad += 0 if ok else 1
        if ok:
            ok, msg = check_alias(path)
            if not ok:
                print("FAIL  " + msg)
                bad += 1
        if ok:
            ok, msg = check_bicross(path)
            if not ok:
                print("FAIL  " + msg)
                bad += 1
            elif msg:
                print(msg)

    ok, msgs = check_cpp()
    for m in msgs:
        print("FAIL  " + m)
    bad += 0 if ok else 1

    ok, msgs = check_quant_rules()
    for m in msgs:
        print("FAIL  " + m)
    bad += 0 if ok else 1

    ok, msgs = check_specials()
    for m in msgs:
        print("FAIL  " + m)
    bad += 0 if ok else 1

    if bad:
        return 1
    print("mmcf format: ok (%d containers round-tripped, C++ constants and quant rules agree)"
          % len(files) if files else "mmcf format: ok (no store here; C++ constants and quant rules agree)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
