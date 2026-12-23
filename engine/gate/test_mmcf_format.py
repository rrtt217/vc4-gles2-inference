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
    # The DeepEmbed key and its three tensor kinds: the packer writes them from
    # this module and the reader switches on the numbers by hand, so a constant
    # that moves here without a matching `case` in model.cpp would produce a
    # container the engine refuses at the first tensor it cannot dispatch.
    out["de_key"] = (fmt.KEY_DEEPEMBED
                     if re.search(r"key == %d\b" % fmt.KEY_DEEPEMBED, src) else None)
    for name, kind in (("K_DE_S1", fmt.K_DE_S1), ("K_DE_S2", fmt.K_DE_S2),
                       ("K_DE_S0", fmt.K_DE_S0)):
        out[name] = kind if re.search(r"case 0x%02X:" % kind, src) else None
    out["haidass_key"] = (fmt.KEY_HAIDASS
                          if re.search(r"key == %d\b" % fmt.KEY_HAIDASS, src) else None)
    for name, kind in (("K_CANON_W", fmt.K_CANON_W), ("K_VALUE_MIX", fmt.K_VALUE_MIX),
                       ("K_HEAD_GATE", fmt.K_HEAD_GATE), ("K_NGRAM_PROJ", fmt.K_NGRAM_PROJ),
                       ("K_NGRAM_TABLE", fmt.K_NGRAM_TABLE), ("K_NGRAM_SCALE", fmt.K_NGRAM_SCALE),
                       ("K_NGRAM_BI_KEYS", fmt.K_NGRAM_BI_KEYS), ("K_NGRAM_BI_ROWS", fmt.K_NGRAM_BI_ROWS),
                       ("K_NGRAM_TRI_KEYS", fmt.K_NGRAM_TRI_KEYS), ("K_NGRAM_TRI_ROWS", fmt.K_NGRAM_TRI_ROWS)):
        out[name] = kind if re.search(r"case 0x%02X:" % kind, src) else None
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


def check_deepembed(path):
    """(ok, message) for an RWKV-7a DeepEmbed container (metadata key 24).

    The block has three parts inside the same container, and any partial
    declaration is refused rather than running a plain RWKV-7 channel mix
    (which is PPL 6574 where the checkpoint answers 7.30, docs/rwkv7.md):

      - key 24 declares the modulation and gives `tail_off` (4 KB-aligned);
      - kinds 0x2C/0x2D/0x2E carry the three projections, one f32 record each
        with rows = layers (vector groups, not per-layer matrices);
      - `[tail_off, file_size)` holds the embedded non-mmap `MMCFDE01` tail.

    Only the header, metadata, record table and the 64-byte tail header are
    read -- the 800 MB payload CRC is `mmcf_pack.py --verify` / `mmcf_dump.py
    --check`'s job.
    """
    with path.open("rb") as f:
        head = f.read(fmt.HEADER_SIZE)
        h = fmt.parse_header(head)
        f.seek(h.meta_off)
        md = f.read(h.meta_size)
        f.seek(h.data_off - h.n_tensors * h.rec_size)
        table = f.read(h.n_tensors * h.rec_size)
    key24 = None
    rwkv = False
    model = None
    p = 0
    while p + 8 <= len(md):
        k, _t, ln = struct.unpack_from("<HHI", md, p)
        body = md[p + 8:p + 8 + ln]
        if k == fmt.KEY_DEEPEMBED:
            key24 = body
        elif k == fmt.KEY_RWKV:
            rwkv = True
        elif k == 1 and ln >= 28:
            model = struct.unpack_from("<7i", body, 0)
        p += 8 + ln
    de_kinds = (fmt.K_DE_S1, fmt.K_DE_S2, fmt.K_DE_S0)
    recs = {}
    for i in range(h.n_tensors):
        rec = fmt.rec_unpack(table[i * h.rec_size:][:h.rec_size])
        if (rec[0] >> 14) == 0 and (rec[0] & 0xFF) in de_kinds:
            recs.setdefault(rec[0] & 0xFF, []).append(rec)
    if key24 is None:
        if recs:
            return False, "%s: deepembed tensor kind(s) %s without metadata key 24, so a " \
                          "reader would run a plain RWKV-7 channel mix over them" % (
                              path.name, ", ".join("0x%02X" % k for k in sorted(recs)))
        return True, ""
    if not rwkv:
        return False, "%s: metadata key 24 in a container with no RWKV-7 metadata " \
                      "(key 16); nothing would apply the modulation" % path.name
    if not model:
        return False, "%s: metadata key 24 but no model metadata (key 1)" % path.name
    dim, hidden, layers, _heads, _kv, vocab, _seq = model
    try:
        de = fmt.parse_de_meta(key24)
    except ValueError as e:
        return False, "%s: %s" % (path.name, e)
    # The key's own arithmetic -- each of these is a refusal in model.cpp too,
    # so a container that reaches the engine is not discovered here first.
    if de["version"] != fmt.DE_VERSION:
        return False, "%s: deepembed version %d is unknown (%d = the merged table in the " \
                      "embedded tail)" % (path.name, de["version"], fmt.DE_VERSION)
    if de["dtype"] not in fmt.DE_DTYPE_NAMES:
        return False, "%s: deepembed storage %d is unknown (1 bf16, 2 q8-row, 3 q8-g32, " \
                      "4 q4-g32)" % (path.name, de["dtype"])
    if de["rank"] <= 0 or de["de_dim"] != de["rank"] * de["rank"]:
        return False, "%s: deepembed rank %d and de_dim %d do not agree (de_dim = " \
                      "rank*rank)" % (path.name, de["rank"], de["de_dim"])
    if de["vocab"] != vocab:
        return False, "%s: the deepembed table has %d rows but the vocabulary is %d" % (
            path.name, de["vocab"], vocab)
    if not (de["merged"] and de["tail"]):
        return False, "%s: deepembed flags say merged=%s tail=%s; the engine reads only " \
                      "the merged table in the embedded non-mmap tail" % (
                          path.name, de["merged"], de["tail"])
    size = path.stat().st_size
    tail_off = de["tail_off"]
    if tail_off < h.data_off or tail_off >= size or (tail_off % fmt.DE_RECORD_ALIGN) != 0:
        return False, "%s: deepembed tail_off %d is invalid (data_off %d, size %d)" % (
            path.name, tail_off, h.data_off, size)
    for i in range(h.n_tensors):
        _tid, _dt, _fl, _gr, _rw, _cl, off, blen, _crc, _sc, _aux = \
            fmt.rec_unpack(table[i * h.rec_size:][:h.rec_size])
        if h.data_off + off + blen > tail_off:
            return False, "%s: tensor %d (%d + %d + %d) overlaps deepembed tail @%d" % (
                path.name, i, h.data_off, off, blen, tail_off)
    grouped = de["dtype"] in (fmt.DE_DTYPE_Q8_G32, fmt.DE_DTYPE_Q4_G32)
    if grouped != (de["group"] > 0) or (grouped and de["de_dim"] % de["group"]):
        return False, "%s: deepembed storage %s with group %d (%s)" % (
            path.name, fmt.DE_DTYPE_NAMES[de["dtype"]], de["group"],
            "de_dim must be a multiple of it" if grouped else "a per-row scale takes 0")
    # The three projections: one f32 record each, rows = layers.
    for kind, (name, cols) in ((fmt.K_DE_S1, ("s1", dim * de["rank"])),
                               (fmt.K_DE_S2, ("s2", hidden * de["rank"])),
                               (fmt.K_DE_S0, ("s0", hidden))):
        got = recs.get(kind)
        if not got:
            return False, "%s: key 24 declares a DeepEmbed channel mix but the 0x%02X " \
                          "(%s) record is missing" % (path.name, kind, name)
        if len(got) != 1:
            return False, "%s: %d records of kind 0x%02X (%s); the block reads one with " \
                          "rows = layers" % (path.name, len(got), kind, name)
        _tid, dt, _flags, _group, rows, got_cols, _off, blen, _crc, _scale, _aux = got[0]
        if dt != fmt.DT_F32 or rows != layers or got_cols != cols or blen != rows * cols * 4:
            return False, "%s: deepembed %s is dtype %d %dx%d (%d B); the block wants f32 " \
                          "%dx%d" % (path.name, name, dt, rows, got_cols, blen, layers, cols)
    # The embedded non-mmap tail at tail_off.
    if tail_off + fmt.DE_HEADER_SIZE > size:
        return False, "%s: truncated before deepembed tail header @%d" % (path.name, tail_off)
    try:
        with path.open("rb") as f:
            f.seek(tail_off)
            sh = fmt.parse_de_header(f.read(fmt.DE_HEADER_SIZE))
    except ValueError as e:
        return False, "%s: %s" % (path.name, e)
    for field in ("version", "dtype", "rank", "vocab", "de_dim", "group"):
        if sh[field] != de[field]:
            return False, "%s: tail %s is %d, key 24 says %d" % (
                path.name, field, sh[field], de[field])
    if sh["layers"] != layers:
        return False, "%s: tail layers is %d, the container has %d" % (
            path.name, sh["layers"], layers)
    row = fmt.de_payload_bytes(sh["dtype"], sh["de_dim"]) * layers
    want_scale = fmt.de_scale_bytes(sh["dtype"], sh["de_dim"], sh["group"], layers)
    inline = (sh["scale_off"] == 0 and sh["scale_bytes"] > 0)
    need_rec = row + (sh["scale_bytes"] if inline else 0)
    if need_rec > sh["record_bytes"] or want_scale != sh["scale_bytes"]:
        return False, "%s: the deepembed tail's record layout does not match its own header" % path.name
    if sh["payload_off"] < fmt.DE_HEADER_SIZE or (sh["payload_off"] % fmt.DE_RECORD_ALIGN) != 0:
        return False, "%s: invalid deepembed tail payload offset" % path.name
    if not inline and sh["scale_bytes"] > 0 and sh["scale_off"] < fmt.DE_HEADER_SIZE:
        return False, "%s: invalid deepembed tail scale offset" % path.name
    scale_end = (sh["scale_off"] + sh["vocab"] * sh["scale_bytes"]) if (sh["scale_off"] and sh["scale_bytes"]) else 0
    need = tail_off + max(sh["payload_off"] + sh["vocab"] * sh["record_bytes"], scale_end)
    if size < need or h.file_size != size:
        return False, "%s: truncated deepembed tail (%d B, header %d, needs %d)" % (
            path.name, size, h.file_size, need)
    return True, "  deepembed %-46s key24, %s, rank %d, %d layers, tail @%d" % (
        path.name, fmt.DE_DTYPE_NAMES[de["dtype"]], de["rank"], layers, tail_off)


def check_haidass(path):
    """(ok, message) for a Haidass 2.0 container (metadata key 25)."""
    with path.open("rb") as f:
        head = f.read(fmt.HEADER_SIZE)
        h = fmt.parse_header(head)
        f.seek(h.meta_off)
        md = f.read(h.meta_size)
        f.seek(h.data_off - h.n_tensors * h.rec_size)
        table = f.read(h.n_tensors * h.rec_size)
    key25 = None
    layers = 0
    p = 0
    while p + 8 <= len(md):
        k, _t, ln = struct.unpack_from("<HHI", md, p)
        if k == fmt.KEY_HAIDASS:
            key25 = md[p + 8:p + 8 + ln]
        elif k == 1 and ln >= 28:
            layers = struct.unpack_from("<7i", md, p + 8)[2]
        p += 8 + ln
    recs = {}
    for i in range(h.n_tensors):
        tid = fmt.rec_unpack(table[i * h.rec_size:][:h.rec_size])[0]
        if (tid >> 14) == 0 and (tid & 0xFF) in fmt.HAIDASS_KINDS:
            recs.setdefault(tid & 0xFF, set()).add((tid >> 8) & 0x3F)
    if key25 is None:
        if recs:
            return False, "%s: haidass tensor kind(s) %s without metadata key 25" % (
                path.name, ", ".join("0x%02X" % k for k in sorted(recs)))
        return True, ""
    try:
        hd = fmt.parse_haidass_meta(key25)
    except ValueError as e:
        return False, "%s: %s" % (path.name, e)
    if hd["version"] != fmt.HAIDASS_VERSION:
        return False, "%s: haidass version %d is unknown" % (path.name, hd["version"])
    if hd["canon"] and len(recs.get(fmt.K_CANON_W, ())) != layers:
        return False, "%s: key 25 declares canon but found %d/%d records" % (
            path.name, len(recs.get(fmt.K_CANON_W, ())), layers)
    if hd["value_residual"] and fmt.K_VALUE_MIX not in recs:
        return False, "%s: key 25 declares value_residual without 0x40" % path.name
    if hd["head_gate"] and len(recs.get(fmt.K_HEAD_GATE, ())) != layers:
        return False, "%s: key 25 declares head_gate but found %d/%d records" % (
            path.name, len(recs.get(fmt.K_HEAD_GATE, ())), layers)
    if hd["ngram"]:
        need = [fmt.K_NGRAM_PROJ, fmt.K_NGRAM_TABLE,
                fmt.K_NGRAM_BI_KEYS, fmt.K_NGRAM_BI_ROWS,
                fmt.K_NGRAM_TRI_KEYS, fmt.K_NGRAM_TRI_ROWS]
        if hd["ngram_table_dtype"] in (fmt.HAIDASS_NG_I16, fmt.HAIDASS_NG_Q8):
            need.append(fmt.K_NGRAM_SCALE)
        missing = [k for k in need if k not in recs]
        if missing:
            return False, "%s: key 25 declares ngram but missing %s" % (
                path.name, ", ".join("0x%02X" % k for k in missing))
    return True, "  haidass %-48s key25, rope_dim %d, %d layers" % (
        path.name, hd["rope_dim"], layers)


def check_deepembed_refusals():
    """Unit-test embedded-tail DeepEmbed validation and refusal cases."""
    import tempfile
    import zlib

    dim, hidden, layers, heads, kv, vocab, seq = 4, 8, 1, 1, 1, 2, 16

    def build_synth(dtype=fmt.DE_DTYPE_Q8_ROW, group=0, rank=2, de_dim=4,
                    drop_kinds=(), drop_key24=False, old_key24=False,
                    bad_tail_off=None, bad_magic=False, truncate_tail=0,
                    overlap_tensor=False, shrink_inline_rec=False):
        rec_bytes, scale_bytes, scale_off, payload_off, tail_size = \
            fmt.de_tail_layout(dtype, de_dim, group, layers, vocab)
        if shrink_inline_rec:
            rec_bytes = fmt.de_payload_bytes(dtype, de_dim) * layers
        md = (fmt.tlv(1, 1, struct.pack("<7i", dim, hidden, layers, heads, kv, vocab, seq)) +
              fmt.tlv(16, 1, fmt.pack_rwkv_meta(arch=1, head_size=4, flags=0, norm_eps=1e-5,
                                                r_w=2, r_a=2, r_v=2, r_g=0)))
        recs = []
        for kind, cols in ((fmt.K_DE_S1, dim * rank),
                           (fmt.K_DE_S2, hidden * rank),
                           (fmt.K_DE_S0, hidden)):
            if kind in drop_kinds:
                continue
            recs.append((kind, fmt.DT_F32, layers, cols, b"\0" * (layers * cols * 4)))
        if overlap_tensor:
            recs.append((0x11, fmt.DT_F32, 1, 4, b"\0" * 16))
        rsize = fmt.rec_size(fmt.VERSION_RWKV7)
        key24_pos = len(md)
        if not drop_key24:
            if old_key24:
                md += fmt.tlv(fmt.KEY_DEEPEMBED, 1, struct.pack(
                    "<BBBBHHII", fmt.DE_VERSION, dtype, rank,
                    fmt.DE_FLAG_MERGED | fmt.DE_FLAG_TAIL, group, 0, de_dim, vocab))
            else:
                md += fmt.tlv(fmt.KEY_DEEPEMBED, 1, fmt.pack_de_meta(
                    version=fmt.DE_VERSION, dtype=dtype, rank=rank,
                    flags=fmt.DE_FLAG_MERGED | fmt.DE_FLAG_TAIL,
                    group=group, de_dim=de_dim, vocab=vocab, tail_off=0))
        meta_off = fmt.HEADER_SIZE
        table_off = (meta_off + len(md) + 15) // 16 * 16
        data_off = table_off + len(recs) * rsize
        data = bytearray()
        table = bytearray()
        for tid, dt, rows, cols, payload in recs:
            while (data_off + len(data)) % 16:
                data.append(0)
            off = len(data)
            data += payload
            table += fmt.pack_rec(tid, dt, 0, 0, rows, cols, off, len(payload),
                                  fmt.crc32(payload), 0.0, size=rsize)
        regular_end = data_off + len(data)
        tail_off = (-(-regular_end // fmt.DE_RECORD_ALIGN) * fmt.DE_RECORD_ALIGN
                    if bad_tail_off is None else bad_tail_off)
        if not drop_key24 and not old_key24:
            patched = fmt.tlv(fmt.KEY_DEEPEMBED, 1, fmt.pack_de_meta(
                version=fmt.DE_VERSION, dtype=dtype, rank=rank,
                flags=fmt.DE_FLAG_MERGED | fmt.DE_FLAG_TAIL,
                group=group, de_dim=de_dim, vocab=vocab, tail_off=tail_off))
            md = md[:key24_pos] + patched + md[key24_pos + len(patched):]
        actual_tail_start = (-(-regular_end // fmt.DE_RECORD_ALIGN) * fmt.DE_RECORD_ALIGN)
        if overlap_tensor:
            # Force the last tensor record's offset past tail_off.
            last = bytearray(table[-rsize:])
            struct.pack_into("<Q", last, 14, (tail_off - data_off) + 16)
            table[-rsize:] = last
        tail_total = payload_off + vocab * rec_bytes
        file_size = (regular_end if drop_key24 else actual_tail_start + tail_total - truncate_tail)
        body = fmt.MAGIC + struct.pack("<HHIIIIQQ", fmt.VERSION_RWKV7, fmt.HEADER_SIZE,
                                       len(recs), 0, meta_off, len(md), data_off, file_size)
        head = (body + struct.pack("<I", fmt.crc32(body))).ljust(fmt.HEADER_SIZE, b"\0")
        out = bytearray(head)
        out += md
        out += b"\0" * (table_off - len(out))
        out += table
        out += data
        if not drop_key24:
            out += b"\0" * (actual_tail_start - len(out))
            pay = b"\0" * (vocab * rec_bytes)
            de_hdr = fmt.pack_de_header(
                fmt.DE_VERSION, dtype, rank, vocab, layers, de_dim, group,
                rec_bytes, payload_off, scale_off, scale_bytes,
                zlib.crc32(pay) & 0xFFFFFFFF)
            if bad_magic:
                de_hdr = b"BADMAGIC" + de_hdr[8:]
            tail = bytearray(de_hdr)
            tail += b"\0" * (payload_off - len(tail))
            tail += pay
            if truncate_tail:
                tail = tail[:-truncate_tail]
            out += tail
        return bytes(out)

    errs = []
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "valid.mmcf"
        p.write_bytes(build_synth())
        ok, msg = check_deepembed(p)
        if not ok:
            errs.append("valid embedded-tail container rejected: %s" % msg)
        pq4 = Path(td) / "valid_q4g32_inline.mmcf"
        pq4.write_bytes(build_synth(dtype=fmt.DE_DTYPE_Q4_G32, group=32, rank=8, de_dim=64))
        ok4, msg4 = check_deepembed(pq4)
        if not ok4:
            errs.append("valid inline q4-g32 tail container rejected: %s" % msg4)
        cases = [
            ("old_key24", dict(old_key24=True)),
            ("bad_tail_magic", dict(bad_magic=True)),
            ("truncated_tail", dict(truncate_tail=64)),
            ("unaligned_tail_off", dict(bad_tail_off=4096 + 16)),
            ("overlap_tensor", dict(overlap_tensor=True)),
            ("missing_s0", dict(drop_kinds=(fmt.K_DE_S0,))),
            ("kinds_without_key24", dict(drop_key24=True)),
            ("inline_rec_too_small", dict(dtype=fmt.DE_DTYPE_Q4_G32, group=32, rank=8,
                                          de_dim=64, shrink_inline_rec=True)),
        ]
        for label, kw in cases:
            cp = Path(td) / (label + ".mmcf")
            cp.write_bytes(build_synth(**kw))
            ok, _msg = check_deepembed(cp)
            if ok:
                errs.append("deepembed negative case %s was accepted" % label)
    return (not errs), errs


def check_cpp():
    """(ok, messages) comparing the module's constants with model.cpp's.

    The four layout constants are read out of the source and compared; the
    DeepEmbed key and kinds are a presence check (does the reader still switch
    on the number the packer writes?), which is what the `missing` line reports.
    """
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

    # ... but `build()` refuses to write that default silently: the completion
    # path would start on raw text while chat starts on <|im_start|>.
    def refuses(label, vocab=mm3_vocab, **kw):
        try:
            pack.check_completion_bos(mkargs(**kw), pack.specials_from(
                b"", vocab, mkargs(**kw)), {})
        except SystemExit:
            return
        errs.append("%s: accepted a container whose completion and chat paths "
                    "start on different tokens" % label)

    def accepts(label, vocab=mm3_vocab, **kw):
        meta = kw.pop("meta", {})
        try:
            pack.check_completion_bos(mkargs(**kw), pack.specials_from(
                b"", vocab, mkargs(**kw), meta=meta or None), meta)
        except SystemExit as exc:
            errs.append("%s: refused (%s)" % (label, str(exc).splitlines()[0]))
        return

    refuses("bos.completion_bos.chatml", template="chatml")
    refuses("bos.completion_bos.qwen", template="qwen")
    accepts("bos.explicit_none", template="chatml", bos=-1)
    accepts("bos.explicit_marker", template="chatml", bos=1)
    accepts("bos.minimind3_derives_it", template="minimind3")
    accepts("bos.no_chat", template="chatml", chat=False)
    accepts("bos.rwkv", template="chatml", meta={"rwkv": {"arch": 7}})
    accepts("bos.encdec", template="chatml", meta={"encdec": {"enc_layers": 2}})
    # A vocabulary with no <|im_start|> has nothing to state: MiniYuanYuan's
    # flat vocabulary is packed with --chat and no --bos.
    accepts("bos.no_marker_in_vocab", vocab=["<s>", "</s>", "hello"],
            template="qwen")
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
        if ok:
            ok, msg = check_deepembed(path)
            if not ok:
                print("FAIL  " + msg)
                bad += 1
            elif msg:
                print(msg)
        if ok:
            ok, msg = check_haidass(path)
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

    ok, msgs = check_deepembed_refusals()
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
