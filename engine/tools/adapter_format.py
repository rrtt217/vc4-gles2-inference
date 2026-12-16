#!/usr/bin/env python3
"""The MMAD v1 adapter container layout, in one stdlib-only module.

MMAD is a separate single file next to a frozen MMCF base container.  It
carries one kind of adapter selected by the fixed header's ``adapter_type``:

  1 = rwkv_state   RWKV-7 / RWKV-7a recurrent state (WKV matrix + token shifts)
  2 = lora         low-rank adapters for linear projections

The layout is little-endian, no implicit padding:

  0..63       header (64 B, ``HEADER_FMT`` below)
  64..       metadata TLV block (``meta_size`` bytes, 4-byte aligned)
  then       48-byte tensor records (the MMCF v2 record layout)
  align16    tensor data area (16-byte aligned; record offsets are relative here)

Metadata entries reuse MMCF's ``<HHI>`` TLV framing with type 1 raw bytes.  The
common keys are geometry (1), name (2), base model (3) and the content FNV-1a
64 hash (4); the type-specific keys are 10 for RWKV state and 20/21 for LoRA.
The exact field list and payload layouts are documented in
``docs/adapter-format.md``.
"""

import os
import struct
import sys
import zlib

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from mmcf_format import pack_rec, rec_unpack, tlv  # noqa: E402

MAGIC = b"MMAD"
VERSION = 1
HEADER_SIZE = 64
REC_SIZE = 48
HEADER_FMT = "<4sHHHHIIIQQI20s"
HEADER_CRC_OFF = 40
HEADER_CRC_SPAN = 40
DATA_ALIGN = 16
META_ALIGN = 4

ADAPTER_TYPE_RWKV_STATE = 1
ADAPTER_TYPE_LORA = 2
ADAPTER_TYPE_NAMES = {
    ADAPTER_TYPE_RWKV_STATE: "rwkv_state",
    ADAPTER_TYPE_LORA: "lora",
}

TARGET_ARCH_DENSE_HYBRID = 1
TARGET_ARCH_MOE = 2
TARGET_ARCH_RWKV7 = 3
TARGET_ARCH_ENCDEC = 4
TARGET_ARCH_NAMES = {
    TARGET_ARCH_DENSE_HYBRID: "dense/hybrid",
    TARGET_ARCH_MOE: "moe",
    TARGET_ARCH_RWKV7: "rwkv7",
    TARGET_ARCH_ENCDEC: "encdec",
}

K_GEOMETRY = 1
K_NAME = 2
K_BASE_MODEL = 3
K_CONTENT_FNV64 = 4
K_RWKV_META = 10
K_LORA_META = 20
K_LORA_MODULES = 21

GEOMETRY_FMT = "<B3x6i"
GEOMETRY_SIZE = struct.calcsize(GEOMETRY_FMT)
STATE_META_FMT = "<BBBB"
STATE_META_SIZE = struct.calcsize(STATE_META_FMT)
LORA_META_FMT = "<HBBf"
LORA_META_SIZE = struct.calcsize(LORA_META_FMT)
LORA_MODULE_FMT = "<HBBf"
LORA_MODULE_SIZE = struct.calcsize(LORA_MODULE_FMT)

KIND_STATE_WKV = 0x01
KIND_STATE_SHIFT = 0x02
KIND_LORA_A = 0x10
KIND_LORA_B = 0x11
TENSOR_KIND_NAMES = {
    KIND_STATE_WKV: "state_wkv",
    KIND_STATE_SHIFT: "state_shift",
    KIND_LORA_A: "lora_A",
    KIND_LORA_B: "lora_B",
}

# Adapter tensor storage codes (and key10/key20 dtype fields).
DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_Q8 = 2
DTYPE_NAMES = {DTYPE_F32: "f32", DTYPE_F16: "f16", DTYPE_Q8: "q8"}
DTYPE_BYTES = {DTYPE_F32: 4, DTYPE_F16: 2, DTYPE_Q8: 1}

STATE_DTYPE_F32 = 0
STATE_FLAG_WKV = 1
STATE_FLAG_SHIFT = 2

LORA_FLAG_RSLORA = 1

# Linear projection slots.  0..6 are the dense/attention projections; 7/8 are
# reserved for the hybrid conv block's in_proj/out_proj.
LORA_TARGETS = {
    0: "q_proj",
    1: "k_proj",
    2: "v_proj",
    3: "o_proj",
    4: "gate_proj",
    5: "up_proj",
    6: "down_proj",
    7: "in_proj",
    8: "out_proj",
}
LORA_TARGET_IDS = {v: k for k, v in LORA_TARGETS.items()}

FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211
U64_MASK = (1 << 64) - 1


def crc32(data):
    return zlib.crc32(data) & 0xFFFFFFFF


def align_up(n, a):
    return (n + a - 1) // a * a


def fnv_update(h, data):
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & U64_MASK
    return h


def content_fnv64(tensors):
    """FNV-1a 64 over each record's identity fields and raw payload bytes.

    The hash is independent of metadata names, offsets, CRCs and padding: it
    identifies the adapter's typed payload for MMKV prefix-cache isolation.
    """
    h = FNV_OFFSET
    for t in tensors:
        h = fnv_update(h, struct.pack("<HBBBBIIf", int(t["kind"]),
                                      int(t["dtype"]), 0, 0, 0,
                                      int(t["rows"]), int(t["cols"]),
                                      float(t.get("scale", 1.0))))
        h = fnv_update(h, bytes(t["payload"]))
    return h


def pack_geometry(geom):
    if not isinstance(geom, dict):
        raise ValueError("geometry must be a dict")
    return struct.pack(GEOMETRY_FMT, int(geom["target_arch"]),
                       int(geom["dim"]), int(geom["hidden"]),
                       int(geom["layers"]), int(geom["heads"]),
                       int(geom["kv_heads"]), int(geom["head_size"]))


def parse_geometry(payload):
    if len(payload) != GEOMETRY_SIZE:
        raise ValueError("geometry payload is %d B, expected %d" %
                         (len(payload), GEOMETRY_SIZE))
    vals = struct.unpack(GEOMETRY_FMT, payload)
    return dict(zip(("target_arch", "dim", "hidden", "layers", "heads",
                     "kv_heads", "head_size"), vals))


def parse_tlv_block(md):
    """Parse metadata TLVs, allowing zero padding to the 4-byte alignment."""
    out = []
    p = 0
    n = len(md)
    while p < n:
        if n - p < 8:
            if any(md[p:]):
                raise ValueError("trailing non-zero metadata bytes")
            break
        key, typ, ln = struct.unpack_from("<HHI", md, p)
        if key == 0 and typ == 0 and ln == 0:
            if any(md[p:]):
                raise ValueError("non-zero bytes after metadata padding")
            break
        if p + 8 + ln > n:
            raise ValueError("metadata entry %d overruns the metadata block" % key)
        if typ != 1:
            raise ValueError("metadata key %d has type %d, expected 1" % (key, typ))
        out.append((key, bytes(md[p + 8:p + 8 + ln])))
        p += 8 + ln
    return out


def pack_meta(entries):
    b = b"".join(tlv(int(k), 1, bytes(v)) for k, v in entries)
    pad = (-len(b)) % META_ALIGN
    if pad:
        b += b"\0" * pad
    return b


def decode_values(dtype, payload, scale=1.0):
    """Decode a tensor payload to a list of floats (used by tests/dump --values)."""
    dtype = int(dtype)
    if dtype == DTYPE_F32:
        n = len(payload) // 4
        return list(struct.unpack("<%df" % n, payload[:n * 4]))
    if dtype == DTYPE_F16:
        n = len(payload) // 2
        return list(struct.unpack("<%de" % n, payload[:n * 2]))
    if dtype == DTYPE_Q8:
        return [v * float(scale) for v in struct.unpack("<%db" % len(payload), payload)]
    raise ValueError("unknown adapter tensor dtype %d" % dtype)


def encode_values(values, dtype, scale=None):
    """Encode a float sequence into an adapter payload.

    For q8, ``scale`` is computed from the maximum absolute value if omitted,
    and the returned tuple is ``(payload, scale)``.  Other dtypes return
    ``(payload, float(scale or 1.0))``.
    """
    dtype = int(dtype)
    vals = [float(v) for v in values]
    if dtype == DTYPE_F32:
        return struct.pack("<%df" % len(vals), *vals), 1.0
    if dtype == DTYPE_F16:
        return struct.pack("<%de" % len(vals), *vals), 1.0
    if dtype == DTYPE_Q8:
        if scale is None:
            amax = max((abs(v) for v in vals), default=0.0)
            scale = amax / 127.0 if amax > 0.0 else 1.0
        if not (scale > 0.0):
            scale = 1.0
        q = [max(-127, min(127, int(round(v / scale)))) for v in vals]
        return struct.pack("<%db" % len(q), *q), float(scale)
    raise ValueError("unknown adapter tensor dtype %d" % dtype)


def _validate_geometry(geom):
    arch = int(geom["target_arch"])
    if arch not in TARGET_ARCH_NAMES:
        raise ValueError("unknown target_arch %d" % arch)
    for k in ("dim", "hidden", "layers", "heads", "head_size"):
        if int(geom[k]) <= 0:
            raise ValueError("geometry %s must be positive (got %d)" % (k, int(geom[k])))
    if int(geom["kv_heads"]) < 0:
        raise ValueError("geometry kv_heads must be non-negative")
    if arch == TARGET_ARCH_RWKV7 and int(geom["kv_heads"]) != 0:
        raise ValueError("rwkv7 geometry must have kv_heads = 0")


def _validate_tensor_list(tensors, adapter_type, geom, rwkv_meta=None, lora_meta=None,
                          modules=None):
    if not isinstance(tensors, list) or not tensors:
        raise ValueError("adapter has no tensors")
    for i, t in enumerate(tensors):
        dt = int(t["dtype"])
        if dt not in DTYPE_BYTES:
            raise ValueError("tensor %d: unknown dtype %d" % (i, dt))
        rows, cols = int(t["rows"]), int(t["cols"])
        if rows <= 0 or cols <= 0:
            raise ValueError("tensor %d: shape %dx%d is invalid" % (i, rows, cols))
        payload = bytes(t["payload"])
        want = rows * cols * DTYPE_BYTES[dt]
        if len(payload) != want:
            raise ValueError("tensor %d: payload %d B, shape %dx%d dtype %s wants %d" %
                             (i, len(payload), rows, cols, DTYPE_NAMES[dt], want))
        if int(t["kind"]) not in TENSOR_KIND_NAMES:
            raise ValueError("tensor %d: unknown kind 0x%02x" % (i, int(t["kind"])))
        sc = float(t.get("scale", 1.0))
        if not (sc == sc and abs(sc) != float("inf")):
            raise ValueError("tensor %d: non-finite scale" % i)
        if dt == DTYPE_Q8 and sc < 0.0:
            raise ValueError("tensor %d: negative q8 scale" % i)

    if adapter_type == ADAPTER_TYPE_RWKV_STATE:
        if int(geom["target_arch"]) != TARGET_ARCH_RWKV7:
            raise ValueError("rwkv_state adapter requires target_arch rwkv7 (3), got %d" %
                             int(geom["target_arch"]))
        if not isinstance(rwkv_meta, dict):
            raise ValueError("rwkv_state adapter needs state metadata (key 10)")
        sd = int(rwkv_meta.get("state_dtype", STATE_DTYPE_F32))
        flags = int(rwkv_meta.get("state_flags", 0))
        if sd != STATE_DTYPE_F32:
            raise ValueError("rwkv_state only supports state_dtype f32 (0), got %d" % sd)
        if flags & ~(STATE_FLAG_WKV | STATE_FLAG_SHIFT):
            raise ValueError("rwkv_state has unknown state_flags 0x%x" % flags)
        if not (flags & STATE_FLAG_WKV):
            raise ValueError("rwkv_state must set state_flags bit0 (has_wkv)")
        want_n = 2 if (flags & STATE_FLAG_SHIFT) else 1
        if len(tensors) != want_n:
            raise ValueError("rwkv_state has %d tensors, flags expect %d" %
                             (len(tensors), want_n))
        L, H, hs = int(geom["layers"]), int(geom["heads"]), int(geom["head_size"])
        D = int(geom["dim"])
        wkv = tensors[0]
        want_wkv = (L * H * hs, hs)
        if (int(wkv["kind"]) != KIND_STATE_WKV or int(wkv["dtype"]) != DTYPE_F32 or
                (int(wkv["rows"]), int(wkv["cols"])) != want_wkv):
            raise ValueError("state_wkv must be f32 %dx%d kind 1, got kind 0x%02x dtype %d %dx%d" %
                             (want_wkv[0], want_wkv[1], int(wkv["kind"]),
                              int(wkv["dtype"]), int(wkv["rows"]), int(wkv["cols"])))
        if flags & STATE_FLAG_SHIFT:
            sh = tensors[1]
            if (int(sh["kind"]) != KIND_STATE_SHIFT or int(sh["dtype"]) != DTYPE_F32 or
                    (int(sh["rows"]), int(sh["cols"])) != (L, 2 * D)):
                raise ValueError("state_shift must be f32 %dx%d kind 2, got kind 0x%02x dtype %d %dx%d" %
                                 (L, 2 * D, int(sh["kind"]), int(sh["dtype"]),
                                  int(sh["rows"]), int(sh["cols"])))
    elif adapter_type == ADAPTER_TYPE_LORA:
        if int(geom["target_arch"]) not in (TARGET_ARCH_DENSE_HYBRID, TARGET_ARCH_MOE):
            raise ValueError("lora adapter requires dense/moe target_arch, got %d" %
                             int(geom["target_arch"]))
        if not isinstance(lora_meta, dict) or not isinstance(modules, list) or not modules:
            raise ValueError("lora adapter needs key20 metadata and a non-empty module table")
        default_r = int(lora_meta["default_r"])
        ld = int(lora_meta["lora_dtype"])
        lflags = int(lora_meta.get("flags", 0))
        alpha = float(lora_meta["default_alpha"])
        if default_r <= 0 or default_r > 65535:
            raise ValueError("lora default_r %d is invalid" % default_r)
        if ld not in (DTYPE_F32, DTYPE_F16, DTYPE_Q8):
            raise ValueError("unknown lora_dtype %d" % ld)
        if lflags & ~LORA_FLAG_RSLORA:
            raise ValueError("lora has unknown flags 0x%x" % lflags)
        if not (alpha == alpha and abs(alpha) != float("inf")):
            raise ValueError("lora default_alpha is not finite")
        if len(tensors) != 2 * len(modules):
            raise ValueError("lora module table has %d entries but %d tensor records" %
                             (len(modules), len(tensors)))
        seen = set()
        for j, m in enumerate(modules):
            layer = int(m["layer"])
            tid = int(m["target_id"])
            rank = int(m["rank"])
            scale = float(m["scale"])
            if tid not in LORA_TARGETS:
                raise ValueError("module %d: unknown target_id %d" % (j, tid))
            if rank <= 0 or rank > 255:
                raise ValueError("module %d: rank %d is out of 1..255" % (j, rank))
            if not (scale == scale and abs(scale) != float("inf")):
                raise ValueError("module %d: scale is not finite" % j)
            if (layer, tid) in seen:
                raise ValueError("module %d: duplicate layer %d target %s" %
                                 (j, layer, LORA_TARGETS[tid]))
            seen.add((layer, tid))
            a, b = tensors[2 * j], tensors[2 * j + 1]
            if int(a["kind"]) != KIND_LORA_A or int(b["kind"]) != KIND_LORA_B:
                raise ValueError("module %d: records must be lora_A then lora_B" % j)
            if int(a["dtype"]) != ld or int(b["dtype"]) != ld:
                raise ValueError("module %d: tensor dtype does not match lora_dtype %s" %
                                 (j, DTYPE_NAMES[ld]))
            if (int(a["rows"]), int(a["cols"]))[0] != rank or int(b["cols"]) != rank:
                raise ValueError("module %d: rank %d does not match A %dx%d / B %dx%d" %
                                 (j, rank, int(a["rows"]), int(a["cols"]),
                                  int(b["rows"]), int(b["cols"])))
            D, hidden = int(geom["dim"]), int(geom["hidden"])
            kv = int(geom["kv_heads"]) * int(geom["head_size"])
            expected = {
                0: (D, D), 1: (D, kv), 2: (D, kv), 3: (D, D),
                4: (D, hidden), 5: (D, hidden), 6: (hidden, D),
            }
            if tid in expected:
                in_dim, out_dim = expected[tid]
                if int(a["cols"]) != in_dim or int(b["rows"]) != out_dim:
                    raise ValueError("module %d (%s): expected in=%d out=%d, got A cols %d / B rows %d" %
                                     (j, LORA_TARGETS[tid], in_dim, out_dim,
                                      int(a["cols"]), int(b["rows"])))
    else:
        raise ValueError("unknown adapter_type %d" % adapter_type)


def build_adapter(adapter_type, geometry, tensors, name, base_model,
                  rwkv_meta=None, lora_meta=None, modules=None):
    """Build one MMAD v1 container from typed payloads."""
    adapter_type = int(adapter_type)
    if adapter_type not in ADAPTER_TYPE_NAMES:
        raise ValueError("unknown adapter_type %d" % adapter_type)
    _validate_geometry(geometry)
    # Normalise tensor dicts and validate everything before laying bytes out.
    tt = []
    for t in tensors:
        tt.append(dict(kind=int(t["kind"]), dtype=int(t["dtype"]),
                       rows=int(t["rows"]), cols=int(t["cols"]),
                       scale=float(t.get("scale", 1.0)),
                       payload=bytes(t["payload"])))
    _validate_tensor_list(tt, adapter_type, geometry, rwkv_meta, lora_meta, modules)

    entries = [
        (K_GEOMETRY, pack_geometry(geometry)),
        (K_NAME, str(name).encode("utf-8") + b"\0"),
        (K_BASE_MODEL, str(base_model).encode("utf-8") + b"\0"),
        (K_CONTENT_FNV64, struct.pack("<Q", content_fnv64(tt))),
    ]
    if adapter_type == ADAPTER_TYPE_RWKV_STATE:
        flags = int(rwkv_meta.get("state_flags", 0))
        entries.append((K_RWKV_META, struct.pack(
            STATE_META_FMT, int(rwkv_meta.get("state_dtype", STATE_DTYPE_F32)),
            flags, 0, 0)))
    else:
        lflags = LORA_FLAG_RSLORA if lora_meta.get("rslora") else int(lora_meta.get("flags", 0))
        entries.append((K_LORA_META, struct.pack(
            LORA_META_FMT, int(lora_meta["default_r"]),
            int(lora_meta["lora_dtype"]), lflags, float(lora_meta["default_alpha"]))))
        mod_bytes = b"".join(struct.pack(LORA_MODULE_FMT, int(m["layer"]),
                                         int(m["target_id"]), int(m["rank"]),
                                         float(m["scale"])) for m in modules)
        entries.append((K_LORA_MODULES, mod_bytes))
    md = pack_meta(entries)
    header_plus_meta = HEADER_SIZE + len(md)
    table = []
    data = bytearray()
    for t in tt:
        off = align_up(len(data), DATA_ALIGN)
        if off > len(data):
            data += b"\0" * (off - len(data))
        payload = t["payload"]
        rec = pack_rec(int(t["kind"]), int(t["dtype"]), 0, 0,
                       int(t["rows"]), int(t["cols"]), off, len(payload),
                       crc32(payload), float(t.get("scale", 1.0)), 0,
                       size=REC_SIZE)
        table.append(rec)
        data += payload
    table_raw = b"".join(table)
    data_off = align_up(header_plus_meta + len(table_raw), DATA_ALIGN)
    pad = data_off - (header_plus_meta + len(table_raw))
    file_size = data_off + len(data)
    body = struct.pack("<4sHHHHIIIQQ", MAGIC, VERSION, adapter_type,
                       HEADER_SIZE, 0, len(tt), HEADER_SIZE, len(md),
                       data_off, file_size)
    crc = crc32(body[:HEADER_CRC_SPAN])
    head = body + struct.pack("<I", crc) + b"\0" * 20
    assert len(head) == HEADER_SIZE
    out = head + md + table_raw + b"\0" * pad + bytes(data)
    assert len(out) == file_size
    return out


def parse_header(raw):
    if len(raw) < HEADER_SIZE:
        raise ValueError("truncated MMAD header (%d B)" % len(raw))
    (magic, version, atype, hsize, flags, n_tensors, mo, ms, doff, fsize,
     hcrc, reserved) = struct.unpack(HEADER_FMT, raw[:HEADER_SIZE])
    if magic != MAGIC:
        raise ValueError("not an MMAD container (magic %r)" % (magic,))
    if version != VERSION:
        raise ValueError("unsupported MMAD version %d" % version)
    if atype not in ADAPTER_TYPE_NAMES:
        raise ValueError("unknown adapter_type %d" % atype)
    if hsize != HEADER_SIZE:
        raise ValueError("bad MMAD header size %d" % hsize)
    if flags != 0:
        raise ValueError("MMAD header flags 0x%x are reserved" % flags)
    if reserved != b"\0" * 20:
        raise ValueError("MMAD header reserved bytes are non-zero")
    if mo != HEADER_SIZE:
        raise ValueError("meta_offset %d, expected %d" % (mo, HEADER_SIZE))
    if ms % META_ALIGN:
        raise ValueError("meta_size %d is not 4-byte aligned" % ms)
    if doff % DATA_ALIGN:
        raise ValueError("data_offset %d is not 16-byte aligned" % doff)
    if hcrc != 0 and hcrc != crc32(raw[:HEADER_CRC_SPAN]):
        raise ValueError("MMAD header CRC mismatch")
    return dict(magic=magic, version=version, adapter_type=atype,
                header_size=hsize, flags=flags, n_tensors=n_tensors,
                meta_offset=mo, meta_size=ms, data_offset=doff,
                file_size=fsize, header_crc=hcrc)


def read_adapter(path_or_bytes, check_crcs=True, check_content=True):
    """Parse and validate a complete MMAD v1 file (stdlib only)."""
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        raw = bytes(path_or_bytes)
    else:
        with open(path_or_bytes, "rb") as f:
            raw = f.read()
    h = parse_header(raw)
    if h["file_size"] != len(raw):
        raise ValueError("file_size field %d != actual file size %d" %
                         (h["file_size"], len(raw)))
    if h["data_offset"] > len(raw):
        raise ValueError("data_offset %d is past EOF %d" % (h["data_offset"], len(raw)))
    meta_end = h["meta_offset"] + h["meta_size"]
    if meta_end > h["data_offset"]:
        raise ValueError("metadata block overlaps data area")
    entries = parse_tlv_block(raw[h["meta_offset"]:meta_end])
    m = {}
    for key, body in entries:
        if key in m:
            raise ValueError("duplicate metadata key %d" % key)
        m[key] = body
    required = {K_GEOMETRY, K_NAME, K_BASE_MODEL, K_CONTENT_FNV64}
    if not required <= set(m):
        raise ValueError("missing common metadata key(s): %s" %
                         sorted(required - set(m)))
    if h["adapter_type"] == ADAPTER_TYPE_RWKV_STATE:
        extra = {K_RWKV_META}
    else:
        extra = {K_LORA_META, K_LORA_MODULES}
    allowed = required | extra
    unknown = set(m) - allowed
    if unknown:
        raise ValueError("unknown metadata key(s): %s" % sorted(unknown))
    if not extra <= set(m):
        raise ValueError("missing type metadata key(s): %s" % sorted(extra - set(m)))
    geom = parse_geometry(m[K_GEOMETRY])
    _validate_geometry(geom)
    def text(key):
        b = m[key]
        if not b.endswith(b"\0") or b"\0" in b[:-1]:
            raise ValueError("metadata key %d is not a NUL-terminated string" % key)
        return b[:-1].decode("utf-8", "replace")
    name, base_model = text(K_NAME), text(K_BASE_MODEL)
    if len(m[K_CONTENT_FNV64]) != 8:
        raise ValueError("content_fnv64 payload is %d B, expected 8" % len(m[K_CONTENT_FNV64]))
    stored_fnv, = struct.unpack("<Q", m[K_CONTENT_FNV64])

    table_off = meta_end
    table_end = table_off + h["n_tensors"] * REC_SIZE
    if table_end > h["data_offset"]:
        raise ValueError("tensor record table overruns data_offset")
    if any(raw[table_end:h["data_offset"]]):
        raise ValueError("non-zero padding between tensor table and data")
    tensors = []
    ranges = []
    for i in range(h["n_tensors"]):
        rec = raw[table_off + i * REC_SIZE:table_off + (i + 1) * REC_SIZE]
        if any(rec[40:]):
            raise ValueError("tensor %d: reserved record bytes are non-zero" % i)
        tid, dt, flags, group, rows, cols, off, blen, crc, scale, _aux = rec_unpack(rec)
        if flags or group:
            raise ValueError("tensor %d: flags/group 0x%x/0x%x are reserved" % (i, flags, group))
        if dt not in DTYPE_BYTES:
            raise ValueError("tensor %d: unknown dtype %d" % (i, dt))
        if rows == 0 or cols == 0:
            raise ValueError("tensor %d: empty shape %dx%d" % (i, rows, cols))
        want = rows * cols * DTYPE_BYTES[dt]
        if blen != want:
            raise ValueError("tensor %d: payload bytes %d, shape %dx%d %s wants %d" %
                             (i, blen, rows, cols, DTYPE_NAMES[dt], want))
        if off % DATA_ALIGN:
            raise ValueError("tensor %d: offset %d is not 16-byte aligned" % (i, off))
        start = h["data_offset"] + off
        if h["data_offset"] + off + blen > len(raw):
            raise ValueError("tensor %d: payload overruns EOF" % i)
        payload = raw[start:start + blen]
        if check_crcs:
            if crc == 0:
                raise ValueError("tensor %d: missing CRC" % i)
            if crc != crc32(payload):
                raise ValueError("tensor %d: payload CRC mismatch" % i)
        for (a, b) in ranges:
            if start < b and a < start + blen:
                raise ValueError("tensor %d: overlaps another tensor payload" % i)
        ranges.append((start, start + blen))
        tensors.append(dict(kind=tid, dtype=dt, rows=rows, cols=cols,
                            off=off, bytes=blen, crc=crc,
                            scale=float(scale), payload=payload))
    if check_content:
        got_fnv = content_fnv64(tensors)
        if got_fnv != stored_fnv:
            raise ValueError("content_fnv64 mismatch (header 0x%016x, payload 0x%016x)" %
                             (stored_fnv, got_fnv))

    rwkv_meta = lora_meta = modules = None
    if h["adapter_type"] == ADAPTER_TYPE_RWKV_STATE:
        if len(m[K_RWKV_META]) != STATE_META_SIZE:
            raise ValueError("rwkv metadata is %d B, expected %d" %
                             (len(m[K_RWKV_META]), STATE_META_SIZE))
        sd, sf, p1, p2 = struct.unpack(STATE_META_FMT, m[K_RWKV_META])
        if p1 or p2:
            raise ValueError("rwkv state metadata padding is non-zero")
        rwkv_meta = dict(state_dtype=sd, state_flags=sf)
    else:
        if len(m[K_LORA_META]) != LORA_META_SIZE:
            raise ValueError("lora metadata is %d B, expected %d" %
                             (len(m[K_LORA_META]), LORA_META_SIZE))
        default_r, ld, lflags, alpha = struct.unpack(LORA_META_FMT, m[K_LORA_META])
        if lflags & ~LORA_FLAG_RSLORA:
            raise ValueError("lora metadata has unknown flags 0x%x" % lflags)
        lora_meta = dict(default_r=default_r, lora_dtype=ld,
                         flags=lflags, rslora=bool(lflags & LORA_FLAG_RSLORA),
                         default_alpha=alpha)
        if len(m[K_LORA_MODULES]) == 0 or len(m[K_LORA_MODULES]) % LORA_MODULE_SIZE:
            raise ValueError("lora module table length %d is invalid" %
                             len(m[K_LORA_MODULES]))
        modules = []
        for p in range(0, len(m[K_LORA_MODULES]), LORA_MODULE_SIZE):
            layer, tid, rank, scale = struct.unpack(
                LORA_MODULE_FMT, m[K_LORA_MODULES][p:p + LORA_MODULE_SIZE])
            modules.append(dict(layer=layer, target_id=tid, rank=rank, scale=scale))
    _validate_tensor_list(tensors, h["adapter_type"], geom,
                          rwkv_meta=rwkv_meta, lora_meta=lora_meta, modules=modules)
    return dict(header=h, geometry=geom, name=name, base_model=base_model,
                content_fnv64=stored_fnv, adapter_type=h["adapter_type"],
                tensors=tensors, rwkv_meta=rwkv_meta, lora_meta=lora_meta,
                modules=modules)


def read_mmcf_geometry(path):
    """Geometry dict from an MMCF container's header and key 1/13/16 metadata."""
    with open(path, "rb") as f:
        head = f.read(HEADER_SIZE)
        if len(head) < HEADER_SIZE or head[:4] != b"MMCF":
            raise ValueError("%s: not an MMCF container" % path)
        ver, hsize, _n, _caps, mo, ms, _doff, _fsize = struct.unpack_from(
            "<HHIIIIQQ", head, 4)
        f.seek(mo)
        md = f.read(ms)
    dim = hidden = layers = heads = kv_heads = 0
    head_size = 0
    has_moe = False
    p = 0
    while p + 8 <= len(md):
        key, typ, ln = struct.unpack_from("<HHI", md, p)
        body = md[p + 8:p + 8 + ln]
        if key == 1 and ln >= 28:
            dim, hidden, layers, heads, kv_heads, _vocab, _seq = struct.unpack_from(
                "<7i", body)
        elif key == 16 and ln >= 4:
            head_size = body[1]
        elif key == 13:
            has_moe = True
        p += 8 + ln
    if dim <= 0 or layers <= 0 or heads <= 0:
        raise ValueError("%s: missing model geometry metadata" % path)
    if ver == 4:
        arch, kv_heads = TARGET_ARCH_RWKV7, 0
    elif ver == 5:
        arch = TARGET_ARCH_ENCDEC
        if not head_size:
            head_size = dim // heads
    elif has_moe:
        arch = TARGET_ARCH_MOE
        if not head_size:
            head_size = dim // heads
    else:
        arch = TARGET_ARCH_DENSE_HYBRID
        if not head_size:
            head_size = dim // heads
    if not head_size:
        head_size = dim // heads
    return dict(target_arch=arch, dim=dim, hidden=hidden, layers=layers,
                heads=heads, kv_heads=kv_heads, head_size=head_size)
