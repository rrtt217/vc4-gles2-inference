#!/usr/bin/env python3
"""Gate for the MMAD v1 adapter format (stdlib only).

Checks the Python layout module against the C++ parser's constants, round-trips
synthetic RWKV-state and LoRA adapters, and proves malformed headers/payloads
are rejected.  The compiled parser's own positive/negative suite is
engine/tests/test_adapter.cpp (run by `make test`).
"""

import os
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine" / "tools"))

import adapter_format as af  # noqa: E402

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)


def expect_value_error(fn, msg):
    try:
        fn()
    except ValueError:
        return
    FAILS.append("accepted invalid case: " + msg)


def check_cpp_constants():
    src = (ROOT / "engine" / "src" / "core" / "adapter.cpp").read_text()
    check("constexpr char kMagic[4] = {'M', 'M', 'A', 'D'};" in src,
          "adapter.cpp magic does not match MMAD")
    import re
    wanted = {
        "kVersion": af.VERSION, "kHeaderSize": af.HEADER_SIZE,
        "kRecSize": af.REC_SIZE, "kMetaAlign": af.META_ALIGN,
        "kDataAlign": af.DATA_ALIGN,
        "kKeyGeometry": af.K_GEOMETRY, "kKeyName": af.K_NAME,
        "kKeyBaseModel": af.K_BASE_MODEL,
        "kKeyContentFnv64": af.K_CONTENT_FNV64,
        "kKeyRwkvMeta": af.K_RWKV_META, "kKeyLoraMeta": af.K_LORA_META,
        "kKeyLoraModules": af.K_LORA_MODULES,
        "kKindStateWkv": af.KIND_STATE_WKV,
        "kKindStateShift": af.KIND_STATE_SHIFT,
        "kKindLoraA": af.KIND_LORA_A, "kKindLoraB": af.KIND_LORA_B,
        "kDtypeF32": af.DTYPE_F32, "kDtypeF16": af.DTYPE_F16,
        "kDtypeQ8": af.DTYPE_Q8,
    }
    for name, want in wanted.items():
        m = re.search(r"constexpr\s+\w+\s+%s\s*=\s*(0x[0-9a-fA-F]+|[0-9]+)\s*;" % name, src)
        check(m is not None, "adapter.cpp missing %s" % name)
        if m:
            got = int(m.group(1), 0)
            check(got == want, "adapter.cpp %s=%d, adapter_format %d" %
                  (name, got, want))
    hdr = (ROOT / "engine" / "src" / "core" / "adapter.h").read_text()
    for name in ("kTypeRwkvState", "kTypeLora", "kArchDenseHybrid",
                 "kArchMoe", "kArchRwkv7", "kArchEncdec"):
        m = re.search(r"static constexpr uint8_t %s = ([0-9]+);" % name, hdr)
        check(m is not None, "adapter.h missing %s" % name)


def sample_geom(arch, dim, hidden, layers, heads, kv, hs):
    return dict(target_arch=arch, dim=dim, hidden=hidden, layers=layers,
                heads=heads, kv_heads=kv, head_size=hs)


def state_blob():
    g = sample_geom(af.TARGET_ARCH_RWKV7, 4, 8, 2, 2, 0, 2)
    wkv = [float(i) for i in range(16)]
    sh = [float(i + 100) for i in range(16)]
    wp, _ = af.encode_values(wkv, af.DTYPE_F32)
    sp, _ = af.encode_values(sh, af.DTYPE_F32)
    tensors = [
        dict(kind=af.KIND_STATE_WKV, dtype=af.DTYPE_F32, rows=8, cols=2,
             scale=1.0, payload=wp),
        dict(kind=af.KIND_STATE_SHIFT, dtype=af.DTYPE_F32, rows=2, cols=8,
             scale=1.0, payload=sp),
    ]
    meta = dict(state_dtype=af.STATE_DTYPE_F32,
                state_flags=af.STATE_FLAG_WKV | af.STATE_FLAG_SHIFT)
    return af.build_adapter(af.ADAPTER_TYPE_RWKV_STATE, g, tensors,
                            "rwkv-state", "base.mmcf", rwkv_meta=meta), g, tensors


def lora_blob(dtype=af.DTYPE_F32):
    g = sample_geom(af.TARGET_ARCH_DENSE_HYBRID, 8, 16, 2, 2, 1, 4)
    vals_a = [i * 0.5 for i in range(2 * 8)]
    vals_b = [i * 0.25 for i in range(8 * 2)]
    pa, sa = af.encode_values(vals_a, dtype)
    pb, sb = af.encode_values(vals_b, dtype)
    tensors = [
        dict(kind=af.KIND_LORA_A, dtype=dtype, rows=2, cols=8, scale=sa, payload=pa),
        dict(kind=af.KIND_LORA_B, dtype=dtype, rows=8, cols=2, scale=sb, payload=pb),
    ]
    meta = dict(default_r=2, lora_dtype=dtype, flags=0, default_alpha=4.0)
    modules = [dict(layer=0, target_id=0, rank=2, scale=2.0)]
    return af.build_adapter(af.ADAPTER_TYPE_LORA, g, tensors, "lora", "base.mmcf",
                            lora_meta=meta, modules=modules), g, tensors


def find_tlv(blob, want):
    p = 64
    end = 64 + struct.unpack_from("<I", blob, 20)[0]
    while p + 8 <= end:
        key, typ, ln = struct.unpack_from("<HHI", blob, p)
        if key == want:
            return p + 8
        p += 8 + ln
    return None


def main():
    check_cpp_constants()
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "a.mmad")
        sb, g, tensors = state_blob()
        with open(path, "wb") as f:
            f.write(sb)
        a = af.read_adapter(path)
        check(a["geometry"] == g, "state geometry round-trip")
        check(a["name"] == "rwkv-state" and a["base_model"] == "base.mmcf",
              "state names round-trip")
        check(len(a["tensors"]) == 2, "state tensor count")
        check(a["rwkv_meta"] == {"state_dtype": 0, "state_flags": 3},
              "state metadata round-trip")
        w = af.decode_values(a["tensors"][0]["dtype"], a["tensors"][0]["payload"])
        check(w[:4] == [0.0, 1.0, 2.0, 3.0], "state wkv decode order")
        check(a["content_fnv64"] == af.content_fnv64(tensors), "state content hash")
        # Dump tool on the same file.
        rc = os.system("python3 %s %s --check >/dev/null 2>&1" %
                       (ROOT / "engine/tools/mmad_dump.py", path))
        check(rc == 0, "mmad_dump --check failed on a valid state adapter")

        # Header mutations.
        muts = [
            ("magic", lambda b: b.__setitem__(0, ord("X"))),
            ("version", lambda b: struct.pack_into("<H", b, 4, 2)),
            ("adapter_type", lambda b: struct.pack_into("<H", b, 6, 3)),
            ("header_size", lambda b: struct.pack_into("<H", b, 8, 63)),
            ("flags", lambda b: struct.pack_into("<H", b, 10, 1)),
            ("reserved", lambda b: b.__setitem__(44, 1)),
            ("header_crc", lambda b: b.__setitem__(40, b[40] ^ 1)),
            ("file_size", lambda b: struct.pack_into("<Q", b, 32, len(b) + 1)),
            ("meta_offset", lambda b: struct.pack_into("<I", b, 16, 63)),
            ("meta_align", lambda b: struct.pack_into("<I", b, 20, 13)),
            ("data_align", lambda b: struct.pack_into("<Q", b, 24,
                                                       struct.unpack_from("<Q", b, 24)[0] + 1)),
            ("truncated", lambda b: b.pop()),
        ]
        for name, fn in muts:
            b = bytearray(sb)
            fn(b)
            expect_value_error(lambda b=b: af.read_adapter(bytes(b)), name)

        # Record/payload/content mutations.
        b = bytearray(sb)
        doff = struct.unpack_from("<Q", b, 24)[0]
        b[doff] ^= 1
        expect_value_error(lambda b=b: af.read_adapter(bytes(b)), "payload crc")
        b = bytearray(sb)
        table_off = 64 + struct.unpack_from("<I", b, 20)[0]
        b[table_off + 40] = 1
        expect_value_error(lambda b=b: af.read_adapter(bytes(b)), "record reserved")
        b = bytearray(sb)
        struct.pack_into("<I", b, table_off + 30, 0)
        expect_value_error(lambda b=b: af.read_adapter(bytes(b)), "record missing crc")
        b = bytearray(sb)
        pos = find_tlv(b, af.K_CONTENT_FNV64)
        b[pos + 7] ^= 1
        expect_value_error(lambda b=b: af.read_adapter(bytes(b)), "content hash mismatch")
        b = bytearray(sb)
        hdr = find_tlv(b, af.K_NAME) - 8
        struct.pack_into("<H", b, hdr, 99)
        expect_value_error(lambda b=b: af.read_adapter(bytes(b)), "unknown metadata key")
        b = bytearray(sb)
        pos = find_tlv(b, af.K_GEOMETRY)
        b[pos] = 9
        expect_value_error(lambda b=b: af.read_adapter(bytes(b)), "bad geometry arch")

        # LoRA f32/f16/q8 roundtrips.
        for dt in (af.DTYPE_F32, af.DTYPE_F16, af.DTYPE_Q8):
            lb, lg, lt = lora_blob(dt)
            with open(path, "wb") as f:
                f.write(lb)
            a = af.read_adapter(path)
            check(a["geometry"] == lg, "lora geometry %s" % af.DTYPE_NAMES[dt])
            check(a["lora_meta"]["lora_dtype"] == dt, "lora dtype meta %s" % af.DTYPE_NAMES[dt])
            check(len(a["modules"]) == 1 and a["modules"][0]["scale"] == 2.0,
                  "lora module %s" % af.DTYPE_NAMES[dt])
            check(a["content_fnv64"] == af.content_fnv64(lt),
                  "lora content hash %s" % af.DTYPE_NAMES[dt])
            if dt == af.DTYPE_Q8:
                vals = af.decode_values(a["tensors"][0]["dtype"], a["tensors"][0]["payload"],
                                        a["tensors"][0]["scale"])
                check(len(vals) == 16 and all(abs(v) < 8 for v in vals), "q8 decode")
        # LoRA rejection cases built with mismatched metadata/payloads.
        g = sample_geom(af.TARGET_ARCH_DENSE_HYBRID, 8, 16, 2, 2, 1, 4)
        pa, _ = af.encode_values([0.0] * 16, af.DTYPE_F32)
        pb, _ = af.encode_values([0.0] * 16, af.DTYPE_F32)
        t = [dict(kind=af.KIND_LORA_A, dtype=af.DTYPE_F32, rows=2, cols=8,
                  scale=1.0, payload=pa),
             dict(kind=af.KIND_LORA_B, dtype=af.DTYPE_F32, rows=8, cols=2,
                  scale=1.0, payload=pb)]
        lm = dict(default_r=2, lora_dtype=af.DTYPE_F32, flags=0, default_alpha=4.0)
        mods = [dict(layer=0, target_id=0, rank=2, scale=2.0)]
        expect_value_error(lambda: af.build_adapter(
            af.ADAPTER_TYPE_LORA, g, t, "l", "b",
            lora_meta=lm, modules=[dict(layer=0, target_id=0, rank=3, scale=2.0)]),
            "rank mismatch")
        expect_value_error(lambda: af.build_adapter(
            af.ADAPTER_TYPE_LORA, g, t, "l", "b",
            lora_meta=dict(lm, lora_dtype=af.DTYPE_F16), modules=mods),
            "lora dtype mismatch")
        expect_value_error(lambda: af.build_adapter(
            af.ADAPTER_TYPE_LORA, g, t, "l", "b", lora_meta=lm,
            modules=mods + mods), "duplicate lora module")

    if FAILS:
        for f in FAILS:
            print("FAIL  " + f)
        print("test_mmad_format: %d problem(s)" % len(FAILS))
        return 1
    print("test_mmad_format: ok (MMAD v1 header/metadata/records/CRC/content hash, "
          "C++ constants agree)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
