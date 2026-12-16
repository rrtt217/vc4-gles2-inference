#!/usr/bin/env python3
"""Pack an MMAD v1 adapter from RWKV state or a HuggingFace PEFT LoRA.

    mmad_pack.py state --in state.npz --base-mmcf base.mmcf --out state.mmad --verify
    mmad_pack.py state --from-mmkv prefix.mmkv --out state.mmad --verify
    mmad_pack.py lora  --in peft_dir --base-mmcf base.mmcf --out lora.mmad --verify

The adapter format is documented in docs/adapter-format.md; the stdlib layout
lives in adapter_format.py.  This tool needs numpy (`.npz` / safetensors
payloads) and runs through `uv run engine/tools/mmad_pack.py` or the checkout
Python environment.
"""

import argparse
import fnmatch
import json
import math
import os
import re
import struct
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import adapter_format as af  # noqa: E402

DTYPE_ARG = {"f32": af.DTYPE_F32, "f16": af.DTYPE_F16, "q8": af.DTYPE_Q8}


def _fail(msg):
    raise SystemExit("%s: %s" % (os.path.basename(sys.argv[0]), msg))


def _encode_array(arr, dtype):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.isfinite(arr).all():
        _fail("tensor contains non-finite values")
    if dtype == af.DTYPE_F32:
        return arr.astype("<f4", copy=False).tobytes(), 1.0
    if dtype == af.DTYPE_F16:
        out = arr.astype("<f2")
        if not np.isfinite(out.astype(np.float32)).all():
            _fail("f16 encoding overflowed to non-finite values")
        return out.tobytes(), 1.0
    if dtype == af.DTYPE_Q8:
        amax = float(np.max(np.abs(arr))) if arr.size else 0.0
        scale = amax / 127.0 if amax > 0.0 else 1.0
        q = np.clip(np.rint(arr / scale), -127, 127).astype(np.int8)
        return q.tobytes(), float(scale)
    _fail("unknown dtype %d" % dtype)


def _flatten_tensors(obj, prefix=""):
    """Flatten nested state dicts to {name: numpy array}."""
    out = {}
    if not isinstance(obj, dict):
        return out
    for k, v in obj.items():
        name = ("%s.%s" % (prefix, k)).strip(".") if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_tensors(v, name))
        else:
            out[name] = np.asarray(v)
    return out


def _load_state_arrays(path):
    low = path.lower()
    if low.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            return _flatten_tensors({k: z[k] for k in z.files})
    try:
        import pth_reader
        return _flatten_tensors(pth_reader.load(path))
    except Exception as e:
        try:
            import pth_legacy
            return _flatten_tensors(pth_legacy.load(path))
        except Exception:
            _fail("%s: cannot read .pth/.npz state (%s)" % (path, e))


def _layer_of(name):
    m = re.search(r"(?:^|\.)(?:blocks|layers|layer)\.(\d+)\.", name.lower())
    return int(m.group(1)) if m else None


def _last_seg(name):
    return name.lower().split(".")[-1]


def extract_rwkv_state(arrays, L, H, hs, D, transpose_wkv=False):
    """Find WKV state and token-shift arrays in an RWKV-PEFT checkpoint dict.

    Accepted full names: wkv / wkv_state / state_wkv (shape [L,H,hs,hs]);
    shift / state_shift (shape [L,2*dim] or [L,2,dim]); separate shift_att and
    shift_ffn (shape [L,dim]).  Per-layer names such as blocks.0.att.wkv_state
    or RWKV-PEFT's blocks.0.att.time_state (shape [H,hs,hs]) are combined in
    layer order.  A transposed WKV source (last two axes swapped) needs
    --transpose-wkv; the shape is square, so the packer cannot detect that
    ambiguity by itself and --verify checks the chosen orientation byte for
    byte.
    """
    wkv_full = []
    wkv_layers = {}
    sh_full = []
    sa_full = []
    sf_full = []
    sh_layers = {}
    sa_layers = {}
    sf_layers = {}
    wkv_names = {"wkv", "wkv_state", "state_wkv", "wkv_states", "att_wkv"}
    sh_names = {"shift", "shifts", "state_shift", "shift_state", "time_shift"}
    sa_names = {"shift_att", "att_shift", "shift_attention"}
    sf_names = {"shift_ffn", "ffn_shift", "shift_channel"}
    for name, arr in arrays.items():
        low = name.lower()
        last = _last_seg(low)
        layer = _layer_of(name)
        is_time_state = last == "time_state"
        if ("wkv" in low and last in wkv_names) or (layer is not None and "wkv" in low) or is_time_state:
            if layer is None and arr.ndim == 4:
                wkv_full.append((name, arr))
            elif layer is not None and arr.ndim == 3:
                wkv_layers[layer] = arr
            continue
        is_sa = last in sa_names or "shift_att" in low or "att_shift" in low
        is_sf = last in sf_names or "shift_ffn" in low or "ffn_shift" in low
        is_sh = last in sh_names or "shift" in low or "time_shift" in low
        if not is_sh:
            continue
        if layer is None:
            if is_sa and arr.ndim == 2:
                sa_full.append((name, arr))
            elif is_sf and arr.ndim == 2:
                sf_full.append((name, arr))
            elif arr.ndim in (2, 3):
                sh_full.append((name, arr))
        else:
            if is_sa and arr.ndim == 1:
                sa_layers[layer] = arr
            elif is_sf and arr.ndim == 1:
                sf_layers[layer] = arr
            else:
                sh_layers[layer] = arr

    if wkv_full:
        if len(wkv_full) > 1:
            _fail("ambiguous WKV tensors: %s" % ", ".join(n for n, _ in wkv_full))
        wkv = np.asarray(wkv_full[0][1])
    elif wkv_layers:
        missing = [l for l in range(L) if l not in wkv_layers]
        if missing:
            _fail("WKV per-layer tensors missing layer(s) %s" % missing)
        wkv = np.stack([np.asarray(wkv_layers[l]) for l in range(L)], axis=0)
    else:
        _fail("no WKV state tensor found (expected wkv/wkv_state/state_wkv or per-layer blocks.<l>.att.wkv_state / blocks.<l>.att.time_state)")
    if wkv.shape != (L, H, hs, hs):
        _fail("WKV state shape %s, expected [layers=%d, heads=%d, head_size=%d, head_size=%d] "
              "(check transpose/layout; --transpose-wkv swaps the last two axes)" %
              (wkv.shape, L, H, hs, hs))
    wkv = np.asarray(wkv, dtype=np.float32)
    if transpose_wkv:
        wkv = np.ascontiguousarray(np.swapaxes(wkv, -1, -2))

    shift = None
    if sh_full:
        if len(sh_full) > 1:
            _fail("ambiguous shift tensors: %s" % ", ".join(n for n, _ in sh_full))
        sh = np.asarray(sh_full[0][1])
        if sh.ndim == 3 and sh.shape == (L, 2, D):
            shift = sh.reshape(L, 2 * D)
        elif sh.shape == (L, 2 * D):
            shift = sh
        else:
            _fail("shift shape %s, expected [layers=%d, 2*dim=%d]" % (sh.shape, L, 2 * D))
    elif sa_full or sf_full:
        if not (sa_full and sf_full):
            _fail("shift_att/shift_ffn must both be present when split")
        if len(sa_full) > 1 or len(sf_full) > 1:
            _fail("ambiguous split shift tensors")
        sa = np.asarray(sa_full[0][1], dtype=np.float32)
        sf = np.asarray(sf_full[0][1], dtype=np.float32)
        if sa.shape != (L, D) or sf.shape != (L, D):
            _fail("split shifts have shapes %s/%s, expected [%d,%d]" %
                  (sa.shape, sf.shape, L, D))
        shift = np.concatenate([sa, sf], axis=1)
    elif sh_layers or sa_layers or sf_layers:
        if sh_layers:
            missing = [l for l in range(L) if l not in sh_layers]
            if missing:
                _fail("per-layer shift tensors missing layer(s) %s" % missing)
            rows = []
            for l in range(L):
                a = np.asarray(sh_layers[l], dtype=np.float32)
                if a.shape == (2 * D,):
                    rows.append(a)
                elif a.shape == (2, D):
                    rows.append(a.reshape(2 * D))
                elif a.shape == (D,):
                    if l not in sa_layers or l not in sf_layers:
                        _fail("per-layer shift shape [dim] needs att and ffn tensors")
                    rows.append(np.concatenate([np.asarray(sa_layers[l], np.float32),
                                                np.asarray(sf_layers[l], np.float32)]))
                else:
                    _fail("per-layer shift %d shape %s, expected [2*dim]" % (l, a.shape))
            shift = np.stack(rows, axis=0)
        else:
            if not (sa_layers and sf_layers):
                _fail("split shift_att/shift_ffn per-layer tensors must both be present")
            missing = [l for l in range(L) if l not in sa_layers or l not in sf_layers]
            if missing:
                _fail("split per-layer shifts missing layer(s) %s" % missing)
            shift = np.stack([np.concatenate([np.asarray(sa_layers[l], np.float32),
                                               np.asarray(sf_layers[l], np.float32)])
                              for l in range(L)], axis=0)
    if wkv.shape != (L, H, hs, hs):
        _fail("WKV state shape %s after transpose, expected [%d,%d,%d,%d]" %
              (wkv.shape, L, H, hs, hs))
    if not np.isfinite(wkv).all():
        _fail("WKV state contains non-finite values")
    if shift is not None:
        shift = np.ascontiguousarray(shift, dtype=np.float32)
        if shift.shape != (L, 2 * D):
            _fail("shift shape %s, expected [%d,%d]" % (shift.shape, L, 2 * D))
        if not np.isfinite(shift).all():
            _fail("shift state contains non-finite values")
    return np.ascontiguousarray(wkv, dtype=np.float32), shift


def read_mmkv_v6(path):
    """Parse an RWKV O(1) state snapshot (MMKV v6 or v7) from prefix_cache.cpp.

    v7 adds a u64 adapter_fnv64 after the flavour field; v6 files (no adapter
    isolation) are still accepted and read as adapter_fnv64 = 0.
    """
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < 60 or raw[:5] != b"MMKV1":
        _fail("%s: not an MMKV container" % path)
    version, = struct.unpack_from("<I", raw, 8)
    if version not in (6, 7):
        _fail("%s: MMKV version %d, expected 6 or 7 (RWKV state snapshot)" % (path, version))
    size, mtime = struct.unpack_from("<QQ", raw, 12)
    dim, hidden, layers, heads, hs, vocab, n = struct.unpack_from("<7I", raw, 28)
    flavour, = struct.unpack_from("<I", raw, 56)
    if dim == 0 or layers == 0 or heads == 0 or hs == 0 or n == 0:
        _fail("%s: MMKV v6 header has invalid geometry" % path)
    pos = 60
    adapter_fnv = 0
    if version == 7:
        if len(raw) < 68:
            _fail("%s: truncated MMKV v7 header" % path)
        adapter_fnv, = struct.unpack_from("<Q", raw, 60)
        pos = 68
    toks = struct.unpack_from("<%dI" % n, raw, pos)
    pos += 4 * n
    wkv_n = layers * heads * hs * hs
    sh_n = layers * dim
    need = pos + 4 * (wkv_n + 2 * sh_n)
    if len(raw) != need:
        _fail("%s: MMKV v6 size %d B, header wants %d B" % (path, len(raw), need))
    vals = np.frombuffer(raw, dtype="<f4", count=wkv_n + 2 * sh_n, offset=pos)
    wkv = vals[:wkv_n].copy().reshape(layers, heads, hs, hs)
    att = vals[wkv_n:wkv_n + sh_n].copy().reshape(layers, dim)
    ffn = vals[wkv_n + sh_n:].copy().reshape(layers, dim)
    shift = np.concatenate([att, ffn], axis=1)
    geom = dict(target_arch=af.TARGET_ARCH_RWKV7, dim=dim, hidden=hidden,
                layers=layers, heads=heads, kv_heads=0, head_size=hs)
    return dict(geom=geom, wkv=wkv, shift=shift, flavour=flavour,
                adapter_fnv64=adapter_fnv, version=version,
                tokens=toks, source_size=size, source_mtime=mtime, vocab=vocab)


def _check_base_geometry(base_path, geom):
    base = af.read_mmcf_geometry(base_path)
    for k in ("target_arch", "dim", "hidden", "layers", "heads", "kv_heads", "head_size"):
        if int(base[k]) != int(geom[k]):
            _fail("geometry mismatch with %s: adapter %s=%s, base %s=%s" %
                  (base_path, k, geom[k], k, base[k]))
    return base


def _write_and_verify(out_path, blob, geom, expected_tensors, label):
    with open(out_path, "wb") as f:
        f.write(blob)
    if not expected_tensors:
        return
    a = af.read_adapter(out_path, check_crcs=True, check_content=True)
    if a["geometry"] != geom:
        _fail("verify: geometry round-trip mismatch")
    if len(a["tensors"]) != len(expected_tensors):
        _fail("verify: tensor count mismatch")
    for i, (got, want) in enumerate(zip(a["tensors"], expected_tensors)):
        for k in ("kind", "dtype", "rows", "cols"):
            if int(got[k]) != int(want[k]):
                _fail("verify: tensor %d %s mismatch" % (i, k))
        if bytes(got["payload"]) != bytes(want["payload"]):
            _fail("verify: tensor %d payload mismatch" % i)
    print("%s: %s, %d tensor(s), %d B, content_fnv64=0x%016x" %
          (label, os.path.basename(out_path), len(expected_tensors), len(blob),
           a["content_fnv64"]))


def pack_state(args):
    if args.from_mmkv:
        mk = read_mmkv_v6(args.from_mmkv)
        geom = mk["geom"]
        if args.base_mmcf:
            _check_base_geometry(args.base_mmcf, geom)
        wkv, shift = mk["wkv"], mk["shift"]
    else:
        if not args.inp:
            _fail("state needs --in <state.pth|.npz> or --from-mmkv <file.mmkv>")
        if not args.base_mmcf:
            _fail("state --in needs --base-mmcf to obtain the target geometry")
        geom = af.read_mmcf_geometry(args.base_mmcf)
        if geom["target_arch"] != af.TARGET_ARCH_RWKV7:
            _fail("%s is target_arch %d, not rwkv7" % (args.base_mmcf, geom["target_arch"]))
        arrays = _load_state_arrays(args.inp)
        wkv, shift = extract_rwkv_state(
            arrays, geom["layers"], geom["heads"], geom["head_size"], geom["dim"],
            transpose_wkv=args.transpose_wkv)
    if args.from_mmkv and args.inp:
        _fail("give one of --in or --from-mmkv")
    if args.from_mmkv and args.transpose_wkv:
        _fail("--transpose-wkv is only for --in source layouts")
    L, H, hs, D = geom["layers"], geom["heads"], geom["head_size"], geom["dim"]
    payload, _ = _encode_array(wkv.reshape(L * H * hs, hs), af.DTYPE_F32)
    tensors = [dict(kind=af.KIND_STATE_WKV, dtype=af.DTYPE_F32,
                    rows=L * H * hs, cols=hs, scale=1.0, payload=payload)]
    flags = af.STATE_FLAG_WKV
    if shift is not None:
        payload, _ = _encode_array(shift.reshape(L, 2 * D), af.DTYPE_F32)
        tensors.append(dict(kind=af.KIND_STATE_SHIFT, dtype=af.DTYPE_F32,
                            rows=L, cols=2 * D, scale=1.0, payload=payload))
        flags |= af.STATE_FLAG_SHIFT
    rwkv_meta = dict(state_dtype=af.STATE_DTYPE_F32, state_flags=flags)
    base_name = (args.base_model_name or
                 (os.path.basename(args.base_mmcf) if args.base_mmcf
                  else os.path.basename(args.from_mmkv)))
    name = args.name or os.path.splitext(os.path.basename(args.out))[0]
    blob = af.build_adapter(af.ADAPTER_TYPE_RWKV_STATE, geom, tensors, name,
                            base_name, rwkv_meta=rwkv_meta)
    if args.verify:
        _write_and_verify(args.out, blob, geom, tensors, "state")
    else:
        with open(args.out, "wb") as f:
            f.write(blob)
        print("state: %s, %d tensor(s), %d B" %
              (os.path.basename(args.out), len(tensors), len(blob)))


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data = f.read()
    out = {}
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        dtype = info.get("dtype")
        shape = list(info.get("shape") or [])
        a, b = info.get("data_offsets", [0, 0])
        if a < 0 or b < a or b > len(data):
            _fail("%s: bad data offsets for %s" % (path, name))
        buf = data[a:b]
        if dtype == "F32":
            arr = np.frombuffer(buf, dtype="<f4").astype(np.float32)
        elif dtype == "F16":
            arr = np.frombuffer(buf, dtype="<f2").astype(np.float32)
        elif dtype == "BF16":
            arr = (np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F64":
            arr = np.frombuffer(buf, dtype="<f8").astype(np.float32)
        else:
            _fail("%s: unsupported safetensors dtype %s for %s" % (path, dtype, name))
        if arr.size != int(np.prod(shape)):
            _fail("%s: shape %s does not match %d bytes of %s" %
                  (path, shape, len(buf), dtype))
        out[name] = arr.reshape(shape)
    return out


def _parse_lora_name(name):
    m = re.search(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.(.+)\.lora_([AB])"
                  r"(?:\.[^.]+)?\.weight$", name)
    if not m:
        if ".lora_" in name:
            _fail("unsupported LoRA tensor name: %s" % name)
        return None
    layer = int(m.group(1))
    group = m.group(2)
    target = group.split(".")[-1]
    if target not in af.LORA_TARGET_IDS:
        _fail("unsupported LoRA target module %r in %s" % (target, name))
    return layer, af.LORA_TARGET_IDS[target], target, m.group(3), group


def _pattern_value(patterns, module, full_name, default):
    if not patterns:
        return default
    for pat, val in patterns.items():
        p = str(pat).strip(".")
        if module == p or module.endswith("." + p) or full_name.endswith("." + p) or \
                fnmatch.fnmatchcase(module, p) or fnmatch.fnmatchcase(full_name, p):
            return int(val) if isinstance(default, int) else float(val)
    return default


def pack_lora(args):
    if not args.inp:
        _fail("lora needs --in <PEFT directory>")
    peft_dir = args.inp
    cfg_path = os.path.join(peft_dir, "adapter_config.json")
    st_path = os.path.join(peft_dir, "adapter_model.safetensors")
    pth_path = os.path.join(peft_dir, "adapter_model.bin")
    if not os.path.exists(cfg_path):
        _fail("%s has no adapter_config.json" % peft_dir)
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    if not args.base_mmcf:
        _fail("lora needs --base-mmcf to obtain the target geometry")
    geom = af.read_mmcf_geometry(args.base_mmcf)
    if geom["target_arch"] not in (af.TARGET_ARCH_DENSE_HYBRID, af.TARGET_ARCH_MOE):
        _fail("%s: LoRA targets dense/moe bases, adapter target_arch is %d" %
              (args.base_mmcf, geom["target_arch"]))
    default_r = int(cfg.get("r") or 0)
    default_alpha = float(cfg.get("lora_alpha", default_r))
    if default_r <= 0:
        _fail("%s: adapter_config.json has no positive r" % cfg_path)
    use_rslora = bool(cfg.get("use_rslora") or cfg.get("rslora"))
    rank_pattern = cfg.get("rank_pattern") or {}
    alpha_pattern = cfg.get("alpha_pattern") or {}
    dtype_name = args.dtype or str(cfg.get("lora_dtype") or "f32")
    if dtype_name not in DTYPE_ARG:
        _fail("unsupported lora dtype %r (choose f32, f16 or q8)" % dtype_name)
    lora_dtype = DTYPE_ARG[dtype_name]
    base_name = args.base_model_name or cfg.get("base_model_name_or_path") or \
        os.path.basename(args.base_mmcf)

    if os.path.exists(st_path):
        tensors_in = read_safetensors(st_path)
    elif os.path.exists(pth_path):
        try:
            import pth_reader
            tensors_in = _flatten_tensors(pth_reader.load(pth_path))
        except Exception as e:
            _fail("%s: cannot read adapter_model.bin (%s)" % (peft_dir, e))
    else:
        _fail("%s has neither adapter_model.safetensors nor adapter_model.bin" % peft_dir)

    mods = {}
    for name, arr in tensors_in.items():
        parsed = _parse_lora_name(name)
        if parsed is None:
            continue
        layer, tid, target, ab, group = parsed
        key = (layer, tid)
        ent = mods.setdefault(key, dict(layer=layer, target_id=tid,
                                        target=target, module=group))
        if ab in ent:
            _fail("duplicate LoRA %s tensor for layer %d %s" % (ab, layer, target))
        ent[ab] = np.asarray(arr, dtype=np.float32)
        ent[ab + "_name"] = name
    if not mods:
        _fail("%s: no LoRA A/B tensors found" % peft_dir)

    modules = []
    out_tensors = []
    for (layer, tid) in sorted(mods):
        ent = mods[(layer, tid)]
        if "A" not in ent or "B" not in ent:
            _fail("layer %d %s has only one of lora_A/lora_B" % (layer, ent["target"]))
        A, B = ent["A"], ent["B"]
        full_name = ent.get("A_name", "")
        module = ent.get("module", ent["target"])
        rank = _pattern_value(rank_pattern, module, full_name, default_r)
        alpha = _pattern_value(alpha_pattern, module, full_name, default_alpha)
        if A.ndim != 2 or B.ndim != 2:
            _fail("layer %d %s: LoRA tensors must be 2D, got A%s B%s" %
                  (layer, ent["target"], A.shape, B.shape))
        if A.shape[0] != rank or B.shape[1] != rank:
            _fail("layer %d %s: A%s / B%s do not match rank %d "
                  "(expected A [rank,in], B [out,rank])" %
                  (layer, ent["target"], A.shape, B.shape, rank))
        if rank <= 0 or rank > 255:
            _fail("layer %d %s: rank %d is out of 1..255" %
                  (layer, ent["target"], rank))
        scale = alpha / math.sqrt(rank) if use_rslora else alpha / rank
        if not math.isfinite(scale):
            _fail("layer %d %s: non-finite LoRA scale" % (layer, ent["target"]))
        pa, sa = _encode_array(A, lora_dtype)
        pb, sb = _encode_array(B, lora_dtype)
        a_rec = dict(kind=af.KIND_LORA_A, dtype=lora_dtype,
                     rows=int(A.shape[0]), cols=int(A.shape[1]),
                     scale=sa, payload=pa)
        b_rec = dict(kind=af.KIND_LORA_B, dtype=lora_dtype,
                     rows=int(B.shape[0]), cols=int(B.shape[1]),
                     scale=sb, payload=pb)
        out_tensors.extend([a_rec, b_rec])
        modules.append(dict(layer=layer, target_id=tid, rank=rank, scale=scale))
        print("module layer %d %-10s A=%s B=%s rank=%d scale=%.6g" %
              (layer, ent["target"], list(A.shape), list(B.shape), rank, scale))

    lora_meta = dict(default_r=default_r, lora_dtype=lora_dtype,
                     flags=af.LORA_FLAG_RSLORA if use_rslora else 0,
                     rslora=use_rslora, default_alpha=default_alpha)
    name = args.name or os.path.splitext(os.path.basename(args.out))[0]
    blob = af.build_adapter(af.ADAPTER_TYPE_LORA, geom, out_tensors, name,
                            base_name, lora_meta=lora_meta, modules=modules)
    if args.verify:
        _write_and_verify(args.out, blob, geom, out_tensors, "lora")
    else:
        with open(args.out, "wb") as f:
            f.write(blob)
        print("lora: %s, %d module(s), %d tensor(s), %d B" %
              (os.path.basename(args.out), len(modules), len(out_tensors), len(blob)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="kind", required=True)
    sp = sub.add_parser("state", help="pack RWKV state tuning adapter")
    sp.add_argument("--in", dest="inp", help="RWKV-PEFT .pth/.npz state file")
    sp.add_argument("--from-mmkv", help="extract RWKV state from an MMKV v6 prefix cache")
    sp.add_argument("--transpose-wkv", action="store_true",
                    help="transpose the last two WKV axes (source layout check)")
    sp.add_argument("--base-mmcf", help="base .mmcf container for geometry validation")
    sp.add_argument("--out", required=True)
    sp.add_argument("--name", help="adapter display name")
    sp.add_argument("--base-model-name", help="base model name recorded in metadata")
    sp.add_argument("--verify", action="store_true")
    sp.set_defaults(func=pack_state)
    lp = sub.add_parser("lora", help="pack a HF PEFT LoRA adapter")
    lp.add_argument("--in", dest="inp", required=True, help="HF PEFT adapter directory")
    lp.add_argument("--base-mmcf", required=True, help="matching base .mmcf container")
    lp.add_argument("--dtype", choices=sorted(DTYPE_ARG),
                    help="stored dtype (default: config lora_dtype or f32)")
    lp.add_argument("--out", required=True)
    lp.add_argument("--name", help="adapter display name")
    lp.add_argument("--base-model-name", help="base model name recorded in metadata")
    lp.add_argument("--verify", action="store_true")
    lp.set_defaults(func=pack_lora)
    args = ap.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
