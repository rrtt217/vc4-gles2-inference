"""Read a torch zip checkpoint (`pytorch_model.bin`) without torch.

A HuggingFace release that predates safetensors -- and the BitCPM-CANN family,
which ships only this -- publishes `pytorch_model.bin`: a zip holding `data.pkl`
and one member per storage.  `mmcf_hf` needs names, shapes and float32 arrays,
and that is all this returns, so a container can be packed from such a
checkpoint on a machine with no torch installed.

Layout (stable since torch 1.6, the zipfile format):

    data.pkl                a pickle of {name: _rebuild_tensor_v2(storage, ...)}
    data/<key>              the storage bytes, little endian
    version, byteorder      ignored

bfloat16 is the top half of an fp32, so widening is exact; `float16`, `float32`
and `float64` are read with the dtype the pickle names, not guessed from the
file size (`half` and `bfloat16` are both two bytes).

    from pth_reader import load
    tensors = load("pytorch_model.bin")     # name -> numpy array

The loader materialises every tensor (866 MB of bf16 here becomes 1.7 GB of
fp32), which is what the packer does anyway.
"""
import pickle
import zipfile

import numpy as np

# torch's storage class name (lower-cased, `Storage` stripped) -> (numpy dtype, bytes)
DTYPES = {"bfloat16": ("<u2", 2), "half": ("<f2", 2), "float": ("<f4", 4),
          "float32": ("<f4", 4), "double": ("<f8", 8), "float64": ("<f8", 8),
          "uint8": ("u1", 1), "int8": ("i1", 1), "int16": ("<i2", 2),
          "int32": ("<i4", 4), "int64": ("<i8", 8), "bool": ("?", 1)}


class _Unpickler(pickle.Unpickler):
    """Rebuild `_rebuild_tensor_v2` calls out of the zip's storages."""

    def __init__(self, f, zipf, prefix):
        super().__init__(f)
        self.zipf = zipf
        self.prefix = prefix
        self._storages = {}

    def find_class(self, mod, name):
        if mod == "torch._utils" and name == "_rebuild_tensor_v2":
            return lambda st, off, size, stride, *a, **k: dict(
                storage=st, offset=off, size=size, stride=stride)
        if mod == "torch" and name in ("Size", "Tensor"):
            return tuple
        if mod == "collections" and name == "OrderedDict":
            import collections
            return collections.OrderedDict
        if mod == "torch" and name.endswith("Storage"):
            return name                    # the dtype, as a string
        return super().find_class(mod, name)

    def persistent_load(self, pid):
        kind, dtype, key = pid[0], pid[1], pid[2]
        numel = int(pid[4])
        kind = str(kind)
        dtype = getattr(dtype, "__name__", str(dtype)).replace("Storage", "").lower()
        if kind != "storage":
            raise SystemExit("pth_reader: unsupported persistent id %r" % (pid[:2],))
        name = None
        for cand in (self.prefix + str(key), self.prefix + "data/" + str(key)):
            if cand in self.zipf.namelist():
                name = cand
                break
        if name is None:                   # torch 2 writes `data/<key>`
            raise SystemExit("pth_reader: the zip has no member for storage %r" % (key,))
        cache_key = (name, dtype, numel)
        cached = self._storages.get(cache_key)
        if cached is not None:
            return cached
        nd, _ = DTYPES[dtype]
        arr = np.frombuffer(self.zipf.read(name), dtype=nd, count=numel)
        val = ("storage", dtype, arr)
        self._storages[cache_key] = val
        return val


def _unwrap(obj):
    """The state dict, and whatever else the checkpoint boxed next to it.

    A HF export pickles the state dict at the top level, but a training script
    usually saves a wrapper: `{"model": state_dict, "cfg": {...}, "step": 34000}`.
    MiniYuanYuan publishes exactly that, and reading it as a flat name->tensor
    map silently yields {} rather than an error -- the empty dict looks like "no
    tensors" and the caller packs nothing.  So unwrap one level: the state dict
    is the first value that is itself a dict of tensors, and the rest is
    returned for a caller that wants the architecture config.
    """
    if any(isinstance(v, dict) and "storage" in v for v in obj.values()):
        return obj, {}
    for key in ("model", "state_dict", "model_state_dict"):
        sub = obj.get(key)
        if isinstance(sub, dict) and any(isinstance(v, dict) and "storage" in v
                                         for v in sub.values()):
            return sub, {k: v for k, v in obj.items() if k != key}
    return obj, {}


def _is_contiguous(size, stride):
    exp = 1
    for s, st in zip(reversed(size), reversed(stride)):
        if s > 1 and st != exp:
            return False
        exp *= s
    return True


def load(path, meta=False, raw_bf16=()):
    """{tensor name: numpy array}, every one widened to float32.

    `meta=True` returns `(tensors, rest)`, where `rest` holds the wrapper's
    non-tensor entries (a training script's `cfg`, `step`, `best_val`).

    `raw_bf16` names tensors to hand back as their stored `uint16` instead of
    widening them.  An RWKV-7a DeepEmbed table is 65536 x 1024 bf16 *per layer*:
    widening twelve of them costs 3.2 GB of RAM for a table the packer merges
    and quantises in 4096-row chunks, so it asks for the raw bytes and converts
    one chunk at a time.
    """
    keep = raw_bf16 if callable(raw_bf16) else (lambda n: n in set(raw_bf16))
    with zipfile.ZipFile(path) as z:
        pkl = [n for n in z.namelist() if n.endswith("data.pkl")]
        if not pkl:
            raise SystemExit("pth_reader: %s has no data.pkl (not a torch zip)" % path)
        prefix = pkl[0][: -len("data.pkl")]
        u = _Unpickler(z.open(pkl[0]), z, prefix)
        obj = u.load()
        u._storages.clear()

    obj, rest = _unwrap(obj) if isinstance(obj, dict) else (obj, {})
    out = {}
    for name in list(obj.keys()):
        rec = obj.pop(name)
        if not isinstance(rec, dict) or "storage" not in rec:
            continue                        # a non-tensor entry (e.g. a str)
        _, dtype, flat = rec["storage"]
        size, stride = tuple(rec["size"]), tuple(rec["stride"])
        n = int(np.prod(size))
        off = int(rec["offset"])
        if _is_contiguous(size, stride):
            a = flat[off: off + n]
        else:                               # materialise through the stride
            byte_strides = tuple(int(st) * flat.itemsize for st in stride)
            a = np.lib.stride_tricks.as_strided(flat[off:], shape=size,
                                                strides=byte_strides).copy()
        if keep(name):
            if dtype != "bfloat16":
                raise SystemExit("pth_reader: %s is %s, not bfloat16" % (name, dtype))
            out[name] = a.reshape(size)
            continue
        if dtype == "bfloat16":
            a = (a.astype(np.uint32) << 16).view(np.float32)
        elif dtype != "float32":
            a = a.astype(np.float32)
        out[name] = a.reshape(size)
    return (out, rest) if meta else out