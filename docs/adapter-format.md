# MMAD v1 adapter container

An adapter is a separate self-contained file next to an unmodified MMCF base
container.  This keeps the base bytes (and its GPU weight textures) untouched,
avoids storing a second copy of the model, and lets one file describe either a
RWKV state-tuning initial state or a set of low-rank LoRA updates.

`MMAD` v1 is little-endian and has no implicit padding.  The header carries an
`adapter_type`; unknown types, unknown versions and unknown metadata keys are
refused, never ignored.  The single layout definition is
[`engine/tools/adapter_format.py`](../engine/tools/adapter_format.py), mirrored
by the C++ parser in
[`engine/src/core/adapter.cpp`](../engine/src/core/adapter.cpp).

## Header (64 bytes)

| offset | size | field | meaning |
|---:|---:|---|---|
| 0 | 4 | `magic` | `MMAD` bytes |
| 4 | 2 | `version` | container framing version, `1` |
| 6 | 2 | `adapter_type` | `1 = rwkv_state`, `2 = lora` |
| 8 | 2 | `header_size` | `64` |
| 10 | 2 | `flags` | reserved, must be `0` |
| 12 | 4 | `n_tensors` | number of 48-byte tensor records |
| 16 | 4 | `meta_offset` | `64` |
| 20 | 4 | `meta_size` | metadata TLV bytes, padded to 4-byte alignment |
| 24 | 8 | `data_offset` | start of the tensor data area, 16-byte aligned |
| 32 | 8 | `file_size` | must equal the actual file size |
| 40 | 4 | `crc32` | CRC-32 of bytes `0..39`; `0` means not written |
| 44 | 20 | `reserved` | must be zero |

Header fields are written little-endian.  The CRC-32 is the standard reflected
polynomial `0xEDB88320` used by zlib and the MMCF header.

## File layout

```
0        64-byte header
64       metadata TLV block (meta_size bytes; zero padding to 4-byte alignment)
...      48-byte tensor records (n_tensors, immediately after metadata)
align16  tensor data area (data_offset; each tensor offset 16-byte aligned)
```

Tensor record offsets are relative to `data_offset`.  Bytes between the end of
the record table and `data_offset`, and between 16-byte-aligned payloads, are
zero.  Tensor payloads must not overlap.

The 48-byte tensor record is the MMCF v2 record layout:

| offset | size | field | meaning |
|---:|---:|---|---|
| 0 | 2 | `id` / `kind` | tensor kind (`0x01`, `0x02`, `0x10`, `0x11`) |
| 2 | 1 | `dtype` | `0 = f32`, `1 = f16`, `2 = q8` |
| 3 | 1 | `flags` | reserved, zero |
| 4 | 1 | `group` | reserved, zero |
| 5 | 1 | `pad` | zero |
| 6 | 4 | `rows` | element rows |
| 10 | 4 | `cols` | element columns |
| 14 | 8 | `offset` | byte offset from `data_offset`, 16-byte aligned |
| 22 | 8 | `bytes` | payload length (`rows * cols * dtype size`) |
| 30 | 4 | `crc32` | CRC-32 of the payload bytes; required |
| 34 | 4 | `scale` | q8 dequantisation scale (1 for f32/f16) |
| 38 | 2 | `aux` | zero |
| 40 | 8 | reserved | zero |

Adapter tensor storage codes are independent of MMCF weight dtypes:
`f32` is 4 bytes per value little-endian, `f16` is IEEE binary16 little-endian,
and `q8` is one signed int8 byte per value multiplied by the record's `scale`.
All tensor payloads are row-major.  A record's CRC must be non-zero and match
its payload; records carrying zero CRC are refused.

## Metadata TLV

Each entry is `<HHI>` little-endian: `key` (u16), `type` (u16, always `1`), and
`payload` length (u32), followed by the payload.  Duplicate keys and missing
required keys are refused.  The metadata block is padded to 4 bytes with zeros.

| key | payload | meaning |
|---:|---|---|
| 1 | `<B3x6i>` | `target_arch` u8 + pad3 + `dim, hidden, layers, heads, kv_heads, head_size` int32 |
| 2 | NUL-terminated string | human-readable adapter name |
| 3 | NUL-terminated string | source base model name (display/guard only) |
| 4 | `<Q>` | `content_fnv64` of the typed payload |
| 10 | `<BBBB>` | RWKV state: `state_dtype`, `state_flags`, pad, pad |
| 20 | `<HBBf>` | LoRA: `default_r`, `lora_dtype`, `flags`, `default_alpha` |
| 21 | repeated `<HBBf>` | LoRA modules: `layer`, `target_id`, `rank`, `scale` |

`target_arch` is `1 = dense/hybrid`, `2 = moe`, `3 = rwkv7`, `4 = encdec`.
`rwkv_state` requires `target_arch = 3`; `lora` requires `1` or `2`.  Loading
compares every geometry field against the loaded base model's geometry (`dim`,
`hidden`, `layers`, `heads`, `kv_heads`, `head_size`, plus the architecture),
and refuses a mismatch with the differing field named.

`content_fnv64` is FNV-1a 64-bit (offset basis `14695981039346656037`, prime
`1099511628211`) over each tensor record in table order: the 18 bytes
`<HBBBBIIf>` of `kind, dtype, 0, 0, 0, rows, cols, scale`, followed by that
record's raw payload bytes.  Offsets, CRCs and metadata names are not part of
the hash.  The parser recomputes it and refuses a mismatch.

## RWKV state (`adapter_type = 1`)

Key 10 carries `state_dtype = 0` (f32 only), `state_flags` where bit 0 means
`has_wkv` (required) and bit 1 means `has_shift`, and two zero pad bytes.  The
tensor table has exactly one or two records in this order:

| kind | name | shape | layout |
|---:|---|---|---|
| `0x01` | `state_wkv` | `[layers * heads * head_size, head_size]` | f32 `[layer][head][value_row][key_col]` |
| `0x02` | `state_shift` | `[layers, 2 * dim]` | f32, first `dim` values are `shift_att`, next `dim` are `shift_ffn` |

`v_first` is not stored: the first token of a layer overwrites it.  The WKV
matrix is row-major: layer `l` head `h` value row `i` key column `j` is at
element index `(((l * heads + h) * head_size + i) * head_size + j)`.  The shift
record is optional and must be absent when bit 1 is clear.

`mmad_pack.py state --from-mmkv` extracts the state from an MMKV version 6 or 7
prefix cache written by the engine: its header field order supplies geometry,
then the `wkv`, `shift_att` and `shift_ffn` f32 arrays are copied into the two
records above.  MMKV version 7 adds a `u64 adapter_fnv64` after the `flavour`
field (0 for the base, the active adapter's `content_fnv64` otherwise) so a
disk cache cannot be resumed under a different adapter; version 6 files read
as hash 0.  For an RWKV-PEFT `.pth` or `.npz` checkpoint, full-array names
(`wkv`, `wkv_state`, `state_wkv`, `shift`, `state_shift`, `shift_att`,
`shift_ffn`) and per-layer `blocks.<l>.att...` / `blocks.<l>.ffn...` names are
accepted.  RWKV-PEFT `--peft state` checkpoints store one
`blocks.<l>.att.time_state` tensor of shape `[heads, head_size, head_size]` per
layer and no shift tensors; the packer combines them into a WKV-only state.
A source whose last two WKV axes are transposed needs the explicit
`--transpose-wkv` flag; the shape is square, so the packer cannot infer that
orientation, and `--verify` checks the chosen layout byte for byte.

## LoRA (`adapter_type = 2`)

Key 20 fields: `default_r` (u16), `lora_dtype` (`0 = f32`, `1 = f16`,
`2 = q8`), `flags` (bit 0 = `rslora`), and `default_alpha` (f32).  Every tensor
record's dtype must equal `lora_dtype`.

Key 21 is the per-module table in tensor-table order.  Each entry is
`layer` (u16), `target_id` (u8), `rank` (u8, `1..255`), and `scale` (f32).  For
each module entry `i`, tensor record `2*i` is `kind 0x10` (`lora_A`) with shape
`[rank, in_dim]`, and record `2*i + 1` is `kind 0x11` (`lora_B`) with shape
`[out_dim, rank]`.  Duplicate `(layer, target_id)` entries are refused.

| target_id | projection | in_dim | out_dim |
|---:|---|---|---|
| 0 | `q_proj` | `dim` | `dim` |
| 1 | `k_proj` | `dim` | `kv_heads * head_size` |
| 2 | `v_proj` | `dim` | `kv_heads * head_size` |
| 3 | `o_proj` | `dim` | `dim` |
| 4 | `gate_proj` | `dim` | `hidden` |
| 5 | `up_proj` | `dim` | `hidden` |
| 6 | `down_proj` | `hidden` | `dim` |
| 7 | `in_proj` | reserved for hybrid conv | reserved |
| 8 | `out_proj` | reserved for hybrid conv | reserved |

The stored `scale` already folds the LoRA scaling rule: `alpha / rank`, or
`alpha / sqrt(rank)` when `rslora` is set.  `alpha` and per-module `rank`
overrides come from the HF PEFT `adapter_config.json` (`rank_pattern` and
`alpha_pattern` support exact names, suffixes and shell-style matches).  The
PEFT reader accepts `q/k/v/o_proj` and `gate/up/down_proj` names in Llama and
SmolLM2 layouts, with `in_proj`/`out_proj` mapped to the reserved slots.  For
`f16`, the record scale is `1`; for `q8`, `mmad_pack.py` quantises each tensor
with a symmetric per-tensor scale `max(|v|) / 127` and stores it in the
record's `scale`, clipping to `[-127, 127]`.

## LoRA runtime

A LoRA adapter is applied on the GPU without rewriting the base container:
`Session::set_adapter` validates the base/adapter geometry and uploads each
module's A and B tensors as exact F32 textures, then rebuilds the execution
plan.  The engine computes `h = A*x` once per shared input (q/k/v and gate/up
share one A pass) and adds `scale * B*h` into the existing projection or
residual stream; the frozen base matvecs keep their original kernels.

Supported bases are dense transformer containers (including non-chunked FFN
SmolLM2) with targets `0..6`; MoE, encoder-decoder, BiCross and chunked-FFN
containers, and the reserved hybrid conv targets `7/8`, are refused at mount.
The dense runtime requires `QKV_R3=0`, a q24/f32 projection store and a
residual format with one or two values per texel (I16/I24/BF16/F32; S24 and
I8_4 are refused).  When a layer has a gate or up LoRA delta the FFN plan is
forced to `SplitSerial` so both pre-activation rows are visible before SwiGLU;
q/k/v with LoRA disables the fused cross-q path.  The 2-D batched prefill path
is disabled under an active LoRA adapter (the serial/prefill path is used).

Every LoRA output draw is split into `kDrawCap` viewport strips and every F32
texture is limited to the GL target bound: VC4 needs both (`1536`-wide draws
silently drop their render target, and the stacked gate/up B tensor is packed
horizontally as `[gate rank | up rank] x hidden` to stay under VC4's 2048-texel
image limit).  `ADAPTER_ENABLE=0` keeps the adapter file accepted for display but clears
the GPU LoRA state and rebuilds the base plan, so output and logits are
bit-identical to an adapterless run with the same switches.

The CLI `--adapter PATH` / `ADAPTER=`, the REPL's `/adapter PATH`, `/adapter
off`, `/adapter` and the worker's `{"op":"adapter","path":...}` /
`{"op":"adapter","off":true}` all mount the same runtime path.  Mounting or
unmounting clears the rolling token/KV cache.  Dense disk prefix caches record
the active adapter's `content_fnv64` in `MMKV1` header version 5 (base caches
keep versions 2/3/4 and read an absent hash as 0); a cache built under another
adapter, or under the base, is refused with an `adapter_fnv64 mismatch` line.
RWKV state snapshots use MMKV version 7 for the same isolation.

On SmolLM2-135M the public `lora_nada` (rank 8, scale 2) and `lora_eternis`
(rank 16, scale 2) adapters run on Xe and on the Pi Zero; English prose PPL at
`SEQ=512` is base `27.4726`, `ADAPTER_ENABLE=0` `27.4726`, nada `27.5824` and
eternis `31.9929` (2026-12-16, Iris Xe, `RMS_STORE=f32 KV=q16`).  Zero-delta
adapters reproduce the serial base logits bit-for-bit on Xe, and the Pi-run
zero adapter reproduces the base greedy reply.  Full-adapter logits against an
HF/PEFT q8-dequantized oracle agree in direction and magnitude (`cos 0.997`
for both adapters with all-F32 streams); see
[`smollm2-135m.md`](smollm2-135m.md) for the prompt/PPL protocol and limits.

## Tooling

`mmad_pack.py` needs numpy (and `pth_reader.py` for torch zip checkpoints); run
it through `uv run` or the checkout Python environment.  `adapter_format.py`
and `mmad_dump.py` are stdlib-only so the gate and board can read containers
with bare `python3`.

```bash
# RWKV state from an MMKV v6/v7 prefix cache, checked against the base geometry
uv run engine/tools/mmad_pack.py state --from-mmkv /tmp/state.mmkv \
  --base-mmcf models/rwkv7/packed/rwkv7-g1d-0.1b.q8r.chat.mmcf \
  --out /tmp/state.mmad --verify

# RWKV-PEFT state file (add --transpose-wkv if the source axes are swapped)
uv run engine/tools/mmad_pack.py state --in /tmp/state.npz \
  --base-mmcf models/rwkv7/packed/rwkv7-g1d-0.1b.q8r.chat.mmcf \
  --out /tmp/state.mmad --verify

# HuggingFace PEFT LoRA directory (adapter_config.json + adapter_model.safetensors)
uv run engine/tools/mmad_pack.py lora --in /tmp/peft_dir \
  --base-mmcf models/minimind3/minimind3.q8.mmcf --out /tmp/lora.mmad --verify

# Inspect and verify a container
python3 engine/tools/mmad_dump.py /tmp/state.mmad --check
python3 engine/tools/mmad_dump.py /tmp/lora.mmad --tensors --values
```

`Adapter::load()` in `engine/src/core/adapter.h` parses the same layout,
decodes every payload to row-major floats, and exposes the geometry, RWKV
state metadata, LoRA module table and per-module tensor indices for the engine.
The engine mounts an `rwkv_state` adapter with `--adapter PATH` (or `ADAPTER=`),
the REPL's `/adapter PATH` / `/adapter off`, or the worker's
`{"op":"adapter","path":...}` control line; `Session::zero_rwkv_state()` copies
its WKV and token-shift template into the live recurrent state, and
`ADAPTER_ENABLE=0` runs the zero state for an ablation.  A dense LoRA adapter
uses the same mount path and `ADAPTER_ENABLE=0` skips its deltas; see
[LoRA runtime](#lora-runtime).
`engine/tests/test_adapter.cpp` exercises the parser's positive and negative
cases; `engine/gate/test_mmad_format.py` checks the Python layout against the
C++ constants and round-trips synthetic RWKV-state and LoRA containers, wired
into `make -C engine check`.

## Refusals

The reader fails closed on: a bad magic, version, adapter type, header size,
flags or reserved header bytes; a header CRC mismatch when the CRC field is
non-zero; a `file_size` field that differs from the file; a misaligned
metadata/data offset or an overflowing metadata/record/data section; duplicate
or unknown metadata keys; missing required keys; a non-NUL-terminated or
embedded-NUL string; a zero/mismatched tensor CRC; overlapping tensor
payloads; a payload size that disagrees with shape and dtype; a content hash
mismatch; a geometry mismatch with the target model; and type-specific shape,
flag, dtype, rank or duplicate-module violations.
