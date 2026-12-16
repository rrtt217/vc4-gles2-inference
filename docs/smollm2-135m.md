# SmolLM2-135M

The model that named a limit the engine had backwards: what blocked it was not
the residual's range and not the FFN hidden, but the **rmsnorm's accumulator**.
It is the model whose pack reports a squared store overflowing by six orders of
magnitude, the first that needs `RMS_STORE=f32` to answer at all, and — unlike
LFM2.5 and BitCPM — the one whose numbers **do not agree between the two
machines**, for a reason that is still open.

This page is the operational record: what the model is, which container exists,
how to run it, what the numbers are on each machine, and what is still broken.
The chronological measurements are in
[`benchmarks.md`](benchmarks.md).

## The model

| | |
|---|---|
| layers | 30, all attention (no hybrid, no MoE) |
| dim / ffn | 576 / 1536 (SwiGLU) |
| attention | 9 q heads, 3 kv heads, head_dim 64, GQA, RoPE θ=100000 |
| vocab | 49152, **byte-level BPE** (`<\|im_start\|>`=1, `<\|im_end\|>`=2) |
| template | ChatML |
| source | `HuggingFaceTB/SmolLM2-135M-Instruct` |

Two consequences that cost time and are worth stating up front:

- **This is an English-only model.**  Use English prompts, English PPL and
  English evaluation batteries for SmolLM2-135M; do not run the house Chinese
  PPL or translation battery against it.  Its byte-level BPE chops Chinese into
  1.76 bytes/token, so a PPL over a different tokenizer is not a quality
  comparison, and it says nothing about SmolLM2 against MiniMind3 on the
  Chinese file.  Do not put the two numbers in the same column.
- **Its terminator is `<|im_end|>` (2) and its BOS is `<|im_start|>` (1).**  The
  packer's name lists put `eos` on `<|endoftext|>` (0).  Generation still stops
  because `stop` is `<|im_end|>`, but the metadata is wrong, so pack with
  `--bos 1 --eos 2`.  A Llama-with-ChatML model always needs that line until the
  packer prefers the source's own `eos_token`.

## The container

One: `models/smollm2-135m/smollm2-135m.q8q24.mmcf`, 164 MB, q8 body with a q24
residual (188 tensors).

```bash
# --in takes the HF directory as downloaded; the template is in
# tokenizer_config.json, so no --chat-template is needed.
python3 engine/tools/mmcf_pack.py --in models/smollm2-135m \
  --quant q8 --res q24 --seq 512 --template chatml \
  --name smollm2-135m --chat --bos 1 --eos 2 --verify
```

`--res q24` is not optional: the residual peaks at **26884.3** at layer 11,
which is 82% of the q24 rail and 210x the q16 one.  On q16 the model emits its
end token immediately.

`--bos 1 --eos 2` matches the source's own declaration (`<|im_start|>` /
`<|im_end|>`) and is what the shipped container records (`bos 1 eos 2 stop 2`).
The packer would otherwise derive `eos` as `<|endoftext|>` (0) from its name
lists.

## Running it

The one switch that matters is `RMS_STORE=f32`; without it the model answers with
its end token (Xe) or 24 tokens of raw bytes (Pi).

```bash
# laptop (Iris Xe)
MODEL=$PWD/models/smollm2-135m/smollm2-135m.q8q24.mmcf \
RMS_STORE=f32 KV=q16 SEQ=512 ./engine/engine_mm3 --chat \
  --prompt "What is the capital of France?" --gen 24 --greedy
```

On the board the same container and the same switches cost 23 s to the first
token; see the cost table below.

LoRA adapters are separate MMAD v1 files
([adapter-format.md](adapter-format.md)); `mmad_pack.py lora` packs a standard
HF PEFT directory against this base's geometry.  The engine applies them on
the GPU without modifying the base container: mount with `ADAPTER=...`,
`--adapter ...`, the REPL `/adapter PATH`, or the worker's adapter op.  See
[LoRA adapters](#lora-adapters) for the packed files, validation numbers and
limits.

## LoRA adapters

Two public English PEFT LoRA directories are packed against this base (the
base container is unchanged; the adapter files live beside it in the local
model store):

| adapter | PEFT source | MMAD | rank / alpha / scale | targets |
|---|---|---|---|---:|
| nada | `smollm2-135m/lora_nada` | `smollm2-135m.lora_nada.mmad` (9.8 MB) | 8 / 16 / 2 | q,k,v,o,gate,up,down × 30 layers |
| eternis | `smollm2-135m/lora_eternis` | `smollm2-135m.lora_eternis.mmad` (19.6 MB) | 16 / 32 / 2 | q,k,v,o,gate,up,down × 30 layers |

Both were packed f32 with
`uv run engine/tools/mmad_pack.py lora --in <peft_dir> --base-mmcf <q8q24> --out <mmad> --verify`.
Content FNV-64: nada `0x681555bc33d0753a`, eternis `0xed9f18cc4b327178`.

```bash
# Xe; on the Pi add GPU_LAYER=1 (the same container uses RMS_STORE=f32 KV=q16)
MODEL=$PWD/models/smollm2-135m/smollm2-135m.q8q24.mmcf \
  ADAPTER=$PWD/models/smollm2-135m/smollm2-135m.lora_nada.mmad \
  RMS_STORE=f32 KV=q16 SEQ=512 ./engine/engine_mm3 --chat \
  --system "You are a helpful assistant." \
  --prompt "What is the capital of France?" --gen 8 --greedy
```

`ADAPTER_ENABLE=0` keeps the file accepted but runs the exact base plan and
produces base-identical output/logits.  Mounting or switching adapters clears
the rolling token/KV cache and resets the conversation; dense disk prefix
caches written under an adapter are `MMKV1` version 5 and carry
`adapter_fnv64`, so a cache from another adapter or the base is refused.  The
runtime refuses MoE/encoder-decoder/BiCross/RWKV bases, chunked-FFN containers,
targets 7/8, `QKV_R3=1`, S24/I8_4 residuals, and any geometry mismatch.

### Quality and validation

English prose PPL on `engine/eval/data/ppl/en_prose.txt` (`SEQ=512`, span 512,
stride 256, 2583 scored tokens, 10 windows; Iris Xe `RMS_STORE=f32 KV=q16`,
measured 2026-12-16):

| weights | PPL | nll | output on "What is the capital of France?" (`--gen 8`, greedy) |
|---|---:|---:|---|
| base | **27.4726** | 8557.9654 | `The capital of France is Paris. Paris` |
| `lora_nada`, `ADAPTER_ENABLE=0` | **27.4726** | 8557.9654 | same as base, bit-identical logits |
| `lora_nada` | **27.5824** | 8568.2706 | `Paris is the capital of France. Paris` |
| `lora_eternis` | **31.9929** | 8951.4258 | `The capital of France is Paris.` |

The adapters change the English prose distribution modestly rather than
destroying it, and the SQuAD-style prompt shifts under nada as expected for a
QA fine-tune; eternis changes style more (higher prose PPL) while leaving the
first answer intact.  Compare only within this model and corpus; these are not
cross-tokenizer quality scores.

Numerical validation against the HF/PEFT oracle on a q8-dequantized copy of the
same base (2026-12-16): the engine's base all-F32 logits match the oracle at
mean |d| `0.1055`, cosine `0.99989`.  At the saved prompt the engine's full
nada delta has cosine `0.99665` (F32 streams; `0.99701` default q16) and norm
ratio `1.157` (F32) against the oracle; eternis F32 delta cosine `0.99732` and
norm ratio `1.067`.  Per-target F32 deltas (q/k/v/o/gate/up/down) agree at
cosine `0.92`–`0.999`.  A zeroed adapter reproduces the serial-FFN base logits
bit-for-bit on Xe (and the base greedy reply on the Pi).  The default Pi/Xe
numerical divergence noted below still applies to LoRA runs; the Pi was
validated for shared shader correctness and coherent greedy replies, not as a
PPL match to Xe.

Cost on Xe (single `DRAWCOUNT=1 TIMING=1` run, 2026-12-16; draw counts are
deterministic, timings are indicative): base 485 draws/token; `nada` and
`eternis` both take **815 draws/step** (down from 935 after fusing gate/up LoRA
delta + SwiGLU into `ffn_h_`; a 7-token `eternis` reply hitting EOS on step 8
divides 6485 draws by 7 and prints 926.4/token).  LoRA precompiles its shaders
at startup (`shader=0.0ms` on the first token), folds `scale` into B on upload,
supports `LORA_FMT=f32|bf16|q8` (default `f32`; `bf16` 2-wide and `q8` 4-wide
cut LoRA texture memory 2×/4× with matching greedy outputs and cosine `> 0.9999`
on `eternis`), and runs 2D batched prefill (`PREFILL_2D=8` is bit-identical to
`PREFILL_2D=0`, cutting 27-token Xe prefill from ~1.25 s to **0.20–0.22 s**).

## Why `RMS_STORE=f32`

It was not always stated that way.  The model was first recorded as having *two*
limits — a residual of 25982 at layer 11 and an FFN hidden of 3164 that "still
travels through an I16_2 texture" — and half of that was already stale, while
the other half named the wrong tensor.

**The FFN hidden was never the problem.**  The per-layer `2^-k` store (metadata
key 15) already absorbs it: the packer writes `k=5` for layers 11 and 28, and
the worst *stored* peak is **118.6** against the 128 rail.  The raw peak of
3268.2 never reaches a texture at that magnitude.

**The real limit is the rmsnorm's accumulator.**  It accumulates `sum(x^2)` per
lane into a **24-bit fixed-point** store that pins at 2048.  A lane holds
`dim/32 = 18` values, so at a residual peak of 26884 a lane's sum can reach
`18 * 26884^2 = 1.3e10` — 6.4e6 times the rail.  Once pinned, `inv_rms` is wrong
from layer 11 down, and the model answers with its end token (Xe) or with raw
bytes (Pi).

Nothing about the residual's *range* is involved: q24 holds 26884 at 82% of its
rail.  The same fact appears from three directions — MiniMind3 (~50), pocket
(~2300) and SmolLM2 (26884) all trip the packer's bound — and it is what makes
"the 2048 rail is a ~11 residual" a rule rather than an anecdote.

The packer prints the bound whenever `dim/32 * peak^2` exceeds 2048.

## Isolation, one switch at a time

Xe, `SEQ=512`, greedy, one prompt:

| configuration | answer | PPL |
|---|---|---:|
| container defaults (q24 residual, 24-bit rms) | empty | 4.4e55 |
| `FFN_HID=f32` alone | empty | — |
| `RES=f32` alone | `%` | — |
| **`RMS_STORE=f32` alone** | **`The capital of France is Paris. ...`** | **7.7157** |
| `RMS_STORE=f32 RES=f32 FFN_HID=f32` | correct | 7.6679 |
| `RMS_STORE=f32 RES=bf16 FFN_HID=bf16` | correct | 7.6906 |

So a q24 residual with q16 activation and FFN-hidden streams is within **0.62%**
of an all-f32 container, and the only stream that had to move is the one nobody
suspected.

Cross-check against the source weights: `ref_forward.py` on the same rendered
prompt (float32 numpy) gives argmax 504 `'The'`, top-5 `The / Paris / As / Bon /
I`, which is the first token the engine emits.  Greedy is deterministic across
two runs.

## Cost

**Xe** (`KV=q16 RMS_STORE=f32`): **11.3 ms/token** (88 tok/s),
derived from two gen lengths (2.05 s at 32, 4.59 s at 256), **515 draws/token**,
startup+prefill ~1.7 s.

**Pi Zero**, same container, `SEQ=512`, one prompt (`TIMING=1`):

| phase | measured |
|---|---:|
| container read | 5.66 s |
| upload (182 textures; 16.89 s wall, 2.22 s of it texture time) | 16.89 s |
| session ready | 23.04 s |
| prefill, ~40-token prompt | 22.86 / 23.58 / 24.05 s |
| **decode** (median of three) | **630.72 ms/token** |
| draws | 454/token |

1.59 tok/s, against pocket's 0.78 at `SEQ=512`; the cost law (135M vs 361M)
predicts that ratio.  Prefill is ~590 ms/token, i.e. as expensive per token as
decode: a prefill pass is a decode pass over two positions, so a 40-token prompt
is 20 of them, and the attention pass's width grows with `SEQ` (a 720-token PPL
file at `SEQ=512` took 26 minutes).

164 MB in a 320 MB CMA, with 209 MB of `CmaFree` left afterwards — see the CMA
invariant in [`../AGENTS.md`](../AGENTS.md) for why that figure is not an
occupancy.

## Pi Zero does not agree with Xe, and it is open

(2026-11-18, same container on both machines.)  The board answers `17*4` as
**220** against Xe's **68**, twice, deterministically, and `EXP=poly` does not
change it.  So it is arithmetic, and the logits say how much:

| logits vs the float32 numpy reference | mean abs diff | cosine |
|---|---:|---:|
| Xe, same container, same prompt | **1.079** | 0.996120 |
| Pi Zero | **3.490** | 0.981316 |

Both keep argmax 504 `'The'`, but the Pi sits 3.2x further from f32.  PPL agrees
(2026-11-18): **14.2941 on the board against 7.7157 on Xe** (720 tokens,
`SEQ=512`), and on a 236-token slice at `SEQ=256`, 12.4945 against 8.7143.

**The format axes are excluded, and that is the surprising part** (2026-11-18):
on the board, widening the streams makes the model *worse*, the opposite of Xe.

| config (`RMS_STORE=f32` always) | Pi | Xe |
|---|---:|---:|
| q24 residual, q16 act, q16 FFN hid | **12.4945** | **8.7143** |
| `RES=f32 FFN_HID=f32` | 13.4776 | 8.5863 |
| `RES=bf16 FFN_HID=bf16` | 13.2558 | 8.5892 |

Also excluded: the q16 decode (`Q16_DECODE=exact` moves the Pi's logits 3.490 →
3.400) and the exponentials.  What is left is the shared fixed-point path on VC4
itself.

**One measured lead**: `MATVEC_STRIP` — the matvec draws' fragment budget, which
reassociates the dot product — is a **no-op on Xe** (mean |d| = 0.000) and moves
this model's Pi logits by **12.677**, flipping the argmax and dropping the cosine
to 0.021 — while MiniMind3 q8 on the same board with the same switch prints its
pin **byte for byte**.  So the reassociation is not broken (it is exact on a
residual of ~50); it loses the model when the residual is 26884.  That is the
shape of a *precision-at-magnitude* problem, not a wiring bug.

**The next experiment** is a per-layer `HIDDEN_DUMP` diff between the two
machines to find where the 3.5-logit divergence enters.

**Do not cite a Pi number as this model's number.**  The board is usable (630
ms/token, correct answers) but its answer is not Xe's, and the gap is 4x what
MiniMind3 shows (0.36%).

## Known gaps

- **The CPU layer loop** that degenerated with `ACT_CPU=q16|f32` is retired
  (2026-12-16); the fused GPU layer loop is the only path.
- **The Pi/Xe divergence above** — no cause yet; the format axes are excluded.
- **No `--ppl` pin for this model** anywhere.  The house gate does not cover it,
  because its PPL is only comparable against itself and each machine needs its
  own number.
- **The `eos` metadata is wrong** in the container unless `--bos 1 --eos 2` was
  passed at pack time; `stop` masks it during generation.

## Measuring it

```bash
# the isolation that named the limit (Xe or Pi; on the Pi, expect the numbers above)
RMS_STORE=f32 KV=q16 SEQ=512 DRAWCOUNT=1 \
  ./engine/engine_mm3 --chat --prompt "What is the capital of France?" \
  --gen 24 --greedy

# the divergence: compare the same container on both machines against f32.
# ref_forward.py takes the HF directory positionally and an optional prompt.
python3 engine/tools/ref_forward.py models/smollm2-135m "What is the capital of France?" \
  --logits-out /tmp/smol.ref.bin
LOGITS_OUT=/tmp/smol.mmcf.bin RMS_STORE=f32 KV=q16 \
  ./engine/engine_mm3 --chat --prompt "What is the capital of France?" --gen 1
python3 engine/scripts/cmp_logits.py /tmp/smol.ref.bin /tmp/smol.mmcf.bin

# per-layer divergence between the machines (the open experiment): dump the same
# prompt on each and diff the per-layer rows
HIDDEN_DUMP=1 RMS_STORE=f32 KV=q16 \
  ./engine/engine_mm3 --chat --prompt "What is the capital of France?" \
  --gen 1 > /tmp/xe.hidden     # the board writes /tmp/pi.hidden with its own binary
```

The reference dump must be over the *same token ids* the engine consumed, so
render the prompt once and pass `--ids` if the two tokenizers could disagree.
