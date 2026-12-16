# RWKV-7 (Goose)

The third architecture this engine runs, and the first one that is **not a
transformer block**: no qkv, no KV cache, no softmax, no RoPE.  Each layer keeps
one 64x64 recurrence matrix a head plus two token-shift vectors, so the state is
`O(1)` in context length — 2.36 MB at 0.1B, against a KV cache that grows with
every token.  That is why the engine grew a **third layer loop**
(`Session::forward_rwkv`) rather than a branch in the two it had; the block itself
is in [`engine-internals.md`](engine-internals.md) under "RWKV-7 (recurrent)
block", the container format in
[`checkpoint-container.md`](checkpoint-container.md) under "v4".

**Delivered, and not being optimised further** (2026-11-17).  It runs on Iris Xe
and on the Pi Zero, the CPU and the fused GPU loops agree to within PPL, and the
regression gate pins both.  It is also *not competitive*: on the board 0.1B costs
~0.97 s/token and scores below the smaller models beside it
([`evaluation.md`](evaluation.md)), so the speed work stopped where the
measurements said it should ("Known gaps" below).  The 0.4B is desktop-only.

## The model

| | |
|---|---|
| containers | `models/rwkv7/packed/` — 0.1B and 0.4B, `q8` / `q8r` / `q4`, chat and numeric, plus the RWKV-7a DeepEmbed container ("DeepEmbed" below) |
| 0.1B shape | 12 layers, dim 768, FFN 3072, 12 heads of 64, low rank 64/64/32/128, 191M params, 143.7M MAC/token |
| 0.4B shape | 24 layers, dim 1024, FFN 4096, 16 heads of 64, the same ranks plus a gate at 128, 450.8M params, 393M MAC/token |
| state | `heads x 64 x 64` f32 a layer (2.36 MB at 0.1B, 6.29 MB at 0.4B) + `2 x dim` token shift; **constant in context length** |
| activations | LayerNorm, not RMSNorm: mean and variance, with a bias vector, five times a layer |
| FFN | squared-ReLU on one matrix (`W_cm_key`, `W_cm_value`), not a fused SwiGLU pair |
| vocab | 65536, **untied** head (two `65536 x dim` matrices, 34.9% of 0.1B's MAC) |
| tokenizer | greedy longest match over a 65536-entry list, **no BPE merge** — `encode_greedy`, mode selected by the container's arch |
| template | the vendor's short one: `User: …\n\nAssistant:` plus the `<think` markers |
| specials | bos 0, eos 261 (the text `"\n\n"`), stop 261, `add_bos 0` |
| metadata | key 16 (arch and hyper-parameters), key 17 (the head input's scale — see below) |

## Containers

Two container fields exist because of this model and are documented where they
belong: **key 16** carries `arch, head_size, r_w, r_a, r_v, r_g, norm_eps` and a
gate flag, and **key 17** carries `logit_shift`, because the final LayerNorm's
output peaks at **315.6** — 2.5x the q16 rail — so the engine writes `x * 2^-k`
and the packer folds `2^k` into every logits tile's scale.

| file | size | what |
|---|---:|---|
| `rwkv7-g1d-0.1b.q8.mmcf` | 191.8 MB | numeric only (no tokenizer, no template) — pure forward tests |
| `rwkv7-g1d-0.1b.q8.chat.mmcf` | 192.7 MB | one scale a matrix, tokenizer and template embedded |
| `rwkv7-g1d-0.1b.q8r.chat.mmcf` | 193.5 MB | `--q8-row-scale` — **the pinned container** |
| `rwkv7-g1d-0.1b.q8r.q24.chat.mmcf` | 193.5 MB | the same body with a q24 residual (`--res q24`) |
| `rwkv7-g1d-0.1b.q4.chat.mmcf` | 158.9 MB | 4-bit body — runs, but Chinese degenerates into repetition |
| `rwkv7-g1d-0.4b.q8r.chat.mmcf` | 454.9 MB | **the 0.4B to ship** |
| `rwkv7-g1d-0.4b.q8.chat.mmcf` | 453.4 MB | one scale a matrix: PPL 7.04 against q8r's 6.34 |
| `rwkv7-g1d-0.4b.q4.chat.mmcf` | 334.9 MB | 4-bit: collapses into tag repetition in generation |

**The row scale is worth its 0.2% of file size** at 0.4B: `rkv[12]` has a row
skew of 103, and one scale a matrix costs +0.70 PPL there (+0.11 at 0.1B).  All
four matrices of the block (rkv, wo, cm_key, cm_value) take q8, q4 and
`--q8-row-scale` without a new kernel.

`cm_key` is `3072 x 768` at 0.1B, above VC4's 2048-row draw limit, so
`split_rwkv` cuts the channel-mix the way `split_ffn` cuts a dense FFN (Xe does
not trigger it, and the cosine is unchanged).  The 0.4B's FFN is 4096 = 2x2048 —
exactly on the line where a VC4 draw is silently dropped — which is the other
reason 0.4B stays on the desktop.

## Run

```bash
cd engine
# Xe, the pinned path: q8r chat container, fused GPU loop
MODEL=../models/rwkv7/packed/rwkv7-g1d-0.1b.q8r.chat.mmcf \
RWKV_GPU=1 KV=q16 SEQ=512 ./engine_mm3 --chat \
  --system "You are a helpful assistant." \
  --prompt "用一句话介绍你自己。" --gen 32 --greedy

# the same container on the RWKV CPU loop (`RWKV_GPU=0`) — a SEPARATE pin, not comparable
MODEL=../models/rwkv7/packed/rwkv7-g1d-0.1b.q8r.chat.mmcf \
RWKV_GPU=0 KV=q16 SEQ=512 ./engine_mm3 --chat --prompt "用一句话介绍你自己。" --gen 32

# Pi Zero (runtime dir, no checkout)
MODEL=models/rwkv7/packed/rwkv7-g1d-0.1b.q8r.chat.mmcf \
RWKV_GPU=1 KV=q16 SEQ=512 ./bin/engine_mm3_pi --chat \
  --system "You are a helpful assistant." --prompt "用一句话介绍你自己。" --gen 32 --greedy
```

* The fused loop (the `rwkv_*` builders in `shaders_rwkv.cpp`) is the default;
  `RWKV_GPU=0` runs the same mathematics on the CPU with GPU matvecs, which is
  the reference path.  **Cross-path acceptance is PPL, never the greedy string**:
  the two loops differ by temp-0 chaos on a 0.1B, and `AGENTS.md` says so.
* The elementwise ops, residual stream, constant vectors, token-shift states,
  and WKV state all travel as **bit-cast f32 in RGBA8 textures** (`XFormat::F32`,
  `floatBitsToUint` / `uintBitsToFloat`, ESSL 3.00); without an ES3 context the
  WKV state stays on the CPU (`RWKV_WKV_CPU=1` forces that path).  Upgrading the
  full RWKV-7 pipeline from fixed-point (`I16_1`/`I24_1`) to `XFormat::F32`
  closed the ~0.13 nats/token gap to the pure-f32-math Q8R oracle (`+0.0019`
  nats on Xe, `+0.0023` nats on Pi Zero) while also speeding up Pi Zero VC4
  decode (~31%, 0 QPU register spills).
* `SEQ` is not clamped for this architecture and there is no KV texture to clamp
  to: `SEQ=32768` runs, bounded only by memory.
* A prompt prefills through the batched path by default: `RWKV_PREFILL=1` applies
  the matvecs to a block of `RWKV_PREFILL_N` tokens and keeps the recurrence per
  position.  `RWKV_PREFILL=0` restores the serial per-token prefill.  With both
  the fused GPU loop and `rwkv_q8_batch_h2` speaking `XFormat::F32` (`x_f32enc`),
  batched prefill and serial prefill now agree bit-for-bit on logits (measured
  2026-12-10 on Xe across `data/ppl_test.txt` 100/200/350/500-char prefixes:
  `KL=0.000000 nats`, `max|d|=0.000000`, `top1=4/4`; on Pi Zero VC4,
  `RWKV_PREFILL_CHECK=1` reports 0 diffs across all matrices/rows).  `gpu_ser`
  and `cpu_ser` agree to 1 q16 LSB of the logits head (`max|d|=0.003906`,
  `mean|d|=0.000016`).
* The batched path needs the container's matrices to advertise `WStage::Batch`
  (`WeightType::INT8` and `WeightType::INT4`, including mixed `q4`+`q8r`
  containers; see [`quantization.md`](quantization.md)), and its one-time probe
  compares the batched kernel with the serial matvec on the first projection
  before any token is committed: past max|d| 1.0 it falls back to the serial
  prefill for the whole session.  `RWKV_PREFILL_H2` (H=2 interleaved
  `x_f32enc`, 1 row per texel over a `(rows/2) x 2*bh` strip so VC4 2x2 quads
  run at full occupancy without q16 loss) is selected for all-`INT8` groups when
  `act_fmt_ == XFormat::F32`; `RWKV_PREFILL_H2=0` or any group containing an
  `INT4` matrix uses the H=1 layout so `x_q8_batch` and `x_q4_batch`
  (`Q4BatchRow` / `Q4BatchRow4`) write into the same staging target and single
  read-back.  Measured 2026-12-11 on Xe (0.1B g1d, `data/ppl_test.txt`, 420
  tokens, ~128-tok prompt): pure `q4` (`--head-q4`) prefills in 4.40 s vs
  15.80 s serial (**3.59x**), PPL `10.7936` vs `10.7936` (0 diffs under
  `RWKV_PREFILL_CHECK=1` across `rgba4`, `Q4_FMT=0`, and `RWKV_GPU=0`);
  balanced mixed (`--quant-preset balanced --head-q4`) prefills in 3.18 s vs
  13.50 s serial (**4.24x**), PPL `8.9419` vs `8.9419`.

### The 0.4B has three tiers, and they are not interchangeable

| tier | flags | when |
|---|---|---|
| production | `--temp 1.0 --topp 0.3 --repeat-penalty 1.2 --seed 42 --gen 80` | every chat, translation and explanation request: 20 of 20 sampled runs (10 prompts x greedy/sampled) produced readable output inside 80 tokens, both translation directions included |
| tripwire | `--greedy --gen 16` | determinism and regression checks only.  Greedy is **not** usable for open-ended or translation prompts on this checkpoint |
| thinking | `--thinking --gen 400` or more, and check that `</think>` closes | only to watch the chain; never to get an answer |

Greedy is a tripwire because the nothink template does not stop this checkpoint
opening its own `<think>`: `--greedy --gen 200` spends the whole budget reasoning
on both translation prompts and never emits an answer, and the `--thinking`
variant is still inside an unclosed block at 200 tokens.  The same prompts under
the card's preset answer inside 80 and translate, where the 0.1B only repeated
its source (six runs, all rc=0, in `models/rwkv7/phase2-direct/`).

## State-tuning adapters

RWKV recurrent state adapters use the separate MMAD v1 container
([adapter-format.md](adapter-format.md)): an `rwkv_state` record carries the
f32 WKV state `[layers, heads * head_size, head_size]` and the optional f32
token-shift vectors `[layers, 2 * dim]` (`shift_att` then `shift_ffn`), plus the
base geometry it must match.  `v_first` is not stored.

Mount one with `--adapter PATH` (or `ADAPTER=`), the REPL's `/adapter PATH` and
`/adapter off`, or the worker's `{"op":"adapter","path":"..."}` /
`{"op":"adapter","path":"off"}` control line.  The loader refuses a wrong
target architecture or any geometry mismatch against the loaded container, and
unmounts the adapter on a model swap.  On mount and on every state reset
(`/clear`, a new turn after an abort, a PPL window, and so on),
`Session::zero_rwkv_state()` copies the adapter template into the live state
and marks the host state dirty for the fused GPU loop; the same template is
followed by the CPU loop, `RWKV_WKV_CPU=1`, the batched prefill, and DeepEmbed
containers.  `ADAPTER_ENABLE=0` keeps the adapter mounted but applies the zero
initial state instead, for the ablation A/B.

An MMKV version 7 prefix cache records `adapter_fnv64` after the `flavour`
field and in its `.json` sidecar: the active adapter's `content_fnv64`, or 0
when no adapter is active (including under `ADAPTER_ENABLE=0`).  Loading a
cache with a different hash is refused with a line naming both hashes; old
version 6 files are read as hash 0 and therefore only load without an active
adapter.  `mmad_pack.py state --from-mmkv` accepts both versions.
`mmad_pack.py state --in` also packs an RWKV-PEFT `--peft state` checkpoint
directly: its per-layer `blocks.<l>.att.time_state` tensors form the WKV-only
state (no shift record), and the trained CUDA-kernel orientation matches the
engine without `--transpose-wkv`.

## Quality

Perplexity, `engine/data/ppl_test.txt`, `SEQ=512`, the container's own tokenizer
and template (not comparable with the transformer rows: different tokenizer,
different `SEQ`):

| container | path | PPL | nll |
|---|---|---:|---:|
| 0.1B q8r | GPU fused (`RWKV_GPU=1`, Xe, F32 pipeline) | **8.1255** | 2.0950 |
| 0.1B q8r | RWKV CPU loop (`RWKV_GPU=0`, Xe, F32 pipeline) | **8.1255** | 2.0950 |
| 0.1B q8r | GPU fused (`RWKV_GPU=1`, Pi Zero VC4, F32 pipeline) | **8.1286** | 2.0954 |
| 0.1B q8r | pure-f32-math Q8R oracle (numpy, same ids) | 8.1103 | 2.0931 |
| 0.1B q4 | GPU fused (`RWKV_GPU=1`, Xe, F32 pipeline) | **10.1877** | 2.3212 |
| 0.1B q4 | pure-f32-math Q4 oracle (numpy, same ids) | 10.1816 | 2.3206 |
| 0.1B f32 oracle (numpy, unquantized weights) | — | 8.1014 | 2.0920 |
| 0.4B q8r | GPU fused (pre-F32 baseline, 2026-11-17) | **6.3432** | 1.8474 |
| 0.4B q8 | GPU fused (pre-F32 baseline, 2026-11-17) | 7.0384 | 1.9514 |
| 0.4B q4 | GPU fused (pre-F32 baseline, 2026-11-17) | 7.7273 | 2.0448 |
| 0.4B f32 oracle | — | 5.7405 | 1.7476 |

Re-measured on 2026-12-10 after upgrading the RWKV-7 pipeline to bit-cast
`XFormat::F32` (421 tokens, `SEQ=512`).  Compared to the pre-F32 `rwkv7-opt`
baseline (`60adbb5` / `5686c8b`: Xe `9.1966` GPU / `9.2605` CPU; Pi Zero
`9.4464` GPU), `0.1B q8r` drops by **-0.1238 nats** on Xe and **-0.1502 nats**
on Pi Zero, landing within `+0.0019` nats (Xe) and `+0.0023` nats (Pi Zero) of
the pure-f32-math Q8R oracle (`8.1103`), and `0.1B q4` drops from `12.4115` to
`10.1877` (`+0.0006` nats from its Q4 oracle `10.1816`).  On Pi Zero VC4, the
native ESSL 3.00 bit-cast also cuts `q8r` decode latency from `1304.6 ms/tok`
(`658c80c`, same session) to `818.8–894.7 ms/tok` with 0 QPU register spills,
and produces the exact same greedy string as Iris Xe.

The three batteries are in [`evaluation.md`](evaluation.md), which owns the
protocol: **multiple choice must run in completion mode** (`--completion`), because
the chat template's first token is the think marker's `>`, not a letter, and the
instruction-following and translation rows use the model card's sampling preset
(`--temp 1.0 --topp 0.3 --repeat-penalty 1.2`) instead of greedy.  The summary:

| 0.1B q8r | score | the models beside it |
|---|---:|---|
| multiple choice, 100 items, completion | 0.240 / 0.310 (2 seeds) | LFM2.5-230M 0.380 / 0.400 |
| instruction following, 24 cases | 0.250 | LFM2.5-230M 0.562 / 0.542 |
| translation, 30 sentences, chrF | 0.099 | LFM2.5-230M 0.328 / 0.368 |

On the board that is the whole verdict: **~0.97 s/token for a model that scores
below a 230M transformer which costs 566 ms a token** (2026-11-16 numbers,
`benchmarks.md`).  The 0.4B is the opposite story — PPL 6.34 against 9.29, and in
generation a qualitative jump: it answers 北京 where the 0.1B answers 上海/成都,
and it translates instead of repeating the source sentence — but it needs 453 MB
of texture, so it is Iris Xe only.

## DeepEmbed (RWKV-7a)

A second family on the same block (`rwkv7a-g1d-0.1b-20260212-ctx8192`: the
191.1M-parameter backbone above plus an **816M-parameter per-token table**).
The channel mix's `relu(x W_k)^2` is multiplied by a vector that depends on the
token being run, so the same weights answer differently for every id.  The
container half — key 24, kinds `0x2C`–`0x2E` and the embedded non-mmap tail — is
in [`checkpoint-container.md`](checkpoint-container.md) under "DeepEmbed".

| | |
|---|---|
| container | `models/rwkv7/packed/rwkv7a-g1d-0.1b.q8r.chat.mmcf` (~1008 MB single self-contained file: ~199.6 MB mapped prefix + 771.0 MiB non-mmap tail) |
| pack | `mmcf_pack.py <pth> --de-quant q8-row …`; a DeepEmbed source without `--de-quant` is refused, and so is `--de-quant` on a plain RWKV-7 source |
| table | 65536 tokens x 12 layers x 1024 values; q8-row is 12,288 B a token (three pages) plus 3 MiB of scales, which stay resident |
| read path | `pread` + `POSIX_FADV_DONTNEED` into a fixed LRU of `DE_CACHE_MB` MiB (default 8 = 682 token records) |
| ablation | `RWKV_DE=0` runs the block without the modulation |
| swap gate | `engine/scripts/swap_matrix.py` runs a `deepembed` chain (dense → 7a → plain 7 → 7a → dense) and compares every turn with a fresh process |
| refusal | key 24 without the three kinds, the kinds without key 24, key 24 outside an RWKV container, or a missing/short/mismatched embedded tail: the file does not run |

```bash
cd engine
MODEL=../models/rwkv7/packed/rwkv7a-g1d-0.1b.q8r.chat.mmcf \
RWKV_GPU=1 KV=q16 SEQ=512 ./engine_mm3 --chat \
  --system "You are a helpful assistant." --prompt "用一句话介绍你自己。" --gen 48 --greedy
```

### What it measures

`engine/data/ppl_test.txt`, `SEQ=512`, 421 predicted tokens, measured 2026-12-13
on the `rwkv-deepembed` branch (single self-contained `.mmcf`).  The Xe rows are
Iris Xe; the VC4 rows are Pi Zero VC4:

| path | PPL | nll |
|---|---:|---:|
| RWKV CPU loop (`RWKV_GPU=0`, Xe) | **7.3365** | 1.9929 |
| fused GPU loop (`RWKV_GPU=1`, `RWKV_DE_GPU=0` host DE, Xe) | **7.3365** | 1.9929 |
| fused GPU loop (`RWKV_GPU=1`, `RWKV_DE_GPU=1` GPU DE, default, Xe) | **7.3483** | 1.9945 |
| fused GPU loop, **q4-g32 inline tail** (`RWKV_DE_GPU=1`, Xe) | **7.5193** | 2.0175 |
| `RWKV_DE=0`, RWKV CPU loop (Xe) | 6069.0466 | 8.7110 |
| `RWKV_DE=0`, fused loop (Xe) | 6069.0185 | 8.7110 |
| fused GPU loop (`RWKV_GPU=1`, `RWKV_DE_GPU=1` GPU DE, default, **Pi Zero VC4**) | **7.3491** | 1.9946 |
| fused GPU loop (`RWKV_GPU=1`, `RWKV_DE_GPU=0` host DE, **Pi Zero VC4**) | **7.3369** | 1.9929 |
| `RWKV_DE=0`, fused loop (**Pi Zero VC4**) | 6089.1725 | 8.7143 |
| numpy oracle, q8-row table, f32 backbone | 7.2996 | — |
| numpy oracle, q8-row table, simulated q8r backbone | 7.3470 | — |

Against the plain 0.1B's pinned 8.1255 (2026-12-10) that is **-0.1005 nats a
token** (`-0.1021` on host DE), and GPU DE agrees with host DE to `+0.0118` PPL
(`+0.0016` nats) on `RWKV_CM_H2=1` and chunked `TEX_LIMIT=2048` (`7.3481` vs
`7.3364`) — cross-path acceptance is PPL, never the greedy string, as above.
The `q4-g32` inline tail (`512 MiB` tail, `8,192 B/token`) matches its simulated
`q8r + q4-g32` numpy oracle (`7.5193` vs `7.5163`).  The ablation proves the
table is read: the same weights score 6069 without it, and `RWKV_DE=0` reaches
**both** layer loops while allocating zero cache or scale RAM.

Greedy chat answers in coherent Chinese — `我是一个AI助手，我只是一个语言模型，不会真正讲话。我可以回答各种问题，但是我不会讲故事、讲笑话` — which is a different string from the plain 0.1B's pinned greedy prefix; the two checkpoints are different models, so that is expected rather than a regression.

### What it costs

- **Zero mid-layer host syncs (`RWKV_DE_GPU=1`, default).**  `de_s1` and `de_s2`
  upload at init as per-row `q8r` textures (~1.5 MB total at 0.1B vs 5.9 MB f32),
  `de_s0` uploads as F32 (~0.15 MB), and one persistent `rank x (layers * rank)`
  F32 `semb` texture (`48 KB` at 0.1B) updates once per token before Layer 0.
  Each layer runs `rwkv_de_s1` -> `rwkv_de_ss` -> `rwkv_de_s2 + s0` directly on
  GPU into H=2 `RT_DEMOD_H2` / `RT_DEMOD2_H2`, cutting decode syncs from
  `30.75/tok` (`RWKV_DE_GPU=0`, 24 mid-layer `glFinish` / `glReadPixels`) to
  `7/tok` (`RWKV_DE=0`: `6.75/tok`) at `+48` tiny draws/tok (`561` vs `512.75`,
  `573.125` vs `524.875` under `TEX_LIMIT=2048`).  `RWKV_DE_GPU=0` restores host
  `sync() + de_modulate() + upload` for A/B attribution.
- **The H2 channel-mix path stays active when the table is on.**
  `rwkv_q8_h2` fuses `sqrelu(s) * mod[row]` into its epilogue (`act=4`,
  sampling H=2 `M` at exact pixel centers), so `w1`/`w2` (and VC4 chunked
  `w1a`/`w1b`/`w2a`/`w2b` + `rwkv_res_add2_h2`) keep the H=2 strip layout (-60
  draws/token vs `RWKV_CM_H2=0` under `TEX_LIMIT=2048` + `RWKV_DE_GPU=0`: 521
  vs 581).  `RWKV_CM_H2=0` restores H=1 channel-mix, and `RWKV_PROFILE=1`
  reports the DE step as `de=` (`0.31 ms/layer` on GPU DE vs `1.34 ms/layer` on
  host DE).
- **Iris Xe decode A/B (`--gen 48 --greedy`, 34-tok prompt, median of 3
  interleaved rounds after warmup, 2026-12-13):** `RWKV_DE_GPU=1` **36.83
  ms/token** (prefill 0.357 s) vs `RWKV_DE_GPU=0` **47.84 ms/token** (prefill
  0.373 s) vs `RWKV_DE=0` **33.35 ms/token** (prefill 0.353 s) — GPU DE cuts
  76% of the DeepEmbed decode gap (-11.01 ms/tok, -23.0%).
- **Host RAM governance & single-`pread` inline scales.**  `de_s1`/`de_s2`/`de_s0`
  stay borrowed on file-backed mmap (`MADV_DONTNEED` after GPU upload, re-faulted
  on demand for CPU prefill), `DeepEmbedStore` allocates its `DE_CACHE_MB` pool
  lazily in 32-slot chunks (0 bytes allocated under `RWKV_DE=0`), and `q4-g32` /
  `q8-g32` pack per-token group scales inline (`scale_off == 0`), cutting a
  `q4-g32` tail from 608 MiB (2 `pread`s/miss) to **512 MiB** (`8,192 B/token`,
  1 `pread`/miss).
- **Pi Zero VC4 GPU-DE verification (2026-12-13, `7ef3549`):** `rwkv_q8_h2`
  (`act=4`) derives the H=2 `M` texture coordinate from integer `r` (`mx=r/2`)
  rather than raw `gl_FragCoord`, because VC4 mis-sampled raw `gl_FragCoord`
  after the dot loop (PPL **287.6092** before vs **7.3491** after, 0 QPU
  register spills and 0 GL/FBO errors).  Fixing `GPU::upload()`'s early
  `return;` on `prebiased`/`T3`/`INT6` (reclaiming **28.3 MB** of `w2a`/`w2b`
  column-slice copies on 2048-capped VC4) plus `malloc_trim(0)` cuts `--gen 8`
  process `max_VmSwap` from `51,116 kB` to `10,392 kB` (`pswpout` `20,136 ->
  5,475` pages) while keeping PPL bit-exact (**7.3491**).  Warm `--gen 48` (no
  `drop_caches`) reads **855.32 ms/tok** on `RWKV_DE_GPU=1` (`max_VmSwap=0 kB`)
  vs **970.67** on `RWKV_DE_GPU=0` (`15,552 kB`) vs **761.42** on `RWKV_DE=0`
  (`0 kB`) vs **799.22** on plain 0.1B (`9,468 kB`).  Under `RWKV_PROFILE=1`
  (`--gen 6`), the true net DE cost on VC4 is ~50 ms/tok (`gpu layers`:
  `756.39 ms` vs `707.65 ms`, driven by 48 FBO passes in `de=` ~`46.4 ms` plus
  `2.39 ms` average cold 12 KB `pread`; `key_a`/`key_b` remain identical to
  `RWKV_DE=0`); system-wide OS swap activity (`pswpin` `1,042–9,916` pages)
  still keeps end-to-end board decode speeds non-quotable.


| # | what | status |
|---|---|---|
| 1 | **the board's speed is the q8 texture kernel's floor**, not a leftover inefficiency: both loops sit at 0.97–1.04 s/token (~127–145 MMAC/s against the dense path's 283), and the sync/draw reductions (167→73 syncs, 1879→1855 draws, a different cm split, token-shift ping-pong) each moved the board by <2% | accepted; optimisation stopped 2026-11-17 |
| 2 | **prefill is the wall, not decode**: the recurrence is per position, so batching only covers the matvecs (on Xe, 54-tok prompt prefills at 7.44 ms/tok with `H2=1` vs 8.20 ms/tok with `H2=0`; on Pi Zero, 34-tok prompt prefills at 370.6 ms/tok).  Since the 2026-12-10 `XFormat::F32` upgrade (including `x_f32enc` on `rwkv_q8_batch_h2`), batched prefill and serial prefill agree bit-for-bit on logits (`KL=0.000000 nats`, `max|d|=0.000000` on Xe; 0 diffs under `RWKV_PREFILL_CHECK=1` on Pi Zero VC4) | batched prefill is default-on |
| 3 | **the chat markers are a weak point of the checkpoint**: the 0.4B invents `<translation_output>`, `<answer>` wrappers and, worst, echoes the user turn as `<user>…</user>`; the 0.1B q8 body answers `\n<user_input>\n…`.  Rendering and token ids were checked and are identical to the oracle, so this is the model, not the template | documented, not fixable here |
| 4 | **`--thinking` is not a switch this family honours the way the dense models do**: the 0.1B g1d was trained to open `<think>` itself, so the no-think template does not suppress it, and two translation prompts spent all 80 tokens inside the block | use `--thinking` deliberately and give it budget |
| 5 | **two-position dense prefill is not applicable**, because the WKV recurrence is per position; use `RWKV_PREFILL=1` instead | by design |
| 6 | **the prefix cache is a state snapshot, not a KV copy**: MMKV version 7 holds the WKV f32 state plus both token-shift vectors, a fixed ~2.4 MB at 0.1B whatever the prompt length.  Because the prefill loops do not agree (gap 2), the file records `state_flavour` — bit 0 the fused GPU loop, bit 1 the batched prefill — and a load under a different loop is refused with a line naming both; version 7 also records `adapter_fnv64` and refuses a cache whose active adapter differs (version 6 files read as hash 0).  The same configuration round-trips to the identical reply in all four combinations.  `--build-prefix-cache` runs the same prefill loop a chat turn would | implemented 2026-12-09 |
| 7 | **0.4B is desktop-only**: 453 MB of texture against a ~170 MB board budget | by size |
| 8 | **DeepEmbed runs on the board, but its speed is not measured cleanly**: PPL parity holds (7.3369 against Xe's 7.3366) and the ablation works on both loops, yet every timed run swapped, so the ~+326 ms/token the DeepEmbed path costs is a swapping number; a quotable row needs a reboot and a zero `pswpin` delta | measured 2026-12-13, not quotable |

## Measuring it

```bash
cd engine
# PPL against the pinned container; the two loops are separate pins
MODEL=../models/rwkv7/packed/rwkv7-g1d-0.1b.q8r.chat.mmcf \
RWKV_GPU=1 KV=q16 SEQ=512 ./engine_mm3 --ppl data/ppl_test.txt

# where a layer diverges: RWKV_DUMP (per layer attn/LN/w-a-g/state checksums)
MODEL=... RWKV_DUMP=/tmp/rwkv.txt RWKV_GPU=1 ./engine_mm3 --ppl data/ppl_test.txt

# the reference: the official pip package, not a re-implementation
pip install rwkv==0.8.32   # plus torch on CPU; RWKV_V7_ON=1 before the import
python3 models/rwkv7/official/pth_to_safetensors.py   # pth -> the fla naming
python3 engine/tools/ref_rwkv.py ...                  # the numpy f32 oracle
```

The oracle to trust is the official `rwkv` package with `RWKV_V7_ON=1` (or its
`RWKV-v7/rwkv_v7_demo_rnn.py`); on the same g1d pth it agrees with the numpy
forward at **cos 1.00000000, max abs 8e-5, 12/12 greedy tokens**, and llama.cpp's
Q5_K_M GGUF agrees 8/8 on argmax.  Do **not** use
`train_temp/rwkv7_train_simplified.py` as the reference: its decay is
parameterised `-softplus(...)-0.5`, which is not `exp(-sigma(z)/sqrt(e))` of the
published weights.  The vocab file matters too — the pip package ships it CRLF
(1,159,262 B) and HF ships it LF (1,093,733 B), so the packer tolerates both.

The regression pins live in the machine's local override and there is **one pair
per loop**: `RWKV_GPU_EXPECT` / `RWKV_GPU_PPL_EXPECT` for the fused loop (the
default) and `RWKV_EXPECT` / `RWKV_PPL_EXPECT` for the CPU one, with
`RWKV_PPL_SEQ` shared.  The gate follows the engine default unless `RWKV_GPU=0`,
compares against that loop's own pair, and records which loop and which pair it
used.  The two are not comparable: the greedy prefix is a different string by
design and PPL is what decides between them.
