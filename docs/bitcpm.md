# BitCPM-CANN-0.5B

The first model in this repository whose **weights are ternary and exact**: 168 of
its 169 matrices are `{0, ±s_row}` (37.3% zeros), so the q8 body is a *lossless*
copy of them — `±s_row -> ±127` and `127/127 = 1`, so the reconstruction error is
exactly zero, which is the opposite of what q8 does to Gaussian weights.  It is
MiniCPM4-0.5B trained with 1.58-bit QAT on Ascend and released as
`openbmb/BitCPM-CANN-0.5B`; the weights are pseudo-quantized bf16, so nothing
about running it needs CANN or an NPU.

| | |
|---|---|
| container | `models/bitcpm-0.5b/bitcpm-0.5b.q8.mmcf` (434 MB) |
| shape | dim 1024, 24 layers, 16 heads / 2 kv, FFN 4096, vocab 73448 (tied head), 434M params |
| template | MiniCPM4's own (ChatML variant, no system special case), embedded as key 9 |
| specials | bos 1, eos 2, stop 73440 (`<|im_end|>`), `add_bos 1`, `seg_prefix 1` |
| residuals | default `RES=q16` (peak 41), `RMS_STORE=f32` **required** (lane sums 5.4e4) |
| FFN hidden | peak 184 at layer 23, so key 15 stores that layer `*2^-1` |

## Run

```bash
cd engine
MODEL=../models/bitcpm-0.5b/bitcpm-0.5b.q8.mmcf RMS_STORE=f32 \
KV=q16 ./engine_mm3 --chat \
  --prompt "用一句话介绍你自己。" --gen 32 --greedy
```

`RMS_STORE=f32` is not optional: the residual's lane sums reach 5.4e4 against
the 24-bit store's 2048 and the answer degenerates without it (the same switch
SmolLM2 needs, for the same reason).  On Iris Xe this is 52.5 ms/token decode (median of three, 46.3 / 53.8 / 52.5) and
~1 s of prefill for a 34-token prompt (2026-11-18, `TIMING=1`, `KV=q16`).

## Pack

```bash
python3 engine/tools/mmcf_pack.py --in models/bitcpm-0.5b --quant q8 --seq 1024 \
  --tok models/bitcpm-0.5b/bitcpm.tok \
  --out models/bitcpm-0.5b/bitcpm-0.5b.q8.mmcf \
  --name bitcpm --template chatml --chat --system "" \
  --chat-template templates/minicpm4.jinja --head-dedup \
  --bos 1 --eos 2 --stop 73440 --add-bos 1
```

`--in` takes the directory as it comes from HuggingFace: the release ships only
`pytorch_model.bin`, and `mmcf_hf.load_minimind` reads that torch zip through
`engine/tools/pth_reader.py` when there is no `model.safetensors`, so no
conversion step and no torch install.

`--head-dedup` is right here: the head is tied, and after the fold (below) the
two readers want the *same* scale, so the vocabulary costs nothing.

## Two things the container states that no other container does

**Metadata key 18 — the rope table.**  The model's `rope_scaling` is
`longrope` with 32 per-dimension factors, i.e. 32 different bases on a 64-wide
head, which one theta cannot express.  In this checkpoint `short_factor ==
long_factor` and `max_position_embeddings == original_max_position_embeddings`,
so the table is *static* and the packer writes it (`freq_i = theta^(-2i/head_dim)
/ factor_i`).  A `longrope` whose two tables differ, or that stretches, is
refused by name: the container has room for one table.

**Metadata key 10's third byte — the prefix policy.**  The tokenizer is
SentencePiece (`▁` marks a word start) and the reference runs its normalizer on
every text run between added tokens, so `user` after `<|im_start|>` is
`▁user` (3060), not `user` (1836).  The engine's historical behaviour puts one
marker at the front of the whole prompt; with `seg_prefix` set it marks every
run.  Measured on this model: logits cosine 0.912 with the old behaviour,
1.000000 with the container saying what it wants (a byte-level vocabulary
produces the same tokens either way, which is why this is a container field and
not a new default).

## The three constants are folded at pack time

MiniCPM applies `scale_emb = 12` to the embedding, `scale_depth/sqrt(layers) =
1.4/sqrt(24)` to every residual increment, and divides the head's input by
`hidden/dim_model_base = 4`.  The block is RMSNorm-only and bias-free, so its
output is exactly invariant to a rescaling of the residual stream and all three
fold into weights the container already stores with an f32 scale each:

```text
embedding table   kept exactly as the checkpoint writes it   (k = 1/scale_emb)
o_proj / down_proj rows   x (scale_depth/sqrt(layers)) / scale_emb
rms_final         x (dim_model_base/hidden) / (k*scale_emb)  = x 0.25
```

`k` is free; `k = 1/scale_emb` is the choice that keeps the *head's* input at
1/4 (RMS 0.25, comfortable in the q16 activation store) instead of 1/48 (RMS
0.02, five steps of the store -- the logits come out as noise).  Measured
against a float32 forward of the same checkpoint: cosine 0.885 with `k = 1`,
0.9868 with `k = 1/scale_emb`, and the folded model against the unfolded one
1.000000 (`docs/benchmarks.md`).

The fold is also what makes `RES=q16` enough: the residual peak is 41 in these
units instead of 802.

## Quality and agreement with the float reference

Iris Xe, `RMS_STORE=f32`, greedy, 2026-11-19 (the two containers re-measured
after the t3 kernel work moved them; the cross-model tables are in
[`evaluation.md`](evaluation.md)).  The t3 cells were measured before the
layer-0 FFN gate-row fix (`4c5b189`, 2026-11-20); the q8 cells are unaffected
by it.

| | |
|---|---|
| multiple choice, 100 items (`engine/eval/bench_mc.py`) | **acc 0.690**, acc_cal 0.660, fmt 0.690, p_gold 0.637, null 0.254 ± 0.040, zh 0.62 / en 0.78 (10.9 sigma over the null) |
| the same battery on the **t3 container** | acc 0.710, acc_cal 0.700, fmt 0.700, p_gold 0.653, null 0.253 ± 0.040, zh 0.64 / en 0.78 — the two are inside one null sd (0.04) |
| the same two, for the cost | 5800 ms an item at q8 against 3992 at t3 (Xe is bandwidth-bound here) |
| instruction following, 24 cases x 3 seeds (`eval_ifeval.py`, greedy) | pass **0.500** on both containers, `hard pass` 0.500, zh 0.500 / en 0.500; the failed-check lists are identical cell for cell (`json_valid`+`json_keys` 6+6, `bullets` 6, `max_words` 9, `max_chars` 6, `max_lines`/`absent_regex`/`contains_none`/`regex` 3 each) |
| translation, 30 sentences (`eval_translate.py`, greedy) | q8 chrF **0.495** (zh→en 0.511, en→zh 0.479), t3 0.468 (0.521, 0.415); exact 0.100 against 0.067, and t3 leaks the source script less (0.007 against 0.035 of characters) |
| same battery, for scale | pocket qat 0.480, LFM2.5-230M 0.380, MiniMind3 q8 0.220 |
| `--ppl` on `engine/data/ppl_test.txt`, SEQ=768 | 35.5598 (nll 3.5712, 247 tokens; 2026-11-19, both the on-disk container and a fresh pack of the recipe) |
| `--ppl`, SEQ=256 (a short span) | **35.6726** on Xe (247 tokens) against **34.1065** on the Pi Zero (246 tokens), 2026-11-20 after the gate-row fix (`4c5b189`); the two machines' containers are different packs one corpus token apart, so each number is comparable to its own history (41.3734 / 41.4572 before the fix), not to the other machine's |
| logits vs the float32 numpy forward (`models/bitcpm-0.5b/probe_forward.py`) | KL 0.018 nats, top-20 19/20, entropy 1.546 vs 1.512 |
| per-token nll on a 667-token mixed text, 4 positions | mean 3.107 against 3.024 |

Instruction following separates the two containers not at all -- the same 36 of
72 attempts, failing the same checks -- and multiple choice and translation
separate them inside one null sd (sd 0.04 on 100 items, about 0.06 on 72
attempts).  Read these as "the two bodies are the same model", not as a ranking;
the only cell that is repeatably different is the en→zh half of the translation
battery (0.479 against 0.415), which is where 2 bits of weights and per-row
scales have the least room.  The absolute level is the 0.5B ternary model's own:
half the format instructions fail.

None of that gap is the weights: the two files carry the same ternary body, and
what differs is rounding -- the 2-bit path takes the residual as a packed pair
(`res_fmt_` I16_2), so the rmsnorm's 32 lane sums divide the row differently.
The column-major texel layout is what moved t3 from acc 0.680 / fmt 0.670 (the
row-major reading) to the numbers above, while q8 reproduced its four figures
exactly through that change -- the check that the q8 path itself did not move.

The `--ppl` path encodes without the leading space marker (it treats the file as
a continuation), and this model pays 16 nats on its first token when the marker
is missing; the median position is nll 2.86.  PPL is not comparable across
tokenizers anyway (a 73448-entry Chinese-first vocabulary against SmolLM2's
49152 byte-level one): the number here is a within-model regression pin, not a
ranking.

The chat answer is fluent at 32 tokens on both containers
(`你好，我是AI助手，我的名字是李华，我是一个基于人工智能技术的程序，我的主要职责是提供信息、解答问题和执行任务。`)
and it stops on `<|im_end|>` when the prompt is short enough to be answered in
one paragraph.

## The 2-bit ternary container

`--quant t3` writes the body at 2 bits a weight (dtype 7, 16 weights an RGBA8
texel, four a byte, bit 0 magnitude and bit 1 sign, plus the per-row scale plane
the q8 path already has).  It is only written for a matrix that *is* per-row
ternary: `t3mat()` certifies that, and it decodes what it wrote and refuses if
the round trip is not exact, so the format cannot quietly lose a bit.

```bash
python3 engine/tools/mmcf_pack.py --in models/bitcpm-0.5b --quant t3 --seq 1024 \
  --tok models/bitcpm-0.5b/bitcpm.tok \
  --out models/bitcpm-0.5b/bitcpm-0.5b.t3.mmcf \
  --name bitcpm --template chatml --chat --system "" \
  --chat-template templates/minicpm4.jinja --head-dedup \
  --bos 1 --eos 2 --stop 73440 --add-bos 1
```

`models/bitcpm-0.5b/bitcpm-0.5b.t3.mmcf` is 167.5 MB against the q8 container's
435.4 MB.  **The body is equivalent, and so is the kernel.**  Expanded
back to the q8 levels it stands for (`T3_EXPAND=1`, the packer's acceptance route
and the oracle the kernels are diffed against) the same file scores **35.6132**
where the q8 container scores 35.5598, so the ternary weights lose nothing.
The 2-bit matvec path itself measures **35.6726** (SEQ=768, 247 tokens,
2026-11-20) -- +0.0015 nats/token over the expansion, 0.17%.  Before the
layer-0 FFN gate-row fix (`4c5b189`, 2026-11-20) the same path measured
38.1541, and the 7% gap that reading implied was the uninitialized gate row,
not the format: the fix allocates the pair chunk's two-row target before the
first draw instead of reallocating it between the two row draws.  The chat
answer stays fluent and `fmt` stays 1.000 on a 10-item multiple-choice slice.

The **2-bit matvec runs on both machines** -- 24 layers, the
same answer from Xe and from the board:

| | decode | note |
|---|---:|---|
| Iris Xe | 37.8 ms/token | prefill 0.75 s |
| Pi Zero (VC4) | 1283.5 ms/token | median of 6, 2026-12-07, `SEQ=512`; the 2026-11-20 reading was 1288 (median of 3); prefill 28.2 s then, 8.4 s with `PREFILL_2D` |

The board decode dropped from 1323 ms/token with the signbit weight decode
(`6fee221`, 2026-11-20): the sign is bit-cast into a float
(`0x3F800000|(sign<<31)`) instead of `mag*(1-2*sign)`, which pairs the integer
shift/or with the final mul and drops the ~5-QIR floor.  Byte-identical logits
on both machines; `probes/t3dec_probe` prices the isolated single-row decode at
3.01 ns/MAC against 3.46 (-13%), and the 2-row pair kernel the FFN/wo/w2
actually run at 2.03 against 2.21 (-8%).  The model win is ~3% (median
1326 -> 1288, every new sample below every old one) because the pair kernel
already amortizes the decode over twice the MACs.  2.03 ns/MAC is this kernel
shape's floor on VC4: the fetch-only arm is 0.66, the decode adds ~1.4 at its
algebraic minimum (~8 ops/weight), and the T-MAC group-LUT idea does not
transfer -- a random-access texture LUT pays the 100-cycle TMU latency with no
register/L1 to hold it (the vec4-LUT arm measured +22%), which is why T-MAC is
CPU-only.  The rest of a layer is attention and rmsnorm, and at this build they
are **11%** of the layer's fragment time (attention 103.99 ms a token against
the FFN gate's 538.97), not the ~43% an earlier reading implied; the
format-agnostic fusion lever is smaller than the decode lever here.  Prefill on
this body runs through `PREFILL_2D` by default (`PREFILL_2D=0` restores the
serial loop; `PREFILL_PAIR` was retired on 2026-12-06 and `PREFILL_BATCH` on
2026-12-07).

The board figure is the point of the kind: 167.5 MB of container, 85 MB of
texture, and 358 M parameters that the q8 body (435 MB) and the q4 body (337 MB)
cannot fit.  It is 7.1x slower a token than MiniMind3 q4 on the same board
(185.7 ms) at 5.6x the parameters.

Two kernels, both reading the column-major body: `matvec_t3` computes one output
row a fragment from two of a texel's four bytes, and `matvec_t3_pair` /
`matvec_t3_add_pair` compute two rows, using all four.  The pair form is what the
model's own matrices take wherever the reader already expects a pair -- the qkv
draw (rope and qk-norm read `x_st2q`) and the residual adds (`res_fmt_` is I16_2,
so `rmsnorm` reads pairs) -- which is every projection except the FFN gate, whose
pairing is across two *matrices* (w1/w3) rather than two rows.

The FFN gate cannot use that kernel -- its pairing is across two *matrices*
(w1/w3) -- so it draws w1's pairs into row 0 of the FFN buffer and w3's into row
1, and `swiglu_pair2row` reads both halves of one texel per row pair.  Measured
on the board, one step at a time: 1704 -> 1516 ms/token with that gate pair, and
1516 -> 1323 when the swiglu stopped reading one hidden value at a time (two
fetches a value, and a parity test that only existed because the first version
copied the q24 reader's shape) and read both halves directly.

Attention is no longer the phase that carries the token: at this build it is 144
draws and 104 ms of fragment time a token, of which the qkv draw is 81%.  The
per-pass numbers are in "Where a token goes on the board" below.

`T3_EXPAND=1` still expands a t3 body to the q8 levels it stands for, at load
time and 4x the memory.  That is the packer's acceptance route and the oracle the
2-bit kernels are diffed against (KL 0.0218 against the float32 forward), not a
shipping path -- on the board the expansion is OOM-killed at 280 MB.
Three things the 2-bit kernel needs that the q8 one does not, all of them
VC4-only in effect and all of them measurable with `probes/t3mv_probe`:

- **A texel's four bytes are two rows by two column groups.** 16 weights a
  texel only pay off if the kernel can use them, and a row-major reading
  needs four activation fetches for that. The byte layout is therefore
  column-major inside the texel (`docs/checkpoint-container.md`, dtype 7):
  7.8-8.1x per MAC on the board against the row-major reading.
- **One texture fetch a fragment.** A 16-weight iteration needs four activation
  fetches, and the board returns undefined data when a fragment samples one
  texture more than once once the texture is tall -- the rule `wrow_scale()`
  documents.  Measured with the engine's own text and the same weights: exact in
  1280 of 1280 rows with one fetch, wrong in 1276 of 1280 with four.
- **A body taller than the driver's texture limit tiles.** VC4's
  `GL_MAX_TEXTURE_SIZE` is 2048 and the FFN gate is 4096 rows, so `glTexImage2D`
  failed, the texture kept its old contents and the model answered one token
  twelve times.  A body now uploads as a 2D tile of at most `kDrawCap` rows, with
  each row memcpy'd into its slot.
- **`ws` carries the missing 127.** `t3mat()` writes the record's scale as the q8
  step (the largest row magnitude / 127) and the part-3 plane as `s_row/unit`, so
  `plane * unit` is `s_row/127` -- what a q8 level of +-127 multiplies.  A 2-bit
  level is +-1, so the row scale has to be `127 * unit`.  `plane[0] * unit`
  against `s_row[0]` is 127 for every row of every matrix, which is a host-side
  check, no GPU needed.

The residual add has its own rule, and it is shared with the q8 path: a matvec
writes its output in the *activation* format and an add-into-residual writes in
the *residual* format, so `matvec_t3_add` takes both and must be handed
`res_fmt_`.  Handing it the activation's layout decodes the residual wrongly: on
this model the two are I16_2 and I16_1, every odd row gained exactly 255/256, and
the reply collapsed to one token on both drivers (originally isolated with the
since-retired `CPU_ADD_GPU=1` CPU loop).

## Where a token goes on the board

Pi Zero, `RMS_STORE=f32 KV=q16 SEQ=512`, the t3 container, greedy
`--gen 16` with `IGNORE_EOS=1` (2026-12-07).  Six timed runs read 1270.90 /
1274.12 / 1280.84 / 1286.19 / 1297.95 / 1334.99 ms a token, median **1283.5**;
two later runs read 1390.67 and 1722.15 while the board was swapping, so the
median is the number and the spread is the board, not the engine.  The three
instruments are the same as LFM2.5's (`TIMING`, `PROFILE_CPU`,
`LAYER_PROFILE=1 PERFCNT=1 LOGITS_PERFCNT=1`) and the same rule applies: a
counter run adds a `glFinish` a mark, so its wall is only good for the `gpu`/ms
ratio.

### The four buckets

    wall 1283.5 = exec 1052.1 (82.0%) + stall 68.1 (5.3%) + idle 71.9 (5.6%) + other 91.4 (7.1%)

This is the opposite shape to LFM2.5 on the same board (55.0% exec, 20.8%
stall): the 2-bit body is arithmetic rather than fetch, so 82% of a token is the
QPU issuing instructions and the stall bucket -- the price of the format's fetch
count -- is 5%.  **A faster weight fetch buys nothing here; a cheaper decode
does.**

### Current board breakdown (`b1c30b3`, 2026-12-19)

Measured on `bitcpm-0.5b.t3.mmcf` (`SEQ=512`, `RMS_STORE=f32`, `KV=q16`, defaults `T3_LEAN=1 T3_DEC=xor T3_STRIP=2 T3_FUSE=1 T3_FFN_STRIP=1 T3_H2=1 HEAD_H2=1`):

- End-to-end decode: **`748.03 ms/token`** (`TIMING 752.37 ms/token`, down from `1291.67 ms/token` on `07f742a` / `1283.5` on `2026-12-07`).
- `bitcpm-0.5b.t3.q4head.mmcf` (133 MB): **`790.95 ms/token`** (`HEAD_H2=0`: `895.24`; `LOGITS gpu` `141.62 -> 54.71–55.98 ms` after deferring `P` reads past the inner `q` loop in `Q4PairLogits4` H=2, vs `160.16 ms` before the move).
- Total GPU frag (steady layer 0 × 24 + head): **`581.20 ms`** (down from `1120.16 ms`, `-48.1%`): `ffn_gate` `256.92 ms` (`1.28 ns/MAC`, was `538.97`), `w2` `139.77 ms` (`1.39 ns/MAC`, was `259.00`), `attn` (incl. `qkv`) `72.48 ms` (was `103.99`), `head` (`q8`) `70.03 ms` (`0.93 ns/MAC`, was `143.91`), `wo` `35.67 ms` (`1.42 ns/MAC`, was `65.20`), `rms`+`rms_final` `6.33 ms` (was `9.08`).
- ICACHE cliffs confirmed on VC4: `T3_STRIP=4` on `T3Pair`/`T3AddPair` regresses `981.74 -> 1412.54 ms/token`, and `T3_FFN_STRIP=2` on fused `T3PairSwiglu` regresses `953.77 -> 1191.68 ms/token`.

### Baseline stages (2026-12-07, pre-`t3-opt`)

| stage | draws | frag | exec | idle | stall |
|---|---:|---:|---:|---:|---:|
| ffn gate | 144 | 538.97 | 524.36 | 15.06 | 14.62 |
| w2 | 48 | 259.00 | 252.62 | 29.32 | 6.38 |
| head (logits, 48 tiles) | 48 | 143.91 | 114.31 | 0.33 | 29.60 |
| attention (24 layers) | 144 | 103.99 | 93.36 | 12.83 | 10.63 |
| wo | 24 | 65.20 | 63.27 | 7.96 | 1.92 |
| rmsnorm (att + ffn) | 96 | 8.90 | 4.08 | 6.30 | 4.82 |
| rms_final | 2 | 0.18 | 0.09 | 0.13 | 0.10 |
| embed | 0 | 0.00 | 0.00 | 0.00 | 0.00 |
| **total** | **506** | **1120.16** | **1052.08** | **71.93** | **68.08** |

The FFN gate and w2 are **71%** of the fragment time and the head 13%; attention
is 9.3% and the two rmsnorm passes together 0.8%.  19 draws a layer plus the
head's 48 tiles is the whole token (`DRAWS_CHECK` 506).

### The attention block, pass by pass

`BLOCK_PROFILE=1 PERFCNT=1 PC_TMU=1`, 24 layers, per token (ms).  The passes
sum to the `attention` row above (104.01 against 103.99 frag).

| pass | frag | exec | idle | waiting-TMU |
|---|---:|---:|---:|---:|
| qkv | 84.73 | 82.82 | 5.41 | 0.39 |
| scores | 13.77 | 6.26 | 2.07 | 2.46 |
| v | 4.78 | 4.03 | 1.57 | 0.26 |
| rope | 0.54 | 0.11 | 0.95 | 0.01 |
| stats | 0.19 | 0.14 | 1.33 | 0.02 |
| probs | 0.00 | 0.00 | 0.00 | 0.00 |
| **block** | **104.01** | **93.36** | **11.33** | **3.13** |

The qkv draw is 81% of the block and is arithmetic like the rest of the body
(97% of its fragment cycles retire an instruction); `scores` is the only pass
with real TMU waiting, 2.46 of the block's 3.13 ms.

### The CPU side

`PROFILE_CPU=1` alone, steady decode, ms a step.  The families cover all 506
draws.

| family | draws | scope | in `glDrawArrays` | setup | `glFinish` | GL calls | the rest |
|---|---:|---:|---:|---:|---:|---:|---:|
| attention | 144 | 558.45 | 519.05 | 39.40 | 1.87 | 10.18 | 29.22 |
| rmsnorm | 98 | 246.40 | 196.50 | 49.90 | 1.22 | 8.10 | 41.80 |
| ffn | 144 | 143.49 | 64.14 | 79.35 | 9.32 | 10.29 | 69.06 |
| matvec | 72 | 117.70 | 71.39 | 46.31 | 0.96 | 6.78 | 39.53 |
| logits | 48 | 44.86 | 15.97 | 28.89 | 0.00 | 2.38 | 26.51 |
| **step** | **506** | **1110.90** | **867.05** | **243.85** | **13.42** | **37.73** | **206.12** |

`wall 1270.7 = 867.1 inside glDrawArrays + 13.4 in glFinish + 390.2 other`, and
159.8 ms of the step is outside every family scope.  The logits read-back is
7.7-8.8 ms for 73448 floats (`READBACK_TIME=1`, one 40.6 ms outlier).

The attention family's 3.60 ms a draw is the shape of the model, not an
anomaly: the t3 qkv kernel is long, and on VC4 a submit that finds the pipeline
busy waits.  As on LFM2.5, read the two views as overlapping -- the QPU is busy
1192.1 ms of the 1283.5 ms token, and the CPU profile is a second, independent
accounting of the same milliseconds.

## Not done

- **Only the 2-bit kind fits the board.** q8 is 434 MB and q4 is 337 MB (the q4
  body pays 8 bytes of scale/min per 32 values) against the ~180 MB the board
  has; the t3 container is 167.5 MB and is what runs there. The ES2 float decode
  is 2.5x *slower* than q8, so the 2-bit kernels are ESSL 3.00 only -- on a
  driver without integer shifts the kind has no fast form.
- **748.0 ms/token (`581.20 ms` GPU frag) on `b1c30b3`**, down from 1283.5 / 1120.16 ms via `T3_LEAN`, `T3_DEC=xor`, `T3_STRIP=2`, fused `T3PairSwiglu` (`T3_FUSE=1`, `T3_FFN_STRIP=1`), `T3_H2=1`, and `HEAD_H2=1` (on `t3.q4head.mmcf`, `LOGITS` drops `141.62 -> 55.0 ms`, faster than the `q8` head's `70.06 ms` while saving 27 MB RAM).  Remaining small levers are `qkv` H=2 (~15 ms theoretical upside) and extending `Q4PairLogits4`'s deferred `P` fetch to `Q4AddPair4` / H=1.
- **`ACT=i8` on the 2-bit body is correct and not worth it.**  With the t3 add
  kernels fixed (`5b66ebc`) the 8-bit stream answers the same text as the q16
  one; it costs 0.24 nats/token (2026-11-21, Xe, 247 tokens: 35.6726 ->
  45.3255) for -2% decode on Xe and a difference inside the board's noise
  (median -2.3% over two interleaved rounds).  The isolated pair kernel does
  measure -20% ns/MAC with an 8-bit stream, but a t3 matvec is weight-decode
  bound (the fetch is 22% of it), so the model sees -2%; the bill is the fixed
  1/16 grid, and none of it is clipping (xb peaks at 3.5 of the 7.94 rail).  A
  per-row-scaled 8-bit stream is the format this model could afford, not this
  one.
- **q4 is not packed.** `q4mat`'s 32-value min/max grid puts 0 half a step off,
  so every zero becomes `±s/15`; that is the one place this model's weights are
  not lossless.  Judge it with PPL before shipping a q4 container.
- **SEQ above 1024** is untested.  The rope table covers 32768 and the container
  claims 1024; the KV textures are the limit (`docs/long-context.md`).
- The CPU layer loop that reproduced the GPU numbers here was retired with
  `GPU_LAYER=0` (2026-12-16); the fused GPU loop is the only path.
