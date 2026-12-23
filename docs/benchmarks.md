# Benchmarks

Decode timings, model quality numbers and the protocol that produced them, for
the two machines this engine targets. These are regression baselines for the
machine named, not portable benchmarks.

**This is a reference table, not a log.**  A measurement that supersedes another
replaces its row; the commit that produced it is named in the row or in the
section heading.  The history of how a number moved is Git's job —
`git log --follow docs/benchmarks.md`, and the pre-compression text (120 dated
sections) is at `git show e7a36ec^:docs/performance.md`.  Nothing is appended
here.

The Pi table is the **latest measurement per model**, from whatever binary
produced it; each row names its date.  A row is comparable to itself over time,
not necessarily to the row above it.

## Protocol

| | |
|---|---|
| Pi Zero | cross-built ARMv6/VFPv2, `KV=q16`, greedy, `--gen 16`, `SEQ` and prompt per row |
| Iris Xe | in-tree `engine_mm3`, `KV=q16`, greedy |
| warm-up (Pi) | `drop_caches`, then one **discarded** run (it faults the mmap'd rows the timed runs touch), then **three timed runs 20 s apart**, median reported |
| PPL | `data/ppl_test.txt`, `SEQ` as stated, `PPL_STRIDE` default `SEQ/2` (warm windows) |

Two rules that came from getting them wrong:

- **Decode is the reproducible number; prefill is not.**  Identical MiniMind3 q4
  runs gave 16.0 and 35.9 s prefill (background load 0.9 against 2.4) while
  decode stayed inside ±1%.  Quote prefill only together with its run.
- **Never compare across machines, `SEQ`, or tokenizers.**  PPL is comparable
  only within one model and one `SEQ`; a byte-level BPE and a 64402-entry
  SentencePiece vocabulary turn the same corpus into different token counts.
- **A PPL is only comparable within its completion-BOS regime.**  `--ppl` prepends
  key 8's `bos` when the container records one, and nothing when it is `-1`.  The
  MiniMind-family containers carried `-1` until 2026-12-14, when the store and
  then the board were given containers that record the marker; a MiniMind3 /
  MiniMind2-small / MiniMind3-MoE / feng PPL dated before that reads far too
  high (MiniMind3 q8 at `SEQ=768`: 272.5036 -> 24.1419; the board at `SEQ=256`:
  276.1908 -> 24.0603).  Decode timings are not affected: the chat path never
  read that field.

## Pi Zero decode

**The latest measurement per model, not one campaign.**  Each row names the date
it was taken and the binary generation behind it, so a row is comparable to
itself over time, not necessarily to the row above it.  Sorting is by speed and
is a rough guide only: rows come from different builds, and the engine has gained
10-20% on several models since the oldest of them.

| model | decode (ms/token) | SEQ | measured | conditions |
|---|---:|---:|---|---|
| TinyChat15M q8 | **115.4** | 256 | 2026-11-13 | plain-completion prompt; the container now also ships a `llama2_chat` template |
| stories15M q8 | **116.2** | 256 | 2026-11-13 | `Once upon a time` |
| MiniMind2 q8 | **123.5** | 512 | 2026-11-13 | chat prompt |
| minimind2 q4 | **153.7** | 512 | 2026-11-13 | chat prompt |
| stories42M q8 | **160.2** | 1024 | 2026-11-13 | `Once upon a time` |
| **MiniMind3 q4** | **164.7** | 768 | **2026-12-03** | `Q4_LEAN` default on (`417f753`, `--gen 256`, 5 interleaved pairs, -19.05 ms vs 183.8; was 185.7 on 2026-11-16) |
| **MiniMind3 q8** | **167.9** | 768 | **2026-12-02** | `ATTN_FUSE` + `MV_LEAN` default on (`--gen 64`, 167.93 / 171.79 ms/token vs 184.9 before the two flips; was ~190 on 2026-11-16) |
| feng q8 | **192.1** | 512 | 2026-11-13 | chat prompt |
| feng q8r | **192.8** | 512 | 2026-11-13 | chat prompt |
| vertex15 q4 | **196.9** | 512 | 2026-11-13 | stops at EOS after 7 tokens |
| MiniMind2 i16 | **216.0** | 512 | 2026-11-13 | cheap q16 decode; 326.8 with `Q16_DECODE=exact` |
| vertex35 q4 | **241.4** | 512 | 2026-11-13 | stops after 7 tokens |
| **MiniYuanYuan q8** | **252.2** | 512 | **2026-11-28** | BiCrossGate FFN, 12L d384; `QKV_PAIR=0` required on VC4 (the row-pair int8 qkv kernel is refused); the gate folded into the up matvec, 266.1 with `BICROSS_FUSE=0`; PPL 69.8373 either way |
| MiniYuanYuan q4 | **279.5** | 512 | **2026-11-28** | the same block on the two-pass path (the fused kernel is q8-only); PPL 69.3326 — q4 is *slower* than q8 here, unlike MiniMind3 |
| MiniYuanYuan i16 | **342.3** | 512 | **2026-11-28** | the same block, 46.0 MB; PPL 70.1238 |
| **OPUS-MT en-zh q8** | **189.0** | 512 | **2026-12-08** | 77M encoder-decoder (`27a9522`); 29-token source encodes in **0.761 s** (`180` warm draws, `enc_2d` + viewport clamp, vs 3.609 s / 1,974 draws on `fbcf03f`), decode `157` draws/token (`KV=q16`, `ln_apply_q16_fused`, `x_prog_cached`, clean warm `189.0 / 193.1 ms/token`, vs 359.1 ms / 199 draws on `fbcf03f`), `IGNORE_EOS` `--gen 16` |
| MiniMind3-MoE q4 | **222.8** | 768 | 2026-11-21 | 131 MB, top-1 routing; median of three (222.8 / 216.9 / 227.2), was 322.0 on the 2026-11-13 build |
| **Haidass-Chat-2.0-146M-zh q8** | **439.7** | 512 | **2026-12-23** | `ec9a68b`: `KV=bf16`, `ATT_SCORE_GRID=256`, `res q24`, `RMS_STORE=f32`, `RES_H2=1` (lean `Q8Add` + `H=2` residual, dense `ffn` kept `H=1` to avoid VC4 16-row TMU thrash), `head_gate` fused into `qkv` (`461` draws/tok), `--gen 16 --greedy` (`504.4` with `RES_H2=0`; `PERFCNT` `wo 0.88`, `w2 2.54`, `ffn 3.09`, `attn 2.56 ms/L`) |
| **SmolLM2-135M q8** | **447.6** | 512 | **2026-12-23** | `ec9a68b`: `RMS_STORE=f32`, `res q24`, `KV=q16`, `RES_H2=1`, `--gen 16 --greedy` (`502.3` with `RES_H2=0`; was `630.7` on 2026-11-18) |
| **Haidass-Chat-2.0-146M-zh q4** | **484.8** | 512 | **2026-12-23** | `ec9a68b`: `KV=bf16`, `qkv_pair 1` + `head_gate` fused (`461` draws/tok), `RES_H2=1` (lean `Q4Add4` + `H=2` residual, dense `ffn` kept `H=1`), `--gen 16 --greedy` (`546.5` with `RES_H2=0`; `PERFCNT` `wo 0.435`, `w2 1.34`, `ffn 2.50`, `attn 2.72 ms/L`) |
| vertex100 q4 | **487.0** | 512 | 2026-11-13 | stops after 15 tokens |
| void1 q4 | **554.8** | 1024 | 2026-11-13 | 259-entry byte tokenizer, `TOK_NO_PREFIX=1` |
| LFM2.5-QAD q4 | **551.0** | 512 | **2026-12-07** | hybrid (conv + attention), `IGNORE_EOS`, `--gen 16`; median of five (536.4 / 551.0 / 560.8 / 831.1 / 547.0), the 831 a board outlier; the 2026-11-16 reading was 566.3 |
| RWKV-7 0.1B q8r | **1138** GPU / **969** CPU | 512 | 2026-11-17 | the GPU loop is draw-bound on VC4 and slightly slower than the CPU one; the 3.3x GPU win is Xe-only.  **Not re-measured cleanly since** — see the note below the table |
| **RWKV-7a DeepEmbed q8r** | **855** (`RWKV_DE_GPU=1`) / **971** (`RWKV_DE_GPU=0`) / **761** (`RWKV_DE=0`) / **799** (plain 0.1B) | 512 | **2026-12-13** | `7ef3549` (GPU DE + H=2 CM fusion + `GPU::upload()` 28.3 MB leak fix); warm `--gen 48` (no `drop_caches`), engine `max_VmSwap=0` on GPU DE and `RWKV_DE=0`. True net DE cost on VC4 is ~50 ms/token (48 FBO passes ~46.4 ms + ~2.4 ms cold 12 KB `pread`); background OS `pswpin` (`1,042–9,916` pages) still keeps end-to-end board decode non-quotable |
| pocket 0.3B | **1168** | — | 2026-11-18 | `RMS_STORE=f32`; the default i24 rms store answers `杭州是中国中国中国…` |
| BitCPM-CANN-0.5B t3 | **748.0** | 512 | **2026-12-19** | 2-bit matvec, 167.5 MB file (`b1c30b3`: `T3_LEAN=1 T3_DEC=xor T3_STRIP=2 T3_FUSE=1 T3_FFN_STRIP=1 T3_H2=1 HEAD_H2=1`, `RMS_STORE=f32`; `TIMING 752.37`; `bitcpm-0.5b.t3.q4head.mmcf` reads `790.95` vs `895.24` with `HEAD_H2=0`, `LOGITS` `141.62 -> 55.0 ms`; was `1291.67` on `07f742a` and `1283.5` on `2026-12-07`) |

**MiniMind3 q4 is faster than q8** (164.7 against 167.9): `Q4_LEAN` removes 19.05 ms/token on top of the flat 8-wide q4 gate (`185.7`, itself down from 304.4 before 2026-11-16), keeping q4 ahead of q8 (`ATTN_FUSE` + `MV_LEAN`).

The 2026-11-13 rows were taken under protocol v1 (a discarded warm-up after
`drop_caches`, then three timed runs 20 s apart, median, `KV=q16`,
greedy, `--gen 16`) with a per-model prompt; the `SEQ` column is theirs.  Prefill
from that campaign ranged 3-36 s and is not carried here — it moves with the SD
card and the background load, so it is only meaningful next to its own run.

Not measured on the board since the engine moved on: TinyBrainBot q4, picolm85
q4q24 and void1 q8r (load checks only), and MiniMind3-MoE q8 (203.5 MB:
`FBO incomplete`).  Ask for a fresh row rather than quoting another machine's
number for these.

**RWKV-7's board row is stale and its replacement is not trustworthy yet.**  Three
`--gen 48` runs on `rwkv7-opt` `658c80c` (2026-12-09) read 929.5 / 905.2 / 1012.4
ms/token with `pswpin` deltas of 7914 / 7139 / 5008 pages: the board was swapping,
so that spread is memory and not the kernel.  The last clean reading was **773.1**
ms/token median on `a4d90c4` after a reboot, against this table's 1138 from
2026-11-17.  A row worth quoting needs a reboot, `sync; echo 3 >
/proc/sys/vm/drop_caches` before every run, and a `pswpin` delta of zero across
each run.  The board's *accuracy* pins are unaffected — swapping moves time, not
numbers (fused loop 9.4464, RWKV CPU loop 9.6250 at `SEQ=512`).

## Iris Xe decode

The 2026-11-02 Xe matrix is superseded (it predates MMCF and the paired q16
paths) and is no longer carried here; `git show e7a36ec^:docs/performance.md`
has it.  Current rows, each with the conditions that produced it:

| model | container | decode | conditions |
|---|---|---:|---|
| SmolLM2-135M | `smollm2-135m.q8q24.mmcf` | **11.3** ms/token | `RMS_STORE=f32`, `SEQ=512`, 88 tok/s derived from two gen lengths |
| BitCPM-CANN-0.5B q8 | `bitcpm-0.5b.q8.mmcf` | **52.5** ms/token | `RMS_STORE=f32`, `--gen 64`, three runs (46.3 / 53.8 / 52.5) |
| BitCPM-CANN-0.5B t3 | `bitcpm-0.5b.t3.mmcf` | **42.0** ms/token | `RMS_STORE=f32`, `SEQ=512`, `b1c30b3` (`T3_H2=1`, down from `49.80` on `07f742a`; PPL `35.6726` unchanged; earlier `37.8` predates `b1c30b3` on another prompt) |
| OPUS-MT en-zh q8 | `opus.q8.mmcf` | **18.5** ms/token | `SEQ=512`, `IGNORE_EOS`, `--gen 16`, 29-token encode `0.081 s` (`526014b`), `translate.jsonl` `en->zh` (`n=15`) `chrF=0.4002` |
| RWKV-7 0.1B q8r | `rwkv7-g1d-0.1b.q8r.chat.mmcf` | **34.0** ms/token (fused GPU loop, the default) / **68.5** (RWKV CPU loop, `RWKV_GPU=0`) | `--gen 48`, medians of 6 interleaved runs on `5686c8b`; main `89641dc` `RWKV_GPU=1` reads 32.5, so Xe decode is a wash against main and 2.0x against the CPU loop.  Prefill of the 34-token prompt is where the branch lands: **1.021 s -> 0.387 s** (2.64x), ttft 1048 -> 401 ms; two of the six runs read 63-64 ms/token, so quote the median |
| Haidass-Translate-2.0-143M q8 / q4 | `haidass-translate-2.0-143m.{q8,q4}.mmcf` | **23.7** / **24.7** ms/token | 2026-12-23 (`ec9a68b`), `SEQ=512`, `KV=bf16`, `ATT_SCORE_GRID=256`, `res q24`, `RMS_STORE=f32`, `PREFILL_2D=8`, `RES_H2=1`; FP32 oracle `cos=0.999722` (q8); 1 KiB `en_prose.txt` (192 tok) PPL `93.6522` / `91.5102` (bit-exact vs `RES_H2=0`) |
| Haidass-Chat-2.0-146M-zh q8 / q4 | `haidass-chat-2.0-146m-zh.{q8,q4}.mmcf` | **23.4** / **24.5** ms/token | 2026-12-23 (`ec9a68b`), `SEQ=512`, `KV=bf16`, `ATT_SCORE_GRID=256`, `res q24`, `RMS_STORE=f32`, `PREFILL_2D=8`, `RES_H2=1`; FP32 oracle `cos=0.999987` (q8); 1 KiB `zh_prose.txt` (327 tok) PPL `11.2576` / `12.1463` (bit-exact vs `RES_H2=0`) |

Draw counts explain much of the difference between the two machines: SmolLM2
is 515 draws/token on Xe against 454 on the board, and VC4 is draw-bound at
about 0.6 ms a draw.

## Residual format (RES) A/B

`RES` changes only the residual stream's store (`res_fmt_`); `KV`, `ACT`
(`i16` pair), `FFN_HID` (`i16`), and (where stated) `RMS_STORE` are held fixed.
Compare PPL only within one machine and one model/window protocol.  `i16` is
the default selector, so on a `res q24` container it still selects `i24`; the
narrow q16 rail row on those containers uses `RES=i16_1` (unpacked q16, +-128
rail), which runs serial prefill.

### Xe quality (commit 0891399)

Measured 2026-12-23 on Iris Xe, `KV=q16`, `PREFILL_2D=8` for all `i24`/`bf16`/`f32`
rows (`PPL_DUMP` per-token NLLs verified byte-identical to `PREFILL_2D=0`).
`RMS_STORE=f32` is fixed on SmolLM2 and Pocket.  Corpus is the first 4500 bytes
of `engine/eval/data/ppl/en_prose.txt` at `SEQ=512`, default `PPL_STRIDE`.
`mean abs dNLL vs f32` is the mean per-token absolute NLL difference against
that model's `f32` row on the same positions.  The oracle column is the mean
logits cosine over 4 separate prompts (all `<350` tokens, English/Chinese/code
slices) against numpy float32 `ref_forward.py` on the identical token ids
(`--eps` and `--theta` from the container; not run for Pocket, which has no
local HF `model.safetensors`); for `i16_1` on SmolLM2 it is the mean of 4 prompts
from the same pool.

| model | `RES` (`XFormat`) | PPL | mean abs dNLL vs `f32` | mean oracle cos |
|---|---|---:|---:|---:|
| MiniMind3 q8 | `i16` (`I16_2`) | 20.9847 | 0.0426 | 0.99895 |
| MiniMind3 q8 | `i24` (`I24_1`) | 20.9997 | 0.0421 | 0.99893 |
| MiniMind3 q8 | `bf16` (`BF16`) | 21.0161 | 0.0297 | 0.99905 |
| MiniMind3 q8 | `f32` (`F32`) | 20.9794 | 0 | 0.99902 |
| SmolLM2 q8 (`RMS_STORE=f32`) | `i16_1` narrow | 780262.4866 | 10.2091 | -0.611 |
| SmolLM2 q8 (`RMS_STORE=f32`) | `i24` (`I24_1`) | 29.4288 | 0.0535 | 0.99743 |
| SmolLM2 q8 (`RMS_STORE=f32`) | `bf16` (`BF16`) | 29.3544 | 0.0540 | 0.99776 |
| SmolLM2 q8 (`RMS_STORE=f32`) | `f32` (`F32`) | 29.5675 | 0 | 0.99737 |
| Pocket q4q24 (`RMS_STORE=f32`) | `i16_1` narrow | 726.3646 | 1.7903 | — |
| Pocket q4q24 (`RMS_STORE=f32`) | `i24` (`I24_1`) | 229.3650 | 0.5692 | — |
| Pocket q4q24 (`RMS_STORE=f32`) | `bf16` (`BF16`) | 159.6728 | 0.2365 | — |
| Pocket q4q24 (`RMS_STORE=f32`) | `f32` (`F32`) | 165.8191 | 0 | — |

On Pocket the mean NLL shift relative to `f32` is `+0.3244` (`SE 0.0305`, paired
per-token diff) for `i24` against `-0.0378` (`SE 0.0128`) for `bf16`.  Pocket's
residual on a sample prompt (`STAGE_DUMP` `DUMP_F32=1`) has median `abs(x)` 0.224
(`p25` 0.058, 68% of elements below 0.5, `RMS` 1.19) with rare outliers up to
72.6 here (packer-calibrated higher peaks set its `q24` metadata): `i24`'s fixed
`1/256` step acts as an absolute noise floor on the many small channels, while
`bf16` keeps ~0.4% relative error per channel and still absorbs the outliers.

### Xe warm prefill (commit 0891399)

Measured 2026-12-23 on Iris Xe at `0891399`, `PRECOMPILE=1`, `PREFILL_2D` as
stated, `PREFILL_REPEAT` in one process on a ~127-token (MiniMind3) or ~75-token
(SmolLM2/Pocket) prompt, converted to ms/token from the `prefill_warm` seconds.
2D medians pool 12 warm repeats per format (3 processes x 4 warm repeats);
serial rows are the median of 3 warm repeats from 1 process (`PREFILL_REPEAT=4`).
Desktop CPU load (`load` ~1.4-3.4) moved some Xe runs during the session, so Xe
decode timings from that run are not pinned here; serial prefill samples carry
larger variance than the 12-sample 2D medians.

| model | `RES` | 2D warm prefill ms/token (`PREFILL_2D=8`) | serial warm prefill ms/token (`PREFILL_2D=0`) |
|---|---|---:|---:|
| MiniMind3 q8 | `i16` | 2.33 | 10.99 |
| MiniMind3 q8 | `i24` | 2.55 | 8.51 |
| MiniMind3 q8 | `bf16` | 2.95 | 18.55 |
| MiniMind3 q8 | `f32` | 2.30 | 20.76 |
| SmolLM2 q8 (`RMS_STORE=f32`) | `i24` | 4.60 | 23.45 |
| SmolLM2 q8 (`RMS_STORE=f32`) | `bf16` | 4.94 | 34.80 |
| SmolLM2 q8 (`RMS_STORE=f32`) | `f32` | 4.45 | 38.58 |
| Pocket q4q24 (`RMS_STORE=f32`) | `i24` | 8.31 | 59.82 |
| Pocket q4q24 (`RMS_STORE=f32`) | `bf16` | 7.89 | 54.18 |
| Pocket q4q24 (`RMS_STORE=f32`) | `f32` | 8.61 | 61.63 |

### Pi Zero clean decode and prefill (commit 0891399)

Measured 2026-12-23 on Pi Zero (VC4) with the cross-built binary of `0891399`
(`Tag_CPU_arch: v6`, `Tag_FP_arch: VFPv2`), `GPU_LAYER=1`, `KV=q16`, greedy,
`SEQ=512`, `PRECOMPILE=1`, `drop_caches` before each process, run directly as
user `david` (no cgroup swap cap).  **Only decode samples with that process's
peak `VmSwap == 0 kB` (sampled from `/proc/<pid>/status` every 0.2 s) are
tabulated**; `n` is the number of clean samples per cell, medians are reported.
Decode kernels after prefill are identical under either prefill mode, so clean
`PREFILL_2D=0` and `PREFILL_2D=8` decode samples are pooled.  MiniMind3 prompt
prefill is 70 tokens.  SmolLM2 2D prefill had startup swap on several runs and
is omitted rather than quoted as clean timing.

| model | `RES` | clean decode ms/token (median, range) | n | 2D warm prefill s (`PREFILL_2D=8`) | serial warm prefill s (`PREFILL_2D=0`) |
|---|---|---:|---:|---:|---:|
| MiniMind3 q8 | `i16` | 160.7 (159.0-166.0) | 3 | 3.75 | 10.58 |
| MiniMind3 q8 | `i24` | 176.7 (169.2-184.2) | 2 | 4.42 | 14.14 |
| MiniMind3 q8 | `bf16` | 167.3 (167.2-167.4) | 3 | 4.03 | 11.06 |
| MiniMind3 q8 | `f32` | 211.6 (208.7-220.8) | 3 | 4.63 | 13.93 |
| SmolLM2 q8 (`RMS_STORE=f32`) | `i24` | 433.2 (425.5-440.9) | 2 | — | — |
| SmolLM2 q8 (`RMS_STORE=f32`) | `bf16` | 416.5 (407.3-443.2) | 3 | — | — |
| SmolLM2 q8 (`RMS_STORE=f32`) | `f32` | 514.1 (471.5-556.8) | 2 | — | — |

MiniMind3 warm prefill medians are the medians of per-process medians (three
warm `PREFILL_REPEAT` samples each for 2D, one or two for serial) from processes
with peak `VmSwap == 0 kB` (`i24` 2D uses the clean `r2` run, 4.4195 s).

### Pi Zero PPL (commit 0891399)

Measured 2026-12-23 on Pi Zero (VC4), binary of `0891399`, `KV=q16`, cold windows
(`PPL_STRIDE=0`) so every scored position runs serial `step()`, `SEQ=256`,
deterministic 125-word English slice (85 scored tokens on SmolLM2, 149 on
MiniMind3).  Swap during a process does not change PPL.  These PPLs use a
different corpus/window from the Xe table above and are not comparable to it.

| model (`RMS_STORE`) | `RES` | PPL | mean abs dNLL vs `f32` |
|---|---|---:|---:|
| SmolLM2 (`f32`) | `i24` | 22.6754 | 0.0530 |
| SmolLM2 (`f32`) | `bf16` | 22.5167 | 0.0378 |
| SmolLM2 (`f32`) | `f32` | 22.5502 | 0 |
| SmolLM2 (`f32`) | `i16_1` narrow | 1365566.4263 | 11.0875 |
| MiniMind3 (default `s24_1`) | `i16` | 9.0591 | 0.0379 |
| MiniMind3 (default `s24_1`) | `i24` | 9.0049 | 0.0345 |
| MiniMind3 (default `s24_1`) | `bf16` | 9.0275 | 0.0220 |
| MiniMind3 (default `s24_1`) | `f32` | 9.0716 | 0 |

## What a draw's time is made of (VC4 counters)

A probe's ms/draw is QPU work plus the submit/finish around it, and the second
term dominates the cheap draws.  The board has no timer query, but it does
expose `GL_AMD_performance_monitor` with 30 V3D counters, so the split is
measurable rather than arguable: `probes/perfcnt.h` (2026-11-21) is the shared
wrapper and `PERFCNT=1` turns it on for `draw_probe`, `matvec_probe`,
`t3mv_probe` and `rmsfuse_probe`.  Measured on the Pi Zero (Mesa 26.2.2, QPU
clock 300 MHz, counters summed over 12 QPU-equivalents).

**A null draw is almost all submission.**  `draw_probe` at 1216x1 fragments,
300 draws an arm:

| arm | wall ms/draw | QPU frag ms/draw | QPU idle ms/draw | GPU share |
|---|---:|---:|---:|---:|
| NULL 1x1 | 0.4194 | 0.0000 | 0.0066 | 0% |
| NULL 384x1 | 0.4142 | 0.0013 | 0.0134 | 0.3% |
| NULL 1216x1 | 0.4956 | 0.0042 | 0.0321 | 0.8% |

The 0.42 ms a draw that `draw_probe`'s header calls the per-draw overhead is
therefore ~0.4 ms of submit+finish and 4 us of fragment shading; that is why
"fewer draws" was never a lever, and it is the same conclusion the probe reached
from wall time alone, now with the driver's own numbers behind it.

**A matvec is 94-97% QPU**, 2432x768, 3 tiled draws a matvec, 10 matvecs:

| arm | wall ms/draw | QPU frag ms/draw | GPU share |
|---|---:|---:|---:|
| q8 act1/texel | 3.774 | 3.614 | 96% |
| q8 act2/texel | 3.435 | 3.339 | 97% |
| q8 fast decode | 2.102 | 1.968 | 94% |
| q8 paired rows | 2.737 | 2.641 | 97% |

The fast-decode arm moves 15.2M of 30.0M fragment cycles, so its win is the
decode, not the fetch.  The counters also give the waiting split the ns/MAC
numbers could not: `waiting-TMU` is 0.4% of fragment cycles on the act1/texel
arm and 7.7% on fast decode, which is a kernel that has traded a decode for a
stall.

**The draw's cost is the wait for the previous job, not the state change
(`probes/draw_terms_probe`, 2026-12-02).**  One thing changed at a time around
otherwise identical draws (1216 fragments, 8 draws a chain, best of five,
median), on the board:

| what changes around the draw | ms/draw |
|---|---:|
| nothing: one job, one program | 0.043 |
| a uniform write a draw | 0.081 |
| a program switch a draw | 0.173 |
| a new FBO a draw (new job, full state re-emit), CPU runs ahead | 0.149 |
| FBO + program + uniform (the engine's per-draw state) | 0.241 |
| a `glFlush` a draw | 0.598 |
| a `glFinish` a draw | 0.634 |
| a draw that samples what the previous job wrote | 0.679 |

The FBO switch is 0.106 and the program switch 0.130; the submit that has to
wait for the previous job is 0.555 of the 0.679, so **the dependency is the
draw's cost and the state change is a fifth of it** -- which is why 47.35 ms of
the token is GPU-idle while the CPU is submitting.  The Mesa path is
`vc4_state.c`'s `vc4->job = NULL` on a framebuffer change, `vc4_job.c`'s
`vc4_get_job()` reusing a job for the same FBO (and `vc4->dirty = ~0` when it
has to make a new one), against `vc4_draw.c`'s predraw
`vc4_flush_jobs_writing_resource()` and one `DRM_IOCTL_VC4_SUBMIT_CL` a job:
the wait is in the submit, so a merge removes a submit and a state re-emit.

**What one removed job is worth, measured as a merge (`draw_terms_probe`,
2026-12-02).**  The same probe renders independent stages as N jobs and as N
viewports of one job, with the consumer that reads them, eight groups deep:
a pair 14.92 against 12.63 ms for 24 draws (24 against 16 jobs), **0.29 ms a
removed job**; five logits-like stages 24.36 against 14.46 (0.31 a job).  Where
the stage has real fragment work the two are equal (17.94 against 18.05 for 608
fragments with an ALU loop in them), so a merge buys only the exposed submit.
The engine's own merges agree: `ATTN_FUSE` (8 jobs a token) is **-8.6 ms**
median over five interleaved pairs, `FFN_MERGE` (16) **+1.0** -- its merged
kernel costs what the jobs save -- and both together **-7.3**, against 183.7 for
the chunked path (`--gen 64`, MiniMind3 q8, `KV=q16 SEQ=768`).

**The FFN's two chunk pairs become two draws (`FFN_MERGE`, 2026-11-30).**  The
chunked FFN already fuses gate+swiglu per chunk, but the two chunks are two
draws and the two down halves are two more.  The merge binds the four chunk
matrices to one gate/up fragment (the fragment's half selects its pair) and both
down halves to one fragment that sums them and folds in the residual; the dense
decode goes **16 draws a layer to 14** (135 to 119 a token, like the norm fold).
It is meant to be arithmetic-neutral -- the first down half's q16 store and its
decode are reproduced inside the kernel -- and on Iris Xe it is: PPL 270.3170
(nll 5.5996) and all 1416 STAGE_DUMP/QKV_DUMP/HIDDEN_DUMP lines match the chunked
path.  VC4 is **not** bit-identical: one hidden value a layer lands on the other
side of the q16 rounding boundary (the same one-ULP class as `ATTN_FUSE`'s known
difference), and the divergence grows from there -- PPL 271.4925 -> 267.9412
(nll 5.6039 -> 5.5908), with the dumps differing from the first `hidA` line.  A
row-scaled or non-q16 FFN keeps the chunked path; the merged text has no form for
it.

**t3mv's conclusion is a ratio the counters name directly**: the 2-bit arms are
98-100% QPU, and `t3u_fetch` (no unpack) is 0.6746 ms against `t3u`'s 2.5184, so
the decode is ~73% of the arm's GPU time.  `t3t` (the engine's tiled text) is
100% GPU at 10.097 ms/draw -- there is no submission slack left to win there.

**The rmsnorm arm confirms its own header.**  `rmsfuse_probe --dim 1024`: the
1-fragment reduce is 13% GPU (0.0193 wall against 0.0025 QPU), `norm1` is 48%
and `norm32` is 87%.  A pass whose wall is mostly not fragment work is exactly
the "the overhead is the FINISH, not the normalize" claim, and it is the reason
folding normalize into the consumer matvec saved ~0.4%.

**The normalise pass leaves the dense decode (`RMS_CONSUME`, 2026-11-30).**  The
rmsnorm is two draws: the 32-partial sum, then a normalise that applies
inv(ss) and the per-dim weight.  The design's J1 leaves that coefficient to the
matvec that reads the row, so both normalise draws a layer fold into the qkv and
FFN-gate activation decode and the dense decode goes **16 draws a layer to 14**
(135 to 119 a token; the final norm is still two, it is not a per-layer pass).
The fold skips the normalised row's q16 store, so it is a rounding change and
not a text-neutral refactor: MiniMind3 q8 at SEQ=768, Iris Xe 270.3170 ->
270.2736 (nll 5.5996 -> 5.5994) and VC4 271.4925 -> 271.8546 (nll 5.6039 ->
5.6053).  The default path is unchanged; the switch is a probe.  What it costs
in the other direction: the consumer fetches the per-dim weight inside its hot
loop (one texel pair per activation texel), and `LAYER_PROFILE` put the FFN gate
pass at 2.5 -> 3.9 ms on Xe in one run -- the saved turn and the added fetch are
the same order, so only the cumulative A/B can price the exchange.

Two limits belong with these numbers: the counters are whole-GPU totals (a
region must not overlap another client's draws), and `PERFCNT` is off by
default, so an existing probe run reproduces its old output byte for byte.

## Finding a stage worth optimising

The counters exist to answer "which pass should the next hour go into", and the
answer is not the pass with the biggest ms.  `LAYER_PROFILE=1 PERFCNT=1` prints
a mark per stage with four numbers; the procedure is three steps and only the
first one uses the wall time.

**1. Sort by GPU milliseconds, not wall.**  A mark's wall includes the submit and
the finish the mark itself performs, and on VC4 those are per-draw constants.  The
`gpu=` column is fragment-shading cycles over `12 * 300 MHz`, so it is the part an
optimisation of the stage can reach.  MiniMind3 q8, 8 layers of 768, decode, the
same layer three ways:

| stage | wall ms | gpu ms | exec ms | ms/draw | quads | exec/gpu |
|---|---:|---:|---:|---:|---:|---:|
| `rms_att` | 2.79 | 0.172 | 0.067 | 0.086 | 28,976 | 39% |
| `attn` | 16.92 | 4.361 | 3.229 | 0.623 | 1,367,712 | 74% |
| `wo` | 2.46 | 1.501 | 1.206 | 1.501 | 602,896 | 80% |
| `rms_ffn` | 2.72 | 0.176 | 0.067 | 0.088 | 28,976 | 38% |
| `ffn` | 9.08 | 6.715 | 4.207 | 3.357 | 2,801,664 | 63% |
| `w2` | 6.50 | 4.779 | 3.815 | 2.390 | 1,908,256 | 80% |

By wall the order is `attn` (16.9) then `ffn` (9.1) then `w2` (6.5); by GPU time
it is `ffn` (6.7) then `w2` (4.8) then `attn` (4.4).  They disagree because
`attn` spends 12.6 of its 16.9 ms outside the QPU -- 7 draws a stage at ~1.8 ms
of launch each -- while `ffn`'s 9.1 ms contains 6.7 ms of shading.  The block is
17.7 ms of GPU against 40.5 ms of wall: **more than half of a decode token is
not arithmetic**, which is the single most useful thing these counters have said.

**2. Read `exec/gpu` to pick the lever.**  A stage near 80% executing-valid is
doing arithmetic: make the arithmetic cheaper (`t3dec_probe`'s signbit decode,
`matvec_probe`'s fast decode) or give it fewer instructions.  A stage near 40%
(`rms_att`) is not ALU-bound at all -- 61% of its fragment cycles are something
else, and it is only 0.17 ms, so leave it alone.  A stage whose `gpu=` is a small
fraction of its ms has a dispatch problem, not a compute problem, and belongs to
the fusion work, not to the kernel work.

**3. Never compare a `PERFCNT` wall with a `PERFCNT`-less wall.**  Both a
counter run and a `*_DUP` replay add synchronisation the production path does not
have, so the ms column of either is only good for the `gpu=`/ms ratio.  A/B the
change itself with the counters off.  Three consequences, each measured:

- a `DUP_PROFILE` replay's wall is two injected `glFinish`es plus the pass, so
  `attn stats` prices at 1.30 ms there while replaying it end to end is free
  (191 against 201 ms a token, 2026-11-21);
- the pass whose own `finish` drains the whole token's pipeline cannot be timed
  by wall at all.  The logits pass reads 18.5 ms of `finish` with the counters
  off and 0.04 ms with a counter region in front of it, because the region has
  already retired the pipeline; its real cost is 11.61 ms of QPU time
  (`LOGITS_PERFCNT`), see "The logits pass" below;
- a single reading is not a measurement.  One `attn` run read 40.2 ms a stage
  against 16.2-16.9 in every other run, and that outlier was briefly taken as
  the cost of reading a monitor.

**What a draw's cost is, and what the counters cannot see.**  An engine draw
costs 0.48-0.67 ms against `draw_probe`'s 0.008-0.019 ms pipelined null draw.
`probes/draw_cost_probe` isolates the cause (VC4, 1216 fragments, 8 draws a
chain, same shader and targets):

| arm | ms/draw | frag | scoreboard | varyings | idle |
|---|---:|---:|---:|---:|---:|
| dep + finish | 0.721 | 0.128 | 0.019 | 0.000 | 0.000 |
| dep, no finish | 0.635 | 0.127 | 0.019 | 0.000 | 0.000 |
| indep + finish | 0.677 | 0.127 | 0.019 | 0.000 | 0.000 |
| indep, no finish | 0.131 | 0.021 | 0.006 | 0.000 | 0.000 |

The FBO -> texture dependency is 5x for identical work; a `glFinish` is a
seventh of that; and the remaining ~0.47 ms appears in **no** counter -- `idle`
and `waiting-varyings` both read 0, which is why those two were added.  It is
outside the QPU's cycle accounting, consistent with a bin/render
synchronisation.  So a fusion change is judged by its wall delta, not by a
counter delta.

**The table's shape is a triage, not a verdict.**  Every matvec pass in the
table reads 1.8-2.5 ns/MAC with 62-86% of its `gpu=` in executing-valid
instructions, so the block is arithmetic-bound and the passes are
interchangeable in efficiency -- there is no outlier to attack:

| pass | ns/MAC | exec share |
|---|---:|---:|
| `ffn` | 1.82 | 62% |
| `logits` | 2.36 | 86% |
| `wo` | 2.49 | 80% |
| `w2` | 2.51 | 80% |

What that rules out is the whole family of optimisations aimed at anything but
the per-MAC instruction count: `probes/qkv_rows_probe` shows four rows a
fragment is 15% slower (the GL path stores one texel a fragment, so the alternatives are the grid running
both halves or a deeper body that costs 50% more texture quads), and halving the
activation fetches with `ACT=i8` leaves `gpu=` and `exec=` unchanged while the
end-to-end run gets 9% slower.  What remains is the ~0.5 ms a draw round trip
above: 135 draws a token pay it, no counter can see it, and it is judged by a
fusion A/B's wall delta or not at all.

## What limits the decode (VC4, measured against the architecture guide)

The QPU's shape decides this, and `literature/broadcom/VideoCoreIV-AG100-R.pdf`
states it: a **4-way SIMD** machine multiplexed to 16 lanes by running one
instruction for **four clock cycles** on four 4-lane vectors, dual-issue (one
add and one multiply a cycle).  At the board's 300 MHz that is

```
300 MHz / 4 clocks per instruction x 12 QPUs = 0.90 G instructions/s
0.90 G x 16 lanes x 2 ops                     = 28.8 GFLOP/s = 14.4 GMAC/s
```

and the measured decode is **0.377 GMAC/s**, i.e. **2.6% of peak**.  The gap is
not memory, and three separate measurements say so:

| what was measured | result |
|---|---|
| L2C hit rate over a matvec | **99.9%** (270,267 hit / 218 miss; 69 B a transaction, i.e. a 64 B line) |
| halving the weight bytes (q8 -> q4) | **2.9%** faster (190.3 -> 184.8 ms), not the 30% a bandwidth bound would give |
| TMU utilisation | **42%** of the guide's 1 G pixel/s, so the texture units are not saturated |

The kernel is **issue-bound**: 0.90 G instructions/s against roughly 2.2
instructions a MAC gives a 0.41 GMAC/s ceiling, and the measured 0.377 is 92% of
it.  That is why the levers aimed at bytes and draws all measured as nothing --
they do not change the instruction count.

### The fragment's lanes

**The instruction stream has two measured gaps, and neither is the decode.**

Two probes added on 2026-11-30 price the two terms the 2.2-instructions-a-MAC
model hides.  Board, Mesa 26.2.2, 300 MHz; both use the engine's matvec body
shape and check their arms against each other (every arm computes the same set
of rows, so the sorted outputs must match).

`probes/lanefill_probe` moves the rows of the same 1024-fragment matvec into
targets one, two and four pixels tall.  A 2x2 quad in a one-row target holds two
live pixels; in a two-row target it holds four.

| arm | target | 1024x512, ms/draw | 1536x768, ms/draw | vs A | exec ms/10 draws |
|---|---|---:|---:|---:|---:|
| A one row, r = x | 1024x1 | **1.646** | **3.66** | 1.00x | 1.131 |
| D two rows interleaved, r = 2x + y | 512x2 | 1.355 | **2.70** | **1.35x** | 0.753 |
| E four rows interleaved, r = 4x + y | 256x4 | 1.320 | 2.98 | 1.23x | 0.741 |
| B two rows strided, r = x + y*W | 512x2 | 2.348 | 5.37 | 0.69x | 0.766 |
| C four rows strided | 256x4 | 2.731 | 6.28 | 0.58x | 0.753 |
| F one row, rows scattered by 257 | 1024x1 | 7.709 | 17.30 | 0.21x | 1.080 |

The reading: a one-row target executes **33% more instruction cycles**
(1.131 against 0.753 ms) for the same arithmetic, so it does waste lanes -- but
putting rows two deep in a *strided* layout costs more than it saves, because a
2x2 quad then touches matrix rows r, r+1, r+W and r+W+1: waiting-TMU goes from
0.332 to 1.430 ms (1024x512, PERFCNT).  Interleaved rows (D) keep the quads on
four adjacent matrix rows and turn the lane saving into 1.35x at the qkv shape.
Scattering the rows (F) costs 4.7x and is the control that says the weight row a
quad covers, not the viewport, is what the TMU is sensitive to.


### The activation codec and the output packing, on the real kernel

Two probes added 2026-11-30, both on the board (Mesa 26.2.2, 300 MHz, one
client under the lock, median of three runs), both checked against a CPU dot
on the same bytes.

`probes/u8act_probe`, 1536x768 (the qkv projection), the engine's own pair
kernel for the first two arms:

| activation stream | ms/draw | ns/MAC | vs q16 | check |
|---|---:|---:|---:|---:|
| I16_2 (shipped) | 2.97 | 2.52 | 1.00x | 2.6e-2 |
| I8_4 (ACT8) | 3.22 | 2.73 | 0.92x | 1.9e-2 |
| u8, scale folded into the weights | **2.13** | **1.81** | **1.39x** | 6.5e-3 |

The u8-folded stream -- `texture2D()` is n/255, the per-channel scale lives in
the weight matrix, so the loop has no decode -- is 1.39x the shipped q16 pair.
I8_4, the engine's existing 8-bit stream, is *slower* than q16: its decode is a
bit-cast and a dynamic index, which is what the 2026-11-25 codec work already
said from the other side.

`probes/rows4_probe`, four output rows a fragment with a u8 output (a texel
then holds four rows), priced per output row:

| arm | 1536x768 | 2048x768 |
|---|---:|---:|
| R2 two rows, q16 out (shipped shape) | 2.17 ms, 1.00x | 2.84 ms, 1.00x |
| R4 four rows, u8 out | 1.96 ms, 1.10x | 2.52 ms, 1.13x |
| R4B four rows, u8 out, -128 folded out | **1.62 ms, 1.33x** | **1.97 ms, 1.44x** |

R4B is the design's kernel shape: one activation fetch and four weight fetches
feed 16 multiply-adds, the `-128` leaves the loop and is corrected once with
`sum(x)`. The gap between R4 and R4B (1.10x to 1.33x) is the per-weight
`c*255-128` that the fold removes.

`probes/row2_real_probe` repeats the geometry question on the engine's own
kernel: `matvec_q8_pair_logits` verbatim except the row index (shipped
`t = x` into `rows/2 x 1`, interleaved `t = 2x + y` into `rows/4 x 2`), the
same q16 pairs either way.

| arm | target | ms/draw | ns/row | vs shipped |
|---|---|---:|---:|---:|
| shipped | 768x1 | 2.903 | 1890 | 1.00x |
| interleaved | 384x2 | **2.208** | **1437** | **1.31x** |

1.31x at the qkv shape on the shipped text, three runs to 0.4%, which is
lanefill's 1.35x on a body that only resembled the kernel -- confirmed here.

`probes/strip_probe` merges K column iterations into K independent
accumulator chains (the engine's decode, the same q16 output, the same pairs):

| strip | ms/draw | ns/row | vs shipped |
|---|---:|---:|---:|
| 1 (shipped loop) | 2.87 | 1875 | 1.00x |
| 2 | 2.31 | 1520 | 1.24x |
| 4 | **1.95** | **1275** | **1.47x** |

Three runs each, spreads under 1%.  This is the fetch-latency half of the
budget: `wband_probe` showed the stream rising 0.48 -> 1.79 GB/s from 1 to 16
requests in flight, and four columns merged is where the QPU's own body
starts to see it.  The arms are byte-identical in their pairs, so this is a
loop shape and not a numeric change.

One limit the probe hit and the design must respect: the probe stores one
matrix row a texel, so a 2432-row matrix needs a 2432-texel texture and VC4's
limit is 2048 -- the check fails there and the numbers are worthless. The
engine stores two rows a texel (rows/2 tall), which is why it runs the 2432-row
gate. Quote these numbers at 1536 and 2048 only.

### What the per-position attention passes cost

`probes/attpass_probe` runs the engine's own `att_qnorm_scale`, `att_qrot`
and `att_stats` text at the MiniMind3 shape (dim 768, 12 heads, head_dim 64,
seq 768, KV=q16) against a null draw measured the same way.  Board, 300 MHz,
three runs:

| pass | grid | wall ms/draw | counter ms/draw |
|---|---|---:|---:|
| null | 12x1 | 0.027 | 0.000 |
| qk-norm | 12x1 | 0.048 | 0.061 |
| qrot | 384x1 | 0.075 | 0.140 |
| stats | 12x1 | 0.044 | 0.044 |

Three things to read carefully.  The counter column exceeds the wall column
for two of them, so the 12-QPU divisor in `perfcnt.h` over-counts draws this
small -- the wall column is the one to use.  These are *pipelined* draws (the
same draw twenty times running), which is the floor; the engine's dependent
FBO-to-texture chain pays the 0.42-0.65 ms of [What a draw's time is made
of](#what-a-draws-time-is-made-of-vc4-counters), not this.  And all three
together are 0.17 ms a layer, 1.3 ms a token, against a 190 ms token: fusing
them would recover a couple of round trips at most, so this is the last thing
to optimise, not the first.

### The q16 encoder in the integer domain: correct, cheaper a fragment, worth nothing here

`x_q16enc_at` is fp32 end to end, and its two `floor`s are five instructions
each on this ISA (`vc4_program.c:596-611` `ntq_ffloor`: FTOI + ITOF + FSUB +
predicated FSUB + MOV, because FTOI truncates toward zero), so the store under
every elementwise pass spends about twenty instructions a value.  The tail --
the `q/256` split and the two divides -- is a shift, a mask and one division in
integers.

`probes/enc16_probe` runs all 65536 codes through three encoders at two scales
and three rounding-boundary offsets and compares the *bytes* the store holds:

| encoder | board (VC4) | Xe |
|---|---:|---:|
| `int(v*s+0.5)`, no floor | **2734 codes wrong** (low byte, every one negative) | 32768 wrong |
| `floor`, then shift / mask / divide | **0 of 65536** | 0 of 65536 |

The naive form is the trap the ISA sets: FTOI truncates toward zero, so it is
`floor` only on the positive half -- and which codes it breaks is driver
dependent (2734 on VC4, all 32768 on Xe).  The floor cannot be dropped; what
can drop is everything after it.

Priced in the four bodies the encoder lives in, 64 rows of each so the fragment
work is what is measured, best of five, the board:

| pass | shipped ms | integer ms | ratio | ns a fragment |
|---|---:|---:|---:|---:|
| rms_norm (32-way lane scan, 2 values) | 0.9174 | 0.8963 | **0.977** | 36.5 |
| swiglu | 0.3706 | 0.3450 | **0.931** | 7.0 |
| rope writer | 0.2862 | 0.2628 | **0.918** | 10.7 |
| residual add | 0.5232 | 0.4801 | **0.917** | 9.8 |

Two to eight per cent of a fragment's own work, and worth nothing in the engine,
because an elementwise pass is *one row*: 384-1216 values is 0.3-3 us of QPU
against a dependent draw that costs 0.42-0.65 ms on this board
(`probes/attpass_probe`).  Those draws are submit- and dependency-bound, not
instruction-bound, so their instruction count is the wrong lever; the passes
where instructions do bind are the matvecs, and there the epilogue is 53
instructions of ~25 000 (0.2%).  The change is available, exact and measured,
and there is nothing to buy with it today.
### The interleaved target is 1.53x on the qkv pass and unmeasurable on the token

`ROW2` (default off) puts the qkv projection's output in a two-row target with
`t = 2x + y` and teaches the attention readers the mapping.  Board, MiniMind3
q8, `KV_PACK=16 SEQ=768`, one session, `flock`, each arm one
discarded warm-up then three timed runs:

| arm | decode ms/token (three runs) | median | PPL |
|---|---|---:|---:|
| HEAD | 245.5, 231.8, 217.6 | 231.8 | 271.4925 |
| ROW2=0 (same binary, switch off) | 203.0, 207.2, 222.1 | 207.2 | 271.4925 |
| ROW2=1 | 223.3, 209.3, 218.6 | 218.6 | 271.4925 |

Correctness is clean: PPL identical to four decimals, `QKV_DUMP=1` 320 lines
identical across the three arms, greedy identical, no dropped draw.

The qkv pass itself does move: `LAYER_PROFILE` reads 3.709 -> 2.423 ms a
layer (1.53x), with the two control arms within 0.4% of each other, so that
number is real and larger than the probe's 1.31x.  It does not reach the
token: the attention block stays at 14.0-14.9 ms a layer, so the saved
1.27 ms is absorbed by the dependency chain rather than removed from it.

And the token comparison cannot settle it: ROW2=0 runs a code path that is
byte-identical to HEAD and reads 10.6% faster, so this session's noise floor
is above the 5% bar the lever would have to clear.

The paired experiment settles it: six alternating on/off pairs in one session,
the per-pair difference in ms (+22.9, +41.2, -4.9, -33.3, -0.5, +31.5), median
**+11.2 ms (+5.5%, no gain and possibly a loss)**, PPL unchanged at 271.4925.
The spread is about +-20% a pair with the board's other work running, so the
token-level effect of this lever is below this machine's noise floor.  `ROW2`
stays off; the pass-level 1.53x is the claim that survives.

### An indirect uniform read is 1.25x a fetch plus a q16 decode, and the first probe said otherwise

The design record proposed raw f32 for the small vectors -- the rope table, the
qk-norm scale -- on the grounds that a uniform read is one instruction with no
TMU latency and no format conversion.  Mesa does reach that path
(`vc4_program.c:97 indirect_uniform_load`), so the question was only what it
costs.  `probes/uniform_indirect_probe` reads eight values a fragment twice
over: once from a uniform array at a dynamic index, once from a texture with the
engine's q16 decode.

The first run used a 1024x1 target and reported a 3-to-12% difference, which was
read as a wash.  That reading was wrong: a 1024-fragment target is sixteen tiles
64 pixels wide, so the draw's own setup dominated and the per-fragment work
never filled the QPUs.  Filling it (1024x256 = 262144 fragments) gives the real
number:

| N | board U | board T | U/T |
|---:|---:|---:|---:|
| 16 | 1.7116 ms | 2.1329 | **1.25x** |
| 32 | 1.6452 | 2.0243 | **1.23x** |
| 64 | 1.6456 | 2.0495 | **1.25x** |
| 128 | 1.6420 | 2.0603 | **1.25x** |

Per fragment that is 6.26 ns against 7.8 to 8.1, and the QPU dump says where it
comes from: the uniform arm is **74 to 80 instructions**, the texture arm **96 to
103**, for the same eight reads and the same eight adds.

The dump also corrects a claim the design record makes.  An indirect uniform
read on vc4 is **not** a QPU uniform-file access: every one of the eight reads
disassembles to `add tmu0_s` then `load_tmu0` then two `nop`s and a `mov` --
Mesa services the dynamic index out of the uniform area **through the TMU**, with
the same three-cycle wait a texture fetch has.  So the saving is the payload, not
the latency: one 32-bit word instead of a texel plus a two-byte q16 unpack plus
two more arithmetic ops.

The source says why it is the TMU and not the uniform file.  A QPU uniform
read takes an *immediate* address, so it can only name a value the shader knows
at compile time; a per-lane dynamic index needs an address computed at runtime,
and the TMU is the only unit that fetches at a register address.  Mesa therefore
binds constant buffer 0 as a block in memory (`vc4_uniforms.c:249` uploads it
and hands the shader its address as `QUNIFORM_UBO0_ADDR`), writes the byte
offset into the TMU's S coordinate register and reads the result back:

    qir_ADD_dest(c, qir_reg(QFILE_TEX_S_DIRECT, 0), indirect_offset,
                 qir_uniform(c, QUNIFORM_UBO0_ADDR, nir_intrinsic_base(intr)));
    c->num_texture_samples++;
    ntq_emit_thrsw(c);
    return qir_TEX_RESULT(c);        /* vc4_program.c:96-118 */

The clamps above it are the comment "Clamp to [0, array size).  Note that
MIN/MAX are signed", and the `range - 4` is the last element's byte offset,
which is why the stride is sixteen bytes (`shl 4`) and not four: a std140 array
of floats pads each element to a vec4.  `ntq_emit_thrsw` then issues a thread
switch after the fetch, but only when the fragment shader is threaded
(`vc4_program.c:78-92`); the probe's shader was not, which is why the dump shows
two `nop`s instead -- the latency simply waits.

So on this hardware "put the small tables in a UBO" is not a cheaper memory at
all: it is the same TMU, one fetch a read, and the only thing it saves is the
q16 unpack.  The design record's premise -- a uniform read is one instruction
with no memory latency -- is a desktop-GPU assumption, and it does not hold for
VC4.

Per read that is four ALU instructions of address work -- `and` against the array
mask, `add` for the loop offset, `shl 4` because a uniform slot is sixteen bytes,
and the `max`/`min` clamp Mesa emits in `vc4_program.c:103-104` because a GLSL
out-of-range uniform index is undefined -- then the address, the TMU load, its
wait and the move.  Eight of those, plus one `itof`/`ftoi` pair for the pixel
coordinate, is the 74.

What that is worth in the engine is small and bounded: the rope table and the
qk-norm scale are read once or twice per fragment inside kernels of one to two
hundred instructions, so the saving is roughly three instructions a read, which
is 1 to 3% of an attention pass and under a percent of a token.  The idea is
real; it is not a lever, and it does not change the 180-183 ms picture.

### What a matvec actually costs: the audit of the instruction model

`kg_matvec_budget()` was a planning number, `strip*14 + 6`, and the audit (2026-12-02)
measured what the board executes instead.  Seven kernels, one draw each on the
board at 300 MHz, best of five, QPU listings parsed from `VC4_DEBUG=qpu` with
`probes/instr_audit_probe` (`time` / `dump` / `parse`):

| kernel | formula | exec, K=1 | off by | ns/weight | both-slots-idle |
|---|---:|---:|---:|---:|---:|
| kg_q8_pair_logits(1536,768) | 3840 | 23 896 | 6.22x | 2.46 | 5.7% |
| kg_q8_pair_swiglu(2432,768) | 3840 | 26 479 | 6.90x | 1.76 | 4.5% |
| kg_q8_add_pair(768,768) | 3840 | 23 723 | 6.18x | 2.66 | 5.7% |
| kg_q8_add_pair(768,1216) | 6080 | 37 499 | 6.17x | 2.62 | 5.7% |
| kg_q8_single_row(1536,768) | 3840 | 17 732 | 4.62x | 3.53 | 12.0% |
| kg_i16_row(768,512) | 5120 | 22 854 | 4.46x | 6.57 | 10.1% |

Three things fall out of it, and the first one matters more than the table.

**The 2.2-versus-9.6 puzzle was a unit.**  A QPU instruction is four clocks.
2.458 ns a weight at 300 MHz is 8.8 QPU clocks, which is 2.21 *issues* a weight
-- and the formula's 2.5 issues a weight is 13% above that, not 4x.  The model
was counting instructions and the measurement was counting clocks, and the
coincidence that made it look wrong came from the lane waste: a one-row target
issues each listed instruction for about seven fragments, so the per-fragment
issue count (23 896/7 = 3 414) is close to the 3 840 the formula gave.

**What the instructions are.**  Per four-column step the pair-logits body is 124
instructions: 12 TMU, 102 ALU, 7 NOP, 3 branch.  The eight multiply-adds the
step exists for are **6.5%** of it.  Thirty-one to 44% of all instructions read
a uniform, and that is the q16 activation decode: a matvec on this engine is
**decode-bound, not MAC-bound**, and that is the measured reason the
"obvious" optimisations -- fewer fetches, better MAC scheduling, wider rows --
kept measuring as nothing.

**The corrected model is a table, not a formula.**  `exec = A + iterations * B`
per (family, strip) reproduces all seven kernels at K=1 and at K=2 to under
0.1%, and transfers across shape (add_pair's 768 and 1216 columns share
A=107, B=123 exactly), while one body constant cannot: a four-column step is 124
instructions for pair-logits and 92 for single-row.  Wall time is that count
times 0.147-0.205 ns (mean 0.166), within 9% for every family but swiglu, which
carries more TMU traffic.

### The activation format axis is exhausted

The audit said 31-44% of a matvec's instructions read a uniform and that is the
activation decode, so the obvious next move is a cheaper activation format.  It
does not work, and the measurements say why.  Board, five kernels, five formats,
per fragment invocation, K=1:

| kernel | I16_2 | I8_4 | I16_1 | F32 | BF16 |
|---|---:|---:|---:|---:|---:|
| pair_logits(1536,768) | 23 896 | 23 896 | 25 237 | 35 032 | 31 383 |
| add_pair(768,768) | 23 723 | 23 459 | 26 340 | 37 668 | 32 866 |
| add_pair(768,1216) | 37 499 | 37 011 | 41 572 | 59 508 | 51 906 |
| pair_swiglu(2432,768) | 26 479 | 27 243 | 28 781 | 44 905 | 39 913 |
| single_row(1536,768) | 17 732 | 17 732 | 22 149 | 33 477 | 29 636 |

**The decode scales with the number of weight lanes, not with the format**, so a
format switch substitutes arithmetic rather than deleting it: the region above
the texture traffic and the FMAs stays 73-92% of the body in every one of the
five representations.  The cheapest format is I8_4 and it moves instructions by
-7.4% to +2.9% while being 1% to 8% *slower* per fragment on the board, and the
wide ones cost +31% to +89%.  The control that makes this conclusive: I8_4
quarters the activation plane and halves the activation fetches, and lands on
the *same* instruction count as I16_2 (23 896 = 23 896, 17 732 = 17 732).

End to end on q8 MiniMind3 (2026-12-02), the pins reproduce exactly (270.9168 / 326.1483),
and then:

| ACT | PPL (SEQ 768) | decode, Xe | decode, board |
|---|---:|---:|---:|
| default i16 | 270.9168 | 10.272 ms/token | 196.0 ms/token |
| i8 | 282.2635 (+4.19%) | 8.867 (-13.7%) | 213.2 (+8.8%) |
| bf16 | 275.1014 (+1.54%) | 11.463 (+11.6%) | — |
| f32 | 272.5569 (+0.61%) | — | — |

The cheap representation pays only on the Iris Xe, and it pays in speed for
accuracy; on VC4 it is slower and less accurate.  q4 with ACT=i8 is refused by
design ("qkv is q4, which cannot read x8_4").

**A bug fell out of this**: `ACT=f32` did not run at all -- it died at startup
with `no function with name 'x_f32enc'`, because `rms_norm` emitted
`x_codec_glsl(BF16)` unconditionally and never the F32 encoder its own f32 body
calls.  One line in `shaders_block.cpp` now emits it when `out == F32`; the
digest table did not move (204 programs / 10 877 bytes at the time; current gate table is 219 / 11840), because no dumped entry
uses that store format, and `ACT=f32` runs on both machines for the first time.

### Four weight rows a fragment: the decode amortises, the wall time does not

`probes/instr_audit_probe --rpf N` forces the rows a fragment.  Three of the
four q8 shapes have no 4-row body at all: `kg_supported()` pins PairLogits and
AddPair to two rows and the projection store to one, because a fragment stores
one RGBA8 texel -- two q16 values -- and the GL path has one colour attachment.
The emitter's only 4-row store is PairSwiglu's u8, four rows a texel.

Board, 300 MHz, best of five, K=1, the clean within-family A/B:

| swiglu(1216,768) | lanes | instr/weight | ns/weight |
|---|---:|---:|---:|
| two rows a fragment | 4 | 8.62 | **1.79** |
| four rows a fragment | 8 | 6.78 | **3.47** |

The step is `58 + 19.75 * lanes`, so the shared activation pair is 42% of the
four-lane body and 27% of the eight-lane one, and roughly 4.94 instructions a
weight are per-lane and never merge.  The draw issues 21% fewer instructions
(16.10 M to 12.66 M) and takes 1.94x longer: a listed instruction costs 0.512 ns
at eight lanes against 0.208 at four, which is VC4's TMU stall.  On Iris Xe the
same pair is flat (0.198 against 0.200 ns a weight), so the shape is sound and
the cost is the board's; strip does not rescue it (K=2 removes 15% of the
instructions and 0.0 ms).

**The lever is lanes, not rows, and the engine already pulls it.**  A q16 store
lets a fragment amortise over at most four lanes -- two rows of one texel times
two weight planes -- and that is exactly the FFN gate: 1.79 ns a weight against
pair-logits' 2.45, a 27% advantage from having a second plane to fill.  Beyond
four lanes the store blocks it (one texel; the 2026-11-21 `qkv_rows_probe`
measured grid-split +15% and a deeper body -2%), and the only four-row shape
that wins writes u8, which is the `ACT=i8` stream at +8.8% token time and
+4.19% PPL.  Decode amortisation is closed on the q16 path.

### The qkv projection cannot take the gate's fourth lane

The FFN gate's 1.79 ns a weight comes from four lanes: two rows of one texel times
two weight planes, because gate and up **fold** -- `x_st2(sl(qz(gate)), v1)` puts
both in one texel.  q, k and v are three independent projections of the same
row, so lanes equal stored values and nothing folds.  A fragment stores one
RGBA8 texel: two q16 values.  Four lanes of qkv would be eight bytes a fragment,
i.e. a second colour attachment, and the GL path has one
(`GL_MAX_DRAW_BUFFERS` = 1, `glDrawBuffers(2,...)` returns
`GL_INVALID_OPERATION`).

Interleaving `(q_i, k_i)` into one texel changes *which* two rows share a texel,
not how many lanes a fragment amortises: still 768 fragments, two values each,
two weight fetches -- exactly today's 2.46 ns a weight.  It also costs the
consumers: `att_score`'s Q fetch and `att_kv_rope`'s K and V pairs each want
their own adjacent pair in one texel and cannot both have it, so the KV write
would go from one fetch to two.

The only expressible four-lane qkv is `qkv_rows_probe`'s r4 (four rows in two
texels, both grid halves running the loop): **+15%** per stored row, and its
deeper-body variant is -2%, inside noise.  And `ROW2`, a different qkv
interleave for lane fill, already showed the chain absorbs a pass-level win of
this size: the qkv pass went 3.709 to 2.423 ms a layer (1.53x) and the token went
**+5.5%**.

So the fourth lane is a fold, and the qkv projection has nothing to fold.  This
closes the lane-amortisation family: the store is the ceiling on this path and
the engine is at it.

#### Instrument traps found while building the stage account

Three ways to silently misread this board's counters:

- `LOGITS_PERFCNT=1` prints nothing unless `PERFCNT=1` is also set, because
  `GPU::pc_init()` returns before arming anything when the global counter is
  off.  An arm that sets only the per-pass variable looks like "the logits stage
  has no counters".
- A `DUP_PROFILE` replay reads **cumulatively** (roughly double), because the
  monitor cannot be re-armed while the parent region is open.
- `LAYER_PROFILE`'s per-stage milliseconds are **not wall**: it puts a
  `glFinish` at every mark, so the stages sum to 294-323 ms a token against a
  real 184.  The frag/exec/idle counters are unaffected; use a `TIMING=1`-only
  arm as the wall reference and apportion the round trip by draw count.

### The 124-instruction step, accounted, and the two rewrites that survive the strip

Every instruction of the shipped `kg_q8_pair_logits(1536,768)` loop body, assigned
once (the per-index map is in `probes/instr_audit_notes.md`):

| role | count |
|---|---:|
| loop bookkeeping (counter, 5 flag compares, 8 flag moves, 3 branches, 8 delay nops) | 30 |
| fetch address arithmetic (5 itof, shl, adds, "+0.5", 5 divides, shuffles) | 25 |
| weight unpack (q8 byte to float, `c*255-128`) | 16 |
| the eight FMAs | 16 |
| q16 activation decode (4 values, sign fixup and select) | 18 |
| texture fetch (4 calls of 3 instructions) | 12 |
| register-pressure moves and pass-throughs | 7 |

Two corrections to the model: the eight FMAs are **16** instructions and that is
the ISA floor (the add slot cannot read the mul slot's output, so no instruction
pairs a multiply with its accumulate), and the parser was counting the vertex and
coord programs into the fragment block, so its `exec` reads 31 high and the
audit's `A=88` is really 57.

**What can be removed, measured on the board.**  Probe-only text rewrites,
one lock window a table, arms interleaved, best of five of five:

| variant | instr/wt K=1 | ns/wt K=1 | wall K=1 | wall K=2 |
|---|---:|---:|---:|---:|
| shipped | 15.56 | 2.442 | — | — |
| row coordinates hoisted | 14.44 | 2.248 | -8.0% | |
| one running float for all three coordinates | 13.31 | 2.074 | **-15.1%** | **-0.9%** |
| zero point folded into one activation sum | 14.94 | 2.233 | -8.6% | **-3.0%** |
| both | 11.94 | **1.759** | **-28.0%** | **-8.8%** |
| branchless decode | 17.81 | 2.636 | +7.9% | |
| `for` rewritten as `while` | 15.56 | 2.443 | +0.04% | |

This is the four-row lesson in a mild form: the coordinate win is a **K=1** win
that the strip mostly eats (-15.1% becomes -0.9%), because at K=2 the second
column overlaps the coordinate arithmetic.  The zero-point fold survives the
strip and is worth more there (-3.0% alone, -8.8% combined) because it shortens
the fetch-to-multiply dependency chain rather than the instruction count.  The
running-float rewrite is **texel-exact** (drift 0.004 texel against a 0.5-texel
margin, probe pixels byte-identical); the fold is a reassociation and still owes
the PPL gate.  Branchless decode is closed: the predicated select costs 4.5
instructions and a floor costs 9.  The 30-instruction loop tail is Mesa's
lowering, not the GLSL form.

### The two rewrites in the engine, end to end

The probe's `both` text is now the emitter's, behind `MV_LEAN` (off by default at introduction on 2026-12-02; flipped default-on later the same day in the section immediately below).  It
rewrites the inline I16_2 body of the four q8 families the runtime reaches --
PairLogits, AddPair, PairSwiglu, PairFused -- and only those: the generic X4Q
forms, the u8 four-row swiglu, the lowreg form and the q4/i16/t3 codecs keep
the shipped text byte for byte.  The coordinate rewrite is asserted texel-exact
at emit time (`kernel_gen.cpp` simulates the running float in binary32 over
every loop iteration and the emitted text carries the drift; above 0.5 texel it
refuses to emit), so it changes no fetch.  The zero-point fold is the
reassociation and owes the PPL gate.

Board, one binary, one discarded warm-up then six pairs of best-of-five
interleaved arms, `IGNORE_EOS=1 --gen 256`, canonical prompt, the whole
sequence in one lock window:

| pair | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| OFF best | 184.583 | 182.524 | 183.778 | 184.334 | 183.495 | 183.079 |
| ON best | 175.829 | 177.495 | 174.912 | 176.373 | 174.658 | 176.368 |
| ON - OFF | -8.754 | -5.029 | -8.866 | -7.961 | -8.837 | -6.711 |

Paired median **-8.358 ms/token (-4.46%)**, 6 of 6 pairs negative; minimum over
the 30 runs 182.524 -> 174.658 ms (-7.866 ms, -4.31%), arm-to-arm medians
-7.110 ms.  That is the size the strip K=2 lever paid with (-8.588 ms median)
and close to the probe's prediction (-8.8% of a 109 ms matvec is -9.6 ms), so
the rewrites are not absorbed: they move the token.

The PPL move is a reassociation's (2026-12-02), and it is not a regression.  Board (q8
SEQ=256, q4 SEQ=512, the machine's own pins): q8 279.7950 -> **276.1908
(-1.29%, a gain)**, q4 326.7931 -> 326.7886 (the q4 path does not reach these
families, so this is the format pin's noise).  Iris Xe (SEQ=768): q8 270.9168
-> **273.1459 (+0.82%)**, q4 326.1483 unchanged.  The board's q8 greedy string
flips back to the retired `我是一个AI助手，没有自我意识` rail class, which is
the same chaotic tripwire the strip flipped; PPL decided, and neither machine
lost quality.  At introduction the switch stayed default-off before flipping
default-on in "The lean body ships too" below.

**The cost trap that made the first engine arm 3.3x slower.**  The ON arm read
612 ms/token before the fix.  The GPU counters said the rewrite was *cheaper*
(w2's exec 106.7 -> 86.7 and attn's 100.2 -> 78.6 ms over a two-token profile)
while the stage walls
tripled: the engine rebuilds a program's text once per draw, and the emit-time
drift simulation is ~576 `snprintf`/`strtof` a text, which on the ARM1176 is
milliseconds.  `kernel_gen.cpp` caches the simulation and its note per
(cols4, K, iters); the ON arm then reads 174.7-180.6 ms.  A text emitter on this
board is a hot path, and a per-text check has to be paid once.

Reproduce: the same command with and without `MV_LEAN=0` (strip at its default
2); `test_kernel_gen` pins the new text per (family, format, K) and the gate's
golden digest table (`gate/shader_hashes.txt`, 204 programs at the time, now
219 / 11840) covers the shipped defaults.

### ATTN_FUSE is now the shipped block: 8.8 ms for removing a chain link

The stage account put 47.35 ms of the token in the round trip, and the draw
probe decomposed it: 555 us of every draw is the submit that cannot start until
the previous job retires (`vc4_predraw_check_textures` -> `vc4_job_submit` ->
`DRM_IOCTL_VC4_SUBMIT_CL`), against 106 us for a framebuffer switch and 130 us
for a program switch.  So a draw removed from the *chain* is worth about a
millisecond, while a sibling merge is worth 0.3 -- and the cheapest chain link
was already built and off: `ATTN_FUSE` folds the qk-norm scale into the
rotated-Q pass, taking attention from seven draws a layer to six.

Board, one binary, five interleaved rounds (2026-12-02), `--gen 64`, medians: 183.7 ms
without, **175.1 ms with** (paired median -8.8 ms).  The numerics improved
rather than degraded: q8 PPL 270.9168 -> **270.2206**, q4 326.1483 -> 326.2876
(+0.04%, the q4 path does not reach this kernel), and the greedy string is
unchanged on the laptop.

It is the default now (`switches.cpp` marks it permanent, `ATTN_FUSE=0`
restores the two-draw block).  Two consequences recorded deliberately:

- the digest table was **re-baselined** on the six `att_qrot` entries, which
  grow 5923 to 6026 bytes because the fused body carries the scale; 204
  programs at that commit (now 219 / 11840), and the unfused `att_qrot` is no longer in the table -- it is
  reachable only with `ATTN_FUSE=0` and is covered by the PPL pin instead;
- the pins in AGENTS.local.md moved to 270.2206 / 326.2876 (2026-12-02).

One trap on the way: the switch is read in two places (`gpu_attn.cpp` decides
whether to draw the qknorm pass, `shaders_attn.cpp` decides what text the qrot
pass carries).  Flipping only the first made the default path skip a draw whose
scale the shader still assumed, and PPL went to 7673 -- a garbage number, not a
crash.  Both reads now use `!env_zero(...)`, which is the pattern
`common.h` documents for exactly this mistake.

### The lean body ships too: 184.9 -> 167.9 ms on the board

`MV_LEAN` (the row-coordinate hoist and the q8 zero-point fold) is on by
default since 2026-12-02.  Board, `--gen 64`, the same canonical prompt, two
runs after the fused attention block: **167.93 and 171.79 ms/token** against the
184.87 the day started with, i.e. about **-9%** for the two flips together.

The price is a reassociation (2026-12-02), and it is paid where the rail is:

| machine | q8 PPL | q4 PPL |
|---|---:|---:|
| laptop | 270.9168 -> **272.5036** (+0.59%) | 326.1483 -> 326.2876 |
| board | 279.7950 -> **276.1908** (-1.29%, better) | 326.7931 -> 326.7886 |

The board's q8 greedy string moves with its rail class, to
`我是一个AI助手，没有自我意识，也没有身体…`, which is the same class the strip's
reassociation produced in 2026-11-13 and is why the pin is PPL, not the string.

The dump had to be pointed at the shipped body: the four inline q8 entries now
set `s.lean = true` before `kg_matvec`, and the digest table was re-baselined,
because otherwise the gate would have been pinning a text the runtime no longer
compiles.  The non-lean body stays covered by `test_kernel_gen`'s own digests.

### The 4 KB instruction cache is a first-class limit

The q4 strip is a loss (2026-12-03) -- MiniMind3 q4, SEQ=768, five interleaved pairs:
**184.837 -> 275.065 ms a token (+48.8%, +90.23 ms)** with PPL 326.8016 ->
328.3090.  That is far too large for the reassociation the strip does, and the
counters name the mechanism: **the loop body stops fitting the VideoCore IV
slice's 4 KB shared instruction cache.**

| kernel | K | loop body | icache misses a draw | stall |
|---|---:|---:|---:|---:|
| q4_row4(1536,768) | 1 | 3.5 KB | 132 | 0.14 ms |
| | 2 | 7.9 KB | **49 260** | **1.41 ms** |
| q4_pair_swiglu4(1216,768) | 1 | 2.3 KB | 91 | 0.65 ms |
| | 2 | 5.5 KB | **54 901** | **3.69 ms** |
| q4_add_pair4(768,768) | 1 | 5.1 KB | 22 850 | 0.79 ms |
| | 2 | 10.0 KB | 23 966 | 1.33 ms |

Two bodies fit 4 KB at K=1 and pay almost nothing; K=2 puts both over and the
miss count rises 373x and 603x while stall rises 9.8x and 5.7x.  The add-pair is
already over 4 KB at K=1 (5.1 KB), so its K=2 only doubles the per-iteration
misses and its stall rises 1.6x -- and that ordering is the proof: **stall
tracks the miss count**, not the instruction count (the add-pair's exec is flat
at 0.83 ms while its stall doubles), not TMU traffic (waiting-TMU is 0.05-0.11 ms
and does not rise), and not geometry (quads are identical to the digit).  The
cost is 27-53 ns a miss.

Register pressure is real but is not the cause: peak liveness goes 28-43 -> 40-56
of the 64 A/B slots and register moves 1.5-2.5x, yet there is no VPM reload and
no thread switch at either K.  What matters is that q4's body has no headroom --
the q8 pair-swiglu peaks at 18 of 64 at K=1 and 27 at K=2, which is why the same
transform there sits at 1.1 -> 1.9 KB and keeps the win (-8.6 ms a token).

**The rule this gives:** a kernel's loop body is a budget, about 500
instructions or 4 KB, and a transform that doubles it is a 50% token regression
on q4 even when it removes instructions.  Any future text growth -- strip, the
lean body, a generic form, a wider decode -- has to be checked against the body
size before it is measured end to end, because the failure mode is silent: fewer
instructions, more time.

### Where a 189 ms token goes, and the two levers that did not move it

The per-pass counters on the board (8 steady tokens, one binary, `PROFILE_CPU=1
LAYER_PROFILE=1 PERFCNT=1`) close the token to four buckets:

```text
wall 189.4 = exec 109.1 + idle 15.5 + (frag - exec) 41.1 + other 23.7
```

`exec` is the QPU issuing valid instructions, `idle` is the GPU with nothing to
do, `frag - exec` is the QPU shading fragments without issuing (fetch and delay
slots, `nop=876` in the pair-swish kernel), and `other` is a 0.10 to 0.13 ms job
tax a draw (probed directly: `probes/jobcost_probe`, 0.39 ms a job at 24 to 48
fragment widths, 0.10 to 0.13 at engine widths) plus the three forced syncs.

Two levers were then tried against the 41 ms of stall, and neither moved the
kernel that carries the most of it:

| lever | result |
|---|---|
| strip the column loop, K=2 | matvec frag-minus-exec 10.15 -> 5.18 ms and logits 1.72 -> 0.90, the total 41.1 -> 37.4, the token -8.1 ms median over six pairs at 192.3 -> 184.7 minimum, and the shader stays threaded with no spill.  The FFN does not move: its per-16-weight fetches are already four weights and two activations, and `quads` is unchanged at K=2, so the strip buys instructions but not stalls there |
| four rows a fragment, u8 output | 1.92x **slower** in the pair-swish kernel (`probes/pairswiglu4_probe`): the activation fetches go 2 -> 1 per 16 weights but the fragment then runs eight weight fetches and eight accumulators serially in a single-threaded program (`sig_thread_switch=0`, `spill=0`), so frag-minus-exec reads 4.40 against 1.23 ms |

What this leaves: at q8 the weight fetch is already the RGBA minimum of four per
16 weights, so the FFN's stall is the price of the format, not of the loop.  The
one lever that would halve it is a weight format with eight weights a texel
(q4), which is a container and a quality decision, not a kernel change.

### The FFN's stall does not come back with fewer registers

The 876 NOPs in the pair-swish program are unhidden latency: the driver tries a
two-thread compile and falls back to one (`vc4_program.c:2652-2667`), and a
single-threaded shader can only cover a TMU fetch by emitting `qpu_NOP()` in
the scheduler's scoreboard loop.  The fix would be to fit the two-thread
register budget.  It does not fit: four source-level reductions, from two
activation temporaries up to two accumulators with the rows processed in two
passes, all stay at `sig_thread_switch=0`, keep the pairs bit-identical and
still use the high register file.  The QPU disassembly settles the Mesa
ambiguity: the single-thread xq8ps uses **r16 and above** in 31 distinct A/B slots
(K=1) and 32 (K=2); peak live is 23 at instruction 100 and 27 at 97, so
the two-thread windows r0-r15 / r16-r31 cannot hold it.  This is the
**register allocator** path (`vc4_register_allocate`), not
`last_thrsw_at_top_level`; the threaded compile is rejected before the
top-level thread-switch check matters.

So the FFN's 21 ms is the price of a two-row q16 kernel at the RGBA packing on
this driver, not of the loop shape: strip does not touch it (the fetch count is
unchanged), four rows makes it worse, the -128 fold is 19% and unstable, and
the register diet does not buy a second thread.

### The two-thread route is closed by its own test

Every program of a token was disassembled (`VC4_DEBUG=qpu`, 20 blocks) with a
linear liveness pass over the add/mul slots.  Three programs compile
two-threaded (`xqr`, `xq8p2a2`, `xp2sp`, peak 14, 14 and 4 registers) and
thirteen are single-threaded; six of those are within three registers of the
16-register window (`xsc` 17, `xrms2s` 17, `xq8p2a` 17, `xv` 18, the two
logits kernels 19) and the rest are 5 to 17 over (`xq8ps` 23, `xkv` 27,
`xrmss` 33).

Two things then closed the route rather than opening it:

- **The static NOP ratio does not separate the two.**  The two-threaded
  programs were counted at 82.3%, 82.6% and 84.2% NOPs and the single-threaded
  ones at 82.0% to 91.2%.  That measurement turned out to be counting the wrong
  thing: a vc4 disassembly line prints `nop nop, r0, r0` in the *add* slot
  whenever only the multiply slot works, so "lines containing nop" is 80-90%
  for any real shader.  The audit's both-slots-idle count is **4.5% to 12%**
  (`instr_audit_notes.md`), which is what a NOP actually is.  The conclusion
  stands on the register evidence above and on the dynamic A/B below, not on
  this ratio, and the earlier "up to 10 ms" estimate stays retired.
- **No positive dynamic evidence appeared.**  For the same family
  (`DUP_PROFILE=1 ATTN_DUP=rope,v`, 352 draws an arm) the two-threaded rope
  kernel spends 1.63 ns of fragment time a fragment against the single-threaded
  value kernel's 0.92, so if anything the other way; the two are different
  passes, which is why this is not a clean A/B either.

The clean A/B was attempted and could not be built: a uniform value is an
operand on this ISA and does not occupy a vector register, so twenty live
uniforms do not push a shader over the 16-register window
(`probes/thread_ab_probe.cpp`: every pressure variant still compiled with one
thread switch).  With no way to force the fallback in user space, and no
positive measurement, the route stops here; the levers that survive the night
are the strip and the attention key.

### The fused jobs are worth 3-5%, and that is below this board's threshold

`ATTN_FUSE` (attention 7 draws -> 6) and `FFN_MERGE` (two fused FFN kernels,
16 draws a layer -> 14) remove 24 of a token's 131 round trips, 18%.  Ten
alternating pairs on one binary, `IGNORE_EOS=1 --gen 256`, differences
on minus off in ms:

| pair | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| diff | +6.9 | -5.8 | -7.8 | -16.4 | +10.7 | -15.3 | +36.0 | -23.5 | -9.8 | -4.5 |

Paired median **-6.8 ms (-3.3%)**, 7 of 10 negative, minimum 195.3 (on)
against 205.0 (off): **-9.8 ms, -4.8%**.  The on arm's standard deviation is
15.0 against the off arm's 5.0, with three positive outliers (224.7, 221.3,
241.1) that look like the board's other work.

The pre-registered bar was a median of -8 ms with at least 8 of 10 the same
sign, so the direction does not clear it: it is recorded as consistent in
sign and unproven in size, not as a win.  No further stage is added to this
line on the strength of it.

The number that matters for the model is the size: removing 18% of the round
trips bought about 3-5%, not the 8-10 ms (4-5%) the 0.42-0.65 ms a round
trip would predict, and far less than the 65 ms the chain term implies.  That
0.42-0.65 ms was measured on an isolated serialised chain (596c239), and in
the real token the driver overlaps more than that probe assumed.  The
round-trip term is therefore smaller than 65 ms and the QPU term larger;
every projection that treated 131 round trips as ~65 ms has to be read down.

### The u8 activation plane is not a lever on VC4, and the format itself is fine

Prototype: the rms_att plane written as I8_4 (four values a texel) and read by
the qkv kernel, everything else unchanged.  Board, same session,
`IGNORE_EOS=1 --gen 256`, six alternating pairs: the qkv pass reads 5.613 ms
against 5.632 (0.3%) and the paired token median is -1.70 ms, under the noise
floor.  The probe's 1.39x does not reach this kernel, which is what the older
1.8-2.5 ns/MAC reading already said; the lever is closed.

The prototype also read PPL 93878 on VC4 against 270 on Xe with no dropped
draw, and the first reading of that was a driver defect.  It was not:
`probes/i8fmt_probe` maps all 256 bytes both ways -- a value b/255 rendered
into an RGBA8 target reads back as b, and an uploaded byte b samples as b/255,
on VC4 and on Xe alike, with zero deviation.  The numbers came from the
probe's own fragment index (`floor(gl_FragCoord.x + 0.5)`), so the encoding is
sound and the VC4 failure was in the prototype's path, not in the format.  A
guard that refused 8-bit activations on the board was written on the strength
of the bad reading and removed; Whether the shipped ACT8 path is sound on the board was then answered without the prototype: `ACT=i8` reads PPL 267.3512 against the default 271.4925 at SEQ 768 with coherent text, so eight-bit activations work on VC4 and the 93878 was the deleted prototype's own bug, not the format's.

### The strip does not transfer from the probe to the engine

`MV_LOOP_STRIP` merges K column iterations into K accumulator chains, in all
four q8 matvec families, through `kernel_gen`'s strip transform.  Probe:
1.47x at K=4 on an isolated body.  Engine, MiniMind3 q8 on the board,
`KV_PACK=16 SEQ=768`, three runs each:

| arm | decode ms/token (three runs) | median | PPL |
|---|---|---:|---:|
| K=1 (shipped) | 203.2, 240.8, 205.8 | 205.8 | 271.4925 |
| K=4 | 253.2, 245.1, 222.4 | 245.1 | 271.5002 |

The PPL agrees to 0.003%, so the transform emits a correct kernel; the wall
time is 19% worse.  The probe's 1.47x came from hiding fetch latency, and the
engine already hides it: its fragment shaders run threaded on the QPU and 135
draws are in flight, so the extra chains only cost registers and instruction
cache.  K=1 was the default until 2026-12-01; K=2 is now the default because the
engine-side A/B below paid for it: it reassociates the column sum into two
accumulator chains.

### The K=2 default

On 2026-12-01 this is a pure reassociation, not a logic change: q8 PPL moves +1.02% on the
Pi because the q16 rail classification changes (the Pi q8 greedy string becomes
the Xe q8 string), while q4's format pin moves only 0.004%.  The acceptance
decision was to take the 1% PPL for the token win; the per-machine pins live in
`AGENTS.local.md` and `engine/scripts/regression.sh` records the event.

| machine | model | SEQ | K=1 | K=2 | drift |
|---|---|---:|---:|---:|---:|
| Pi | q8 | 256 | 276.9686 | 279.7950 | +1.020% |
| Pi | q4 | 512 | 326.8056 | 326.7931 | -0.004% |
| Xe | q8 | 768 | 270.3170 | 270.9168 | +0.222% |
| Xe | q4 | 768 | 326.1483 | 326.1483 | 0.000% |

Greedy, canonical prompt `--gen 20 --greedy`:

| machine | model | K=1 | K=2 |
|---|---|---|---|
| Pi | q8 | 我是MiniMind，一个由jingyaogong | 我是一个AI助手，我的存在是为了提供帮助和信息。 |
| Pi | q4 | 我是MiniMind，一个高效的小参数AI模型，专注于 | 我是MiniMind，一个高效的小参数AI模型，专注于提供精准、 |
| Xe | q8 | 我是一个AI助手，我的存在是为了提供帮助和信息。 | same |
| Xe | q4 | 我是MiniMind，一个高效的小参数AI模型，专注于 | 我是MiniMind，一个高效的小参数AI模型，专注于提供精准、 |

End-to-end on the Pi (same binary family, K=1 vs K=2, `IGNORE_EOS=1 --gen 256`):
six paired runs give a median **-8.588 ms/token** (K1 min 192.501, K2 min
183.724); real wall (no LAYER_PROFILE) is 190.428 -> 184.865 ms/step, -5.563 ms
(-2.92%).  The token win is the 4% that bought the 1% PPL.

The FFN did not move: K=2 lowers matvec/logits frag-exec (-48.9%/-47.8%) but
FFN frag-exec goes +8.6% because both FFN draws are `x_q8_pair_swiglu` chunks,
and its pair body is single-threaded.  The default-2 decision is therefore about
the matvec/logits/token total, not the FFN stall.

**Gate blind spot (since closed).**  At the time of this 2026-12-01 change,
`gate/shader_hashes.sh` called the shipped builders rather than `mv_gen`, so the
K=2 text stayed invisible to the then-204-program / 10877-byte digest table.
`test_kernel_gen` now pins the K=2/K=4 and lean `kernel_gen` outputs directly,
and the shipped `gate/shader_hashes.txt` covers 219 programs / 11840 bytes.

### The weight stream

`probes/wband_probe` removes everything but the fetch: one texel a fetch, K
fetches an iteration into K independent accumulators, 4 to 32 MB of texture.

| loop body | GB/s |
|---|---:|
| 1 fetch, 1 dependent add | 0.48 |
| K=2 | 0.78 |
| K=4 | 1.04 |
| K=8 | 1.66 |
| K=16 | 1.79 |
| K=4, 32 MB footprint | 1.03 |

Reproduce: `make -C engine -B probes/lanefill_probe_pi probes/wband_probe_pi
CROSS_SYSROOT=...`, then on the board under the usual lock,
`flock -w 300 /tmp/vc4-pi.lock env PERFCNT=1 ./lanefill_probe_pi 1536 768 5` and
`flock -w 300 /tmp/vc4-pi.lock env PERFCNT=1 ./wband_probe_pi 1024 1024 3`.

The rate does not depend on the footprint (32 MB reads at the K=4 rate, 4 MB
too), so this is the board's streaming rate and not a cache effect.  The
engine's inner loops carry 2 to 4 fetches an iteration, so their fetch stream
sits at 0.8-1.0 GB/s: the q8 container's 59 MB a token is **57 to 76 ms** of
the 190, and the q4 container's 30 MB is 29 to 39.  That is why q4 is only 2.9%
faster than q8 despite half the bytes -- the bytes are not the only term, but
they are no longer negligible either, which is what the 2026-11-21 note said
from the other direction.

**Bypassing GL does not raise the ceiling.**  The other way to program these
QPUs is a hand-written kernel writing through VPM and DMA, with no render
pipeline in the path -- [V3DLib](https://github.com/axizo-pi/V3DLib).  Its own
benchmark (`docs/profiling.ods`; Rot3D, 1,024,000 vertices, ~18 flop each)
reaches 0.268 GFLOP/s on a Pi3 with 4 QPUs, **0.9%** of the 28.8 GFLOP/s peak,
against this engine's GL path at 0.754 GFLOP/s (**2.6%**) on the board.  So the
limit is the QPU's issue rate and not the GL interface, and the interface is
where the work is cheaper to express: the fixed-function front end packs four
fragments into a 16-lane instruction for free, and a hand-written kernel pays
that bookkeeping itself.

**The one real difference between passes is MACs per decode.**  The FFN gate
feeds four weight fetches from one decoded activation pair (16 MACs an
iteration, 1.82 ns/MAC); a plain projection has two fetches to share the same
decode (8 MACs, 2.5-2.9 ns/MAC).  Widening a projection to four rows needs a
second output texel, which the GL path cannot store; see
[`vc4-glsl-costs.md`](vc4-glsl-costs.md) for why bypassing GL does not pay.

### The q16 decode is already minimal

Four `dA`/`dB` calls run per inner iteration and are over half its
instructions, so they were priced against every alternative that stays
bit-exact (`probes/q16dec_probe`, inside the real matvec loop):

| decode | `exec=` ms | vs shipped |
|---|---:|---:|
| **shipped** `u>=32768.0?u-65536.0:u` | **1.99** | -- |
| branchless `u-65536.0*step(32768.0,u)` | 2.15 | +8% |
| uint sign-extend | 2.28 | +15% |
| int sign-extend | 2.30 | +16% |

A float select is nearly free on this ALU and an integer sign-extend is not,
which is the same finding `probes/t3dec_probe` reached for the 2-bit sign
decode.  Do not rewrite it.

## The logits pass

The vocabulary matvec is the one pass whose wall time is worthless.  Greedy
decode reads its result back, so the `glFinish` before the read waits for the
whole token's pipeline, and a wall lap charges the pass for that drain: 18.5 ms,
against 11.61 ms of QPU time (`PERFCNT=1 LOGITS_PERFCNT=1`, MiniMind3 q8,
6400x768, 2026-11-21).

| quantity | value |
|---|---:|
| `gpu=` | 11.61 ms |
| `exec=` | 9.93 ms (86%) |
| `idle=` | 0.15 ms |
| quads | 4,915,200 |
| **ns/MAC** | **2.36** |

2.36 ns/MAC is inside the 1.8-2.5 range every other matvec sits in, so the
logits pass is not slow and there is nothing in it to fix.  The 2.36 ns/MAC and
the 2.36 ns/quad agreeing is a coincidence of the kernel shape, not a
derivation -- the `quads` counter's accounting does not match a per-`texture2D`
model (the FFN gate reports 3x its fetch count, this pass 2x), so quads is a
relative signal only.

Greedy also has a second path, `GPU_ARGMAX=1`, which reduces on the GPU instead
of reading the logits back.  It is a measured loss on this board (193.4 against
190.5 ms a token) and stays opt-in.

## Per-model numbers that are state

Only the rows whose numbers are *required* to run the model, or that pin a
regression baseline.  Each points at the document that owns the explanation.

| model | must be set / known | PPL | read |
|---|---|---|---|
| MiniMind3 q8 | — | **24.1419** Xe (`SEQ=768`, 2026-12-14, containers carrying their completion BOS) / **24.0603** Pi (`SEQ=256`, 2026-12-14, board container carrying it) | `AGENTS.md` |
| MiniMind3 q4 | — | **30.7687** Xe (`SEQ=768`, 2026-12-14; a *format* pin, expect ~1% drift when the q4 path is rearranged) / **31.0907** Pi (`SEQ=512`, 2026-12-14, board container carrying it) | `AGENTS.md` |
| MiniMind3 i16 | — | 280.2156 (2026-11-14, before the container carried its completion BOS; not a regression pin — `regression.sh` pins q8 and q4) | `docs/checkpoint-container.md` |
| SmolLM2-135M | `RMS_STORE=f32`; `--res q24` at pack time | **7.7157** Xe / **14.2941** Pi (SEQ=512) | `docs/smollm2-135m.md` |
| SmolLM2-135M + English LoRA | English only; `RMS_STORE=f32`, q24 residual, `KV=q16`; `lora_nada` / `lora_eternis` | **27.4726** base / **27.5824** nada / **31.9929** eternis on `engine/eval/data/ppl/en_prose.txt` (2026-12-16, Xe, `SEQ=512`, 2583 tokens, 10 windows; `ADAPTER_ENABLE=0` reads base 27.4726) | `docs/smollm2-135m.md` |
| BitCPM q8 | `RMS_STORE=f32` | **35.5598** (SEQ=768, 247 tokens; 2026-11-19, reproduced from a fresh pack of the recipe) | `docs/bitcpm.md` |
| BitCPM t3 | `RMS_STORE=f32`; 2-bit matvec path | **35.6726** (SEQ=768, 247 tokens, 2026-11-20 after the gate-row fix `4c5b189`); the same file expanded to q8 levels (`T3_EXPAND=1`) is **35.6132**, so the 2-bit kernel costs 0.0015 nats/token (0.17%) | `docs/bitcpm.md` |
| RWKV-7 0.1B q8r | two layer loops, two pins; the fused GPU loop is the default since `af09bc7` and `RWKV_GPU=0` restores the CPU one | **9.2605** CPU / **9.1966** GPU (`SEQ=512`, 2026-12-09 on `rwkv7-opt` `5686c8b`; main `89641dc` reads 9.2605 / 9.1482, so only the fused loop moved — +0.53% from the decode reassociation) | `docs/rwkv7.md` |
| RWKV-7a DeepEmbed q8r | key 24 + kinds `0x2C`–`0x2E` + the embedded non-mmap tail at `tail_off`, all three or the file is refused; `RWKV_DE=0` ablates the table on both layer loops | **7.3483** Xe (`7.3481` `TEX_LIMIT=2048`) / **7.3491** Pi on default `RWKV_DE_GPU=1` (`7.3365` Xe / **7.3369** Pi on host `RWKV_DE_GPU=0`; `6069.0185` Xe / `6089.1725` Pi on `RWKV_DE=0`; `7.5193` Xe on `q4-g32` inline tail; `SEQ=512`, `7ef3549`) | `docs/rwkv7.md` |
| LFM2.5-230M q4 | serial warm path | 29.1588 (28.6196 with `Q16_DECODE=exact`) | `docs/lfm2.5-230m.md` |
| MoE (v3) | top-1, host routing | see the container's own rows | `AGENTS.md` |

**BitCPM's two bodies, same weights, same text** (Iris Xe, `RMS_STORE=f32`):

| | q8 container | t3 container |
|---|---:|---:|
| bytes | 435,368,297 | **167,520,233** |
| RAM to run it | 435 MB of texture | ~85 MB of texture (167.5 MB of file); the earlier host-expansion path wanted 342 MB and the board was OOM-killed at 280 |
| KL against the float32 forward | 0.0288 | 0.0278 |
| `bench_mc.py`, 100 items (2026-11-19) | acc 0.690 (fmt 0.690) | acc 0.710 (fmt 0.700) |
| IFEval, 24 cases x 3 seeds, greedy (2026-11-19) | pass **0.500** | pass 0.500; the failed-check lists coincide cell for cell |
| translation, 30 sentences, greedy (2026-11-19) | chrF **0.495** (0.511 zh→en / 0.479 en→zh) | 0.468 (0.521 / 0.415); t3 leaks the source script less (0.007 against 0.035) |

The t3 body is not a lossy step for this model: it carries a per-row scale where
the q8 path carries one scale a matrix, hence the slightly better KL and
`bench_mc`.  Its one repeatably worse cell is en→zh translation (0.415 against
0.479).  Its win is **memory, not speed** — on VC4 the 2-bit matvec costs
2.45 ns/MAC against q8's 2.97, a 1.2x, because the decode is ALU-bound and the
fetch is only 22% of the time; on Xe the uint decode is *slower* than q8
(0.109 against 0.063 at 1024x1024).  `probes/t3mv_probe` is the measurement.

## Model quality (the eval batteries)

Same-family comparisons only: these are absolute levels for one model, not a
ranking across tokenizers.

| model | `bench_mc` acc | notes |
|---|---:|---|
| BitCPM t3 | 0.710 | 2843 ms an item |
| BitCPM q8 | 0.690 | 4077 ms an item |
| pocket qat | 0.480 | |
| LFM2.5-230M | 0.380 | |
| MiniMind3 q8 | 0.220 | |

IFEval and translation for BitCPM are in the table above; `docs/evaluation.md`
owns the batteries and how to run them.

## Comparability

- **Across machines**: never for decode, strings or PPL.  The VLAB board and
  the laptop round the fused FFN differently, and SmolLM2-135M is the standing
  example of the same container disagreeing by 3.2x on logit distance.
- **Across `SEQ`**: never for PPL.  The window protocol moves with it.
- **Across tokenizers**: never for PPL as a quality statement.  SmolLM2's
  byte-level BPE turns the Chinese corpus into 1.76 bytes/token; BitCPM's
  73448-entry Chinese-first vocabulary pays 16 nats on its first token when the
  space marker is missing.
- **Across containers of the same model**: fine when the weights are the same
  and the body is lossless (BitCPM q8 against t3 above), otherwise state which
  body produced the number.
- **Across model sizes**: decode follows the draw count, and the layer count
  predicts that; parameter count does not.  A vocabulary embedding and head are
  read once per token, not once per layer, so a model with more parameters can
  decode faster.  On the 2026-11-13 Pi matrix, layer count fitted at R² 0.90
  against 0.56 for parameters.

## Where the history is

The dated campaign sections that used to live here — 120 of them, from the
first Pi matrix of 2026-11-01 to the t3 bring-up of 2026-11-19 — were removed
when this file became a reference table.  They are not lost:

```bash
git log --follow --oneline docs/benchmarks.md     # the file's own history
git show e7a36ec^:docs/performance.md              # the pre-compression text
git log -S 'a phrase from the measurement'        # find the commit that made it
```

Per the documentation rule in `AGENTS.md`, a number that matters is either in a
row here, in the owning document as one dated line with its commit, or in a
commit message.  Nothing is appended to this file.
