# Prefill batching

How a prompt's positions are evaluated, what batching can and cannot buy on
VC4, and the rule a scheme has to earn its complexity against.
`docs/benchmarks.md` owns the numbers.

## What a position costs

Measured on the board with a 2-bit ternary body (`docs/bitcpm.md`), one
position, `LAYER_PROFILE` corrected for its one-sync-a-mark tax:

| | ms | draws |
|---|---:|---:|
| arithmetic (433.8 M MAC at the kernel's 1.23 ns/MAC) | 534 | -- |
| the whole position | 1535 | 456 |

The 456 draws are `ffn` 144, `attn` 144, `rms_att` 48, `rms_ffn` 48,
`w2` 48, `wo` 24 -- six, six, two, two, two and one a layer.  Most of a
position is not arithmetic.  The per-draw overhead is shape-dependent, not a
universal constant: `probes/draw_probe` prices an empty draw at 0.12-0.19 ms,
but the attention passes at a prefill position carry 1.6-5.5 ms each
(`PROFATT`, t3 body, board: qkv 5.5, rope 2.2, score 2.0, qrot 1.7, stats 1.6,
v 2.3), because their grids are small or mostly causal-masked early-exits while
the draw's fixed cost stays.

## The rule

**A scheme that shares only the matvecs can reach at most the arithmetic
floor.**  The pair path did exactly that -- `w1/w3`, `w2` and the residual adds
shared between two positions, the attention and rmsnorm draws per position
untouched -- and measured no wall-time win on the board (2026-11-05,
`ec356b4`: serial 6.49 s against pair 6.59 s on a 37-token prompt).

So a scheme is worth its complexity only if it removes **draws** or makes the
fragments themselves cheaper.  Three levers, and they compose:

| lever | what it removes | helps |
|---|---|---|
| fuse the elementwise chain into the kernels around it | passes per position | prefill and decode |
| N positions a pass | draws per position, and KV fetches per fragment | prefill |
| chunked or speculative evaluation | positions | out of scope here |

## What N queries a KV fetch is worth on VC4

`probes/att_batch_probe` priced N dot products over one KV fetch with the
output folded away: ns/MAC fell linearly with N (19.03 at one query to 1.16 at
16).  That prices the compute, not a kernel -- a fragment writes ONE texel,
two q16 scores, so N queries against a KV pair (2N scores) cannot all come out
of one fragment.  `probes/att_out_probe` priced the dispatchable shapes at the
engine's grid (`seq/2 x heads`, 16 heads, seq 512, board):

| arm | ms for a full 8-query score set | ns/MAC |
|---|---:|---:|
| `q1` -- the shipped decode shape, 8 draws | 66.1 | 15.8 |
| `qN_serial` -- one draw, a fragment computes only its own query | 22.4 | 5.3 |
| `qN_recomp` -- one draw, a fragment computes all 8 queries, writes its own row | 56.9 | 13.6 |
| `qN_mrt` -- `glDrawBuffers` | unsupported: `GL_MAX_DRAW_BUFFERS` is 1 on VC4 | -- |

Two conclusions.  The chain-sharing form does not survive writing the output:
the redundant MACs cost more than the extra chains save.  But **fusing the N
per-position draws into one draw is a 2.9x win with identical per-fragment
arithmetic** -- the row layout is head-major (`row = h*N + b`), so adjacent
rows of a head read the same K slice and the 2x2 fragment quads coalesce their
KV fetches.  `q1` stays at ~16 ns/MAC even at 4096 fragments, so this is not a
small-grid occupancy artifact.

## The shipped design

`PREFILL_BATCH=n` (0 = off, the default; 2..16, currently capped at 16 in
`engine/src/core/session.cpp` and `engine/src/core/switches.cpp`) runs the prefill in groups of
n positions, three phases a layer:

1. **stage**, per position: rmsnorm, the qkv draw, the KV write, the rotated Q
   rendered into row b of an n-row staging texture -- the serial draws, in the
   serial order.  The residual is untouched here, so the order across
   positions is free.
2. **score**, once per group: one draw, grid `seq/2 x heads*n`, row
   `h*n + b`, causal up to `pos0 + b`.
3. **finish**, per position: stats and v read the batched score rows through
   `row = h*n + qrow0`; wo and the FFN are the serial kernels, the residual
   ping-ponging per-position targets exactly as the serial path ping-pongs
   `hidden_a_`/`hidden_b_`.

Every kernel is the serial text with the row substituted (the
`matvec_q8_batch` trick), which is what makes the logits byte-identical; the
serial shader text is emitted verbatim when `qbatch == 1`, so the digests do
not move.  No weight kernel changes, so the path is **format agnostic**: t3,
q8, q4, fused-W13, every KV axis and the hid_shift FFN scale all take it.  It
refuses what has no dense attention block to fuse (RWKV, hybrid conv) or
routes per position (MoE).  `--ppl` groups each window's warm-up run, so the
perplexity gate exercises the path.

## The pair path and the weight formats

`PREFILL_PAIR` (on by default) is the older scheme: two consecutive positions
share one layer pass for the FFN, so each weight texel is fetched and decoded
once per two positions.  It does not touch the attention draws.  Its
format-neutral half is the P2 layout plus `rms_stats2`/`rms_norm_pair2` and
`p2_split` (see `docs/engine-layout.md`); the format-bound half is three
kernels under `WStage::P2`/`P2Add`: the gate for two positions, w2 with the two
per-position residuals, and the chunked second w2 add.

Only q8, q4 and t3 have them.  q4's kernels read the 4-bit view, which is the
chunked FFN's default; `Q4_FMT=0` keeps the packed nibble view and `pair_ok()`
then refuses q4's pair (the slow serial loop is still correct).  t3's body
texel carries a row pair, so its two-position kernel reads only the half its
row owns and fuses gate + SwiGLU in one draw where the serial t3 gate is three;
its weight traffic is already two bits, so what it buys is draws.  i16 and q6
have no pair family at all.

Acceptance (Iris Xe, 2026-11-25, MiniMind3 q4, 72-token prompt): `LOGITS_OUT`
is byte-identical between `PREFILL_PAIR=0` and `1`, every hidden state of both
positions matches the serial arm's (`HIDDEN_DUMP`), `--ppl` is 326.1483 on both
arms, and the greedy strings are unchanged.  Warm prefill of that prompt is
0.630 s serial against 0.454 s paired (median of three interleaved pairs,
`PREFILL_REPEAT=3`); q8 on the same protocol is 0.583 s against 0.449 s.

t3 was accepted the same way on BitCPM-CANN-0.5B (2026-11-25).  Its shipped
container carries a hidden-scale key (`k = 1` on layer 23, which `pair_ok()`
must refuse), so the run used a `--no-rail-check` repack of the same source:
`LOGITS_OUT` is byte-identical on a 65-token prompt, every hidden state of both
positions at every layer matches, `--ppl` is 35.6726 on both arms and the chat
text is identical.  Warm prefill of that prompt is 2.193 s serial against
1.712 s paired (same protocol).

On the board those two formats keep the serial loop (`pair_ok()` refuses them,
2026-11-25): a pass there is finished before the next, and the pair's four live
accumulators and eight activation fetches a group outweigh the draws it
removes.  q4 is exact on the Pi as well (LOGITS byte-identical on the 72-token
prompt, PPL 326.8056 on both arms) but its warm prefill is 16.5 s against
12.4 s (three interleaved pairs, same prompt).  t3's gate is slower there and
not exact: its LOGITS differ from the serial arm in 71943 of 73448 words, so
the refusal is a correctness boundary, not only a speed one.  q8 keeps the
pair on the board -- it is the status quo, wall-neutral and cheaper in CPU.

**On Xe the q8 pair's byte-exactness is open, and it is not the weight half.**
The q8 pair diverges from its serial arm by one LSB at a late layer (first at
token 12, layer 5, in the attention output), while q4's pair is exact on the
same prompt.  q8's extra stage is the row-pair qkv kernel (`qkv_pair 1`); the
drift predates this work (it reproduces at f1bbf44 with the norm fusion forced
on both arms), and `--ppl` and the pinned strings do not see it.

**2026-12-05 update:** Since `MV_LOOP_STRIP=2` and `MV_LEAN=1` shipped on the
serial FFN/w2 kernels while the P2 kernels remained handwritten `K=1` non-lean,
`PREFILL_PAIR=1` vs `0` on q8 is now a reassociation rather than a 1-LSB drift:
6206/6400 logits differ (`mean |d|` 0.0395, `max |d|` 0.1758, cosine 0.999892)
with identical argmax and greedy reply on the canonical prompt (and up to
~6295/6400 differing, `mean |d|` 0.0687, on longer prompts).  Moreover, `--ppl`
never calls `step_pair()` (it calls `step()` at every position, and `step_group()`
only during warm-up when `PREFILL_BATCH` is enabled), so pair prefill numerics
are not pinned by `--ppl`; `engine/scripts/regression.sh` gates the shipped pair
prefill path through the `prefill-pair` logits comparison and the chat golden
strings.

The pair path's rule is the one to keep, because it caught a real defect:
its first wiring rounded the matvec to q16 and added the residual in a
later pass, and **two of 768 q16 values moved by one LSB** -- enough to
change the greedy text.  A batched path is accepted when

- `LOGITS_OUT` is **byte-identical** between the batched and serial arms
  on the same prompt (`cmp -l`, not a cosine, not the generated text),
- `--ppl` matches the serial number exactly, and
- the golden string is unchanged.

A cosine of 0.99 is a failure.  A cross-GPU comparison is not an
acceptance at all (`AGENTS.md`, Measurement rules).

On Iris Xe (2026-11-20) the path is byte-identical to the serial loop at batch
2/3/4/5/8/16 on the BitCPM t3 and q8 containers and on MiniMind3 q8
(`PREFILL_PAIR=0` both arms), and the SEQ=256 PPL is equal to the digit
(35.6726, both arms).  The acceptance also caught a latent defect in the
serial t3 FFN -- the pair chunk's first call reallocated its two-row target
between the two row draws, dropping the gate row; fixed in `gpu_ffn.cpp`
(`ffn_t3_pair_chunk`), which moved the serial t3 PPL 41.3734 -> 35.6726.

On the Pi Zero (2026-11-20, same container and prompt) `LOGITS_OUT` is
byte-identical between `PREFILL_BATCH=0` and `8`, and the SEQ=256 PPL is
34.1065 on both arms (the board's container is a different pack one corpus
token apart from the laptop's, so the two machines' PPLs are not comparable
to each other; each is comparable to its own history).

## What it buys on the board

Warm prefill (`PREFILL_REPEAT`, the cold pass discarded; completion mode,
t3 container, `GPU_LAYER=1 KV=q16 RMS_STORE=f32`, Pi Zero, 2026-11-20):

| prompt | serial | batch 8 | delta |
|---|---:|---:|---:|
| ~18 tokens | 24.85 s | 24.38 s | -1.9% |
| ~150 tokens | 201.7 s | 199.7 s | -1.0% |

**Below the board's 2% resolution** (`fb48114`), so the default stays 0.
The mechanism is real in isolation -- at the engine's own SEQ=1024 shape the
probe still prices the fused score set at 44.7 ms against 131.0 ms serial
(2.9x) -- but the score pass is a small fraction of a position at these
prompt lengths (2.0 ms of the ~16 ms attention block at pos <= 22,
`PROFATT`), most of its grid is causal-masked early-exits, and the batched
stats/v passes read a score texture N times as tall.  The path is accepted
and available for workloads where the score fraction grows (long context,
many heads); enabling it there is a measurement decision, not a correctness
one.  Fusing stats and v into the same draw is the remaining lever, and the
fraction arithmetic above is the reason it has not been spent.

## Measuring before building

`LAYER_PROFILE` gives the per-phase split and `DRAWCOUNT` the launches;
both exist.  A scheme whose target phase is not the largest one is the
mistake this page exists to prevent.