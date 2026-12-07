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

## PREFILL_2D: a layer in one draw (`W x H`)

`PREFILL_2D=0|2|4|8` (**8 by default**; `0` restores serial, and unset `PREFILL_2D`
yields to an explicit `PREFILL_BATCH >= 2`) evaluates a group of H positions as
one height-batched target: every pass of a layer -- rmsnorm, qkv, the KV write,
the rotated q, score, stats, v, wo, the FFN and the hybrid's conv block --
reads a `W x H` texture whose **height is the batch**, so a layer costs one draw
a pass instead of one a position.  The programs are the `*_2d` selectors in
`engine/src/gpu/gpu_select.cpp`; each takes its batch row from `gl_FragCoord.y`
with H as a uniform, and the serial text is emitted verbatim when the 2D flag is
off, which is why the dense path moved no digest.

VC4's `kDrawCap = 1024` is a **width-only** limit on a `W x H` target
(`probes/prefill2d_probe`, 2026-12-06): `608x8` and `1024x8` are single draws,
`1536x4`/`1536x8` strip by width, so the 2D strips use the same cap as the
serial ones.

### The hybrid (LFM2.5) conv block

A conv layer replaces attention with a depthwise causal convolution along the
*time* axis, so its 2D form is where the batch's height becomes time: fragment
`(q, b)` convolves channel pair `2q` at `pos0+b`, taps 1 and 2 read the batch's
own rows `b-1`/`b-2`, and at the bottom of the batch they read the two state
rows (`S1 = x[pos0-1]`, `S0 = x[pos0-2]`) -- exactly what the serial three-slot
rotation leaves there, so any batch height sees the history a token-at-a-time
run would.  After the convolution two row copies move the batch's last two rows
into those slots (the serial block pays none: its gate target *is* a state
slot).  `mul_act_2d` and `conv3_act_2d` are the shader builders; the block needs
`conv_k == 3` (the serial GPU convolution is three-tap too), int8 or RGBA4 int4
weights, and an even `out_proj` row count for the paired residual add.
`Session::prefill_2d_ok()` is the one place that decides.

### The MoE FFN (MiniMind3-MoE)

A routed layer picks one expert *per position*, so no single draw can cover the
batch's FFN.  The 2D form routes the batch inside the layer instead
(`Session::ffn_moe_2d`):

1. The router is one `W x H` projection (`x_i16_2d`, or the q8/q4 form for a
   container that quantises it), read back to the host -- one row an expert at
   one row of the batch -- and argmaxed per row by the same `pick_expert` the
   serial loop uses.  That is one sync a layer a *group* instead of one a layer
   a position.
2. The batch's rows are permuted so that one expert's rows are contiguous
   (`perm_row_2d`: a raw texel copy, so the residual is reordered without being
   decoded), giving each expert a row range of its own.
3. Each expert's FFN draws only its own rows -- the 2D drivers take a `row0`, so
   the viewport carries the bucket's offset -- and its two w2 chunk adds
   ping-pong between the compacted residual targets.  The buckets are disjoint,
   so no row mask is needed and no expert computes another expert's rows.
4. The residual is permuted back into the layer's target.

The rows are reordered, never recomputed: an expert reads the same q16
activation, the same weights, and accumulates in the same order the serial
routed step would.  A batch therefore costs at most `experts` FFN passes
(`draws` per layer: 3 rmsnorm + 1 router + 2 permutes + 4 a distinct expert)
against `H` serial ones, and the numbers are the serial path's.

The one shape it refuses is a routing scheme the serial path does not have --
`top_k > 1`, an unnormalised gate, or `MOE_FIXED` -- and a router in a format
without a height-batched projection.

It buys less than the dense gap, and the reason is the routing itself: with
`H = 8` rows and 4 experts a batch touches 3.6 experts on average, so the FFN
draws fall from 4 *a row* to 4 *a distinct expert* -- 32 to ~14 a layer instead
of to 4 -- and the FFN's pixels are unchanged (each expert draws `n_b` rows,
which sum to H).  The non-FFN passes -- norm, qkv, attention, wo -- are the part
that drops `H`-fold, and they are about half a routed layer.  `H = 8` is still
the height to use: `H = 4` touches 2.7 experts for half as many rows, i.e. more
router syncs and more draws a token (measured: 1.85x against 2.13x on q4).

The lever that would move the rest is the FFN's own draw count: `FFN_MERGE`
folds a routed expert's four draws into two on the serial path, and `PREFILL_2D`
refuses that switch today because the 2D path has no merged kernel.  The two
per-layer MoE row permutations (`perm_row_2d`) can also collapse into the
following norm pass.

Evidence, 2026-12-06 (`ad30b96`; MiniMind3-MoE, 59-token English prompt,
`GPU_LAYER=1 KV=q16`, `PREFILL_REPEAT=3`, the warm repeats):
- Xe, q8: 130.8 -> 30.0 ms/token (4.4x), q4: 130.9 -> 36.6 (3.6x); draws
  25527 -> 5512 (q8) and 26941 -> 5716 (q4), `GL_AUDIT` `self_sampled=0`.
- Pi Zero (ARMv6/VFPv2, load ~0.5, one process a `PREFILL_REPEAT=3` arm, so the
  two `prefill_warm` samples share the process): q8 10.20 / 10.46 s ->
  9.17 / **5.20** s, q4 12.56 / 12.61 s -> 5.92 / **5.90** s -- 2.0x and 2.1x,
  the q8 arm's first sample still settling.  `H = 4` q4 is 6.82 / 7.22 s.
  `LOGITS_OUT` `cmp -s` is EXACT at `PREFILL_2D=0` vs 4 and vs 8 on both
  containers, the 89-token chat prompt prints the same reply, and `dmesg`
  gained no V3D/DRM/CMA line.
- Xe, q4 length sweep: logits byte-identical at 11/20/30/45/65/94/128 tokens,
  i.e. at every batch remainder including 0 and 1.  `--ppl` identical
  (`SEQ=512`: q8 364.6646, q4 442.3346), and the whole regression runs ACCEPT
  *under* `PREFILL_2D=8` with its MoE arm on (the dense pins do not move).
- The cold-startup debt above is the routed model's too.  The first prefill of a
  2D arm took 49.9 s against 36.2 s serial on the board: a 2D prefill links none
  of the serial per-token kernels (attention, router, the expert FFN) and the
  first decode token after it links all of them, which is the `shader=` column
  of `TIMING` (24.9 s against 16.2 s).  Startup precompilation (`PRECOMPILE=1`,
  below) eliminates both the prefill and first-decode link stalls.

### Long context: a batch inside one KV slice

A split KV cache (`att_nseg_ > 1`, `docs/long-context.md`) gives the 2D prefill
no new geometry, only a boundary: a batch writes **one** KV/VS slice, so
`Session::p2d_runs()` splits a group where the slice changes and hands each part
a `pos0` inside its slice (`att_seg_len()`/`att_seg_off()`); a one-position
remainder takes the serial step, because the 2D kernels are two rows at least
and the split is arithmetic, not a policy.  Every writing pass -- the V step
plane, the rope'd K/V row, the rotated Q -- uses the batch's own slice and the
offset inside it, and the batch's own program is the slice's (`SEG`/`SEGK` are
in its text, so `x_kv_rope_2d(segk)` and friends take the slice number).

Attention is over the whole prefix, so a batch in slice `sg` scans slices
`0..sg`: each past slice is all-past, its own slice is bounded by the queries.
Two details make that byte-identical to the serial split path rather than merely
equivalent:

- **The batch's position in a slice's own frame.**  A past slice is handed
  `pos = off + (sg-k)*SEG` -- the serial path's global position minus that
  slice's base -- not a "big enough" bound.  The serial scan's range end puts
  one pair past a full slice, and whether its second half is added depends on
  exactly how far the query is past that end (`t1 = SEG+1 <= p`), so a bound
  loses one V term and moves an LSB.
- **The join is one row a query.**  The (max, sum) pair is a `heads x H` plane
  and its fold is the serial fold's host arithmetic one row at a time; the value
  fold reads a plane of per-slice partials at the fragment's row (`x_row_glsl`,
  the format's own read with the row as an argument) and sums them in float,
  because packed fixed point cannot be added by the blender.  The stats fold is
  a host readback of one plane per slice that a two-sampler max/add shader would
  move onto the GPU.

Two preconditions from the serial split apply unchanged: `KV_VSTEP` planes and
the rope table are per slice, and each slice's program is a separate compile (so
`precompile_attention` loops the slices and links the fold too).

Evidence, 2026-12-07 (`GPU_LAYER=1 KV=q16 SEQ=768`, MiniMind3 q8, `SEG_CAP`
forcing the split on a machine whose own limit would not, `--greedy --gen 1`,
`LOGITS_OUT cmp -s` `PREFILL_2D=0` vs `8`):
- 72/73/80/88/89/97/193-token prompts at `SEG_CAP=72` (a 72-position slice:
  2 slices for the short prompts, 3 for 193), and 97 tokens at `SEG_CAP=64`/`32`,
  193 at `128`/`64`/`8`: **EXACT** at every arm -- `SEG_CAP=8` is 96 slices and
  exercises the fold's rounds.  The failing arm before the per-slice position
  frame above was one LSB in one position's slab of the value partial, which
  reached the logits as 0.2: the model is chaotic, so the *attention output* is
  what localizes it and `LOGITS_OUT` is the gate.
- MoE q8/q4 (`SEG_CAP=72`, 193 tokens) and LFM2.5 QAD q4 (hybrid conv, 193
  tokens): EXACT.
- `GL_AUDIT` `self_sampled=0` (`draws` 99809 serial vs 9127 at `SEG_CAP=72`,
  `--gen 8`), `--chat --greedy` prints the same reply on both arms.
- Pi Zero (`engine_mm3_pi.m4`, ARMv6/VFPv2, `GPU_LAYER=1 KV=q16 SEQ=4096` ->
  SEG=2048, nseg=2, `--gen 1 --greedy`): `LOGITS_OUT` EXACT at a 356-token and a
  2841-token prompt (the second crosses the 2048 boundary, so its later groups
  scan two slices) and at `SEG_CAP=256` (nseg=16) on the same 356 tokens; no new
  V3D/DRM/CMA line in `dmesg`; the board's default-path PPL pins did not move
  (`276.1908` q8 `SEQ=256`, `326.7886` q4 `SEQ=512`).

**What the split costs the batch, on the board (2026-12-07, one run an arm).**
356 tokens: prefill 86.2 -> 30.1/37.2 s (ttft 91.7 -> 30.3/37.5 s).  2841
tokens: prefill **1087.8 -> 550.5 s** (382.9 -> 193.8 ms/token, ttft 1094.9 ->
550.9 s) -- **1.98x**, not the 3x of a one-slice window, because a batch in
slice 1 scans both slices and the scan's *work* is the same in either path (the
2D batch parallelises the queries, not the keys).  Once the scan dominates the
draw-count saving, the board's long-context prefill gain settles near 2x; the
serial numbers carry a 7.0 s first-decode link that `PRECOMPILE=1` removes from
the 2D arm (0.1-0.3 s).

### What it refuses

RWKV, the encoder-decoder and BiCrossGate blocks, an unchunked FFN (`!ffn_chunked`,
where serial `SplitPair` quantizes `w1`/`w3` through `q24` between passes), a
container with a bias row, an FFN path
with no 2D kernel (`FFN_MERGE`, `FFN_PAIR=0`, `FFN_FUSE=0`), a weight format
outside int8 / int4, non-`i16` activation/residual/FFN streams, serial-only
diagnostic probes and overrides (`CPU_FFN`, `STAGE_DUMP`, `HIDDEN_DUMP`,
`QKV_DUMP`, `ATT_DUMP`, `FFN_DUMP`, `PASS_DUP`, `MATVEC_DUP`, `ATTN_DUP`,
`DUP_PROFILE=1`), and -- on a routed model -- `top_k > 1` or `MOE_FIXED`.
`PREFILL_BATCH` is unchanged and still refuses a hybrid: it batches only the
attention internals.

The q4 views follow the container, not the switch: a MoE q4 container keeps
`qkv`/`wo`/`w2` in the packed nibble stream and marks only the expert gate/up
planes RGBA4, so the 2D path draws the packed row (`Q4Row`) and the packed
paired residual add (`Q4AddPair`) where a dense q4 model uses the 4x4 forms.
Both read the residual at the batch row; the packed add's residual fetch was the
one place the 4x4 pair already did that and the nibble pair did not.

### Acceptance

The group path's bar, plus the prefix cache as a second copy of the same claim:
`LOGITS_OUT` byte-identical (`cmp -s`) between every arm, `--ppl` identical, the
golden string identical, and `--build-prefix-cache` writing a byte-identical
`.kv` (KV rows *and* conv-state rows) from the serial and the 2D arm.  A prefill
that *continues* from a loaded cache -- its first group's history written by the
serial path -- is byte-identical as well.

Evidence, 2026-12-06 (`1ea6623`, 61-token English prompt; Xe `SEQ=512`, board
`SEQ=256 KV=q16`):
- Xe, LFM2.5 QAD q4: prefill 1.171 s -> 0.256 s (19.2 -> 4.2 ms/token), ttft
  1459 -> 527 ms, draws 14541 -> 2898, PPL 19.4016 on every arm.  Logits are
  byte-identical at 9/16/23/32/47/64/100/137-word prompts (every batch
  remainder, including a last group of 1) and `--ppl` matches at
  `SEQ=128/192/256/512` (76.2577 / 43.2927 / 29.6840 / 19.4016).
- Pi Zero (ARMv6/VFPv2, load ~3, five warm samples an arm): warm prefill median
  22.44 s -> 9.43 s (0.368 -> 0.155 s/token, 2.4x); H=4 is 11.4-13.0 s; a single
  cold prefill 28.15 -> 17.16 s; draws 12243 -> 2083; logits identical; no new
  V3D/DRM/CMA error in `dmesg`.
- Under `1ea6623` without precompilation, the 2D prefill runs none of the serial
  kernels, so the first decode token after it links them (+280 ms on Xe; the
  board's ttft above already contains that link).  Startup precompilation
  (`PRECOMPILE=1`) resolves that debt.

## Startup precompilation

`PRECOMPILE=1` (default on whenever `PREFILL_2D` is active; explicit `PRECOMPILE=0`
disables it, `PRECOMPILE=1` enables it even under `PREFILL_2D=0`) links and probes
the active 2D prefill, serial decode, and logits program sets before `session ready`,
at session creation, worker `load`, and REPL `/model`.  Commands with no decode phase
(`--gen 0` and `--build-prefix-cache`) skip precompiling the serial decode program set.
`GPU::check_program_runs()` binds an explicit zeroed 1x1 texture on unit 0 before its
probe draw so precompiling residual-add, row-permutation, and conv copy kernels before
any inference draw never samples the probe FBO's sentinel color.

Evidence, 2026-12-06 (`cd0c9bb`, `GPU_LAYER=1 KV=q16 PREFILL_2D=8 --gen 8|16 --greedy`,
`PRECOMPILE=0` vs `PRECOMPILE=1`):
- Xe (`--gen 16`): `shader=0.0ms` and 0 post-ready shader links across all tested
  architectures; precompile adds ~44-99 ms to startup (`--gen 0` links 14 programs in
  46.7 ms on MiniMind3 q8).  MiniMind3 q8 (`26` programs in `93.7 ms` at `--gen 8`):
  `shader=19.5ms -> 0.0ms`, `ttft=100.9ms -> 77.9ms`, `decode_avg=13.25 -> 10.49ms/token`;
  MiniMind3-MoE q4 (`29` programs in `98.9 ms` at `--gen 8`): `shader=28.4ms -> 0.0ms`,
  `ttft=258.2ms -> 182.8ms`, `decode_avg=16.13 -> 14.58ms/token`; LFM2.5 QAD q4 (`35`
  programs in `66.3 ms` at `SEQ=512` `--gen 8`, 1 generated token at `--gen 16`):
  `shader=28.7ms -> 0.0ms`, `ttft=121.7ms -> 103.3ms`, `decode_avg=67.96 -> 32.01ms/token`.
  `LOGITS_OUT cmp -s` is `EXACT` (`PREFILL_2D=0` vs `PREFILL_2D=8` with `PRECOMPILE=0` or `1`),
  `GL_AUDIT=1` shows `self_sampled=0`, `swap_matrix.py --gen 8` passes `9/9`, and
  `regression.sh` (`ALLOW_UNPINNED=1 RWKV=''`) reports `ACCEPT` with `PREFILL_2D=8`
  on dense and `MiniMind3-MoE q8`.
- Pi Zero (ARMv6/VFPv2, `--gen 8 --greedy`): 0 shader links after `session ready`
  (`shader=0.0ms`) on every run, `LOGITS_OUT cmp -s` exact between `PRECOMPILE=0` and `1`,
  and no new V3D/DRM/CMA error in `dmesg`.  MiniMind3 q8: `24` programs in `6404.9 ms`,
  `shader=4086.9ms -> 0.0ms`, `ttft=8304.1ms -> 2362.4ms`, `decode_avg=926.96 -> 173.88ms/token`,
  `startup=16948.1ms -> 14426.1ms`.  MiniMind3-MoE q4: `27` programs in `10901.8 ms`,
  `shader=7603.8ms -> 0.0ms`, `prefill=10.856s -> 4.187s`, `ttft=18624.6ms -> 4274.4ms`,
  `decode_avg=831.69 -> 257.43ms/token`, `startup=25692.8ms -> 34935.0ms`.
  LFM2.5 QAD q4 (`SEQ=256`, 13-token prompt, `gen=1`): `33` programs in `27050.0 ms`,
  `shader=6988.0ms -> 0.0ms`, `decode_avg=8682.88 -> 1810.11ms/token`.

### Default-on promotion (2026-12-06, `52c529a`)

With `PRECOMPILE=1` resolving cold shader link stalls, `PREFILL_2D=8` is default-on:
- Xe (`PREFILL_2D` unset): all `21/21` non-RWKV/non-encdec containers under `models/`
  match `PREFILL_2D=0` `LOGITS_OUT cmp -s` (`EXACT`, with unchunked FFN models
  such as `minimind2-small.q8` and `stories42M.q8` falling back cleanly to serial);
  explicit `PREFILL_BATCH=8`, `ATT_DUMP=4`, and `STAGE_DUMP=1` fall back automatically;
  `swap_matrix.py --gen 8` reports `RESULT: PASS`; `regression.sh` (`ALLOW_UNPINNED=1 RWKV=''`,
  dense + `MiniMind3-MoE q8`) reports `ACCEPT` (`272.5036` / `326.2876`).
- Pi Zero (`PREFILL_2D` unset, `--chat`): `--build-prefix-cache` saves a byte-identical
  `.kv` against `PREFILL_2D=0` (`cmp -s`), skipping serial decode precompile, and warm
  continuations loading the serial-built `.kv` match `PREFILL_2D=0` `LOGITS_OUT cmp -s`
  on both MiniMind3 q8 (`SEQ=768 KV=q16`, `12` cached tokens + `54` suffix tokens,
  `13`/`24` programs precompiled, `shader=0.0ms`, `prefill=3.604s`, `decode_avg=171.44ms/token`)
  and LFM2.5 QAD q4 (`SEQ=256 KV=q16`, `18` cached tokens including conv state + `31`
  suffix tokens, `18`/`33` programs precompiled, `shader=0.0ms`).  MiniMind3-MoE q4
  default-on smoke matches `PREFILL_2D=0` (`27` programs precompiled, `shader=0.0ms`,
  `prefill=4.827s`, `decode_avg=290.90ms/token`) with 0 new V3D/DRM/CMA lines in `dmesg`.

## Retired two-position pair (`PREFILL_PAIR`, removed 2026-12-06)

The earlier two-position FFN pair path (`step_pair()` / P2 layout: one texel
holding position A in `.rg` and position B in `.ba`, sharing weight fetches
across two positions in FFN/w2 while keeping attention and rmsnorm per position)
was **removed on 2026-12-06**:

- On Pi Zero VC4, once `MV_LOOP_STRIP=2` and `MV_LEAN=1` shipped on the serial
  FFN/w2 kernels while the P2 kernels remained `K=1` non-lean with single-row
  fragments (`I16_2` pair row-pairing had to be dropped because VC4 has no MRT),
  P2 measured **slower** than serial across all prompt lengths (e.g., MiniMind3
  q8 warm prefill at `L=64`: 170.3 ms/tok paired vs 159.1 ms/tok serial; and P2
  added ~970 ms of cold shader compile for 6 extra programs).
- Because serial FFN/w2 moved to `MV_LOOP_STRIP=2` + `MV_LEAN=1` while P2 stayed
  non-lean `K=1`, P2 also diverged numerically on q8 (6206/6400 logits differed,
  cosine 0.999892).

A batched prefill path is accepted only when it removes draws or improves QPU
lane utilization while keeping numerics exact:

- `LOGITS_OUT` is **byte-identical** between the batched and serial arms
  on the same prompt (`cmp -l`, not a cosine, not the generated text),
- `--ppl` matches the serial number exactly, and
- the golden string is unchanged.

A cosine of 0.99 is a failure.  A cross-GPU comparison is not an
acceptance at all (`AGENTS.md`, Measurement rules).

On Iris Xe (2026-11-20) `PREFILL_BATCH` is byte-identical to the serial loop at
batch 2/3/4/5/8/16 on the BitCPM t3 and q8 containers and on MiniMind3 q8,
and the SEQ=256 PPL is equal to the digit (35.6726, both arms).  The
acceptance also caught a latent defect in the serial t3 FFN -- the pair
chunk's first call reallocated its two-row target between the two row draws,
dropping the gate row; fixed in `gpu_ffn.cpp` (`ffn_t3_pair_chunk`), which
moved the serial t3 PPL 41.3734 -> 35.6726.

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