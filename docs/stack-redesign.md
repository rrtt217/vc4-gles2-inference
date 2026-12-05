# The inference stack, re-derived from the hardware

A design record from 2026-11-30, written on branch `stack-redesign` before
any of it existed in code. It starts from what the hardware and the unmodified
driver are, not from the engine: the engine source was read afterwards, and
what that reading concluded is in the last section. The milliseconds are
arithmetic on the architecture guide and are marked *estimate*; only the
"today" column was measured on the board.

## The shape it proposes

An inference stack for this GPU is a **weight-streaming decoder scheduled by
jobs**. VC4 spends a token in three places — how many useful multiply-adds each
16-lane instruction performs, how many dependent round trips (jobs) the token
needs, and how many weight bytes it reads — and the design is five decisions
derived from them, each on a path the unmodified Mesa 26.2.2 can reach:

1. **Numbers pass only through the free conversions**: the TMU's u8 to n/255,
   RGBA4444's n/15, the unpack and pack modifiers on an operand, bit operations.
2. **Kernels are straight-line code**: the inner loop is unrolled, a fetched
   weight's unpack rides on the multiply that consumes it, and no loop does
   any decoding.
3. **Jobs are the currency**: five jobs per layer; normalization, rope and the
   activation function are never a pass of their own.
4. **The container is a mirror of video memory**: texture blocks are laid out
   at pack time, and loading is a memcpy plus a dmabuf import.
5. **The gate runs at start-up**: the stock driver drops a draw silently and
   aborts on an unsupported operation at draw time, so every kernel is checked
   on the board before it is trusted.

## Where it was derived from

- The hardware as this tree describes it: [vc4-glsl-costs.md](vc4-glsl-costs.md),
  [benchmarks.md](benchmarks.md), [vc4-1536-repro.md](vc4-1536-repro.md) and
  the probe table in `engine/probes/README.md`.
- The counters as they were read, before the pages were compressed: commits
  `8a154a4`, `cc50f1d`, `596c239` and `3139f05` carry the per-pass
  `gpu`/`exec`/`quads` values and the four-arm draw cost.
- Broadcom's *VideoCore IV 3D Architecture Reference Guide*, chapters 3 to 7
  (QPU, TMU, tile buffer, FEP, VPM).
- Mesa 26.2.2, the version the board runs: `src/gallium/drivers/vc4`, read for
  what the unmodified driver emits. Raspbian's packaging adds one vc4 patch, a
  clear-save fix unrelated to rendering. File and line references below are
  into that source tree.

## Hardware facts and the axioms they impose

| Hardware fact | Source | Axiom |
|---|---|---|
| One instruction is an add slot plus a multiply slot, 16 lanes, 4 clocks; 12 QPUs give about 0.9 G instructions/s | guide, chapter 3 | cost is counted in instructions per 16 weights; the FMA chain is the only free load |
| An operand may carry an unpack (u8 to n/255 or to integer, i16 sign-extended) and a write may carry a pack (float to u8, saturating and rounded), neither costing an instruction; one instruction carries at most one unpack | guide, chapter 3; `vc4_qpu_emit.c:308-317`; `vc4_opt_copy_propagation.c:101-138` | floor, fract, sign and the ternary decode cost 5 to 6 instructions each and are banned from the per-weight path |
| The TMU does random 32-bit reads with about 100 cycles of latency and four (s, t) requests in flight per QPU, halved for a threaded shader | guide, chapter 4 | about 25 independent instructions between two fetches; one fetch per four weights |
| The compiler inserts a thread switch after every texture fetch of a threaded shader | `vc4_program.c:80-94` | latency is hidden by the other thread's stretch of code |
| A fragment writes one 32-bit colour per draw; the writable formats are RGBA8888 and RGB565 | guide, chapter 5; `vc4_formats.c:73-107` | four output bytes are the ceiling: four u8, two q16 or one raw f32 |
| A job is one bin and render pass, and a job that reads a texture an unsubmitted job has written forces that job to be submitted first; the isolated probe prices the round trip at 0.42 to 0.65 ms, but removing 18% of a token's round trips bought only 3 to 5%, because a fused kernel recomputes the producer's arithmetic in the consumer | [benchmarks.md](benchmarks.md); `vc4_job.c:196-257`; `vc4_job.c:262-273` | the round trip's price is mostly the CPU re-emitting the new job's state (`vc4->dirty = ~0`), which fusion does not remove |
| A loop the compiler does not unroll runs under the execution mask, every store in it costs one more SF, and it loses conditional index updates | `vc4_program.c:238-251`; [vc4-glsl-costs.md](vc4-glsl-costs.md) | inner loops are literal-bound and at most 32 iterations; longer ones are strip-mined by hand |
| 32+32 vector registers, halved for two threads, no spilling; a variant that fails to allocate drops the draw silently, and an unsupported operation aborts at draw time | `vc4_program.c:1291-1294`; `vc4_draw.c:361-364` | a start-up self-test of every kernel is part of the stack |
| Limits: 2048 by 2048 textures, 8 varyings, 16 samplers; a job referencing more than 128 MB of buffers is flushed; more than 5 jobs in flight throttles the CPU | `vc4_screen.c:146-199`; `vc4_draw.c:521-526`; `vc4_job.c:533-540` | tiling and each job's working set are fixed in the container |
| fp16, the 8-bit vector instructions and multiple render targets are unreachable on the stock driver | `vc4_qir.h:739-745` (the fp16 unpack has no caller); `vc4_nir_lower_blend.c:222-244`; [benchmarks.md](benchmarks.md) | these routes are not in the design |

## The four buckets

The 150-170 ms target was an instruction/job/bytes estimate.  The measured
token is 184.9 ms/step on the Pi, and it is now kept as four **disjoint**
buckets, not three budgets:

| Bucket | ms/step | How it is measured |
|---|---:|---|
| exec | 109.1 | `PERFCNT=1` + `LAYER_PROFILE=1`; `PROF ... exec=` (sum of the family marks; `executing-valid-instr` cycles converted at the PERFCNT clock) |
| idle | 15.5 | same run, the `idle=` field (`idle-clk-cycles`) |
| stall | 37.4 | `frag - exec - idle`; `frag` is `clk-cycles-fragment-shading`.  `frag-exec` alone is 52.9 and already contains idle, so it must not be added to the idle row |
| other | 23.7 | `wall - frag` from `CLOSURE`/`PROFILE_CPU=1`: CPU submit, setup and readback; the per-draw job tax is about 16 of this, 0.10-0.13 ms x 135 draws |

The four sum to 185.7 against the 184.9 wall; the 0.8 is rounding across the
sixteen family marks (within 0.5%).  The old "QPU issue / job turnaround /
weight bytes" table was not additive: it counted the same time in two rows and
its 150-170 total was never measured.  The additive split is the budget.

## What moves each bucket

| Lever | Bucket | Measured | Ceiling / why it stops |
|---|---|---|---|
| strip K=2 (default 2026-12-01) | stall | 41.1 -> 37.4, **-9.1%**; wall 190.4 -> 184.9 | K=4 is worse (registers/icache); strip has no further column factor to give |
| attention key | other (CPU attn setup) | **-72%** of the attention setup | only the CPU part; does not touch exec, idle or the TMU stall |
| FFN format | stall (the FFN share is **21 ms**) | q4 FFN fe 20.8 -> 11.5 (-44.8%) but matvec fe 10.2 -> 31.0 and PPL 277 -> 326.8; q8 fold only 19% and not robust | the q8 pair_swiglu body is single-threaded and the q8 RGBA fetch floor is already 4 weights + 2 activations; a format is a quality decision, not free |
| job tax | other | 0.10-0.13 ms/draw at 135 draws, about 16 ms | removing all 135 draws would remove ~16 ms; fusion cannot remove it because the CPU still re-emits state per job |
| batching | none of these for batch=1 | -- | it reuses each weight's MAC across sequences; it does not lower the per-token exec/idle/stall/other split |

The gate blind spot is a correctness item, not a bucket: adding K=2/K=4
digests buys no milliseconds.

## The new target interval

With only the remaining movable items -- the gate fix, the residual CPU work
after the attention key, and no format change -- the floor is **180-183 ms/step**:

- other is 23.7; the job tax is about 16 and is a floor without fewer draws;
  the non-job CPU is about 7.7, of which a few milliseconds are realistically
  removable after the -72% attention setup already measured.
- exec 109.1 and idle 15.5 do not move without a kernel body, and stall 37.4
  retains the 21 ms FFN share.

The 130-150 ms region cannot be reached by CPU cleanup: it needs 35-55 ms out
of exec/stall.  That requires either a **format/body change across the matvecs**
(the q4 experiment shows the FFN half is reachable, but its matvec +20.9 ms and
PPL +18% make q4-as-is a net loss) or **batching / more positions per weight
fetch**, which amortizes exec and the weight stream across sequences rather
than shrinking any of these four single-token buckets.  Until one of those
lands, the honest target is 180-183, not 150-170.

## The stack

    container        a mirror of video memory (texture blocks laid out as T, LT or linear)
                     + the job plan + self-test vectors
    plan and submit  model graph -> job graph (nodes are jobs, edges are texture
                     dependencies); submitted by dependency, read back only to sample
    kernel library   fetch plan x accumulators x codec table -> generated GLSL; every
                     kernel carries an instruction budget
    numerics         u8 / u4 / i16 / raw f32, each with its price on the hardware
    gate and metres  the start-up self-test; PERFCNT exec cycles against the budget

### Numerics

| Format | Stored as | Hardware path | Read cost | Write cost |
|---|---|---|---|---|
| u8 | RGBA8888 | TMU fetch gives n/255, `vc4_program.c:569-573` | 0 | 1 instruction (a multiply with pack, saturating and rounded, `vc4_program.c:822-878`) |
| u4 | RGBA4444 | TMU fetch gives n/15, `vc4_formats.c:94` | 0 | not writable; a sampler format only |
| i16 | two half-words of RGBA8888 | `bitfieldExtract` sign-extends, `vc4_program.c:880-895` | 0 (integer domain) plus 1 ITOF | bytes assembled by hand |
| raw f32 | a UBO | TMU direct 32-bit read, no format conversion, `vc4_program.c:119-142` | 0 | split into four bytes, 4 instructions |
| q16 | two bytes | byte arithmetic | about 5 | -- |

The rules this table fixes:

- **Weights are u4 by default**: the same instructions as u8 for half the
  bytes; sensitive matrices take u8.
- **Matvec inputs are u8 and their scales are folded into the weights at pack
  time**, per channel. Nothing is decoded at run time and no integer is
  reconstructed.
- **Small vectors that need precision** (q, k, v, the rope table, the
  normalization coefficient) are raw f32 read through a UBO: cheaper than q16
  and lossless.
- **The residual stream keeps a wide copy.** The narrow copy that the next
  matvec reads comes from one of three ways, none of which adds a job: another
  group of fragments in the same job recomputes the projection (about 30% more
  QPU time), the consumer decodes per value (about 2 instructions per value),
  or, for a per-token dynamic scale, one more job. Calibration picks.

### Kernels

The rules, each aimed at a specific behaviour of the compiler:

1. The inner loop has a literal bound of at most 32 iterations so that NIR
   unrolls it (`vc4_program.c:2153`); longer loops are strip-mined by hand.
2. Write as few loop-carried variables as possible inside a loop.
3. One instruction carries one unpack: activations are materialized into
   registers first, and a weight's unpack rides on the multiply.
4. Samplers are REPEAT with NEAREST, and coordinates go through `texture()`.
   CLAMP adds a saturate, and a fetch with an explicit LOD adds a B write and a
   uniform (`vc4_program.c:474-510`).
5. No floor, fract, sign, sin, pow, mod or 32-bit integer multiply; `1/x` is
   4 instructions.
6. The generator inlines everything and never passes a sampler to a function
   (the known failure in [vc4-glsl-costs.md](vc4-glsl-costs.md)).
7. No draw is wider than 1024 fragments ([vc4-1536-repro.md](vc4-1536-repro.md)).

The instruction budget of a linear layer with four rows a fragment and u8
weights against u8 activations, per 16 weights:

| Step | Instructions |
|---|---:|
| 4 weight fetches, each writing T and S | 8 |
| 4 row-coordinate steps | 4 |
| 1 activation fetch | 3 |
| 4 activations materialized | 4 |
| 16 FMAs, the weight's unpack on the multiply | 16 |
| Total (the floor is 1.25 per weight) | about 35, about 2.2 per weight (*estimate, to be checked against a `VC4_DEBUG=qpu` listing*) |

Attention is one program: a lane is a (head, slice) pair, scores and the
softmax never reach memory, and appending K and V is another draw in the same
job. The slice count trades redundant score computation for parallelism and is
left to the cost model. Its register pressure makes the driver fall back to
one thread silently, so it must pass the self-test.

### Jobs

RMSNorm is a linear scale, `W.(s.x) = s.(W.x)`, so a matvec may skip the
normalization and leave the coefficient to its consumer.

| Job | Contents | Note |
|---|---|---|
| J1 | the sum of squares (one small draw) and the qkv matvec | layer 0 reads the embedding table directly |
| J2 | the attention program and the K/V append | the coefficient and rope are applied here |
| J3 | the o projection and the residual | also produces the narrow copy of the residual |
| J4 | gate and up, fused | the activation function stays in registers |
| J5 | down and the residual | as J3 |

Five jobs per layer, 41 per MiniMind3 token, plus the logits and one read-back
to sample.

- Draws on the same FBO belong to one job, so the intermediates live in one
  workspace atlas. The draws of one job are kept together: the kernel renders
  every tile in the job's bounding box.
- The submitter flushes by dependency, keeps 1 to 5 jobs in flight, and reads
  back only to sample.
- The position count is a parameter of the plan: prefill and speculative
  decoding reuse the plan, and the job count does not grow with the tokens.

### Container and loading

- Matrices are stored in a layout the TMU reads as is: linear RGBA8888
  (RGBA32R) or T-format, both importable unmodified
  (`vc4_resource.c:703-761`, which also holds the stride and 4K alignment
  rules). A T-format import takes one buffer object per texture; a linear
  import may carry an offset.
- Loading is mmap, memcpy into the buffer object and an EGL import, with no
  CPU re-tiling. The ARM-side ceiling is *unmeasured*.
- The container also records the job plan and the format chosen per tensor.

### The gate

Every kernel passes four steps on the board before it is trusted:

1. a `VC4_DEBUG=qpu` listing, its instruction count against the budget; the
   switch is part of the stock driver (`vc4_screen.c:47-75`);
2. a landing check into a pre-filled target, against the silent dropped draw;
3. a numeric check against a reference vector;
4. the golden strings and the perplexity.

## What the stock driver can reach

| Design element | Evidence that it needs no patch |
|---|---|
| u8 with no decode | `unpackUnorm4x8` is implemented, `vc4_program.c:1084-1098`, and an unpack is folded into its consumer |
| u4 weights | B4G4R4A4 is a sampler format |
| saturating rounded output | `packUnorm4x8` folds into the multiply |
| raw f32 for small tensors | a UBO read is a direct TMU lookup; only binding 1 takes that path |
| merging draws into a job | draws on one FBO share a job; only a texture dependency flushes |
| the instruction audit | `VC4_DEBUG=qpu`, `qir` and `shaderdb` are stock |
| the container as a mirror of video memory | dmabuf import by modifier; `engine/probes/egl_image_probe.cpp` has already walked the path on the board |
| fp16 | unreachable; dropped |
| more than four output bytes | unreachable; dropped |

## Calibrate first

1. **Done.** The lane cost per fragment: `probes/lanefill_probe`, 33% of the
   instruction cycles in a one-row target, 1.35x for an interleaved two-row one.
2. **Done.** The streaming rate for weights: `probes/wband_probe`, 0.48 to
   1.79 GB/s by fetches in flight, footprint-independent.
3. **Done.** The geometry on the engine's own text: `probes/row2_real_probe`,
   1.31x at the qkv shape with the pairs identical.
4. **Done.** The activation codec: `probes/u8act_probe`, 1.39x for the
   folded-scale u8 stream, and I8_4 is *slower* than q16 (0.92x).
5. **Done.** Rows a fragment and the output packing: `probes/rows4_probe`,
   1.10x for four rows with a u8 output, 1.33x once the -128 leaves the loop.
6. **Done.** The loop shape: `probes/strip_probe`, 1.47x at K=4.
7. **Done, and negative.** The per-position attention passes:
   `probes/attpass_probe`, 0.17 ms a layer in total.
8. Still open: the job turnaround floor under the new plan, the sampling speed
   of linear RGBA32R against LT or T, and the ARMv6 submission cost per job.

The risks:

- The source shape does not guarantee the compiled result, so the budget audit
  and the landing check must be part of the process.
- The quality of u8 activations on small models. Outlier channels in the
  residual need per-channel scales, and only perplexity and the evaluations
  can answer; the retreat is q16 per tensor, at a listed price.
- If the bandwidth is about 1 GB/s, 59 MB of q8 weights set a floor of tens of
  milliseconds per token, and the main lever is bit width, not instructions.

## Routes that are not in the design

fp16, the 8-bit vector instructions, blending as an accumulator, VPM and
V3DLib, lookup tables in textures, ternary weights. The first four are
unreachable on the stock driver; the last two were measured as a loss in
[benchmarks.md](benchmarks.md) and [future-optimization.md](future-optimization.md).

## Source review: a rebuild is worth it, a rewrite is not

Read after the design was written, on 2026-11-30: the shader text
(`engine/src/shaders/shaders_q8.cpp`, `engine/src/core/xformat.cpp`), the layer loop
(`engine/src/core/session.cpp`), the attention block (`engine/src/gpu/gpu_attn.cpp`),
the draw and upload paths (`engine/src/gpu/gpu_matvec.cpp`,
`engine/src/gpu/gpu_state.cpp`, `engine/src/gpu/gpu_upload.cpp`) and the seams
(`engine/src/core/weight_format.h`, `engine/src/core/xformat.h`). A second, independent
read of the pass structure and the seams was done by a separate agent; its
draw count and its notes on the seam are folded in, and every number below
was checked against the source.

### Where the time goes, in the source

- **The hot loops are issue-bound on decoding and addressing, not on the
  multiply-adds.** The paired q8 kernel (`shaders_q8.cpp:199-206`) spends,
  per 8 weights, about 80 scalar operations: three fetches and their
  coordinate arithmetic (about 21), four q16 decodes through `x_q16raw_at`
  (`xformat.cpp:193`, about 24), two `c*255.0-128.0` (16) and the 8 MACs
  (16). The MACs are a fifth of the stream. The counters agree: the fused gate
  executes 9.6 instructions per weight per lane (`exec` of 4.21 ms is 3.79M
  instructions for 128 fragment groups of 3072 weights), against a floor of
  1.25.
- **Every viewport is one pixel tall** (`glViewport(x0, 0, w, 1)` at
  `gpu_matvec.cpp:76` and `gpu_matvec.cpp:289`; the targets are
  `make_target(w, 1)`). Measured since (2026-11-30): the executed instruction
  cycles are 33% higher than a two-row target's for the same arithmetic, and an
  interleaved two-row target is 1.35x faster at the qkv shape. The fix is not
  "make the target two rows tall" -- the strided layout loses to TMU stalls --
  it is the interleaved row index, which keeps a quad on four adjacent matrix
  rows.
- **The default activation codec is the expensive one.** `act_fmt_` and
  `ffn_fmt_` default to I16_2 and the residual to I16_1
  (`gpu_state.cpp:67-69`), which is why a decode sits in every loop.
- **A layer is 16 dependent draws**: two for each rmsnorm
  (`gpu_row.cpp:312-375`: the split, then the normalise), seven in the
  attention block (qkv, the rope write, the qk-norm factor, the rotated q, the
  scores, the stats, v: `gpu_attn.cpp:342-422` and `gpu_attn.cpp:465-559`),
  the o projection, and a gate and a down projection for each of the two FFN
  halves. Sixteen times eight, plus the final norm and five logits tiles, is
  the 135 of [benchmarks.md](benchmarks.md). Each draw is a job. Nothing waits
  inside a layer: `layer_finish` skips its three layer-local kinds once
  `layer_fast_finish_` is set (`gpu_ffn.cpp:402-410`), the FFN producer
  flushes, and a token has three forced syncs (the embedding upload, the
  logits and one read-back), so the turnaround is the GPU's, not the CPU's.
- **About 40 environment-switch reads per layer sit in the hot path**
  (`getenv` through the loop at `session.cpp:1746-1845` and the attention
  block), each a linear scan of the registry. That is CPU time, small next to
  a token, and it belongs to whatever submission path survives.

### What the tree already has

- The seam a new kernel family needs: the capability table in
  `engine/src/core/weight_format.h` with the adapter's exhaustive switches, the
  XFormat contract in `engine/src/core/xformat.h`, and the program cache in
  `engine/src/gpu/gpu_select.cpp`.
- The dmabuf import of the design's container, already in the tree for the q4
  textures (`engine/src/gpu/gpu_dmabuf.cpp`).
- Everything a rewrite would put at risk and that the gain does not need:
  the container toolchain (about 8000 lines in `engine/tools`), the server
  (about 3300 lines), the evaluations, the gate, and the model families that
  are not dense decoders: RWKV-7, the conv hybrid, the encoder-decoder, the
  ternary and the gated blocks. Each family has its own layer loop
  (`forward`, `forward_gpu_hidden`, `forward_rwkv`, `encdec_step` in
  `engine/src/core/session.cpp`) and shares only the codecs and the draw layer.
- The seam's limits, so that nothing is promised it cannot keep: it is keyed by
  weight format (`wf_can`, `wf_accepts`), there is no model-level field that
  selects a backend, and the family choices live in `session.cpp` (`pair_ok`,
  `group_ok`, the chunked FFN branch). A new encoding is a new `WeightType`
  row, its uploader and its shaders.
- A gate that survives a kernel swap: steps 1 to 4 of
  `engine/scripts/regression.sh` compare end to end and stay valid; the
  shader digests fail by definition and are re-baselined; the compiled tests
  do not cover GPU kernels, so a new family has to bring its own check.

### The verdict

A rewrite of the stack is not worth it. Nothing in the source says the
container, the packer, the loader, the CLI or the server is where the time
goes, and each of them carries an acceptance history that a rewrite would
have to earn again.

A bounded rebuild is worth it. The five probes (2026-11-30, all on the board,
all in [benchmarks.md](benchmarks.md)) price every lever the design rests on,
and they reorder the work by value against risk:

| lever | measured | ripples into |
|---|---:|---|
| strip-mine the column loop, K=4 | **1.47x** | nothing: the shader text only |
| u8 activations, scale folded into the weights | **1.39x** | the packer and a container key |
| four rows a fragment, u8 output, -128 folded | **1.33x** | the output layout, every consumer |
| interleaved two-row target | **1.31x** | every consumer's coordinate mapping |
| fusing the per-position attention draws | no gain to find | the layer loop |

So the order is by `value / ripple`, not by the size of the idea:

1. **Strip-mine first.** It is the largest measured win and it changes no
   layout, no container and no consumer. The first artifact is the kernel
   generator with `K` as a parameter, whose `K=1` output must be
   **byte-identical** to the shipped text -- that golden is what proves the
   generator before any new axis is trusted -- and `K=4` behind a switch for
   the A/B.
2. **The u8 activation stream.** An independent track (the packer gains a
   calibration and the container a key), and the second codec the generator
   emits. It does not wait on the geometry.
3. **Geometry and output packing together.** The interleaved target and the
   four-rows-a-texel output change the same consumers; doing them in one pass
   is one migration of the coordinate mapping, not two.
4. **The dense layer down to five jobs**, after the kernels stop moving: the
   turnaround is 65 to 75 ms today and what is left of it depends on the draw
   count the new kernels need.
5. **Attention fusion last.** The three per-position passes are 0.17 ms a
   layer; the ceiling on fusing them is two round trips, which is why the
   probe exists.

| | Today (measured) | After remaining movable work | Why |
|---|---|---|---|
| exec | 109.1 ms | 109.1 ms | strip is done; only a new body/format moves useful issue |
| idle | 15.5 ms | 15.5 ms | no lever in the current kernels |
| stall | 37.4 ms (FFN 21) | 34-37 ms | strip already took 9.1%; q4 is not free (matvec +20.9, PPL +18%), q8 fold ~19% |
| other | 23.7 ms (job tax ~16) | 20-23 ms | job tax is a draw-count floor; attention key already took -72% of its setup |
| A token | 184.9 ms | **180-183 ms** | the four buckets above; 130-150 needs a format/body change or batching, not CPU cleanup |
