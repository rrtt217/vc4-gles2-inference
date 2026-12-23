# Engine internals and VC4 notes

This document collects the VC4 quirks, the FFN split policy, the GPU
attention/KV path, persistent GPU layers, and the Top-K candidate path.

## VC4 findings (current)

The earlier failures were not one bug.  Three separate things mattered.

### 1. `gl_FragCoord` is integer on VC4

`engine/probes/vc4_probe.cpp` shows:

| renderer | first pixel |
|---|---|
| Iris Xe | `(0.5, 0.5)` |
| VC4 V3D 2.1 | `(0, 0)` |

VC4 returns integer window coordinates even without
`pixel_center_integer`.  Sampling code must use an explicit pixel center:

```glsl
float x = float(int(gl_FragCoord.x));
vec2 uv = vec2((x + 0.5) / width, 0.5);
```

The engine uses this form in all FBO-sampling shaders.

### 1b. Fragment shaders declare `highp` for `int` and `sampler2D`

Per GLSL ES 1.00 / 3.00 defaults, qualifying only `highp float` leaves
fragment `int` at `mediump` and `sampler2D` at `lowp`. Drivers that honor
precision lowering (including Mesa `llvmpipe`) lower unqualified `int`
arithmetic and `texture2D()` fetches to 16-bit floating point: integer row or
column coordinates (`int(gl_FragCoord.x)`) alias once `>= 1024`, and `RGBA8`
texels fetched through a `lowp sampler2D` are quantized before bit-cast or
`q16` unpack (`65280.0 * b`).

Every fragment shader preamble emits `precision highp float;`,
`precision highp int;`, and `precision highp sampler2D;` after any `#extension`
directive via `frag_prec()` and `head()` in `engine/src/shaders/`, with
defensive injection in `es3ify()` in
[`gpu_prog.cpp`](../engine/src/gpu/gpu_prog.cpp).

### 2. A single 1536-column matvec draw is unreliable

> **Reproduced on the board, 2026-11-08.**  Lifting the draw cap
> (`QKV_PAIR=0 MATVEC_STRIP=1536`, i.e. the unpaired qkv drawn in one 1536-wide
> pass) prints *different* garbage every run - `..nnnnnnnn...`,
> `听今天今天...`, `佳译译译...`, `儿火火火...` - and `--ppl` goes
> **271.2855 -> 71669.1013**.
>
> **What is actually happening.**  `DRAW_CLEAR=1` (fill the target with
> 0x33/0x66/0x99/0xff before the draw, see `docs/test-hooks.md`) plus
> `QKV_DUMP=1` shows the target still holding the clear pattern after the draw:
> the draw was not executed, it did not merely read stale input.  With
> serial prefill (`PREFILL_2D=0`; the 2026-11-08 run used the retired
> `PREFILL_PAIR=0`) and one 1536 draw per layer, every layer's qkv comes back
> with **layer 0's** hash - the first full-width draw into the target lands and
> every later one is dropped.  Narrower draws (1535+1, 1024+512, 768+768) always
> land, so the whole target gets written.
>
> Not sync: `LAYER_SAFE_FINISH=1` (a real `glFinish` after the producing pass)
> changes nothing, and neither does drawing the qkv twice (`ATTN_DUP=qkv`).
> The command list does contain the 1536-wide clip window, so the call reaches
> the driver.
>
> The 2026-11-04 width sweep does **not** contradict this: `draw_probe` draws the
> wide matvec repeatedly into one target and compares after `glReadPixels`, and
> reports 1536 as byte-identical - its first draw lands, and it only needs one.
> The 2048 case is a different failure (5030/8192 bytes wrong in readback).
>
> **Where it sits in the driver.**  `vc4_draw_vbo()` (`vc4_draw.c`) has exactly
> two silent drops: an empty clip window (`vc4->clip_window_empty`, cached until
> `VC4_DIRTY_CLIP_WINDOW` is set again) and a failed shader variant
> (`vc4_update_compiled_shaders()`, whose warning is `debug_warn_once` - compiled
> out unless Mesa is built with `MESA_DEBUG`).  Two experiments narrow it:
>
> - forcing a clip-window recompute by drawing with a viewport one pixel wider
>   (the clip clamps back to the framebuffer, output identical) changes nothing -
>   so a stale empty clip window is not the whole story;
> - a failed variant would stay failed, and later full-width draws do land, so
>   the shader path does not fit either.
>
> What is left is below `vc4_draw_vbo`: the BCL the driver emits does contain the
> 1536-wide clip packet (`VC4_DEBUG=cl`), and the kernel builds the per-tile list
> from it.  Pinning that needs a Mesa built with `MESA_DEBUG` (so the drop warns)
> or a patched driver that counts the two early returns; neither is in this
> repository.
>
> The 2026-11-04 width sweep does **not** contradict any of this: `draw_probe`
> draws the wide matvec repeatedly into one target and compares after
> `glReadPixels`, and reports 1536 as byte-identical - its first draw lands, and
> it only needs one.  The 2048 case is a different failure (5030/8192 bytes wrong
> in readback).
>
> Both split points now use one rule: `draw()` and `matvec_add()` each cap a
> single draw at 1024 fragments, which is what keeps the qkv at 1024+512 and
> every other matvec narrower than its own target.  (The old 1536-only special
> case in `matvec_add()` was removed in `625c591`: it split 1536 into 768+768 and
> left every other width in one pass, and its loop walked rows instead of
> fragments, issuing a second strip entirely outside the paired target.)

### 3. FBO -> texture sampling needs an explicit finish

On VC4, `glReadPixels` is not enough after rendering to an FBO texture, and a
second pass that samples that texture needs a finish before it starts.  The
engine keeps `glFlush(); glFinish();` on VC4:

- after logits are rendered, before the Top-K candidate pass or the greedy
  argmax reduction (`GPU_ARGMAX`);
- after each stage of the argmax reduction, before the next samples it;
- after matvecs, before readback;
- after texture uploads that feed a draw.

Iris does not force these finishes.

### 4. The activation stream is an axis; a matvec's output is not in it

Every texture a matvec reads as `X` is `act_fmt_`, one of five layouts: I16_1
(one q16 a texel), I16_2 (two, the default), I8_4 (four at 1/16), BF16 (two),
F32 (one).  The width is `x_texels(cols, act_fmt_)`; no producer hardcodes one,
and a stream written in one layout and read in another is the "repeated single
token" failure the old packed/unpacked split caused (`scripts/verify_packing.sh`
compares the first sixteen greedy tokens against a reference binary when that
layout moves).

Two matvec-shaped stores are *not* on this axis:

| store | layout | readers |
|---|---|---|
| a projection (`matvec_to` -> the weight kernel's write) | `proj_fmt_` -- `PROJ`: `i24` (default, 1/256, +-32768) or `f32` (exact, the same decode cost) -- except the qkv pair kernel, whose target is its own q16-pair layout (`qkv_fmt`) shared with the rope/score readers | the attention's qkv reads (`dec24q`), `act_swish`, the LFM2 conv block's `mul_act`, the unpacked logits (`top2`, `top2_fast`, `read_logits_full`), `att_cross_kv`, and the host readback (`read_proj`) |
| an add-into-residual (`matvec_add`) | `res_fmt_` (the next section) | the norm, the next add |

So `ACT` decides what a matvec *reads* and what the elementwise passes (norm,
swish, bias, the attention output) *write*; it does not move a projection's
output.  The capability table (`weight_format.h`, `wf_can`) is what refuses a
weight format that cannot read the chosen axis.

### 4b. The residual stream is an axis, and its rail is the format's

`res_fmt_` is one of five: I16_1 (1/256, +-128), I16_2 (two a texel, same
grid), I24_1 (1/256, +-32768), BF16 (two a texel, f32's exponent) and F32.
The step and the rail are the format's contract (`xformat.h`); the switch is
`RES` (`docs/test-hooks.md`).  `I16` clamps a value past +-128 silently; `I24_1`'s
GLSL store has no explicit clamp past +-32768 (bytes past the 24-bit field), so
the packer measures each model's peaks and refuses (dense) or warns (v5) --
`mmcf_pack.py`, and `models/README.md` for the models that trip it (SmolLM2's
residual reaches 26884, supra2's 2300).  `RES=i16` is the default selector, not
a forced narrow override: on a container that declares `res q24` it still
selects `I24_1` (`session.cpp`); `RES=i16_1` selects unpacked narrow q16.

| `RES` value (`XFormat`) | values / texel | step or significand | rail / range | residual add family (`res_pack_`) | needs ESSL 3.00 |
|---|---|---|---|---|---|
| `i16` packed (`I16_2`) | 2 q16 | 1/256 absolute | +-128 | pair (`AddPair`, `res_pack_=1`) | no |
| `i16_1` (`I16_1`) | 1 q16 | 1/256 absolute | +-128 | single-row (`I16Add`/single add) | no |
| `i24` (`I24_1`) | 1 int24 | 1/256 absolute | +-32768 | single-row (`Q8Add`/`Q4Add`/`Q4Add4`/`T3Add`, `res_pack_=0`) | no |
| `bf16` (`BF16`) | 2 bf16 | 8 significand bits (max rel. round <=0.39%) | f32 exponent | pair (`AddPair` + `x_pair2_glsl(BF16)`, `res_pack_=1`) | yes |
| `f32` (`F32`) | 1 float32 | 24 significand bits (lossless vs shader float) | f32 range | single-row (`Q8Add`/`Q4Add`/`Q4Add4`/`T3Add`, `res_pack_=0`) | yes |

The store-precision ordering follows from those numbers rather than from a
"float vs fixed" label.  Within +-32768, `F32`'s ULP (`2^(e-23)` in binade `e`)
is never coarser than `I24_1`'s `2^-8` (`e < 15` iff `|x| < 32768`), and is `2^16`
times finer than `BF16`'s `2^(e-7)`.  Between `I24_1` and `BF16`, `BF16` is finer
below `|x| = 0.5` and `I24_1` is finer above it (the two ULPs both equal `1/256`
on `[0.5, 1)`).  So `I24_1` buys a 256x wider rail while keeping a uniform
`1/256` noise floor (good on large components, poor on small components next to
large ones); `BF16` keeps every channel at ~0.4% relative error regardless of
channel dynamic range and never rails, but at large baselines its absolute ULP
grows with the baseline and can swallow small residual increments.  `PREFILL_2D`
runs `I16_2` and `BF16` through the pair add kernels and `I24_1` and `F32` through
the single-row add kernels (`x_residual_row_glsl`'s `Y1QR(...,ay)` + `YST1Q`),
with `I16_1` residual falling back to serial prefill; `RES_H2` (`res_h2_`) covers
`I16_2` and `I24_1`, not `BF16`/`F32`.

### Which wide residual to use

- If the residual never exceeds `+-128`, stay on default `RES=i16`: widening
  buys no accuracy and `I16_2` pair adds plus `RES_H2` are the fastest path.
- When the residual does exceed `+-128` (and `RMS_STORE` is checked separately:
  if `sum(x^2)` saturates 2048, `RMS_STORE=f32` is required whichever `RES` is
  chosen), **`bf16` is the general wide-residual candidate**: it lifts the rail
  to float32's exponent range like `f32` while keeping 2-per-texel pair adds,
  avoids `q24`'s fixed `1/256` noise floor on small channels next to large
  outliers, and avoids `f32`'s single-row add cost.  Choose **`q24` (`i24`)**
  when residual components are mostly large enough that a `1/256` absolute
  step beats bf16's 8-bit significand, peaks are known with margin below
  `32768` (not merely one calibration peak near the rail), and the packer's
  `--res auto`/`--res q24` declaration or ESSL 1.00 codec compatibility is
  wanted.  Use **`f32` as the lossless reference** to test whether residual
  storage is the error source at all, not as a default speed choice.

Evidence, 2026-12-23 (`0891399`): on Xe `en_prose` slice PPL (`KV=q16`), `i24` vs
`bf16` vs `f32` is 20.9997 / 21.0161 / 20.9794 on MiniMind3 q8 (`i16` 20.9847), and
with `RMS_STORE=f32` 29.4288 / 29.3544 / 29.5675 on SmolLM2 (`i16_1` rails to
780262.4866) but 229.3650 / 159.6728 / 165.8191 on Pocket (`i16_1` 726.3646,
Pocket mean NLL shift vs `f32` +0.3244 nats for `i24` vs -0.0378 for `bf16`); on
Pi Zero (separate short cold slice, `SEQ=256`) SmolLM2 wide formats likewise tie
(22.52-22.68 vs `i16_1` 1.37e6), and clean `VmSwap=0` decode on MiniMind3 is
`bf16` 167.3 vs `f32` 211.6 ms/token with warm 2D prefill cutting `bf16` prefill
11.06 s -> 4.03 s (protocol and tables in
[`docs/benchmarks.md`](benchmarks.md#residual-format-res-ab)).

The LayerNorm's *input* is this stream; its output is the activation.  In the
dense chain every add reads and writes `res`.  In a v5 block the add's *base*
is the activation -- the previous LayerNorm's output -- and only the sum is
written as `res` (`matvec_add_rf`); `docs/test-hooks.md` states that contract
next to the axes, and the v5 entry refuses an activation format that is not
residual-capable (`ACT=i8`).

### 4c. Which GLSL ES builtins actually run

Measured with `engine/probes/packunpack_probe.cpp` on the Pi Zero (Mesa 26.2.2)
and on Iris Xe, ESSL 3.0 and 3.1, **with dynamic operands** — a literal is
folded on the CPU and proves nothing:

| builtin | Pi Zero | Iris Xe |
|---|---|---|
| shifts, `&`, `\|` on `highp uint` | ok | ok |
| `floatBitsToInt`, `intBitsToFloat`, `uintBitsToFloat` | ok | ok |
| `bitfieldExtract` | ok at 310 only, and only for 8/16-bit fields at uniform offsets | ok |
| `packUnorm2x16`, `unpackUnorm2x16` | **aborts the process** | ok |
| `packSnorm2x16`, `unpackSnorm2x16` | **aborts** | ok |
| `packHalf2x16`, `unpackHalf2x16` | **aborts** | ok |
| `roundEven` | **aborts** | ok |
| `floor` | ok | ok |

The abort is the VC4 backend admitting it has no lowering for the NIR op:
`MESA: error: unknown NIR ALU inst: 32 %2 = pack_unorm_2x16`, then `abort()`
from `vc4_program.c`'s `emit_alu()` default case.  Consequences:

- **half precision is not reachable** on VC4 — neither as a texture format
  (`OES_texture_half_float` is absent) nor as `packHalf2x16` (aborts).  A
  wider or floating-point residual would have to be assembled from float
  operations by hand.
- `roundEven` is likewise unavailable, which is worth knowing before rewriting a
  decode that wanted it.

Per-function instruction costs, the latency model and what Mesa lowers away are
in [`docs/vc4-glsl-costs.md`](vc4-glsl-costs.md), read from the same Mesa
version the board runs.

### 4d. Context length is a texture height

The KV cache is one target per layer, `(att_kv_width, seq)`, so `seq` is capped
by the smallest of the driver's texture, renderbuffer and viewport limits - 2048
on VC4, 16384 on Xe - and the engine clamps `SEQ` above it with a message.
`TEX_LIMIT=N` lowers that bound so a larger machine runs the board's geometry.
The score buffer `(seq/2, heads)` would allow 4096, so the KV cache is the binding
constraint, and the rope table and the 8-bit V step plane share its height.
Splitting the cache into segments is host-side for writes but needs per-segment
score targets and a reduce pass for reads (packed fixed point cannot be added by
the blender), and putting the sequence along the width instead gives 8-16k in one
texture at the cost of changing every KV address.  Details, the hardware's 11-bit
field behind the 2048, the measured cost of a longer window and the
alternatives: [`docs/long-context.md`](long-context.md).

### 5. Texture limits: 2048 per side, no half-float, so every weight is decoded

Probed with `engine/probes/texsize_probe.cpp` on this board (Mesa 26.2.2, VC4 V3D 2.1):

| check | result |
|---|---|
| `GL_MAX_TEXTURE_SIZE` | 2048 |
| `glTexImage2D(192 x 2432)` | `GL_INVALID_VALUE` (0x501) |
| `OES_texture_half_float` / `OES_texture_float` | **not exposed** |

Two consequences:

- **Anything taller than 2048 rows must be tiled.** The FFN matrices are chunked
  (`ffn_split_chunked`, `m_.ffn_chunk`) and the logits pass draws per 1536-row
  tile; a single 2432-row weight texture silently fails to upload.  There are
  exactly **two** FFN chunks, so the width ceiling is 2x the GL target width:
  4096 on VC4 (2048) and larger on desktop GLES2 -- LFM2-350M's 4608 hidden runs
  as two 2304-wide chunks on Xe since 2026-11-12 (`split_ffn(max_dim)`).
- **There is no free-precision path.** Weights can only live in RGBA8, so every
  weight is decoded in the fragment shader. An "I16 is much faster" note in this
  repo's older tables does not hold on this driver: the INT16 format is also
  packed as bytes and decoded (`int16_program` spends *more* ops per weight than
  int8). Any further speedup has to come from doing less ALU per weight, not
  from a wider texture format.

A third consequence: `SEQ` is clamped to
`min(GL_MAX_TEXTURE_SIZE, GL_MAX_RENDERBUFFER_SIZE, GL_MAX_VIEWPORT_DIMS)`
before the KV cache and attention targets are allocated.  On VC4 that limit is
2048; on the Iris Xe laptop it is 16384.  The engine prints a warning when it
clamps, instead of dying later with `FBO incomplete`.  A context longer than
the limit would need a tiled KV cache, which is not implemented.

### 5b. Stock Mesa 26.2.2 compiler and job constraints

Read from Mesa 26.2.2 (`src/gallium/drivers/vc4`) and the Broadcom *VideoCore IV
3D Architecture Reference Guide*:

- **16-lane QPU & unpacks**: 12 QPUs give ~0.9 G instructions/s (add + mul slot).
  One instruction carries at most one unpack (`u8` -> `n/255` or integer) and
  one saturating pack (`float` -> `u8`); `floor`, `fract`, `sign`, `roundEven`,
  and ternary bit decode cost 5+ instructions and stay out of hot loops.
- **Store ceiling**: a fragment writes one 32-bit colour (`RGBA8888` / `RGB565`)
  per draw (`GL_MAX_DRAW_BUFFERS == 1`); `gl_FragDepthEXT` adds a 24-bit depth
  channel (`LOGITS_R3=1`).  `fp16`, 8-bit vector ops, MRT, and VPM/V3DLib are
  unreachable or uncompetitive on the stock driver.
- **Unrolling & samplers**: NIR unrolls inner loops only up to literal bound 32;
  longer column loops are strip-mined (`MV_LOOP_STRIP`) or tiled.  Samplers use
  `REPEAT` + `NEAREST` with `texture2D()` (avoiding `CLAMP` saturate and
  explicit-LOD overhead).
- **Jobs & register allocation**: draws sharing an FBO share a job; a texture
  dependency forces submission (`vc4_flush_jobs_writing_resource()`).  A job
  referencing >128 MB of buffers flushes; >5 jobs in flight throttles the CPU.
  32+32 vector registers halve to 16+16 for two-thread shaders with no spilling,
  and a failed variant drops the draw silently (`VC4_DEBUG=qpu`/`qir`/`shaderdb`
  is stock).

## The q16 decode rule

A q16 value is two bytes (`hi`, `lo`); the decode is

```glsl
u = hi * 65280.0 + lo * 255.0;      // 0 .. 65535
if (u >= 32767.5) u -= 65536.0;     // fold the negative rail
```

One body: `x_q16raw_at` in `engine/src/core/xformat.cpp` (with the scaled
instantiations in `x_scaled_glsl`), and every reader is a macro or a call to
it -- the `x_i16` family, the pair and two-position readers, the attention's
decoders, the q4 kernels' `dA`/`dB`.  The threshold is 32767.5 and only
32767.5: the (128,0) pair reconstructs as 32767.99x on VC4, so the older
`>= 32768` spelling read the negative rail as +127.99 there -- a full 256 q16
units.  The copies that still carried it were unified on 2026-11-25
(`fdb2daa`); `engine/gate/check_q16_decode.sh` (gate step 0d) fails on a
decode that drops its fold or uses the old threshold, and
`engine/gate/check_codecs.py` on a re-typed layout.


## FFN policy

- **Fused GPU layer loop (`ExecPlan`, `src/core/exec_plan.cpp`)**: compiled
  once per session in `build_exec_plan()`, selecting Tier 2 fast paths via
  `wf_can()` and format constraints and falling back to Tier 1 general
  primitives + `MatvecAdd` when shapes, formats, or switches disallow Tier 2:
  - **Tier 2** (fused / paired): `merged` (`FFN_MERGE=1`, q8 non-row-scale
    `I16_2` even chunks), `chunked_t3`, `chunked_fused_i8` / `chunked_fused_i4`
    (`FFN_FUSE=1` + `FFN_PAIR=1`, even chunks), `chunked_pair`,
    `bicross_fused` (`BICROSS_FUSE=1`, q8), `split_pair`, `fused_w13_pair`.
  - **Tier 1** (serial + residual add): `chunked_serial`, `bicross_split`,
    `split_serial`, `fused_w13_serial`.
- **No CPU layer loop**: the former `GPU_LAYER=0` path (`Session::forward`),
  `GPU_ATTN`, `CPU_FFN`, `GPU_FFN`, the BiCross CPU oracle and the CPU-path
  `KV8_SIM` probe are retired.  `GPU_LAYER` is a compatibility no-op; setting
  `GPU_LAYER=0` is refused at startup instead of silently selecting a different
  loop.

## GPU attention / KV cache

Attention, RoPE and the KV cache always run on the GPU for transformer models
(RWKV-7 keeps its recurrence in host/GPU state and has no KV cache).

Layout:

- KV cache and the cross plane: one `KvLayout` (`docs/prefix-cache.md`), the
  codec `i24|q8|q16|bf16|f32` (`KV`), its grid (`KV_GRID`: 16384 at 24-bit,
  2048 at q16, 16 at q8), one or four values a texel, and the optional
  per-head V step plane;
- rotated q and scores: q16 pairs at the score grid (`ATT_SCORE_GRID`, 1024),
  two positions a texel; the sum uses `ATT_SUM_GRID` (32) or `ATT_SUM=log2`;
- stats: one texel per head, `(max, sum)` as a q16 pair;
- probabilities: decoded inside `att_v`;
- attention output: the activation axis (`act_fmt_`), read by `wo`.

Initial 15M/42M bring-up correctness on Iris Xe (I16/q8, `--temp 0.001`;
current MiniMind3/model numbers live in [benchmarks.md](benchmarks.md)):

| model | top-1 | logits cosine | MAE |
|---|---|---:|---:|
| 15M | same | 0.99992 | 0.213 |
| 42M | same | 0.99999 | 0.0175 |
| MiniMind | same at prefill | 0.99815 | 0.186 |

## Persistent GPU layer

`Session::forward_gpu_hidden()` is the only transformer layer loop; it compiles its layer sequence once per session into an [`ExecPlan`](engine-layout.md#execution-plan-execplan) and keeps the hidden state on the GPU for every layer:

- attention, RoPE and KV cache stay on GPU;
- Q RoPE is applied inside the score shader, K/V RoPE is written directly to
  the KV cache; the separate `qkv_rope` pass is gone;
- `wo` + residual and `W2` + residual are fused into one matvec pass each;
- RMSNorm and FFN stay on GPU;
- the CPU only uploads the token embedding and reads the final logits.

This removes all per-layer readbacks: 15M/42M go from ~25 readbacks/token to
one final logits readback.  The two residual fusions remove two more passes per
layer.  RMSNorm sum-of-squares uses a 24-bit fixed-point value at scale 4096.

Initial 15M/42M bring-up speedups against the since-retired CPU layer loop
(current MiniMind3/model numbers are in [benchmarks.md](benchmarks.md)):

| machine | case | CPU layer (retired) | fused GPU |
|---|---|---:|---:|
| Iris Xe | 15M / 42M, 32 tokens | ~17.9 / ~24.9 ms | **~7.4 / ~17.6 ms** |
| Iris Xe | 42M, 141-tok prefill / decode | 3.80 s / 31.4 ms | **3.26 s / 21.2 ms** |
| Pi Zero | 15M / 42M, short prompt | 142–143 / ~332–350 ms | **~135–138 / ~306–330 ms** |
| Pi Zero | MiniMind q8, 12 tokens | 15.7 s wall | **12.1 s wall** |

On VC4, the fused path skips `glFinish()` after RMS/MAT/ATT passes and keeps
`glFlush()` after SwiGLU (cutting 15M/42M decode from ~191/435 ms to
~135/306 ms); `LAYER_SAFE_FINISH=1` restores full finishes for debugging.
The path always includes GPU attention, RMSNorm and GPU FFN, and
`--top-k 64 --top-k-candidates` remains composable on top.

### 4d-known. A prompt longer than `SEQ` corrupts the heap

Found 2026-11-11 while comparing with llama.cpp (pre-existing at `d802cb8`):
a `--prompt` that tokenises to more than the container's `SEQ` prints
`[context full]` and then **aborts at exit** with a glibc heap error, i.e.
something wrote past an allocation during the attempt.  A 600-token prompt into
a `SEQ=512` container reproduces it every time; the same run through `--ppl`
(which resets per window) does not.

The guard that prints the message runs before the token that would overflow, so
the write is somewhere after it.  Not fixed; treat `SEQ` as a hard prompt limit
and repack with a larger `--seq`.

The write was **not** in the prefill path.  Re-measured 2026-12-07, `--gen 8
--greedy`, two containers:

| container | prompt | `GPU_LAYER=0` (retired CPU loop) | fused GPU |
|---|---|---|---|
| `stories15M.q8` (`SEQ=256`) | ~630 tok | aborts 5/5, `PREFILL_2D=0` and `8` alike | exits 0 5/5, both |
| `minimind2-small.q8` (`SEQ=512`) | 766 tok | aborts 3/3 | exits 0 3/3 |

The CPU layer loop that exhibited it was retired with `GPU_LAYER=0`, and the
fused path exited 0 on every run above.  The prefill mode did not reach it:
`PREFILL_2D=0` and `PREFILL_2D=8` aborted identically, and the pair prefill
the original attribution named is retired (`PREFILL_PAIR`, 2026-12-06) and was
never on that loop.  glibc reported `double free or corruption (out)` or
segfaults rather than the 2026-11-11 `corrupted size vs. prev_size`.

### 4e. The activation grid is absolute, so small activations need scaling

`I16_2` stores q16: step 1/256, rail +-128.  That is an *absolute* resolution,
and a model whose activations live at 1e-4 -- LFM2.5's conv gate output at the
first position, its attention output at the second layer -- lands on a handful
of levels or on zero.  The upload is the boundary where this bites, because
every matvec reads its activation from a texture.

The former serial layer loop scaled each matvec input by a power of two from
its own maximum; that loop was retired with `GPU_LAYER=0` and the helper is
gone.  The fused path still has no per-tensor scale on its `I16_2` inputs or on
the `I16_2` targets it writes (`conv_mul`'s gate output, `conv3`'s result), so
it loses small activations there -- the open hybrid quality gap in
`docs/lfm2.5-230m.md`.  RWKV's host loops use their own exact power-of-two
input scaling in `Session::rwkv_mv` / `GPU::matvec_rows`.

## Hybrid (conv) block

LFM2 alternates 8 short-convolution layers with 6 attention layers.  A conv
layer is a gated depthwise causal convolution:

```
xb   = x + attn(x)                 (residual already in xb)
b    = W_b * xb        B slice, 1024 rows
c    = W_c * xb        C slice, 1024 rows
g    = W_x * xb        X slice, 1024 rows
gate = b * g                       elementwise
cv   = sum_t K[:, t] * gate[pos - 2 + t]      depthwise, causal, k = 3
y    = c * cv                      elementwise
x    = x + W_out * y
```

`conv_in` is 3072 rows and the draw/target cap is 2048 (§5), so it is sliced
into three 1024-row views (`conv_in_b/c/x`) and drawn three times.  The two
gates, the convolution and the residual add are elementwise full-screen passes.

**State.** The last `k-1 = 2` gated rows are the conv's history.  Each conv
layer owns **three** rotating one-row targets: `conv_cur_` names the slot
holding `x[pos-1]`, the slot one step round holds `x[pos-2]`, and the third
holds `x[pos-3]`, which is dead.  The gate's output *is* `x[pos]`, so it is
written straight into the dead slot; the shift used to be two fullscreen copy
draws per layer per token and now costs nothing.  The three indices are
distinct mod 3, so no draw reads a target another one writes.

The prefix cache (v4) stores the two rows per conv layer in the order
`(0) = x[pos-2]`, `(1) = x[pos-1]`; a reload writes them into slots 2 and 0 and
resets the rotation, so the file format did not change.

**Widths.** `conv3_act` runs two channels per fragment: the two state rows, the
gate and the kernel row are all I16_2 texels holding exactly the pair
`(2q, 2q+1)`, so each texture is fetched once and the store is the q16 pair the
second gate wants (`x_st2q`).  That replaced 1024 fragments with three
single-value fetches each by 512 fragments with four pair fetches.

`mul_act` takes the source layout **per operand**: the first gate multiplies two
24-bit matvec outputs (`I24_1`, two fetches per texel), the second multiplies
`C*xb` (24-bit) by the q16 conv result (one fetch).  The 24-bit side is
`x_i24q`, i.e. real units, and the q16 side is raw/256, so both products are
real and the store is `x_st2`.

**Units.** Everything inside the block is raw q16.  `conv3_act` sums three raw
products and multiplies by 0.00390625 (an exact power-of-two scale, and a
multiply instead of the division the driver lowers to `frcp + fmul`) to stay
raw; `x_st2q` then clamps to the ±32768 rail.  The conv result therefore carries
the same rail as the residual, not the 256x range a 24-bit store would allow.

`probes/conv_probe` covers this block: section A drives the kernel fetch
patterns (1/2/3/5 fetches per fragment, `.rg`/`.ba`, height 3 and 4) and
compares **bytes**, sections B/C run the shipped `conv3_act`/`mul_act` from
`shaders_block.cpp` against a CPU reference that mirrors the shader's float32
expression order.  On both Xe and VC4 every case is exact, including three
fetches from one sampler at 512x3 -- the wrow plane's failure (§ below,
`probes/wrow_probe`) is shape-specific, not a general rule.

Known gap: an **i16** hybrid container on the fused path is wrong (PPL 1.39e7
against 15.97 on the since-retired serial path).  It was already wrong at
`f22bb76`; the q4 containers (the path the board runs) are exact, the cause is
not identified, and the fused path is the only live hybrid path today.

## RWKV-7 (recurrent) block

RWKV-7's layer loop (`Session::forward_rwkv` / `forward_gpu_rwkv`), the only
one that is not a transformer block: no qkv, no KV cache, no softmax, no RoPE.
A layer is

```
xb   = LayerNorm(att_norm)(x)                     mean/var, with a bias vector
xr/xw/xk/xv/xa/xg = lerp6(token_shift, xb)        six per-channel lerps
r = W_r*xr   k = W_k*xk   v = W_v*xv              three dim x dim matvecs
w = exp(-0.606531 * sigmoid(W_w2*tanh(W_w1*xw) + w0))
v += (v_first - v) * sigmoid(W_v2*(W_v1*xv) + v0)   v_first is layer 0's v
a = sigmoid(W_a2*(W_a1*xa) + a0)                   g = the same, gated
kk = l2norm_head(k * k_k)    k += (a - 1) * k * k_a
(y, S) = WKV7(r, w, k, v, -kk, kk*a, S)           per head, per row of S
y = groupnorm_head(y) * ln_w + ln_b    y += v * sum_head(k * r * r_k)
x += W_o * y
xf = LayerNorm(attn_norm_2)(x)    x += W_cm_value * relu(W_cm_key * lerp2(xf))^2
```

**State.** `heads x 64 x 64` f32 a layer, plus two token-shift rows a layer —
`O(1)` in context length, 2.36 MB at 0.1B.  There is no `seq`-sized target at
all: `Session` allocates neither the `seq * kv_dim` KV rows nor the `seq * half`
RoPE table, and `app.cpp` does not clamp `SEQ` for this architecture (a v4
container can run `SEQ=32768`).

**The loop.** The serial form keeps the state in `vector<float>` on the host and
runs every matrix as a GPU matvec, which is the reference path.  The fused form
(`RWKV_GPU=1`; the `rwkv_*` builders live in `shaders_rwkv.cpp`, the loop in
`gpu_rwkv.cpp`) keeps the whole layer on textures and stores the state as
**bit-cast f32 in RGBA8 ping-pong targets**
(`floatBitsToUint` / `uintBitsToFloat`), which is exact and needs an ES3 context;
without one the state stays on the CPU (`RWKV_WKV_CPU=1` forces that).  This is
the one place an integer encoding was measured and rejected: 1/256 fixed-point
state costs +0.1543 nats/token on the g1d checkpoint (NLL 0.2357 -> 0.3900).

**VC4-only shapes**, both gated on `needs_finish()` so Xe is bit-identical:

- `rwkv_draw1` splits at `kDrawCap` (1024 fragments), because a single draw wider
  than that is *silently dropped* on VC4 and the target keeps its clear colour.
  The board's first failure was a 1536-wide chunked channel-mix sqrelu, which is
  exactly that shape.
- The residual add is two steps (`rwkv_mv` -> I24_1, then `rwkv_res_add` -> q16)
  instead of the fused `matvec_add`, because the fused one drops the dot product
  on the I24_1 chain there.

`cm_key` is `3072 x 768` at 0.1B, above VC4's 2048-row draw limit, so
`split_rwkv(max_target_dim())` cuts it the way `split_ffn` cuts a dense FFN —
and it is a single matrix, so the dense chunk code cannot be reused verbatim.

The final LayerNorm peaks at **315.6** on 0.1B (2.5x the q16 rail), so the head's
input is written `x * 2^-k` and every logits tile's scale carries `2^k`
(metadata key 17, the same trick as key 15's `2^-k` hidden store).

This architecture does not use two-position pairing (the WKV recurrence is
strictly sequential per position), and the prefix cache refuses it too: v4 wants
a *state* snapshot, not a KV copy.

`probes/rwkv_probe[_pi]` (sections A-J) is what isolated the VC4 failures above:
each operator is driven against a CPU reference, and section F answers what
`kDrawCap` counts.

Known gap: the board's speed.  Both loops sit at 0.97-1.04 s/token (~127-145
MMAC/s against the dense path's 283); the 1.25 fetch/MAC of the q8 kernels is
the floor, and the draw/sync reductions of 2026-11-17 moved the board by <2%.

## Top-K

`--top-k N --top-k-candidates` sources the k candidates from the candidate
pass instead of the full logits:

- a second GPU pass emits per-16-token top-2 values/indices and an online
  logsumexp;
- the CPU reads only candidates, computes the global denominator, and falls
  back to full logits if the candidate mass is below `top_p`;
- the candidate set is not guaranteed to contain the exact global top-k (one
  tile can contribute more than two of the k), so this is the approximate
  path.  Without `--top-k-candidates` the sampler reads the full logits and
  is exact;
- `TOPK_FAST=1` (with `--top-k-candidates`) is the older approximate
  candidate-renormalized path; it is not the correctness baseline.

After the 1536-column draw fix, the candidate path is correct on VC4 too.  It
is still not a net speed win there, so **full logits remains the default**;
use `--top-k 64 --top-k-candidates` when you want to test the candidate path.
The timings below were measured with the old `TOPK=64` switch, which selected
the same candidate pass.

Pi Zero, 15M q8:

| mode | decode |
|---|---:|
| full logits | ~137–151 ms/token |
| `TOPK=64` (now `--top-k 64 --top-k-candidates`) | ~146–147 ms/token |

Pi Zero, 42M q8:

| mode | decode |
|---|---:|
| full logits | ~346–355 ms/token |
| `TOPK=64` (now `--top-k 64 --top-k-candidates`) | ~350–428 ms/token |

Iris Xe, 15M I16: Top-K can be faster than full logits; measure on the target.

## Kernel generator coverage

`src/shaders/kernel_gen.cpp` owns the shipped tile matvec bodies (`kg_matvec_*`), covering q8, packed-nibble and 4x4 `Q4_FMT=rgba4` q4, `t3` pairs, BiCross `mulgate`, context-row `AddXRow`, and `FFN_MERGE` families.

Two mechanical gates guard every builder change:

- **`test_kernel_gen`**: compares generator output byte-for-byte against pinned reference matrices and SHA-256 digests (`make -C engine test`).
- **`gate/shader_hashes.sh`**: hashes the 219-program dump across shipped axes (`gate/shader_hashes.txt`).

Key generator and format invariants:

- **`Q4_FMT=rgba4` and `Q4_LEAN=1`**: packed q4 runs through the 4-bit texture view with hoisted running-float coordinates (`292` pinned matrix rows, `31` lean; emitter aborts if binary32 coordinate drift exceeds `0.5` texel). `Q4_FMT=0` selects the packed-nibble families.
- **`Q4_FMT=rgba4` + `FFN_FUSE=0` refusal**: the two-pass q4 gate reads packed-nibble textures (`Q4_FMT=0`), so setting `FFN_FUSE=0` on `fmt4` weights aborts intentionally instead of reading the wrong layout.
- **`MV_LOOP_STRIP` clamping and `icache`**: `MV_LOOP_STRIP=2` stays restricted to small q8 bodies (`1.1–1.9` KB); on q4 4x4 bodies (`> 4` KB), strip unrolling overflows VC4's shared 4 KB instruction cache and costs ~50% token time, so q4 stays at `K=1`. For matrices smaller than one strip (e.g. 32-col RWKV-7 q4), the selector clamps `K` to a divisor of `kg_matvec_steps()`.
- **Context-row `Add` gap**: `Add` (`KFamily::Add`) covers `res == out == I16_1` but not mixed base `I16_2` / store `I16_1`, which refuses under `VB_BATCH=1` + `RES=i16_1`.
- **16-bit vs 24-bit paths**: q8/q4/t3 FFN paths use explicit single-path `ExecPlan` lowering ([engine-layout.md](engine-layout.md#execution-plan-execplan)), keeping numerical parity within reassociation bounds across Tier 1 and Tier 2 paths (2026-12-03, `engine/scripts/regression.sh`: q8 `272.5036`, q4 `326.2876`).

### Remaining hand-written matvec builders

Five live `matvec_*` builders remain outside `kernel_gen`:

- **`shaders_q8.cpp` (1)**: `matvec_q8_pair` (`FFN_MERGE` fallback).
- **`shaders_t3.cpp` (2)**: `matvec_t3`, `matvec_t3_add`.
- **`shaders_q6.cpp` (1)**: `matvec_q6`.
- **`shaders_q4.cpp` (1)**: `matvec_i4_add_4x4` (`kg_q4_add4` already exists in `kernel_gen`; `gpu_select.cpp` still selects the hand-written builder).

## The third lane, carried in the depth buffer

One fragment on VC4 writes 24 bits of `gl_FragDepthEXT` in addition to RGBA8 colour, allowing three output rows per fragment:

- **Ships for logits only (`LOGITS_R3=1`, default off)**: `Q8TripleLogits` (`kernel_gen`) writes rows `3t`, `3t+1` in `.rgba` and `3t+2` in `gl_FragDepthEXT = (clamp(q) + 32768) / 65535`; read-back decodes `round(k / (2^24 - 1) * 65535) - 32768`. Tiles whose row count is not divisible by 3, with per-row scales, or non-`I16_2` activations keep the 2-row family (`logits_r3_tile()`).
- **Load-bearing GL state**: `make_target(w, h, /*depth=*/true)` attaches `DEPTH_COMPONENT24`; the draw path requires `GL_DEPTH_TEST` on, `GL_ALWAYS`, `glDepthMask(GL_TRUE)`, and **never clearing depth** (every fragment writes its texels; clearing costs `0.9–1.0` ms per draw).
- **Closed for `QKV_R3`**: although `x_q8_pair_logits_k1` cuts qkv `exec` time by `-11.1%` (2026-12-04 board counter measurement: `1.7074` to `1.5180` ms), `QKV_R3` adds `+0.89` ms/layer fragment cost across readers (`rope`, `qnorm`, `qrot`, extra sampler branch) plus `+0.90–0.99` ms/draw of QPU idle, five times larger than the kernel saving.
- **Reusable VC4 driver facts**: tiled GL render targets never trigger `vc4_create_sampler_view` shadow copies (unlike raster/linear textures); tile-buffer ZS store adds a linear `9.8–10.1` us/bin idle cost (`13` us/tile) up to 512 bins; fetch-bound shaders follow the same linear idle law (`25.8` us + `2.60` us/tile) as compute-bound ones (`24.1` us + `2.04` us/tile), ruling out warp starvation.

### What the third lane is worth, and which heads can have it

**Eligibility is the first question, and the answer is narrower than the switch
suggests.** A tile needs `I16_2` activations, `cols % 4` and **no per-row
scale plane**; a row count that does not divide by 3 is padded instead of
refused (2026-12-07). A head with a row-scale plane is a `--head-dedup` head
(tied embedding rows carry one scale each) or a container packed with per-row
scales, and both large-vocabulary models the project runs are of that kind:
LFM2.5 and BitCPM emit **zero** `xq8t3` specs under
`KG_TRACE=1 LOGITS_R3=1`. The tell without running anything is
`mmcf_dump.py --tensors`: no `logits_tile.*` tensor means the head is a view
into the embedding and therefore carries a scale per row; a `q8 rows ... per-row
scale plane(s)` line in the summary means the same for a packed one.

**Why the row-scale plane is refused: the mechanism.** The plane packs two rows
a texel (`.rg` = row 2t, `.ba` = row 2t+1), so a fragment covering rows 3t, 3t+1,
3t+2 straddles two texels and the epilogue must ask the WS sampler more than
once. `probes/triple_wrow_probe` drove that geometry at the head's own size and
found the repeated fetch **exact in isolation** (0 of 1024 bad at 1536 rows, a
wrong texel failing 511/1024), so a `wrow` arm was shipped (4758bf3) and then
measured in the kernel it exists for, where it is wrong on VC4. The QPU listing
says why, and it is a submission-level fault, not "a hardware limit":

1. **The arm is the only logits kernel Mesa compiles two-threaded.**
   `VC4_DEBUG=qpu` puts a `sig_thread_switch` in `xq8t3_1536_448_x16_2_wr_lean_k2`
   and in none of the working kernels — `xq8pl_..._wr_lean_k2` (pair + wrow) and
   `xq8t3_1536_512_x16_2_lean_k2` (triple, no plane) are single-threaded. The
   allocator's criterion is measurable: across 26 programs in four listings,
   **every** threaded program has `peak16 == 0` (no live register in r16–r31, so
   it fits one thread's window) and **no** program with `peak16 > 0` is threaded.
   The arm peaks at 26 slots with `peak16 == 0`; the pair sits at 23 with
   `peak16 == 8` and the plain triple at 25 with `peak16 == 9`.
2. **Only the first draw of the pass is correct.** Forward order: tile 0 exact,
   tiles 1–10 wrong. **Reversing the draw order moves the exact tile to whichever
   tile is drawn first** (tile 10 becomes the only correct one), so the fault
   follows the draw, not the tile's data.
3. **Draining between draws removes it.** `glFlush(); glFinish();` after each
   draw takes feng from **12167 wrong rows to 75**. The logits pass is the one
   place that submits 11–42 draws of one program back-to-back into one FBO with
   no drain.
4. **What is submitted is correct.** Reading the GL state back at every draw
   (`GL_TEXTURE_BINDING_2D` on units 0 and 2, `glGetUniformfv` on `ws`) gives
   exactly the texture ids and scale each tile wants. The corruption is inside
   the driver's execution of a two-threaded program across consecutive draws.
5. The corrupted rows are the ones fed by the row-scale fetch whose `load_tmu0`
   is scheduled after the switch (K=2: fetch @309, switch @338, load @341; K=1:
   @234 / @265 / @268). A two-fetch variant isolates it: lane 0, whose load
   precedes the switch, is exact on 6 of 11 tiles; lane 2, whose load follows
   it, is wrong on 8. Reordering the source so the third fetch is issued earlier
   does not help — Mesa still schedules its load after the switch.

So the constraint is real and it is specific: **a two-threaded vc4 program is
only correct for the first draw of a job on this driver, and a per-row scale
plane is what pushes this kernel over the threading threshold.** `wrow_probe`'s
original finding (a repeated fetch from one sampler is undefined once the
texture is tall) is the same fault seen from the other side. The arm was
reverted; a row-scale plane that needs only **one** fetch per fragment would
stay single-threaded and is the route if the lane is ever wanted on these heads.

### Where the fault is in Mesa, and what v3d already does

`vc4_qpu_schedule.c` tracks `last_tmu_write` and **no `last_tmu_read`**, and it
has **no thrsw delay-slot validity guard at all**. Both signals depend on the
same slot:

```c
case QPU_SIG_THREAD_SWITCH:
case QPU_SIG_LAST_THREAD_SWITCH:
        ...
        add_write_dep(state, &state->last_tmu_write, n);

case QPU_SIG_LOAD_TMU0:
case QPU_SIG_LOAD_TMU1:
        add_write_dep(state, &state->last_tmu_write, n);
```

so nothing orders a load against a switch and the scheduler may emit
`mov tmu0_s` → `thrsw` → `load_tmu0` — exactly the sequence measured above.
`v3d`'s `qpu_schedule.c` has both missing pieces: a `last_tmu_read` dependency,
and `qpu_inst_after_thrsw_valid_in_delay_slot()`, which rejects an instruction
that waits on or writes the TMU from a thrsw's delay slots ("*Don't move
instructions that wait on the TMU before the thread switch happens since that
would make the current thread stall before the switch, which is exactly what we
want to avoid with the thrsw instruction*"). vc4 never received them. That is
the fix, and it needs no per-draw synchronisation.

The threading decision is `vc4_program.c`'s `try_threading =
vc4->screen->has_threaded_fs` (a DRM parameter, not a Mesa option).
`vc4_register_allocate.c` restricts a threaded attempt to the register class
whose members have `addr < 16` — which is what `peak16 == 0` measures — and on
failure sets `c->failed`, after which `vc4_get_compiled_shader` retries
single-threaded. **A kernel that needs the upper half of the register file is
therefore safe by construction**, which is why the pair + wrow kernel (peak 23,
`peak16` 8) is fine and the triple + wrow one (peak 26, `peak16` 0) is not.

**No app-level drain reaches the same state.** On feng q8, per-draw
`glFlush()` leaves 51 rows wrong, `glFlush(); glFinish()` 150 (worse — it
changes the pipeline timing and exposes more of the fault), and adding a 1-pixel
`glReadPixels` 24. `VC4_DEBUG=always_flush,always_sync` reaches **0** on feng,
because `always_sync` waits on `vc4_wait_seqno(last_emit_seqno)` in
`vc4_job.c` — the GPU retiring the job — which `glFinish()` does not do on this
stack. On LFM2.5 even that leaves **1278** rows wrong, 75 per affected tile
(25 fragments x 3 lanes) in 18 of 42 tiles: a second, uncharacterised fault,
distinct from the one above.

**The kernel does pay, at the strip the engine ships (`MV_LOOP_STRIP=2`, lean)**
-- the cell the probe never measured, since `three_lane_probe` hardcodes
`strip=1`. Interleaved A/B, one binary, `PERFCNT=1 LOGITS_PERFCNT=1`, greedy,
Pi Zero (2026-12-07):

| head | arm | frag | exec | idle | stall | quads |
|---|---|---:|---:|---:|---:|---:|
| stories42M q8 (21 tiles, dim 512) | off | 28.479 | 23.209 | 0.141 | 5.130 | 16 384 000 |
| | on | **23.858** | **19.667** | 0.678 | 3.513 | 13 772 800 |
| MiniMind3 q8 (5 tiles, dim 768) | off | 8.506 | 6.946 | 0.120 | 1.440 | 4 915 200 |
| | on | **7.108** | **5.876** | 1.007 | 0.225 | 4 144 128 |

`exec` falls to **0.848** and **0.846** of the pair's -- the same ratio at two
different widths, so it is the kernel and not a shape, and it does not spill at
K=2. `stall` falls 31–84% and `idle` rises 0.54–0.89 ms, which is the depth
attachment's per-draw ZS store. **So the mechanism is sound; the reason it does
not reach the token is the read-back.**

**The read-back was the reason it never reached the token, and that is fixed.**
`three_lane_probe readback` prices depth at 2.2x colour per byte (512 px:
`0.1212` against `0.0994` ms), and the plane used to be 768 wide when only 512
columns carried a row, with both planes read whole. Since 2026-12-07 the target
width under r3 is the widest tile actually drawn, the depth read covers the
triple columns only, and a tile whose row count does not divide by 3 is padded
so every tile is triple (its phantom rows fetch the last weight texel under
`GL_CLAMP_TO_EDGE` and are never read). Measured on the board, stories42M: the
read-back's excess over the pair's fell from **+2.88 ms to +0.78 ms** a token
(6.64 -> 4.87 against 4.09 with the lane off), with head `exec` still 19.504
against the pair's 23.209. Narrowing is safe while r3 is on because r3 already
routes both GPU reductions that divide the vocabulary index by
`kLogitsGridPacked` to the full read-back. `LOGITS_R3` stays **off by default**:
the remaining win is under 2% of a token, and it is unavailable on the two
large-vocabulary heads anyway.

## Open unattributed measurements

Two measured idle excesses have no named mechanism yet; neither blocks any shipping decision and both are recorded here rather than left implicit:

1. **`qkv` third-lane idle excess**: `+0.93` ms/layer inside the `qkv` region (`BLOCK_PROFILE=1`) with no neighbour to blame (`QKV_R3` stays off).
2. **Prefill idle excess**: `8.2` vs `4.19` ms/position (`2x` the `24` us + `2` us/tile QPU idle floor, `2.4%` of prefill wall).

## Measured dead ends and scope boundaries

Rejected optimizations measured on Pi Zero (VC4 V3D 2.1); do not reopen
without contradicting counter evidence:

| Rejected idea | Measured outcome |
|---|---|
| `FFN_NOFLUSH=1` (2026-11-03; the switch was removed in `77b0ca7`) | **Slower**: 253–266 vs 234–239 ms/token; `glFlush` lets GPU start while CPU builds next draw |
| Unroll qk-norm 96-fetch scans (2026-11-03) | Noise (fetch-count bound: 230.0 -> 230.7 ms median); reverted |
| Hoist k-norm scalar out of `att_kv_rope` (2026-11-03) | Cannot stay bit-exact: 24-bit store perturbs K by ~1e-5 |
| Fold `qrot` into `qkv` matvec (2026-11-03) | Blocked on qk-norm checkpoints (needs raw q rows, single RGBA8 output) |
| Shrink score viewport to `(pos+2)/2` (2026-11-03) | **+4%** on scores lap despite bit-exactness |
| Removing all FBO finishes / `NF_FFN` / MRT RoPE+KV | Stale FBOs (output wrong), slower on VC4, or long output diverged (`MAE ~0.38`) |
| Pair q4 qkv rows (2026-11-04 .. 06) | Neither bit-exact nor faster |
| Batch prefill at `B=4` (2026-11-05) | Extra passes outweigh shared fetch; what did land is the height-batched `PREFILL_2D` ([`prefill-batching.md`](prefill-batching.md)) |
| `GPU_ARGMAX=1` by default (2026-11-15) | +2 ms/token dense, +8 ms/token hybrid (readback is ~6 ms vs ~14 ms GPU reduce); kept opt-in |
| 4-row matvec widening / MRT / fp16 / V3DLib | Blocked on stock driver or TMU-stall slower (see [benchmarks.md](benchmarks.md) & [vc4-glsl-costs.md](vc4-glsl-costs.md)) |

Non-goals and evaluated scope boundaries on Pi Zero:

- **Context/precision limits**: q8 at `SEQ=2048` on Pi Zero, `i16` as a production Pi path, `q4` as a reliable tool-calling model, and porting Mamba (RWKV-7 covers recurrent models: [`rwkv7.md`](rwkv7.md)).
- **Translation & classification model fit (evaluated 2026-11-02)**: 250k-vocab multilingual NMT/encoders (`mT5`, `NLLB`, `XLM-R`, `mDeBERTa`), 100M+ online encoders (`ModernBERT-base`, `Prompt Guard 2` at 278M actual parameters), and 150 ms real-time 255-option dynamic classification are out of reach on Pi Zero. English-Chinese translation shipped via **OPUS-MT 77M** (MMCF v5); if fixed-label classification is ever added, 3–25M encoders (`UER L2/L4`, `MiniLM-L6`, `bge-small-zh`) or a 4–8M decoder-only `<cls>` head is the feasible envelope.
