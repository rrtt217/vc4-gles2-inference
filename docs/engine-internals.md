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
> `PREFILL_PAIR=0` and one 1536 draw per layer, every layer's qkv comes back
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
`RES` (`docs/test-hooks.md`).  A value past the rail is clamped silently, so
the packer measures each model's peaks and refuses (dense) or warns (v5) --
`mmcf_pack.py`, and `models/README.md` for the models that trip it (SmolLM2's
residual reaches 26884, supra2's 2300).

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

- VC4, split W1/W3 models: **GPU FFN** (W1/W3 -> SwiGLU -> W2, only W2 read back).
- VC4, fused W13 models (15M): **CPU FFN** (the 1536-row W13 matvec is split
  into strips by `draw()`).
- Iris: GPU FFN for split models; fused 15M stays CPU.
- `CPU_FFN=1` forces the CPU FFN path.
- `GPU_FFN=1` forces the GPU FFN path.

Fused W13 GPU SwiGLU was measured on Pi 15M q8: ~139.4 ms/token vs ~138.3
ms/token for CPU FFN, with GPU prefill slightly slower.  It removes the W13
readback but the extra GPU pass/finish cancels the gain, so fused 15M stays CPU
by default.  `GPU_FFN=1` still forces it for experiments.

## GPU attention / KV cache (experimental)

> `GPU_LAYER=0` is **not** CPU-only: attention/FFN move to the CPU, but the
> matvecs and logits still run on the GPU.  The engine has no CPU matvec path,
> so the CPU-attention numbers below are mixed CPU/GPU measurements.


`GPU_ATTN=1` keeps RoPE, the KV cache, attention scores/softmax and the
weighted V sum on the GPU.  Only the attention output is fed to the existing
GPU `wo` matvec; the CPU still handles the residual and FFN.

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

The CPU KV cache is not allocated when `GPU_ATTN=1`, so for 42M the 33 MB CPU
cache is replaced by a 33 MB GPU cache instead of adding both.

Correctness on Iris Xe (I16/q8, `--temp 0.001`):

| model | top-1 | logits cosine | MAE |
|---|---|---:|---:|
| 15M | same | 0.99992 | 0.213 |
| 42M | same | 0.99999 | 0.0175 |
| MiniMind | same at prefill | 0.99815 | 0.186 |

15M/42M match CPU attention for 32-token greedy generations; MiniMind can
diverge after ~20 tokens at `temp=0.001` because of q16/24-bit rounding.

Performance is mixed on Iris Xe:

| case | CPU attention | `GPU_ATTN=1` |
|---|---:|---:|
| 15M, 32 tokens | ~11.8 ms/token | ~15.1 ms/token |
| 42M, 32 tokens | ~22.1 ms/token | ~22.5 ms/token |
| 42M, 141-token prefill | 4.01 s | **3.60 s** |
| 42M, decode after long prefill | 22.5 ms/token | **19.7 ms/token** |

So it only starts to win when the sequence is long enough to amortize the
extra passes; at short sequences the CPU path is still better.

Pi Zero, q8, same comparison:

| case | CPU attention | `GPU_ATTN=1` |
|---|---:|---:|
| 15M, short prompt | 140.8 ms/token | 166.7 ms/token |
| 15M, 71-token prefill | 9.08 s | 11.75 s |
| 42M, short prompt | 350.6 ms/token | 382.3 ms/token |
| 42M, 71-token prefill | 32.14 s | **29.63 s** |
| 42M, decode after 71-token prefill | 414–484 ms/token | **383–421 ms/token** |

The 42M long-context result is the useful one: GPU attention is ~8% faster in
prefill and roughly 10–20% faster in decode in the best runs; the decode number
is noisy.  At short context it is still slower.  The Pi ran the full
GPU-attention path without VC4 errors; CMA free was ~100 MB afterward.

MiniMind q8 with `GPU_ATTN=1` is coherent but can diverge from CPU attention
after roughly 10 tokens at `temp=0.001` because of q16/24-bit rounding.

## Persistent GPU layer (experimental)

`GPU_LAYER=1` keeps the hidden state on the GPU for every layer:

- attention, RoPE and KV cache stay on GPU;
- Q RoPE is applied inside the score shader, K/V RoPE is written directly to
  the KV cache; the separate `qkv_rope` pass is gone;
- `wo` + residual and `W2` + residual are fused into one matvec pass each;
- RMSNorm and FFN stay on GPU;
- the CPU only uploads the token embedding and reads the final logits.

This removes all per-layer readbacks: 15M/42M go from ~25 readbacks/token to
one final logits readback.  The two residual fusions remove two more passes per
layer.  RMSNorm sum-of-squares uses a 24-bit fixed-point value at scale 4096.

Iris Xe results:

| case | CPU layer | `GPU_LAYER=1` |
|---|---:|---:|
| 15M, 32 tokens | ~17.9 ms/token | **~7.4 ms/token** |
| 42M, 32 tokens | ~24.9 ms/token | **~17.6 ms/token** |
| 42M, 141-token prefill | 3.80 s | **3.26 s** |
| 42M, decode after long prefill | 31.4 ms/token | **21.2 ms/token** |

Pi Zero results:

| case | CPU layer | `GPU_LAYER=1` |
|---|---:|---:|
| 15M, short prompt | 142–143 ms/token | **~135–138 ms/token** |
| 42M, short prompt | ~332–350 ms/token | **~306–330 ms/token** |
| MiniMind q8, 12 tokens | 15.7 s wall | **12.1 s wall** |

On VC4 the per-pass FBO finishes were the dominant cost.  `GPU_LAYER` now skips
the finish after RMS/MAT/ATT passes and uses `glFlush` after SwiGLU; this keeps
the same output as the fully-finished path on 15M/42M long runs (128/64 tokens),
while cutting decode from ~191/435 ms to ~135/306 ms.  `LAYER_SAFE_FINISH=1`
restores the fully-finished path for debugging.  Fusing the two residual adds
helped Iris but not VC4 on its own.  On Iris `GPU_LAYER` is a significant win.
Iris I16 15M/42M greedy outputs match CPU for 32 tokens.  On Pi, 15M I16 matches
CPU through 64 tokens; 15M at 128 tokens and 42M q8 at 32 tokens can diverge
because of q16/24-bit rounding.  MiniMind2 q8 is coherent but can diverge after
roughly 10 tokens.  MiniMind3 q8 is exact to the float32 reference for 64
tokens on the spring prompt; the self-introduction prompt diverges at token 41
on VC4, while the CPU-attention path stays exact.

Profile (`LAYER_PROFILE=1`, with a `glFinish` at stage boundaries; absolute
values are inflated, use the shares):

| stage | 15M share | 42M share |
|---|---:|---:|
| attention (5 passes) | ~35% | ~18% |
| final logits readback | ~14% | ~8% |
| RMSNorm (2 passes/layer) | ~20% | ~45% |
| FFN | ~14% | ~11% |
| wo / W2 matvec | ~17% | ~12% |

The two remaining bottlenecks are the 5-pass attention chain and the single
128 KiB logits readback.  On 42M, the two RMSNorm passes become the largest
serialized stage.  `--top-k 64 --top-k-candidates` does not win on 15M
because the top-2 pass costs more than the logits readback it removes.

Rejected experiments:

- MRT fused RoPE + KV write (`GL_EXT_draw_buffers`): compiled, but long output
  diverged (MAE ~0.38); reverted.
- Removing all finishes: 15M 146 ms, 42M 306 ms, but stale FBO made long output
  wrong; only the selective RMS/MAT/ATT shortcut is kept.
- CPU final RMSNorm, skipping hidden-upload finish: no measurable gain.
- `NF_FFN` (skip SwiGLU finish): slower on VC4.

`GPU_LAYER=1` implies GPU attention and GPU FFN, and
`--top-k 64 --top-k-candidates` still works on top of it.

### 4d-known. A prompt longer than `SEQ` corrupts the heap

Found 2026-11-11 while comparing with llama.cpp (pre-existing at `d802cb8`):
a `--prompt` that tokenises to more than the container's `SEQ` prints
`[context full]` and then **aborts at exit** with `corrupted size vs.
prev_size`, i.e. something wrote past an allocation during the attempt.  A
600-token prompt into a `SEQ=512` container reproduces it every time; the same
run through `--ppl` (which resets per window) does not.

The guard that prints the message runs before the token that would overflow, so
the write is most likely the *pair* prefill writing rows `pos, pos+1`.  Not
fixed; treat `SEQ` as a hard prompt limit and repack with a larger `--seq`.

### 4e. The activation grid is absolute, so a matvec input carries its own scale

`I16_2` stores q16: step 1/256, rail +-128.  That is an *absolute* resolution,
and a model whose activations live at 1e-4 -- LFM2.5's conv gate output at the
first position, its attention output at the second layer -- lands on a handful
of levels or on zero.  The upload is the boundary where this bites, because
every matvec reads its activation from a texture:

```cpp
vector<float> GPU::matvec_s(const Mat& m, const vector<float>& x);  // gpu_matvec.cpp
```

`matvec_s` takes the input's own maximum, picks the power of two that puts it
near 64 on the grid, uploads `x * 2^k` and multiplies the result back.  Because
`2^k` is exact and the hardware rounds on a lattice that scales with it,
`q16(x * 2^k) / 2^k` equals `q16(x)` whenever `x` is already well scaled -- MiniMind3's
perplexity is bit-identical with the serial path routed through it -- and only
differs where the unscaled grid would have rounded the value away.  LFM2.5's
layer-by-layer agreement with the float32 reference went from 6-11% to 0.2-1.4%,
and its first generated token for "What is C. elegans?" became the one the
reference predicts.

The same argument applies to the I16_2 *targets* the fused path writes
(`conv_mul`'s gate output, `conv3`'s result): they have no scale, so the fused
path still loses small activations.  The serial path is the reference today.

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
against 15.97 serial).  It was already wrong at `f22bb76`, the serial path is
fine, and the q4 containers (the path the board runs) are exact; the cause is
not identified, so the fused path is only safe for q4/(q6 head) hybrids today.

## RWKV-7 (recurrent) block

The third layer loop (`Session::forward_rwkv`), and the only one that is not a
transformer block: no qkv, no KV cache, no softmax, no RoPE.  A layer is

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

`pair_ok()` refuses this architecture (the recurrence is per position, so a
two-position prefill would have to run the WKV state twice and the token shift
once), and the prefix cache refuses it too: v4 wants a *state* snapshot, not a KV
copy.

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

## Shader coverage survey (2026-12-02, Xe, 39 containers, --gen 2)

KG_TRACE=1 over every models/**/*.mmcf: 49 de-duplicated specs, 0 unsupported. Only four selectors were requested: xq8ap (6 containers, 12 specs), xq8pl (18/47), xq8pl1 (8/10), xq8ps (3/7); all gen=ok. Six containers failed to load and the i16/q6 containers produced no KGSPEC, so "not requested" means "not observed in this campaign", not "unreachable". The remaining q8/t3/i16/i4 selectors (~320 lines) are candidates for the next deletion tiers; dump/test-only paths must be re-routed to kg_matvec before their builders go.

## The builder deletion campaign (2026-12-02)

Eight hand-written matvec builders left the tree once the generator could emit
their text byte for byte: the four q8 families the runtime reaches
(pair-fused, pair-logits, pair-swiglu, add-pair), then single-row and add, then
the i16 pair. `shaders_q8.cpp` reads 473 lines against 898 at the start of the
campaign, `shaders_i16.cpp` 8 against 41, and the digest table never moved for
any of them: 204 programs, 10877 bytes.  The q4 campaign (below) added one
entry, so the table reads 205 programs / 10940 bytes since 2026-12-03.

Two things made a deletion admissible, and both were paid for by earlier
failures:

- **the equivalence matrix** in `test_kernel_gen`: for every (family, act, res,
  out, proj, inline) combination the builder is asked for, the generator's text
  is compared byte for byte with the builder's.  `AddPair` alone is 252 rows;
- **the dump digest**: its entries switch to the generator first, and
  `make check` has to report the same 204 entries, which is what proves the
  newly emitted I8_4 and I16_1 forms rather than merely suggesting them.

The two failures that taught this were a hard abort on `ACT=i8` and a PPL of
1.6e21 on `RES=bf16`, both from deleting before the formats were covered.  A
run that refuses is a bug; a run that answers with garbage is worse.

What is left is the q6 family, the q8 two-position shapes (`gate2`, `p2`,
`p2_add`), the q4 single-row 4x4 add, and the t3 row/P2 builders (no shipped
container reaches the t3 ones).

### The t3 pair families join (2026-12-03)

The t3 family the board's own container reaches is `matvec_t3_pair` and its
residual twin `matvec_t3_add_pair`, and neither is a `T3Row` with a different
epilogue: the pair is the weight bytes, not two spatial rows.  A fragment takes
`t = gl_FragCoord.x`, fetches with `t3_fetch("float(g)","float(t)", nq, t3_th,
t3_tiles)` where `nq = (cols+7)/8` is the eight-column group count, decodes
`c.r/c.g` and `c.b/c.a` straight through `t3dec` (no `mix`), and writes
`x_st2q(s0*SC0, s1*SC1)` with `ws` or `wsr2(2*t)` when the row scale is on; the
twin writes `x_p2_stq(s*SC+res)`.

Their prelude is `"//T3\n" + head(xf) + precision int + t3_dec_def +
x_pair2_glsl(xf)`, a different composition from `T3Row`'s `head + x_proj_glsl +
t3_dec_def`, so they are their own family with four emission points each.
`test_kernel_gen` compared every axis the builders take byte for byte before
they were retired -- the activation format, the row-scale plane, both tile
geometries (the 4096-row FFN gate folds into two) and the add's whole res x out
grid, 270 rows -- and now pins the whole sweep.  The selectors emit at K=1 (the
strip is a measured arm, not this default), the digest table stayed at 205
programs / 10940 bytes, and BitCPM t3 keeps PPL 35.6726 and its greedy answer.

### The q8 batch family joins (2026-12-03)

`matvec_q8_batch` is `matvec_q8`'s text with its input row taken from
`gl_FragCoord.y`, so one draw covers a whole block of inputs: the RWKV chunked
prefill (`RWKV_PREFILL=1`, the hybrid loop -- the fused one is a draw an op, so
batching has nothing to fold) and the encoder-decoder cross projection.  It is
`KFamily::BatchRow`, and every (act, proj, wrow) axis was compared byte for
byte before the builder was retired -- including the generic fetch's I8_4
fallback, which is what the builder emitted for every format it did not name:
72 rows, now one pin.  The selector and the four dump entries emit at K=1 from
the generator, and the digest table stayed at 205 programs / 10940 bytes.

The RWKV numbers this machine reproduces are unchanged by the deletion: hybrid
PPL **9.2605** (nll 2.2258) with and without `RWKV_PREFILL=1` -- the one-time
guard reports no batched-vs-serial difference, so the batched kernel runs -- and
fused `RWKV_GPU=1` **9.1482** (nll 2.2136), both greedy tripwires byte-identical.
The machine override's RWKV pins (9.2919 / 9.1850) do not reproduce from this
HEAD: a pristine HEAD binary reads the same 9.2605 / 9.1482, so that drift
predates this change.

### The FFN_MERGE families join, and get a digest entry (2026-12-03)

`matvec_q8_pair_swiglu_merged` and `matvec_q8_add_pair_merged` are the
`FFN_MERGE=1` arm: the two FFN chunks in one gate/up draw and one
down+residual draw.  Each is two chunk loops inside one `main`, so neither has a
strip axis -- the emitter spells the whole program at K=1 and refuses any other
strip.  The gate/up half emits for every activation format (it inlines the q16
pair decode whatever the format) and the down half only for the all-q16 triple,
so the matrix covered 53 byte-identical rows and 149 combinations both sides
refuse, before the builders were retired; the sweep is one pin now.

Both had **no dump entry at all** -- a probe switch the digest table could not
see.  They have one each now, and the table deliberately reads **207 programs /
11080 bytes** (was 205 / 10940) for the two added texts.

The arm's own numbers, Xe at SEQ=768 on MiniMind3 q8: default **272.5036** (the
pin), `FFN_MERGE=1` **271.8210** with the same greedy text, and a pristine
05289af binary reads the same 271.8210 -- the merged add reproduces the two-draw
chain, but the gate/up fuses the swiglu inline, so the arm is 0.25% away from
the chunked path rather than bit-identical as its comment claimed.  `KG_TRACE`
with the switch on names both families 24 times (one a layer) and neither with
it off.

### The q4 two-position trio joins (2026-12-03)

The P2 prefill's three q4 kernels -- `matvec_i4_gate2_p2_4x4`,
`matvec_i4_p2_add_4x4`, `matvec_i4_p2_add_p2_4x4` -- were the last ones the
4x4 view's emitter did not own, and they are Xe prefill only: `pair_ok()`
refuses INT4 on a finish-per-draw backend, so the board never draws them.  One
fragment is one output row for both positions; the weight texels are fetched
once and each is decoded against each position's activation, and the text is the
serial kernel's per (row, position).  The emitter spells the whole main (the
group loop with its inner four-step), so the family has no strip axis: a K > 1
spec emits nothing, and the q4 selectors keep `mv_q4_gen`'s K=1.

`test_kernel_gen` compared 22 rows byte for byte before the builders were
retired -- rows/cols shapes for the gate and the p2 add, the w2 add's five
residual/pair formats -- and the sweep is one pin now.  The three digest entries
did not move, so the table stays at 207 programs / 11080 bytes.

The pair prefill's numerics are unchanged: MiniMind3 q4 on Xe reads PPL
**326.2876** at SEQ=768 with `PREFILL_PAIR=1` (the shipped default) and the same
326.2876 with `PREFILL_PAIR=0`, and the greedy answer is the pinned
`我是MiniMind，一个高效的小参数AI模型，专注于`.  `KG_TRACE` names all three
families during a prefill (21/22/23, 224/112/112 specs on a two-token prompt),
so the path is reached rather than merely spelled.

### The packed-nibble q4 families join (2026-12-03)

The five families `Q4_FMT=0` runs -- the row (`matvec_i4`), the single-row add,
the FFN gate pair (`matvec_i4_pair`), its fused swiglu twin and the two-row add
-- were the last q4 builders.  They are the packed stream: eight weights a texel
and the nibble unpack in the body, so a family carries the `q4_taps` decode as
text (both spellings, the float floor chain and the ES3 bitwise split) and the
fused gate keeps the tree-summed group order the VC4 sum-order probe required.
`test_kernel_gen` compared 656 rows byte for byte before the builders were
retired -- act, the residual/out grid, the inline decode, both decode spellings,
the hidden scale and the shapes -- and the sweep is one pin now.

The digest table did not move: **207 programs / 11080 bytes**, including the
`q4shift0/` and `q4shift1/` pairs.  That is worth stating because the dump forces
the driver's nibble-decode query both ways; the generator entries ask
`gpu_q4_shift()` rather than a literal, so the table still pins both texts and a
future driver change cannot quietly unpin one.

That retired four pricing arms with their last consumers: `Q4_HFAST`,
`Q4_NOUNPACK`, `Q4_BFAST` and `Q4_MV4` are `Retired` rows with the reason;
`Q4_W2_FLAT` stays because the 4x4 single-row add (the one q4 builder left, and
not a matvec family the generator owns) still reads it.

The arm's numbers, Xe at SEQ=768 on MiniMind3 q4: `Q4_FMT=0` **327.7156** (nll
5.7921) with `FFN_FUSE` on and off, and the greedy answer unchanged -- a
pristine 0c9c4ff binary reads the same 327.7156 and the same string.  The
default path's pins held in the same run: q4 **326.2876**, q8 **272.5036** and
`我是一个AI助手，我的存在是为了提供帮助和信息。`.  `KG_TRACE` names all five on a short
run: Q4Row 248, Q4PairSwiglu 496 and Q4AddPair 2 with the shipped axes; Q4Pair
496 with `FFN_FUSE=0`; Q4Add 744 with `RES=i16_1` (the packed add is the
unpacked residual's arm).

### The BiCross mulgate joins (2026-12-03)

`matvec_q8_ffn_mulgate` is the BiCrossGate FFN's up matvec with the gate's
projection store folded into the epilogue: two output rows a fragment, one
activation decode feeding both dots, and `qz(dot)*g/256` written as the swiglu
pair with `g` read back through `x_projdec`.  It is the **only default-path
builder in the tree**: `BICROSS_FUSE` is on by default and the call site is
`gpu_row.cpp:293`.  `KFamily::Q8FfnMulgate` carries the projection store and the
row-scale plane as axes; the activation is I16_2 only, because the store is
`x_st2` and the decode is inline I16_2's (the builder exits on anything else and
the caller takes the two-pass `mul2` path).

`test_kernel_gen` compared its 8 rows (two projections x row scale x two shapes)
byte for byte before the builder was retired, and the sweep is one pin now; the
two digest entries did not move, so the table stays at 207 programs / 11080
bytes.

**What this one could not be checked by.**  No container in this store is a
BiCrossGate model (`find models -name '*.mmcf'` has no MiniYuanYuan), so the
acceptance is the call site plus the byte-identical matrix and the digest
entries -- not a PPL.  That is the one family in the campaign whose numbers a
machine here cannot produce.

### The context-row add joins, and the arm it cannot prove (2026-12-03)

`matvec_q8_add_xrow` is the encoder-decoder's `u_enc_wo` residual: the base is
a row of the encoder context plane (`X2R`), not the activation stream.  The
generator already owned the family (`KFamily::AddXRow`); what was missing was
the deletion and a digest entry -- it had **none**, so the table now reads
**208 programs / 11144 bytes** for the one added text.  `test_kernel_gen`
compared 500 rows byte for byte before the builder went (activation, the
base/store format pair, the row scale, two shapes) and the sweep is one pin.

The reachability finding is worth keeping: the only call site is
`session.cpp:2823`, and it needs **both** `VB_BATCH=1` and an unpacked residual
(`RES != i16_2`, so `res_pack_` is false).  With those set the family is
requested exactly once (the encoder's first layer) and the run then aborts on a
**pre-existing gap in the q8 Add family**: the caller asks for
`xq8a_512_2048_x16_2_x16_2_x16_1` (base I16_2, store I16_1) and
`KFamily::Add` only defines the `res == out == I16_1` text, so `mv_gen_hard`
refuses.  The pristine c59e1dc binary refuses the same spec, so this is not this
change's; the xrow arm simply cannot complete a run until that Add form is
covered (a separate round: it needs matrix rows against a form whose builder is
already gone, so it must be re-derived from the retired text, not compared).

What a container *can* prove: the default-residual OPUS-MT run, which takes the
generator's pair-xrow form, is unchanged -- same 5 target ids
(`5359 2 143 7581 25`) and `你好,你好吗?` on both binaries.

### Three more deletion regressions, and the sweep that finds them (2026-12-03)

The q8 Add fix showed the shape: a gate narrower than the builder it replaced,
invisible because the digest table only pinned the forms the dump named.  A
KG_TRACE sweep over every container (`spec_sweep.sh`: one token each, with and
without `LOGITS_SPLIT`) found three more and none since:

- **AddPair `wrow`.**  The gate required `!wrow` while the text had always
  carried the row-scale plane, so feng q8 (448x448) and void1 q8r (640x640)
  aborted.  The generic epilogue now spells `sc.x`/`sc.y` too; 334 matrix rows
  cover act x the base/store grid x inline x row scale x bias, and the
  context-row arm is compared with line breaks normalised (the retired builder
  ended its X2R definition with a newline the generator dropped when the batch
  prefill landed -- a whitespace-only difference, the generator's spelling kept).
  feng q8: PPL **136.0485** (nll 4.9130, 257 tokens).
- **PairLogits with an odd row count.**  The gate required even rows, but an odd
  vocabulary tile is legitimate: the viewport is `(rows+1)/2` wide, the last
  fragment writes row `rows-1` and a phantom row past the end, and the reader
  stops at `rows` -- the builder emitted it.  void1's 259-row tile and
  opus/minecraft's 489-row tile aborted; 40 matrix rows cover odd and even
  shapes x act x row scale.  void1 q8: PPL **6.7557** (1263 tokens), void1 q8r
  **6.5072**; OPUS-MT now runs *without* `LOGITS_SPLIT=1` and produces the same
  five target ids (5359 2 143 7581 25) and the same `你好,你好吗?`.
- **A strip above the step count.**  `MV_LOOP_STRIP=2` meets a 32-column q4
  matrix (one 32-weight group) and no legal split exists.  The builder used to be
  the fallback; family 5's deletion turned that into an abort and killed
  `rwkv7-g1d-0.1b.q4.chat`.  The selector now clamps the strip to a divisor of
  `kg_matvec_steps(s)` (K=1 for those shapes), which is the text the builder
  supplied -- proven against the restored builders at cols 32 and 96 with both
  nibble-decode spellings.  rwkv7 q4 chat: PPL **12.4711** (421 tokens).

The digest table moved deliberately twice: **210 programs** for the row-scale
add-pair entry and **211 / 11325 bytes** for the odd-row logits entry (the
664-row packed pin also carries the 1- and 3-group shapes now).  The acceptance
for this section is not the line count: the default sweep over every `.mmcf` in
the store reports **zero** generator refusals, and the axis sweep (RES x ACT x
FFN_HID x PROJ, plus `QKV_PAIR=0` and `Q4_FMT=0`, on seven representative
containers) does too.

## The q4 block joins the generator (2026-12-03)

The 4-bit cells were the last large part of the engine that neither the emitter
could verify nor the strip and lean axes could reach, and q4 is now the main
path: LFM2.5-230M QAD is a q4 container, and so is MiniMind3's q4 file.

**The live set was not what the emitter covered.**  Both containers are packed
q4 with `Q4_FMT=rgba4` on, so every INT4 matrix is marked `fmt4` and runs the
GL_RGBA4 view -- four 4-bit weights in one two-byte texel, one row's columns in
natural order -- through `matvec_i4_4x4` (qkv and the conv projections),
`matvec_i4_add_pair_4x4` (wo and w2) and `matvec_i4_pair_swiglu_4x4` (the FFN
gate).  The packed-nibble families the emitter already had are reached only with
`Q4_FMT=0`, and the P2 q4 trio only on a prefill where `pair_ok()` holds (Xe;
VC4 refuses INT4 prefill).  `KG_TRACE` could not see any of this: those
selectors called their builders directly.

Three consequences worth keeping:

- **The 4x4 view is not a laptop choice.**  Board, interleaved, five pairs:
  MiniMind3 q4 decode **177.75** against 303.28 ms a token (1.71x) and PPL
  326.7886 against 328.0145; LFM2.5 the same 1.71x (623.86 against 1065.65).
  The counters say why -- the packed view costs more in *both* exec and stall
  (ffn stall 1.4 -> 9.5 ms a layer), so the nibble-decode dependency chain is
  worth more than the second TMU fetch.  Both views are 0.5 byte a weight.
- **One 4x4 fragment is still one texel.**  The name is the weight layout, not
  four output rows: a pair family writes two values, a projection one, so the
  store ceiling that closed the four-row idea does not come back here.
- **`matvec_i4_add_pair_4x4` had no dump entry at all** -- a kernel drawn every
  token by both q4 containers and invisible to the digest table.  It has one
  now, which is why the table reads 205.

The emitter grew `Q4AddPair4`, `Q4PairSwiglu4` and `Q4Row4` (299 matrix rows,
byte-identical, and the test fails on any non-identical row), the selectors call
them at K=1, and the three builders plus the now-unreachable flat-8 helper are
deleted: `shaders_q4.cpp` reads **633 lines against 896**.  Four pricing probes
retired with them (`Q4_QKV_FLAT`, `Q4_ADD_FIX`, `Q4_GATE_NESTED`, `Q4_NOMIN`),
each with its measured reason in the switch row.

**The strip is a q4 instruction-cache loss.**  K=2 keeps the same TMU
instructions a weight and the same texture quads, but it doubles each 4x4 loop
body (2.3-5.1 KB -> 5.5-10.0 KB) past the VideoCore IV slice's 4 KB shared
instruction cache.  Board, one probe binary, best of five a kernel, PERFCNT:
on the two bodies that fit at K=1 (qkv 3.5 KB, gate 2.3 KB) the instruction
cache misses go 91-132 -> 49,260-54,901 a draw and the stall (frag - exec -
idle) 0.14-0.65 -> 1.41-3.69 ms; the add pair is already over 4 KB at K=1
(5.1 KB, 22.9-36.0k misses, 0.79-1.22 ms stall), so K=2 only doubles the
per-iteration misses and its stall rises 1.6-1.7x.  exec stays flat on the add
pair and rises 13-21% on qkv and the gate (extra register-file moves: peak
liveness 40-56 of 64 A/B slots against 28-43 at K=1), so nothing was removed
that would pay for the stalls.  End to end on MiniMind3 q4 that is 173.54 ->
264.80 ms a token (+52%) and PPL 326.8016 -> 328.3090, and it is why q4 stays
at K=1 even though the gate is a numerically exact pure unroll.  q8 does not
pay it: its strip bodies are 1.1-1.9 KB, inside the cache, which is why the
same transform wins there.

**The packed-nibble arm.**  `Q4_FMT=0` runs the nibble-unpack families
(`matvec_i4`, `matvec_i4_add`, `matvec_i4_pair`, `matvec_i4_pair_swiglu`,
`matvec_i4_add_pair`); they are the generator's since 2026-12-03, at K=1 for the
pair forms and at the same `MV_LOOP_STRIP` text as before for the row and the
add.  With the shipped 4-bit view `FFN_FUSE=0` used to run the packed pair
against the wrong texture layout and answered PPL 29854.5577 against 327.7156 on
the packed view, so that arm still refuses instead of answering with garbage.  The P2 q4 trio is an Xe prefill path only (`pair_ok()`
refuses INT4 when `needs_finish()`), and it is worth keeping there: on the
laptop the paired warm prefill is 0.800 s against 1.012 s serial (median of
three interleaved `PREFILL_REPEAT=4` pairs, 183-token prompt, q4).  It is the
generator's as well now -- 22 matrix rows, one pin, and the digest table's three
entries unchanged.

**The q4 lean body is the coordinate half, and it is worth 10%.**  Q4_LEAN
(**on since 2026-12-03**, `=0` restores the shipped body) ports the
running-float coordinate rewrite to the three 4x4 families; the group plane has no zero point, so the q8 -128 fold has no q4
form.  The emitter simulates the binary32 recurrence and refuses above 0.5
texel (drift 0.0000 on every shape), so the emitted fetches are the shipped
ones, and both PPL pins are exact on both machines (Xe 326.2876, board
326.7886, q8's 276.1908 unchanged).  Board, five interleaved pairs,
IGNORE_EOS=1 --gen 256, the canonical prompt: **183.753 -> 164.701 ms a token
median (-19.05 ms, -10.4%)**, minimum 183.661 -> 164.364, all five pairs
negative.  The deployed build reads 159.56 / 162.25 / 163.31 ms a token on the
board, and LFM2.5 -- also a q4 container -- keeps PPL 19.9663 and decodes at
581 ms.  test_kernel_gen pins the whole lean matrix (292 rows, 31 of them
reached; every row the switch does not reach must be byte-identical to the
shipped text), and the digest table now carries the lean q4 text.

## The third lane, carried in the depth buffer (2026-12-03)

The store ceiling had been read as "one fragment writes four bytes of colour, so
two q16 rows and no more".  `probes/store_ceiling_probe` showed the fragment also
writes **24 bits of depth**, and `probes/three_lane_probe` priced the third row
there.  It pays:

| arm (1536x768, board, best of five, three runs) | rows | ns/weight | instr/weight |
|---|---:|---:|---:|
| shipped two rows, colour only | 2 | 2.33 | 15.16 |
| two rows, depth attached and written | 2 | 2.67 | 15.04 |
| **three rows, third in `gl_FragDepth`** | 3 | **1.92** | **10.95** |

**1.22x** (three runs: 1.20 / 1.23 / 1.22), and the third value is really there:
12 of 12 rows bit-identical to the shipped two-row kernel and to the CPU dot, in
both scale cases, including the rails (`-32768` lands as depth word
`0x000000`, `+32512` as `0xff00fe`).  Encoding `d = (v + 32768) / 65535` is
lossless enough because the store is 24-bit fixed point: 0.0020 LSB of store
quantisation plus 0.0039 from the highp divide is 0.006 of one q16 step.

**Why the third lane pays where the fourth row lost.**  Four rows a fragment was
1.94x *slower*; three is 1.22x faster.  The difference is what the lane
amortises: with I16_2 activations -- the expensive decode -- instructions a
weight fall 15.16 to 10.95 because the decode now covers 12 weights instead of
8, and the per-instruction cost rises only 0.153 to 0.176 ns.  With the cheap
one-fetch u8 activation stream the same third lane is **4% worse**, which is the
whole story: a lane pays exactly where there is an expensive activation to
square away, and loses where there is not.  Iris Xe is flat on the same pair
(0.067 against 0.064 ns/weight), so it is a board lever and would need a gate.

**The costs, measured, and they are not optional.**  The depth attachment alone
is free (2.317 against 2.322); turning the depth *writes* on costs 15% when the
lane is wasted; a depth clear before each draw costs 0.9-1.0 ms **a draw** (+34%),
so a shipping form must never clear -- every fragment writes every texel it owns,
which is why the colour path does not clear either.  Reading the lane back costs
+0.13 ms a token.  And two states are load-bearing: with a depth attachment but
`GL_DEPTH_TEST` disabled the store is **silently dropped** (identical
177-instruction shader, 15% faster), so `glEnable(GL_DEPTH_TEST)` +
`glDepthFunc(GL_ALWAYS)` + `glDepthMask(GL_TRUE)` are required; a real `LESS`
test against a cleared 1.0 would drop the row whose code is `-32768`.

**It ships for the logits plane only, as `LOGITS_R3`, off by default.**  The
logits plane is the one pass where the third lane is free of consequences: its
only consumers are the read-back and the Top-K reduction, it has no residual to
add, and its tile is a whole vocabulary row block, so the layout is decided once
a pass.  Four pieces, and each one is load-bearing:

- **The family.**  `kernel_gen`'s `Q8TripleLogits`: the pair-logits column loop
  with a third accumulator, the pair store `x_p2_stq` unchanged in `.rgba` and
  `gl_FragDepthEXT = (clamp(q) + 32768) / 65535`, where `q` is the same q16 the
  pair store writes (so the lean body's `-128*xsum` fold applies to all three
  rows).  The extension directive is the shader's **first line** -- it must
  precede every other token -- and the spelling is the probe's ESSL 1.00 one,
  which works under the engine's forced ES 3.0 context on both machines.
- **The attachment.**  `make_target(w, h, depth)` adds a `DEPTH_COMPONENT24`
  texture of the same size, registered in the scene ledger like every other
  texture.  The attachment alone is free.
- **The state, in the draw path.**  `GL_DEPTH_TEST` on, `GL_ALWAYS`, a true
  depth mask, and **no depth clear, ever**: every fragment writes every texel it
  owns, and a clear is 0.9-1.0 ms a draw.  With the test off the store is
  dropped without an error, which is the failure this state exists to prevent.
- **The mapping.**  Rows `3t`, `3t+1` in the colour texel, `3t+2` in the depth
  texel, and the read-back decodes `round(k / (2^24-1) * 65535) - 32768`.

A tile whose row count does not divide by 3 (void1's 259) keeps the shipped
two-row family, and so does a tile with a row-scale plane or a non-I16_2
activation.  The rule is one function, `logits_r3_tile()`, asked by the draw and
by the read-back, so the two cannot disagree; the pass is therefore mixed, not
all-or-nothing -- MiniMind3's four 1536-row tiles take the third lane and its
256-row last tile keeps the pair.  The Top-K and GPU-argmax reductions sample the
colour plane as a two-rows-a-texel texture and have no depth sampler, so a pass
with any three-row tile falls back to the full read-back the greedy and
`--ppl` paths already use.

**The qkv projection was the next candidate, and it loses (`QKV_R3`, off).**  The
same family serves the projection -- its pair kernel is `x_q8_pair_logits_k1` --
so the plane becomes `(dim + 2*kv_dim + 2)/3` texels wide with a depth attachment,
and the four shaders that read it (`kv_rope_write`, `kv_vscale`,
`att_qnorm_scale`, `att_qrot`) fetch the third row through a second sampler.
`floor` is five instructions on this ISA (`vc4_program.c:596-611`, `ntq_ffloor`:
FTOI + ITOF + FSUB (flag) + a predicated FSUB + MOV, because FTOI truncates
toward zero), so the lane's encode is ~13 instructions a fragment and `enc16`
~20 a row -- 53 instructions of a ~25 000-instruction fragment, 0.2%.  That is
why the epilogue never explained the loss, and `probes/enc16_probe` is what
prices the encoder itself.
This is the arm where the lane's consumer is a *shader*, and that changed the
encoding: the shader writes `(code + 32768) * 256 / (2^24 - 1)`, so the store
holds the code in its top 16 bits and the reader rebuilds the q16 encoder's own
two bytes and calls `x_q16dec_at`, the colour rows' decode.  Encoding at `/65535`
and decoding at `*65535` leaves a fraction the store's rounding makes arbitrary,
and fp32's last place then flips about one code in a hundred -- q8 PPL 269.5585
against 270.5609, a *reader* defect and not a numerics change, since the
read-back path is exact either way.
It does not pay, and the counters say why.  `ATTN_DUP=qkv` with `PERFCNT=1`
prices one qkv draw (232 laps, q8, SEQ 768): execution **1.707 -> 1.497 ms**
(-12.3%, the kernel's own win) against wall **8.771 -> 9.594 ms**.  A draw here
is mostly not QPU work, and a depth attachment adds to the part that is not, so
the stage's own lap (`PROFATT qkv`, 320 laps) reads 4.8020 -> 5.4498 ms a layer
and five interleaved token pairs at `--gen 256` read a paired median **+1.7 ms**
(+0.9%, minima 172.152 against 177.751).  q4 is the control the container picks:
its qkv is INT4, the pair family never applies (`qkv_pair 0 qkv3 0`) and its
pairs read 163.273/163.401 and 162.965/165.335.

**What that makes the crossover (2026-12-05: withdrawn).**  The win and the
overhead are both per draw, so no draw *count* makes the mechanism pay -- a
*tile size* was claimed to: `overhead / 0.657 ns` = **1.5M weights a draw**
(1536x768 is 1.18M, i.e. 0.78 ms of win against ~1.0 ms of cost).  **Retracted:**
that arithmetic treated per-draw overhead as a single constant; superseded by
the 2026-12-04 draw model (`probes/draw_model_probe`) and block profile below
(where the qkv readers' multi-fetch cost alone outweighs the kernel win 5x).
The logits read-back's 0.13 ms a plane is per *pass* -- a fifth of a tile -- so it
decides nothing.  The only shape in the engine above the old 1.5M line was the
FFN down projection (768x2432 = 1.87M weights, 1.23 ms of win a draw), and
there the reader would be the next rmsnorm.
Extending the FFN gate from four lanes to six by the same trick is a separate
measurement: six is untested, and eight was the 1.94x loss.

### The qkv third lane: a kernel win, and an idle excess that is one column (2026-12-04)

The lane pays in the kernel and loses in the draw, and the loss now has a size but
not a name.  Per qkv draw, measured with the lap instrument (`DUPA qkv`,
`LAYER_PROFILE=1 PERFCNT=1`), lane off against on:

| | off | on | delta |
|---|---:|---:|---:|
| wall | 5.68 / 5.76 ms | 6.91 / 8.27 | +1.5 ... +2.6 (lap, serialised) |
| gpu (all QPU cycles) | 2.19 (2.186 / 2.204) | 1.845 | -0.35 |
| exec (executing-valid-instructions) | 1.70741 | 1.518 | **-0.189 ms (-11.1%)** |
| idle | 0.091 / 0.110 | **0.99 / 1.00** | **+0.90 ms** |

So the emitter's 1.22x is real *inside the engine*, and what appears is **+0.90 ms a
draw of QPU idle** (wall up, gpu down, exec down).  Sixteen qkv draws a token and the
laps inflate by the documented factor of about three: +0.9 x 16 / 3 ~ +4.8 ms against
the measured **+9.42 ms a token** (five interleaved pairs, 5.5 to 11.7) -- the same
order, and the *name* is now a counter column rather than a bucket.

**Two corrections to this table, and both were mine.**  The first set of numbers here
read gpu 4.36 / exec 3.4148 / idle 0.230, and it is **withdrawn**: the V3D counters are
*whole-GPU* totals, and that set was taken while another client was drawing.  The same
binary that produced it now repeats the numbers in the table above, twice, and so does
a second build; the tell is that the ratios collapsed by exactly two, which no thermal
or clock change can do at a fixed 300 MHz.  Both the tables in this section that predate the
16:29 re-take are **withdrawn** -- the per-draw `gpu`/`exec`/`idle` columns, the
excess stated as 1.84 ms, and the exclusion table's numbers, all of which were
computed from that set.  The *ratios* measured within a single run (exec -11 to
-12.5%, quads -15 to -17%, the ZS delta, the counter-set comparison) survive,
because a constant background from another client cancels in a difference taken
inside one run; the absolute columns do not.  Every figure in this campaign taken
under load needs re-reading with that in mind.  The second: adding the `PC_TMU` counter
changes **neither** `gpu` nor `exec` (2.20502/1.70741 against 2.20512/1.70741), so
the counter *membership* is innocent and the four-counter set stands.

Everything the source put in front of us is excluded by measurement:

| candidate | predicted | measured |
|---|---:|---:|
| shadow copy of the depth plane | ~+1.0 ms a layer | **+0.006** |
| shadow copy of the colour plane | "already paid" | +0.06 (noise) |
| an extra `DRM_IOCTL_VC4_SUBMIT_CL` a reader draw | 1 | **1242 against 1242** |
| the readers fencing a live depth plane | the whole excess | **identical**: `QKV_R3_STALE` (a depth plane the live draw never writes) reads idle 1.003 against the live arm's 0.99-1.00 |
| the schedule (forced sync/flush) | ? | **invariant**: `always_sync` 1.786, `always_flush` 1.789, against 1.784 (the withdrawn set's excess; the ratio is what matters) |
| a different command list | ? | **identical**: 7113 packets, 504 jobs, same names; the only CL difference is the qkv job's binning grid 12x1 -> 8x1 |
| ZS stored with the colour, at 1 tile | 6-14 us a **draw** | withdrawn: 200 draws in one job store the tile once.  The term is **13 us of idle a tile**, uniform in tile shape (the `zsrow` sweep: 1-row 13.1-14.7, full tiles 12.3-13.3), so it is **0.106 ms** at the qkv's 8 tiles and **0.65-1.0 ms** for a 64-96-tile plane |
| the attachment alone | 0.2-0.5 us | 0 |
| the depth-state toggle a draw | ~0 | +0.006 |
| the readers' extra fetch (`xkv` 14 -> 15 sites, `xqr` 5 -> 6) | ? | +0.022 ms a reader draw, **+1.3 ms a token** |

**And the shadow-copy mechanism does not exist for a render target at all**, which is
worth knowing independently: `vc4_state.c:560-592` creates a shadow texture only when
the sampled resource is raster or linear -- an `RGBA32R` `vc4_format`, an unsupported
format, or a mip-range mismatch.  A GL render target is **tiled**, so
`vc4_create_sampler_view` takes the else branch, `view->texture == view->base.texture`,
and `vc4_draw.c:126` never reaches `vc4_update_shadow_baselevel_texture`.  What the
`fb-self` arm measured (+0.49/+0.95 ms) was therefore a **job break** -- 32 submits for
32 draws -- not a blit, and the difference between those two configurations is *the
current attachment* against *a previous job's output*.

The arm does not ship, for the stated reason: a real, sized, unexplained 1.84 ms a
draw.  What it leaves behind is the instrument pair that isolates the quantity in one
run (`DUPA qkv`: wall, gpu, exec per draw), the corrected model terms, and the fact
that any future attempt starts with a producer that is already 12.5% cheaper.

### The qkv lane, closed: the readers cost more than the kernel saves (2026-12-04)

The block instrument settles it, and it changes which term matters.  Per stage,
medians over 48 blocks a token, lane off against on (`BLOCK_PROFILE=1`):

| stage | wall | idle | frag | exec |
|---|---:|---:|---:|---:|
| qkv | 6.62 / 7.65 | 1.730 / 2.657 (**+0.93**) | 13.57 / 13.19 (-0.38) | 8.40 / 8.21 (-0.19) |
| rope | 1.61 / 2.02 | 0.076 / 0.104 | 0.34 / 0.66 (**+0.32**) | 0.20 / 0.40 |
| scores (+qnorm, qrot) | 2.55 / 3.20 | 0.113 / 0.217 | 1.00 / 1.57 (**+0.57**) | 0.44 / 0.85 |
| stats, v, probs | 1.25 / 1.22 / 0.46 | unchanged | unchanged | unchanged |

Sixty per cent of the damage is **not** the qkv draw: the four readers pay
**+0.89 ms of fragment time a layer** (rope +0.32, qnorm and qrot inside scores
+0.57), because they now branch between two planes -- `xkv` goes from 14 to 15
fetch sites, `xqr` from 5 to 6 -- and the engine's readers issue three to four
fetches a fragment, where the probe's single-fetch arm under-priced the same
change by **3 to 5x** (+0.02 ms a reader draw predicted, +0.9 ms a layer
measured).  A new row for the cost model, and the third time in this campaign
that a probe shape under-priced an engine shape.

The remaining +0.93 ms of idle is **inside the qkv region with no neighbour to
blame** -- no other stage gains idle (stats, v and probs are bit-identical, rope
+0.03, scores +0.10), which is the opposite of what the block instrument was
built to show.  Its cause is still unnamed, but it no longer decides anything.

**The shipping arithmetic, and why the question is closed regardless**: at the
documented ~3.6x lap inflation a layer splits into about **+0.26 ms of qkv idle
and +0.25 ms of readers' frag** against a kernel win of **-0.05 ms**.  Even if the
idle were free, the readers' half (+~4 ms a token) would exceed the kernel's win
(+~0.8 ms) by five times.  The arm does not ship, and no further attribution of
the idle can change that.

Two measurements worth keeping from this round, both cleaner than what they
replace:

- **the ZS store is 9.8-10.1 us of idle a bin, linear to 512 bins** (512x512,
  1024x1024, 2048x1024; no knee, no super-linearity), so the tile-buffer
  footprint does not limit bins in flight inside a job -- and the CL confirms it:
  all 504 blocks are identical apart from `Width (in tiles)`, with the same
  allocator address, initial block size and 64-bit-colour-depth bit;
- the idle law holds for a fetch-bound body too (`25.8 us + 2.60 us a tile`
  against `24.1 + 2.04` for a compute-bound one), so warp starvation is not a
  mechanism this machine offers.

### Remaining hand-written matvec builders (2026-12-05)

Thirteen live `matvec_*` builders remain outside `kernel_gen` (`matvec_q8_add`
was retired after pinning its 750-row `Q8Add` matrix by SHA-256 in
`test_kernel_gen`):

- **`shaders_q8.cpp` (6)**: `matvec_q8_pair`, `matvec_q8_gate2`,
  `matvec_q8_p2`, `matvec_q8_gate2_p2`, `matvec_q8_p2_add_p2`,
  `matvec_q8_p2_add` (reachable via `FFN_MERGE`, `PREFILL_PAIR`, `PREFILL_BATCH`,
  or `RES=i16_1`).
- **`shaders_t3.cpp` (5)**: `matvec_t3`, `matvec_t3_add`,
  `matvec_t3_gate2_p2`, `matvec_t3_p2_add`, `matvec_t3_p2_add_p2`.
- **`shaders_q6.cpp` (1)**: `matvec_q6`.
- **`shaders_q4.cpp` (1)**: `matvec_i4_add_4x4` (`kg_q4_add4` already exists in
  `kernel_gen`, while `gpu_select.cpp` still calls `matvec_i4_add_4x4`).

Recorded as out of scope for now: no further generator migration is planned
unless prefill, `t3`, or `q6` work resumes.

### Open unattributed measurements (2026-12-05)

Two measured idle excesses have no named mechanism yet; neither blocks any
shipping decision and both are recorded here rather than left implicit:

1. **`qkv` third-lane idle excess**: **+0.93 ms/layer** inside the `qkv`
   region (`BLOCK_PROFILE=1` above) with no neighbour to blame (`QKV_R3` is off
   and closed by the readers' fragment cost alone).
2. **Prefill idle excess**: **8.2 vs 4.19 ms/position** (2x the `24 us + 2
   us/tile` QPU idle floor, 2.4% of prefill wall).
