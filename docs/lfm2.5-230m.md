# LFM2.5-230M

The only **hybrid** model this engine runs: 8 depthwise-conv layers interleaved
with 6 full-attention layers.  It is why the engine has a conv block, why
`--ppl` had to learn what a window is, and why the activation format grew a
per-tensor scale.  This page owns the model: what it is, which containers exist,
how to run it, what the numbers are, and what is still broken.  The packing study
that preceded it (2026-11-11) left two results that are easy to lose, so they are
below: the activation amplitudes behind `RES=q16`, and why the tied head cannot
go to 4 bits.

## The model

| | |
|---|---|
| layers | 14: `conv conv attn conv attn conv attn conv attn conv attn conv attn conv` (metadata key 14) |
| dim / ffn | 1024 / 2560 (SwiGLU, split into two 1280-wide chunks) |
| attention | 16 q heads, 8 kv heads, head_dim 64, GQA, per-head q/k RMSNorm, RoPE θ=1e6 rotate-half |
| conv | depthwise, causal, k=3, two rows of state per layer |
| vocab | 64402 (byte-level, `<\|startoftext\|>`=1, `<\|im_end\|>`=7), tied head |
| template | vendor ChatML variant, 4762 B, starts with `{{- bos_token -}}` |

A conv layer is `gated = (W_b x) * (W_x x)`, then a 3-tap causal depthwise
convolution over `gated`, then `y = (W_c x) * cv`, then `W_out y`; the three
`W_*` slices come from one 3072-row `in_proj`.  The state and the dataflow are
in [`engine-internals.md`](engine-internals.md) under "Hybrid (conv) block".

### What the activations need

`probe_residuals.py` runs the float32 forward over five id streams.  The residual
peaks at **29.5** on the artificial worst case and 25.3 on a real chat prompt —
0.23× the ±128 rail — so the default q16 residual is enough and `--res q24` is
not needed for this model.  Plain-text ids only reach 6.9, so judge the budget
on the **chat** form, which is what every run uses.  The rest is looser: the FFN
product peaks at 26.0, the conv gate's `B*x` at 11.4 and `C*conv` at 17.7,
against q16's ±128 and I16_2's ±2048.

The two models in this tree that do *not* fit are named in the rail invariant of
[`AGENTS.md`](../AGENTS.md): supra2-100M reaches 2300 (18× the rail) and
SmolLM2-135M 2.7e4.

## Containers

| file | size | what |
|---|---:|---|
| `qad/lfm2.5.qad.q4.mmcf` | 169 MB | QAD weights, q4, `--head-dedup`, packed at `SEQ 512`; the board runs it at 256 — **the container the board runs** |
| `lfm2.5.q4.dedup.mmcf` | 169 MB | base weights, same flags |
| `lfm2.5.q4.q6.mmcf` | 152 MB | base weights, q4 + 6-bit head (`--head-q6`) |
| `LFM2.5-230M-QAD-Q4_0.gguf` | 149 MB | the vendor file; the reference llama.cpp is compared against |

Sources kept beside them: `model.safetensors` (base, 459 MB),
`qad/model.safetensors` (918 MB), `lfm2.5.tok`, `tokenizer.json`,
`chat_template.jinja`, `config.json`.  The tiled-head q4 container and the two
i16 reference containers were deleted on 2026-11-11 to reclaim 1.6 GB; rebuild
them with

```bash
# base, q4, tiled head (no --head-dedup)
python3 engine/tools/mmcf_pack.py --in models/lfm2.5-230m --quant q4 --seq 512 \
  --tok models/lfm2.5-230m/lfm2.5.tok --out models/lfm2.5-230m/lfm2.5.q4.mmcf \
  --name lfm2.5-230m --template chatml --chat \
  --chat-template models/lfm2.5-230m/chat_template.jinja \
  --system "You are a helpful assistant trained by Liquid AI." \
  --bos 1 --eos 7 --stop 7 --add-bos 0 --add-eos 0 --verify
# the i16 reference (15.97 PPL below) is the same line with --quant i16
```

The QAD container's recipe is the same line with `--in models/lfm2.5-230m/qad`
and the name.

**The head stays at 8 bits, and the vendor agrees.**  The head is tied to the
embedding, so a precision choice applies to both sides, and the two sides do not
tolerate the same error.  Measured on a full float32 forward with the head
quantized each way: 4-bit on the *logits* side is harmless (logits `max|d|` 0.70
against 0.54 for q8, greedy unchanged), but 4-bit on the *embedding* side
amplifies through 14 layers to `max|d|` 7.4 and cosine 0.87, and the greedy text
changes.  So a 4-bit head is out on measurement, not on principle, and
`--head-dedup` (one q8 copy, 66 MB instead of 132 MB) is the cheap end rather
than `--head-q6` (152 MB container, 19.07 PPL against 19.87 — a 333-token corpus
cannot resolve that, see "Quality").

The vendor's three 4-bit GGUFs say the same thing: `token_embd` is **Q6_K**
(55.1 MB) in Q4_0, Q4_K_M *and* the QAD-Q4_0 file, `output.weight` does not
exist because the head is tied, and the per-layer mixing is what varies
(`attn_v` and `ffn_down` at Q6_K in Q4_K_M).  Quantization-aware distillation did
not buy 4 bits on the input side either.

## Running it

The container states `add_bos 0` on purpose: the **template** carries
`<|startoftext|>`, so the tokenizer must not add a second one.  It also carries
the vendor's default system prompt, so `--system` is optional; pin it when the
run is a comparison.

```bash
cd engine
# laptop: fused (GPU conv + GPU attention + texture residual), ~33 ms/token
MODEL=../models/lfm2.5-230m/qad/lfm2.5.qad.q4.mmcf SEQ=512 \
GPU_LAYER=1 ./engine_mm3 --chat \
  --system "You are a helpful assistant trained by Liquid AI." \
  --prompt "What is the capital of France?" --gen 32 \
  --temp 0.1 --top-k 50 --repeat-penalty 1.05   # see the sampling note below

# laptop: serial (CPU attention/conv, GPU matvecs) — the reference path
MODEL=../models/lfm2.5-230m/qad/lfm2.5.qad.q4.mmcf SEQ=512 GPU_LAYER=0 \
  ./engine_mm3 --prompt "The capital of France is" --gen 24 --greedy

# Pi Zero (runtime dir, no checkout): SEQ=256 fits the CMA
MODEL=models/lfm2.5-230m/lfm2.5.qad.q4.mmcf SEQ=256 KV=q16 \
GPU_LAYER=1 ./bin/engine_mm3_pi --chat \
  --system "You are a helpful assistant trained by Liquid AI." \
  --prompt "What is the capital of France?" --gen 32 --greedy
```

* `GPU_LAYER=1` is what puts the conv block on the GPU: it selects the fused
  layer loop, and a conv layer takes its GPU branch there.  The serial
  `GPU_LAYER=0` loop is the one that runs the conv on the CPU, and it is the
  reference (see the gap below); the fused path is the fast one.  There is **no
  separate conv switch** — `CONV_GPU` was documented here and read by nothing;
  a 2026-11-13 audit found it in no source file, no git history and no built
  binary, so a command carrying it behaves exactly like `GPU_LAYER=1` alone.
* `KV=q16` is the hybrid default.  The 24-bit KV layout is **wrong for this
  shape** (kv_dim 512, head_dim 64) and the fused path answers garbage with it.
* **`PREFILL_2D=8` is the prefill lever on the board**, and it works for a
  hybrid because the conv block got a 2D form of its own: the batch's height is
  the convolution's time axis ([`prefill-batching.md`](prefill-batching.md)).
  Measured 2026-12-06 (`1ea6623`, `SEQ=256 KV=q16`, 61-token prompt): warm
  prefill 22.44 s -> 9.43 s (0.368 -> 0.155 s/token), a single cold prefill
  28.15 -> 17.16 s, and the board's logits byte-identical to the serial arm.
  With `PRECOMPILE=1` precompiling shaders at startup (`cd0c9bb`) and board
  `PREFIX_CACHE` `.kv` + continuation byte-identity verified (`52c529a`,
  `SEQ=256 KV=q16`, `18` cached tokens + `31` suffix tokens, `shader=0.0ms`),
  `PREFILL_2D=8` is now default-on (`PREFILL_2D=0` restores serial).
* **`SEQ=256` is what makes it fit the board**, and it is the only reason the
  command above says 256: the board's usable CMA was measured at about 170 MB
  under good conditions (2026-11-11) and the deduped q4 container is already
  169 MB, so there is no room left for a `SEQ=768` KV cache.  Anything that grows
  the weights — a q8 body, a tiled head, the i16 reference — has to be measured
  on the board rather than budgeted, because the margin is smaller than the
  estimate's error bar.
* Sampling: the model card and the probe agree on low temperature.  `--temp 0.1
  --top-k 50 --repeat-penalty 1.05` answered the factual prompts correctly where
  `--temp 0.7` drifted; the raw log of that sweep is
  `models/lfm2.5-230m/sampling.tsv`.

## Quality

`data/ppl_test.txt`, `SEQ=512`, 334 scored tokens, **with the BOS**.  Every
LFM2.5 perplexity in this repository older than 2026-11-11 was measured *without*
it and is 5× too high — the fix is `d802cb8`/`c92b895` plus `4ffb536` for the
cold window below, so do not compare across that date:

| path | PPL | note |
|---|---:|---|
| float32 numpy, same safetensors, same ids | **14.71** | the reference |
| base i16, serial | 15.97 | container deleted; rebuild command above |
| QAD q4, serial | **18.73** | |
| base q4 dedup, serial | 19.87 | |
| base q4 + 6-bit head, serial | 19.07 | a 333-token corpus cannot resolve a 4% gap — the head choice is open, the old "q6 costs 14%" was a BOS artefact |
| QAD q4, fused | **19.52** | 4% worse than serial, as physics expects |

So the engine is within ~9% of the float32 reference on its own token stream,
and the fused path costs another 4%.

The sharpest single check is the first token after `assistant\n` for
"What is C. elegans?", because the reference and llama.cpp agree on it:

| | token | logprob |
|---|---|---|
| float32 numpy | 544 `C` | -0.042 |
| llama.cpp b12283, QAD-Q4_0 | 544 `C` | -0.037 |
| this engine, QAD q4, fused | 544 `C` | -0.02 |

Board (Pi Zero, `SEQ=256`, QAD q4, 24 tokens, greedy):

| | answer |
|---|---|
| What is C. elegans? | "a small, round, worm-like organism that is commonly used in research to study genetics" |
| Write a haiku about rain. | "Rain whispers softly," |
| 用一句话介绍你自己。 | "我是一个AI助手，帮助您理解和交流。" |
| 17\*23 with the `calculate_math` tool | **"Answer: 391"** |

Board PPL at `SEQ=256` — measured 2026-11-12/13, the rows themselves are in
[`benchmarks.md`](benchmarks.md) — same corpus (two windows, not comparable
with the `SEQ=512` rows above).  The two rows this page used to carry -- fused **45.52**,
serial **43.91** -- are *cold-window* sums, the only protocol the board binary
had; both protocols now exist, and the cold one still prints them on the board
bit for bit (`43.9130` and `45.5248`), so the new build did not move that
measurement:

| Pi Zero, QAD q4, `SEQ=256`, 334 scored tokens | cold (`PPL_STRIDE=0`) | warm (default, `stride=128`) |
|---|---:|---:|
| serial (`GPU_LAYER=0`) | 43.9130 | **28.6196** |
| fused (`GPU_LAYER=1`) | 45.5248 | 31.6824 |
| Xe, same corpus, serial | 42.63 | 28.82 |
| Xe, same corpus, fused | 45.00 | 30.10 |

Two things to read there.  The protocol alone moves the number ~35% (43.91 ->
28.62 on the board), which is the correction recorded in
[`benchmarks.md`](benchmarks.md) -- compare warm with warm or cold with cold,
never one with the other.  The board's rows are `Q16_DECODE=exact` values, the
2026-11-12 binary's decode; the default cheap q16 decode (2026-11-13) reads
serial warm **29.1588** (fused not re-measured), so compare board PPL with the
same decode setting.  And the fused path's gap is protocol-dependent on the
board: 3.7% behind serial cold, 10.7% behind warm (Xe: 5.5% / 4.4%), so the
board's older "3.7% behind" understated what the fused path costs on this
machine.

**The cold column is protocol, not model.**  A window that starts mid-text is
cold and costs ~1.8 nats/token on this text (float32: 3.80 with the document in
front, 5.61 without), so `--ppl` feeds `SEQ` tokens per window and scores only
the last `SEQ/2`; `PPL_STRIDE=0` restores the old cold windows, and the two are
not comparable.

Two more corrections came out of the same week, both from chasing a phantom 5×
gap against llama.cpp: a **chat** run passed `""` for `bos_token` where the
template was supposed to supply `<|startoftext|>`, and `--ppl` sent no BOS at
all (98.10 against 15.97 for the same text).  That is the 5× above —
`d802cb8`/`c92b895` and `4ffb536`.

`GPU::matvec_s()` comes from the same investigation: a matvec input gets a
power-of-two scale from its own maximum before it is uploaded, because this
model's conv gate output at the start of a sequence is order 1e-4 and the q16
grid (step 1/256) sent it to zero.  Layer-by-layer agreement with the float32
reference went from 6–11% to 0.2–1.4%; MiniMind3's PPL is bit-identical with the
change, because for well-scaled activations it is a no-op.

## A translation fine-tune of the same architecture (LFM2-350M-ENJP-MT)

Liquid AI ships one official MT fine-tune in this family: **LFM2-350M-ENJP-MT**
(EN <-> JA, bi-directional, 16 layers = 10 conv + 6 attention, FFN 4608,
vocab 64400, license lfm1.0).  There is no translation-tuned LFM2.5-230M -- the
230M fine-tunes on the Hub are community re-tunes (heretic/abliterated, ECE,
agent, and quantisations of the official weights), plus a Chinese
continued-pretraining variant.  **There is no 230M thinking checkpoint**: the
Hub's LFM2.5 thinking model is 1.2B (`LiquidAI/LFM2.5-1.2B-Thinking`, checked
against the Hub API on 2026-11-17), so `--thinking` has nothing to switch on at
this size.  The 350M model is the closest thing, so it was
packed and run to answer two questions: does a real MT fine-tune work on this
engine, and what does it cost.

Building it (2026-11-12, Iris Xe):

```bash
# 1. source: HF directory (config.json + model.safetensors + tokenizer.json +
#    chat_template.jinja).  676 MB bf16.
# 2. tokenizer blob from tokenizer.json, not from the vocab alone
python3 engine/tools/make_tok.py --input /tmp/lfm-mt/hf \
  --output /tmp/lfm-mt/lfm2-350m-enjp.tok
# 3. pack q4; the template and the specials are NOT defaulted correctly for
#    this model -- see the two traps below
python3 engine/tools/mmcf_pack.py --in /tmp/lfm-mt/hf --quant q4 --seq 512 \
  --tok /tmp/lfm-mt/lfm2-350m-enjp.tok \
  --out /tmp/lfm-mt/lfm2-350m-enjp-mt.q4.mmcf --name lfm2-350m-enjp-mt \
  --template chatml --chat --chat-template /tmp/lfm-mt/hf/chat_template.jinja \
  --system 'You are a helpful assistant.' \
  --bos 1 --eos 7 --stop 7 --add-bos 0 --add-eos 0 --verify
```

Two packing traps, both found the hard way (a container that loads and emits
garbage):

1. **`block_auto_adjust_ff_dim`**: `config.json` says `intermediate_size: 6656`,
   the tensors are `w1 [4608, 1024]`.  The container's `hidden` is what the
   engine slices the FFN with, so the config value produced a container that
   loaded and output noise.  `mmcf_hf.load_lfm2` now takes the width from the
   tensors, prints the adjustment, and checks `w3`.
2. **The template is not in `tokenizer_config.json`** (it is a separate
   `chat_template.jinja`), and the packer defaulted `--bos` to -1 for
   `--template chatml`.  Without the template the engine fell back to a builtin
   one and dropped the `{{- bos_token -}}` prefix: the same garbage.  Pass
   `--chat-template` and the explicit specials above.

The engine needed one capacity change: the FFN is split into exactly **two**
chunks, and the guard was a literal 4096.  The real ceiling is 2x the driver's
GL target width, so `Model::split_ffn` now takes `gpu.max_target_dim()`:
unchanged on VC4 (2048 -> 4096), and on Xe the 4608 hidden runs as two
2304-wide chunks.  `scripts/regression.sh` still ACCEPTs with the gate's pins
unchanged (`docs/benchmarks.md`) -- the change only relaxes a refusal.

Numbers, 9 short sentences (5 ja->en, 4 en->ja; greedy; chrF against one
reference translation, the same metric as [evaluation.md](evaluation.md)):

| what | path | mean chrF |
|---|---|---:|
| LFM2-350M-ENJP-MT **i16**, this engine | serial (`GPU_LAYER=0`) | **0.630** |
| LFM2-350M-ENJP-MT **q4**, this engine | serial (`GPU_LAYER=0`) | 0.457 |
| LFM2-350M-ENJP-MT **q8**, this engine | serial (`GPU_LAYER=0`) | 0.456 |
| LFM2-350M-ENJP-MT **q4**, this engine | fused (`GPU_LAYER=1`) | 0.559 |
| LFM2-350M-ENJP-MT **q8**, this engine | fused (`GPU_LAYER=1`) | 0.525 |
| LFM2-350M-ENJP-MT **i16**, this engine | fused (`GPU_LAYER=1`) | 0.491 |
| the vendor `Q4_0` GGUF, llama.cpp b12128, same prompts/system | llama.cpp | **0.675** |
| LFM2.5-230M base q4, this engine (control) | fused | 0.419 |

Both loops are correct for every precision since the gap-8 fixes of 2026-11-12.
The fused/serial split is not uniform (q4 0.56/0.46, q8 0.53/0.46, i16 0.49/0.63)
and nine sentences move by ~0.08, so read it as "either loop works, i16 prefers
the serial one" -- the fused loop still lacks the per-tensor activation scale of
gap 4, which costs i16 the most.

Nine sentences is a coarse probe (a single sentence moves the mean by up to
~0.08), so read this table as two effects: **precision matters** (i16 0.630 /
0.491 against q4 0.46-0.56) and **the loop matters** (i16 serial 0.630 against
fused 0.491; the q4 serial/fused spread is inside the noise).

Timing (Xe, `SEQ=512 GPU_LAYER=1 KV=q16`, q4; 2026-11-13): prefill 1.79 s for a
~60-token prompt, decode **33.2 ms/token** (about 30 tok/s).  On the Pi this
would be ~1.3-1.5 s/token, i.e. not interactive.

Samples (greedy): en->ja `The meeting starts at three.` -> 「会議は3時に始まります。」
(exact); ja->en 「この商品は在庫切れです。」 -> "This product is out of stock."
(exact); longer or idiomatic sentences degrade visibly, exactly as the model
card's "open areas" section warns.

Open: the 0.12 chrF gap to llama.cpp on the same vendor weights.  Candidates
are our q4 (group-32) against the vendor's Q4_0, and the engine's q16
activation grid -- LFM2 containers are packed **without** metadata key 15
(per-layer FFN hidden scale), because the LFM2 rail calibration only covers the
residual stream.  The i16 container is the A/B that separates them: if i16
matches the vendor number the gap is quantization, otherwise it is the
activation format.  The i16 pack is 770 MB and needs a free `/tmp`.

## The chat template

The container carries the vendor template byte for byte (4762 B) — compare it
with the GGUF's copy with

```bash
# the container's copy
python3 engine/tools/mmcf_dump.py models/lfm2.5-230m/qad/lfm2.5.qad.q4.mmcf \
  --template 2>/dev/null > /tmp/tmpl_container.jinja
# the vendor's copy, out of the GGUF key block
python3 - > /tmp/tmpl_gguf.jinja <<'EOF'
import struct, sys
b = open('models/lfm2.5-230m/LFM2.5-230M-QAD-Q4_0.gguf', 'rb').read(); o = 0
def take(n):
    global o
    v = b[o:o+n]; o += n; return v
def u32(): return struct.unpack('<I', take(4))[0]
def u64(): return struct.unpack('<Q', take(8))[0]
def s(): n = u64(); return take(n).decode()
def val(t):
    if t in (0, 1, 7): return take(1)[0]
    if t == 2: return struct.unpack('<H', take(2))[0]
    if t == 3: return struct.unpack('<h', take(2))[0]
    if t == 4: return struct.unpack('<I', take(4))[0]
    if t == 5: return struct.unpack('<i', take(4))[0]
    if t == 6: return struct.unpack('<f', take(4))[0]
    if t == 8: return s()
    if t == 9:
        at, n = u32(), u64(); return [val(at) for _ in range(n)]
    if t == 10: return u64()
    if t == 11: return struct.unpack('<q', take(8))[0]
    if t == 12: return struct.unpack('<d', take(8))[0]
    raise SystemExit('value type %d' % t)
take(4); u32(); nt = u64(); nkv = u64()
for _ in range(nkv):
    k = s(); v = val(u32())
    if k == 'tokenizer.chat_template': sys.stdout.write(v)   # no trailing newline
EOF
cmp /tmp/tmpl_container.jinja /tmp/tmpl_gguf.jinja && echo identical
```

What was verified on 2026-11-11:

* **renders** — six cases (plain, no system, tools, multi-turn, a `<think>`
  block in history, a tool round-trip) render **byte-identically** to real
  Jinja2, once the `{% generation %}` tag (a llama.cpp extension upstream Jinja2
  lacks) is registered as a no-op and a missing key is allowed to be nil (the
  vendor template does `message.thinking or …` on maps that may not have it).
* **token ids** — the same six cases produce the **same ids** as llama.cpp's
  `/apply-template` + `/tokenize`: 31/31, 16/16, 110/110, 52/52, 140/140.  The
  `<think>` case differs by design: llama.cpp enables `preserve_thinking` by
  default (it detects the variable), this engine keeps the template's own
  default (`false`) unless a message carries reasoning or `--thinking` is
  given.
* `tojson` spacing matches: llama.cpp's filter uses Python's `", "` / `": "`
  separators, and so does the vendored copy.

The tool form the model was trained on is the template's: tools are appended to
the **system** message as `List of tools: [<json>, …]`, and the model answers
`<|tool_call_start|>[name(arg="value"), …]<|tool_call_end|>`.  Both the parsing
and the object-shaped `arguments` that the template's `func_args.items()` needs
are described in [`deterministic-tools.md`](deterministic-tools.md).

## Known gaps

| # | what | status |
|---|---|---|
| 1 | **prompt longer than `SEQ` corrupts the heap** — prints `[context full]` then aborts at exit (`corrupted size vs. prev_size`); pre-existing at `d802cb8`, most likely the pair prefill writing rows `pos, pos+1` | not fixed; treat `SEQ` as a hard prompt limit |
| 2 | **i16 container + fused path is wrong**: PPL 1.4e7 against 15.97 on the serial path; pre-existing at `f22bb76` | not fixed; the i16 container is serial-only |
| 3 | **tokenizer splits digit runs differently** from llama.cpp (`6789` → `6`+`789` here, `678`+`9` there, because `tokenizer.ggml.pre = lfm2` means the llama-3 pre-tokenizer with `\p{N}{1,3}`); prose is identical (334/335 ids on the PPL corpus), 5 of 20 probe strings differ | not fixed; matters for arithmetic prompts |
| 4 | **the fused path's I16_2 targets have no per-tensor scale** (`matvec_s` is serial-only), so the board's fused quality is 3.7% behind its own serial path | next step |
| 5 | ~~`--ppl` degrades window by window~~ — **was our metric, not the engine**: a window that starts mid-text is cold and costs ~1.8 nats/token (f32 3.80 against 5.61 on the same text), and llama.cpp's chunked number is a full-context estimate.  `--ppl` now warms each window up (`PPL_STRIDE=0` for the old behaviour) | fixed 2026-11-12 in `--ppl`; correction and numbers in `benchmarks.md` |
| 6 | **`--thinking` is plumbed but unobserved** — the model did not emit `<think>` in three probes; an unclosed `<think>` is kept as text.  **Why (2026-11-17):** no 230M thinking checkpoint exists (the Hub's is 1.2B), and neither vendor template opens the block — a thinking checkpoint emits `<think>` itself as its first tokens.  `--thinking` prefils a block this checkpoint was never trained to fill, and the engine also wires it to the vendor's *different* `preserve_thinking` variable (`chattmpl.cpp:66`), so the flag means two things at once | plumbed; needs the 1.2B-Thinking container to test |
| 7 | ~~q8 LFM2 containers die in `matvec_q8_pair_logits: rows=0 cols=0`~~ — the **pair prefill called `attention_block` for conv layers**, which carry no qkv.  `pair_ok()` now refuses a hybrid model (there is no conv pair kernel); the q8 container itself is correct there.  `PREFILL_2D` gives the conv block its own 2D form instead (2026-12-06, [`prefill-batching.md`](prefill-batching.md)) while the later-retired `PREFILL_BATCH` always refused a hybrid | fixed 2026-11-12 |
| 8 | ~~the fused layer loop (`GPU_LAYER=1`) was wrong for hybrid q8 and i16~~ — two independent bugs, both fixed 2026-11-12.  **(a) i16**: `res_pack_` was decided from `wo[0]`, and a hybrid model's layer 0 is a conv layer with an empty `wo` whose type defaults to INT8, so the i16 container got the packed I16_2 residual while its i16 add kernels wrote one q16 per texel -- every hidden state read back as 0.996 constants.  **(b) q8**: `matvec_q8`'s I16_2 fast path encoded its result as unsigned-then-biased (+65536 for a negative sum before adding 2^23), so **every negative matvec output came back 256 too large**; the conv block is the only user of that non-pair q8 path, which is why dense q8 models never showed it.  Evidence per stage: conv `gated` 55.98/127.99 against the CPU reference 0.07; after the fix it matches to the last q16 step.  Both hybrid containers now run either loop; the shader-hash file was re-baselined for the one changed program (`matvec_q8_6400x768_i16_2`, 839 -> 748 B) and the dense PPL pins did not move | fixed 2026-11-12 |

## Measuring it

```bash
cd engine
# the number that decides: PPL with the BOS; `windows=1` when the corpus is shorter than SEQ
MODEL=../models/lfm2.5-230m/qad/lfm2.5.qad.q4.mmcf SEQ=512 GPU_LAYER=0 \
  ./engine_mm3 --ppl data/ppl_test.txt          # "PPL <n> ... windows=1"
# per-token NLL, for "is the gap a few catastrophes or a uniform offset"
MODEL=... SEQ=512 GPU_LAYER=0 PPL_DUMP=/tmp/nll.txt ./engine_mm3 --ppl ...
# a file longer than SEQ is scored window by window: `stride=` (default SEQ/2)
# says how many tokens of each window are scored after the warm-up prefix.
# PPL_STRIDE=0 restores the pre-2026-11-12 cold windows; never compare the two.
MODEL=... SEQ=512 GPU_LAYER=0 ./engine_mm3 --ppl /tmp/long.md   # "PPL <n> ... windows=4 span=512 stride=256"

# the float32 reference, from the same safetensors
python3 models/lfm2.5-230m/probe_logits.py --ids "1 6 24131 708 ..." --top 8
# residual amplitudes / whether the q16 rail is enough
python3 models/lfm2.5-230m/probe_residuals.py

# what llama.cpp does with the same weights -- only if the local reference
# build is present (refs/ is gitignored: prebuilt llama.cpp b12283 + the
# comparison scripts, see refs/llamacpp/README.md)
refs/llamacpp/bin/b12283-cpu/llama-perplexity \
  -m models/lfm2.5-230m/LFM2.5-230M-QAD-Q4_0.gguf -f docs/engine-internals.md -c 512 -t 8
```

For a byte-level bisect of *where* the engine diverges from the reference:
`STAGE_DUMP=1 HIDDEN_DUMP=1 DUMP_F32=1` (plus `ACT_CPU=f32` to take the fixed-point
stores out of the picture) gives one row per layer, position and stage, which is
how the conv-gate problem was localised; on the GPU side the fused path has
`CONV_DEBUG=1` instead.  [`test-hooks.md`](test-hooks.md) lists every switch, and
`refs/llamacpp/scripts/bisect_stages.py` (local, gitignored) is the reader for
that dump.

## Where a token goes on the board

Pi Zero, `GPU_LAYER=1 KV=q16 SEQ=512` (2026-12-02), PPL **19.9663** (nll 2.9940, 334 tokens),
greedy `The capital of France is Paris.`, and `--gen 32` five times:
551.54 / 545.79 / 561.61 / 559.40 / 594.17 ms a token, median **559.40**, min
545.79.  The laptop at the same SEQ reads 19.4016, so the machine costs 2.9%.

**536 ms of that is the step; the rest is turn overhead.**  `TIMING` measures
559 because it includes ~4.3 ms of sampler, tokenizer and text after `step()`.

    wall 536.2 = frag 466.4 (87.0%) + CPU/round trip 69.8 (13.0%)
    frag       = exec 326.1 (60.8%) + idle 35.7 (6.7%) + stall 104.6 (19.5%)

MiniMind3 is 74.3% frag and 25.7% CPU, so **this model is GPU-bound** and the
draw-cutting levers that paid there are worth less here.  What scales with the
model: weight bytes 2.0x, draws 1.93x (260 against 135), exec 3.27x, fragment
time 3.41x, stall 4.49x, CPU round trip 1.47x.

| stage | frag | exec | class |
|---|---:|---:|---|
| head (42 tiles) | 119.1 | 94.3 | **fetch-bound** |
| ffn gate | 107.8 | 79.6 | TMU-latency (20% stall) |
| w2 | 101.0 | 51.9 | TMU-latency (37% stall) |
| conv (8 layers) | 80.0 | 60.6 | issue-bound |
| attention (6 layers) | 34.3 | 28.1 | issue-bound |

### The head is bandwidth, and it is the floor

64402 rows tiled 42 times, **65.9 MB of weights a token at 553 MB/s = ~120 ms**
(the board's measured fetch ceiling is 0.8-1.0 GB/s).  QPU idle inside those
draws is 0.25 ms of 119, and each tile samples a *different* weight texture, so
neither a viewport merge nor a bigger-tile repack can pay: 2048-row tiles would
give 32 jobs, ~7 ms of CPU and 0 ms of GPU.  qkv never pairs on this model --
`QKV_PAIR=1` leaves the formats line at `qkv_pair 0` and the draw count at 260,
because the pair kernel is INT8/T3 only -- so the q4 qkv is unpaired at every
geometry.

### Three things measured and closed

- **The 210 ms "outside" is 57% the head's `glFinish`** (119.8 ms waiting on
  42 tiles that are still shading), plus **71.5 ms from the conv block's three
  elementwise draws** (issued with raw `glDrawArrays`, so they are in no scope
  and their exposure is the *dependency*, not the accounting), 6.9 ms of logits
  read-back and 11.9 ms of embedding/bind.  Routing the conv draws through
  `draw_tri` moves the `draw` column and **not the wall** -- do not "fix" it
  for speed.
- **`PROG_CACHE`** (off by default): the logits selector regenerates the whole
  GLSL and hashes it on every one of the 42 tiles, 0.5-0.7 ms a tile,
  **27.4 -> 2.9 ms of CPU a token**, bit-exact, 5 of 5 arms.  The wall does not
  move because it hides under the head's fragment time; it is worth keeping only
  as a preview of what a CPU-bound configuration would need.
- **The w2/wo stall is the TMU result latency of the X and W fetches**, and
  scheduling cannot cut it: 15 of 16 loads have a load-to-use distance of **one
  instruction**, and the driver had already hoisted the residual fetch 56
  instructions ahead.  Hoisting the residual in source loses 3% of fragment time;
  prefetching the next group's P pair loses 2%; hoisting the loop-invariant
  uniforms shortens the text by 0.4% and moves neither exec nor stall.  Cutting
  it needs **fewer fetches per MAC**, which is the structural change the missing
  MRT refuses (see the four-row result in benchmarks.md).

### The conv block, kernel by kernel

Per layer on the board (2026-12-02, ms): in_proj
is three 1280-row draws at **3.55 / 3.94 / 3.94** (frag 2.26 each), out_proj
**4.76** (frag 3.03), and the three elementwise passes -- the `B*x` gate
multiply, the 3-tap convolution and the `C*conv` multiply -- are **1.59 / 1.48 /
1.54 with a fragment time of 0.06 each**.  Eight layers: wall 166.4, frag 80.0,
exec 60.6, idle 9.3, stall 10.0.

**That per-draw split has no reproduction command in the tree.**  It was taken
with a `CONV_PROF=1` that `ffb4a84` named in the document and never
implemented; `LAYER_PROFILE=1 PERFCNT=1` marks the conv block as one stage
(`mark("conv", layer)` in `session.cpp`) and cannot separate its six draws.
The stage totals are reproducible, the split is not.

That 0.06 ms of work against 1.5 ms of wall is the whole story of the block:
the three elementwise passes are **pure latency**, not arithmetic, which is why
`CONV_SKIP` removed 79.4 ms of wall by removing 80 ms of fragment time -- they
are almost entirely exposed.

**Folding one of them was tried and is not a win (2026-12-02).**  `CONV_FOLD` moved the
`C*conv` multiply into the convolution's own draw (a fifth sampler, so the
separate draw disappears): draws 260 -> 252, the conv stage 7 -> 6 draws, frag
10.0 unchanged, exec 7.57 unchanged, and the wall A/B read 537.5 / 539.8 / 564.7
against 535.1 / 541.0 / 635.4 -- no resolvable change.  The board PPL moved
19.9663 -> 19.4311 while the laptop stayed at 19.4016 exactly, so the fold is
bit-identical on the Intel path and a rail change on VC4.  A numerics change
with no time against it is not worth a switch, so the code was reverted and only
this measurement is kept.

At 0.06 ms of fragment time a pass, the conv block's elementwise work is below
anything this project can measure end to end; what costs is the **in_proj and
out_proj matvecs** (7.49 and 4.76 ms a layer), and they are the same
fetch-latency-bound shape as qkv.
