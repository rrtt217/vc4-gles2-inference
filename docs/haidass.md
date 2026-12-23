# Haidass 2.0 (Translate-143M & Chat-146M-zh)

Both `DALabCommunity/Haidass-Translate2.0-143M` (F32 safetensors) and
`DALabCommunity/Haidass-Chat-2.0-146M-zh` (BF16 safetensors) share the
31-layer `HaidassForCausalLM` architecture (`model_type: "haidass"`). It adds
five features on top of a dense SwiGLU transformer: Canon causal depthwise
conv on raw QKV, partial NeoX RoPE (32 of 64 dims), first-layer value
residual, per-head attention sigmoid gate, and an exact sorted-key N-gram
lookup table injected before layer 2.

| | |
|---|---|
| Container | MMCF v2, metadata key 25, tensor kinds `0x3F`–`0x48` ([`checkpoint-container.md`](checkpoint-container.md)) |
| Shape | 31 layers, `dim=512`, `hidden=1664`, `heads=8`, `kv_heads=8`, `head_dim=64`, `vocab=36864` (tied), `max_position_embeddings=2048`, `rms_norm_eps=1e-5`, `rope_theta=10000.0` |
| Canon conv | `canon_kernel=3`, `[1536, 3]` per layer on raw QKV before QK-Norm/RoPE/value residual |
| Partial RoPE | `partial_rope_frac=0.5`, `rope_dim=32` half-split on `[0..31]`, `[32..63]` unrotated after QK-Norm |
| Value residual | layer 0 writes post-canon V; layers 1–30 mix `value_mix[0]*v + value_mix[1]*v_first` |
| Head gate | `w_gate` `[8, 512]` (i16), `sigmoid(w_gate(x))` from pre-attn RMSNorm applied per head before `o_proj` |
| N-gram table | `234376 x 64` (q8 signed `q8i8` + f32 row scale, ~18.7 MiB with lookup arrays), `oov=0`, `bi=210938`, `tri=23437`, `proj` `[512, 64]`, inserted before layer `2`; mmap-borrowed on CPU only |
| Tokenizer | byte-identical 36864-entry byte-level BPE (`.tok`, 524,224 B) |
| Template | ChatML via metadata key 9 Jinja template (omits empty system message) |
| Specials | `eos=0` (`<|endoftext|>`), `stop=36801` (`<|im_end|>`), `bos=-1`, `add_bos=0`, `pad=36802`, `<2zh>=36803`, `<2en>=36804` |
| Required rails | `--res q24` (key 12 = 1; Translate residual peak 469.8, Chat 158.0) and `RMS_STORE=f32` (key 19 = 1; lane sums reach 3.5e6 / 4.0e5 vs 2048 rail) |
| Default KV & score grid | `KV=bf16` when ES3 is available (`i24` fallback); `ATT_SCORE_GRID=256` (scores reach 30.5–35.4) |

## Containers

Both models pack from HuggingFace safetensors with `--head-dedup` and the
official ChatML Jinja template (which omits empty system messages).

| model | container | size | tensors | notes |
|---|---|---:|---:|---|
| Translate-143M q8 | `haidass-translate-2.0-143m.q8.mmcf` | 144.1 MiB | 233 | `qkv_pair 1`, `KV=bf16` default, `head_gate` fused into `qkv` |
| Translate-143M q4 | `haidass-translate-2.0-143m.q4.mmcf` | 104.2 MiB | 543 | `qkv_pair 1`, `KV=bf16` default, `head_gate` fused into `qkv` |
| Chat-146M-zh q8 | `haidass-chat-2.0-146m-zh.q8.mmcf` | 144.1 MiB | 233 | `qkv_pair 1`, `KV=bf16` default, `head_gate` fused into `qkv` |
| Chat-146M-zh q4 | `haidass-chat-2.0-146m-zh.q4.mmcf` | 104.2 MiB | 543 | `qkv_pair 1`, `KV=bf16` default, `head_gate` fused into `qkv` |

Pack command (Translate; for Chat swap the directory, output name, and pass `--chat-template` with the shipped template):

```bash
python3 engine/tools/make_tok.py --input models/haidass-translate-2.0-143m \
  --output models/haidass-translate-2.0-143m/haidass-translate-2.0-143m.tok

python3 engine/tools/mmcf_pack.py \
  --in models/haidass-translate-2.0-143m --quant q8 --seq 512 \
  --tok models/haidass-translate-2.0-143m/haidass-translate-2.0-143m.tok \
  --out models/haidass-translate-2.0-143m/haidass-translate-2.0-143m.q8.mmcf \
  --name haidass-translate-2.0-143m --template chatml --chat \
  --chat-template models/haidass-translate-2.0-143m/tokenizer_config.json \
  --bos -1 --add-bos 0 --eos 0 --stop 36801 --system "" --head-dedup --verify
```

`K_NGRAM_TABLE` (`0x43`) must remain signed `q8i8` in the container (never
XOR-biased to `q8u8`, because the CPU reads it directly like `T_EMB`).

## Run

No extra runtime switches are needed; key 12 (`res q24`), key 19 (`rms f32`),
and key 25 (Haidass defaults `KV=bf16` on ES3 and `ATT_SCORE_GRID=256`) are all
applied automatically.

```bash
# Translate EN -> ZH
engine/engine_mm3 --model models/haidass-translate-2.0-143m/haidass-translate-2.0-143m.q8.mmcf \
  --chat --prompt '<2zh>Good morning!' --gen 64 --greedy

# Translate ZH -> EN
engine/engine_mm3 --model models/haidass-translate-2.0-143m/haidass-translate-2.0-143m.q8.mmcf \
  --chat --prompt '<2en>今天天气真好，我们去公园散步吧。' --gen 64 --greedy

# Chat (single-turn or interactive REPL)
engine/engine_mm3 --model models/haidass-chat-2.0-146m-zh/haidass-chat-2.0-146m-zh.q8.mmcf \
  --chat --prompt '你好，请用一句话介绍一下你自己。' --gen 96 --greedy
```

Optional overrides: `PREFILL_2D=0` disables height-batched prefill, `KV=f32`
selects exact 32-bit KV cache, `QKV_PAIR=0` selects unpaired `I24_1` QKV (whose
Canon zero state clears to `g=128/255`), and `TOK_NO_PREFIX=1` disables the
dummy space prefix for raw non-chat `--prompt` oracle checks.

## Quality & Performance

Measured on Intel Iris Xe (2026-12-23, `ec9a68b`, `SEQ=512`, `KV=bf16` default,
`PREFILL_2D=8`, `RES_H2=1` bit-exact with `RES_H2=0`):

| model | container | FP32 oracle cos | Xe decode (ms/tok) | Xe 1 KiB slice PPL |
|---|---|---:|---:|---:|
| Translate-143M | q8 | `0.999722` (top-1 match) | `23.6`–`23.9` | `93.6522` (`en_prose.txt`, 192 tok) |
| Translate-143M | q4 | — | `24.7`–`24.8` | `91.5102` (`en_prose.txt`, 192 tok) |
| Chat-146M-zh | q8 | `0.999987` (top-1 match) | `23.4` | `11.2576` (`zh_prose.txt`, 327 tok) |
| Chat-146M-zh | q4 | — | `24.5` | `12.1463` (`zh_prose.txt`, 327 tok) |

Measured on Raspberry Pi Zero (VC4, 2026-12-23, `ec9a68b`, `SEQ=512`, `KV=bf16`
default, `--gen 16 --greedy`, `461` draws/tok):

| model | container | Pi decode (`RES_H2=1`) | Pi decode (`RES_H2=0`) | Pi 1 KiB slice PPL |
|---|---|---:|---:|---:|
| Chat-146M-zh | q8 | **`439.7` ms/tok** (`2.27 tok/s`) | `504.4` ms/tok | `11.2613` (`zh_prose.txt`, 327 tok) |
| Chat-146M-zh | q4 | **`484.8` ms/tok** (`2.06 tok/s`) | `546.5` ms/tok | `12.1473` (`zh_prose.txt`, 327 tok) |

`PREFILL_2D=0` and `PREFILL_2D=8` agree at `cos=1.000000` (identical top-1 and
logits). `KV=bf16` and `KV=f32` agree at `0.999722` vs `0.999709` (Translate)
and `0.999987` vs `0.999987` (Chat). On VC4, `KV=bf16` costs only ~`0.17 ms/L`
over `KV=q16` while preserving ~7% better Chat PPL (`11.26` vs `12.02`).

## Known gaps

| gap | status |
|---|---|
| MMKV disk prefix cache save | refused (`prefix_cache.cpp`) — Canon and N-gram rolling states are not serialized in MMKV yet |
| LoRA adapters | refused (`session.cpp`, `session_prefill2d.cpp`) |
| `/model` swap from a model with non-empty system prompt | `app.cpp` preserves the previous `system_prompt` when the target container stores `""`; run `/system ""` if swapping from MiniMind3 into Haidass |

## Measuring it

```bash
python3 engine/tools/mmcf_dump.py models/haidass-translate-2.0-143m/haidass-translate-2.0-143m.q8.mmcf --check
TIMING=1 engine/engine_mm3 --model models/haidass-chat-2.0-146m-zh/haidass-chat-2.0-146m-zh.q8.mmcf \
  --chat --prompt '你好，请用一句话介绍一下你自己。' --gen 96 --greedy
engine/engine_mm3 --model models/haidass-chat-2.0-146m-zh/haidass-chat-2.0-146m-zh.q8.mmcf \
  --ppl /tmp/zh_1k.txt
```
