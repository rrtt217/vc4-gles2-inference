# Models

Central local workbench for model artifacts used by this repository. Model weights, containers, tokenizers, KV caches, and logs are ignored by [`.gitignore`](../.gitignore); only this README is tracked.

## Keeping the store

**The engine loads `.mmcf` only** (v2 dense, v3 MoE, v4 RWKV-7, v5 encoder-decoder). Alongside verified `.mmcf` containers, keep small inputs required to repack (`config.json`, `tokenizer.json`, `*.tok`, `*.jinja`).

- **Delete redundant containers** when another container supersedes them or no script, benchmark, or deploy list references them.
- **Delete re-downloadable source payloads** (`*.safetensors`, `*.bin`, `*.pth`, `*.gguf`) and intermediate checkpoints (`*.i16`, `*.q8`, `*.q4`) once their containers are verified, unless the source is the only local copy (`minimind2-small.i16`) or actively needed (`minimind3/model.safetensors`).
- **Local store purges do not require Git commits.** Audit what is present and verify all CRCs with:

```bash
python3 engine/tools/store_audit.py --check
python3 engine/gate/test_mmcf_format.py
```

## Store layout

```text
models/
  minimind3/           Qwen3-style 64M, default chat & regression model
  minimind3-moe/       Qwen3-MoE 198M-A64M (container v3, 4 experts, top-1)
  minimind2-small...   under llama2c/ (minimind2-small.i16 is the local source)
  llama2c/             TinyStories 15M/42M/260K + TinyChat15M + minimind2-small
  lfm2.5-230m/         LFM2.5-230M hybrid (8 conv + 6 attention layers)
  bitcpm-0.5b/         BitCPM-CANN-0.5B ternary (t3, key 18 rope table)
  miniyuanyuan/        MiniYuanYuan BiCrossGate FFN (key 23)
  rwkv7/packed/        RWKV-7 G1d 0.1B (container v4)
  opus-mt-en-zh/       Marian 6+6 EN->ZH encoder-decoder (container v5)
  minecraft-en-zh/     Marian EN->ZH domain fine-tune (container v5)
  smollm2-135m/        SmolLM2-135M (requires --res q24 and RMS_STORE=f32)
  feng30m/             Feng-30M Qwen3-shaped (11 layers)
  tinybrainbot/        TinyBrainBot-100M-v5.1-Instruct
  supra2/, supra2-medium/  Supra2 100M & Medium Instruct configs/containers
  t5-small/, void1/    Upstream configs/tokenizers kept for conversion tools
```

## Packing & source notes

Rebuild MiniMind3 artifacts (i16, q8, q4 containers) from the repository root:

```bash
minimind3/convert.sh
```

Notes:
- `minimind3/tokenizer.json` is gitignored; fetch it into `minimind3/` before rebuilding `minimind3.tok`.
- `minimind2-small.i16` is the only local source for `minimind2-small`; legacy `Q8M1` sources carry no RoPE fields, so packing them requires `--theta 1000000 --rope-half`. Never quantize q4 from q8.
- `stories260K.bin` uses `tok512.bin` when converting with legacy tools.
- `llama2.c` `.bin` checkpoints pack directly via `mmcf_pack.py --quant i16|q8` (small TinyStories models lose coherence at q8).
- Full pack commands and per-architecture details live in [`docs/checkpoint-container.md`](../docs/checkpoint-container.md), [`docs/model-formats.md`](../docs/model-formats.md), and each model's page in [`docs/README.md`](../docs/README.md).

## Known model limits

### supra2-100M (`supra2/`)

Tokenizes and converts cleanly (`templates/supra2.jinja`, Qwen3 `transformers 5` nested `rope_parameters`), but the residual reaches ~2300 at layer 4 (~18x the q16 ±128 rail). The default q16 path saturates, and even `GPU_LAYER=0` diverges from an independent float32 reference (`supra2-medium/` stays within rail and matches float32). Packing overrides require `--res q24` or `--allow-over-rail` (see [`docs/model-formats.md`](../docs/model-formats.md)).

### SmolLM2-135M

Needs `--res q24` at pack time and `RMS_STORE=f32` at runtime (`sum(x^2)` saturates 24-bit rms partial sums at 2048). See [`docs/smollm2-135m.md`](../docs/smollm2-135m.md) for isolation numbers and the open Pi-vs-Xe divergence.

### TinyBrainBot-100M

Use `q4` or `i16` (`q8` runtime path is broken). Because near-tie sampling falls into repetition under greedy decoding, run with `--temp 0.4 --topp 0.9 --repeat-penalty 1.15 --no-repeat-ngram 4`.
