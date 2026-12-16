# Container & Python toolchain (`engine/tools/`)

Rules and tool inventory for MMCF packing, inspection, tokenizers, and numpy reference passes. Global rules live in [`../../AGENTS.md`](../../AGENTS.md).

## Tool inventory

| Tool | Use it when |
|---|---|
| `mmcf_pack.py` | Converting an HF dir (safetensors + config), torch zip, bare pickle, `{model,cfg}` `.pt`, or legacy checkpoint into MMCF |
| `mmcf_format.py` | Single layout/CRC/dtype/TLV definition; cross-checked against `engine/src/core/model.cpp` by [`test_mmcf_format.py`](../gate/test_mmcf_format.py) |
| `adapter_format.py` | Single stdlib definition of the MMAD v1 adapter layout (header, metadata, records, CRC/content hash); cross-checked against `engine/src/core/adapter.cpp` by [`test_mmad_format.py`](../gate/test_mmad_format.py) |
| `mmad_pack.py` | Packing an MMAD v1 adapter from RWKV-PEFT state (`.npz`/`.pth`), an MMKV v6 state snapshot (`--from-mmkv`) or a HF PEFT LoRA directory |
| `mmad_dump.py` | Inspecting an MMAD v1 adapter (`--tensors`, `--values`, `--check` verifies CRCs and content hash) |
| `mmcf_dump.py` | Inspecting all container metadata & tensor tables (`--check` verifies CRCs) before blaming the engine |
| `store_audit.py` | Auditing `models/` containers, sources, and derived leftovers (`--check` verifies CRCs) |
| `mmcf_requant_q8.py` | Rebuilding q8 matrices from an i16 sibling (`--clip P` percentile scale) |
| `ref_forward.py` | Numpy f32 reference forward over HF safetensors to isolate conversion/tokenizer vs engine bugs |
| `ref_forward_pth.py` | Numpy reference for `{model,cfg}` torch zips (`--arch bicross\|swiglu`, `--logits-out`, `--stats`) |
| `ref_encdec.py` | Encoder-decoder (v5 Marian) f32 reference forward and `--tokenize` oracle |
| `check_pack_encdec.py` | v5 pack acceptance (dequantized f32 exactness, q8 correlation, step-0 argmax match) |
| `pth_reader.py` / `pth_legacy.py` | Loading torch zip / pre-1.6 bare-pickle `.bin` checkpoints without importing torch |
| `mmcf_bicross.py` | Loader for BiCrossGate FFN (`q`/`gate_proj`, metadata key 23) dispatched by `mmcf_pack.py --in <file>.pt` |
| `make_tok.py` | Building `.tok` blobs from HF `tokenizer.json` (BPE/SentencePiece, added tokens mapped to exact ids, deduped bytes) |
| `make_tok_spm.py` / `_byte.py` / `_flat.py` | `.tok` builders for SentencePiece unigram (key 10 byte 3), pure byte vocabs (`<0xNN>`), and flat longest-match vocabs (`--tok-greedy`, key 10 byte 4) |

## Python runtime contract

- Numpy-importing tools (`mmcf_pack.py`, `mmcf_hf.py`, `mmad_pack.py`, `ref_*.py`, `mmcf_requant_q8.py`, `pth_*.py`) run via `uv run engine/tools/...` (`pyproject.toml` + `uv.lock`; `.venv/`). Under sandboxes where `~/.cache/uv` is read-only, set `UV_CACHE_DIR=$PWD/.uv-cache`.
- **`mmcf_format.py`, `mmcf_dump.py`, `adapter_format.py`, `mmad_dump.py`, `make_tok.py`, `engine/gate/`, and `server/` must stay stdlib-only** so bare `python3` runs them on the board and in `make check`.

## Container packing rules

- **MMCF is the only engine input** (v2 dense, v3 MoE, v4 RWKV-7, v5 encoder-decoder). Check containers with [`test_mmcf_format.py`](../gate/test_mmcf_format.py).
- **MoE (v3)** supports only `Qwen3MoeForCausalLM` with top-1 normalised gate, no shared expert, all layers sparse (other MoE layouts are refused by name at pack time).
- **Never quantize Q4 from q8**: always quantize from F16/BF16 safetensors or I16.
- **BitCPM pack constant**: `k = 1/scale_emb` keeps the tied head in range (`k = 1` destroys it).
- **Rail calibration**: `mmcf_pack.py` defaults `--res auto` (key 12) and `--rms-store auto` (key 19), writes FFN hidden scale key 15, and refuses residuals `> 4x` the rail (`--allow-over-rail` overrides, pointing to `models/README.md` for `supra2-100M`).
- **The completion BOS is stated, never guessed**: a `--chat` container whose vocabulary has `<|im_start|>` is refused unless `--bos` says what `--prompt` / `--ppl` start on (`--bos <im_start> --add-bos 0` when the model was trained with the marker, `--bos -1` when raw text is right — MNN-Pocket measured both and keeps `-1`).  The `--template minimind3` derivation (`bos = <|im_start|>`) still counts as stated.

Canonical dense & MoE pack commands:

```bash
python3 engine/tools/mmcf_pack.py --in models/minimind3 \
  --quant q8 --seq 256 --tok models/minimind3/minimind3.tok \
  --out models/minimind3/minimind3.q8.mmcf --name minimind3 --template minimind3 \
  --chat --chat-template minimind3/chat_template.jinja --verify

python3 engine/tools/mmcf_pack.py --in models/minimind3-moe \
  --quant q4 --seq 768 --tok models/minimind3-moe/minimind3-moe.tok \
  --out models/minimind3-moe/minimind3-moe.q4.mmcf --name minimind3-moe --template minimind3 \
  --chat --chat-template models/minimind3-moe/chat_template.jinja --rms-eps 1e-6 --verify
```
