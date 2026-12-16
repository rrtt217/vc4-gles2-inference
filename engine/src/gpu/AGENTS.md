# GPU backend (`engine/src/gpu/`)

Rules for agents changing the GLES2/EGL host layer (`gpu/` and `core/session*.cpp` GPU execution). Global rules, build commands, and the debugging map live in [`../../../AGENTS.md`](../../../AGENTS.md).

## Switching models without restarting (`/model PATH`)

`/model PATH` replaces weights, tokenizer, chat template, session targets, and conversation while preserving the GL context and compiled programs. `Model::probe()` validates chat capability from header/metadata *before* releasing anything. Keep these three rules (evidence in [`docs/swap-drift.md`](../../../docs/swap-drift.md)):

1. **Repeat every post-load step.** `prepare_model()` (FFN split, hidden scale, quantisation) must run before upload for both startup and `/model`; skipping it silently runs unsplit weights.
2. **A program key is not a program text.** `x_prog(key, src)` caches by kernel name and validates the shader hash (`prog_key_hash_`) on every hit; otherwise the second model runs the first model's kernels.
3. **Release and reset every GPU-owned resource.** Adding a `Target` member to `gpu.h` requires clearing it in `reset_targets()` — enforced by [`engine/gate/check_target_reset.sh`](../../gate/check_target_reset.sh).

**No capacity pre-check, deliberately.** `CmaFree` reports page-cache-movable estimates rather than what a new GL scene can allocate (and desktops have no CMA). Attempt the upload and handle allocation failure there. Acceptance is [`engine/scripts/swap_matrix.py`](../../scripts/swap_matrix.py).

## Hardware & layout invariants

- **Draw cap**: `kDrawCap = 1024` in `gpu_internal.h`; keep all strip draw loops in `gpu/*.cpp` free of bare `1024` literals ([`engine/gate/check_draw_cap.sh`](../../gate/check_draw_cap.sh)). Keep `gpu_internal.h` private to `engine/src/gpu/`.
- **CMA budget**: `CmaTotal` is the hard ceiling; `CmaFree` is noise (measured deltas fluctuate even across identical uploads). Stop other GPU clients (server/benchmarks) before running on Pi Zero; CMA is single-client.
- **Projection vs residual layouts**: `proj_fmt_` (`PROJ`, default `I24_1`) and `res_fmt_` (`RES`) are independent textures — never merge q4 draw and q4 residual-add encodings (`qkv` pair kernel packing is the deliberate exception).
- **FFN split**: `split_ffn()` splits hidden width in at most **2** chunks (slots in shaders); widths above `2 * chunk_limit` (4096 on VC4, 2048 target width) are refused by name. q4 slicing must copy block scale/min and repack nibbles.
- **MoE (v3)**: top-1 normalised gate only, no shared expert, every layer sparse and all experts resident. Routing reads back router logits per layer/token; pair prefill refuses v3 because two positions route independently.
- **Numerical rails**: rms 24-bit partial sums saturate at `2048` (`dim/32 * peak^2`; `RMS_STORE=f32` avoids truncation); residual stream rails at ±128 (`--res q24` at pack time for wider models).
- **CPU weights & caches**: CPU weights are borrowed from checkpoint mapping (`MODEL_BORROW=0` copies; `KEEP_CPU_WEIGHTS=1` debug only). Pi and desktop do not produce byte-identical KV disk caches; always build prefix caches on the target machine with matching `KV` / `KV_GRID`.

## Measurement & regression rules

- **Same-path A/B only**: Two binaries add variance that hides 1 ms effects; A/B via environment switches inside one binary with [`engine/scripts/bench_ab.sh`](../../scripts/bench_ab.sh). The fp32 reference from [`engine/tools/ref_stages.py`](../../tools/ref_stages.py) compared with `STAGE_DUMP` is a diagnostic lead, never a pass/fail defect.
- **Verify reverts by hash**: Keeping a uniform set to an old constant is not equivalent to restoring a GLSL literal (driver folding differs). Verify reverts with `STAGE_DUMP` hashes and `PPL`.
- **Decode is the stable metric; prefill is noisy** on Pi (SD card / background load). Never compare Pi vs Xe runs, never compare PPL across different `SEQ` values, and never compare cold windows (`PPL_STRIDE=0`) against default warmed windows (`PPL_STRIDE=SEQ/2`).
- **Golden string is a tripwire; PPL is the gate**: [`engine/scripts/regression.sh`](../../scripts/regression.sh) enforces pinned expected strings (`--rebaseline` prints machine pins; `ALLOW_UNPINNED=1` skips) plus determinism, second-prompt behaviour, and PPL.
- **Match engine geometry in probes**: Simplified probes mis-price multi-fetch and tile/ZS costs; per-draw time is a sum of named terms ([`draw_model_probe.cpp`](../../probes/draw_model_probe.cpp)), not one constant. Commit measured experimental paths off by default.

## Canonical smoke commands

Run from `engine/` (always pin `--system`; also verify omitting `--system` matches container metadata):

```bash
# q8
MODEL=../models/minimind3/minimind3.q8.mmcf KV=q16 \
  ./engine_mm3 --chat --system "You are a helpful assistant." \
  --prompt "用一句话介绍你自己。" --gen 16 --greedy

# offline q4 (do not set Q4_WEIGHTS)
MODEL=../models/minimind3/minimind3.q4.mmcf KV=q16 \
  ./engine_mm3 --chat --system "You are a helpful assistant." \
  --prompt "用一句话介绍你自己。" --gen 16 --greedy
```
