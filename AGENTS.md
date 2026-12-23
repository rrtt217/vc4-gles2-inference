# AGENTS.md

## Scope and precedence

1. **The user's current, direct instruction.**
2. **Platform policy** (preset, approvals, sandbox). Never bypass approvals.
3. **`AGENTS.override.md`** (VLAB/Hermes copy; replaces this file entirely).
4. **`AGENTS.local.md`** (local machine paths, sysroots, SSH aliases, hardware pins).
5. **This file** and the scoped `AGENTS.md` files listed below.
6. **`README.md`, `docs/`, and component READMEs** (own facts; if this file disagrees, the owning document wins).

Local overrides are gitignored: never copy host names, sysroots, deploy paths, or machine benchmarks into tracked files.

**Mission**: Maintain a practical GLES2/EGL inference stack for small language models on Raspberry Pi Zero (VC4) and desktop GLES2. Preserve working behaviour; never replace working paths with demos or cosmetic rewrites.

## Repository map & scoped rules

| Path | Contents | Map / Rules |
|---|---|---|
| `engine/src/` | Engine entry (`engine.cpp`), `core/`, `gpu/`, `shaders/`, `constrain/`, `frontend/` | [`docs/engine-layout.md`](docs/engine-layout.md) |
| `engine/src/gpu/` | EGL/GLES2 backend, `/model` swap, CMA & measurement rules | [`engine/src/gpu/AGENTS.md`](engine/src/gpu/AGENTS.md) |
| `engine/src/shaders/` | GLSL builders, digests, codecs, weight formats, switches | [`engine/src/shaders/AGENTS.md`](engine/src/shaders/AGENTS.md) |
| `engine/tools/` | MMCF packer, inspector, tokenizers, numpy references | [`engine/tools/AGENTS.md`](engine/tools/AGENTS.md) |
| `engine/gate/` | No-GPU gates (`docs_check.sh`, shader/q16/codec/layout checks) | [`engine/gate/README.md`](engine/gate/README.md), [`engine/gate/AGENTS.md`](engine/gate/AGENTS.md) |
| `engine/scripts/` | GPU/model oracles, regression, benchmarks, `swap_matrix.py` | [`engine/scripts/README.md`](engine/scripts/README.md) |
| `engine/eval/` | Accuracy, instruction-following & translation suites (`data/`) | [`engine/eval/README.md`](engine/eval/README.md) |
| `engine/tests/` | Compiled C++ tests (`make -C engine test`) | [`engine/tests/README.md`](engine/tests/README.md) |
| `engine/probes/` | Standalone VC4 probes (not linked into engine) | [`engine/probes/README.md`](engine/probes/README.md) |
| `engine/third_party/jinja/` | Vendored llama.cpp Jinja + `common_json` pimpl (`MIT`) | `engine/third_party/jinja/README.md` |
| `templates/`, `minimind3/` | Shipped Jinja templates & MiniMind3 source config | — |
| `server/` | Stdlib OpenAI-compatible HTTP server, worker bridge, self-test | [`server/README.md`](server/README.md) |
| `models/` | Local gitignored model store (`.mmcf` containers, configs) | [`models/README.md`](models/README.md) |
| `docs/` | Architecture, formats, benchmarks & per-model references | [`docs/README.md`](docs/README.md), [`docs/AGENTS.md`](docs/AGENTS.md) |

Read the `README.md` map in `engine/{gate,scripts,eval,tests}/` before adding any script (`check_scripts.py` enforces 1:1 row coverage).

## Build, gate & Git

- **Native incremental**: `make -C engine -j8 engine_mm3` (`-B` for clean baseline; clear `engine/build/` after `CXXFLAGS` changes).
- **Pi Zero native / cross**: `make -C engine -B armv6` on board; `make -C engine -B pi CROSS_SYSROOT=<sysroot>` on cross host (no default sysroot; requires Raspbian rootfs and passes only if `readelf` shows `Tag_CPU_arch: v6` / `Tag_FP_arch: VFPv2`, because gcc ignores missing `-B` dirs). See [`docs/cross-build.md`](docs/cross-build.md).
- **No-GPU gate (pre-push & CI)**: `make -C engine check` (runs 11 unit tests, `warncheck` requiring 0 warnings from `src/`, `docs_check.sh`, `shader_hashes.sh`, `check_q16_decode.sh`, `check_draw_cap.sh`, `check_target_reset.sh`, `check_weight_formats.py`, `test_mmcf_format.py`, `server/selftest.py`). Never shorten build timeouts.
- **Hardware gate**: `bash engine/scripts/regression.sh` (+ `engine/scripts/swap_matrix.py` for GL/swap changes) before merging changes to numerics, shaders, loader, or container layout.
- **Git**: `main` is append-only (no force push to published branches); fetch before push. Subjects `<area>: <what changed>` (no period); commit bodies record why, tradeoffs, and gate/measurement evidence. Hardware-gated or multi-commit work starts on a branch and lands cleanly via rebase + ff or `--no-ff`. Never commit binaries, build trees, caches, or local overrides.

## Global invariants & traps

- **Container-only**: Engine loads MMCF (v2 dense, v3 MoE, v4 RWKV-7, v5 encoder-decoder) only; `.i16`/`.q8`/`.q4`/`.bin` are packer inputs only.  Every model is a single self-contained `.mmcf` file (RWKV-7a DeepEmbed places its per-token table in a 4 KB-aligned non-mmap tail section inside the container rather than mapping it).
- **Embedded tokenizer override**: `TOKENIZER=` still **overrides** the container's embedded tokenizer silently — leave it unset unless intended. Canonical switch spellings live in [`engine/src/core/switches.cpp`](engine/src/core/switches.cpp) and [`docs/test-hooks.md`](docs/test-hooks.md).
- **No `CmaFree` capacity heuristic**: `CmaFree` is not a GPU allocation budget; `/model` swaps never pre-check size against it — attempt the upload.
- **Numerical rails**: rms 24-bit partial sums saturate at `2048` (`RMS_STORE=f32` required when triggered); residual stream rails at ±128 (`--res q24` at pack time).
- **Pi vs desktop**: Do not compare Pi vs Xe outputs, PPL, or KV disk caches across machines; build prefix caches on the target machine.
- **JSON construction**: Always use `common_json` (`engine/third_party/jinja/json.h`), never string concatenation.

## Debugging protocol

| Question | Tool |
|---|---|
| Does container metadata match expectations? | `python3 engine/tools/mmcf_dump.py <file> --check` |
| Is weight conversion / logits faithful? | `mmcf_pack.py --verify`, `LOGITS_OUT=` + `engine/scripts/cmp_logits.py` |
| Is the HF/pth/encdec source model sane? | `uv run engine/tools/ref_forward.py` / `ref_forward_pth.py` / `ref_encdec.py` |
| Which stage diverges from the fp32 reference? | `engine/tools/ref_stages.py` + `engine/scripts/dump_diff.awk` (lead, not defect) |
| Is a tensor saturating / clamping? | `STAGE_DUMP=1` + `engine/scripts/dump_stats.py` |
| Is attention self-consistent? | `ATT_DUMP=<pos>` + `python3 engine/scripts/check_att.py` |
| Which pass costs time/draws? | `ATTN_DUP`, `PASS_DUP`, `DRAWCOUNT`, `LAYER_PROFILE` |
| Does sampler/texture/conv fetch work on VC4? | `probes/wrow_probe`, `probes/conv_probe`, [`docs/vc4-glsl-costs.md`](docs/vc4-glsl-costs.md) |
| Did a change move numerics or GLSL bytes? | `engine/scripts/regression.sh`; [`engine/gate/shader_hashes.sh`](engine/gate/shader_hashes.sh) |
| Iterate GLSL without rebuilding? | `GLSL_DUMP=<dir>`, `GLSL_OVERRIDE=<key>=<file>` (`docs/test-hooks.md`) |

## Model-specific constraints

| Model | Critical constraint | Reference |
|---|---|---|
| LFM2.5-230M | Hybrid conv+attn (`key 14`, `0x17`–`0x19`, fused GPU layer loop); i16 fused broken | [`docs/lfm2.5-230m.md`](docs/lfm2.5-230m.md) |
| SmolLM2-135M | `--res q24`, `RMS_STORE=f32` required (`sum(x^2)` saturates 24-bit rms); Pi-vs-Xe divergence open | [`docs/smollm2-135m.md`](docs/smollm2-135m.md) |
| BitCPM-CANN-0.5B | Ternary T3 (`--quant t3`), rope table (`key 18`), space-prefix (`key 10` byte 2), `k=1/scale_emb`, `RMS_STORE=f32` | [`docs/bitcpm.md`](docs/bitcpm.md) |
| MiniYuanYuan | BiCrossGate FFN (`key 23`, `0x3D`/`0x3E`), flat tok (`--tok-greedy`); Pi q8 needs `QKV_PAIR=0` (`BICROSS_FUSE=0` restores 2-pass) | [`docs/miniyuanyuan.md`](docs/miniyuanyuan.md) |
| RWKV-7 | Recurrent v4 (`key 16`/`17`), no KV cache/RoPE/`pair_ok`, separate CPU vs `RWKV_GPU=1` PPL pins | [`docs/rwkv7.md`](docs/rwkv7.md) |
| RWKV-7a DeepEmbed | Per-token channel-mix table: `key 24` + kinds `0x2C`–`0x2E` + the embedded non-mmap tail at `tail_off`, and **all three or the file is refused** (never run as a plain channel mix); `RWKV_DE=0` ablates the table, `DE_CACHE_MB` sizes its LRU | [`docs/rwkv7.md`](docs/rwkv7.md) |
| Haidass 2.0 | Canon QKV conv, partial RoPE (32/64), value residual, per-head gate, CPU-borrowed N-gram (`key 25`, `0x3F`–`0x48`); `K_NGRAM_TABLE` stays signed `q8i8` (never XOR-biased), `clear_canon_state()` zeroes `I24_1` to `g=128/255`, defaults to `KV=bf16` on ES3 + `ATT_SCORE_GRID=256`, requires `--res q24` & `RMS_STORE=f32`; MMKV save refused | [`docs/haidass.md`](docs/haidass.md) |

## Session handoff

`/.handoff/` (gitignored, local to one checkout) carries unfinished work between agent sessions; `.bench/` stays for campaign scripts and audit output.

- **Start of session**: `ls .handoff/` and read any note that touches the task before acting; trust `git log`/`git status` over a note when they disagree.
- **One file per task**: `.handoff/<YYYY-MM-DD>-<area>-<slug>.md` with: goal, branch + HEAD commit, done, next step (first command to run), gate/measurement evidence so far, open questions, files touched.
- **End of session**: update the note in place (no append-only log); delete it once the work lands — the commit body is the durable record.
- **Never** cite a handoff note from tracked files or commit messages, and never leave a durable fact only there: promote it to its owning document (see below) before deleting the note.

## Documentation rules

- **Two tiers only**: `state` (present tense, canonical switch spellings, no dates) and `evidence` (one dated line + commit next to the rule it protects). **No history logs** — Git commits are the history; delete any sentence whose removal changes no tomorrow decision.
- **READMEs are for humans; `AGENTS.md` files are for agents.** Keep EN/ZH quick starts synced (`README.md` / `README.zh-CN.md`, `engine/README.md` / `engine/README.zh-CN.md`, `server/README.md` / `server/README.zh-CN.md`).
- **Update the owning document**: container/keys -> `docs/checkpoint-container.md` & `docs/model-formats.md`; quant/q4 -> `docs/quantization.md`; timings/PPL baselines -> `docs/benchmarks.md`; switches -> `engine/src/core/switches.cpp` + `gen_test_hooks.py --write`; GPU/layout -> `docs/engine-internals.md` & `docs/engine-layout.md`; new model page -> follow [`docs/AGENTS.md`](docs/AGENTS.md). Check before commit: `sh engine/gate/docs_check.sh`.
