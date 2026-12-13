# Shaders, formats & switches (`engine/src/shaders/` & `xformat` / `weight_format`)

Rules for agents modifying shader builders, fixed-point codecs, weight formats, or environment switches. Global rules live in [`../../../AGENTS.md`](../../../AGENTS.md).

## Emitted GLSL is the numerics

- **Inline hot decodes**: Builders in `shaders/*.cpp` are pure `(rows, cols, XFormat) -> std::string` functions. Never wrap hot decodes in GLSL helper functions (on VC4 that adds significant overhead and shifts PPL). Generate repeated decode blocks from shared `k*` constants in `shaders_common.cpp` or the owning format TU.
- **Literals over uniforms**: Replacing a GLSL literal constant with a uniform changes Mesa/driver constant folding and shifts PPL; keep constants literal unless required per-model (e.g. `rms_eps` metadata key 11).
- **Explicit fragment precision**: GLSL ES defaults fragment `int` to `mediump` and `sampler2D` to `lowp`. Always emit [`frag_prec()`](shaders.h) (`precision highp float;`, `precision highp int;`, `precision highp sampler2D;`) after any `#extension` directive — via `head(xf)` or directly at the top of standalone builders (with `es3ify()` in [`gpu_prog.cpp`](../gpu/gpu_prog.cpp) enforcing it on `#version 300 es` promotion). Never write bare `"precision highp float;"` alone, or drivers honoring precision lowering (`llvmpipe`) truncate integer coordinates above 1024 and quantize texel fetches.
- **Keep `shaders_internal.h` scoped** inside `engine/src/shaders/` (never include it from `core/`, `gpu/`, `constrain/`, `frontend/`, or `engine.cpp`).

## Gates required for shader or format changes

Every shader/format edit must keep all four checks green in `make -C engine check`:

| Gate | Enforces | Link |
|---|---|---|
| Shader digests | Emitted GLSL unchanged across text-neutral refactors (`--rebaseline` only for deliberate numeric changes with PPL evidence) | [`engine/gate/shader_hashes.sh`](../../gate/shader_hashes.sh) |
| q16 negative rail | Every `65280.0` decode folds negative values at `>= 32767.5` | [`engine/gate/check_q16_decode.sh`](../../gate/check_q16_decode.sh) |
| Single-body codecs | All activation stream codec bodies live in [`xformat.cpp`](../core/xformat.cpp); never re-type codec math in `shaders_*.cpp` | [`engine/gate/check_codecs.py`](../../gate/check_codecs.py) |
| Weight format contract | One `kWeightFormats` row per `WeightType` in [`weight_format.h`](../core/weight_format.h), matching `shaders_<name>.cpp`, `wf_from_dtype` cases matching `mmcf_format.py`, exhaustive `-Wswitch` dispatch via `wf_can`/`wf_accepts` (never model names) | [`engine/gate/check_weight_formats.py`](../../gate/check_weight_formats.py) |

When inspecting or testing GLSL without rebuilding:
- `SHADER_SRC=<substr> ./engine_mm3 ...` prints matching compiled programs;
- `./engine_mm3 --dump-shaders[=raw]` dumps all digested builders;
- `GLSL_DUMP=<dir>` exports runtime programs and `GLSL_OVERRIDE=<key>=<file>` overrides one program at runtime.

## Environment switch registry

- [`switches.cpp`](../core/switches.cpp) is the single inventory (canonical name, legacy aliases, type, closed value set, status, axis). Do not call `getenv` twice in one expression; use `env_*` (`common.h`) or `sw_*` helpers.
- New code and docs use canonical axis spellings (`ACT=i16|i8|f32`, `KV=i24|q8|q16|bf16|f32`, `RES=i16|i16_1|i24|bf16|f32`, `FFN_HID=i16|i8|bf16|f32`, `ACT_CPU=q16|f32`).
- After editing [`switches.cpp`](../core/switches.cpp), regenerate [`docs/test-hooks.md`](../../../docs/test-hooks.md) with `python3 engine/gate/gen_test_hooks.py --write` and verify with `./engine_mm3 --dump-switches` and `sh engine/gate/docs_check.sh`.
