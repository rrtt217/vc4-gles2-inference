# VC4 / GLES2 MiniMind3 推理

在树莓派 Zero（BCM2835 / VC4 V3D 2.1）上通过 GLES2/EGL 做实用的小模型
无头推理。它不是演示程序：可以跑 Qwen3 风格 64M 模型、原生工具调用、
OpenAI 兼容 HTTP 服务器和磁盘 KV prefix cache。

[English](README.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Vibe coding 声明

本项目以 **vibe coding** 方式开发：引擎代码、容器工具链、测试基准和 `docs/` 的
大部分内容，由 AI 编程智能体（DeepSeek Harness 驱动的多智能体协作）在人类的
方向、审查与实测约束下完成。使用前须知两点：

- **数字是实测的，文字是生成的。**  `docs/benchmarks.md` 与
  `docs/evaluation.md` 里的每个数字都对应本仓库中一条可执行命令，数值由
  `engine/scripts/regression.sh` 与 `engine/gate/shader_hashes.sh` 钉住。
  解释不是证据——要跑门禁。
- **依赖前请先审查。** 智能体写的改动在这里经过审查和门禁，但这是一个面向研究
  与端侧推理的工程，不是经过认证的产品。除 MIT 许可证外没有任何担保；如果需要
  保证，请自己读 diff、在目标板子上跑测试套件、并测你自己的负载。

参与贡献同样遵循 `AGENTS.md`：数值改动要附证据、更新"拥有该事实"的文档、
不为没有理由的改动重新基线。

## 目前可用

- **MiniMind3 64M** — 8 层、768 hidden、2432 FFN、8 Q / 4 KV heads、
  head_dim 96、vocab 6400、RoPE theta 1e6、per-head Q/K RMSNorm。
- **MiniMind2 Small** — i16/q8/q4；Qwen 风格 chat，指令跟随弱于 MiniMind3。
- **LFM2.5-230M** — 唯一的混合模型：8 个 depthwise conv 层与 6 个 attention 层交错，
  dim 1024、vocab 64402，自带 ChatML 风格模板（含工具与 `<think>`）。融合路径
  笔记本约 33 ms/token，Pi Zero `SEQ=256` 约 570 ms/token；困惑度距 float32 参考 9% 以内。
  详见 [docs/lfm2.5-230m.md](docs/lfm2.5-230m.md)。
- **MiniMind3-MoE** — 混合专家检查点（198M-A64M，top-1，每个专家都常驻）：
  q4 的 131 MB 才是 Pi Zero 装得下的，q8 装不下。容器版本 3；路由每层每 token
  回读一次。
- **RWKV-7 0.1B** — 循环模型（容器版本 4）：没有 attention、没有 KV cache，
  CPU 和 GPU 两套层循环不能按字符串比较。见 [docs/rwkv7.md](docs/rwkv7.md)。
- **BitCPM-CANN-0.5B** — 三值模型：2-bit 体（`--quant t3`，0.5B 权重 167.5 MB，
  需要 ESSL 3.00 上下文），q8 体是无损的，因为 169 个矩阵里有 168 个是逐行
  `{0, ±s}`。见 [docs/bitcpm.md](docs/bitcpm.md)。
- **SmolLM2-135M** — Llama 形状，也是必须 `RMS_STORE=f32` 的那个（见下面的已知限制）。
  见 [docs/smollm2-135m.md](docs/smollm2-135m.md)。
- **MiniYuanYuan** — BiCrossGate FFN（metadata key 23、tensor 类型 `0x3D`/`0x3E`）、
  扁平最长匹配分词器（`--tok-greedy`）；Pi q8 约 252 ms/token（VC4 上必须加 `QKV_PAIR=0`）。
  见 [docs/miniyuanyuan.md](docs/miniyuanyuan.md)。
- **Encoder-decoder（MMCF v5）** — Marian 检查点（`OPUS-MT` en-zh 77M、`minecraft-en-zh`），
  双向 encoder + cross-attention + LayerNorm/bias + SentencePiece unigram；
  OPUS-MT q8 在 Pi Zero 上解码约 375 ms/token。
  见 [docs/checkpoint-container.md](docs/checkpoint-container.md#v5-encoder-decoder-version-5)。
- **只有一种文件格式** — 自描述的 **MMCF** 容器。权重自带 tokenizer、
  chat 模板、rope 配置和能力位，所以一个 `MODEL=` 就是全部配置。
  legacy 布局（llama2.c fp32、Q8M1、I16M1、Q8M2/I16M2、Q4M1）只是
  `engine/tools/mmcf_pack.py` 的**转换输入**；引擎只读 `MMCF`。
- **KV cache** — 24-bit 基线、packed q16（推荐默认）、packed q8
  （质量有风险）。
- **服务器** — Python 标准库 OpenAI 兼容接口、SSE、标准 tool calls、
  usage 统计。
- **工具** — 内置时间/算术工具；模型输出 tool call，worker 执行后把
  tool response 喂回。
- **Prefix cache** — worker 内 token/KV 复用，以及 `MMKV1` 磁盘缓存。

## 快速开始

### 笔记本

```bash
cd engine
make engine_mm3

MODEL=../models/minimind3/minimind3.q8.mmcf \
GPU_LAYER=1 KV=q16 ./engine_mm3 --chat \
  --prompt "用一句话介绍你自己。" --gen 64 --greedy
```

### Pi Zero

在 Pi 上单独构建，构建和运行分开：

```bash
cd engine
make -B armv6
```

运行：

```bash
cd engine
MODEL=../models/minimind3/minimind3.q8.mmcf \
GPU_LAYER=1 KV=q16 ./engine_mm3 --chat \
  --prompt "用一句话介绍你自己。" --gen 64 --greedy
```

### 离线 q4

```bash
# 一步完成：打包器直接从 safetensors 量化，不写中间文件
python3 engine/tools/mmcf_pack.py --in models/minimind3 --quant q4 --seq 256 \
  --tok models/minimind3/minimind3.tok --out models/minimind3/minimind3.q4.mmcf \
  --name minimind3 --template minimind3 --chat \
  --chat-template minimind3/chat_template.jinja --verify

cd engine
MODEL=../models/minimind3/minimind3.q4.mmcf \
GPU_LAYER=1 KV=q16 ./engine_mm3 --chat \
  --prompt "用一句话介绍你自己。" --gen 64 --greedy
```

离线 Q4M1 为 45 MB，q8 为 66 MB：省权重显存，但它既不是 bit-exact、也不是
质量无损——[benchmarks.md](docs/benchmarks.md) 给 q4 单独钉了 PPL。要从 F16 源量化；
q8 -> q4 是二次量化，质量会下降。

### OpenAI 兼容服务器

```bash
# 在仓库根目录执行：缓存构建器以这里为 cwd 启动引擎，所以它的路径都是相对仓库根目录的；
# 服务器的 worker 则继承调用者的 cwd。
python3 server/build_prefix_cache.py build --model models/minimind3/minimind3.q8.mmcf \
  --seq 768 --kv-pack 16 --out pfx_tools_pi768.kv        # writes pfx_tools_pi768.kv.json too
python3 server/server.py --seq 768 --kv-pack 16 --prefix-cache pfx_tools_pi768.kv
```

接口、工具和缓存细节见 [server/README.zh-CN.md](server/README.zh-CN.md)。

## 仓库结构

| 路径 | 内容 |
|---|---|
| [engine/](engine/) | GLES2 引擎、容器工具链、探针、gate、脚本 |
| [models/](models/) | 统一模型目录（gitignore） |
| [minimind3/](minimind3/) | MiniMind3 源配置、tokenizer 源和参考实现 |
| [server/](server/) | OpenAI 兼容 Python 服务器 |
| [docs/](docs/) | 深入文档：容器、格式、内部、量化、性能 |

## 模型大小和速度

每一行都是 `.mmcf` 容器；容器本身自描述，目前只在 `models/` 中保留了少量重打包源
（例如 `minimind3/model.safetensors`、`llama2c/minimind2-small.i16`）。

| 模型 | 大小 | Pi decode（每个模型的最新一次） | 说明 |
|---|---:|---:|---|
| LFM2.5-230M q4 (QAD) | 169 MB | ~566 ms/token | 混合 conv+attention，`SEQ=256`；板上最紧的一个 |
| MiniMind3 q8 | 66 MB | ~168 ms/token | 默认中文对话（2026-12-02 `ATTN_FUSE` + `MV_LEAN` 实测 `167.9 ms/token`） |
| MiniMind3 q4 | 45 MB | ~165 ms/token | 内存模式，质量略低（2026-12-03 `Q4_LEAN` 实测 `164.7 ms/token`） |
| MiniMind2 i16 | 58 MB | ~216 ms/token | 参考模型；默认 q16 解码（`Q16_DECODE=exact` 约 327） |
| MiniMind2 q8 | 29 MB | ~124 ms/token | rope 由容器自带 |
| MiniMind2 q4 | 21 MB | ~154 ms/token | 内存模式，身份类回答不可靠 |
| TinyChat15M q8 | 24 MB | ~115 ms/token | llama-2 chat 格式；`[INST]` 模板由容器自带；15M 级质量 |
| stories15M i16 | 49 MB | 板上没有 | TinyStories 补全，连贯 |
| stories42M q8 | 58 MB | ~160 ms/token | TinyStories 补全，连贯 |
| stories15M q8 | 24 MB | ~116 ms/token | TinyStories 补全，连贯 |

Pi 一列是每个模型最新的一次测量：2026-11-13 在 HEAD `71cb1e0` 上的那轮测试
（`GPU_LAYER=1 KV=q16`、greedy、`--gen 16`，先丢弃一次预热、再 3 次计时取中位数），
加上之后单独重测的行（LFM2.5 2026-11-16、MiniMind3 q8 2026-12-02、MiniMind3 q4 2026-12-03）。只含 decode。
标"板上没有"的行沿用 [benchmarks.md](docs/benchmarks.md) 里带日期的最后数据；
矩阵由它拥有——本表没有列的容器（MoE、RWKV-7、BitCPM、SmolLM2、MiniYuanYuan、OPUS-MT）、协议、prefill
范围和 q16 解码开关也在那里。prefill 受板子 SD 卡和后台负载影响，不要当作常数引用。

## 文档

- [引擎快速开始](engine/README.zh-CN.md)
- [检查点容器（MMCF）](docs/checkpoint-container.md)
- [模型格式](docs/model-formats.md)
- [量化与 Q4M1](docs/quantization.md)
- [VC4 / 引擎内部](docs/engine-internals.md)
- [Prefix cache](docs/prefix-cache.md)
- [性能](docs/benchmarks.md)
- [测试开关](docs/test-hooks.md)
- [模型质量评测](docs/evaluation.md)：多选知识题、指令遵循、翻译三项基准
- [源码布局 / 拆分建议](docs/engine-layout.md)
- [Agent 说明](AGENTS.md)

深入文档目前以英文为主；项目总览、引擎和服务器快速开始有中文版。

## 模型与致谢

模型权重和 tokenizer **不包含在仓库中**，请按 [models/README.md](models/README.md) 放到 `models/`。
MiniMind3 架构/tokenizer 参考 [jingyaogong/minimind](https://github.com/jingyaogong/minimind)（Apache-2.0）；基础引擎参考 [karpathy/llama2.c](https://github.com/karpathy/llama2.c)（MIT）。

## 许可证

MIT，见 [LICENSE](LICENSE)。模型权重和第三方模型资源不包含在本仓库许可证范围内，
其归属见上面的致谢。

## 已知限制

- **SmolLM2-135M 必须 `RMS_STORE=f32`。** 它的残差能到 2.7e4，默认 24-bit rms
  存储在 2048 就钉住，之后回复是**空的**；
  `models/smollm2-135m/smollm2-135m.q8q24.mmcf` 是那个容器。板子和笔记本在它的
  logits 和 greedy 答案上不一致，原因仍未查清——见
  [docs/smollm2-135m.md](docs/smollm2-135m.md)。
- **引擎只加载 MMCF 容器。** `.bin`/`.q8`/`.q4`/`.i16` 是打包工具输入，
  用 `engine/tools/mmcf_pack.py` 转换。
- Pi 和笔记本生成的 KV cache **不是逐字节相同**；磁盘缓存要在目标机器上生成。
- `CmaTotal` 是 CMA 的硬上限；`CmaFree` **不是**占用数字、也不是预算——它报的是
  调用方"大概还能拿到多少"，而且它的变化量是噪声。调小 `cma`/`gpu_mem` 不会凭空
  增加 CMA。接近上限时，直接尝试加载、让它在真实的那一步失败，不要用算术拒绝它。
- Pi Zero 上 `SEQ=768` + packed q16 很紧（加载后 `CmaFree` 约 2 MB）；
  要用实际模型/缓存组合验证。
- q8 KV 流畅但质量不安全；packed q16 是安全的 KV 默认。
- q4 不是 bit-exact，算术质量依赖 prompt。
- 引擎已拆成 `engine/src/` 多个模块；X 格式和回归规则见
  [engine-layout.md](docs/engine-layout.md)。

