# jkoffjev

基于 **Qwen2.5-Omni-3B（Thinker-Only，彻底丢弃 Talker & Token2Wav）** 与 **Jev（System One 非自回归决策引擎）** 思路的本地音画多模态成人视频自动识别工具。

## 核心特点

- **彻底丢弃 Talker & Token2Wav**：直接通过 `Qwen2_5OmniThinkerForConditionalGeneration` 仅加载 Thinker（视觉编码器 + 音频编码器 + Qwen2.5-3B LLM 主干），0 字节语音合成权重进入显存；内置 `jkoffjev prune` 纯 CPU 离线权重裁剪命令，可将原始 12 GB 仓库剥离成干净的纯 Thinker checkpoint。
- **Jev System-One 单次前向决策**：全程禁止 `model.generate()` 自回归文本生成，直接单次前向读出强类型校准概率（`noul` 二元概率、`choice` 互斥分类、`score` 连续打分），更低延迟、零格式幻觉，并绕开生成式安全拒答。
- **共享多模态前缀 + KV Cache 零拷贝复用**：每个音视频片段只做一次 Thinker Prefill，缓存 TMRoPE `rope_deltas` 与 `DynamicCache`，逐个问题分支评估后即时 O(1) 截断还原 KV Cache；同时支持 `--strict-modality-isolation` 开关用于高纯度声画隔离评估。
- **零样本开箱即用 + Jev-Omni Decision Head 演进**：默认使用单 token 选项锚点 Logit 读出与温度/先验校准；底层完整预留 Jev-Omni 风格 `_Head256`（`mu/sd` 特征标准化 + 线性槽位投影 + 有效选项 mask）及离线特征训练工具。
- **长视频音画采样 + 三态输出 + 策略回放实验**：通过 `ffmpeg/ffprobe` 按“中后段优先”黄金顺序提取关键帧与 16kHz 音频（无音轨视频和纯图片自动兼容），聚合输出三态结论（`adult` / `uncertain` / `safe`）与 Peak 证据时间戳；内置 `jkoffjev replay` 离线扫参工具，支持对早停与聚合策略做零成本实验。

---

## 快速上手

### 1. 本地开发与全量测试（无需下载 3B 权重）

```bash
# 使用 uv 创建 Python 3.12 独立环境并安装测试依赖
uv venv --python 3.12
uv sync --extra dev

# 运行完整测试套件（含微型真实 Qwen2_5OmniThinker KV-Cache 等价性、权重裁剪、FFmpeg 合成视频与 CLI 端到端测试）
uv run pytest

# 使用内置 mock 后端体验批量扫描与 JSON/CSV 导出
uv run jkoffjev scan ./some_video_dir \
  --backend mock \
  --output-json ./outputs/report.json \
  --output-csv ./outputs/report.csv
```

### 2. CUDA GPU 实跑

#### 方式 A（主推首选）：直接使用 `weihongliang/jevtrainer-omni3b-2026-10-04`
该模型已是开源社区基于 **Qwen2.5-Omni-3B Thinker-Only**（已彻底剥离 Talker/Token2Wav）在 75k 多模态样本上练好的 System-One 决策底座（未校准 `ECE = 0.0092`），`jkoffjev` 原生识别其 `model/` + `tokenizer/` + `readout.safetensors` + `calibration.json` 目录，自动启用 **`MarkerReadout` 绝对 1 次前向同时出全部 6 题**与 2s chunk 音画交错：

```bash
# 安装 GPU 推理依赖
uv sync --extra omni

# 直接运行（默认 model 即 weihongliang/jevtrainer-omni3b-2026-10-04，--readout auto 自动切 marker）
jkoffjev scan /path/to/videos \
  --backend qwen_omni \
  --model weihongliang/jevtrainer-omni3b-2026-10-04 \
  --dtype bfloat16 \
  --num-clips 8 --clip-duration 6 --fps 1.0 \
  --checkpoint ./outputs/state.jsonl \
  --output-json ./outputs/report.json \
  --output-csv ./outputs/report.csv
```

#### 方式 B（E1 对照基线）：使用原始 `Qwen/Qwen2.5-Omni-3B` + 离线裁剪
```bash
# （推荐）离线剥离 Talker & Token2Wav 生成纯 Thinker 权重
jkoffjev prune \
  --src ./weights/Qwen2.5-Omni-3B \
  --dst ./weights/Qwen2.5-Omni-3B-Thinker

# 扫描本地视频目录（自动走 KV-Cache 分支读出模式）
jkoffjev scan /path/to/videos \
  --backend qwen_omni \
  --model ./weights/Qwen2.5-Omni-3B-Thinker \
  --readout kv_branch \
  --dtype bfloat16 \
  --num-clips 8 --clip-duration 6 --fps 1.0 \
  --checkpoint ./outputs/state_raw3b.jsonl \
  --output-json ./outputs/report_raw3b.json \
  --output-csv ./outputs/report_raw3b.csv
```

### 3. 离线策略实验（早停 / 聚合调优）与温度校准

```bash
# 在全量扫描报告上离线回放多组聚合方法与早停阈值
jkoffjev replay --report ./outputs/report.json --labels ./val_labels.jsonl --out ./outputs/policy_sweep.json

# 拟合后验温度与先验偏置，输出校准文件
jkoffjev calibrate --report ./outputs/report.json --labels ./val_labels.jsonl --out ./outputs/calibration.json
```

---

## 架构简览

```mermaid
flowchart LR
    Media["视频 / 图片"] --> Sampler["FFmpeg 抽帧 + 16kHz 音频切片"]
    Sampler --> Prefill["Qwen2.5-Omni-3B Thinker Prefill (无 Talker)"]
    Prefill --> KV["DynamicCache + TMRoPE rope_deltas"]
    KV --> Branch["单次前向分支评估 (无 generate)"]
    Branch --> Head["Zero-Shot Logit Readout / JevDecisionHead"]
    Head --> Agg["Top-K / Noisy-OR 聚合 + 三态 verdict"]
    Agg --> Out["JSON 详细证据 + CSV 汇总表"]
```

---

## 文档导航

- [系统架构详解（Thinker-Only、TMRoPE KV Cache 复用与 Jev 引擎）](docs/ARCHITECTURE.md)
- [Jev Schema 自定义、概率校准与 Decision Head 微调指南](docs/SCHEMA_AND_CALIBRATION.md)
- [CUDA GPU 部署、离线权重裁剪与显存调优指南](docs/GPU_DEPLOYMENT.md)
- [主线实验设计（E0–E5：底座对比、模态消融、离线策略扫参与演进门禁）](docs/EXPERIMENTS.md)
- [默认多维判定 Schema 配置](configs/adult_content_v1.yaml)
