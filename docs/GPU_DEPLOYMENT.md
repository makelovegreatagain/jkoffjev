# CUDA GPU 部署与实跑指南

本文档面向独立 CUDA GPU 环境（单卡 12G / 16G / 24G+），介绍如何安装依赖、离线裁剪 `Qwen2.5-Omni-3B` 纯 Thinker 权重、启动真实音画批量扫描以及调优显存与吞吐。

---

## 1. 环境准备（推荐 Python 3.12 + CUDA 12.x）

```bash
# 1. 创建独立环境并安装完整推理依赖
uv venv --python 3.12
source .venv/bin/activate
uv sync --extra omni

# 2. 按需安装 FlashAttention-2（强烈推荐 Ampere/Ada/Hopper 显卡，显著降低长视频显存）
uv pip install flash-attn --no-build-isolation

# 3. 8G~12G 显存卡如需 4bit 量化，额外安装 bitsandbytes
uv sync --extra omni --extra quant

# 4. 确认系统已安装 ffmpeg / ffprobe
ffmpeg -version && ffprobe -version
```

---

## 2. 模型权重准备（两条路线）

### 路线 A（推荐主推）：`weihongliang/jevtrainer-omni3b-2026-10-04`（免裁剪，开箱即纯 Thinker）

该模型已经剥离 Talker/Token2Wav 并合并了通用多模态决策 LoRA（`ECE=0.0092`），目录结构包含 `model/`、`tokenizer/`、`readout.safetensors`（`<decision>` 专用向量）、`readout.json` 与 `calibration.json`。`jkoffjev` 会自动识别该目录结构并开启 `MarkerReadout`（1 次前向同时出全部 6 题）与默认温度 `1.044`：

```bash
huggingface-cli download weihongliang/jevtrainer-omni3b-2026-10-04 --local-dir ./weights/jevtrainer-omni3b
```

### 路线 B（原版对照）：离线裁剪 `Qwen/Qwen2.5-Omni-3B` 剥离 Talker & Token2Wav

`Qwen/Qwen2.5-Omni-3B` 原始仓库包含约 12 GB 权重，其中 `talker.*` 与 `token2wav.*` 在纯识别任务中完全无用。提前做一次离线权重裁剪可以减小磁盘占用、加速加载，并将嵌套 `thinker_config` 平铺为独立纯 Thinker checkpoint：

```bash
# 第一步：下载原始模型到本地
huggingface-cli download Qwen/Qwen2.5-Omni-3B --local-dir ./weights/Qwen2.5-Omni-3B

# 第二步：纯 CPU 流式剥离 Talker 与 Token2Wav，零 GPU 占用
jkoffjev prune \
  --src ./weights/Qwen2.5-Omni-3B \
  --dst ./weights/Qwen2.5-Omni-3B-Thinker
```

---

## 3. 启动批量扫描

### 3.1 验证集全量扫描（推荐首跑，用于早停/聚合实验与温度校准）

```bash
jkoffjev scan /data/val_videos \
  --backend qwen_omni \
  --model ./weights/Qwen2.5-Omni-3B-Thinker \
  --dtype bfloat16 \
  --attn-impl flash_attention_2 \
  --num-clips 8 \
  --clip-duration 6 \
  --fps 1.0 \
  --max-pixels 200704 \
  --no-early-exit \
  --checkpoint ./outputs/val_state.jsonl \
  --output-json ./outputs/val_report.json \
  --output-csv ./outputs/val_report.csv
```

> 说明：`--max-pixels 200704` 对应 `28 * 28 * 256`（即单帧约 256 个视觉 token），在成人内容识别任务中清晰度已绰绰有余，同时大幅降低 Prefill 显存与延迟。

### 3.2 生产高速扫描（开启早停 + 灰区二阶段精扫）

完成离线 `replay` 实验选出最优阈值后，开启早停与断点续扫：

```bash
jkoffjev scan /data/media_library \
  --backend qwen_omni \
  --model ./weights/Qwen2.5-Omni-3B-Thinker \
  --dtype bfloat16 \
  --attn-impl flash_attention_2 \
  --calibration ./outputs/calibration.json \
  --num-clips 8 \
  --clip-duration 6 \
  --fps 1.0 \
  --early-exit \
  --early-exit-prob 0.96 \
  --early-exit-consecutive 2 \
  --early-exit-consecutive-prob 0.90 \
  --coarse-to-fine \
  --checkpoint ./outputs/prod_state.jsonl \
  --output-json ./outputs/prod_report.json \
  --output-csv ./outputs/prod_report.csv
```

### 3.3 严格声画隔离模式（排查跨模态泄漏 / 声画消融实验）

```bash
jkoffjev scan /data/hard_cases \
  --backend qwen_omni \
  --model ./weights/Qwen2.5-Omni-3B-Thinker \
  --strict-modality-isolation \
  --output-json ./outputs/isolated_report.json
```

---

## 4. 显存预算与参数调优参考

以下为仅加载 Thinker（无 Talker & Token2Wav）时的推荐配置：

| GPU 显存 | 推荐加载精度 | 注意力实现 | 推荐切片配置 (`clip_duration` / `fps` / `max_pixels`) | 备注 |
|---|---|---|---|---|
| **24 GB+** (3090/4090/L4/A10) | `bfloat16` | `flash_attention_2` | `6~8s` / `1.0 fps` / `28*28*256` (`200704`) | 余裕充足，可开 `--coarse-to-fine` |
| **16 GB** (4060Ti 16G/T4/V100) | `bfloat16` (T4/V100 用 `float16`) | `sdpa` 或 `flash_attention_2` | `6s` / `1.0 fps` / `28*28*196` (`153664`) | 推荐保持单片段总视觉 token < 1200 |
| **8~12 GB** (3060/4070) | `--load-in-4bit` (NF4) | `sdpa` | `4s` / `1.0 fps` / `28*28*144` (`112896`) | 需安装 `[quant]`，启用 `torch.cuda.empty_cache()` |

---

## 5. 常见排查项

1. **视频无音轨报错或跳过**：`jkoffjev` 在 `ffprobe` 阶段会自动探测音频流；无音轨视频自动切 `use_audio_in_video=False` 并将 `audio_explicit` 置为 `not_applicable`，不会中断任务。
2. **断点续扫恢复**：若批量扫描中途被 `Ctrl+C` 或机器重启中断，直接用相同 `--checkpoint` 路径重新执行相同命令即可自动跳过已完成文件并续写结果。
3. **显存碎片 / OOM**：优先调低 `--max-pixels`（最有效），其次缩短 `--clip-duration` 或降低 `--fps`（如 `0.5`）。每个视频切片扫描完毕后引擎会自动释放 KV Cache 引用。
