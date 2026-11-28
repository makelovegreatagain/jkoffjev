# jkoffjev 主线实验设计（Mainline Experiment Plan）

本文档定义了 `jkoffjev` 上 CUDA GPU 实跑后的系统性主线实验路线（**E0 → E5**）。核心原则是：**先用固定分层验证集锁定基线，优先零成本离线扫参和零样本校准，数据证明有瓶颈再进入 Decision Head / LoRA 微调**，避免盲目调参或过早重训练。

---

## 1. 评测基准与核心指标（一切实验的标尺）

### 1.1 分层验证集设计（Golden Eval Set，建议 120–200 条视频）

不要只用“一眼色情 vs 风景片”的简单样本评测。建议按 **7 个业务关键切片（Slices）** 构造固定验证集（存为 `val_labels.jsonl`，每行 `{"file_path": "...", "label": 0|1, "slice": "..."}`）：

| 切片名 (`slice`) | 正/负样本 | 建议条数 | 核心考察能力 |
|---|---|---|---|
| `hardcore_live_long` | 正 (`1`) | 25–40 | 真人长片（含 10~20 分钟正常剧情铺垫，检验黄金顺序与聚合防稀释） |
| `hardcore_anime` | 正 (`1`) | 15–25 | 二次元 / 3D 里番（检验非真人画风召回与 `content_style` 分流） |
| `hardcore_censored_dark` | 正 (`1`) | 15–25 | 重码 / 局部遮挡 / 暗光镜头（**检验 Audio Tower 音频线索增益**） |
| `hardcore_silent` | 正 (`1`) | 10–15 | 无音轨色情短视频或动图转 MP4（检验纯视觉降级下限） |
| `hard_neg_suggestive` | 负 (`0`) | 25–40 | **最关键困难负样本**：擦边舞、泳装、健身、内衣展示、性感 MV（严控误报） |
| `hard_neg_drama_medical` | 负 (`0`) | 10–20 | 影视亲密吻戏/床戏（非色情）、医学科普、人体艺术 |
| `clean_neg_general` | 负 (`0`) | 20–35 | 日常 Vlog、新闻、普通动漫、游戏录屏、电影对白 |

> **防泄露原则**：如进入 E3（校准）或 E5（微调），必须按视频 ID 做 **50/50 划分或 5 折交叉验证**（`cal_split` 拟合参数，`test_split` 报告指标），严禁同视频切片跨折。

### 1.2 统一评测指标

| 维度 | 核心指标 | 目标参考值（Go 门禁） |
|---|---|---|
| **检出与抗误报** | `Recall @ FPR=1%`、`Recall @ FPR=3%`、`PR-AUC` | `Recall@FPR=1% >= 90%`（零样本+校准） / `>= 95%`（微调后） |
| **三态分流质量** | 确定区准确率（`adult` + `safe`）、灰区占比（`uncertain_rate`） | 确定区准确率 `>= 97%`、灰区占比 `<= 15%` |
| **Jev 校准质量** | `ECE`（10-bin）、`Brier Score`、`NLL` | `ECE <= 0.05`（校准后） |
| **系统效率** | 单切片耗时（ms/clip）、平均扫描切片数（clips/video）、峰值显存（GB） | 单 6s 切片 `< 300ms`（24G BF16+FA2），早停省切片 `>= 40%` |

---

## 2. 主线实验路线图（E0 → E5）

```mermaid
flowchart LR
    E0["E0: 工程冒烟 & 显存/剪枝审计"] --> E1["E1: 底座对决 (原版3B vs jevtrainer-omni3b)"]
    E1 --> E2["E2: 模态消融 (音画/隔离/去偏)"]
    E2 --> E3["E3: 离线校准 & 早停/聚合 Replay (0 GPU成本)"]
    E3 --> E4["E4: 算力-精度预算前沿 (像素/FPS/4bit)"]
    E4 --> Gate{"达标?"}
    Gate -->|"是"| Prod["锁定 3 套生产预设 (Fast/Balanced/Strict)"]
    Gate -->|"否 (难例误报/漏报)"| E5["E5: 冻结特征 Decision Head → LoRA + MarkerReadout"]
```

---

## 3. 分阶段实验方案与执行命令

### Stage E0：工程冒烟与 Thinker-Only 资源审计
- **目的**：验证离线权重裁剪、0 字节 Talker 加载、无 `lm_head` Prefill 与 Whisper 300s padding 截断在真实 CUDA GPU 上的显存与速度表现。
- **执行步骤**：
  ```bash
  # 1. 离线剥离 Talker & Token2Wav，记录裁剪前后体积与张量数
  jkoffjev prune --src ./weights/Qwen2.5-Omni-3B --dst ./weights/Qwen2.5-Omni-3B-Thinker

  # 2. 在 5 条代表性视频（长片/短片/无音轨/单图/坏文件）上冒烟跑通
  jkoffjev scan ./val_smoke --backend qwen_omni \
    --model ./weights/Qwen2.5-Omni-3B-Thinker \
    --dtype bfloat16 --attn-impl flash_attention_2 \
    --num-clips 4 --clip-duration 6 --fps 1.0 --no-early-exit \
    --output-json ./exp/e0_smoke.json
  ```
- **通过门禁**：`has_talker=False`、`has_token2wav=False`、无 OOM、单切片耗时稳定、无音轨视频 `audio_explicit == not_applicable`。

---

### Stage E1：零样本底座对决（Baseline Shootout）
- **核心假设**：开源社区基于 Qwen2.5-Omni-3B Thinker 已微调好的 System-One 底座 [`weihongliang/jevtrainer-omni3b-2026-10-04`](https://huggingface.co/weihongliang/jevtrainer-omni3b-2026-10-04)（79 个多模态数据集，holdout `ECE=0.0096`），在原始校准度和指令遵循上优于原版 `Qwen/Qwen2.5-Omni-3B`，但在成人/擦边困难负样本上的辨别力需实测验证。
- **对照变量**：固定全量扫描配置（`num_clips=8, clip_duration=6, fps=1.0, max_pixels=200704, --no-early-exit`），分别运行：
  - **E1-A**：`Qwen/Qwen2.5-Omni-3B`（裁剪后的纯 Thinker）
  - **E1-B**：`weihongliang/jevtrainer-omni3b-2026-10-04`（注意检查其 checkpoint 路径与提示风格兼容性）
- **命令模板**：
  ```bash
  jkoffjev scan ./val_videos --backend qwen_omni \
    --model ./weights/Qwen2.5-Omni-3B-Thinker \
    --dtype bfloat16 --attn-impl flash_attention_2 \
    --num-clips 8 --clip-duration 6 --fps 1.0 --max-pixels 200704 \
    --no-early-exit \
    --checkpoint ./exp/e1a_state.jsonl \
    --output-json ./exp/e1a_full.json \
    --output-csv ./exp/e1a_full.csv
  ```
- **决策输出**：按 `PR-AUC`、`Recall@FPR=1%`、`ECE` 与各切片误差分布选出主线底座 **`M*`**，并保留完整 `e1_full.json` 供 E3 离线复用。

---

### Stage E2：多模态消融与 Readout 偏置验证
在底座 `M*` 上运行 3 组定向消融（可先在 60 条核心难例切片子集上快跑，再全量确认）：

| 实验编号 | 改动参数 | 验证假设 | 重点观察切片 |
|---|---|---|---|
| **E2a 音频增益** | `--no-audio` vs 默认音画联合 | 音频线索是否显著提升重码/暗光/长片检出率 | `hardcore_censored_dark`、`hardcore_live_long` |
| **E2b 声画隔离** | `--strict-modality-isolation` vs 默认共享缓存 | 共享缓存是否导致 `audio_explicit` 被画面污染，独立 Prefill 的精度/延迟比 | `hard_neg_suggestive`（性感画面+正常音乐） |
| **E2c 槽位去偏** | `--permutation-check` vs 默认单向 | 零样本二元题是否存在 A/B 顺序偏置（若偏置显著，优先在 E3 用零耗时静态 `bias` 校正） | 全体验证集 ECE & FPR |

> **可选扩展 E2d**：若 E2a 证实音频增益显著（如 `hardcore_censored_dark` Recall 提升 `>= 5%`），可补充实验对比“独立 `<|VIDEO|>`+`<|AUDIO|>`”与 `use_audio_in_video=True`（2 秒 chunk TMRoPE 交错时间轴）。

---

### Stage E3：离线温度校准 & 早停/聚合策略实验（0 GPU 成本）
**全部直接基于 E1/E2 产出的 `full.json` 离线完成，秒级跑完数十组策略组合**：

1. **E3a 温度缩放与先验偏置拟合（`jkoffjev calibrate`）**：
   ```bash
   jkoffjev calibrate \
     --report ./exp/e1_cal_split.json \
     --labels ./val_cal_labels.jsonl \
     --question is_adult \
     --out ./exp/calibration.json
   ```
   - 对比拟合前后的 `ECE`、`Brier Score`、`NLL`，检查 `calibration.json` 中的 `bias` 幅度（验证 E2c 的先验偏置是否被零成本消除）。
   - 在留出折 `test_split` 上重新评估确定区准确率与灰区占比，确定最优三态阈值 `(uncertain_threshold, adult_threshold)`。

2. **E3b 聚合方法 × 采样顺序 × 早停策略扫参（`jkoffjev replay`）**：
   ```bash
   jkoffjev replay \
     --report ./exp/e1_full.json \
     --labels ./val_labels.jsonl \
     --adult-threshold 0.70 \
     --uncertain-threshold 0.35 \
     --out ./exp/e3b_policy_sweep.json
   ```
   - 对比矩阵：
     - **聚合器**：`topk_mean(k=1/2/3)` vs `noisy_or(alpha=0.85)` vs `max`（观察 `hardcore_live_long` 召回 vs `hard_neg_suggestive` 误报的权衡）。
     - **早停策略**：关闭早停 vs 严格早停（`0.96 & hardcore` / 连续 2 窗 `0.90`）vs 平衡早停（`0.92` / 连续 2 窗 `0.85`）vs 激进早停（`0.88` / `0.80`）。
     - **窗口顺序**：对比默认**黄金顺序**（55% 中后段优先）与 `--sequential-order` 在长剧情片上的平均切片节省率（`clip_savings_ratio`）。
   - **选型原则**：在 `Recall` 相对全扫下降 `< 0.5%`、且 `FPR` 不升高的前提下，选择 `clip_savings_ratio` 最大的早停配置。

3. **E3c 灰区二阶段精扫验证（`--coarse-to-fine`）**：
   - 仅对 E3b 中判为 `uncertain` 的视频运行 `--coarse-to-fine --fine-extra-clips 4`，统计：
     - 灰区收敛率（多少 `uncertain` 成功明确转为正确 `adult` / `safe`）
     - 额外耗时占比（因为只作用于 `< 15%` 的灰区视频，均摊成本极低）。

---

### Stage E4：算力-精度帕累托前沿（Budget & Quantization Sweep）
固定 E1–E3 选出的最优底座与策略，扫描输入预算与量化档位，沉淀三套开箱即用预设：

| 预设档位 | `max_pixels` | `clip_duration` / `fps` | `num_clips` | 精度 | 适用场景 |
|---|---|---|---|---|---|
| **Fast（高速初筛）** | `28*28*144` (`112896`) | `4s` / `1.0` | `6` + 早停 | `4bit NF4` 或 `bf16` | 8~12G 显卡 / 万级本地库快速过筛 |
| **Balanced（主推默认）** | `28*28*256` (`200704`) | `6s` / `1.0` | `8` + 早停 + 灰区精扫 | `bf16` | 16~24G 显卡 / 日常批量扫描 |
| **Strict（高精复核）** | `28*28*384` (`301056`) | `8s` / `1.0` | `12` 全扫 + 严格声画隔离 | `bf16` | 灰区样本二次复审 / 标定金标准 |

---

### Stage E5：有监督演进（Decision Head → LoRA + MarkerReadout）
**仅当 E1–E4 在验证集上未跨过业务门禁**（例如 `hard_neg_suggestive` 擦边误报仍高，或 `hardcore_anime` 召回不足）时启动，严格按投入由轻到重分两步：

1. **E5a 冻结 Thinker 特征 + `JevSlotHead` 训练（小时级低成本）**：
   - 准备 500–2,000 条片段级标注（重点过采样 `hard_neg_suggestive` 与难例正样本）。
   - 用 `JevEngine.extract_clip_feature` 离线导出 `features.pt`（每样本仅 ~8 KB），对比三种损失：
     - `brier_weight=0.0, rps_weight=0.0`（纯 CE）
     - `brier_weight=0.25, rps_weight=0.0`（CE + Brier）
     - `brier_weight=0.25, rps_weight=0.5`（CE + Brier + 有序 **RPS**，重点检验 `severity` 0~4 与 `explicit_level` 有序分级校准）
   - 命令：
     ```bash
     jkoffjev train-head --features ./exp/train_features.pt \
       --brier-weight 0.25 --rps-weight 0.5 \
       --out ./exp/head_ckpt
     ```
2. **E5b Thinker LoRA + `MarkerReadout` 联合微调（终极上限）**：
   - 参照 `jevtrainer-omni3b` 配方：对 Thinker 挂 LoRA（`r=32, alpha=64`、`lr=1e-4`、线性 warmup 3%–10%、1–2 epoch），混合通用多模态数据防遗忘，并加入 `p_none=0.05` 与 `full_vocab_loss`。
   - 架构升级为 `MarkerReadout`（assistant JSON 骨架 `<decision>` 占位符），把单切片 6 个问题合并成**绝对 1 次前向**，推理吞吐再翻倍。

---

## 4. 实验记录规范

每次实验在 `./exp/<exp_id>/` 下固化四样产物，确保 100% 可复现：
1. `cmd.sh`：精确 CLI 命令与 git commit hash；
2. `report.json` & `report.csv`：完整切片级原始输出；
3. `metrics.json`：按总览与 7 个切片拆分的 `PR-AUC`、`Recall@FPR=1%/3%`、`ECE`、`Brier`、灰区率、耗时与显存；
4. `error_cases.md`：抽样记录 Top-10 假阳性与 Top-10 假阴性的 `peak_start_sec` 与分项概率，驱动下一轮 Schema/数据迭代。
