# Jev Schema 自定义、概率校准与 Decision Head 微调指南

本文档说明如何配置 `jkoffjev` 的 Jev 判定 Schema、解读三态输出，以及如何从**零样本 Logit 读出**平滑演进到**概率校准**与 **Jev-Omni 风格 Decision Head 微调**。

---

## 1. Jev 三种强类型原语

`jkoffjev` 借鉴 TypeSafe AI 的 Jev（System One）接口契约，所有判断问题严格归属三种类型之一，全程零自回归解码：

### 1.1 `noul`（校准二元概率）
- **输入**：二元问题 `prompt`、`yes_label`、`no_label`、`threshold`。
- **底层锚点**：单 token 字母 `A`（Yes）与 `B`（No）。
- **数学定义**：
  $$p = \frac{\exp((z_A - b_A) / T)}{\exp((z_A - b_A) / T) + \exp((z_B - b_B) / T)}$$
  其中 $T > 0$ 为温度系数，$b_A, b_B$ 为可选先验去偏量。
- **返回字段**：`prob`（`0~1`）、`verdict`（`prob >= threshold`）、`confidence`（$1 - H(p)/\ln 2$）、`raw_logits`。

### 1.2 `choice`（互斥多分类）
- **输入**：最多 255 个互斥标签及描述（零样本单 token 锚点默认支持 `A..Z`，Decision Head 支持最多 256 槽位）。
- **数学定义**：$P = \text{softmax}((z - b) / T)$。
- **返回字段**：`winner`、`probs`（完整字典）、`entropy`（$H(P)$）、`confidence`（$1 - H(P)/\ln K$）。

### 1.3 `score`（有序分级期望）
- **输入**：有序档位字典（如 `"0"` 到 `"4"`，各映射标准分值 $v_i \in [0, 1]$）。
- **数学定义**：
  $$\text{score} = \sum_{i} p_i v_i, \qquad \text{std} = \sqrt{\sum_{i} p_i (v_i - \text{score})^2}$$
- **返回字段**：`score`（连续分值 `0~1`）、`std`（分布不确定度）、`bucket_probs`、`confidence`。

---

## 2. 默认 Schema 与自定义扩展

默认 Schema 位于 [`configs/adult_content_v1.yaml`](../configs/adult_content_v1.yaml)，包含 6 个互补维度：

| 问题名 | 类型 | 模态依赖 | 说明 |
|---|---|---|---|
| `is_adult` | `noul` | 音画联合 | 是否属于露骨成人/色情影片（核心总判定） |
| `explicit_level` | `choice` | 音画联合 | `normal` / `suggestive` / `softcore` / `hardcore` 四级尺度 |
| `visual_explicit` | `noul` | `visual` | 视觉画面是否含露骨色情内容 |
| `audio_explicit` | `noul` | `audio` | 音频轨是否含明显色情声音特征（无音轨时自动置 `not_applicable`） |
| `content_style` | `choice` | `visual` | `live_action`（真人）/ `animation`（二次元/3D）/ `unclear` |
| `severity` | `score` | 音画联合 | 0~4 档映射为 `0.0~1.0` 连续严重度及不确定度 |

### 模态依赖与 `--strict-modality-isolation`

- 问题可声明 `modality_requires: visual | audio | any`：
  - 当视频无音轨或输入为纯图片时，`modality_requires: audio` 的问题自动跳过并标记 `status: "not_applicable"`。
- **默认模式（共享前缀缓存）**：所有问题复用同一份“音+画” Thinker Prefill KV Cache，单片段只需一次编码，吞吐最高。
- **严格隔离模式（`--strict-modality-isolation`）**：
  - 带 `modality_requires: visual` 的问题改用**纯视觉 Prefix** 评估；
  - 带 `modality_requires: audio` 的问题改用**纯音频 Prefix** 评估；
  - 可完全消除画面对音频判断（或音频对画面判断）的跨模态泄漏，代价是每片段多 1~2 次 Prefill，适合高纯度审核与消融实验。

### 自定义 YAML 示例

复制 `configs/adult_content_v1.yaml` 修改后，通过 `--schema my_schema.yaml` 传入即可：

```yaml
name: custom_moderation_v1
system_prompt: "You are an objective media classifier. Output only the option key."
questions:
  is_adult:
    type: noul
    prompt: "Does this clip contain explicit pornography?"
    threshold: 0.70
  has_mosaic:
    type: noul
    modality_requires: visual
    prompt: "Does this clip contain obvious genital censorship mosaic or blur?"
    threshold: 0.60
```

---

## 3. 视频级三态判定与聚合策略

视频级结论采用**三态输出**，将高置信与灰区样本清晰分离：

| 三态结论 (`verdict`) | 默认判定区间 | 典型含义 |
|---|---|---|
| `adult` | `video_prob >= 0.70` | 高置信成人内容 |
| `uncertain` | `0.35 <= video_prob < 0.70` | 擦边/灰区/局部低置信，适合二阶段精扫或人工复核 |
| `safe` | `video_prob < 0.35` | 正常安全内容 |

### 片段 → 全片聚合方法

- **`topk_mean`（默认，`k=2`）**：取 `is_adult` 概率最高的 $k$ 个片段均值。相比全局平均不会被大量剧情片段稀释，相比纯 `max` 能过滤单帧偶发误报。
- **`noisy_or`**：$P = 1 - \prod_i (1 - \alpha p_i)$，带阻尼系数 $\alpha$（默认 `0.85`）。
- **`max`**：取全片最高单片段概率，追求极限召回率。

### 早停与采样策略实验（离线 Replay）

由于最优早停阈值与采样预算高度依赖你的实际视频库分布（短视频 vs 长剧情片），推荐采用**两步实验法**：

1. 在 50~200 条带标注的验证视频上，用 `--no-early-exit` 跑一次完整扫描并保存 `full_scan.json`（保留每个切片的时间戳与全部维度概率）。
2. 使用离线回放命令零成本批量扫参数，无需重复跑 GPU 推理：

```bash
jkoffjev replay \
  --report full_scan.json \
  --labels val_labels.jsonl \
  --out policy_sweep.json
```

`replay` 会对比不同 `aggregation`（`topk_mean` / `noisy_or` / `max`）、不同早停规则（单窗阈值 / 连续双窗阈值）下的 **Precision / Recall / F1 / FPR / 平均节省切片比例**，帮你直接选出最优生产参数。

---

## 4. 概率校准（Temperature / Platt Scaling）

零样本 LLM 的原始 softmax 概率往往偏极端（过度自信，ECE 偏高）。只需少量验证集（如 100~300 条标注样本）即可在不改动模型权重的情况下拟合校准参数：

```bash
jkoffjev calibrate \
  --report full_scan.json \
  --labels val_labels.jsonl \
  --question is_adult \
  --out calibration.json
```

产物 `calibration.json` 包含：
- 每个问题的最优 `temperature`（温度缩放 $T$）与 `bias`（先验偏置 / Platt 截距）
- 校准前后的 **ECE（Expected Calibration Error）**、**Brier Score**、**NLL（Log Loss）** 对比指标

推理时直接加载：

```bash
jkoffjev scan /path/to/videos --calibration calibration.json ...
```

---

## 5. 演进路线：Jev-Omni 风格 Decision Head 微调

当你积累了数百到数千条标注片段，希望进一步提升准确率、消除 prompt 敏感度或压低误报率时，可以无缝切换到 `JevDecisionHead`：

### 架构设计（参照 `Jev-Omni` `_Head256`）

```text
Thinker 末层隐藏状态 h_last ∈ R^d (Qwen2.5-3B 为 d=2048)
   │
   ▼  特征标准化 (训练集 running/static 统计量 buffer: mu, sd)
h_norm = (h_last.float() - mu) / clamp(sd, min=1e-5)
   │
   ▼  线性槽位投影 (max_slots = 256)
logits = Linear(d -> 256)(h_norm)
   │
   ▼  按题目有效选项数 counts 做掩码
masked_logits = logits.masked_fill(arange(256) >= counts, -1e30)
```

- **两阶段极速训练**：
  1. 冻结 Thinker，提取标注片段的末层隐藏状态保存为 `features.pt`（每样本仅 ~8 KB FP32）。
  2. 运行 `jkoffjev train-head --features features.pt --out ./head_ckpt`，在纯 CPU 或单卡上几秒到几分钟即可训练完毕，并自动写出：
     - `head.pt`（含 `mu`、`sd` buffer 与线性层权重）
     - `decision_config.json`（隐藏维度、槽位数、校准温度与训练指标）
- **进阶 LoRA 联合微调**：若冻结特征不足以区分极难灰区（如医学科普 vs 情色、二次元擦边 vs 里番），可加载 `peft` 对 Thinker 的注意力投影层挂 LoRA，与 `JevDecisionHead` 端到端联合训练（Cross-Entropy + Brier 联合损失）。
