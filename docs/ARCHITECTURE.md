# jkoffjev 系统架构文档

本文档深入说明 `jkoffjev` 如何将 **Qwen2.5-Omni-3B** 改造为纯 Thinker 的 **Jev（System One）** 音画多模态决策引擎，重点解析权重剥离、TMRoPE 下的 KV Cache 分支复用、声画隔离模式及演进路线。

---

## 1. 为什么是 Qwen2.5-Omni-3B Thinker-Only + Jev？

| 痛点 | 传统 VLM 自回归方案 | `jkoffjev`（Thinker-Only + Jev） |
|---|---|---|
| 只有画面没有声音 | 无法利用呻吟、喘息等关键音频线索 | 保留 Qwen2.5-Omni 原生 Audio Tower + ViT，音画联合感知 |
| 完整 Omni 模型笨重 | 加载 Talker + Token2Wav（DiT 声码器），浪费数 GB 显存 | 仅加载 `Qwen2_5OmniThinkerForConditionalGeneration`，Talker 0 字节入显存 |
| `generate()` 慢且易漂移 | 逐 token 自回归生成 JSON，延迟高、易格式错误，且审核色情内容时常触发安全拒答 | 单次前向直接读出受限单 token 锚点 logits / Decision Head，零生成、低延迟、抗拒答 |
| 多维判定重复编码 | 问 6 个问题重复编码视频 6 遍 | 共享前缀 Prefill + KV Cache 零拷贝截断复用，多模态编码只跑 1 次 |

---

## 2. 彻底丢弃 Talker 的两层保障

`Qwen/Qwen2.5-Omni-3B` 官方 checkpoint 由三组权重构成：
- `thinker.*`：视觉编码器（ViT）、音频编码器（Audio Tower）、Qwen2.5-3B LLM 主干与 `lm_head`；
- `talker.*`：双轨自回归语音 token 解码器（丢弃）；
- `token2wav.*`：DiT + BigVGAN 波形合成器（丢弃）。

### 2.1 运行时直载保障（`src/jkoffjev/model/thinker_loader.py`）
- 直接调用 `Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(...)`，绝不先实例化完整 `Qwen2_5OmniForConditionalGeneration` 再 `del model.talker`。
- 兼容原始复合 `config.json`（含 `thinker_config`）以及裁剪后的平铺 `config.json`。
- 加载后执行运行时强校验：`verify_thinker_only(model)` 断言模型树及 `state_dict` 键名中不存在任何 `talker` 或 `token2wav` 模块/参数。

### 2.2 离线流式裁剪工具（`src/jkoffjev/model/pruner.py`）
- 通过 `safetensors.safe_open` 纯 CPU 按需流式读取源仓库分片：
  - 过滤并完全丢弃 `talker.*` 与 `token2wav.*`；
  - 对 `thinker.*` 键剥离 `thinker.` 前缀（默认 `universal` 通用格式，同时兼容 `transformers` 4.52+ 与 5.x 的权重重映射规则，也支持显式指定 `v5` 规范键名）；
  - 将 `config.json` 中的 `thinker_config` 提取为独立顶层配置（`model_type: "qwen2_5_omni_thinker"`），复制 tokenizer/processor 文件，并输出 `prune_manifest.json` 审计裁剪结果。

---

## 3. TMRoPE 共享前缀与 KV Cache 零拷贝分支复用

Qwen2.5-Omni Thinker 使用 **TMRoPE（3D Time-aligned Multimodal RoPE）**，位置编码为三维张量 `(3, batch, seq_len)`，在多模态 Prefill 时计算并缓存 `rope_deltas`。这是复用前缀缓存时最容易踩坑的地方。

### 3.1 精确复用流程（`src/jkoffjev/model/backends.py` + `src/jkoffjev/jev/engine.py`）

```mermaid
sequenceDiagram
    participant Clip as ClipSample (Frames + 16kHz Audio)
    participant Thinker as Qwen2_5OmniThinker
    participant Cache as DynamicCache (len = L)
    participant Readout as LogitReadout / DecisionHead

    Clip->>Thinker: Prefill 1次: [system + user(video, audio)] (use_cache=True)
    Thinker-->>Cache: 写入 Prefix KV (长度 L) & 保存 rope_deltas (clone)
    loop 每个问题 q_i (后缀长度 m ≈ 25~50 tokens)
        Note over Thinker: 构造 3D position_ids = arange(L, L+m) + rope_deltas
        Thinker->>Cache: 单次 forward(input_ids=q_i, position_ids, cache/past_key_values)
        Thinker-->>Readout: 返回末位 vocab_logits & last_hidden_state
        Thinker->>Cache: truncate_kv_cache(Cache, target_len=L) → cache.crop(-m)
    end
```

### 3.2 跨版本 `transformers` 4.x / 5.x 兼容与显存/速度零副作用优化
通过实测验证，我们在代码中统一封装了以下版本差异与推理优化（借鉴自 `Jev-Omni` 与 `jevtrainer`，数学输出等价）：
1. **Prefill 绕过 `lm_head` + 单 Token 投影**：Prefill 阶段直接调用 Thinker backbone（`model.model`），完全跳过未使用的 `[1, L, 152064]` 词表矩阵乘（长切片省 ~1 GB 瞬时显存）；分支评估直接从 backbone 取最后 1 个位置的隐状态（不再传 `output_hidden_states=True` 缓存全部 36 层），零样本模式下仅对该 1 个 token 调用 `lm_head`，Decision Head 模式下彻底跳过 `lm_head`。
2. **截断 Whisper 300s 静音 Padding（`trim_audio_padding`）**：`Qwen2_5OmniProcessor` 默认把短音频也 pad 到 300 秒；我们在送入 GPU 前按 `feature_attention_mask` 有效长度截断 `input_features[..., :n]`，实测 Audio Tower 输出 bit-for-bit 完全一致。
3. **Cache 参数与返回值名**：自动探测 `model.forward` 签名，优先使用 `cache`（`transformers 5.x`），低版本回退 `past_key_values`（`transformers 4.x`）。
4. **`DynamicCache.crop` 语义**：`transformers 5.x` 要求传入负整数 `-tokens_to_remove`（传正整数会抛 `ValueError`），而 `4.x` 同样支持负整数表示裁剪尾部 `tokens_to_remove` 个 token；我们封装了 `truncate_kv_cache(cache, target_len)` 并在裁剪后断言 `cache.get_seq_length() == target_len`。
5. **3D Position IDs 精确对齐**：显式传入 `position_ids = arange(L, L+m).view(1, 1, -1).expand(3, 1, -1) + rope_deltas`，在真实 `Qwen2_5OmniThinkerForConditionalGeneration` 实例上已验证：分支缓存前向与无缓存整句前向的末位 logits 和隐藏状态最大绝对误差 `< 1e-6`（FP32 机器精度级别一致）。
6. **安全的 Chat Template 渲染**：优先调用 `tokenizer.apply_chat_template` 避免部分 `processor.apply_chat_template` 对语音输出 system prompt 的多余校验，全程使用 `torch.inference_mode()`。

---

## 4. 声画共享 vs `--strict-modality-isolation`

- **默认共享模式**：每个切片做 1 次 `[video + audio]` Prefill，6 个问题全部复用同一份 KV Cache。
- **严格隔离模式（`--strict-modality-isolation`）**：
  - `modality_requires == "any"` 的问题（如 `is_adult`、`explicit_level`、`severity`）使用音画联合 Prefix；
  - `modality_requires == "visual"` 的问题（`visual_explicit`、`content_style`）单独使用纯视觉 Prefix（不喂音频）；
  - `modality_requires == "audio"` 的问题（`audio_explicit`）单独使用纯音频 Prefix（不喂画面）。
  - 同一模态内的多个问题仍然共享各自模态的 KV Cache。

---

## 5. 长视频采样、聚合与实验闭环

1. **探测（`media/prober.py`）**：`ffprobe` 获取时长、分辨率、编码及是否存在音轨；无音轨视频与单图直接兼容。
2. **采样（`media/sampler.py`）**：
   - 短视频（≤ 20s）：1~2 窗覆盖；
   - 长视频：跳过片头/片尾各 5%（可配），均匀划窗，默认按 **黄金位置顺序（55% 中后段优先向两侧展开）** 排序；
   - 画面按 Qwen2.5 空间因子 `28`（`patch_size=14 × merge=2`）自适应等比缩放至 `max_pixels` 内；
   - 音频通过 `ffmpeg` 直接解码为 16kHz 单声道 `float32` PCM 波形，无需重编码临时音视频文件。
3. **聚合与早停（`media/aggregator.py`）**：
   - 支持 `topk_mean`（默认 `k=2`）、`noisy_or`、`max` 三种聚合器；
   - 映射为三态结论：`adult` / `uncertain` / `safe`；
   - 可选开启二阶段灰区精扫（`--coarse-to-fine`）与高置信早停（`--early-exit`）；
   - 默认关闭早停以方便在验证集采集完整切片概率，配合 `jkoffjev replay` 离线回放所有策略组合做定量实验。

---

## 6. 模块边界与扩展点

```text
src/jkoffjev/
├── config.py             # 全量强类型配置
├── model/
│   ├── thinker_loader.py # Thinker-Only 安全加载器与断言校验
│   ├── pruner.py         # safetensors 离线流式裁剪 Talker & Token2Wav
│   └── backends.py       # ModelBackend 协议 / QwenOmniThinkerBackend / TinyThinker / Mock
├── jev/
│   ├── schema.py         # Noul / Choice / Score 与 YAML Schema 解析
│   ├── prompts.py        # 选项锚点格式化与严格单 token 校验
│   ├── readout.py        # ZeroShotLogitReadout + 温度/先验校准 + 置换去偏
│   ├── decision_head.py  # Jev-Omni 风格 JevSlotHead (_Head256) 与 MultiTaskDecisionHead
│   └── engine.py         # JevEngine: 共享 Prefix + KV Cache 分支 + 声画隔离编排
├── media/                # ffprobe 探测 / FFmpeg 抽帧抽音 / 聚合与离线 Replay
├── training/             # 温度/Platt 校准器与 Decision Head 离线特征训练器
├── report/               # JSONL 断点续扫 / JSON 详细证据 & CSV 汇总导出
└── cli.py                # 统一 CLI (scan / prune / calibrate / replay / train-head)
```
