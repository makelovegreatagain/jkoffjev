"""Unified CLI for jkoffjev: scan, prune, replay, calibrate, and train-head."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

from jkoffjev.config import (
    DEFAULT_MODEL_ID,
    AggregationConfig,
    CalibrationProfile,
    EarlyExitConfig,
    ModelLoadConfig,
    SamplingConfig,
    ScanConfig,
)
from jkoffjev.media.aggregator import replay_policy_on_report
from jkoffjev.model.pruner import prune_omni_to_thinker
from jkoffjev.pipeline import run_batch_scan
from jkoffjev.training.calibration import fit_temperature_and_bias, save_calibration_profile
from jkoffjev.training.head_trainer import HeadTrainConfig, train_slot_head


def _load_labels_jsonl(path: Path) -> dict[str, int]:
    """Load binary labels from JSONL with keys {file_path or filename, label}."""
    labels: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            key = str(item.get("file_path") or item.get("filename") or "")
            if key:
                labels[key] = int(item["label"])
    return labels


def _cmd_scan(args: argparse.Namespace) -> int:
    cfg = ScanConfig(
        inputs=[Path(p) for p in args.inputs],
        schema_path=Path(args.schema) if args.schema else None,
        calibration_path=Path(args.calibration) if args.calibration else None,
        output_json=Path(args.output_json) if args.output_json else None,
        output_csv=Path(args.output_csv) if args.output_csv else None,
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
        recursive=not args.no_recursive,
        permutation_check=args.permutation_check,
        model=ModelLoadConfig(
            model_id_or_path=args.model,
            backend=args.backend,
            readout_mode=args.readout,
            dtype=args.dtype,
            device_map=args.device_map,
            attn_implementation=args.attn_impl,
            load_in_4bit=args.load_in_4bit,
            load_in_8bit=args.load_in_8bit,
            head_path=args.head_path,
            lora_path=args.lora_path,
        ),
        sampling=SamplingConfig(
            num_clips=args.num_clips,
            clip_duration_sec=args.clip_duration,
            fps=args.fps,
            max_pixels=args.max_pixels,
            golden_order=not args.sequential_order,
            use_audio=not args.no_audio,
            interleave_av=args.interleave_av,
            strict_modality_isolation=args.strict_modality_isolation,
            coarse_to_fine=args.coarse_to_fine,
            fine_extra_clips=args.fine_extra_clips,
        ),
        early_exit=EarlyExitConfig(
            enabled=args.early_exit,
            single_clip_prob=args.early_exit_prob,
            require_hardcore_for_single=not args.early_exit_any_level,
            consecutive_clips=args.early_exit_consecutive,
            consecutive_prob=args.early_exit_consecutive_prob,
        ),
        aggregation=AggregationConfig(
            method=args.aggregation,
            topk=args.topk,
            noisy_or_alpha=args.noisy_or_alpha,
            adult_threshold=args.adult_threshold,
            uncertain_threshold=args.uncertain_threshold,
        ),
    )

    def on_progress(idx: int, total: int, rec: dict[str, Any]) -> None:
        if args.quiet:
            return
        name = Path(rec["file_path"]).name
        if rec.get("status") != "ok":
            print(f"[{idx}/{total}] ERROR  {name}: {rec.get('error')}", file=sys.stderr)
            return
        agg = rec["aggregation"]
        flag = " (早停)" if agg.get("early_exited") else ""
        print(
            f"[{idx}/{total}] {agg['verdict'].upper():9s} "
            f"p={agg['is_adult_prob']:.3f} level={agg.get('explicit_level') or '-':10s} "
            f"clips={agg['clips_scanned']}{flag}  {name}"
        )

    records = run_batch_scan(cfg, progress_callback=on_progress)
    if not args.quiet:
        counts = {"adult": 0, "uncertain": 0, "safe": 0, "error": 0}
        for r in records:
            if r.get("status") != "ok":
                counts["error"] += 1
            else:
                counts[r["aggregation"]["verdict"]] += 1
        print(
            f"\n扫描完成：共 {len(records)} 个文件 | "
            f"adult={counts['adult']} uncertain={counts['uncertain']} "
            f"safe={counts['safe']} error={counts['error']}"
        )
    return 0


def _cmd_prune(args: argparse.Namespace) -> int:
    report = prune_omni_to_thinker(
        src_dir=args.src,
        dst_dir=args.dst,
        key_format=args.key_format,
        max_shard_size_gb=args.max_shard_gb,
    )
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.report).read_text(encoding="utf-8"))
    records = data.get("files", data) if isinstance(data, dict) else data
    labels = _load_labels_jsonl(Path(args.labels)) if args.labels else None

    policies: list[tuple[str, AggregationConfig, EarlyExitConfig]] = [
        (
            "full_topk2",
            AggregationConfig(method="topk_mean", topk=2, adult_threshold=args.adult_threshold, uncertain_threshold=args.uncertain_threshold),
            EarlyExitConfig(enabled=False),
        ),
        (
            "full_noisy_or",
            AggregationConfig(method="noisy_or", noisy_or_alpha=0.85, adult_threshold=args.adult_threshold, uncertain_threshold=args.uncertain_threshold),
            EarlyExitConfig(enabled=False),
        ),
        (
            "full_max",
            AggregationConfig(method="max", adult_threshold=args.adult_threshold, uncertain_threshold=args.uncertain_threshold),
            EarlyExitConfig(enabled=False),
        ),
        (
            "early_exit_strict_topk2",
            AggregationConfig(method="topk_mean", topk=2, adult_threshold=args.adult_threshold, uncertain_threshold=args.uncertain_threshold),
            EarlyExitConfig(enabled=True, single_clip_prob=0.96, require_hardcore_for_single=True, consecutive_clips=2, consecutive_prob=0.90),
        ),
        (
            "early_exit_balanced_topk2",
            AggregationConfig(method="topk_mean", topk=2, adult_threshold=args.adult_threshold, uncertain_threshold=args.uncertain_threshold),
            EarlyExitConfig(enabled=True, single_clip_prob=0.92, require_hardcore_for_single=False, consecutive_clips=2, consecutive_prob=0.85),
        ),
        (
            "early_exit_fast_max",
            AggregationConfig(method="max", adult_threshold=args.adult_threshold, uncertain_threshold=args.uncertain_threshold),
            EarlyExitConfig(enabled=True, single_clip_prob=0.88, require_hardcore_for_single=False, consecutive_clips=2, consecutive_prob=0.80),
        ),
    ]

    results = [
        replay_policy_on_report(records, agg, ee, labels_by_path=labels, policy_name=name).to_dict()
        for name, agg, ee in policies
    ]
    output_text = json.dumps({"policies": results}, indent=2, ensure_ascii=False)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_text, encoding="utf-8")
    print(output_text)
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.report).read_text(encoding="utf-8"))
    records = data.get("files", data) if isinstance(data, dict) else data
    labels_map = _load_labels_jsonl(Path(args.labels))

    logit_rows: list[list[float]] = []
    target_rows: list[int] = []

    for rec in records:
        if rec.get("status") != "ok":
            continue
        fpath = str(rec.get("file_path", ""))
        fname = Path(fpath).name
        if fpath not in labels_map and fname not in labels_map:
            continue
        y_bin = labels_map.get(fpath, labels_map.get(fname))
        assert y_bin is not None

        # Use the peak clip's raw logits for the target question.
        clips = rec.get("clips", [])
        if not clips:
            continue
        peak_idx = rec.get("aggregation", {}).get("peak_clip_index")
        peak_clip = next((c for c in clips if c.get("clip_index") == peak_idx), clips[0])
        q_res = peak_clip.get("questions", {}).get(args.question, {})
        raw = q_res.get("raw_logits")
        if not raw or "yes" not in raw or "no" not in raw:
            continue
        # For NoulQuestion: index 0 = yes, index 1 = no.
        logit_rows.append([float(raw["yes"]), float(raw["no"])])
        target_rows.append(0 if int(y_bin) == 1 else 1)

    if len(logit_rows) < 4:
        print(
            f"校准失败：匹配到的有效样本数不足（仅 {len(logit_rows)} 条，至少需要 4 条）。",
            file=sys.stderr,
        )
        return 1

    logits_t = torch.tensor(logit_rows, dtype=torch.float32)
    labels_t = torch.tensor(target_rows, dtype=torch.long)
    res = fit_temperature_and_bias(
        logits_t,
        labels_t,
        question_name=args.question,
        fit_bias=not args.no_bias,
    )
    profile = CalibrationProfile(questions={args.question: res.calibration})
    save_calibration_profile(profile, args.out, diagnostics={args.question: res.to_dict()})
    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_train_head(args: argparse.Namespace) -> int:
    payload = torch.load(args.features, map_location="cpu", weights_only=True)
    summary = train_slot_head(
        features=payload["features"],
        labels=payload["labels"],
        counts=payload["counts"],
        output_dir=args.out,
        config=HeadTrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            brier_weight=args.brier_weight,
            rps_weight=args.rps_weight,
            max_slots=args.max_slots,
        ),
    )
    print(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jkoffjev",
        description="Qwen2.5-Omni-3B Thinker-Only + Jev System-One 音画成人视频自动识别工具",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- scan ---
    p_scan = sub.add_parser("scan", help="批量扫描本地视频/图片并输出 JSON/CSV 报告")
    p_scan.add_argument("inputs", nargs="+", help="待扫描的视频/图片文件或目录路径")
    p_scan.add_argument("--backend", choices=["qwen_omni", "tiny_thinker", "mock"], default="qwen_omni", help="模型后端（本地无权重联调可用 mock 或 tiny_thinker）")
    p_scan.add_argument("--model", default=DEFAULT_MODEL_ID, help=f"模型 ID 或本地目录（默认 {DEFAULT_MODEL_ID}，也支持 Qwen/Qwen2.5-Omni-3B 及 prune 产物）")
    p_scan.add_argument("--readout", choices=["auto", "marker", "kv_branch"], default="auto", help="读出模式：auto（jevtrainer 权重自动用 marker 单次前向出全题，原版 3B 用 kv_branch）")
    p_scan.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="bfloat16")
    p_scan.add_argument("--device-map", default="auto")
    p_scan.add_argument("--attn-impl", default=None, help="注意力实现（如 flash_attention_2 / sdpa）")
    p_scan.add_argument("--load-in-4bit", action="store_true", help="启用 bitsandbytes 4bit NF4 量化")
    p_scan.add_argument("--load-in-8bit", action="store_true", help="启用 bitsandbytes 8bit 量化")
    p_scan.add_argument("--head-path", default=None, help="可选：加载微调好的 Jev Decision Head 目录")
    p_scan.add_argument("--lora-path", default=None, help="可选：加载 PEFT LoRA adapter 目录")
    p_scan.add_argument("--schema", default=None, help="自定义 Jev Schema YAML 文件路径")
    p_scan.add_argument("--calibration", default=None, help="概率校准参数 JSON 文件路径")
    p_scan.add_argument("--output-json", default=None, help="输出详细 JSON 报告路径")
    p_scan.add_argument("--output-csv", default=None, help="输出汇总 CSV 报告路径")
    p_scan.add_argument("--checkpoint", default=None, help="JSONL 断点续扫状态文件路径")
    p_scan.add_argument("--no-recursive", action="store_true", help="不递归扫描子目录")
    p_scan.add_argument("--num-clips", type=int, default=8, help="长视频均匀采样窗口数")
    p_scan.add_argument("--clip-duration", type=float, default=6.0, help="单个采样窗口时长（秒）")
    p_scan.add_argument("--fps", type=float, default=1.0, help="单窗口抽帧帧率")
    p_scan.add_argument("--max-pixels", type=int, default=28 * 28 * 256, help="单帧最大像素上限（默认 28*28*256）")
    p_scan.add_argument("--sequential-order", action="store_true", help="按时间顺序抽窗（默认采用中后段优先的黄金顺序）")
    p_scan.add_argument("--no-audio", action="store_true", help="禁用音频抽取")
    p_scan.add_argument("--interleave-av", action=argparse.BooleanOptionalAction, default=None, help="是否启用 2s chunk 音画交错（默认 auto：marker/jevtrainer-omni3b 自动开启）")
    p_scan.add_argument("--strict-modality-isolation", action="store_true", help="严格声画隔离：视觉/音频专属问题分别独立 Prefill")
    p_scan.add_argument("--permutation-check", action="store_true", help="二元问题启用选项顺序翻转均值去偏")
    p_scan.add_argument("--early-exit", action=argparse.BooleanOptionalAction, default=False, help="是否启用高置信早停（默认关闭以便收集完整切片做实验）")
    p_scan.add_argument("--early-exit-prob", type=float, default=0.96, help="单窗早停概率阈值")
    p_scan.add_argument("--early-exit-any-level", action="store_true", help="单窗早停不强制要求 explicit_level=hardcore")
    p_scan.add_argument("--early-exit-consecutive", type=int, default=2, help="连续高分早停窗口数")
    p_scan.add_argument("--early-exit-consecutive-prob", type=float, default=0.90, help="连续高分早停概率阈值")
    p_scan.add_argument("--coarse-to-fine", action="store_true", help="灰区样本自动触发二阶段局部加密补采")
    p_scan.add_argument("--fine-extra-clips", type=int, default=2, help="二阶段精扫补采窗口数")
    p_scan.add_argument("--aggregation", choices=["topk_mean", "noisy_or", "max"], default="topk_mean")
    p_scan.add_argument("--topk", type=int, default=2, help="topk_mean 聚合的 k 值")
    p_scan.add_argument("--noisy-or-alpha", type=float, default=0.85, help="noisy_or 阻尼系数")
    p_scan.add_argument("--adult-threshold", type=float, default=0.70, help="三态判定 adult 阈值")
    p_scan.add_argument("--uncertain-threshold", type=float, default=0.35, help="三态判定 uncertain 阈值")
    p_scan.add_argument("--quiet", action="store_true", help="静默模式，不打印逐文件日志")
    p_scan.set_defaults(func=_cmd_scan)

    # --- prune ---
    p_prune = sub.add_parser("prune", help="离线流式剥离 Qwen2.5-Omni 中的 Talker 与 Token2Wav，导出纯 Thinker 权重")
    p_prune.add_argument("--src", required=True, help="原始 Qwen2.5-Omni 本地目录")
    p_prune.add_argument("--dst", required=True, help="导出的纯 Thinker 目录")
    p_prune.add_argument("--key-format", choices=["universal", "v5"], default="universal", help="输出权重键名格式（默认 universal 兼容 transformers 4.x/5.x）")
    p_prune.add_argument("--max-shard-gb", type=float, default=4.5, help="单个 safetensors 分片上限（GB）")
    p_prune.set_defaults(func=_cmd_prune)

    # --- replay ---
    p_replay = sub.add_parser("replay", help="基于全量扫描 JSON 离线回放多种聚合与早停策略实验")
    p_replay.add_argument("--report", required=True, help="全量扫描生成的 JSON 报告路径")
    p_replay.add_argument("--labels", default=None, help="可选：真实标签 JSONL（用于计算 Precision/Recall/F1/FPR）")
    p_replay.add_argument("--adult-threshold", type=float, default=0.70)
    p_replay.add_argument("--uncertain-threshold", type=float, default=0.35)
    p_replay.add_argument("--out", default=None, help="保存回放对比结果 JSON 路径")
    p_replay.set_defaults(func=_cmd_replay)

    # --- calibrate ---
    p_cal = sub.add_parser("calibrate", help="拟合后验温度缩放与先验偏置，输出 calibration.json")
    p_cal.add_argument("--report", required=True, help="扫描生成的 JSON 报告路径")
    p_cal.add_argument("--labels", required=True, help="真实标签 JSONL（含 file_path/filename 与 label 0/1）")
    p_cal.add_argument("--question", default="is_adult", help="目标 noul 问题名（默认 is_adult）")
    p_cal.add_argument("--no-bias", action="store_true", help="仅拟合温度 T，不拟合先验偏置")
    p_cal.add_argument("--out", required=True, help="输出 calibration.json 路径")
    p_cal.set_defaults(func=_cmd_calibrate)

    # --- train-head ---
    p_train = sub.add_parser("train-head", help="使用离线提取的 Thinker 特征训练 Jev-Omni 风格 Decision Head")
    p_train.add_argument("--features", required=True, help="包含 {features, labels, counts} 的 .pt 文件")
    p_train.add_argument("--out", required=True, help="输出 head.pt 与 decision_config.json 的目录")
    p_train.add_argument("--epochs", type=int, default=80)
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--lr", type=float, default=1e-2)
    p_train.add_argument("--brier-weight", type=float, default=0.25)
    p_train.add_argument("--rps-weight", type=float, default=0.0, help="有序分级题可选 Ranked Probability Score 损失权重")
    p_train.add_argument("--max-slots", type=int, default=256)
    p_train.set_defaults(func=_cmd_train_head)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
