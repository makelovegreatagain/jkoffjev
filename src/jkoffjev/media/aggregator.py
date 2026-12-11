"""Clip-to-video aggregation, tri-state verdicts, early exit, and offline policy replay."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from jkoffjev.config import AggregationConfig, EarlyExitConfig, VerdictState
from jkoffjev.jev.schema import QuestionResult
from jkoffjev.media.sampler import ClipWindow


@dataclass
class ClipEvaluation:
    """All Jev question outputs and timing telemetry for a single clip window."""

    window: ClipWindow
    results: dict[str, QuestionResult]
    has_audio: bool
    num_frames: int
    elapsed_ms: float

    def primary_prob(self, primary_question: str = "is_adult") -> float:
        res = self.results.get(primary_question)
        if res is None or res.status != "ok":
            return 0.0
        if res.kind == "noul" and res.prob is not None:
            return float(res.prob)
        if res.kind == "score" and res.score is not None:
            return float(res.score)
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_index": self.window.clip_index,
            "start_sec": round(self.window.start_sec, 3),
            "end_sec": round(self.window.end_sec, 3),
            "stage": self.window.stage,
            "has_audio": self.has_audio,
            "num_frames": self.num_frames,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "questions": {k: v.to_dict() for k, v in self.results.items()},
        }


@dataclass
class VideoAggregation:
    """Video-level tri-state verdict and aggregated multimodal scores."""

    verdict: VerdictState
    is_adult_prob: float
    explicit_level: str | None
    severity_score: float | None
    visual_prob: float | None
    audio_prob: float | None
    content_style: str | None
    peak_clip_index: int | None
    peak_start_sec: float | None
    peak_end_sec: float | None
    clips_scanned: int
    early_exited: bool = False
    early_exit_reason: str | None = None
    aggregation_method: str = "topk_mean"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "is_adult_prob": round(self.is_adult_prob, 6),
            "explicit_level": self.explicit_level,
            "severity_score": round(self.severity_score, 6) if self.severity_score is not None else None,
            "visual_prob": round(self.visual_prob, 6) if self.visual_prob is not None else None,
            "audio_prob": round(self.audio_prob, 6) if self.audio_prob is not None else None,
            "content_style": self.content_style,
            "peak_clip_index": self.peak_clip_index,
            "peak_start_sec": round(self.peak_start_sec, 3) if self.peak_start_sec is not None else None,
            "peak_end_sec": round(self.peak_end_sec, 3) if self.peak_end_sec is not None else None,
            "clips_scanned": self.clips_scanned,
            "early_exited": self.early_exited,
            "early_exit_reason": self.early_exit_reason,
            "aggregation_method": self.aggregation_method,
        }


def _aggregate_probs(probs: list[float], config: AggregationConfig) -> float:
    if not probs:
        return 0.0
    if config.method == "max":
        return float(max(probs))
    if config.method == "topk_mean":
        k = max(1, min(len(probs), int(config.topk)))
        top_vals = sorted(probs, reverse=True)[:k]
        return float(sum(top_vals) / k)
    if config.method == "noisy_or":
        alpha = min(max(float(config.noisy_or_alpha), 0.0), 1.0)
        prod_safe = 1.0
        for p in probs:
            prod_safe *= 1.0 - alpha * min(max(p, 0.0), 1.0)
        return float(1.0 - prod_safe)
    raise ValueError(f"Unsupported aggregation method: {config.method!r}")


def classify_tristate(prob: float, config: AggregationConfig) -> VerdictState:
    """Map an aggregated adult probability into tri-state adult / uncertain / safe."""
    if prob >= config.adult_threshold:
        return "adult"
    if prob >= config.uncertain_threshold:
        return "uncertain"
    return "safe"


def should_early_exit(
    evaluations: list[ClipEvaluation],
    early_cfg: EarlyExitConfig,
    *,
    primary_question: str = "is_adult",
) -> tuple[bool, str | None]:
    """Determine whether high-confidence evidence justifies stopping remaining clips."""
    if not early_cfg.enabled or not evaluations:
        return False, None

    latest = evaluations[-1]
    latest_prob = latest.primary_prob(primary_question)
    level_res = latest.results.get("explicit_level")
    level_winner = level_res.winner if (level_res and level_res.status == "ok") else None

    if latest_prob >= early_cfg.single_clip_prob:
        if not early_cfg.require_hardcore_for_single or level_winner in (None, "hardcore"):
            return (
                True,
                f"single_clip_prob={latest_prob:.3f}>={early_cfg.single_clip_prob:.2f}"
                + (f" & explicit_level={level_winner}" if level_winner else ""),
            )

    k = max(2, int(early_cfg.consecutive_clips))
    if len(evaluations) >= k:
        recent = [e.primary_prob(primary_question) for e in evaluations[-k:]]
        if all(p >= early_cfg.consecutive_prob for p in recent):
            return (
                True,
                f"consecutive_{k}_clips>={early_cfg.consecutive_prob:.2f}",
            )

    return False, None


def aggregate_video_results(
    evaluations: list[ClipEvaluation],
    config: AggregationConfig,
    *,
    early_exited: bool = False,
    early_exit_reason: str | None = None,
) -> VideoAggregation:
    """Aggregate clip-level Jev outputs into a video-level tri-state summary."""
    if not evaluations:
        return VideoAggregation(
            verdict="safe",
            is_adult_prob=0.0,
            explicit_level=None,
            severity_score=None,
            visual_prob=None,
            audio_prob=None,
            content_style=None,
            peak_clip_index=None,
            peak_start_sec=None,
            peak_end_sec=None,
            clips_scanned=0,
            early_exited=early_exited,
            early_exit_reason=early_exit_reason,
            aggregation_method=config.method,
        )

    primary_probs = [e.primary_prob(config.primary_question) for e in evaluations]
    video_prob = _aggregate_probs(primary_probs, config)
    verdict = classify_tristate(video_prob, config)

    peak_eval = max(evaluations, key=lambda e: e.primary_prob(config.primary_question))
    level_res = peak_eval.results.get("explicit_level")
    explicit_level = level_res.winner if (level_res and level_res.status == "ok") else None

    severity_vals = [
        float(e.results["severity"].score)
        for e in evaluations
        if "severity" in e.results
        and e.results["severity"].status == "ok"
        and e.results["severity"].score is not None
    ]
    severity_score = _aggregate_probs(severity_vals, config) if severity_vals else None

    visual_vals = [
        float(e.results["visual_explicit"].prob)
        for e in evaluations
        if "visual_explicit" in e.results
        and e.results["visual_explicit"].status == "ok"
        and e.results["visual_explicit"].prob is not None
    ]
    visual_prob = _aggregate_probs(visual_vals, config) if visual_vals else None

    audio_vals = [
        float(e.results["audio_explicit"].prob)
        for e in evaluations
        if "audio_explicit" in e.results
        and e.results["audio_explicit"].status == "ok"
        and e.results["audio_explicit"].prob is not None
    ]
    audio_prob = _aggregate_probs(audio_vals, config) if audio_vals else None

    # Confidence-weighted style vote across clips.
    style_weights: dict[str, float] = {}
    for e in evaluations:
        st = e.results.get("content_style")
        if st and st.status == "ok" and st.probs:
            weight = max(float(st.confidence or 0.1), 0.1)
            for label, prob in st.probs.items():
                style_weights[label] = style_weights.get(label, 0.0) + prob * weight
    content_style = max(style_weights.items(), key=lambda kv: kv[1])[0] if style_weights else None

    return VideoAggregation(
        verdict=verdict,
        is_adult_prob=video_prob,
        explicit_level=explicit_level,
        severity_score=severity_score,
        visual_prob=visual_prob,
        audio_prob=audio_prob,
        content_style=content_style,
        peak_clip_index=peak_eval.window.clip_index,
        peak_start_sec=peak_eval.window.start_sec,
        peak_end_sec=peak_eval.window.end_sec,
        clips_scanned=len(evaluations),
        early_exited=early_exited,
        early_exit_reason=early_exit_reason,
        aggregation_method=config.method,
    )


@dataclass
class PolicyReplayMetrics:
    """Offline simulation metrics for one (aggregation, early-exit) policy setting."""

    policy_name: str
    aggregation_method: str
    topk: int
    early_exit_enabled: bool
    single_clip_prob: float
    adult_threshold: float
    uncertain_threshold: float
    num_videos: int
    total_clips_full: int
    total_clips_used: int
    clip_savings_ratio: float
    verdict_counts: dict[str, int]
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    fpr: float | None = None
    uncertain_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "aggregation_method": self.aggregation_method,
            "topk": self.topk,
            "early_exit_enabled": self.early_exit_enabled,
            "single_clip_prob": self.single_clip_prob,
            "adult_threshold": self.adult_threshold,
            "uncertain_threshold": self.uncertain_threshold,
            "num_videos": self.num_videos,
            "total_clips_full": self.total_clips_full,
            "total_clips_used": self.total_clips_used,
            "clip_savings_ratio": round(self.clip_savings_ratio, 4),
            "verdict_counts": self.verdict_counts,
            "uncertain_rate": round(self.uncertain_rate, 4),
            "precision": round(self.precision, 4) if self.precision is not None else None,
            "recall": round(self.recall, 4) if self.recall is not None else None,
            "f1": round(self.f1, 4) if self.f1 is not None else None,
            "fpr": round(self.fpr, 4) if self.fpr is not None else None,
        }


def replay_policy_on_report(
    report_records: list[dict[str, Any]],
    agg_cfg: AggregationConfig,
    early_cfg: EarlyExitConfig,
    *,
    labels_by_path: dict[str, int] | None = None,
    policy_name: str = "custom",
) -> PolicyReplayMetrics:
    """Simulate an aggregation + early-exit policy offline on saved full-scan JSON records."""
    total_full = 0
    total_used = 0
    verdict_counts = {"adult": 0, "uncertain": 0, "safe": 0}
    tp = fp = tn = fn = 0
    labeled_count = 0

    for rec in report_records:
        if rec.get("status") != "ok":
            continue
        clips = rec.get("clips", [])
        if not clips:
            continue
        total_full += len(clips)

        used_probs: list[float] = []
        consecutive_hits = 0
        for clip in clips:
            q_map = clip.get("questions", {})
            prim = q_map.get(agg_cfg.primary_question, {})
            p = float(prim.get("prob", 0.0)) if prim.get("status") == "ok" else 0.0
            used_probs.append(p)
            total_used += 1

            if early_cfg.enabled:
                lvl = q_map.get("explicit_level", {}).get("winner")
                if p >= early_cfg.single_clip_prob and (
                    not early_cfg.require_hardcore_for_single or lvl in (None, "hardcore")
                ):
                    break
                if p >= early_cfg.consecutive_prob:
                    consecutive_hits += 1
                    if consecutive_hits >= early_cfg.consecutive_clips:
                        break
                else:
                    consecutive_hits = 0

        video_prob = _aggregate_probs(used_probs, agg_cfg)
        verdict = classify_tristate(video_prob, agg_cfg)
        verdict_counts[verdict] += 1

        if labels_by_path:
            fpath = str(rec.get("file_path", ""))
            fname = fpath.rsplit("/", 1)[-1]
            y = labels_by_path.get(fpath, labels_by_path.get(fname))
            if y is not None:
                labeled_count += 1
                pred_pos = 1 if verdict == "adult" else 0
                if y == 1 and pred_pos == 1:
                    tp += 1
                elif y == 0 and pred_pos == 1:
                    fp += 1
                elif y == 0 and pred_pos == 0:
                    tn += 1
                else:
                    fn += 1

    num_videos = sum(verdict_counts.values())
    savings = 1.0 - (total_used / total_full) if total_full > 0 else 0.0
    uncertain_rate = verdict_counts["uncertain"] / num_videos if num_videos > 0 else 0.0

    precision = recall = f1 = fpr = None
    if labeled_count > 0:
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return PolicyReplayMetrics(
        policy_name=policy_name,
        aggregation_method=agg_cfg.method,
        topk=agg_cfg.topk,
        early_exit_enabled=early_cfg.enabled,
        single_clip_prob=early_cfg.single_clip_prob,
        adult_threshold=agg_cfg.adult_threshold,
        uncertain_threshold=agg_cfg.uncertain_threshold,
        num_videos=num_videos,
        total_clips_full=total_full,
        total_clips_used=total_used,
        clip_savings_ratio=savings,
        verdict_counts=verdict_counts,
        precision=precision,
        recall=recall,
        f1=f1,
        fpr=fpr,
        uncertain_rate=uncertain_rate,
    )
