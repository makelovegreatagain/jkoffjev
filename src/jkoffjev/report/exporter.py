"""Structured JSON and flat CSV exporters for scan reports."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CSV_COLUMNS = [
    "file_path",
    "status",
    "verdict",
    "is_adult_prob",
    "explicit_level",
    "severity_score",
    "visual_prob",
    "audio_prob",
    "content_style",
    "media_type",
    "has_audio",
    "duration_sec",
    "clips_scanned",
    "early_exited",
    "peak_start_sec",
    "peak_end_sec",
    "elapsed_ms",
    "error",
]


def build_summary_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate counts across all scanned media records."""
    counts = {"adult": 0, "uncertain": 0, "safe": 0, "error": 0}
    total_clips = 0
    early_exits = 0
    for rec in records:
        if rec.get("status") != "ok":
            counts["error"] += 1
            continue
        agg = rec.get("aggregation") or {}
        verdict = agg.get("verdict", "safe")
        if verdict in counts:
            counts[verdict] += 1
        total_clips += int(agg.get("clips_scanned", 0))
        if agg.get("early_exited"):
            early_exits += 1

    return {
        "total_files": len(records),
        "verdict_counts": counts,
        "total_clips_scanned": total_clips,
        "early_exit_files": early_exits,
    }


def export_json_report(
    records: list[dict[str, Any]],
    output_path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write full structured scan report (metadata, summary, per-file & per-clip evidence)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata or {},
        "summary": build_summary_stats(records),
        "files": records,
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def _record_to_csv_row(rec: dict[str, Any]) -> dict[str, Any]:
    media = rec.get("media") or {}
    agg = rec.get("aggregation") or {}
    return {
        "file_path": rec.get("file_path", ""),
        "status": rec.get("status", ""),
        "verdict": agg.get("verdict", ""),
        "is_adult_prob": agg.get("is_adult_prob", ""),
        "explicit_level": agg.get("explicit_level", ""),
        "severity_score": agg.get("severity_score", ""),
        "visual_prob": agg.get("visual_prob", ""),
        "audio_prob": agg.get("audio_prob", ""),
        "content_style": agg.get("content_style", ""),
        "media_type": media.get("media_type", ""),
        "has_audio": media.get("has_audio", ""),
        "duration_sec": media.get("duration_sec", ""),
        "clips_scanned": agg.get("clips_scanned", ""),
        "early_exited": agg.get("early_exited", ""),
        "peak_start_sec": agg.get("peak_start_sec", ""),
        "peak_end_sec": agg.get("peak_end_sec", ""),
        "elapsed_ms": rec.get("elapsed_ms", ""),
        "error": rec.get("error", ""),
    }


def export_csv_report(records: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Write flat one-row-per-file CSV summary report."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            writer.writerow(_record_to_csv_row(rec))
    return out
