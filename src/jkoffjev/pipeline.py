"""End-to-end single-file and batch media scanning pipeline."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from jkoffjev.config import ScanConfig
from jkoffjev.jev.engine import JevEngine
from jkoffjev.jev.schema import JevSchema, default_adult_schema, load_schema_yaml
from jkoffjev.media.aggregator import (
    ClipEvaluation,
    aggregate_video_results,
    should_early_exit,
)
from jkoffjev.media.prober import MediaProbeError, discover_media_files, probe_media
from jkoffjev.media.sampler import extract_clip, plan_clip_windows, plan_fine_windows
from jkoffjev.model.backends import ModelBackend, create_backend
from jkoffjev.report.checkpoint import ScanCheckpoint
from jkoffjev.report.exporter import export_csv_report, export_json_report
from jkoffjev.training.calibration import load_calibration_profile


def scan_single_media(
    file_path: Path,
    engine: JevEngine,
    config: ScanConfig,
) -> dict[str, Any]:
    """Scan a single video or image file and return a structured JSON-serializable record."""
    resolved = file_path.expanduser().resolve()
    t0 = time.perf_counter()

    try:
        media = probe_media(resolved)
    except MediaProbeError as exc:
        return {
            "file_path": str(resolved),
            "status": "error",
            "error": str(exc),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    try:
        coarse_windows = plan_clip_windows(media, config.sampling)
        evaluations: list[ClipEvaluation] = []
        evaluated_windows = []
        early_exited = False
        early_exit_reason: str | None = None

        for window in coarse_windows:
            clip = extract_clip(media, window, config.sampling)
            if not clip.has_visual and not clip.has_audio:
                continue
            ev = engine.evaluate_clip(clip)
            evaluations.append(ev)
            evaluated_windows.append(window)

            stop, reason = should_early_exit(
                evaluations,
                config.early_exit,
                primary_question=config.aggregation.primary_question,
            )
            if stop:
                early_exited = True
                early_exit_reason = reason
                break

        # Optional Stage-2 refinement around the uncertain peak window.
        if (
            config.sampling.coarse_to_fine
            and not early_exited
            and evaluations
            and media.media_type == "video"
        ):
            prelim = aggregate_video_results(evaluations, config.aggregation)
            if prelim.verdict == "uncertain":
                peak_ev = max(
                    evaluations,
                    key=lambda e: e.primary_prob(config.aggregation.primary_question),
                )
                fine_windows = plan_fine_windows(
                    media,
                    peak_ev.window,
                    evaluated_windows,
                    config.sampling,
                )
                for fw in fine_windows:
                    clip = extract_clip(media, fw, config.sampling)
                    if not clip.has_visual and not clip.has_audio:
                        continue
                    ev = engine.evaluate_clip(clip)
                    evaluations.append(ev)
                    evaluated_windows.append(fw)
                    stop, reason = should_early_exit(
                        evaluations,
                        config.early_exit,
                        primary_question=config.aggregation.primary_question,
                    )
                    if stop:
                        early_exited = True
                        early_exit_reason = reason
                        break

        aggregation = aggregate_video_results(
            evaluations,
            config.aggregation,
            early_exited=early_exited,
            early_exit_reason=early_exit_reason,
        )
        return {
            "file_path": str(resolved),
            "status": "ok",
            "media": media.to_dict(),
            "aggregation": aggregation.to_dict(),
            "clips": [e.to_dict() for e in evaluations],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except Exception as exc:
        return {
            "file_path": str(resolved),
            "status": "error",
            "media": media.to_dict(),
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def run_batch_scan(
    config: ScanConfig,
    *,
    backend: ModelBackend | None = None,
    schema: JevSchema | None = None,
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run resumable batch scanning over all configured input paths and export reports."""
    resolved_schema = (
        schema
        if schema is not None
        else (load_schema_yaml(config.schema_path) if config.schema_path else default_adult_schema())
    )
    calibration = (
        load_calibration_profile(config.calibration_path) if config.calibration_path else None
    )
    resolved_backend = backend if backend is not None else create_backend(config.model)

    engine = JevEngine(
        backend=resolved_backend,
        schema=resolved_schema,
        calibration=calibration,
        readout_mode=config.model.readout_mode,
        interleave_av=config.sampling.interleave_av,
        strict_modality_isolation=config.sampling.strict_modality_isolation,
        permutation_check=config.permutation_check,
    )

    files = discover_media_files(config.inputs, recursive=config.recursive)
    checkpoint = ScanCheckpoint(config.checkpoint_path) if config.checkpoint_path else None

    records: list[dict[str, Any]] = []
    total = len(files)
    for idx, fpath in enumerate(files, start=1):
        if checkpoint is not None and checkpoint.has_completed(fpath):
            cached = checkpoint.get(fpath)
            assert cached is not None
            records.append(cached)
            if progress_callback:
                progress_callback(idx, total, cached)
            continue

        rec = scan_single_media(fpath, engine, config)
        records.append(rec)
        if checkpoint is not None:
            checkpoint.record(rec)
        if progress_callback:
            progress_callback(idx, total, rec)

    metadata = {
        "schema_name": resolved_schema.name,
        "schema_version": resolved_schema.version,
        "backend": config.model.backend,
        "model": config.model.model_id_or_path,
        "readout_mode": engine.active_readout,
        "interleave_av": engine.interleave_av,
        "strict_modality_isolation": config.sampling.strict_modality_isolation,
        "early_exit_enabled": config.early_exit.enabled,
        "aggregation_method": config.aggregation.method,
        "adult_threshold": config.aggregation.adult_threshold,
        "uncertain_threshold": config.aggregation.uncertain_threshold,
    }
    if config.output_json:
        export_json_report(records, config.output_json, metadata=metadata)
    if config.output_csv:
        export_csv_report(records, config.output_csv)

    return records
