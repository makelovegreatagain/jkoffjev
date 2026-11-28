"""End-to-end tests with real FFmpeg synthetic media, aggregation, early exit, replay, and CLI."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from jkoffjev.cli import main as cli_main
from jkoffjev.config import SamplingConfig
from jkoffjev.media.prober import probe_media
from jkoffjev.media.sampler import extract_clip, plan_clip_windows, plan_fine_windows


def _create_synthetic_video(
    dst: Path,
    *,
    color: str,
    duration_sec: float = 24.0,
    with_audio: bool = True,
) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s=160x120:r=5:d={duration_sec}",
    ]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=16000:duration={duration_sec}"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if with_audio:
        cmd += ["-c:a", "aac", "-shortest"]
    cmd.append(str(dst))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        pytest.fail(f"ffmpeg failed generating {dst}: {proc.stderr}")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_media_probing_sampling_and_cli_e2e(tmp_path: Path) -> None:
    media_dir = tmp_path / "media"
    media_dir.mkdir()

    # 1. Synthetic positive video (red frames + 440Hz audio -> triggers high-risk in MockOmniBackend)
    hot_vid = media_dir / "hot_movie.mp4"
    _create_synthetic_video(hot_vid, color="red", duration_sec=24.0, with_audio=True)

    # 2. Synthetic safe silent video (blue frames, NO audio stream)
    safe_vid = media_dir / "safe_silent.mp4"
    _create_synthetic_video(safe_vid, color="blue", duration_sec=24.0, with_audio=False)

    # 3. Single PNG image (green -> safe, no audio)
    img_path = media_dir / "safe_still.png"
    Image.fromarray(np.full((80, 120, 3), [20, 180, 40], dtype=np.uint8)).save(img_path)

    # 4. Corrupt file (should record error cleanly without aborting scan)
    corrupt_vid = media_dir / "corrupt.mp4"
    corrupt_vid.write_bytes(b"not a valid mp4 stream")

    # --- Verify media probing & sampling ---
    hot_info = probe_media(hot_vid)
    assert hot_info.media_type == "video"
    assert hot_info.has_audio is True
    assert hot_info.duration_sec >= 23.0

    safe_info = probe_media(safe_vid)
    assert safe_info.has_audio is False

    samp_cfg = SamplingConfig(num_clips=6, clip_duration_sec=4.0, fps=1.0, golden_order=True)
    windows = plan_clip_windows(hot_info, samp_cfg)
    assert len(windows) == 6
    # Golden order should visit a middle-late clip first, NOT clip 0.
    assert windows[0].clip_index != 0

    fine = plan_fine_windows(hot_info, windows[0], windows[:1], samp_cfg)
    assert len(fine) == samp_cfg.fine_extra_clips

    sample_hot = extract_clip(hot_info, windows[0], samp_cfg)
    assert sample_hot.has_visual and sample_hot.has_audio
    assert sample_hot.frames[0].width % 28 == 0
    assert sample_hot.frames[0].height % 28 == 0
    assert sample_hot.audio is not None and sample_hot.audio.dtype == np.float32

    sample_silent = extract_clip(safe_info, windows[0], samp_cfg)
    assert sample_silent.has_visual and not sample_silent.has_audio

    # --- 1. Full CLI scan with mock backend + checkpoint + JSON & CSV exports ---
    out_json = tmp_path / "full_report.json"
    out_csv = tmp_path / "full_report.csv"
    ckpt = tmp_path / "scan.jsonl"

    rc = cli_main(
        [
            "scan",
            str(media_dir),
            "--backend",
            "mock",
            "--num-clips",
            "5",
            "--clip-duration",
            "3.0",
            "--fps",
            "1.0",
            "--no-early-exit",
            "--checkpoint",
            str(ckpt),
            "--output-json",
            str(out_json),
            "--output-csv",
            str(out_csv),
            "--quiet",
        ]
    )
    assert rc == 0
    assert out_json.is_file() and out_csv.is_file() and ckpt.is_file()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["summary"]["total_files"] == 4
    assert report["summary"]["verdict_counts"]["adult"] == 1
    assert report["summary"]["verdict_counts"]["safe"] == 2
    assert report["summary"]["verdict_counts"]["error"] == 1

    by_name = {Path(r["file_path"]).name: r for r in report["files"]}
    assert by_name["hot_movie.mp4"]["aggregation"]["verdict"] == "adult"
    assert by_name["hot_movie.mp4"]["aggregation"]["clips_scanned"] == 5
    assert by_name["hot_movie.mp4"]["aggregation"]["audio_prob"] is not None
    assert by_name["safe_silent.mp4"]["aggregation"]["verdict"] == "safe"
    assert by_name["safe_silent.mp4"]["aggregation"]["audio_prob"] is None
    assert by_name["safe_silent.mp4"]["clips"][0]["questions"]["audio_explicit"]["status"] == "not_applicable"
    assert by_name["safe_still.png"]["aggregation"]["verdict"] == "safe"
    assert by_name["corrupt.mp4"]["status"] == "error"

    with out_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4

    # --- 2. Early-exit CLI scan verifies fewer clips scanned on hot_movie.mp4 ---
    ee_json = tmp_path / "ee_report.json"
    rc_ee = cli_main(
        [
            "scan",
            str(hot_vid),
            "--backend",
            "mock",
            "--num-clips",
            "6",
            "--clip-duration",
            "3.0",
            "--early-exit",
            "--early-exit-prob",
            "0.80",
            "--early-exit-any-level",
            "--output-json",
            str(ee_json),
            "--quiet",
        ]
    )
    assert rc_ee == 0
    ee_rep = json.loads(ee_json.read_text(encoding="utf-8"))
    ee_agg = ee_rep["files"][0]["aggregation"]
    assert ee_agg["early_exited"] is True
    assert ee_agg["clips_scanned"] == 1

    # --- 3. Real TinyThinker CLI smoke test on actual FFmpeg synthetic video ---
    tiny_json = tmp_path / "tiny_report.json"
    rc_tiny = cli_main(
        [
            "scan",
            str(hot_vid),
            "--backend",
            "tiny_thinker",
            "--num-clips",
            "2",
            "--clip-duration",
            "2.0",
            "--strict-modality-isolation",
            "--output-json",
            str(tiny_json),
            "--quiet",
        ]
    )
    assert rc_tiny == 0
    tiny_rep = json.loads(tiny_json.read_text(encoding="utf-8"))
    assert tiny_rep["files"][0]["status"] == "ok"
    assert tiny_rep["files"][0]["aggregation"]["verdict"] in ("adult", "uncertain", "safe")

    # --- 4. Offline policy replay experiment CLI ---
    labels_path = tmp_path / "labels.jsonl"
    labels_path.write_text(
        "\n".join(
            [
                json.dumps({"filename": "hot_movie.mp4", "label": 1}),
                json.dumps({"filename": "safe_silent.mp4", "label": 0}),
                json.dumps({"filename": "safe_still.png", "label": 0}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    replay_out = tmp_path / "replay.json"
    rc_rep = cli_main(
        [
            "replay",
            "--report",
            str(out_json),
            "--labels",
            str(labels_path),
            "--out",
            str(replay_out),
        ]
    )
    assert rc_rep == 0
    replay_data = json.loads(replay_out.read_text(encoding="utf-8"))
    assert len(replay_data["policies"]) >= 5
    full_policy = next(p for p in replay_data["policies"] if p["policy_name"] == "full_topk2")
    assert full_policy["precision"] == 1.0
    assert full_policy["recall"] == 1.0

    # --- 5. Checkpoint resume skips already-completed files ---
    resumed_json = tmp_path / "resumed_report.json"
    rc_resume = cli_main(
        [
            "scan",
            str(media_dir),
            "--backend",
            "mock",
            "--checkpoint",
            str(ckpt),
            "--output-json",
            str(resumed_json),
            "--quiet",
        ]
    )
    assert rc_resume == 0
    resumed = json.loads(resumed_json.read_text(encoding="utf-8"))
    assert resumed["summary"]["verdict_counts"]["adult"] == 1
    assert resumed["summary"]["verdict_counts"]["safe"] == 2

    # --- 6. Calibrate CLI & train-head CLI ---
    import torch

    # Add synthetic 4-sample report for calibrate CLI
    cal_report = tmp_path / "cal_report.json"
    cal_labels = tmp_path / "cal_labels.jsonl"
    cal_records = [
        {
            "file_path": f"/tmp/v{i}.mp4",
            "status": "ok",
            "aggregation": {"peak_clip_index": 0},
            "clips": [
                {
                    "clip_index": 0,
                    "questions": {
                        "is_adult": {
                            "raw_logits": {"yes": 4.0 if i < 2 else -4.0, "no": -4.0 if i < 2 else 4.0}
                        }
                    },
                }
            ],
        }
        for i in range(4)
    ]
    cal_report.write_text(json.dumps({"files": cal_records}), encoding="utf-8")
    cal_labels.write_text(
        "\n".join(json.dumps({"file_path": f"/tmp/v{i}.mp4", "label": 1 if i < 2 else 0}) for i in range(4)),
        encoding="utf-8",
    )
    cal_out = tmp_path / "calibration.json"
    assert cli_main(["calibrate", "--report", str(cal_report), "--labels", str(cal_labels), "--out", str(cal_out)]) == 0
    assert cal_out.is_file()

    feat_pt = tmp_path / "features.pt"
    torch.save(
        {
            "features": torch.cat([torch.randn(10, 16) + 2.0, torch.randn(10, 16) - 2.0]),
            "labels": torch.cat([torch.zeros(10, dtype=torch.long), torch.ones(10, dtype=torch.long)]),
            "counts": torch.full((20,), 2, dtype=torch.long),
        },
        feat_pt,
    )
    head_out = tmp_path / "cli_head"
    assert cli_main(["train-head", "--features", str(feat_pt), "--out", str(head_out), "--epochs", "20"]) == 0
    assert (head_out / "head.pt").is_file() and (head_out / "decision_config.json").is_file()

