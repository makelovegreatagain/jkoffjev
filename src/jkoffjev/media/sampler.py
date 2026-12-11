"""Multimodal video frame + 16kHz audio clip planner and FFmpeg extractor."""

from __future__ import annotations

import math
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from jkoffjev.config import SamplingConfig
from jkoffjev.media.prober import MediaInfo

QWEN_PATCH_FACTOR = 28  # Qwen2.5-VL/Omni spatial patch (14) * merge (2)


@dataclass(frozen=True)
class ClipWindow:
    """Planned temporal slice of a video (or single image marker)."""

    clip_index: int
    start_sec: float
    end_sec: float
    stage: str = "coarse"  # "coarse" | "fine" | "image"

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    @property
    def center_sec(self) -> float:
        return 0.5 * (self.start_sec + self.end_sec)


@dataclass
class ClipSample:
    """Extracted multimodal tensors/assets for one clip window."""

    window: ClipWindow
    frames: list[Image.Image] = field(default_factory=list)
    audio: np.ndarray | None = None  # 1D float32 mono waveform at config.audio_sample_rate
    audio_sample_rate: int = 16000
    is_image: bool = False
    fps: float = 1.0

    @property
    def has_visual(self) -> bool:
        return len(self.frames) > 0

    @property
    def has_audio(self) -> bool:
        return self.audio is not None and self.audio.size > 0


def _golden_visit_order(n: int) -> list[int]:
    """Visit middle / middle-late windows first (around 55% of duration)."""
    if n <= 2:
        return list(range(n))
    anchor = 0.55 * (n - 1)
    # Sort by closeness to 55% position, breaking ties toward later half.
    return sorted(range(n), key=lambda i: (abs(i - anchor), -i))


def plan_clip_windows(media: MediaInfo, config: SamplingConfig) -> list[ClipWindow]:
    """Plan temporal sampling windows for an image, short clip, or long video."""
    if media.media_type == "image":
        return [ClipWindow(clip_index=0, start_sec=0.0, end_sec=0.0, stage="image")]

    dur = max(media.duration_sec, 0.1)
    clip_dur = min(config.clip_duration_sec, dur)

    if dur <= config.short_video_threshold_sec:
        if dur <= clip_dur * 1.5 or config.num_clips <= 1:
            return [ClipWindow(clip_index=0, start_sec=0.0, end_sec=dur, stage="coarse")]
        # Two non-overlapping or lightly overlapping windows for short videos.
        return [
            ClipWindow(clip_index=0, start_sec=0.0, end_sec=clip_dur, stage="coarse"),
            ClipWindow(
                clip_index=1,
                start_sec=max(0.0, dur - clip_dur),
                end_sec=dur,
                stage="coarse",
            ),
        ]

    start_bound = dur * min(max(config.skip_head_ratio, 0.0), 0.4)
    end_bound = dur * (1.0 - min(max(config.skip_tail_ratio, 0.0), 0.4))
    if end_bound - start_bound < clip_dur:
        start_bound = 0.0
        end_bound = dur

    n = max(1, int(config.num_clips))
    max_start = max(start_bound, end_bound - clip_dur)
    if n == 1 or max_start <= start_bound + 1e-6:
        starts = [start_bound]
    else:
        step = (max_start - start_bound) / (n - 1)
        starts = [start_bound + i * step for i in range(n)]

    raw_windows = [
        ClipWindow(
            clip_index=idx,
            start_sec=round(s, 3),
            end_sec=round(min(dur, s + clip_dur), 3),
            stage="coarse",
        )
        for idx, s in enumerate(starts)
    ]

    if config.golden_order:
        order = _golden_visit_order(len(raw_windows))
        return [raw_windows[i] for i in order]
    return raw_windows


def plan_fine_windows(
    media: MediaInfo,
    peak_window: ClipWindow,
    existing_windows: list[ClipWindow],
    config: SamplingConfig,
) -> list[ClipWindow]:
    """Plan stage-2 refinement windows around an uncertain peak window."""
    if media.media_type != "video" or config.fine_extra_clips <= 0:
        return []

    dur = max(media.duration_sec, 0.1)
    clip_dur = min(config.clip_duration_sec, dur)
    radius = max(config.fine_window_radius_sec, clip_dur)
    next_idx = max((w.clip_index for w in existing_windows), default=-1) + 1

    # Candidate offsets symmetrically around the peak center.
    k = config.fine_extra_clips
    offsets: list[float] = []
    step = radius / max(1, math.ceil(k / 2))
    for i in range(1, math.ceil(k / 2) + 1):
        offsets.append(-i * step)
        offsets.append(+i * step)

    planned: list[ClipWindow] = []
    existing_centers = [w.center_sec for w in existing_windows]

    for off in offsets:
        if len(planned) >= k:
            break
        center = min(max(peak_window.center_sec + off, clip_dur * 0.5), dur - clip_dur * 0.5)
        # Skip candidates that strongly overlap already-evaluated windows.
        if any(abs(center - c) < clip_dur * 0.6 for c in existing_centers):
            continue
        start = max(0.0, center - clip_dur * 0.5)
        end = min(dur, start + clip_dur)
        w = ClipWindow(
            clip_index=next_idx,
            start_sec=round(start, 3),
            end_sec=round(end, 3),
            stage="fine",
        )
        planned.append(w)
        existing_centers.append(w.center_sec)
        next_idx += 1

    return planned


def smart_resize_dimensions(
    width: int,
    height: int,
    *,
    factor: int = QWEN_PATCH_FACTOR,
    min_pixels: int = 28 * 28 * 32,
    max_pixels: int = 28 * 28 * 256,
) -> tuple[int, int]:
    """Resize width/height preserving aspect ratio, aligned to Qwen's 28px factor."""
    w = max(width, factor)
    h = max(height, factor)
    pixels = w * h
    if pixels > max_pixels:
        beta = math.sqrt(pixels / max_pixels)
        w = max(factor, math.floor(w / beta / factor) * factor)
        h = max(factor, math.floor(h / beta / factor) * factor)
    elif pixels < min_pixels:
        beta = math.sqrt(min_pixels / pixels)
        w = max(factor, math.ceil(w * beta / factor) * factor)
        h = max(factor, math.ceil(h * beta / factor) * factor)
    else:
        w = max(factor, round(w / factor) * factor)
        h = max(factor, round(h / factor) * factor)
    return int(w), int(h)


def _resize_pil(img: Image.Image, config: SamplingConfig) -> Image.Image:
    rgb = img.convert("RGB")
    tw, th = smart_resize_dimensions(
        rgb.width,
        rgb.height,
        min_pixels=config.min_pixels,
        max_pixels=config.max_pixels,
    )
    if (tw, th) == rgb.size:
        return rgb
    return rgb.resize((tw, th), Image.Resampling.BICUBIC)


def _extract_audio_waveform(
    video_path: Path,
    start_sec: float,
    duration_sec: float,
    sample_rate: int,
) -> np.ndarray | None:
    """Decode a mono float32 audio segment directly from ffmpeg stdout."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_sec:.3f}",
        "-t",
        f"{max(duration_sec, 0.2):.3f}",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False, timeout=30)
    if proc.returncode != 0 or not proc.stdout:
        return None
    n_bytes = len(proc.stdout) - (len(proc.stdout) % 4)
    if n_bytes <= 0:
        return None
    arr = np.frombuffer(proc.stdout[:n_bytes], dtype="<f4").copy()
    return arr if arr.size > 0 else None


def _extract_video_frames(
    video_path: Path,
    start_sec: float,
    duration_sec: float,
    config: SamplingConfig,
) -> list[Image.Image]:
    """Extract RGB keyframes for a temporal clip window using ffmpeg."""
    with tempfile.TemporaryDirectory(prefix="jkoffjev_frames_") as tmpdir:
        out_pattern = str(Path(tmpdir) / "frame_%04d.jpg")
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_sec:.3f}",
            "-t",
            f"{max(duration_sec, 0.2):.3f}",
            "-i",
            str(video_path),
            "-vf",
            f"fps={config.fps}",
            "-q:v",
            "3",
            out_pattern,
        ]
        subprocess.run(cmd, capture_output=True, check=False, timeout=60)
        frame_files = sorted(Path(tmpdir).glob("frame_*.jpg"))

        # Fallback: extract at least 1 single frame at window start if fps filter yielded 0.
        if not frame_files:
            fallback = Path(tmpdir) / "frame_0001.jpg"
            cmd_single = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{start_sec:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(fallback),
            ]
            subprocess.run(cmd_single, capture_output=True, check=False, timeout=30)
            if fallback.is_file():
                frame_files = [fallback]

        frames: list[Image.Image] = []
        for fp in frame_files:
            with Image.open(fp) as im:
                frames.append(_resize_pil(im, config))
        return frames


def extract_clip(media: MediaInfo, window: ClipWindow, config: SamplingConfig) -> ClipSample:
    """Extract resized RGB frames and optional 16kHz mono audio for a ClipWindow."""
    if media.media_type == "image":
        with Image.open(media.path) as im:
            frame = _resize_pil(im, config)
        return ClipSample(
            window=window,
            frames=[frame],
            audio=None,
            audio_sample_rate=config.audio_sample_rate,
            is_image=True,
            fps=0.0,
        )

    frames = _extract_video_frames(media.path, window.start_sec, window.duration_sec, config)
    audio: np.ndarray | None = None
    if config.use_audio and media.has_audio:
        audio = _extract_audio_waveform(
            media.path,
            window.start_sec,
            window.duration_sec,
            config.audio_sample_rate,
        )

    return ClipSample(
        window=window,
        frames=frames,
        audio=audio,
        audio_sample_rate=config.audio_sample_rate,
        is_image=False,
        fps=config.fps,
    )
