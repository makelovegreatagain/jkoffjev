"""Media file discovery and ffprobe metadata inspection."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

VIDEO_EXTENSIONS = frozenset(
    {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".m4v", ".ts", ".wmv", ".mpg", ".mpeg"}
)
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})
SUPPORTED_EXTENSIONS = VIDEO_EXTENSIONS | IMAGE_EXTENSIONS

MediaKind = Literal["video", "image", "unknown"]


class MediaProbeError(RuntimeError):
    """Raised when ffprobe or image metadata inspection fails on a file."""


@dataclass(frozen=True)
class MediaInfo:
    """Probed media stream metadata for a single file."""

    path: Path
    media_type: MediaKind
    duration_sec: float
    width: int
    height: int
    fps: float
    has_video: bool
    has_audio: bool
    audio_sample_rate: int | None
    video_codec: str | None
    audio_codec: str | None
    file_size_bytes: int

    def to_dict(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "media_type": self.media_type,
            "duration_sec": round(self.duration_sec, 3),
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "has_video": self.has_video,
            "has_audio": self.has_audio,
            "audio_sample_rate": self.audio_sample_rate,
            "video_codec": self.video_codec,
            "audio_codec": self.audio_codec,
            "file_size_bytes": self.file_size_bytes,
        }


def discover_media_files(inputs: list[Path], *, recursive: bool = True) -> list[Path]:
    """Expand files and directories into a sorted, deduplicated list of media paths."""
    found: list[Path] = []
    seen: set[Path] = set()

    for raw in inputs:
        p = raw.expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {raw}")
        if p.is_file():
            if p not in seen:
                seen.add(p)
                found.append(p)
            continue
        iterator = p.rglob("*") if recursive else p.glob("*")
        for candidate in sorted(iterator):
            if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_EXTENSIONS:
                resolved = candidate.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(resolved)

    return found


def _parse_rate(rate_str: str | None) -> float:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d != 0.0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(rate_str)
    except ValueError:
        return 0.0


def probe_media(path: str | Path) -> MediaInfo:
    """Inspect a local video or image file using Pillow (images) or ffprobe (videos)."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise MediaProbeError(f"File not found: {p}")

    size = p.stat().st_size
    ext = p.suffix.lower()

    if ext in IMAGE_EXTENSIONS:
        from PIL import Image

        try:
            with Image.open(p) as img:
                w, h = img.size
        except Exception as exc:
            raise MediaProbeError(f"Failed to open image {p}: {exc}") from exc
        return MediaInfo(
            path=p,
            media_type="image",
            duration_sec=0.0,
            width=w,
            height=h,
            fps=0.0,
            has_video=True,
            has_audio=False,
            audio_sample_rate=None,
            video_codec=ext.lstrip("."),
            audio_codec=None,
            file_size_bytes=size,
        )

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(p),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
    except FileNotFoundError as exc:
        raise MediaProbeError("ffprobe not found in PATH. Please install ffmpeg.") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaProbeError(f"ffprobe timed out on {p}") from exc

    if proc.returncode != 0:
        raise MediaProbeError(f"ffprobe failed on {p}: {proc.stderr.strip()}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise MediaProbeError(f"Invalid ffprobe JSON output for {p}: {exc}") from exc

    streams = payload.get("streams", [])
    fmt = payload.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if video_stream is None:
        raise MediaProbeError(f"No video stream found in {p}")

    duration = 0.0
    for cand in (fmt.get("duration"), video_stream.get("duration")):
        if cand is not None and cand != "N/A":
            try:
                duration = max(duration, float(cand))
            except ValueError:
                pass

    fps = _parse_rate(video_stream.get("avg_frame_rate")) or _parse_rate(
        video_stream.get("r_frame_rate")
    )
    audio_sr: int | None = None
    if audio_stream is not None and audio_stream.get("sample_rate"):
        try:
            audio_sr = int(audio_stream["sample_rate"])
        except ValueError:
            audio_sr = None

    return MediaInfo(
        path=p,
        media_type="video",
        duration_sec=duration,
        width=int(video_stream.get("width") or 0),
        height=int(video_stream.get("height") or 0),
        fps=fps,
        has_video=True,
        has_audio=audio_stream is not None,
        audio_sample_rate=audio_sr,
        video_codec=video_stream.get("codec_name"),
        audio_codec=audio_stream.get("codec_name") if audio_stream else None,
        file_size_bytes=size,
    )
