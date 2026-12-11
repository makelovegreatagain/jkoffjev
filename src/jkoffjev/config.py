"""Typed configuration objects for jkoffjev."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

AggregationMethod = Literal["topk_mean", "noisy_or", "max"]
BackendKind = Literal["qwen_omni", "mock", "tiny_thinker"]
ReadoutMode = Literal["auto", "marker", "kv_branch"]
VerdictState = Literal["adult", "uncertain", "safe"]
DTypeName = Literal["auto", "bfloat16", "float16", "float32"]

DEFAULT_MODEL_ID = "weihongliang/jevtrainer-omni3b-2026-10-04"
RAW_QWEN_OMNI_MODEL_ID = "Qwen/Qwen2.5-Omni-3B"


@dataclass
class ModelLoadConfig:
    """Configuration for loading Qwen2.5-Omni-3B Thinker-only or jevtrainer-omni3b weights."""

    model_id_or_path: str = DEFAULT_MODEL_ID
    backend: BackendKind = "qwen_omni"
    readout_mode: ReadoutMode = "auto"
    dtype: DTypeName = "bfloat16"
    device_map: str = "auto"
    attn_implementation: str | None = None
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    head_path: str | None = None
    lora_path: str | None = None
    trust_remote_code: bool = False


@dataclass
class SamplingConfig:
    """Multimodal video/audio sampling parameters."""

    num_clips: int = 8
    clip_duration_sec: float = 6.0
    fps: float = 1.0
    max_pixels: int = 28 * 28 * 256  # 200_704 (~256 visual tokens per frame)
    min_pixels: int = 28 * 28 * 32
    audio_sample_rate: int = 16000
    skip_head_ratio: float = 0.05
    skip_tail_ratio: float = 0.05
    short_video_threshold_sec: float = 20.0
    golden_order: bool = True
    use_audio: bool = True
    interleave_av: bool | None = None  # None = auto (True for jevtrainer-omni3b / marker, else False)
    strict_modality_isolation: bool = False
    coarse_to_fine: bool = False
    fine_extra_clips: int = 2
    fine_window_radius_sec: float = 15.0


@dataclass
class EarlyExitConfig:
    """High-confidence early-exit policy for long video scanning.

    Default is disabled (``enabled=False``) so initial validation runs collect
    complete clip timelines for offline policy replay experiments.
    """

    enabled: bool = False
    single_clip_prob: float = 0.96
    require_hardcore_for_single: bool = True
    consecutive_clips: int = 2
    consecutive_prob: float = 0.90


@dataclass
class AggregationConfig:
    """Clip-to-video aggregation and tri-state verdict thresholds."""

    method: AggregationMethod = "topk_mean"
    topk: int = 2
    noisy_or_alpha: float = 0.85
    adult_threshold: float = 0.70
    uncertain_threshold: float = 0.35
    primary_question: str = "is_adult"


@dataclass
class QuestionCalibration:
    """Per-question logit calibration parameters."""

    temperature: float = 1.0
    bias: list[float] = field(default_factory=list)


@dataclass
class CalibrationProfile:
    """Collection of per-question temperature and prior bias calibrations."""

    version: str = "1.0"
    questions: dict[str, QuestionCalibration] = field(default_factory=dict)

    def get(self, question_name: str) -> QuestionCalibration:
        return self.questions.get(question_name, QuestionCalibration())


@dataclass
class ScanConfig:
    """Top-level configuration for batch media scanning."""

    inputs: list[Path] = field(default_factory=list)
    schema_path: Path | None = None
    calibration_path: Path | None = None
    output_json: Path | None = None
    output_csv: Path | None = None
    checkpoint_path: Path | None = None
    recursive: bool = True
    permutation_check: bool = False
    model: ModelLoadConfig = field(default_factory=ModelLoadConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    early_exit: EarlyExitConfig = field(default_factory=EarlyExitConfig)
    aggregation: AggregationConfig = field(default_factory=AggregationConfig)
