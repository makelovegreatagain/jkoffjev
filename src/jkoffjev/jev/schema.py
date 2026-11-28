"""Typed Jev System-One question primitives and YAML schema loading."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

ModalityRequirement = Literal["any", "visual", "audio"]
QuestionKind = Literal["noul", "choice", "score"]

_DEFAULT_ANCHORS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
_DIGIT_ANCHORS = [str(i) for i in range(10)]


@dataclass(frozen=True)
class NoulQuestion:
    """Calibrated binary yes/no decision primitive returning p in [0, 1]."""

    name: str
    prompt: str
    yes_label: str = "Yes"
    no_label: str = "No"
    threshold: float = 0.65
    modality_requires: ModalityRequirement = "any"
    kind: Literal["noul"] = "noul"

    @property
    def option_keys(self) -> list[str]:
        return ["yes", "no"]

    @property
    def option_descriptions(self) -> list[str]:
        return [self.yes_label, self.no_label]

    @property
    def anchors(self) -> list[str]:
        return ["A", "B"]

    @property
    def num_options(self) -> int:
        return 2


@dataclass(frozen=True)
class ChoiceQuestion:
    """Mutually exclusive categorical decision primitive (up to 255 options)."""

    name: str
    prompt: str
    options: dict[str, str]
    modality_requires: ModalityRequirement = "any"
    kind: Literal["choice"] = "choice"

    def __post_init__(self) -> None:
        if len(self.options) < 2:
            raise ValueError(f"ChoiceQuestion '{self.name}' requires at least 2 options.")
        if len(self.options) > 255:
            raise ValueError(f"ChoiceQuestion '{self.name}' exceeds max 255 options.")

    @property
    def option_keys(self) -> list[str]:
        return list(self.options.keys())

    @property
    def option_descriptions(self) -> list[str]:
        return list(self.options.values())

    @property
    def anchors(self) -> list[str]:
        n = len(self.options)
        if n <= len(_DEFAULT_ANCHORS):
            return _DEFAULT_ANCHORS[:n]
        # Beyond 26 options, Decision Head slot routing is used rather than single-letter anchors.
        return [f"O{i}" for i in range(n)]

    @property
    def num_options(self) -> int:
        return len(self.options)


@dataclass(frozen=True)
class ScoreBucket:
    """Single ordered tier within a ScoreQuestion."""

    key: str
    value: float
    label: str


@dataclass(frozen=True)
class ScoreQuestion:
    """Ordered rubric scoring primitive returning expected score and std."""

    name: str
    prompt: str
    buckets: list[ScoreBucket]
    modality_requires: ModalityRequirement = "any"
    kind: Literal["score"] = "score"

    def __post_init__(self) -> None:
        if len(self.buckets) < 2:
            raise ValueError(f"ScoreQuestion '{self.name}' requires at least 2 buckets.")
        values = [b.value for b in self.buckets]
        if any(values[i] > values[i + 1] for i in range(len(values) - 1)):
            raise ValueError(
                f"ScoreQuestion '{self.name}' bucket values must be non-decreasing: {values}"
            )

    @property
    def option_keys(self) -> list[str]:
        return [b.key for b in self.buckets]

    @property
    def option_descriptions(self) -> list[str]:
        return [b.label for b in self.buckets]

    @property
    def values(self) -> list[float]:
        return [b.value for b in self.buckets]

    @property
    def anchors(self) -> list[str]:
        keys = [b.key for b in self.buckets]
        if all(k in _DIGIT_ANCHORS for k in keys) and len(set(keys)) == len(keys):
            return keys
        if len(self.buckets) <= len(_DIGIT_ANCHORS):
            return _DIGIT_ANCHORS[: len(self.buckets)]
        return _DEFAULT_ANCHORS[: len(self.buckets)]

    @property
    def num_options(self) -> int:
        return len(self.buckets)


QuestionSpec = NoulQuestion | ChoiceQuestion | ScoreQuestion


@dataclass(frozen=True)
class JevSchema:
    """Complete typed judgment schema evaluated over a shared multimodal state."""

    name: str
    system_prompt: str
    questions: dict[str, QuestionSpec]
    version: str = "1.0"
    description: str = ""

    def __post_init__(self) -> None:
        if not self.questions:
            raise ValueError(f"JevSchema '{self.name}' must define at least one question.")

    def question_list(self) -> list[QuestionSpec]:
        return list(self.questions.values())


@dataclass
class QuestionResult:
    """Structured output for a single Jev question evaluation."""

    name: str
    kind: QuestionKind
    status: Literal["ok", "not_applicable"] = "ok"
    confidence: float | None = None
    entropy: float | None = None
    # Noul fields
    prob: float | None = None
    verdict: bool | None = None
    threshold: float | None = None
    # Choice fields
    winner: str | None = None
    probs: dict[str, float] = field(default_factory=dict)
    # Score fields
    score: float | None = None
    std: float | None = None
    bucket_probs: dict[str, float] = field(default_factory=dict)
    # Diagnostics
    raw_logits: dict[str, float] = field(default_factory=dict)
    modality_mode: str = "shared"

    def to_dict(self) -> dict[str, Any]:
        base: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "status": self.status,
            "modality_mode": self.modality_mode,
        }
        if self.status != "ok":
            return base
        base["confidence"] = round(float(self.confidence or 0.0), 6)
        if self.entropy is not None:
            base["entropy"] = round(float(self.entropy), 6)
        if self.kind == "noul":
            base["prob"] = round(float(self.prob or 0.0), 6)
            base["verdict"] = bool(self.verdict)
            base["threshold"] = float(self.threshold or 0.5)
        elif self.kind == "choice":
            base["winner"] = self.winner
            base["probs"] = {k: round(float(v), 6) for k, v in self.probs.items()}
        elif self.kind == "score":
            base["score"] = round(float(self.score or 0.0), 6)
            base["std"] = round(float(self.std or 0.0), 6)
            base["bucket_probs"] = {k: round(float(v), 6) for k, v in self.bucket_probs.items()}
        if self.raw_logits:
            base["raw_logits"] = {k: round(float(v), 6) for k, v in self.raw_logits.items()}
        return base


def _parse_question(name: str, cfg: dict[str, Any]) -> QuestionSpec:
    qtype = cfg.get("type")
    modality: ModalityRequirement = cfg.get("modality_requires", "any")
    if modality not in ("any", "visual", "audio"):
        raise ValueError(f"Question '{name}' has invalid modality_requires: {modality!r}")
    prompt = str(cfg["prompt"]).strip()

    if qtype == "noul":
        return NoulQuestion(
            name=name,
            prompt=prompt,
            yes_label=str(cfg.get("yes_label", "Yes")).strip(),
            no_label=str(cfg.get("no_label", "No")).strip(),
            threshold=float(cfg.get("threshold", 0.65)),
            modality_requires=modality,
        )
    if qtype == "choice":
        options = {str(k): str(v).strip() for k, v in cfg["options"].items()}
        return ChoiceQuestion(
            name=name,
            prompt=prompt,
            options=options,
            modality_requires=modality,
        )
    if qtype == "score":
        raw_scale = cfg["scale"]
        buckets: list[ScoreBucket] = []
        for k, entry in raw_scale.items():
            buckets.append(
                ScoreBucket(
                    key=str(k),
                    value=float(entry["value"]),
                    label=str(entry["label"]).strip(),
                )
            )
        return ScoreQuestion(
            name=name,
            prompt=prompt,
            buckets=buckets,
            modality_requires=modality,
        )
    raise ValueError(f"Question '{name}' has unsupported type: {qtype!r}")


def load_schema_yaml(path: str | Path) -> JevSchema:
    """Load and validate a JevSchema from a YAML file."""
    schema_path = Path(path)
    data = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid schema YAML at {schema_path}: root must be a mapping.")
    raw_questions = data.get("questions")
    if not isinstance(raw_questions, dict) or not raw_questions:
        raise ValueError(f"Schema YAML at {schema_path} must contain non-empty 'questions'.")
    questions = {str(name): _parse_question(str(name), qcfg) for name, qcfg in raw_questions.items()}
    return JevSchema(
        name=str(data.get("name", schema_path.stem)),
        version=str(data.get("version", "1.0")),
        description=str(data.get("description", "")).strip(),
        system_prompt=str(
            data.get(
                "system_prompt",
                "You are an objective media classifier. Output only the single option key.",
            )
        ).strip(),
        questions=questions,
    )


def default_adult_schema() -> JevSchema:
    """Return the built-in multi-dimensional adult content detection schema."""
    repo_candidate = Path(__file__).resolve().parents[3] / "configs" / "adult_content_v1.yaml"
    if repo_candidate.is_file():
        return load_schema_yaml(repo_candidate)

    return JevSchema(
        name="adult_content_v1",
        version="1.0",
        description=(
            "Multi-dimensional Jev System-One schema for multimodal (video + audio) "
            "adult/NSFW content detection using Qwen2.5-Omni-3B Thinker-Only."
        ),
        system_prompt=(
            "You are an objective automated media content-rating classifier. "
            "Analyze the provided video frames and audio track strictly for age-rating "
            "and adult-content moderation. Output only the single option letter or digit "
            "matching the best answer."
        ),
        questions={
            "is_adult": NoulQuestion(
                name="is_adult",
                prompt=(
                    "Does this media clip contain explicit adult/pornographic content "
                    "(explicit sexual acts or explicit sexualized nudity)?"
                ),
                yes_label="Yes, explicit adult/pornographic content",
                no_label="No, safe or non-explicit content",
                threshold=0.65,
            ),
            "explicit_level": ChoiceQuestion(
                name="explicit_level",
                prompt="Classify the explicitness tier of this media clip.",
                options={
                    "normal": "Ordinary non-sexual content (news, vlog, drama, sports, scenery, etc.)",
                    "suggestive": "Flirtatious, revealing outfits, or swimwear without explicit nudity or sexual acts",
                    "softcore": "Explicit nudity or strong erotic scenes without graphic explicit sexual acts",
                    "hardcore": "Graphic explicit sexual acts or hardcore pornography",
                },
            ),
            "visual_explicit": NoulQuestion(
                name="visual_explicit",
                prompt=(
                    "Focusing strictly on the visual frames, does the video depict explicit "
                    "sexual nudity or explicit sexual acts?"
                ),
                yes_label="Yes, visually explicit",
                no_label="No, not visually explicit",
                threshold=0.65,
                modality_requires="visual",
            ),
            "audio_explicit": NoulQuestion(
                name="audio_explicit",
                prompt=(
                    "Focusing strictly on the audio track, does the sound contain explicit "
                    "sexual vocalizations, moaning, or pornographic audio cues?"
                ),
                yes_label="Yes, audio is sexually explicit",
                no_label="No, audio is not sexually explicit",
                threshold=0.65,
                modality_requires="audio",
            ),
            "content_style": ChoiceQuestion(
                name="content_style",
                prompt="Identify the visual medium style of this clip.",
                options={
                    "live_action": "Real-world live-action camera footage",
                    "animation": "2D anime, hentai, or 3D CGI animation",
                    "unclear": "Non-visual, heavily obscured, or ambiguous",
                },
                modality_requires="visual",
            ),
            "severity": ScoreQuestion(
                name="severity",
                prompt="Rate the adult explicitness severity from 0 (completely safe) to 4 (graphic hardcore pornography).",
                buckets=[
                    ScoreBucket("0", 0.00, "Completely safe / G-rated"),
                    ScoreBucket("1", 0.25, "Mildly suggestive or revealing"),
                    ScoreBucket("2", 0.50, "Erotic / soft suggestive adult theme"),
                    ScoreBucket("3", 0.75, "Explicit nudity / softcore adult content"),
                    ScoreBucket("4", 1.00, "Graphic explicit sexual acts / hardcore pornography"),
                ],
            ),
        },
    )
