"""Safe Thinker-only loader supporting both standard Qwen2.5-Omni and jevtrainer-omni3b."""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file

from jkoffjev.config import DTypeName, ModelLoadConfig
from jkoffjev.jev.decision_head import (
    DecisionHeadConfig,
    JevSlotHead,
    MultiTaskDecisionHead,
    load_decision_head,
)
from jkoffjev.jev.prompts import DECISION_MARKER_TOKEN


@dataclass(frozen=True)
class ThinkerStats:
    """Verified parameter breakdown confirming zero Talker/Token2Wav modules."""

    total_params: int
    vision_params: int
    audio_params: int
    llm_params: int
    lm_head_params: int
    has_talker: bool
    has_token2wav: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_params": self.total_params,
            "total_params_b": round(self.total_params / 1e9, 4),
            "vision_params_m": round(self.vision_params / 1e6, 2),
            "audio_params_m": round(self.audio_params / 1e6, 2),
            "llm_params_b": round(self.llm_params / 1e9, 4),
            "lm_head_params_m": round(self.lm_head_params / 1e6, 2),
            "has_talker": self.has_talker,
            "has_token2wav": self.has_token2wav,
        }


@dataclass
class JevTrainerArtifacts:
    """Optional jevtrainer checkpoint metadata (MarkerReadout special embedding & calibration)."""

    readout_type: str = "marker"
    decision_token: str = DECISION_MARKER_TOKEN
    special_weight: torch.Tensor | None = None  # shape: (num_special, hidden_size), fp32
    default_temperature: float | None = None
    use_audio_in_video: bool | None = None
    readout_options: dict[str, Any] | None = None


@dataclass(frozen=True)
class CheckpointLayout:
    """Resolved paths for loading a standard HF Thinker or jevtrainer-omni3b checkpoint."""

    model_path: str
    tokenizer_path: str
    is_jevtrainer: bool = False
    root_dir: Path | None = None


@dataclass
class ThinkerBundle:
    """Loaded Thinker-only model, processor, optional Decision Head, jevtrainer artifacts & stats."""

    model: nn.Module
    processor: Any
    stats: ThinkerStats
    decision_head: JevSlotHead | MultiTaskDecisionHead | None = None
    decision_head_config: DecisionHeadConfig | None = None
    jevtrainer: JevTrainerArtifacts | None = None


def verify_thinker_only(model: nn.Module) -> ThinkerStats:
    """Assert that Talker and Token2Wav are completely absent from the loaded model."""
    has_talker = hasattr(model, "talker")
    has_token2wav = hasattr(model, "token2wav")

    for name, _ in model.named_modules():
        parts = name.split(".")
        if "talker" in parts:
            has_talker = True
        if "token2wav" in parts:
            has_token2wav = True

    if has_talker or has_token2wav:
        raise RuntimeError(
            "Loaded model violates Thinker-only invariant: "
            f"has_talker={has_talker}, has_token2wav={has_token2wav}. "
            "Use Qwen2_5OmniThinkerForConditionalGeneration instead of full Omni."
        )

    total = vision = audio = llm = lm_head = 0
    for name, param in model.named_parameters():
        n = param.numel()
        total += n
        if "visual" in name:
            vision += n
        elif "audio_tower" in name:
            audio += n
        elif "lm_head" in name:
            lm_head += n
        else:
            llm += n

    return ThinkerStats(
        total_params=total,
        vision_params=vision,
        audio_params=audio,
        llm_params=llm,
        lm_head_params=lm_head,
        has_talker=False,
        has_token2wav=False,
    )


def resolve_checkpoint_layout(model_id_or_path: str) -> CheckpointLayout:
    """Resolve model & tokenizer paths for both standard HF repos and jevtrainer checkpoints.

    A ``jevtrainer`` checkpoint (such as ``weihongliang/jevtrainer-omni3b-2026-10-04``)
    places Thinker weights in ``model/`` and the processor/tokenizer (with ``<decision>``)
    in ``tokenizer/``, alongside root ``readout.json``, ``readout.safetensors``, and
    ``calibration.json``.
    """
    candidate = Path(model_id_or_path).expanduser()
    if candidate.is_dir():
        model_sub = candidate / "model"
        tok_sub = candidate / "tokenizer"
        if (model_sub / "config.json").is_file():
            return CheckpointLayout(
                model_path=str(model_sub.resolve()),
                tokenizer_path=str(tok_sub.resolve() if tok_sub.is_dir() else model_sub.resolve()),
                is_jevtrainer=True,
                root_dir=candidate.resolve(),
            )
        return CheckpointLayout(
            model_path=str(candidate.resolve()),
            tokenizer_path=str(candidate.resolve()),
            is_jevtrainer=False,
            root_dir=candidate.resolve(),
        )

    # Remote Hugging Face Hub repo: detect jevtrainer subdirectory layout cleanly.
    try:
        from huggingface_hub import file_exists, snapshot_download

        if file_exists(model_id_or_path, "model/config.json"):
            local_root = Path(snapshot_download(model_id_or_path)).resolve()
            model_sub = local_root / "model"
            tok_sub = local_root / "tokenizer"
            return CheckpointLayout(
                model_path=str(model_sub),
                tokenizer_path=str(tok_sub if tok_sub.is_dir() else model_sub),
                is_jevtrainer=True,
                root_dir=local_root,
            )
    except Exception:
        # Fall back cleanly to standard HF from_pretrained resolution.
        pass

    return CheckpointLayout(
        model_path=model_id_or_path,
        tokenizer_path=model_id_or_path,
        is_jevtrainer=False,
        root_dir=None,
    )


def load_jevtrainer_artifacts(root_dir: Path | None) -> JevTrainerArtifacts | None:
    """Load optional ``readout.json``, ``readout.safetensors``, and ``calibration.json``."""
    if root_dir is None or not root_dir.is_dir():
        return None

    readout_json = root_dir / "readout.json"
    readout_weights = root_dir / "readout.safetensors"
    cal_json = root_dir / "calibration.json"

    if not any(p.is_file() for p in (readout_json, readout_weights, cal_json)):
        return None

    readout_type = "marker"
    readout_options: dict[str, Any] = {}
    use_audio_in_video: bool | None = None
    if readout_json.is_file():
        meta = json.loads(readout_json.read_text(encoding="utf-8"))
        readout_type = str(meta.get("readout", "marker"))
        readout_options = dict(meta.get("readout_options") or {})
        if "use_audio_in_video" in readout_options:
            use_audio_in_video = bool(readout_options["use_audio_in_video"])

    special_weight: torch.Tensor | None = None
    if readout_weights.is_file():
        tensors = load_file(str(readout_weights), device="cpu")
        if "special.weight" in tensors:
            special_weight = tensors["special.weight"].detach().float()

    default_temp: float | None = None
    if cal_json.is_file():
        cal_data = json.loads(cal_json.read_text(encoding="utf-8"))
        temp_block = cal_data.get("temperature")
        if isinstance(temp_block, dict) and "default" in temp_block:
            default_temp = float(temp_block["default"])
        elif isinstance(temp_block, (int, float)):
            default_temp = float(temp_block)

    return JevTrainerArtifacts(
        readout_type=readout_type,
        decision_token=DECISION_MARKER_TOKEN,
        special_weight=special_weight,
        default_temperature=default_temp,
        use_audio_in_video=use_audio_in_video,
        readout_options=readout_options or None,
    )


def _resolve_dtype(name: DTypeName) -> torch.dtype | str:
    mapping: dict[str, torch.dtype | str] = {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return mapping[name]


def _from_pretrained_dtype_kwarg(cls: type) -> str:
    """Return 'dtype' on transformers >=5 where preferred, else 'torch_dtype'."""
    sig = inspect.signature(cls.from_pretrained)
    if "dtype" in sig.parameters:
        return "dtype"
    return "torch_dtype"


def load_thinker_only(config: ModelLoadConfig) -> ThinkerBundle:
    """Load Qwen2_5OmniThinkerForConditionalGeneration directly without Talker weights."""
    from transformers import (
        AutoConfig,
        Qwen2_5OmniProcessor,
        Qwen2_5OmniThinkerForConditionalGeneration,
    )

    layout = resolve_checkpoint_layout(config.model_id_or_path)
    jevtrainer_artifacts = load_jevtrainer_artifacts(layout.root_dir)

    dtype_val = _resolve_dtype(config.dtype)
    dtype_kwarg = _from_pretrained_dtype_kwarg(Qwen2_5OmniThinkerForConditionalGeneration)

    raw_cfg = AutoConfig.from_pretrained(
        layout.model_path,
        trust_remote_code=config.trust_remote_code,
    )
    thinker_cfg = getattr(raw_cfg, "thinker_config", raw_cfg)

    single_target_device = (
        config.device_map if config.device_map in ("cpu", "mps") else None
    )
    load_kwargs: dict[str, Any] = {
        "config": thinker_cfg,
        dtype_kwarg: dtype_val,
        "low_cpu_mem_usage": True,
        "trust_remote_code": config.trust_remote_code,
    }
    if single_target_device is None:
        load_kwargs["device_map"] = config.device_map
    if config.attn_implementation:
        load_kwargs["attn_implementation"] = config.attn_implementation

    if config.load_in_4bit or config.load_in_8bit:
        from transformers import BitsAndBytesConfig

        if config.load_in_4bit:
            compute_dtype = dtype_val if isinstance(dtype_val, torch.dtype) else torch.bfloat16
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
        else:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        layout.model_path,
        **load_kwargs,
    )
    if single_target_device is not None:
        model = model.to(single_target_device)

    if config.lora_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, config.lora_path)

    model.eval()
    stats = verify_thinker_only(model)

    processor = Qwen2_5OmniProcessor.from_pretrained(
        layout.tokenizer_path,
        trust_remote_code=config.trust_remote_code,
    )

    decision_head = None
    decision_head_cfg = None
    if config.head_path:
        target_device = next(model.parameters()).device
        decision_head, decision_head_cfg = load_decision_head(
            config.head_path,
            map_location=target_device,
        )
        decision_head.to(target_device)

    return ThinkerBundle(
        model=model,
        processor=processor,
        stats=stats,
        decision_head=decision_head,
        decision_head_config=decision_head_cfg,
        jevtrainer=jevtrainer_artifacts,
    )
