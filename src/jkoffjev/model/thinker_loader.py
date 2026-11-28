"""Safe Thinker-only loader for Qwen2.5-Omni-3B that never loads Talker or Token2Wav."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from jkoffjev.config import DTypeName, ModelLoadConfig
from jkoffjev.jev.decision_head import (
    DecisionHeadConfig,
    JevSlotHead,
    MultiTaskDecisionHead,
    load_decision_head,
)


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
class ThinkerBundle:
    """Loaded Thinker-only model, processor, optional Decision Head, and stats."""

    model: nn.Module
    processor: Any
    stats: ThinkerStats
    decision_head: JevSlotHead | MultiTaskDecisionHead | None = None
    decision_head_config: DecisionHeadConfig | None = None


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
        Qwen2_5OmniProcessor,
        Qwen2_5OmniThinkerForConditionalGeneration,
    )

    dtype_val = _resolve_dtype(config.dtype)
    dtype_kwarg = _from_pretrained_dtype_kwarg(Qwen2_5OmniThinkerForConditionalGeneration)

    load_kwargs: dict[str, Any] = {
        dtype_kwarg: dtype_val,
        "device_map": config.device_map,
        "trust_remote_code": config.trust_remote_code,
    }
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
        config.model_id_or_path,
        **load_kwargs,
    )

    if config.lora_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, config.lora_path)

    model.eval()
    stats = verify_thinker_only(model)

    processor = Qwen2_5OmniProcessor.from_pretrained(
        config.model_id_or_path,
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
    )
