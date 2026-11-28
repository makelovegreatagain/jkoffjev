"""Jev-Omni style Decision Head module (FeatureNorm + Slot Linear + Mask).

Mirrors the open-weights Jev-Omni ``_Head256`` design so jkoffjev can start
with zero-shot logit readout and seamlessly upgrade to fine-tuned calibrated
decision heads saved as ``head.pt`` + ``decision_config.json``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

MASK_FILL_VALUE = -1e30


@dataclass
class DecisionHeadConfig:
    """Serializable metadata persisted as ``decision_config.json``."""

    hidden_size: int
    max_slots: int = 256
    head_type: str = "slot_256"  # "slot_256" or "multi_task"
    temperature: float = 1.0
    eps: float = 1e-5
    task_num_options: dict[str, int] | None = None
    schema_name: str = "adult_content_v1"
    metrics: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DecisionHeadConfig:
        return cls(**data)


class JevSlotHead(nn.Module):
    """Jev-Omni ``_Head256`` style normalized linear decision head.

    Takes the final normalized hidden state ``h_last`` from the Thinker
    backbone, standardizes it with dataset statistics ``(mu, sd)``, projects
    to ``max_slots`` option logits, and masks out inactive slots ``>= counts``.
    """

    def __init__(self, hidden_size: int, max_slots: int = 256, eps: float = 1e-5) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.max_slots = int(max_slots)
        self.eps = float(eps)
        self.register_buffer("mu", torch.zeros(1, self.hidden_size, dtype=torch.float32))
        self.register_buffer("sd", torch.ones(1, self.hidden_size, dtype=torch.float32))
        self.linear = nn.Linear(self.hidden_size, self.max_slots, dtype=torch.float32)

    @torch.no_grad()
    def set_feature_stats(self, features: torch.Tensor) -> None:
        """Fit ``mu`` and ``sd`` buffers from a ``(N, hidden_size)`` feature matrix."""
        if features.ndim != 2 or features.shape[1] != self.hidden_size:
            raise ValueError(
                f"Expected features of shape (N, {self.hidden_size}), got {tuple(features.shape)}"
            )
        feats = features.detach().float()
        mu = feats.mean(dim=0, keepdim=True)
        sd = feats.std(dim=0, unbiased=False, keepdim=True).clamp(min=self.eps)
        self.mu.copy_(mu.to(self.mu.device))
        self.sd.copy_(sd.to(self.sd.device))

    def forward(
        self,
        features: torch.Tensor,
        counts: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        """Project hidden states to masked slot logits of shape ``(B, max_slots)``."""
        squeeze = False
        if features.ndim == 1:
            features = features.unsqueeze(0)
            squeeze = True
        normed = (features.float() - self.mu) / self.sd.clamp(min=self.eps)
        logits = self.linear(normed)

        if counts is not None:
            if isinstance(counts, int):
                counts_t = torch.full(
                    (logits.shape[0],), counts, dtype=torch.long, device=logits.device
                )
            else:
                counts_t = counts.to(device=logits.device, dtype=torch.long)
                if counts_t.ndim == 0:
                    counts_t = counts_t.expand(logits.shape[0])
            slots = torch.arange(self.max_slots, device=logits.device).unsqueeze(0)
            logits = logits.masked_fill(slots >= counts_t.unsqueeze(1), MASK_FILL_VALUE)

        return logits[0] if squeeze else logits

    def active_logits(self, features: torch.Tensor, num_options: int) -> torch.Tensor:
        """Return unmasked slice ``[:num_options]`` for a single question."""
        if num_options < 1 or num_options > self.max_slots:
            raise ValueError(f"num_options must be in [1, {self.max_slots}], got {num_options}")
        full = self.forward(features, counts=num_options)
        return full[..., :num_options]


class MultiTaskDecisionHead(nn.Module):
    """Per-question lightweight linear heads sharing a normalized feature trunk.

    Convenient when fine-tuning on a fixed moderation schema with limited
    labeled samples, preventing cross-task slot interference.
    """

    def __init__(
        self,
        hidden_size: int,
        task_num_options: dict[str, int],
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.register_buffer("mu", torch.zeros(1, self.hidden_size, dtype=torch.float32))
        self.register_buffer("sd", torch.ones(1, self.hidden_size, dtype=torch.float32))
        self.heads = nn.ModuleDict(
            {
                name: nn.Linear(self.hidden_size, int(k), dtype=torch.float32)
                for name, k in task_num_options.items()
            }
        )

    @torch.no_grad()
    def set_feature_stats(self, features: torch.Tensor) -> None:
        feats = features.detach().float()
        self.mu.copy_(feats.mean(dim=0, keepdim=True).to(self.mu.device))
        self.sd.copy_(feats.std(dim=0, unbiased=False, keepdim=True).clamp(min=self.eps).to(self.sd.device))

    def forward(self, features: torch.Tensor, task_name: str) -> torch.Tensor:
        if task_name not in self.heads:
            raise KeyError(f"Unknown decision task head: {task_name!r}")
        squeeze = False
        if features.ndim == 1:
            features = features.unsqueeze(0)
            squeeze = True
        normed = (features.float() - self.mu) / self.sd.clamp(min=self.eps)
        logits = self.heads[task_name](normed)
        return logits[0] if squeeze else logits


def save_decision_head(
    head: JevSlotHead | MultiTaskDecisionHead,
    config: DecisionHeadConfig,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Persist ``head.pt`` and ``decision_config.json`` to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    head_path = out / "head.pt"
    cfg_path = out / "decision_config.json"
    torch.save(head.state_dict(), head_path)
    cfg_path.write_text(json.dumps(config.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return head_path, cfg_path


def load_decision_head(
    head_dir: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[JevSlotHead | MultiTaskDecisionHead, DecisionHeadConfig]:
    """Load a persisted decision head and its configuration."""
    root = Path(head_dir)
    cfg_path = root / "decision_config.json"
    head_path = root / "head.pt"
    config = DecisionHeadConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))

    if config.head_type == "slot_256":
        head: JevSlotHead | MultiTaskDecisionHead = JevSlotHead(
            hidden_size=config.hidden_size,
            max_slots=config.max_slots,
            eps=config.eps,
        )
    elif config.head_type == "multi_task":
        if not config.task_num_options:
            raise ValueError("multi_task decision head requires task_num_options in config.")
        head = MultiTaskDecisionHead(
            hidden_size=config.hidden_size,
            task_num_options=config.task_num_options,
            eps=config.eps,
        )
    else:
        raise ValueError(f"Unsupported decision head_type: {config.head_type!r}")

    state = torch.load(head_path, map_location=map_location, weights_only=True)
    head.load_state_dict(state)
    head.eval()
    return head, config
