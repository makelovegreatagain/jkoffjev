"""Offline feature trainer for Jev-Omni style Decision Heads."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from jkoffjev.jev.decision_head import (
    DecisionHeadConfig,
    JevSlotHead,
    save_decision_head,
)
from jkoffjev.training.calibration import compute_calibration_metrics, fit_temperature_and_bias


@dataclass
class HeadTrainConfig:
    """Hyperparameters for training a JevSlotHead on cached Thinker features."""

    epochs: int = 80
    batch_size: int = 64
    lr: float = 1e-2
    weight_decay: float = 1e-3
    brier_weight: float = 0.25
    rps_weight: float = 0.0
    val_ratio: float = 0.2
    max_slots: int = 256
    seed: int = 42
    schema_name: str = "adult_content_v1"


@dataclass
class HeadTrainSummary:
    """Result summary produced by ``train_slot_head``."""

    head_path: Path
    config_path: Path
    train_loss: float
    val_nll: float
    val_brier: float
    val_ece: float
    val_accuracy: float
    fitted_temperature: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "head_path": str(self.head_path),
            "config_path": str(self.config_path),
            "train_loss": round(self.train_loss, 6),
            "val_nll": round(self.val_nll, 6),
            "val_brier": round(self.val_brier, 6),
            "val_ece": round(self.val_ece, 6),
            "val_accuracy": round(self.val_accuracy, 6),
            "fitted_temperature": round(self.fitted_temperature, 6),
        }


def ranked_probability_score_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    """Ranked Probability Score (RPS) over active ordered slots for ordinal tasks."""
    probs = F.softmax(logits.float(), dim=-1)
    one_hot = F.one_hot(labels, num_classes=logits.shape[-1]).float()
    losses: list[torch.Tensor] = []
    for i in range(logits.shape[0]):
        k = int(counts[i].item())
        if k < 2:
            continue
        cdf_p = probs[i, :k].cumsum(dim=0)
        cdf_q = one_hot[i, :k].cumsum(dim=0)
        losses.append(((cdf_p - cdf_q) ** 2).sum() / max(k - 1, 1))
    if not losses:
        return torch.zeros((), dtype=torch.float32, device=logits.device)
    return torch.stack(losses).mean()


def _combined_ce_brier_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    counts: torch.Tensor,
    brier_weight: float,
    rps_weight: float = 0.0,
) -> torch.Tensor:
    """Cross-entropy plus optional masked Brier and ordinal RPS calibration losses."""
    loss = F.cross_entropy(logits, labels)
    if brier_weight > 0.0:
        probs = F.softmax(logits, dim=-1)
        one_hot = F.one_hot(labels, num_classes=logits.shape[-1]).float()
        slots = torch.arange(logits.shape[-1], device=logits.device).unsqueeze(0)
        active = (slots < counts.unsqueeze(1)).float()
        brier = (((probs - one_hot) ** 2) * active).sum(dim=-1).mean()
        loss = loss + brier_weight * brier
    if rps_weight > 0.0:
        loss = loss + rps_weight * ranked_probability_score_loss(logits, labels, counts)
    return loss


def train_slot_head(
    features: torch.Tensor,
    labels: torch.Tensor,
    counts: torch.Tensor,
    output_dir: str | Path,
    config: HeadTrainConfig | None = None,
) -> HeadTrainSummary:
    """Train a ``JevSlotHead`` on cached Thinker hidden states and export ``head.pt``."""
    cfg = config or HeadTrainConfig()
    feats = features.detach().float()
    y = labels.detach().long()
    cnt = counts.detach().long()

    if feats.ndim != 2:
        raise ValueError(f"features must have shape (N, D), got {tuple(feats.shape)}")
    n, hidden_size = feats.shape
    if n < 4:
        raise ValueError(f"Need at least 4 samples to train a decision head, got {n}.")

    gen = torch.Generator().manual_seed(cfg.seed)
    perm = torch.randperm(n, generator=gen)
    val_size = max(1, min(n - 2, int(round(n * cfg.val_ratio))))
    val_idx = perm[:val_size]
    train_idx = perm[val_size:]

    x_tr, y_tr, c_tr = feats[train_idx], y[train_idx], cnt[train_idx]
    x_va, y_va, c_va = feats[val_idx], y[val_idx], cnt[val_idx]

    head = JevSlotHead(hidden_size=hidden_size, max_slots=cfg.max_slots)
    head.set_feature_stats(x_tr)

    optimizer = torch.optim.AdamW(head.linear.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    last_loss = 0.0
    for _ in range(cfg.epochs):
        head.train()
        order = torch.randperm(x_tr.shape[0], generator=gen)
        epoch_loss = 0.0
        steps = 0
        for start in range(0, x_tr.shape[0], cfg.batch_size):
            batch = order[start : start + cfg.batch_size]
            optimizer.zero_grad()
            logits = head(x_tr[batch], counts=c_tr[batch])
            loss = _combined_ce_brier_loss(
                logits, y_tr[batch], c_tr[batch], cfg.brier_weight, cfg.rps_weight
            )
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            steps += 1
        last_loss = epoch_loss / max(steps, 1)

    head.eval()
    with torch.no_grad():
        val_logits = head(x_va, counts=c_va)
        max_k = int(c_va.max().item())
        val_active = val_logits[:, :max_k]

    # Fit post-hoc temperature on validation slice when all val samples share option count.
    if int(c_va.min().item()) == max_k:
        cal_res = fit_temperature_and_bias(val_active, y_va, fit_bias=False)
        fitted_temp = cal_res.calibration.temperature
        val_metrics = cal_res.after
    else:
        fitted_temp = 1.0
        val_metrics = compute_calibration_metrics(val_active, y_va)

    head_cfg = DecisionHeadConfig(
        hidden_size=hidden_size,
        max_slots=cfg.max_slots,
        head_type="slot_256",
        temperature=fitted_temp,
        schema_name=cfg.schema_name,
        metrics=val_metrics.to_dict(),
    )
    head_path, cfg_path = save_decision_head(head, head_cfg, output_dir)
    return HeadTrainSummary(
        head_path=head_path,
        config_path=cfg_path,
        train_loss=last_loss,
        val_nll=val_metrics.nll,
        val_brier=val_metrics.brier,
        val_ece=val_metrics.ece,
        val_accuracy=val_metrics.accuracy,
        fitted_temperature=fitted_temp,
    )
