"""Post-hoc probability calibration (Temperature / Prior Bias) and metrics."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from jkoffjev.config import CalibrationProfile, QuestionCalibration


@dataclass
class CalibrationMetrics:
    """Standard probability calibration quality metrics."""

    nll: float
    brier: float
    ece: float
    accuracy: float
    num_samples: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "nll": round(self.nll, 6),
            "brier": round(self.brier, 6),
            "ece": round(self.ece, 6),
            "accuracy": round(self.accuracy, 6),
            "num_samples": self.num_samples,
        }


@dataclass
class CalibrationResult:
    """Fitted calibration parameters and before/after diagnostics."""

    question_name: str
    calibration: QuestionCalibration
    before: CalibrationMetrics
    after: CalibrationMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_name": self.question_name,
            "temperature": round(self.calibration.temperature, 6),
            "bias": [round(b, 6) for b in self.calibration.bias],
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
        }


def compute_calibration_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    num_bins: int = 10,
) -> CalibrationMetrics:
    """Compute NLL, multi-class Brier score, ECE, and top-1 accuracy."""
    logits_f = logits.detach().float()
    labels_l = labels.detach().long()
    n, num_classes = logits_f.shape

    nll = float(F.cross_entropy(logits_f, labels_l).item())
    probs = F.softmax(logits_f, dim=-1)
    one_hot = F.one_hot(labels_l, num_classes=num_classes).float()
    brier = float(((probs - one_hot) ** 2).sum(dim=-1).mean().item())

    confidences, predictions = probs.max(dim=-1)
    correct = (predictions == labels_l).float()
    accuracy = float(correct.mean().item())

    # Expected Calibration Error over equal-width confidence bins.
    ece = 0.0
    bin_edges = torch.linspace(0.0, 1.0, steps=num_bins + 1, device=logits_f.device)
    for idx in range(num_bins):
        lo, hi = bin_edges[idx], bin_edges[idx + 1]
        if idx == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum().item())
        if count > 0:
            avg_conf = float(confidences[mask].mean().item())
            avg_acc = float(correct[mask].mean().item())
            ece += (count / n) * abs(avg_conf - avg_acc)

    return CalibrationMetrics(nll=nll, brier=brier, ece=float(ece), accuracy=accuracy, num_samples=n)


def fit_temperature_and_bias(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    question_name: str = "is_adult",
    fit_bias: bool = True,
    max_steps: int = 200,
    lr: float = 0.05,
) -> CalibrationResult:
    """Fit post-hoc temperature ``T`` and optional prior bias ``b`` via NLL minimization."""
    logits_f = logits.detach().float()
    labels_l = labels.detach().long()
    if logits_f.ndim != 2:
        raise ValueError(f"Expected 2D logits (N, K), got shape {tuple(logits_f.shape)}")
    num_classes = logits_f.shape[1]

    before = compute_calibration_metrics(logits_f, labels_l)

    log_temp = torch.zeros((), dtype=torch.float32, requires_grad=True)
    bias = torch.zeros(num_classes, dtype=torch.float32, requires_grad=fit_bias)
    params = [log_temp] + ([bias] if fit_bias else [])
    optimizer = torch.optim.LBFGS(params, lr=lr, max_iter=max_steps, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        scaled = (logits_f - bias.unsqueeze(0)) / temp if fit_bias else logits_f / temp
        # Weak L2 regularization keeps bias centered and stable on small validation sets.
        reg = 1e-4 * (bias.pow(2).sum() if fit_bias else 0.0) + 1e-4 * log_temp.pow(2)
        loss = F.cross_entropy(scaled, labels_l) + reg
        loss.backward()
        return loss

    optimizer.step(closure)

    fitted_temp = float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())
    if fit_bias:
        b = bias.detach() - bias.detach().mean()
        fitted_bias = [float(v) for v in b.tolist()]
        calibrated_logits = (logits_f - b.unsqueeze(0)) / fitted_temp
    else:
        fitted_bias = []
        calibrated_logits = logits_f / fitted_temp

    after = compute_calibration_metrics(calibrated_logits, labels_l)
    return CalibrationResult(
        question_name=question_name,
        calibration=QuestionCalibration(temperature=fitted_temp, bias=fitted_bias),
        before=before,
        after=after,
    )


def save_calibration_profile(
    profile: CalibrationProfile,
    path: str | Path,
    diagnostics: dict[str, Any] | None = None,
) -> Path:
    """Save CalibrationProfile to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "version": profile.version,
        "questions": {k: asdict(v) for k, v in profile.questions.items()},
    }
    if diagnostics:
        payload["diagnostics"] = diagnostics
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_calibration_profile(path: str | Path) -> CalibrationProfile:
    """Load CalibrationProfile from JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = {
        name: QuestionCalibration(
            temperature=float(cfg.get("temperature", 1.0)),
            bias=[float(x) for x in cfg.get("bias", [])],
        )
        for name, cfg in data.get("questions", {}).items()
    }
    return CalibrationProfile(version=str(data.get("version", "1.0")), questions=questions)
