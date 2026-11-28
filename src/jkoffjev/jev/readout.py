"""Zero-shot single-forward logit readout and probability decoding for Jev primitives."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F

from jkoffjev.config import CalibrationProfile, QuestionCalibration
from jkoffjev.jev.schema import (
    ChoiceQuestion,
    NoulQuestion,
    QuestionResult,
    QuestionSpec,
    ScoreQuestion,
)


def extract_anchor_logits(
    vocab_logits: torch.Tensor,
    anchor_token_groups: Sequence[Sequence[int]],
) -> torch.Tensor:
    """Extract per-option logits from the final vocabulary logit vector.

    Args:
        vocab_logits: 1D tensor of shape ``(vocab_size,)`` or 2D ``(1, vocab_size)``.
        anchor_token_groups: List of token-ID variant groups, one per option
            (e.g., ``[[id("A"), id(" A")], [id("B"), id(" B")]]``). Multiple
            surface variants for the same option are combined via ``logsumexp``.

    Returns:
        1D float32 tensor of shape ``(num_options,)``.
    """
    if vocab_logits.ndim == 2:
        if vocab_logits.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, got shape {tuple(vocab_logits.shape)}")
        vocab_logits = vocab_logits[0]
    if vocab_logits.ndim != 1:
        raise ValueError(f"Expected 1D vocab logits, got shape {tuple(vocab_logits.shape)}")

    logits_f32 = vocab_logits.detach().float()
    option_scores: list[torch.Tensor] = []
    for group in anchor_token_groups:
        if not group:
            raise ValueError("Anchor token group must not be empty.")
        idx = torch.tensor(group, dtype=torch.long, device=logits_f32.device)
        vals = logits_f32.index_select(0, idx)
        if vals.numel() == 1:
            option_scores.append(vals[0])
        else:
            option_scores.append(torch.logsumexp(vals, dim=0))
    return torch.stack(option_scores, dim=0)


def apply_calibration(
    option_logits: torch.Tensor,
    calibration: QuestionCalibration | None = None,
) -> torch.Tensor:
    """Apply optional prior-bias subtraction and temperature scaling."""
    z = option_logits.detach().float()
    if calibration is None:
        return z
    if calibration.bias:
        if len(calibration.bias) != z.numel():
            raise ValueError(
                f"Calibration bias length ({len(calibration.bias)}) does not match "
                f"option count ({z.numel()})."
            )
        bias_t = torch.tensor(calibration.bias, dtype=torch.float32, device=z.device)
        z = z - bias_t
    temp = max(float(calibration.temperature), 1e-4)
    return z / temp


def compute_entropy_and_confidence(probs: torch.Tensor) -> tuple[float, float]:
    """Compute Shannon entropy H(P) and normalized confidence 1 - H(P)/ln(K)."""
    k = probs.numel()
    p = torch.clamp(probs.float(), min=1e-12, max=1.0)
    entropy = float(-(p * torch.log(p)).sum().item())
    max_entropy = math.log(max(k, 2))
    confidence = max(0.0, min(1.0, 1.0 - entropy / max_entropy))
    return entropy, confidence


def decode_question_from_logits(
    question: QuestionSpec,
    option_logits: torch.Tensor,
    option_keys: Sequence[str] | None = None,
    *,
    calibration: QuestionCalibration | None = None,
    modality_mode: str = "shared",
) -> QuestionResult:
    """Convert raw option logits into a strongly typed QuestionResult."""
    keys = list(option_keys) if option_keys is not None else list(question.option_keys)
    raw_list = option_logits.detach().float().cpu().tolist()
    if len(keys) != len(raw_list):
        raise ValueError(f"Mismatch between keys ({len(keys)}) and logits ({len(raw_list)}).")

    # Reorder logits into canonical schema option order if permuted.
    canonical_keys = list(question.option_keys)
    if keys != canonical_keys:
        key_to_logit = dict(zip(keys, raw_list, strict=True))
        ordered = [key_to_logit[k] for k in canonical_keys]
        raw_tensor = torch.tensor(ordered, dtype=torch.float32)
    else:
        raw_tensor = torch.tensor(raw_list, dtype=torch.float32)

    calibrated = apply_calibration(raw_tensor, calibration)
    probs_t = F.softmax(calibrated, dim=-1)
    probs_list = probs_t.tolist()
    entropy, confidence = compute_entropy_and_confidence(probs_t)
    raw_logits_map = {k: float(v) for k, v in zip(canonical_keys, raw_tensor.tolist(), strict=True)}
    probs_map = {k: float(v) for k, v in zip(canonical_keys, probs_list, strict=True)}

    if isinstance(question, NoulQuestion):
        prob_yes = float(probs_map["yes"])
        return QuestionResult(
            name=question.name,
            kind="noul",
            status="ok",
            confidence=confidence,
            entropy=entropy,
            prob=prob_yes,
            verdict=prob_yes >= question.threshold,
            threshold=question.threshold,
            raw_logits=raw_logits_map,
            modality_mode=modality_mode,
        )

    if isinstance(question, ChoiceQuestion):
        winner = max(probs_map.items(), key=lambda item: item[1])[0]
        return QuestionResult(
            name=question.name,
            kind="choice",
            status="ok",
            confidence=confidence,
            entropy=entropy,
            winner=winner,
            probs=probs_map,
            raw_logits=raw_logits_map,
            modality_mode=modality_mode,
        )

    if isinstance(question, ScoreQuestion):
        values = question.values
        expected = sum(p * v for p, v in zip(probs_list, values, strict=True))
        variance = sum(p * ((v - expected) ** 2) for p, v in zip(probs_list, values, strict=True))
        return QuestionResult(
            name=question.name,
            kind="score",
            status="ok",
            confidence=confidence,
            entropy=entropy,
            score=float(expected),
            std=float(math.sqrt(max(variance, 0.0))),
            bucket_probs=probs_map,
            raw_logits=raw_logits_map,
            modality_mode=modality_mode,
        )

    raise TypeError(f"Unsupported question type: {type(question)!r}")


def average_permuted_logits(
    forward_logits: torch.Tensor,
    forward_keys: Sequence[str],
    swapped_logits: torch.Tensor,
    swapped_keys: Sequence[str],
    canonical_keys: Sequence[str],
) -> torch.Tensor:
    """Average aligned raw logits from forward and swapped option orders."""
    fwd_map = dict(zip(forward_keys, forward_logits.detach().float().cpu().tolist(), strict=True))
    swp_map = dict(zip(swapped_keys, swapped_logits.detach().float().cpu().tolist(), strict=True))
    # Subtract per-pass mean to remove additive shift before averaging.
    fwd_mean = sum(fwd_map.values()) / len(fwd_map)
    swp_mean = sum(swp_map.values()) / len(swp_map)
    merged = [0.5 * ((fwd_map[k] - fwd_mean) + (swp_map[k] - swp_mean)) for k in canonical_keys]
    return torch.tensor(merged, dtype=torch.float32)


class ZeroShotLogitReadout:
    """Default zero-shot Jev readout operating directly on Thinker vocab logits."""

    def __init__(self, calibration: CalibrationProfile | None = None) -> None:
        self.calibration = calibration or CalibrationProfile()

    def decode(
        self,
        question: QuestionSpec,
        vocab_logits: torch.Tensor,
        anchor_token_groups: Sequence[Sequence[int]],
        option_keys: Sequence[str] | None = None,
        *,
        modality_mode: str = "shared",
    ) -> QuestionResult:
        option_logits = extract_anchor_logits(vocab_logits, anchor_token_groups)
        return decode_question_from_logits(
            question=question,
            option_logits=option_logits,
            option_keys=option_keys,
            calibration=self.calibration.get(question.name),
            modality_mode=modality_mode,
        )
