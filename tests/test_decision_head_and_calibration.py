"""Tests for Jev-Omni Decision Head modules and post-hoc temperature/bias calibration."""

from __future__ import annotations

from pathlib import Path

import torch

from jkoffjev.config import CalibrationProfile
from jkoffjev.jev.decision_head import (
    MASK_FILL_VALUE,
    DecisionHeadConfig,
    JevSlotHead,
    MultiTaskDecisionHead,
    load_decision_head,
    save_decision_head,
)
from jkoffjev.training.calibration import (
    fit_temperature_and_bias,
    load_calibration_profile,
    save_calibration_profile,
)
from jkoffjev.training.head_trainer import (
    HeadTrainConfig,
    ranked_probability_score_loss,
    train_slot_head,
)


def test_jev_slot_head_masking_normalization_and_roundtrip(tmp_path: Path) -> None:
    head = JevSlotHead(hidden_size=32, max_slots=256)
    feats = torch.randn(20, 32) * 5.0 + 10.0
    head.set_feature_stats(feats)

    counts = torch.tensor([2, 4])
    out = head(feats[:2], counts=counts)
    assert out.shape == (2, 256)
    # Inactive slots must be masked to -1e30.
    assert torch.all(out[0, 2:] == MASK_FILL_VALUE)
    assert torch.all(out[1, 4:] == MASK_FILL_VALUE)
    assert torch.all(out[0, :2] > -1e6)

    # Verify gradient flows through active slots cleanly.
    loss = out[0, :2].sum()
    loss.backward()
    assert head.linear.weight.grad is not None

    cfg = DecisionHeadConfig(hidden_size=32, max_slots=256, head_type="slot_256", temperature=1.2)
    save_decision_head(head, cfg, tmp_path / "slot_head")
    reloaded, r_cfg = load_decision_head(tmp_path / "slot_head")
    assert isinstance(reloaded, JevSlotHead)
    assert r_cfg.temperature == 1.2
    with torch.no_grad():
        assert torch.allclose(head(feats[:2], counts=counts), reloaded(feats[:2], counts=counts))


def test_multi_task_decision_head_roundtrip(tmp_path: Path) -> None:
    tasks = {"is_adult": 2, "explicit_level": 4, "severity": 5}
    head = MultiTaskDecisionHead(hidden_size=16, task_num_options=tasks)
    x = torch.randn(8, 16)
    head.set_feature_stats(x)
    assert head(x, "explicit_level").shape == (8, 4)

    cfg = DecisionHeadConfig(
        hidden_size=16,
        head_type="multi_task",
        task_num_options=tasks,
    )
    save_decision_head(head, cfg, tmp_path / "mt_head")
    reloaded, _ = load_decision_head(tmp_path / "mt_head")
    assert isinstance(reloaded, MultiTaskDecisionHead)
    with torch.no_grad():
        assert torch.allclose(head(x, "severity"), reloaded(x, "severity"))


def test_head_trainer_converges_and_exports_artifacts(tmp_path: Path) -> None:
    torch.manual_seed(42)
    d = 24
    pos = torch.randn(40, d) + 2.0
    neg = torch.randn(40, d) - 2.0
    feats = torch.cat([pos, neg], dim=0)
    labels = torch.cat([torch.zeros(40, dtype=torch.long), torch.ones(40, dtype=torch.long)])
    counts = torch.full((80,), 2, dtype=torch.long)

    summary = train_slot_head(
        feats,
        labels,
        counts,
        tmp_path / "trained",
        config=HeadTrainConfig(epochs=50, batch_size=16, lr=0.05),
    )
    assert summary.head_path.is_file()
    assert summary.config_path.is_file()
    assert summary.val_accuracy >= 0.95
    assert summary.val_brier < 0.15


def test_temperature_calibration_reduces_overconfidence_nll(tmp_path: Path) -> None:
    torch.manual_seed(0)
    # Create overconfident logits (scaled by 6x) with ~15% label noise.
    n = 200
    true_logits = torch.randn(n, 2)
    probs = torch.softmax(true_logits, dim=-1)
    labels = torch.multinomial(probs, num_samples=1).squeeze(1)
    overconfident_logits = true_logits * 6.0 + torch.tensor([1.5, -1.5])

    res = fit_temperature_and_bias(overconfident_logits, labels, question_name="is_adult")
    assert res.calibration.temperature > 2.0
    assert res.after.nll < res.before.nll
    assert res.after.ece < res.before.ece

    profile = CalibrationProfile(questions={"is_adult": res.calibration})
    cal_path = save_calibration_profile(profile, tmp_path / "cal.json", diagnostics={"is_adult": res.to_dict()})
    loaded = load_calibration_profile(cal_path)
    assert loaded.get("is_adult").temperature == res.calibration.temperature


def test_ranked_probability_score_respects_ordinal_distance() -> None:
    """RPS must penalize predicting tier 0 more than tier 3 when ground truth is tier 4."""
    gold = torch.tensor([4])
    counts = torch.tensor([5])
    near_logits = torch.tensor([[-5.0, -5.0, -5.0, 5.0, -5.0]])  # predicts tier 3
    far_logits = torch.tensor([[5.0, -5.0, -5.0, -5.0, -5.0]])  # predicts tier 0

    rps_near = float(ranked_probability_score_loss(near_logits, gold, counts).item())
    rps_far = float(ranked_probability_score_loss(far_logits, gold, counts).item())
    assert 0.0 < rps_near < rps_far

