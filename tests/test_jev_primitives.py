"""Tests for Jev typed primitives, YAML schema, single-token anchors, and readout math."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from jkoffjev.config import QuestionCalibration
from jkoffjev.jev.prompts import build_question_suffix, resolve_anchor_token_ids
from jkoffjev.jev.readout import (
    average_permuted_logits,
    decode_question_from_logits,
    extract_anchor_logits,
)
from jkoffjev.jev.schema import (
    ChoiceQuestion,
    NoulQuestion,
    ScoreBucket,
    ScoreQuestion,
    default_adult_schema,
    load_schema_yaml,
)
from jkoffjev.model.backends import AsciiByteTokenizer


def test_default_schema_matches_repo_yaml() -> None:
    yaml_path = Path(__file__).resolve().parents[1] / "configs" / "adult_content_v1.yaml"
    assert yaml_path.is_file()
    loaded = load_schema_yaml(yaml_path)
    default = default_adult_schema()

    assert loaded.name == default.name == "adult_content_v1"
    assert list(loaded.questions.keys()) == [
        "is_adult",
        "explicit_level",
        "visual_explicit",
        "audio_explicit",
        "content_style",
        "severity",
    ]
    assert loaded.questions["audio_explicit"].modality_requires == "audio"
    assert loaded.questions["visual_explicit"].modality_requires == "visual"


def test_anchor_resolution_rejects_multi_token_anchors() -> None:
    tok = AsciiByteTokenizer()
    groups = resolve_anchor_token_ids(tok, ["A", "B", "C", "D"], include_space_variants=False)
    assert groups == [[ord("A")], [ord("B")], [ord("C")], [ord("D")]]

    with pytest.raises(ValueError, match="strictly single-token"):
        resolve_anchor_token_ids(tok, ["YES", "NO"])


def test_noul_choice_score_decoding_and_calibration() -> None:
    noul = NoulQuestion(name="is_adult", prompt="Explicit?", threshold=0.7)
    res = decode_question_from_logits(noul, torch.tensor([3.0, 0.0]))
    assert res.kind == "noul"
    assert res.prob is not None and res.prob > 0.95
    assert res.verdict is True
    assert res.confidence is not None and res.confidence > 0.7

    # Higher temperature softens extreme confidence cleanly.
    soft = decode_question_from_logits(
        noul,
        torch.tensor([3.0, 0.0]),
        calibration=QuestionCalibration(temperature=3.0),
    )
    assert soft.prob is not None and soft.prob < res.prob

    choice = ChoiceQuestion(
        name="explicit_level",
        prompt="Tier?",
        options={"normal": "a", "suggestive": "b", "softcore": "c", "hardcore": "d"},
    )
    c_res = decode_question_from_logits(choice, torch.tensor([-2.0, -1.0, 0.5, 4.0]))
    assert c_res.winner == "hardcore"
    assert pytest.approx(sum(c_res.probs.values()), abs=1e-5) == 1.0

    score_q = ScoreQuestion(
        name="severity",
        prompt="Rate",
        buckets=[
            ScoreBucket("0", 0.0, "safe"),
            ScoreBucket("1", 0.5, "mid"),
            ScoreBucket("2", 1.0, "max"),
        ],
    )
    s_res = decode_question_from_logits(score_q, torch.tensor([0.0, 0.0, 0.0]))
    assert s_res.score is not None and pytest.approx(s_res.score, abs=1e-5) == 0.5
    assert s_res.std is not None and s_res.std > 0.3
    assert s_res.confidence is not None and pytest.approx(s_res.confidence, abs=1e-5) == 0.0


def test_permutation_averaging_cancels_slot_bias() -> None:
    # Suppose model has an artificial +2.0 bias toward anchor slot 0 ("A"), and true signal is 0.
    fwd = torch.tensor([2.0, 0.0])  # A=yes, B=no
    swp = torch.tensor([2.0, 0.0])  # A=no, B=yes
    merged = average_permuted_logits(fwd, ["yes", "no"], swp, ["no", "yes"], ["yes", "no"])
    assert pytest.approx(float(merged[0] - merged[1]), abs=1e-6) == 0.0

    # Variant logsumexp extraction
    vocab = torch.full((256,), -10.0)
    vocab[ord("A")] = 2.0
    vocab[ord("B")] = 0.0
    extracted = extract_anchor_logits(vocab, [[ord("A")], [ord("B")]])
    assert pytest.approx(float(extracted[0]), abs=1e-5) == 2.0

    q = NoulQuestion(name="is_adult", prompt="Explicit?")
    fmt = build_question_suffix(q, swap_binary_order=True)
    assert fmt.permuted is True
    assert fmt.option_keys == ["no", "yes"]
