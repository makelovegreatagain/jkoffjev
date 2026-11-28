"""Tests for native jevtrainer-omni3b checkpoint loading and 1-forward-pass MarkerReadout."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import Qwen2_5OmniThinkerForConditionalGeneration

from jkoffjev.cli import main as cli_main
from jkoffjev.jev.engine import JevEngine
from jkoffjev.jev.prompts import (
    DECISION_MARKER_TOKEN,
    build_marker_schema_text,
)
from jkoffjev.jev.schema import default_adult_schema
from jkoffjev.media.sampler import ClipSample, ClipWindow
from jkoffjev.model.backends import (
    TinyThinkerBackend,
    build_tiny_thinker_config,
    embed_with_special_tokens,
)
from jkoffjev.model.thinker_loader import (
    load_jevtrainer_artifacts,
    resolve_checkpoint_layout,
    verify_thinker_only,
)


def _sample_clip(*, with_audio: bool = True) -> ClipSample:
    frame = Image.fromarray(np.full((56, 56, 3), 200, dtype=np.uint8))
    audio = np.sin(np.linspace(0, 15, 1600, dtype=np.float32)) * 0.5 if with_audio else None
    return ClipSample(
        window=ClipWindow(clip_index=0, start_sec=0.0, end_sec=4.0),
        frames=[frame],
        audio=audio,
        audio_sample_rate=16000,
        is_image=False,
        fps=1.0,
    )


def test_jevtrainer_subdir_layout_and_artifacts_loading(tmp_path: Path) -> None:
    """Verify model/ + tokenizer/ + readout.safetensors + readout.json + calibration.json layout."""
    root = tmp_path / "jevtrainer-omni3b"
    model_dir = root / "model"
    tok_dir = root / "tokenizer"
    model_dir.mkdir(parents=True)
    tok_dir.mkdir(parents=True)

    cfg = build_tiny_thinker_config()
    thinker = Qwen2_5OmniThinkerForConditionalGeneration(cfg).eval()
    thinker.save_pretrained(str(model_dir))
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps({"extra_special_tokens": [DECISION_MARKER_TOKEN]}),
        encoding="utf-8",
    )

    special_w = torch.randn(1, 64, dtype=torch.float32)
    save_file({"special.weight": special_w}, str(root / "readout.safetensors"))
    (root / "readout.json").write_text(
        json.dumps(
            {
                "model": "Qwen/Qwen2.5-Omni-3B",
                "readout": "marker",
                "readout_options": {"use_audio_in_video": True, "video_fps": 1.0},
            }
        ),
        encoding="utf-8",
    )
    (root / "calibration.json").write_text(
        json.dumps({"temperature": {"default": 1.04427}, "fit_on": "holdout", "n": 1610}),
        encoding="utf-8",
    )

    layout = resolve_checkpoint_layout(str(root))
    assert layout.is_jevtrainer is True
    assert layout.model_path == str(model_dir.resolve())
    assert layout.tokenizer_path == str(tok_dir.resolve())

    artifacts = load_jevtrainer_artifacts(layout.root_dir)
    assert artifacts is not None
    assert artifacts.readout_type == "marker"
    assert artifacts.use_audio_in_video is True
    assert pytest.approx(artifacts.default_temperature or 0.0, abs=1e-5) == 1.04427
    assert artifacts.special_weight is not None
    assert torch.equal(artifacts.special_weight, special_w)

    # Confirm HF Thinker loads cleanly from layout.model_path with zero Talker weights.
    reloaded = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(layout.model_path).eval()
    stats = verify_thinker_only(reloaded)
    assert not stats.has_talker and not stats.has_token2wav


def test_embed_with_out_of_vocab_decision_token() -> None:
    """Verify <decision> at id=vocab_size (256) never overflows embed_tokens and injects special.weight."""
    backend = TinyThinkerBackend(seed=9, enable_marker_readout=True)
    special_w = torch.full((1, backend.hidden_size), 3.25, dtype=torch.float32)
    input_ids = torch.tensor([[65, 66, 256, 67, 256]], dtype=torch.long)

    embeds = embed_with_special_tokens(backend.model, input_ids, 256, special_w)
    assert embeds.shape == (1, 5, backend.hidden_size)
    assert torch.allclose(embeds[0, 2], special_w[0])
    assert torch.allclose(embeds[0, 4], special_w[0])
    # Regular token embeddings remain untouched.
    ref_emb = backend.model.get_input_embeddings()(torch.tensor([[65, 66, 67]]))
    assert torch.allclose(embeds[0, 0], ref_emb[0, 0])
    assert torch.allclose(embeds[0, 3], ref_emb[0, 2])


def test_marker_readout_runs_single_forward_for_all_6_questions() -> None:
    """Verify MarkerReadout evaluates all 6 Jev questions in 1 backbone call & 1 (6, D) lm_head call."""
    schema = default_adult_schema()
    user_text, skeleton = build_marker_schema_text(schema.question_list())
    assert skeleton.count(DECISION_MARKER_TOKEN) == 6
    assert "## Decision schema" in user_text
    assert "### is_adult (noul)" in user_text

    backend = TinyThinkerBackend(seed=13, enable_marker_readout=True, default_temperature=1.044)
    engine = JevEngine(backend=backend, schema=schema, readout_mode="auto")
    assert engine.active_readout == "marker"
    assert engine.interleave_av is True

    backbone_calls: list[int] = []
    lm_head_shapes: list[tuple[int, ...]] = []
    h1 = backend.model.model.register_forward_hook(lambda _m, _i, _o: backbone_calls.append(1))
    h2 = backend.model.lm_head.register_forward_hook(
        lambda _m, inp, _o: lm_head_shapes.append(tuple(inp[0].shape))
    )
    try:
        ev = engine.evaluate_clip(_sample_clip(with_audio=True))
    finally:
        h1.remove()
        h2.remove()

    assert len(backbone_calls) == 1, f"Expected 1 single forward pass, got {len(backbone_calls)}"
    assert lm_head_shapes == [(6, backend.hidden_size)]
    assert ev.results["is_adult"].status == "ok"
    assert ev.results["explicit_level"].status == "ok"
    assert ev.results["severity"].status == "ok"
    assert ev.results["audio_explicit"].status == "ok"


def test_marker_readout_with_strict_modality_isolation_and_silent_clip() -> None:
    """Verify MarkerReadout still respects --strict-modality-isolation and skips audio on silent clips."""
    schema = default_adult_schema()
    backend = TinyThinkerBackend(seed=21, enable_marker_readout=True)

    # 1. With audio + strict isolation -> 3 forward passes (shared=3q, visual=2q, audio=1q).
    eng_iso = JevEngine(backend, schema, readout_mode="marker", strict_modality_isolation=True)
    lm_shapes: list[tuple[int, ...]] = []
    hook = backend.model.lm_head.register_forward_hook(
        lambda _m, inp, _o: lm_shapes.append(tuple(inp[0].shape))
    )
    try:
        ev = eng_iso.evaluate_clip(_sample_clip(with_audio=True))
    finally:
        hook.remove()

    assert sorted(s[0] for s in lm_shapes) == [1, 2, 3]
    assert ev.results["is_adult"].modality_mode == "shared"
    assert ev.results["visual_explicit"].modality_mode == "visual"
    assert ev.results["audio_explicit"].modality_mode == "audio"

    # 2. Silent clip -> audio_explicit skipped cleanly.
    ev_silent = eng_iso.evaluate_clip(_sample_clip(with_audio=False))
    assert ev_silent.results["audio_explicit"].status == "not_applicable"


def test_cli_scan_with_marker_readout_on_image(tmp_path: Path) -> None:
    """Smoke-test CLI --readout marker on both tiny_thinker and mock backends."""
    img = tmp_path / "test.png"
    Image.fromarray(np.full((56, 56, 3), [220, 20, 20], dtype=np.uint8)).save(img)

    out_tiny = tmp_path / "marker_tiny.json"
    rc1 = cli_main(
        [
            "scan",
            str(img),
            "--backend",
            "tiny_thinker",
            "--readout",
            "marker",
            "--output-json",
            str(out_tiny),
            "--quiet",
        ]
    )
    assert rc1 == 0
    rep1 = json.loads(out_tiny.read_text(encoding="utf-8"))
    assert rep1["metadata"]["readout_mode"] == "marker"
    assert rep1["files"][0]["status"] == "ok"

    out_mock = tmp_path / "marker_mock.json"
    rc2 = cli_main(
        [
            "scan",
            str(img),
            "--backend",
            "mock",
            "--readout",
            "marker",
            "--output-json",
            str(out_mock),
            "--quiet",
        ]
    )
    assert rc2 == 0
    rep2 = json.loads(out_mock.read_text(encoding="utf-8"))
    assert rep2["metadata"]["readout_mode"] == "marker"
    assert rep2["files"][0]["aggregation"]["verdict"] == "adult"
