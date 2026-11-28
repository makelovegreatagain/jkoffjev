"""Tests verifying real Qwen2_5OmniThinker KV-cache branching, modality isolation, and DecisionHead."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from jkoffjev.jev.engine import JevEngine
from jkoffjev.jev.prompts import build_question_suffix, resolve_anchor_token_ids
from jkoffjev.jev.readout import extract_anchor_logits
from jkoffjev.jev.schema import default_adult_schema
from jkoffjev.media.sampler import ClipSample, ClipWindow
from jkoffjev.model.backends import (
    ModalityMode,
    PrefixState,
    TinyThinkerBackend,
    trim_audio_padding,
)
from jkoffjev.training.head_trainer import HeadTrainConfig, train_slot_head


def _make_sample_clip(*, with_audio: bool = True) -> ClipSample:
    frame = Image.fromarray(np.full((56, 56, 3), 180, dtype=np.uint8))
    audio = np.sin(np.linspace(0, 20, 1600, dtype=np.float32)) * 0.4 if with_audio else None
    return ClipSample(
        window=ClipWindow(clip_index=0, start_sec=0.0, end_sec=4.0),
        frames=[frame],
        audio=audio,
        audio_sample_rate=16000,
        is_image=False,
        fps=1.0,
    )


def test_real_thinker_kv_cache_matches_uncached_forward() -> None:
    """Verify 1 Prefill + 6 cropped KV-cache branches match uncached full forwards to <1e-5."""
    backend = TinyThinkerBackend(seed=7)
    schema = default_adult_schema()
    engine = JevEngine(backend=backend, schema=schema, strict_modality_isolation=False)
    clip = _make_sample_clip(with_audio=True)

    # Run cached JevEngine evaluation (1 prefill + 6 branches).
    ev = engine.evaluate_clip(clip)

    # Reconstruct exact prefix tokens and run full uncached forwards for every question.
    prefix_state = backend.prefill(schema.system_prompt, clip, modality_mode="shared")
    prefix_ids: torch.Tensor = prefix_state.metadata["prefix_ids"]
    backend.release_prefix(prefix_state)

    for q in schema.question_list():
        fmt = build_question_suffix(q)
        suffix_ids = torch.tensor(
            [backend.tokenizer.encode(fmt.suffix_text)],
            dtype=torch.long,
        )
        full_ids = torch.cat([prefix_ids, suffix_ids], dim=1)
        with torch.no_grad():
            full_out = backend.model(
                input_ids=full_ids,
                attention_mask=torch.ones_like(full_ids),
                use_cache=False,
            )
        anchor_groups = resolve_anchor_token_ids(backend.tokenizer, q.anchors)
        expected = extract_anchor_logits(full_out.logits[0, -1, :], anchor_groups)
        actual = torch.tensor(
            [ev.results[q.name].raw_logits[k] for k in q.option_keys],
            dtype=torch.float32,
        )
        max_diff = float((expected - actual).abs().max().item())
        assert max_diff < 1e-5, f"KV-cache mismatch on {q.name}: max_diff={max_diff}"


def test_prefill_call_count_and_strict_modality_isolation() -> None:
    """Verify shared mode prefills 1x while strict isolation prefills shared/visual/audio separately."""
    schema = default_adult_schema()

    class SpyTinyBackend(TinyThinkerBackend):
        def __init__(self) -> None:
            super().__init__(seed=11)
            self.prefill_modes: list[ModalityMode] = []

        def prefill(
            self,
            system_prompt: str,
            clip: ClipSample,
            modality_mode: ModalityMode = "shared",
        ) -> PrefixState:
            self.prefill_modes.append(modality_mode)
            return super().prefill(system_prompt, clip, modality_mode=modality_mode)

    # 1. Shared mode with audio -> 1 prefill
    spy_shared = SpyTinyBackend()
    eng_shared = JevEngine(spy_shared, schema, strict_modality_isolation=False)
    ev_shared = eng_shared.evaluate_clip(_make_sample_clip(with_audio=True))
    assert spy_shared.prefill_modes == ["shared"]
    assert ev_shared.results["audio_explicit"].status == "ok"
    assert ev_shared.results["audio_explicit"].modality_mode == "shared"

    # 2. Strict modality isolation with audio -> 3 prefills (shared, visual, audio)
    spy_iso = SpyTinyBackend()
    eng_iso = JevEngine(spy_iso, schema, strict_modality_isolation=True)
    ev_iso = eng_iso.evaluate_clip(_make_sample_clip(with_audio=True))
    assert set(spy_iso.prefill_modes) == {"shared", "visual", "audio"}
    assert len(spy_iso.prefill_modes) == 3
    assert ev_iso.results["is_adult"].modality_mode == "shared"
    assert ev_iso.results["visual_explicit"].modality_mode == "visual"
    assert ev_iso.results["audio_explicit"].modality_mode == "audio"

    # 3. Strict modality isolation WITHOUT audio -> audio_explicit skipped, only 2 prefills
    spy_silent = SpyTinyBackend()
    eng_silent = JevEngine(spy_silent, schema, strict_modality_isolation=True)
    ev_silent = eng_silent.evaluate_clip(_make_sample_clip(with_audio=False))
    assert set(spy_silent.prefill_modes) == {"shared", "visual"}
    assert ev_silent.results["audio_explicit"].status == "not_applicable"


def test_tiny_thinker_with_trained_decision_head_e2e(tmp_path: Path) -> None:
    """Extract Thinker features, train JevSlotHead, reload head into backend, and run JevEngine."""
    schema = default_adult_schema()
    base_backend = TinyThinkerBackend(seed=5)
    base_engine = JevEngine(base_backend, schema)

    clip = _make_sample_clip(with_audio=True)
    feat_info = base_engine.extract_clip_feature(clip, question_name="is_adult")
    d = base_backend.hidden_size
    assert feat_info["feature"].shape == (d,)

    # Train a head on synthetic features matching TinyThinker's hidden dimension.
    torch.manual_seed(0)
    feats = torch.cat([torch.randn(16, d) + 1.5, torch.randn(16, d) - 1.5], dim=0)
    labels = torch.cat([torch.zeros(16, dtype=torch.long), torch.ones(16, dtype=torch.long)], dim=0)
    counts = torch.full((32,), 2, dtype=torch.long)

    head_dir = tmp_path / "head_ckpt"
    summary = train_slot_head(
        feats,
        labels,
        counts,
        head_dir,
        config=HeadTrainConfig(epochs=30, max_slots=16),
    )
    assert summary.val_accuracy >= 0.8

    head_backend = TinyThinkerBackend(seed=5, head_path=str(head_dir))
    head_engine = JevEngine(head_backend, schema)
    ev = head_engine.evaluate_clip(clip)
    assert ev.results["is_adult"].status == "ok"
    assert ev.results["explicit_level"].status == "ok"
    assert ev.results["severity"].status == "ok"
    assert 0.0 <= float(ev.results["is_adult"].prob or 0.0) <= 1.0


def test_zero_lm_head_on_prefill_and_1_token_branch_projection(tmp_path: Path) -> None:
    """Verify Prefill never calls lm_head, zero-shot projects only 1 token, and DecisionHead skips lm_head."""
    schema = default_adult_schema()
    clip = _make_sample_clip(with_audio=True)

    # 1. Zero-shot readout: 0 lm_head calls during Prefill, 1-token lm_head per branch.
    backend = TinyThinkerBackend(seed=19)
    lm_head_shapes: list[tuple[int, ...]] = []
    hook = backend.model.lm_head.register_forward_hook(
        lambda _m, inp, _out: lm_head_shapes.append(tuple(inp[0].shape))
    )
    try:
        prefix = backend.prefill(schema.system_prompt, clip, modality_mode="shared")
        assert lm_head_shapes == [], "Prefill must not invoke lm_head!"
        backend.release_prefix(prefix)

        engine = JevEngine(backend, schema)
        engine.evaluate_clip(clip)
        assert len(lm_head_shapes) == len(schema.questions)
        assert all(shape == (1, 1, backend.hidden_size) for shape in lm_head_shapes)
    finally:
        hook.remove()

    # 2. Decision Head readout: lm_head is never invoked at all.
    d = backend.hidden_size
    torch.manual_seed(1)
    feats = torch.cat([torch.randn(10, d) + 2.0, torch.randn(10, d) - 2.0], dim=0)
    labels = torch.cat([torch.zeros(10, dtype=torch.long), torch.ones(10, dtype=torch.long)])
    counts = torch.full((20,), 2, dtype=torch.long)
    train_slot_head(feats, labels, counts, tmp_path / "h", config=HeadTrainConfig(epochs=10, max_slots=16))

    head_backend = TinyThinkerBackend(seed=19, head_path=str(tmp_path / "h"))
    head_lm_calls: list[int] = []
    hook2 = head_backend.model.lm_head.register_forward_hook(
        lambda _m, _inp, _out: head_lm_calls.append(1)
    )
    try:
        JevEngine(head_backend, schema).evaluate_clip(clip)
        assert head_lm_calls == [], "DecisionHead mode must skip lm_head completely!"
    finally:
        hook2.remove()


def test_trim_audio_padding_is_bit_exact() -> None:
    """Verify trimming trailing 300s Whisper silence padding yields identical audio features."""
    backend = TinyThinkerBackend(seed=3)
    torch.manual_seed(3)
    padded_feats = torch.zeros(1, 16, 128)
    padded_feats[:, :, :30] = torch.randn(1, 16, 30)
    padded_mask = torch.zeros(1, 128, dtype=torch.long)
    padded_mask[:, :30] = 1

    trimmed = trim_audio_padding(
        {"input_features": padded_feats.clone(), "feature_attention_mask": padded_mask.clone()}
    )
    assert trimmed["input_features"].shape == (1, 16, 30)
    assert trimmed["feature_attention_mask"].shape == (1, 30)

    with torch.inference_mode():
        ref = backend.model.get_audio_features(
            padded_feats, feature_attention_mask=padded_mask, return_dict=True
        ).last_hidden_state
        opt = backend.model.get_audio_features(
            trimmed["input_features"],
            feature_attention_mask=trimmed["feature_attention_mask"],
            return_dict=True,
        ).last_hidden_state
    assert torch.equal(ref, opt)

