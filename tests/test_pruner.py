"""Tests for offline Talker/Token2Wav weight pruning and Thinker-only loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen2_5OmniThinkerForConditionalGeneration

from jkoffjev.model.backends import build_tiny_thinker_config
from jkoffjev.model.pruner import (
    is_dropped_omni_key,
    prune_omni_to_thinker,
    remap_thinker_key,
)
from jkoffjev.model.thinker_loader import verify_thinker_only


def _to_orig_omni_thinker_key(v5_key: str) -> str:
    """Convert a transformers v5 Thinker state_dict key back to original HF Omni key format."""
    if v5_key.startswith("model.audio_tower."):
        return "thinker.audio_tower." + v5_key[len("model.audio_tower.") :]
    if v5_key.startswith("model.visual."):
        return "thinker.visual." + v5_key[len("model.visual.") :]
    if v5_key.startswith("model.language_model."):
        return "thinker.model." + v5_key[len("model.language_model.") :]
    return "thinker." + v5_key


def test_key_classification_and_remapping() -> None:
    assert is_dropped_omni_key("talker.model.layers.0.weight")
    assert is_dropped_omni_key("token2wav.dit.proj.weight")
    assert not is_dropped_omni_key("thinker.model.layers.0.weight")
    assert not is_dropped_omni_key("thinker.visual.blocks.0.attn.qkv.weight")

    assert (
        remap_thinker_key("thinker.visual.blocks.0.weight", "universal")
        == "visual.blocks.0.weight"
    )
    assert (
        remap_thinker_key("thinker.model.layers.0.weight", "universal")
        == "model.layers.0.weight"
    )
    assert (
        remap_thinker_key("thinker.model.layers.0.weight", "v5")
        == "model.language_model.layers.0.weight"
    )
    assert (
        remap_thinker_key("thinker.audio_tower.conv1.weight", "v5")
        == "model.audio_tower.conv1.weight"
    )


def test_prune_and_reload_real_thinker_checkpoint(tmp_path: Path) -> None:
    """Simulate a full Qwen2.5-Omni sharded checkpoint, prune it, and reload via HF Thinker."""
    torch.manual_seed(123)
    cfg = build_tiny_thinker_config()
    orig_model = Qwen2_5OmniThinkerForConditionalGeneration(cfg).eval()
    orig_sd = orig_model.state_dict()

    src_dir = tmp_path / "fake_omni_3b"
    dst_dir = tmp_path / "pruned_thinker"
    src_dir.mkdir()

    # Build composite config.json mirroring official Qwen/Qwen2.5-Omni-3B layout.
    composite_cfg = {
        "architectures": ["Qwen2_5OmniForConditionalGeneration"],
        "model_type": "qwen2_5_omni",
        "enable_audio_output": True,
        "thinker_config": cfg.to_dict(),
        "talker_config": {"hidden_size": 32, "vocab_size": 100},
        "token2wav_config": {"dit_config": {"hidden_size": 32}},
    }
    (src_dir / "config.json").write_text(json.dumps(composite_cfg), encoding="utf-8")
    (src_dir / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 32768}), encoding="utf-8")
    (src_dir / "spk_dict.pt").write_bytes(b"unused speaker embeddings")

    # Split Thinker weights across 2 shards and inject Talker + Token2Wav tensors.
    shard1: dict[str, torch.Tensor] = {}
    shard2: dict[str, torch.Tensor] = {}
    items = list(orig_sd.items())
    mid = len(items) // 2
    for idx, (k, v) in enumerate(items):
        omni_key = _to_orig_omni_thinker_key(k)
        (shard1 if idx < mid else shard2)[omni_key] = v.detach().cpu().contiguous()

    # Inject Talker and Token2Wav tensors that MUST be dropped completely.
    shard1["talker.model.embed_tokens.weight"] = torch.randn(64, 32)
    shard1["talker.codec_head.weight"] = torch.randn(100, 32)
    shard2["token2wav.dit.input_embed.weight"] = torch.randn(32, 32)
    shard2["token2wav.bigvgan.conv_pre.weight"] = torch.randn(16, 16, 3)

    save_file(shard1, str(src_dir / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(src_dir / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}),
        encoding="utf-8",
    )

    report = prune_omni_to_thinker(src_dir, dst_dir, key_format="universal")

    assert report.kept_tensors == len(orig_sd)
    assert report.dropped_tensors == 4
    assert report.dropped_prefix_counts["talker"] == 2
    assert report.dropped_prefix_counts["token2wav"] == 2
    assert (dst_dir / "prune_manifest.json").is_file()
    assert (dst_dir / "tokenizer_config.json").is_file()
    assert not (dst_dir / "spk_dict.pt").exists()

    # Verify zero talker/token2wav keys inside output safetensors.
    for shard_name in report.output_shards:
        with safe_open(str(dst_dir / shard_name), framework="pt", device="cpu") as fh:
            for k in fh.keys():
                assert "talker" not in k
                assert "token2wav" not in k

    # Ultimate proof: reload with real HF Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained!
    reloaded = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(str(dst_dir)).eval()
    stats = verify_thinker_only(reloaded)
    assert not stats.has_talker
    assert not stats.has_token2wav
    assert stats.total_params > 0

    reloaded_sd = reloaded.state_dict()
    assert set(reloaded_sd.keys()) == set(orig_sd.keys())
    for k in orig_sd:
        assert torch.equal(reloaded_sd[k], orig_sd[k]), f"Mismatch on tensor {k}"


def test_verify_thinker_only_rejects_talker_module() -> None:
    class BadOmniModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.thinker = nn.Linear(4, 4)
            self.talker = nn.Linear(4, 4)

    with pytest.raises(RuntimeError, match="Thinker-only invariant"):
        verify_thinker_only(BadOmniModel())


def test_pruner_skips_absent_talker_only_shard(tmp_path: Path) -> None:
    """Pruner must succeed even if a Talker/Token2Wav-only shard (e.g. shard 3) was never downloaded."""
    src = tmp_path / "partial_omni"
    dst = tmp_path / "pruned"
    src.mkdir()

    cfg = build_tiny_thinker_config()
    (src / "config.json").write_text(
        json.dumps({"model_type": "qwen2_5_omni", "thinker_config": cfg.to_dict()}),
        encoding="utf-8",
    )
    save_file({"thinker.lm_head.weight": torch.randn(4, 4)}, str(src / "model-00001-of-00002.safetensors"))
    # Shard 2 is listed in index.json as 100% talker/token2wav and intentionally NOT present on disk.
    (src / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "thinker.lm_head.weight": "model-00001-of-00002.safetensors",
                    "talker.model.weight": "model-00002-of-00002.safetensors",
                    "token2wav.dit.weight": "model-00002-of-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )

    report = prune_omni_to_thinker(src, dst)
    assert report.kept_tensors == 1
    assert report.dropped_tensors == 2
    assert report.dropped_prefix_counts["talker"] == 1
    assert report.dropped_prefix_counts["token2wav"] == 1

