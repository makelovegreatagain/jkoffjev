"""Offline CPU-only weight pruner that strips Talker & Token2Wav from Qwen2.5-Omni."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from safetensors import safe_open
from safetensors.torch import save_file

KeyFormat = Literal["universal", "v5"]

_DROPPED_PREFIXES = ("talker.", "token2wav.")
_AUXILIARY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "generation_config.json",
)


@dataclass
class PruneReport:
    """Audit summary of an offline Omni -> Thinker-only pruning run."""

    src_dir: str
    dst_dir: str
    key_format: KeyFormat
    kept_tensors: int
    dropped_tensors: int
    kept_bytes: int
    dropped_bytes: int
    output_shards: list[str]
    dropped_prefix_counts: dict[str, int]

    @property
    def saved_ratio(self) -> float:
        total = self.kept_bytes + self.dropped_bytes
        return (self.dropped_bytes / total) if total > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kept_gb"] = round(self.kept_bytes / (1024**3), 4)
        d["dropped_gb"] = round(self.dropped_bytes / (1024**3), 4)
        d["saved_ratio"] = round(self.saved_ratio, 4)
        return d


def is_dropped_omni_key(key: str) -> bool:
    """Return True if a checkpoint tensor belongs to Talker or Token2Wav."""
    if key.startswith(_DROPPED_PREFIXES):
        return True
    parts = key.split(".")
    return "talker" in parts or "token2wav" in parts


def remap_thinker_key(key: str, key_format: KeyFormat = "universal") -> str:
    """Normalize a Thinker tensor key for standalone Qwen2_5OmniThinker loading.

    - ``universal`` strips ``thinker.`` (e.g. ``visual.*``, ``audio_tower.*``,
      ``model.layers.*``, ``lm_head.weight``). This format loads cleanly in
      both ``transformers 4.52+`` and ``transformers 5.x`` (via built-in
      ``qwen2_5_omni_thinker`` conversion mapping).
    - ``v5`` additionally nests submodules under ``model.{audio_tower,visual,language_model}``.
    """
    stripped = key[len("thinker.") :] if key.startswith("thinker.") else key
    if key_format == "universal":
        return stripped
    if key_format == "v5":
        if stripped.startswith("audio_tower."):
            return "model." + stripped
        if stripped.startswith("visual."):
            return "model." + stripped
        if re.match(r"^model\.(?!(language_model|visual|audio_tower)\.)", stripped):
            return "model.language_model." + stripped[len("model.") :]
        return stripped
    raise ValueError(f"Unsupported key_format: {key_format!r}")


def extract_thinker_config(raw_config: dict[str, Any]) -> dict[str, Any]:
    """Flatten a composite Qwen2_5OmniConfig JSON into standalone Thinker config."""
    if "thinker_config" in raw_config and isinstance(raw_config["thinker_config"], dict):
        thinker_cfg = dict(raw_config["thinker_config"])
    else:
        thinker_cfg = dict(raw_config)

    thinker_cfg["model_type"] = "qwen2_5_omni_thinker"
    thinker_cfg["architectures"] = ["Qwen2_5OmniThinkerForConditionalGeneration"]
    # Remove any leaked talker/token2wav sub-configs if present.
    thinker_cfg.pop("talker_config", None)
    thinker_cfg.pop("token2wav_config", None)
    thinker_cfg.pop("enable_audio_output", None)
    return thinker_cfg


def _collect_source_shards(src: Path) -> list[tuple[Path, list[str] | None]]:
    """Return list of (shard_path, allowed_keys_or_None) from index or single file."""
    index_path = src / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index_data.get("weight_map", {})
        by_shard: dict[str, list[str]] = {}
        for k, shard_name in weight_map.items():
            by_shard.setdefault(shard_name, []).append(k)
        return [(src / shard_name, keys) for shard_name, keys in sorted(by_shard.items())]

    single = src / "model.safetensors"
    if single.is_file():
        return [(single, None)]

    shards = sorted(src.glob("model-*.safetensors"))
    if shards:
        return [(s, None) for s in shards]

    raise FileNotFoundError(
        f"No safetensors checkpoint found in {src}. Expected model.safetensors or model.safetensors.index.json."
    )


def _tensor_nbytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


def prune_omni_to_thinker(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    key_format: KeyFormat = "universal",
    max_shard_size_gb: float = 4.5,
) -> PruneReport:
    """Stream-copy ONLY Thinker weights from a Qwen2.5-Omni checkpoint, dropping Talker & Token2Wav."""
    src = Path(src_dir).expanduser().resolve()
    dst = Path(dst_dir).expanduser().resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Source model directory does not exist: {src}")
    dst.mkdir(parents=True, exist_ok=True)

    # 1. Extract and write standalone thinker config.json
    src_cfg_path = src / "config.json"
    if not src_cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {src}")
    raw_cfg = json.loads(src_cfg_path.read_text(encoding="utf-8"))
    thinker_cfg = extract_thinker_config(raw_cfg)
    (dst / "config.json").write_text(
        json.dumps(thinker_cfg, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 2. Copy processor & tokenizer auxiliary files (explicitly excluding spk_dict.pt)
    for fname in _AUXILIARY_FILES:
        src_file = src / fname
        if src_file.is_file():
            shutil.copy2(src_file, dst / fname)

    # 3. Stream-filter safetensors shards, dropping talker.* and token2wav.*
    max_shard_bytes = max(int(max_shard_size_gb * (1024**3)), 1024 * 1024)
    source_shards = _collect_source_shards(src)

    kept_tensors = 0
    dropped_tensors = 0
    kept_bytes = 0
    dropped_bytes = 0
    dropped_prefix_counts: dict[str, int] = {"talker": 0, "token2wav": 0, "other": 0}

    pending_tensors: dict[str, torch.Tensor] = {}
    pending_bytes = 0
    temp_shards: list[tuple[Path, list[str]]] = []

    def flush_shard() -> None:
        nonlocal pending_tensors, pending_bytes
        if not pending_tensors:
            return
        idx = len(temp_shards) + 1
        tmp_path = dst / f".tmp-shard-{idx:05d}.safetensors"
        save_file(pending_tensors, str(tmp_path), metadata={"format": "pt"})
        temp_shards.append((tmp_path, list(pending_tensors.keys())))
        pending_tensors = {}
        pending_bytes = 0

    for shard_path, listed_keys in source_shards:
        # If the index tells us every tensor in this shard belongs to Talker/Token2Wav
        # (e.g., model-00003-of-00003.safetensors in Qwen2.5-Omni-3B), skip opening it
        # when absent on disk so users don't even need to download Talker-only shards.
        if listed_keys is not None and all(is_dropped_omni_key(k) for k in listed_keys):
            if not shard_path.is_file():
                for orig_key in listed_keys:
                    dropped_tensors += 1
                    if orig_key.startswith("talker.") or ".talker." in orig_key:
                        dropped_prefix_counts["talker"] += 1
                    elif orig_key.startswith("token2wav.") or ".token2wav." in orig_key:
                        dropped_prefix_counts["token2wav"] += 1
                    else:
                        dropped_prefix_counts["other"] += 1
                continue

        with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
            keys = listed_keys if listed_keys is not None else list(fh.keys())
            for orig_key in keys:
                if is_dropped_omni_key(orig_key):
                    # Inspect slice metadata cheaply to compute dropped bytes accurately
                    tensor_slice = fh.get_slice(orig_key)
                    t = fh.get_tensor(orig_key)
                    dropped_bytes += _tensor_nbytes(t)
                    del t, tensor_slice
                    dropped_tensors += 1
                    if orig_key.startswith("talker.") or ".talker." in orig_key:
                        dropped_prefix_counts["talker"] += 1
                    elif orig_key.startswith("token2wav.") or ".token2wav." in orig_key:
                        dropped_prefix_counts["token2wav"] += 1
                    else:
                        dropped_prefix_counts["other"] += 1
                    continue

                tensor = fh.get_tensor(orig_key)
                nbytes = _tensor_nbytes(tensor)
                new_key = remap_thinker_key(orig_key, key_format=key_format)

                if pending_tensors and (pending_bytes + nbytes) > max_shard_bytes:
                    flush_shard()

                pending_tensors[new_key] = tensor
                pending_bytes += nbytes
                kept_bytes += nbytes
                kept_tensors += 1

    flush_shard()

    if kept_tensors == 0:
        raise RuntimeError(f"No Thinker tensors were found in {src}!")

    # 4. Finalize output shard filenames and index.json (if multi-shard)
    output_shards: list[str] = []
    if len(temp_shards) == 1:
        tmp_path, _ = temp_shards[0]
        final_path = dst / "model.safetensors"
        tmp_path.replace(final_path)
        output_shards.append(final_path.name)
    else:
        total = len(temp_shards)
        weight_map: dict[str, str] = {}
        for idx, (tmp_path, shard_keys) in enumerate(temp_shards, start=1):
            final_name = f"model-{idx:05d}-of-{total:05d}.safetensors"
            tmp_path.replace(dst / final_name)
            output_shards.append(final_name)
            for k in shard_keys:
                weight_map[k] = final_name
        index_payload = {
            "metadata": {"total_size": kept_bytes},
            "weight_map": weight_map,
        }
        (dst / "model.safetensors.index.json").write_text(
            json.dumps(index_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    report = PruneReport(
        src_dir=str(src),
        dst_dir=str(dst),
        key_format=key_format,
        kept_tensors=kept_tensors,
        dropped_tensors=dropped_tensors,
        kept_bytes=kept_bytes,
        dropped_bytes=dropped_bytes,
        output_shards=output_shards,
        dropped_prefix_counts=dropped_prefix_counts,
    )
    (dst / "prune_manifest.json").write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report
