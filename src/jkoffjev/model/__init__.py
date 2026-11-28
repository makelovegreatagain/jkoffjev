"""Thinker-only loading, offline Talker pruning, and multimodal model backends."""

from jkoffjev.model.backends import (
    BranchOutput,
    MockOmniBackend,
    ModelBackend,
    PrefixState,
    QwenOmniThinkerBackend,
    TinyThinkerBackend,
    create_backend,
    embed_with_special_tokens,
    trim_audio_padding,
    truncate_kv_cache,
)
from jkoffjev.model.pruner import PruneReport, prune_omni_to_thinker
from jkoffjev.model.thinker_loader import (
    CheckpointLayout,
    JevTrainerArtifacts,
    ThinkerBundle,
    ThinkerStats,
    load_jevtrainer_artifacts,
    load_thinker_only,
    resolve_checkpoint_layout,
    verify_thinker_only,
)

__all__ = [
    "BranchOutput",
    "CheckpointLayout",
    "JevTrainerArtifacts",
    "MockOmniBackend",
    "ModelBackend",
    "PrefixState",
    "PruneReport",
    "QwenOmniThinkerBackend",
    "ThinkerBundle",
    "ThinkerStats",
    "TinyThinkerBackend",
    "create_backend",
    "embed_with_special_tokens",
    "load_jevtrainer_artifacts",
    "load_thinker_only",
    "prune_omni_to_thinker",
    "resolve_checkpoint_layout",
    "trim_audio_padding",
    "truncate_kv_cache",
    "verify_thinker_only",
]
