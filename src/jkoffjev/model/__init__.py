"""Thinker-only loading, offline Talker pruning, and multimodal model backends."""

from jkoffjev.model.backends import (
    BranchOutput,
    MockOmniBackend,
    ModelBackend,
    PrefixState,
    QwenOmniThinkerBackend,
    TinyThinkerBackend,
    create_backend,
    trim_audio_padding,
    truncate_kv_cache,
)
from jkoffjev.model.pruner import PruneReport, prune_omni_to_thinker
from jkoffjev.model.thinker_loader import (
    ThinkerBundle,
    ThinkerStats,
    load_thinker_only,
    verify_thinker_only,
)

__all__ = [
    "BranchOutput",
    "MockOmniBackend",
    "ModelBackend",
    "PrefixState",
    "PruneReport",
    "QwenOmniThinkerBackend",
    "ThinkerBundle",
    "ThinkerStats",
    "TinyThinkerBackend",
    "create_backend",
    "load_thinker_only",
    "prune_omni_to_thinker",
    "trim_audio_padding",
    "truncate_kv_cache",
    "verify_thinker_only",
]
