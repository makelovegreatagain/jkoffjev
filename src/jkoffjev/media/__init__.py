"""Media probing, multimodal clip sampling, and clip-to-video aggregation."""

from jkoffjev.media.aggregator import (
    ClipEvaluation,
    PolicyReplayMetrics,
    VideoAggregation,
    aggregate_video_results,
    replay_policy_on_report,
    should_early_exit,
)
from jkoffjev.media.prober import MediaInfo, MediaProbeError, discover_media_files, probe_media
from jkoffjev.media.sampler import (
    ClipSample,
    ClipWindow,
    extract_clip,
    plan_clip_windows,
    plan_fine_windows,
)

__all__ = [
    "ClipEvaluation",
    "ClipSample",
    "ClipWindow",
    "MediaInfo",
    "MediaProbeError",
    "PolicyReplayMetrics",
    "VideoAggregation",
    "aggregate_video_results",
    "discover_media_files",
    "extract_clip",
    "plan_clip_windows",
    "plan_fine_windows",
    "probe_media",
    "replay_policy_on_report",
    "should_early_exit",
]
