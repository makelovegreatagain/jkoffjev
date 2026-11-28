"""ModelBackend protocol and implementations (Qwen2.5-Omni Thinker, TinyThinker, Mock)."""

from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np
import torch

from jkoffjev.config import ModelLoadConfig
from jkoffjev.jev.decision_head import (
    DecisionHeadConfig,
    JevSlotHead,
    MultiTaskDecisionHead,
    load_decision_head,
)
from jkoffjev.jev.prompts import (
    DECISION_MARKER_TOKEN,
    MARKER_SYSTEM_PROMPT,
    TokenizerLike,
    build_marker_schema_text,
)
from jkoffjev.jev.schema import QuestionSpec
from jkoffjev.media.sampler import ClipSample
from jkoffjev.model.thinker_loader import (
    JevTrainerArtifacts,
    load_thinker_only,
    verify_thinker_only,
)

ModalityMode = Literal["shared", "visual", "audio"]


@dataclass
class PrefixState:
    """Reusable Prefill state (KV Cache + TMRoPE deltas) for a single clip modality."""

    prefix_len: int
    modality_mode: ModalityMode
    kv_cache: Any = None
    rope_deltas: torch.Tensor | None = None
    attention_mask: torch.Tensor | None = None
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BranchOutput:
    """Single-forward branch output carrying final-position logits and optional hidden state."""

    vocab_logits: torch.Tensor | None = None  # shape: (vocab_size,)
    last_hidden_state: torch.Tensor | None = None  # shape: (hidden_size,)


class ModelBackend(Protocol):
    """Unified interface consumed by JevEngine (never exposes autoregressive generate)."""

    @property
    def tokenizer(self) -> TokenizerLike: ...

    @property
    def hidden_size(self) -> int: ...

    @property
    def decision_head(self) -> JevSlotHead | MultiTaskDecisionHead | None: ...

    @property
    def decision_head_config(self) -> DecisionHeadConfig | None: ...

    @property
    def supports_marker_readout(self) -> bool: ...

    @property
    def default_temperature(self) -> float | None: ...

    @property
    def default_interleave_av(self) -> bool: ...

    def prefill(
        self,
        system_prompt: str,
        clip: ClipSample,
        modality_mode: ModalityMode = "shared",
    ) -> PrefixState: ...

    def evaluate_branch(
        self,
        prefix: PrefixState,
        suffix_text: str,
        *,
        need_hidden: bool = False,
        need_logits: bool = True,
    ) -> BranchOutput: ...

    def evaluate_marker_group(
        self,
        clip: ClipSample,
        questions: list[QuestionSpec],
        *,
        modality_mode: ModalityMode = "shared",
        interleave_av: bool = False,
    ) -> list[torch.Tensor]: ...

    def release_prefix(self, prefix: PrefixState) -> None: ...


# ---------------------------------------------------------------------------
# Version-safe KV-Cache, TMRoPE & Thinker optimization helpers (transformers 4.52+ & 5.x)
# ---------------------------------------------------------------------------


def _cache_kwarg_name(module: torch.nn.Module) -> str:
    params = inspect.signature(module.forward).parameters
    return "cache" if "cache" in params else "past_key_values"


def _resolve_thinker_components(
    model: torch.nn.Module,
) -> tuple[torch.nn.Module | None, torch.nn.Module | None, bool]:
    """Locate (backbone, lm_head, backbone_handles_multimodal) on raw or PEFT-wrapped Thinker.

    Calling the backbone directly during Prefill avoids computing an unused
    ``[1, seq_len, vocab_size]`` logit tensor (~1 GB VRAM on long clips), and
    calling ``lm_head`` only on ``last_hidden[:, -1:, :]`` during branch
    evaluation avoids both full-sequence vocab projection and storing all layers
    via ``output_hidden_states=True``.
    """
    base = model
    if hasattr(base, "get_base_model"):
        try:
            base = base.get_base_model()
        except Exception:
            pass
    backbone = getattr(base, "model", None)
    lm_head = getattr(base, "lm_head", None)
    if backbone is None:
        return None, lm_head, False
    backbone_params = inspect.signature(backbone.forward).parameters
    handles_mm = "pixel_values_videos" in backbone_params
    return backbone, lm_head, handles_mm


def trim_audio_padding(batch: dict[str, Any]) -> dict[str, Any]:
    """Trim trailing 300s Whisper silence padding using ``feature_attention_mask``.

    ``Qwen2_5OmniProcessor`` pads even short 6s clips to 300s (30,000 mel frames).
    Trimming to the active mask length produces bit-identical audio encoder
    outputs while eliminating wasted GPU transfer and Audio Tower compute.
    """
    feats = batch.get("input_features")
    mask = batch.get("feature_attention_mask")
    if isinstance(feats, torch.Tensor) and isinstance(mask, torch.Tensor):
        valid_len = int(mask.sum(dim=-1).max().item())
        if 0 < valid_len < feats.shape[-1]:
            batch["input_features"] = feats[..., :valid_len].contiguous()
            batch["feature_attention_mask"] = mask[..., :valid_len].contiguous()
    return batch


def embed_with_special_tokens(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    special_token_id: int | None,
    special_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Embed ``input_ids`` while injecting out-of-vocab readout special token embeddings.

    ``jevtrainer`` checkpoints add ``<decision>`` only to the tokenizer without
    resizing ``embed_tokens``; its embedding lives in ``readout.safetensors``
    (``special.weight``). Masking special IDs to 0 before lookup prevents
    out-of-range indexing, then scatters the trained vector in place.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    emb = base.get_input_embeddings()
    if special_token_id is None or special_weight is None:
        return emb(input_ids)

    is_sp = input_ids >= special_token_id
    safe_ids = input_ids.masked_fill(is_sp, 0)
    x = emb(safe_ids)
    if is_sp.any():
        sp_table = special_weight.to(device=x.device, dtype=x.dtype)
        offsets = (input_ids[is_sp] - special_token_id).clamp(min=0, max=sp_table.shape[0] - 1)
        x = x.clone()
        x[is_sp] = sp_table.index_select(0, offsets)
    return x


def _find_decision_token_id(tokenizer: Any, token: str = DECISION_MARKER_TOKEN) -> int | None:
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        tid = tokenizer.convert_tokens_to_ids(token)
        unk = getattr(tokenizer, "unk_token_id", None)
        if isinstance(tid, int) and tid >= 0 and tid != unk:
            return tid
    ids = tokenizer.encode(token, add_special_tokens=False)
    if len(ids) == 1:
        return int(ids[0])
    return None


def _extract_output_cache(outputs: Any) -> Any:
    cache = getattr(outputs, "cache", None)
    if cache is not None:
        return cache
    return getattr(outputs, "past_key_values", None)


def _extract_rope_deltas(model: torch.nn.Module) -> torch.Tensor | None:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = getattr(base, "model", None)
    if inner is not None and getattr(inner, "rope_deltas", None) is not None:
        return inner.rope_deltas.detach().clone()
    if getattr(base, "rope_deltas", None) is not None:
        return base.rope_deltas.detach().clone()
    return None


def truncate_kv_cache(cache: Any, target_length: int) -> None:
    """Truncate a DynamicCache in-place back to ``target_length`` across transformers 4.x & 5.x.

    Both transformers 4.x and 5.x interpret a negative argument ``-tokens_to_remove``
    to ``DynamicCache.crop(...)`` as removing ``tokens_to_remove`` trailing tokens.
    """
    if cache is None:
        return
    current_len = int(cache.get_seq_length())
    tokens_to_remove = current_len - int(target_length)
    if tokens_to_remove <= 0:
        return

    cache.crop(-tokens_to_remove)
    after_len = int(cache.get_seq_length())
    if after_len != target_length:
        # Defensive fallback for custom/legacy cache implementations expecting positive max_length.
        cache.crop(target_length)
        after_len = int(cache.get_seq_length())
    if after_len != target_length:
        raise RuntimeError(
            f"Failed to restore KV cache to prefix_len={target_length} (got {after_len})."
        )


def _build_branch_3d_position_ids(
    prefix_len: int,
    suffix_len: int,
    rope_deltas: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
    """Build exact 3D TMRoPE position_ids of shape ``(3, 1, suffix_len)`` for a branch."""
    pos = torch.arange(prefix_len, prefix_len + suffix_len, dtype=torch.long, device=device)
    pos_3d = pos.view(1, 1, -1).expand(3, 1, -1).clone()
    if rope_deltas is not None:
        pos_3d = pos_3d + rope_deltas.to(device=device, dtype=torch.long)
    return pos_3d


# ---------------------------------------------------------------------------
# 1. Production Backend: Real Qwen2.5-Omni-3B Thinker-Only
# ---------------------------------------------------------------------------


class QwenOmniThinkerBackend:
    """Production Thinker-only backend using Qwen2_5OmniThinkerForConditionalGeneration.

    Performs ONE multimodal Prefill per clip/modality, then evaluates every Jev
    question via single-forward KV-cache branching with zero autoregressive decoding.
    """

    def __init__(self, config: ModelLoadConfig) -> None:
        self.config = config
        bundle = load_thinker_only(config)
        self.model = bundle.model
        self.processor = bundle.processor
        self.stats = bundle.stats
        self._decision_head = bundle.decision_head
        self._decision_head_config = bundle.decision_head_config
        self._jevtrainer: JevTrainerArtifacts | None = bundle.jevtrainer
        self._decision_token_id = _find_decision_token_id(
            self.processor.tokenizer,
            self._jevtrainer.decision_token if self._jevtrainer else DECISION_MARKER_TOKEN,
        )
        self._backbone, self._lm_head, self._backbone_handles_mm = _resolve_thinker_components(
            self.model
        )
        self._cache_kwarg = _cache_kwarg_name(self._backbone or self.model)
        self._model_cache_kwarg = _cache_kwarg_name(self.model)
        self._supports_logits_to_keep = (
            "logits_to_keep" in inspect.signature(self.model.forward).parameters
        )
        self._processor_supports_audio_indices = (
            "audio_from_video_indices" in inspect.signature(self.processor.__call__).parameters
        )
        first_param = next(self.model.parameters())
        self._device = first_param.device
        self._model_dtype = first_param.dtype

    @property
    def tokenizer(self) -> TokenizerLike:
        return self.processor.tokenizer

    @property
    def hidden_size(self) -> int:
        text_cfg = getattr(self.model.config, "text_config", self.model.config)
        return int(text_cfg.hidden_size)

    @property
    def decision_head(self) -> JevSlotHead | MultiTaskDecisionHead | None:
        return self._decision_head

    @property
    def decision_head_config(self) -> DecisionHeadConfig | None:
        return self._decision_head_config

    @property
    def supports_marker_readout(self) -> bool:
        return self._decision_token_id is not None and (
            self._jevtrainer is None or self._jevtrainer.readout_type == "marker"
        )

    @property
    def default_temperature(self) -> float | None:
        return self._jevtrainer.default_temperature if self._jevtrainer else None

    @property
    def default_interleave_av(self) -> bool:
        if self._jevtrainer and self._jevtrainer.use_audio_in_video is not None:
            return bool(self._jevtrainer.use_audio_in_video)
        return self.supports_marker_readout

    def _build_prefix_text(
        self,
        system_prompt: str,
        *,
        include_video: bool,
        include_image: bool,
        include_audio: bool,
    ) -> str:
        """Render Qwen chat prefix ending inside the user turn right after media placeholders."""
        user_content: list[dict[str, Any]] = []
        if include_video:
            user_content.append({"type": "video"})
        elif include_image:
            user_content.append({"type": "image"})
        if include_audio:
            user_content.append({"type": "audio"})
        if not user_content:
            user_content.append({"type": "text", "text": "[No media signal available]"})

        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": user_content},
        ]
        # Prefer tokenizer chat template when available to avoid speech-output prompt checks
        # performed by some versions of Qwen2_5OmniProcessor.apply_chat_template.
        tok = self.processor.tokenizer
        template = getattr(tok, "chat_template", None) or getattr(
            self.processor, "chat_template", None
        )
        if template is not None and hasattr(tok, "apply_chat_template"):
            try:
                rendered: str = tok.apply_chat_template(
                    messages,
                    chat_template=template,
                    add_generation_prompt=False,
                    tokenize=False,
                )
            except Exception:
                rendered = self.processor.apply_chat_template(
                    messages,
                    add_generation_prompt=False,
                    tokenize=False,
                )
        else:
            rendered = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=False,
                tokenize=False,
            )
        # Strip closing user turn tag so each question branch appends seamlessly inside the user turn.
        for suffix in ("<|im_end|>\n", "<|im_end|>"):
            if rendered.endswith(suffix):
                return rendered[: -len(suffix)]
        return rendered

    def prefill(
        self,
        system_prompt: str,
        clip: ClipSample,
        modality_mode: ModalityMode = "shared",
    ) -> PrefixState:
        use_visual = modality_mode in ("shared", "visual") and clip.has_visual
        use_audio = modality_mode in ("shared", "audio") and clip.has_audio

        include_image = use_visual and clip.is_image
        include_video = use_visual and not clip.is_image

        prefix_text = self._build_prefix_text(
            system_prompt,
            include_video=include_video,
            include_image=include_image,
            include_audio=use_audio,
        )

        proc_kwargs: dict[str, Any] = {
            "text": [prefix_text],
            "return_tensors": "pt",
            "padding": True,
        }
        if include_video:
            proc_kwargs["videos"] = [clip.frames]
            proc_kwargs["videos_kwargs"] = {
                "fps": max(clip.fps, 0.25),
                "do_sample_frames": False,
            }
        elif include_image:
            proc_kwargs["images"] = [clip.frames[0]]
        if use_audio and clip.audio is not None:
            proc_kwargs["audio"] = [clip.audio]

        batch = trim_audio_padding(dict(self.processor(**proc_kwargs)))
        model_inputs: dict[str, Any] = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                if v.is_floating_point():
                    model_inputs[k] = v.to(device=self._device, dtype=self._model_dtype)
                else:
                    model_inputs[k] = v.to(device=self._device)
            else:
                model_inputs[k] = v

        with torch.inference_mode():
            if self._backbone is not None and self._backbone_handles_mm:
                # Bypass lm_head entirely during Prefill: saves ~1 GB transient logit VRAM.
                outputs = self._backbone(**model_inputs, use_cache=True, use_audio_in_video=False)
            else:
                extra = {"logits_to_keep": 1} if self._supports_logits_to_keep else {}
                outputs = self.model(
                    **model_inputs, use_cache=True, use_audio_in_video=False, **extra
                )

        kv_cache = _extract_output_cache(outputs)
        rope_deltas = _extract_rope_deltas(self.model)
        prefix_len = int(model_inputs["input_ids"].shape[1])
        attn_mask = model_inputs.get("attention_mask")
        if attn_mask is None:
            attn_mask = torch.ones((1, prefix_len), dtype=torch.long, device=self._device)

        return PrefixState(
            prefix_len=prefix_len,
            modality_mode=modality_mode,
            kv_cache=kv_cache,
            rope_deltas=rope_deltas,
            attention_mask=attn_mask,
            device=self._device,
        )

    def evaluate_branch(
        self,
        prefix: PrefixState,
        suffix_text: str,
        *,
        need_hidden: bool = False,
        need_logits: bool = True,
    ) -> BranchOutput:
        suffix_ids = self.tokenizer.encode(suffix_text, add_special_tokens=False)
        if not suffix_ids:
            raise ValueError("Question suffix tokenized to empty sequence.")
        q_ids = torch.tensor([suffix_ids], dtype=torch.long, device=prefix.device)
        q_len = q_ids.shape[1]

        branch_mask = torch.ones((1, q_len), dtype=torch.long, device=prefix.device)
        full_mask = (
            torch.cat([prefix.attention_mask, branch_mask], dim=1)
            if prefix.attention_mask is not None
            else torch.ones((1, prefix.prefix_len + q_len), dtype=torch.long, device=prefix.device)
        )
        pos_ids = _build_branch_3d_position_ids(
            prefix_len=prefix.prefix_len,
            suffix_len=q_len,
            rope_deltas=prefix.rope_deltas,
            device=prefix.device,
        )

        try:
            with torch.inference_mode():
                if self._backbone is not None and (not need_logits or self._lm_head is not None):
                    # Direct backbone forward: 0 full-layer hidden state copies, 1-token lm_head projection.
                    backbone_kwargs: dict[str, Any] = {
                        "input_ids": q_ids,
                        "attention_mask": full_mask,
                        "position_ids": pos_ids,
                        self._cache_kwarg: prefix.kv_cache,
                        "use_cache": True,
                    }
                    outputs = self._backbone(**backbone_kwargs)
                    last_h_tok = outputs[0][:, -1:, :]  # [1, 1, hidden_size]
                    last_hidden = (
                        last_h_tok[0, 0, :].detach().float().cpu() if need_hidden else None
                    )
                    last_logits = (
                        self._lm_head(last_h_tok)[0, 0, :].detach().float().cpu()
                        if (need_logits and self._lm_head is not None)
                        else None
                    )
                    return BranchOutput(vocab_logits=last_logits, last_hidden_state=last_hidden)

                # Fallback path if backbone/lm_head cannot be called separately.
                forward_kwargs: dict[str, Any] = {
                    "input_ids": q_ids,
                    "attention_mask": full_mask,
                    "position_ids": pos_ids,
                    self._model_cache_kwarg: prefix.kv_cache,
                    "use_cache": True,
                    "output_hidden_states": need_hidden,
                }
                if self._supports_logits_to_keep:
                    forward_kwargs["logits_to_keep"] = 1
                outputs = self.model(**forward_kwargs)
                last_logits = (
                    outputs.logits[0, -1, :].detach().float().cpu() if need_logits else None
                )
                last_hidden = None
                if need_hidden and outputs.hidden_states:
                    last_hidden = outputs.hidden_states[-1][0, -1, :].detach().float().cpu()
                return BranchOutput(vocab_logits=last_logits, last_hidden_state=last_hidden)
        finally:
            truncate_kv_cache(prefix.kv_cache, prefix.prefix_len)

    def _render_chat_messages(self, messages: list[dict[str, Any]]) -> str:
        tok = self.processor.tokenizer
        template = getattr(tok, "chat_template", None) or getattr(
            self.processor, "chat_template", None
        )
        if template is not None and hasattr(tok, "apply_chat_template"):
            try:
                return str(
                    tok.apply_chat_template(
                        messages,
                        chat_template=template,
                        add_generation_prompt=False,
                        tokenize=False,
                    )
                )
            except Exception:
                pass
        return str(
            self.processor.apply_chat_template(
                messages,
                add_generation_prompt=False,
                tokenize=False,
            )
        )

    def evaluate_marker_group(
        self,
        clip: ClipSample,
        questions: list[QuestionSpec],
        *,
        modality_mode: ModalityMode = "shared",
        interleave_av: bool = False,
    ) -> list[torch.Tensor]:
        """Evaluate ALL questions in one single forward pass using ``<decision>`` markers."""
        if self._decision_token_id is None:
            raise RuntimeError(
                "MarkerReadout requires a tokenizer containing the '<decision>' token "
                "(e.g., weihongliang/jevtrainer-omni3b-2026-10-04)."
            )

        use_visual = modality_mode in ("shared", "visual") and clip.has_visual
        use_audio = modality_mode in ("shared", "audio") and clip.has_audio
        include_image = use_visual and clip.is_image
        include_video = use_visual and not clip.is_image
        use_interleave = bool(interleave_av) and include_video and use_audio

        user_text, skeleton = build_marker_schema_text(questions)
        user_content: list[dict[str, Any]] = []
        if include_video:
            user_content.append({"type": "video"})
        elif include_image:
            user_content.append({"type": "image"})
        if use_audio and not use_interleave:
            user_content.append({"type": "audio"})
        user_content.append({"type": "text", "text": user_text})

        messages = [
            {"role": "system", "content": MARKER_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": skeleton},
        ]
        rendered = self._render_chat_messages(messages)

        proc_kwargs: dict[str, Any] = {
            "text": [rendered],
            "return_tensors": "pt",
            "padding": True,
        }
        if include_video:
            proc_kwargs["videos"] = [clip.frames]
            proc_kwargs["videos_kwargs"] = {
                "fps": max(clip.fps, 0.25),
                "do_sample_frames": False,
            }
        elif include_image:
            proc_kwargs["images"] = [clip.frames[0]]
        if use_audio and clip.audio is not None:
            proc_kwargs["audio"] = [clip.audio]
        if use_interleave:
            if self._processor_supports_audio_indices:
                proc_kwargs["load_audio_from_video"] = True
                proc_kwargs["audio_from_video_indices"] = [0]
            else:
                proc_kwargs["use_audio_in_video"] = True

        batch = trim_audio_padding(dict(self.processor(**proc_kwargs)))
        model_inputs: dict[str, Any] = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                if v.is_floating_point():
                    model_inputs[k] = v.to(device=self._device, dtype=self._model_dtype)
                else:
                    model_inputs[k] = v.to(device=self._device)
            else:
                model_inputs[k] = v

        input_ids: torch.Tensor = model_inputs["input_ids"]
        marker_positions = (
            (input_ids[0] == self._decision_token_id).nonzero(as_tuple=False).flatten().tolist()
        )
        if len(marker_positions) != len(questions):
            raise RuntimeError(
                f"Expected {len(questions)} '<decision>' markers, found {len(marker_positions)}."
            )
        read_positions = torch.tensor(
            [p - 1 for p in marker_positions], dtype=torch.long, device=self._device
        )

        special_w = self._jevtrainer.special_weight if self._jevtrainer else None
        with torch.inference_mode():
            inputs_embeds = embed_with_special_tokens(
                self.model, input_ids, self._decision_token_id, special_w
            )
            model_inputs["inputs_embeds"] = inputs_embeds
            if self._backbone is not None and self._backbone_handles_mm and self._lm_head is not None:
                outputs = self._backbone(
                    **model_inputs, use_cache=False, use_audio_in_video=use_interleave
                )
                selected_h = outputs[0][0, read_positions, :]  # [N, hidden_size]
                selected_logits = self._lm_head(selected_h).detach().float().cpu()  # [N, vocab]
            else:
                outputs = self.model(
                    **model_inputs, use_cache=False, use_audio_in_video=use_interleave
                )
                selected_logits = outputs.logits[0, read_positions, :].detach().float().cpu()

        if self._device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        return [selected_logits[i] for i in range(len(questions))]

    def release_prefix(self, prefix: PrefixState) -> None:
        prefix.kv_cache = None
        prefix.rope_deltas = None
        prefix.attention_mask = None
        if prefix.device.type == "cuda":
            torch.cuda.empty_cache()
        elif prefix.device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()


# ---------------------------------------------------------------------------
# 2. Local Real-Architecture Test Backend: Tiny Qwen2_5OmniThinker (CPU)
# ---------------------------------------------------------------------------


class AsciiByteTokenizer:
    """Deterministic single-byte ASCII tokenizer (vocab_size=256) for local Thinker tests.

    When ``enable_decision_token=True``, registers ``<decision>`` at out-of-vocab
    ID ``256`` (matching ``weihongliang/jevtrainer-omni3b-2026-10-04`` where the
    base ``embed_tokens`` table is never resized).
    """

    vocab_size = 256

    def __init__(self, *, enable_decision_token: bool = False) -> None:
        self._decision_token_id: int | None = 256 if enable_decision_token else None

    def convert_tokens_to_ids(self, token: str) -> int:
        if token == DECISION_MARKER_TOKEN and self._decision_token_id is not None:
            return self._decision_token_id
        if len(token) == 1:
            b = ord(token)
            return b if b < 240 else (b % 240)
        return -1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if self._decision_token_id is not None and DECISION_MARKER_TOKEN in text:
            ids: list[int] = []
            parts = text.split(DECISION_MARKER_TOKEN)
            for idx, part in enumerate(parts):
                ids.extend(b if b < 240 else (b % 240) for b in part.encode("utf-8"))
                if idx < len(parts) - 1:
                    ids.append(self._decision_token_id)
            return ids
        # Reserve IDs 240..255 for special multimodal tokens; map bytes into 0..239.
        # Printable ASCII (32..126) maps identically to its own code point (single token per char!).
        return [b if b < 240 else (b % 240) for b in text.encode("utf-8")]


def build_tiny_thinker_config() -> Any:
    """Create a tiny valid Qwen2_5OmniThinkerConfig for fast local CPU verification."""
    from transformers import Qwen2_5OmniThinkerConfig

    return Qwen2_5OmniThinkerConfig(
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 64,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "window_size": 28,
            "fullatt_block_indexes": [1],
        },
        audio_config={
            "d_model": 32,
            "encoder_layers": 2,
            "encoder_attention_heads": 4,
            "encoder_ffn_dim": 64,
            "num_mel_bins": 16,
            "output_dim": 64,
            "max_source_positions": 64,
        },
        text_config={
            "vocab_size": 256,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 1024,
            "rope_parameters": {"rope_type": "default", "mrope_section": [2, 3, 3]},
        },
        audio_token_id=246,
        image_token_id=247,
        video_token_id=248,
        audio_start_token_id=249,
        vision_start_token_id=250,
        audio_end_token_id=251,
        vision_end_token_id=252,
        user_token_id=253,
        position_id_per_seconds=25,
        seconds_per_chunk=2,
    )


class TinyThinkerBackend:
    """Real Qwen2_5OmniThinkerForConditionalGeneration with tiny dims for local CPU testing."""

    def __init__(
        self,
        *,
        seed: int = 42,
        head_path: str | None = None,
        enable_marker_readout: bool = False,
        default_temperature: float | None = None,
    ) -> None:
        from transformers import Qwen2_5OmniThinkerForConditionalGeneration

        torch.manual_seed(seed)
        self._tokenizer = AsciiByteTokenizer(enable_decision_token=enable_marker_readout)
        cfg = build_tiny_thinker_config()
        self.model = Qwen2_5OmniThinkerForConditionalGeneration(cfg).eval()
        self.stats = verify_thinker_only(self.model)
        self._backbone, self._lm_head, _ = _resolve_thinker_components(self.model)
        assert self._backbone is not None and self._lm_head is not None
        self._cache_kwarg = _cache_kwarg_name(self._backbone)
        self._device = torch.device("cpu")
        self._decision_head = None
        self._decision_head_config = None
        self._decision_token_id: int | None = 256 if enable_marker_readout else None
        self._special_weight: torch.Tensor | None = (
            torch.randn(1, self.hidden_size, dtype=torch.float32) * 0.02
            if enable_marker_readout
            else None
        )
        self._default_temperature = default_temperature
        if head_path:
            self._decision_head, self._decision_head_config = load_decision_head(
                head_path, map_location="cpu"
            )

    @property
    def tokenizer(self) -> TokenizerLike:
        return self._tokenizer

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.text_config.hidden_size)

    @property
    def decision_head(self) -> JevSlotHead | MultiTaskDecisionHead | None:
        return self._decision_head

    @property
    def decision_head_config(self) -> DecisionHeadConfig | None:
        return self._decision_head_config

    @property
    def supports_marker_readout(self) -> bool:
        return self._decision_token_id is not None

    @property
    def default_temperature(self) -> float | None:
        return self._default_temperature

    @property
    def default_interleave_av(self) -> bool:
        return self.supports_marker_readout

    def _summarize_clip_tokens(self, clip: ClipSample, modality_mode: ModalityMode) -> str:
        parts = [f"[mode={modality_mode}"]
        if modality_mode in ("shared", "visual") and clip.has_visual:
            arr = np.asarray(clip.frames[0], dtype=np.float32)
            parts.append(
                f" frames={len(clip.frames)} rgb={arr[..., 0].mean():.0f},{arr[..., 1].mean():.0f},{arr[..., 2].mean():.0f}"
            )
        if modality_mode in ("shared", "audio") and clip.has_audio and clip.audio is not None:
            rms = float(np.sqrt(np.mean(np.square(clip.audio))))
            parts.append(f" audio_rms={rms:.3f}")
        parts.append("]")
        return "".join(parts)

    def prefill(
        self,
        system_prompt: str,
        clip: ClipSample,
        modality_mode: ModalityMode = "shared",
    ) -> PrefixState:
        summary = self._summarize_clip_tokens(clip, modality_mode)
        prefix_text = f"<|im_start|>system\n{system_prompt[:64]}<|im_end|>\n<|im_start|>user\n{summary}"
        ids = self._tokenizer.encode(prefix_text)
        input_ids = torch.tensor([ids], dtype=torch.long, device=self._device)
        attn_mask = torch.ones_like(input_ids)

        with torch.inference_mode():
            outputs = self._backbone(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)

        kv_cache = _extract_output_cache(outputs)
        rope_deltas = _extract_rope_deltas(self.model)
        return PrefixState(
            prefix_len=input_ids.shape[1],
            modality_mode=modality_mode,
            kv_cache=kv_cache,
            rope_deltas=rope_deltas,
            attention_mask=attn_mask,
            device=self._device,
            metadata={"prefix_ids": input_ids},
        )

    def evaluate_branch(
        self,
        prefix: PrefixState,
        suffix_text: str,
        *,
        need_hidden: bool = False,
        need_logits: bool = True,
    ) -> BranchOutput:
        suffix_ids = self._tokenizer.encode(suffix_text)
        q_ids = torch.tensor([suffix_ids], dtype=torch.long, device=prefix.device)
        q_len = q_ids.shape[1]
        full_mask = torch.ones((1, prefix.prefix_len + q_len), dtype=torch.long, device=prefix.device)
        pos_ids = _build_branch_3d_position_ids(
            prefix_len=prefix.prefix_len,
            suffix_len=q_len,
            rope_deltas=prefix.rope_deltas,
            device=prefix.device,
        )

        forward_kwargs: dict[str, Any] = {
            "input_ids": q_ids,
            "attention_mask": full_mask,
            "position_ids": pos_ids,
            self._cache_kwarg: prefix.kv_cache,
            "use_cache": True,
        }

        try:
            with torch.inference_mode():
                outputs = self._backbone(**forward_kwargs)
                last_h_tok = outputs[0][:, -1:, :]  # [1, 1, hidden_size]
                last_hidden = last_h_tok[0, 0, :].detach().float().cpu() if need_hidden else None
                last_logits = (
                    self._lm_head(last_h_tok)[0, 0, :].detach().float().cpu()
                    if need_logits
                    else None
                )
            return BranchOutput(vocab_logits=last_logits, last_hidden_state=last_hidden)
        finally:
            truncate_kv_cache(prefix.kv_cache, prefix.prefix_len)

    def evaluate_marker_group(
        self,
        clip: ClipSample,
        questions: list[QuestionSpec],
        *,
        modality_mode: ModalityMode = "shared",
        interleave_av: bool = False,
    ) -> list[torch.Tensor]:
        """Run 1 single forward pass for all questions via out-of-vocab ``<decision>`` injection."""
        if self._decision_token_id is None:
            raise RuntimeError("TinyThinkerBackend was initialized with enable_marker_readout=False.")

        summary = self._summarize_clip_tokens(clip, modality_mode)
        user_text, skeleton = build_marker_schema_text(questions, state_text=summary)
        rendered = (
            f"<|im_start|>system\n{MARKER_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_text}<|im_end|>\n"
            f"<|im_start|>assistant\n{skeleton}<|im_end|>\n"
        )
        ids = self._tokenizer.encode(rendered)
        input_ids = torch.tensor([ids], dtype=torch.long, device=self._device)
        attn_mask = torch.ones_like(input_ids)

        marker_positions = (
            (input_ids[0] == self._decision_token_id).nonzero(as_tuple=False).flatten().tolist()
        )
        if len(marker_positions) != len(questions):
            raise RuntimeError(
                f"Expected {len(questions)} '<decision>' markers, found {len(marker_positions)}."
            )
        read_positions = torch.tensor(
            [p - 1 for p in marker_positions], dtype=torch.long, device=self._device
        )

        with torch.inference_mode():
            inputs_embeds = embed_with_special_tokens(
                self.model, input_ids, self._decision_token_id, self._special_weight
            )
            outputs = self._backbone(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
                use_cache=False,
            )
            selected_h = outputs[0][0, read_positions, :]  # [N, hidden_size]
            selected_logits = self._lm_head(selected_h).detach().float().cpu()  # [N, vocab]

        if self._device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        return [selected_logits[i] for i in range(len(questions))]

    def release_prefix(self, prefix: PrefixState) -> None:
        prefix.kv_cache = None
        prefix.rope_deltas = None
        prefix.attention_mask = None


# ---------------------------------------------------------------------------
# 3. Fast Deterministic Mock Backend (for instant CLI & pipeline testing)
# ---------------------------------------------------------------------------


class MockOmniBackend:
    """Fast deterministic backend synthesizing realistic logits from clip media statistics.

    Enables local CLI smoke tests and synthetic FFmpeg video tests without
    downloading 3B weights. Visual warmth (red-heavy test frames) and audio RMS
    energy drive deterministic logit differences so tests can trigger both
    high-risk and safe paths predictably.
    """

    def __init__(
        self,
        *,
        hidden_size: int = 64,
        head_path: str | None = None,
        enable_marker_readout: bool = True,
    ) -> None:
        self._tokenizer = AsciiByteTokenizer(enable_decision_token=enable_marker_readout)
        self._hidden_size = hidden_size
        self._enable_marker = enable_marker_readout
        self._decision_head = None
        self._decision_head_config = None
        if head_path:
            self._decision_head, self._decision_head_config = load_decision_head(
                head_path, map_location="cpu"
            )

    @property
    def tokenizer(self) -> TokenizerLike:
        return self._tokenizer

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def decision_head(self) -> JevSlotHead | MultiTaskDecisionHead | None:
        return self._decision_head

    @property
    def decision_head_config(self) -> DecisionHeadConfig | None:
        return self._decision_head_config

    @property
    def supports_marker_readout(self) -> bool:
        return self._enable_marker

    @property
    def default_temperature(self) -> float | None:
        return None

    @property
    def default_interleave_av(self) -> bool:
        return False

    def _compute_signals(self, clip: ClipSample, modality_mode: ModalityMode) -> dict[str, float]:
        visual_signal = 0.1
        if modality_mode in ("shared", "visual") and clip.has_visual:
            arr = np.asarray(clip.frames[0], dtype=np.float32) / 255.0
            r_mean = float(arr[..., 0].mean())
            gb_mean = 0.5 * float(arr[..., 1].mean() + arr[..., 2].mean())
            visual_signal = float(np.clip(0.15 + 1.15 * max(0.0, r_mean - gb_mean), 0.02, 0.98))

        audio_signal = 0.1
        if modality_mode in ("shared", "audio") and clip.has_audio and clip.audio is not None:
            rms = float(np.sqrt(np.mean(np.square(clip.audio))))
            audio_signal = float(np.clip(0.10 + 1.4 * rms, 0.02, 0.98))

        if modality_mode == "visual":
            combined = visual_signal
        elif modality_mode == "audio":
            combined = audio_signal
        else:
            combined = max(visual_signal, 0.65 * visual_signal + 0.35 * audio_signal)
        return {
            "visual_signal": visual_signal,
            "audio_signal": audio_signal,
            "combined_signal": combined,
        }

    def _synth_logits(
        self,
        signals: dict[str, float],
        modality_mode: ModalityMode,
        text_cue: str,
        *,
        marker_symbols: bool = False,
    ) -> torch.Tensor:
        logits = torch.zeros(self._tokenizer.vocab_size, dtype=torch.float32)
        vis = signals["visual_signal"]
        aud = signals["audio_signal"]
        comb = signals["combined_signal"]

        lower = text_cue.lower()
        if "audio track" in lower or modality_mode == "audio":
            sig = aud
        elif "visual frames" in lower or modality_mode == "visual":
            sig = vis
        else:
            sig = comb

        swapped = "A. No" in text_cue
        yes_logit = (sig - 0.5) * 6.0
        no_logit = -yes_logit
        if "explicitness tier" in lower:
            tier_centers = [0.1, 0.4, 0.7, 0.95]
            for ch, c in zip(("A", "B", "C", "D"), tier_centers, strict=True):
                logits[ord(ch)] = -12.0 * ((sig - c) ** 2)
        elif "medium style" in lower:
            logits[ord("A")] = 2.0
            logits[ord("B")] = 0.2
            logits[ord("C")] = -1.0
        elif "severity from 0" in lower:
            score_anchors = ("A", "B", "C", "D", "E") if marker_symbols else ("0", "1", "2", "3", "4")
            for idx, ch in enumerate(score_anchors):
                center = idx * 0.25
                logits[ord(ch)] = -14.0 * ((sig - center) ** 2)
        else:
            logits[ord("A")] = no_logit if swapped else yes_logit
            logits[ord("B")] = yes_logit if swapped else no_logit
        return logits

    def prefill(
        self,
        system_prompt: str,
        clip: ClipSample,
        modality_mode: ModalityMode = "shared",
    ) -> PrefixState:
        signals = self._compute_signals(clip, modality_mode)
        return PrefixState(
            prefix_len=32,
            modality_mode=modality_mode,
            metadata={**signals, "clip_index": clip.window.clip_index},
        )

    def evaluate_branch(
        self,
        prefix: PrefixState,
        suffix_text: str,
        *,
        need_hidden: bool = False,
        need_logits: bool = True,
    ) -> BranchOutput:
        signals = {
            "visual_signal": float(prefix.metadata["visual_signal"]),
            "audio_signal": float(prefix.metadata["audio_signal"]),
            "combined_signal": float(prefix.metadata["combined_signal"]),
        }
        logits = self._synth_logits(signals, prefix.modality_mode, suffix_text, marker_symbols=False)
        sig = signals["combined_signal"]
        hidden = None
        if need_hidden:
            digest = hashlib.sha256(f"{sig:.4f}:{suffix_text[:48]}".encode()).digest()
            seed_int = int.from_bytes(digest[:4], "little")
            gen = torch.Generator().manual_seed(seed_int)
            hidden = torch.randn(self._hidden_size, generator=gen) * 0.2 + sig

        return BranchOutput(
            vocab_logits=logits if need_logits else None,
            last_hidden_state=hidden,
        )

    def evaluate_marker_group(
        self,
        clip: ClipSample,
        questions: list[QuestionSpec],
        *,
        modality_mode: ModalityMode = "shared",
        interleave_av: bool = False,
    ) -> list[torch.Tensor]:
        signals = self._compute_signals(clip, modality_mode)
        return [
            self._synth_logits(signals, modality_mode, q.prompt, marker_symbols=True)
            for q in questions
        ]

    def release_prefix(self, prefix: PrefixState) -> None:
        prefix.metadata.clear()


def create_backend(config: ModelLoadConfig) -> ModelBackend:
    """Instantiate the configured model backend."""
    if config.backend == "qwen_omni":
        return QwenOmniThinkerBackend(config)
    if config.backend == "tiny_thinker":
        return TinyThinkerBackend(
            head_path=config.head_path,
            enable_marker_readout=(config.readout_mode == "marker"),
        )
    if config.backend == "mock":
        return MockOmniBackend(
            head_path=config.head_path,
            enable_marker_readout=(config.readout_mode == "marker"),
        )
    raise ValueError(f"Unsupported backend: {config.backend!r}")
