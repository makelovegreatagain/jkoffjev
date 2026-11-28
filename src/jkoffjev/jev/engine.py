"""Jev System-One decision engine orchestrating shared Prefill & KV-cache branching."""

from __future__ import annotations

import time
from typing import Any

import torch

from jkoffjev.config import CalibrationProfile, QuestionCalibration
from jkoffjev.jev.decision_head import JevSlotHead, MultiTaskDecisionHead
from jkoffjev.jev.prompts import build_question_suffix, resolve_anchor_token_ids
from jkoffjev.jev.readout import (
    ZeroShotLogitReadout,
    average_permuted_logits,
    decode_question_from_logits,
    extract_anchor_logits,
)
from jkoffjev.jev.schema import JevSchema, NoulQuestion, QuestionResult, QuestionSpec
from jkoffjev.media.aggregator import ClipEvaluation
from jkoffjev.media.sampler import ClipSample
from jkoffjev.model.backends import ModalityMode, ModelBackend, PrefixState


class JevEngine:
    """Non-autoregressive System-One evaluator over a Thinker-only ModelBackend.

    For each clip, encodes the multimodal prefix ONCE into a KV cache, then
    branches across all schema questions in single-forward passes (restoring
    the cache after each branch). Supports both zero-shot logit readout and
    attached Jev-Omni Decision Heads, as well as strict modality isolation.
    """

    def __init__(
        self,
        backend: ModelBackend,
        schema: JevSchema,
        *,
        calibration: CalibrationProfile | None = None,
        strict_modality_isolation: bool = False,
        permutation_check: bool = False,
    ) -> None:
        self.backend = backend
        self.schema = schema
        self.calibration = calibration or CalibrationProfile()
        self.strict_modality_isolation = strict_modality_isolation
        self.permutation_check = permutation_check
        self.readout = ZeroShotLogitReadout(calibration=self.calibration)

        # Pre-validate single-token anchors unless using a Decision Head exclusively.
        self._anchor_ids: dict[str, list[list[int]]] = {}
        if self.backend.decision_head is None:
            for q in self.schema.question_list():
                self._anchor_ids[q.name] = resolve_anchor_token_ids(
                    self.backend.tokenizer,
                    q.anchors,
                )

    def _modality_available(self, question: QuestionSpec, clip: ClipSample) -> bool:
        if question.modality_requires == "audio":
            return clip.has_audio
        if question.modality_requires == "visual":
            return clip.has_visual
        return clip.has_visual or clip.has_audio

    def _target_modality_mode(self, question: QuestionSpec) -> ModalityMode:
        if not self.strict_modality_isolation:
            return "shared"
        if question.modality_requires == "visual":
            return "visual"
        if question.modality_requires == "audio":
            return "audio"
        return "shared"

    def _eval_question_with_head(
        self,
        question: QuestionSpec,
        prefix: PrefixState,
        modality_mode: ModalityMode,
    ) -> QuestionResult:
        head = self.backend.decision_head
        assert head is not None
        formatted = build_question_suffix(question)
        out = self.backend.evaluate_branch(
            prefix, formatted.suffix_text, need_hidden=True, need_logits=False
        )
        if out.last_hidden_state is None:
            raise RuntimeError("Backend did not return last_hidden_state required by DecisionHead.")

        head_device = next(head.parameters()).device
        feat = out.last_hidden_state.to(head_device)
        with torch.no_grad():
            if isinstance(head, JevSlotHead):
                option_logits = head.active_logits(feat, question.num_options)
            elif isinstance(head, MultiTaskDecisionHead):
                option_logits = head(feat, question.name)
            else:
                raise TypeError(f"Unsupported decision head type: {type(head)!r}")

        q_cal = self.calibration.get(question.name)
        head_cfg = self.backend.decision_head_config
        if head_cfg is not None and head_cfg.temperature != 1.0 and q_cal.temperature == 1.0:
            q_cal = QuestionCalibration(temperature=head_cfg.temperature, bias=q_cal.bias)

        return decode_question_from_logits(
            question=question,
            option_logits=option_logits.cpu(),
            option_keys=question.option_keys,
            calibration=q_cal,
            modality_mode=modality_mode,
        )

    def _eval_question_zero_shot(
        self,
        question: QuestionSpec,
        prefix: PrefixState,
        modality_mode: ModalityMode,
    ) -> QuestionResult:
        anchor_groups = self._anchor_ids[question.name]
        formatted = build_question_suffix(question, swap_binary_order=False)
        out = self.backend.evaluate_branch(
            prefix, formatted.suffix_text, need_hidden=False, need_logits=True
        )
        if out.vocab_logits is None:
            raise RuntimeError("Backend did not return vocab_logits for zero-shot readout.")
        fwd_logits = extract_anchor_logits(out.vocab_logits, anchor_groups)

        if self.permutation_check and isinstance(question, NoulQuestion):
            swapped_fmt = build_question_suffix(question, swap_binary_order=True)
            swp_out = self.backend.evaluate_branch(
                prefix, swapped_fmt.suffix_text, need_hidden=False, need_logits=True
            )
            if swp_out.vocab_logits is None:
                raise RuntimeError("Backend did not return vocab_logits for permutation check.")
            swp_logits = extract_anchor_logits(swp_out.vocab_logits, anchor_groups)
            merged_logits = average_permuted_logits(
                forward_logits=fwd_logits,
                forward_keys=formatted.option_keys,
                swapped_logits=swp_logits,
                swapped_keys=swapped_fmt.option_keys,
                canonical_keys=question.option_keys,
            )
            return decode_question_from_logits(
                question=question,
                option_logits=merged_logits,
                option_keys=question.option_keys,
                calibration=self.calibration.get(question.name),
                modality_mode=modality_mode,
            )

        return decode_question_from_logits(
            question=question,
            option_logits=fwd_logits,
            option_keys=formatted.option_keys,
            calibration=self.calibration.get(question.name),
            modality_mode=modality_mode,
        )

    def evaluate_clip(self, clip: ClipSample) -> ClipEvaluation:
        """Evaluate every question in the schema on a single ClipSample."""
        t0 = time.perf_counter()
        results: dict[str, QuestionResult] = {}

        # Group active questions by required Prefill modality so each modality is prefilled at most once.
        groups: dict[ModalityMode, list[QuestionSpec]] = {}
        for q in self.schema.question_list():
            if not self._modality_available(q, clip):
                results[q.name] = QuestionResult(
                    name=q.name,
                    kind=q.kind,
                    status="not_applicable",
                    modality_mode="skipped",
                )
                continue
            mode = self._target_modality_mode(q)
            groups.setdefault(mode, []).append(q)

        use_head = self.backend.decision_head is not None
        for mode, questions in groups.items():
            prefix = self.backend.prefill(
                self.schema.system_prompt,
                clip,
                modality_mode=mode,
            )
            try:
                for q in questions:
                    if use_head:
                        results[q.name] = self._eval_question_with_head(q, prefix, mode)
                    else:
                        results[q.name] = self._eval_question_zero_shot(q, prefix, mode)
            finally:
                self.backend.release_prefix(prefix)

        # Preserve canonical schema question order in the output dict.
        ordered_results = {q.name: results[q.name] for q in self.schema.question_list()}
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ClipEvaluation(
            window=clip.window,
            results=ordered_results,
            has_audio=clip.has_audio,
            num_frames=len(clip.frames),
            elapsed_ms=elapsed_ms,
        )

    def extract_clip_feature(
        self,
        clip: ClipSample,
        question_name: str = "is_adult",
    ) -> dict[str, Any]:
        """Extract Thinker's final hidden state for offline Decision Head training."""
        question = self.schema.questions[question_name]
        mode = self._target_modality_mode(question)
        prefix = self.backend.prefill(self.schema.system_prompt, clip, modality_mode=mode)
        try:
            formatted = build_question_suffix(question)
            out = self.backend.evaluate_branch(
                prefix, formatted.suffix_text, need_hidden=True, need_logits=False
            )
            if out.last_hidden_state is None:
                raise RuntimeError("Backend did not return last_hidden_state.")
            return {
                "question_name": question_name,
                "num_options": question.num_options,
                "feature": out.last_hidden_state.detach().float().cpu(),
            }
        finally:
            self.backend.release_prefix(prefix)
