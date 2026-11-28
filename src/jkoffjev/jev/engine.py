"""Jev System-One decision engine supporting MarkerReadout (1-pass) and KV-Cache branching."""

from __future__ import annotations

import time
from typing import Any

import torch

from jkoffjev.config import CalibrationProfile, QuestionCalibration, ReadoutMode
from jkoffjev.jev.decision_head import JevSlotHead, MultiTaskDecisionHead
from jkoffjev.jev.prompts import (
    build_question_suffix,
    marker_symbols_for,
    resolve_anchor_token_ids,
)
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

    Supports three readout paths seamlessly:
      1. **MarkerReadout** (native for ``weihongliang/jevtrainer-omni3b-2026-10-04``):
         evaluates all schema questions in **one single forward pass** via
         ``<decision>`` placeholders in an assistant JSON skeleton.
      2. **KV-Cache Branching** (zero-shot for raw ``Qwen/Qwen2.5-Omni-3B``):
         encodes the multimodal prefix once, then branches per question and
         restores the DynamicCache in O(1).
      3. **Decision Head** (``JevSlotHead`` / ``MultiTaskDecisionHead``):
         skips ``lm_head`` completely and projects final hidden states via ``head.pt``.
    """

    def __init__(
        self,
        backend: ModelBackend,
        schema: JevSchema,
        *,
        calibration: CalibrationProfile | None = None,
        readout_mode: ReadoutMode = "auto",
        interleave_av: bool | None = None,
        strict_modality_isolation: bool = False,
        permutation_check: bool = False,
    ) -> None:
        self.backend = backend
        self.schema = schema
        self.calibration = calibration or CalibrationProfile()
        self.strict_modality_isolation = strict_modality_isolation
        self.permutation_check = permutation_check
        self.readout = ZeroShotLogitReadout(calibration=self.calibration)

        if self.backend.decision_head is not None:
            self.active_readout = "decision_head"
        elif readout_mode == "marker":
            if not self.backend.supports_marker_readout:
                raise ValueError(
                    "readout_mode='marker' requested, but backend does not expose a '<decision>' token."
                )
            self.active_readout = "marker"
        elif readout_mode == "auto" and self.backend.supports_marker_readout:
            self.active_readout = "marker"
        else:
            self.active_readout = "kv_branch"

        self.interleave_av = (
            bool(interleave_av)
            if interleave_av is not None
            else bool(self.backend.default_interleave_av)
        )

        # Pre-validate single-token anchors for whichever readout mode is active.
        self._anchor_ids: dict[str, list[list[int]]] = {}
        self._marker_symbol_ids: dict[str, list[list[int]]] = {}
        if self.active_readout == "kv_branch":
            for q in self.schema.question_list():
                self._anchor_ids[q.name] = resolve_anchor_token_ids(
                    self.backend.tokenizer,
                    q.anchors,
                )
        elif self.active_readout == "marker":
            for q in self.schema.question_list():
                # MarkerReadout always uses bare single-char A, B, C... symbols.
                self._marker_symbol_ids[q.name] = resolve_anchor_token_ids(
                    self.backend.tokenizer,
                    marker_symbols_for(q),
                    include_space_variants=False,
                )

    def _effective_calibration(self, question_name: str) -> QuestionCalibration:
        if question_name in self.calibration.questions:
            return self.calibration.questions[question_name]
        if self.backend.default_temperature is not None:
            return QuestionCalibration(temperature=self.backend.default_temperature)
        return QuestionCalibration()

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

        q_cal = self._effective_calibration(question.name)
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
                calibration=self._effective_calibration(question.name),
                modality_mode=modality_mode,
            )

        return decode_question_from_logits(
            question=question,
            option_logits=fwd_logits,
            option_keys=formatted.option_keys,
            calibration=self._effective_calibration(question.name),
            modality_mode=modality_mode,
        )

    def evaluate_clip(self, clip: ClipSample) -> ClipEvaluation:
        """Evaluate every question in the schema on a single ClipSample."""
        t0 = time.perf_counter()
        results: dict[str, QuestionResult] = {}

        # Group active questions by required modality so each modality is encoded at most once.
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

        if self.active_readout == "marker":
            for mode, questions in groups.items():
                vocab_logits_list = self.backend.evaluate_marker_group(
                    clip,
                    questions,
                    modality_mode=mode,
                    interleave_av=self.interleave_av,
                )
                for q, vocab_logits in zip(questions, vocab_logits_list, strict=True):
                    opt_logits = extract_anchor_logits(
                        vocab_logits, self._marker_symbol_ids[q.name]
                    )
                    results[q.name] = decode_question_from_logits(
                        question=q,
                        option_logits=opt_logits,
                        option_keys=q.option_keys,
                        calibration=self._effective_calibration(q.name),
                        modality_mode=mode,
                    )
        else:
            use_head = self.active_readout == "decision_head"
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
