"""Prompt formatting and single-token option anchor resolution for Jev readout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from jkoffjev.jev.schema import QuestionSpec


class TokenizerLike(Protocol):
    """Minimal tokenizer protocol required for single-token anchor resolution."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


@dataclass(frozen=True)
class FormattedQuestion:
    """Rendered suffix prompt and ordered option anchor metadata."""

    question: QuestionSpec
    suffix_text: str
    anchors: list[str]
    option_keys: list[str]
    permuted: bool = False


def build_question_suffix(
    question: QuestionSpec,
    *,
    swap_binary_order: bool = False,
    assistant_open_tag: str = "<|im_end|>\n<|im_start|>assistant\n",
) -> FormattedQuestion:
    """Build the branch suffix appended after the shared multimodal user prefix.

    The prefix ends inside the user turn right after the media tokens (without
    closing ``<|im_end|>``), so appending this suffix smoothly completes the
    user question and opens the assistant turn right at the single-token
    answer position.
    """
    anchors = list(question.anchors)
    option_keys = list(question.option_keys)
    descriptions = list(question.option_descriptions)

    permuted = False
    if swap_binary_order and len(option_keys) == 2:
        option_keys = [option_keys[1], option_keys[0]]
        descriptions = [descriptions[1], descriptions[0]]
        permuted = True

    option_lines = [f"{anchor}. {desc}" for anchor, desc in zip(anchors, descriptions, strict=True)]
    valid_set = "/".join(anchors)

    body = (
        f"\nQuestion: {question.prompt}\n"
        f"Options:\n"
        + "\n".join(option_lines)
        + f"\nRespond with ONLY a single character from [{valid_set}]."
        + assistant_open_tag
    )
    return FormattedQuestion(
        question=question,
        suffix_text=body,
        anchors=anchors,
        option_keys=option_keys,
        permuted=permuted,
    )


def resolve_anchor_token_ids(
    tokenizer: TokenizerLike,
    anchors: list[str],
    *,
    include_space_variants: bool = True,
) -> list[list[int]]:
    """Resolve each option anchor to one or more single-token vocabulary IDs.

    Raises ValueError if any anchor tokenizes into multiple tokens, guaranteeing
    exact single-forward-pass logit readout without autoregressive decoding.
    """
    resolved: list[list[int]] = []
    seen_primary: set[int] = set()

    for anchor in anchors:
        bare_ids = tokenizer.encode(anchor, add_special_tokens=False)
        if len(bare_ids) != 1:
            raise ValueError(
                f"Option anchor {anchor!r} tokenized into {len(bare_ids)} tokens ({bare_ids}); "
                "Jev single-forward logit readout requires strictly single-token anchors."
            )
        primary_id = int(bare_ids[0])
        if primary_id in seen_primary:
            raise ValueError(f"Duplicate primary token ID {primary_id} for anchor {anchor!r}.")
        seen_primary.add(primary_id)

        variants = [primary_id]
        if include_space_variants:
            spaced_ids = tokenizer.encode(f" {anchor}", add_special_tokens=False)
            if len(spaced_ids) == 1 and int(spaced_ids[0]) not in variants:
                variants.append(int(spaced_ids[0]))
        resolved.append(variants)

    return resolved


def build_qwen_prefix_messages(
    system_prompt: str,
    *,
    has_video: bool = False,
    has_image: bool = False,
    has_audio: bool = False,
    video_ref: Any = None,
    image_ref: Any = None,
    audio_ref: Any = None,
) -> list[dict[str, Any]]:
    """Construct Qwen2.5-Omni chat messages for the shared media prefix."""
    user_content: list[dict[str, Any]] = []
    if has_video and video_ref is not None:
        user_content.append({"type": "video", "video": video_ref})
    elif has_image and image_ref is not None:
        user_content.append({"type": "image", "image": image_ref})
    if has_audio and not has_video and audio_ref is not None:
        user_content.append({"type": "audio", "audio": audio_ref})

    if not user_content:
        user_content.append({"type": "text", "text": "[No media provided]"})

    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": user_content},
    ]
