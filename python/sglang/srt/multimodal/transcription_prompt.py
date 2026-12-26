"""Render a transcription adapter's ASR turn with a model's own chat template.

Shared by every multimodal processor the transcription server can hold, so a
speech LM gets the same prompt whichever preprocessing path serves it.
"""

import logging
import re

logger = logging.getLogger(__name__)


def render_transcription_prompt(prompt, *, processor, tokenizer, mm_tokens) -> str:
    """The request text for ``prompt``, a ``TranscriptionPrompt``.

    ``mm_tokens`` carries the audio placeholder and the regex the loader finds it
    with; ``None`` means the processor reads audio its own way. The prompt must hold
    exactly one placeholder the loader recognizes, or the request would reach
    generation without its audio.
    """
    audio_token = mm_tokens.audio_token if mm_tokens is not None else None
    system = [{"role": "system", "content": prompt.system}] if prompt.system else []

    if prompt.content_format == "parts":
        audio_part = {"type": "audio", "audio": ""}
        text_part = {"type": "text", "text": prompt.instruction}
        parts = (
            [audio_part, text_part] if prompt.audio_first else [text_part, audio_part]
        )
        rendered = processor.apply_chat_template(
            system + [{"role": "user", "content": parts}],
            add_generation_prompt=True,
            tokenize=False,
        )
        if not audio_token:
            return rendered
        found = _count_audio_placeholders(rendered, mm_tokens=mm_tokens)
        if found == 1:
            return rendered
        # A template that drops structured audio leaves no slot for the encoder
        # features; fall back to the inline form below.
        logger.warning(
            "Chat template rendered %d audio placeholder(s) for the transcription "
            "prompt; inlining %r instead.",
            found,
            audio_token,
        )

    if not audio_token:
        raise ValueError(
            "The multimodal processor defines no audio token, so it cannot build a "
            "transcription prompt."
        )
    content = (
        f"{audio_token}{prompt.instruction}"
        if prompt.audio_first
        else f"{prompt.instruction}{audio_token}"
    )
    try:
        rendered = tokenizer.apply_chat_template(
            system + [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except (AttributeError, ValueError):
        # No chat template: the bare turn is the prompt.
        rendered = content
    found = _count_audio_placeholders(rendered, mm_tokens=mm_tokens)
    if found != 1:
        raise ValueError(
            f"The transcription prompt holds {found} audio placeholder(s) the "
            f"multimodal processor recognizes, not 1, so {audio_token!r} alone does "
            "not mark the audio for this model. Give its transcription adapter "
            'content_format="parts" or a template that emits the full placeholder.'
        )
    return rendered


def _count_audio_placeholders(text: str, *, mm_tokens) -> int:
    regex = mm_tokens.audio_token_regex or re.compile(re.escape(mm_tokens.audio_token))
    return sum(1 for _ in regex.finditer(text))
