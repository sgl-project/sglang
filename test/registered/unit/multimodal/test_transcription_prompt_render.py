"""Unit tests for ``sglang.srt.multimodal.transcription_prompt``.

The transcription server renders an adapter's ``TranscriptionPrompt`` with the
model's chat template and sends it as the request text. These tests use a stub
template to check part order, the inline-string form, the fallback when a
template drops structured audio, the loader-match check, and caching.
"""

import re
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.entrypoints.openai.transcription_adapters import TranscriptionPrompt
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.transcription_prompt import render_transcription_prompt
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

AUDIO = "<|audio|>"


def _render_parts(messages, **_):
    """Stand-in chat template for content parts: audio parts become the audio token."""
    out = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            content = "".join(
                AUDIO if part["type"] == "audio" else part["text"] for part in content
            )
        out.append(f"<{message['role']}>{content}</{message['role']}>")
    return "".join(out) + "<assistant>"


def _render_text(messages, **_):
    return "".join(f"[{m['role']}]{m['content']}" for m in messages) + "[assistant]"


def _hf_processor(parts_template=_render_parts):
    hf_processor = MagicMock()
    hf_processor.apply_chat_template.side_effect = parts_template
    hf_processor.tokenizer.apply_chat_template.side_effect = _render_text
    return hf_processor


def _render(prompt, hf_processor, audio_token=AUDIO, audio_regex=None):
    return render_transcription_prompt(
        prompt,
        processor=hf_processor,
        tokenizer=hf_processor.tokenizer,
        mm_tokens=SimpleNamespace(
            audio_token=audio_token, audio_token_regex=audio_regex
        ),
    )


class TestRenderTranscriptionPrompt(CustomTestCase):
    def test_parts_follow_audio_order(self):
        hf_processor = _hf_processor()
        first = TranscriptionPrompt(
            "Transcribe.", audio_first=True, content_format="parts"
        )
        last = TranscriptionPrompt(
            "Transcribe.", audio_first=False, content_format="parts"
        )
        self.assertEqual(
            _render(first, hf_processor), f"<user>{AUDIO}Transcribe.</user><assistant>"
        )
        self.assertEqual(
            _render(last, hf_processor), f"<user>Transcribe.{AUDIO}</user><assistant>"
        )

    def test_text_inlines_the_audio_token_through_the_tokenizer_template(self):
        hf_processor = _hf_processor()
        prompt = TranscriptionPrompt("Transcribe.", system="Be terse.")
        self.assertEqual(
            _render(prompt, hf_processor),
            f"[system]Be terse.[user]{AUDIO}Transcribe.[assistant]",
        )
        hf_processor.apply_chat_template.assert_not_called()

    def test_template_that_drops_audio_falls_back_to_inline_text(self):
        drops_audio = lambda messages, **kw: "<user>Transcribe.</user>"  # noqa: E731
        prompt = TranscriptionPrompt("Transcribe.", content_format="parts")
        with patch("sglang.srt.multimodal.transcription_prompt.logger") as logger:
            rendered = _render(prompt, _hf_processor(parts_template=drops_audio))
        logger.warning.assert_called_once()
        self.assertEqual(rendered, f"[user]{AUDIO}Transcribe.[assistant]")

    def test_no_audio_token_is_an_error(self):
        with self.assertRaises(ValueError):
            _render(
                TranscriptionPrompt("Transcribe."), _hf_processor(), audio_token=None
            )

    def test_placeholder_the_loader_cannot_match_is_an_error(self):
        # dots.note.omni names <|audio_comp_pad|> but the loader matches only the
        # start/pad/end span, so an inlined pad would send the request on without
        # its audio.
        span = re.compile(r"<\|start\|><\|pad\|><\|end\|>")
        with self.assertRaises(ValueError):
            _render(
                TranscriptionPrompt("Transcribe."),
                _hf_processor(),
                audio_token="<|pad|>",
                audio_regex=span,
            )

    def test_processor_renders_each_prompt_once(self):
        # The method only reads these fields, so a namespace stands in for the
        # processor and its constructor's model and server setup.
        hf_processor = _hf_processor()
        processor = SimpleNamespace(
            _processor=hf_processor,
            _tokenizer=hf_processor.tokenizer,
            mm_tokens=SimpleNamespace(audio_token=AUDIO, audio_token_regex=None),
        )
        prompt = TranscriptionPrompt("Transcribe.", content_format="parts")
        for _ in range(3):
            BaseMultimodalProcessor.render_transcription_prompt(processor, prompt)
        self.assertEqual(hf_processor.apply_chat_template.call_count, 1)


if __name__ == "__main__":
    unittest.main()
