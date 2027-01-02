"""Unit tests for the transcription-adapter registry and the ASR/audio adapters.

Covers the pieces that are easy to regress and cheap to check on CPU:

* ``resolve_adapter`` maps each real HF architecture string to the intended
  adapter class (guards the substring-matching resolver against collisions when
  new keys are added), and an unknown arch falls back to ``SpeechLMAdapter``.
* The decoder-only speech-LM adapters (GLM-ASR, Qwen2-Audio, Granite Speech)
  keep language auto-detection off and each implement ``build_sampling_params``
  (duration-scaled ``max_new_tokens`` above a per-model floor) and
  ``build_verbose_response`` (no segments, per-model default language).
* ``build_prompt``: every speech-LM adapter yields a fully formatted ASR prompt
  for any request language, the migrated adapters keep the exact instruction
  their processors used before, decoder-prefix models (Whisper, Qwen3-ASR,
  MiMo-V2-ASR) keep the prompt in the processor, and LFM3 keeps its own text.
* ``render_transcription_prompt``: the audio keeps its position, a template that
  drops structured audio falls back to the inline form, and a prompt without
  audio the loader can find is an error.
"""

import re
import unittest
from types import SimpleNamespace

from sglang.srt.entrypoints.openai.protocol import TranscriptionRequest
from sglang.srt.entrypoints.openai.transcription_adapters import (
    Gemma4Adapter,
    GlmAsrAdapter,
    GraniteSpeechAdapter,
    Lfm3AudioAdapter,
    MiMoV2ASRAdapter,
    Qwen2AudioAdapter,
    Qwen3ASRAdapter,
    Qwen3OmniAdapter,
    SpeechLMAdapter,
    TranscriptionPrompt,
    WhisperAdapter,
    resolve_adapter,
)
from sglang.srt.entrypoints.openai.transcription_adapters.base import _ADAPTER_REGISTRY
from sglang.srt.multimodal.transcription_prompt import render_transcription_prompt
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


# Per-second scaling rate every speech-LM adapter uses for max_new_tokens.
_TOKENS_PER_SECOND = 15

# (arch string, adapter class, expected floor max_new_tokens, expected response language)
# Response language is always None: these adapters neither honor a request-side
# hint nor detect+report a language, so they must not claim one.
_SPEECH_LM_CASES = [
    ("GlmAsrForConditionalGeneration", GlmAsrAdapter, 448, None),
    ("Qwen2AudioForConditionalGeneration", Qwen2AudioAdapter, 448, None),
    ("GraniteSpeechForConditionalGeneration", GraniteSpeechAdapter, 448, None),
]


class TestTranscriptionAdapterResolution(CustomTestCase):
    def test_unknown_architecture_falls_back_to_speech_lm_default(self):
        # The Whisper adapter adds sampling keys only the Whisper processor
        # consumes, so it must not be the default; an unmatched speech LM gets
        # the generic prompt instead.
        self.assertIs(
            type(resolve_adapter(["SomeUnknownForConditionalGeneration"])),
            SpeechLMAdapter,
        )
        self.assertIs(type(resolve_adapter([])), SpeechLMAdapter)
        self.assertIsInstance(
            resolve_adapter(["WhisperForConditionalGeneration"]), WhisperAdapter
        )


class TestSpeechLMAdapterContract(CustomTestCase):
    def _request(self, temperature=0.0, duration=3.0, language=None):
        return TranscriptionRequest(
            model="m",
            temperature=temperature,
            audio_duration_s=duration,
            language=language,
        )

    def test_sampling_params_at_floor_scale_boundary(self):
        # Pin the floor<->scale crossover (max_new_tokens = max(floor,
        # int(duration * rate))). The knee is at floor/rate seconds; bracket it
        # by +/-1s. Just below must stay at the floor; just above must switch to
        # the scaled value. A max()->min() swap or a wrong comparison at the
        # knee would flip one of these and is invisible to the deep-floor (3s)
        # and deep-scaled (600s) cases.
        for _, cls, floor, _ in _SPEECH_LM_CASES:
            knee_s = floor / _TOKENS_PER_SECOND
            below_s = knee_s - 1.0
            above_s = knee_s + 1.0
            with self.subTest(adapter=cls.__name__):
                below = cls().build_sampling_params(self._request(duration=below_s))
                self.assertEqual(below["max_new_tokens"], floor)

                above = cls().build_sampling_params(self._request(duration=above_s))
                self.assertEqual(
                    above["max_new_tokens"], int(above_s * _TOKENS_PER_SECOND)
                )
                self.assertGreater(above["max_new_tokens"], floor)

    def test_verbose_response_does_not_claim_request_language(self):
        # Even when the client sends a language hint, these adapters neither
        # honor nor detect it, so the response must not claim it (guards against
        # re-introducing a misleading echo).
        for _, cls, _, _ in _SPEECH_LM_CASES:
            with self.subTest(adapter=cls.__name__):
                resp = cls().build_verbose_response(
                    self._request(language="fr"), "bonjour", {}, None, None
                )
                self.assertIsNone(resp.language)


def _speech_lm_adapter_classes():
    return sorted(
        {
            cls
            for cls in _ADAPTER_REGISTRY.values()
            if issubclass(cls, SpeechLMAdapter)
            and cls.build_prompt is SpeechLMAdapter.build_prompt
        },
        key=lambda cls: cls.__name__,
    )


class TestTranscriptionPrompt(CustomTestCase):
    def _request(self, language=None, duration=3.0, temperature=0.0):
        return TranscriptionRequest(
            model="m",
            temperature=temperature,
            audio_duration_s=duration,
            language=language,
        )

    def test_every_speech_lm_adapter_formats_its_prompt(self):
        # Unknown or name-less languages fall back to the no-language prompt, and
        # no template placeholder may survive into the model input.
        for cls in _speech_lm_adapter_classes():
            for language in (None, "en", "English", "zh", "yue", "not-a-language"):
                with self.subTest(adapter=cls.__name__, language=language):
                    prompt = cls().build_prompt(
                        self._request(language=language), tokenizer=None
                    )
                    self.assertIsInstance(prompt, TranscriptionPrompt)
                    self.assertTrue(prompt.instruction.strip())
                    self.assertNotIn("{", prompt.instruction)
                    self.assertIn(prompt.content_format, ("parts", "text"))

    def test_decoder_prefix_models_keep_the_prompt_in_the_processor(self):
        for cls in (WhisperAdapter, Qwen3ASRAdapter, MiMoV2ASRAdapter):
            with self.subTest(adapter=cls.__name__):
                self.assertEqual(
                    cls().build_prompt(self._request(language="en"), tokenizer=None), ""
                )

    def test_migrated_adapters_keep_their_processor_prompts(self):
        # These instructions were rendered by the processors before; any change
        # alters the model input, so they must stay byte-identical.
        cases = [
            (
                Qwen2AudioAdapter,
                "Transcribe the audio. Output only the exact transcription, "
                "with no preamble, prefix, commentary, or quotation marks.",
                "parts",
            ),
            (GlmAsrAdapter, "Transcribe the audio.", "parts"),
            (
                GraniteSpeechAdapter,
                "Transcribe the speech into written text. Output only the exact "
                "transcription, with no preamble, commentary, quotation marks, or "
                "explanation.",
                "text",
            ),
        ]
        for cls, instruction, content_format in cases:
            with self.subTest(adapter=cls.__name__):
                prompt = cls().build_prompt(
                    self._request(language="en"), tokenizer=None
                )
                self.assertEqual(
                    prompt,
                    TranscriptionPrompt(
                        instruction=instruction,
                        audio_first=True,
                        system=None,
                        content_format=content_format,
                    ),
                )

    def test_lfm3_keeps_its_own_text_prompt(self):
        # LFM3 subclasses the Qwen2-Audio adapter for sampling and responses, but
        # its "Perform ASR." chat turn must win over the inherited instruction.
        class _Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return "|".join(m["content"] for m in messages)

        prompt = Lfm3AudioAdapter().build_prompt(
            self._request(language="en"), tokenizer=_Tokenizer()
        )
        self.assertEqual(prompt, "Perform ASR in en.|<|audio|>")

    def test_qwen3_omni_names_the_language(self):
        adapter = Qwen3OmniAdapter()
        instruction = lambda lang: (
            adapter.build_prompt(  # noqa: E731
                self._request(language=lang), tokenizer=None
            ).instruction
        )
        self.assertEqual(instruction("en"), "Transcribe the English audio into text.")
        self.assertEqual(
            instruction("English"), "Transcribe the English audio into text."
        )
        self.assertEqual(instruction("zh"), "请将这段中文语音转换为纯文本。")
        self.assertEqual(instruction(None), "Transcribe the audio into text.")
        self.assertEqual(instruction("yue"), "Transcribe the audio into text.")
        resp = adapter.build_verbose_response(
            self._request(language="fr"), "bonjour", {}, None, None
        )
        self.assertEqual(resp.language, "fr")

    def test_verbose_language_is_the_one_the_prompt_names(self):
        # "yue" falls back to the language-neutral instruction, so reporting it
        # would claim a language the model was never told; a Gemma clip over 30 s
        # goes through the chunked response and must not start echoing the hint.
        request = self._request(language="yue")
        resp = Qwen3OmniAdapter().build_verbose_response(request, "x", {}, None, None)
        self.assertIsNone(resp.language)
        resp = Gemma4Adapter().build_verbose_response_chunked(
            self._request(language="fr", duration=65.0), "x", [], [], None, None
        )
        self.assertIsNone(resp.language)

    def test_gemma4_prompt_and_sampling(self):
        adapter = Gemma4Adapter()
        prompt = adapter.build_prompt(self._request(), tokenizer=None)
        self.assertFalse(prompt.audio_first)
        self.assertEqual(prompt.content_format, "parts")
        self.assertTrue(
            prompt.instruction.startswith("Transcribe the following speech")
        )
        # Token 100 is <|channel> in every Gemma 4 tokenizer; opening a thought
        # channel is how the empty-block loop starts.
        self.assertEqual(
            adapter.build_sampling_params(self._request(temperature=0.2)),
            {"temperature": 0.2, "max_new_tokens": 448, "logit_bias": {"100": -100.0}},
        )
        self.assertEqual(adapter.max_audio_clip_s, 30.0)
        self.assertIsNone(SpeechLMAdapter().max_audio_clip_s)

    def test_clip_limited_budget_follows_the_clip(self):
        # A 5-minute upload is sent as 30 s clips that each reuse these params;
        # sizing them from the upload asked 4,500 tokens per clip, which a small
        # context window rejects.
        params = Gemma4Adapter().build_sampling_params(self._request(duration=300.0))
        self.assertEqual(params["max_new_tokens"], 30 * _TOKENS_PER_SECOND)


class TestChunkSeparator(CustomTestCase):
    def test_speech_lm_restores_the_space_a_fresh_turn_drops(self):
        cases = [
            # Seen on LibriSpeech test-other: chunks glued into "andAfter".
            (("Good morning", "everyone"), " "),
            (("and", "After"), " "),
            (("the end.", "Next"), " "),
            (("and so", ", then"), ""),
            (("quoted", "\u201d he said"), ""),
            (("(", "aside"), ""),
            (("trailing ", "space"), ""),
            (("\u4eca\u5929", "\u5929\u6c14"), ""),
            (("\u0e2a\u0e27\u0e31\u0e2a", "\u0e14\u0e35"), ""),
            (("", "first"), ""),
        ]
        adapter = Gemma4Adapter()
        for (left, right), separator in cases:
            with self.subTest(left=left, right=right):
                self.assertEqual(adapter.chunk_separator(left, right), separator)


AUDIO = "<|audio|>"
# dots.note.omni style: the processor names the pad, the loader matches the span.
SPAN = "<|start|><|pad|><|end|>"


def _render(prompt, *, parts_template=None, audio_token=AUDIO, audio_regex=None):
    """Render with stand-in chat templates: an audio part becomes ``SPAN`` when
    the loader matches a span, else the audio token."""
    placeholder = SPAN if audio_regex is not None else AUDIO

    def parts(messages, **_):
        content = messages[-1]["content"]
        return "".join(
            placeholder if part["type"] == "audio" else part["text"] for part in content
        )

    def text(messages, **_):
        return "".join(f"[{m['role']}]{m['content']}" for m in messages)

    return render_transcription_prompt(
        prompt,
        processor=SimpleNamespace(apply_chat_template=parts_template or parts),
        tokenizer=SimpleNamespace(apply_chat_template=text),
        mm_tokens=SimpleNamespace(
            audio_token=audio_token, audio_token_regex=audio_regex
        ),
    )


class TestRenderTranscriptionPrompt(CustomTestCase):
    def test_parts_keep_the_audio_position(self):
        # Gemma 4 reads its instruction before the audio; putting the audio first
        # raised LibriSpeech test-other WER from ~14 to 23-37. The span the loader
        # matches counts as the one placeholder, so the parts render is kept.
        span = re.compile(re.escape(SPAN))
        for audio_first, expected in ((True, SPAN + "Go."), (False, "Go." + SPAN)):
            with self.subTest(audio_first=audio_first):
                prompt = TranscriptionPrompt(
                    "Go.", audio_first=audio_first, content_format="parts"
                )
                self.assertEqual(
                    _render(prompt, audio_token="<|pad|>", audio_regex=span), expected
                )

    def test_text_inlines_the_audio_token(self):
        prompt = TranscriptionPrompt("Go.", system="Be terse.")
        self.assertEqual(_render(prompt), f"[system]Be terse.[user]{AUDIO}Go.")

    def test_template_that_drops_audio_falls_back_to_inline_text(self):
        prompt = TranscriptionPrompt("Go.", content_format="parts")
        drops_audio = lambda messages, **_: "Go."  # noqa: E731
        self.assertEqual(
            _render(prompt, parts_template=drops_audio), f"[user]{AUDIO}Go."
        )

    def test_prompt_without_audio_the_loader_finds_is_an_error(self):
        # Either case would send the request to generation without its audio.
        span = re.compile(re.escape(SPAN))
        for audio_token, audio_regex in ((None, None), ("<|pad|>", span)):
            with self.subTest(audio_token=audio_token):
                with self.assertRaises(ValueError):
                    _render(
                        TranscriptionPrompt("Go."),
                        audio_token=audio_token,
                        audio_regex=audio_regex,
                    )


if __name__ == "__main__":
    unittest.main()
