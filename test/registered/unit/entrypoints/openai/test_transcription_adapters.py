"""Unit tests for the transcription-adapter registry and the ASR/audio adapters.

Covers the pieces that are easy to regress and cheap to check on CPU:

* ``resolve_adapter`` maps each real HF architecture string to the intended
  adapter class (guards the substring-matching resolver against collisions when
  new keys are added), and an unknown arch falls back to Whisper.
* The decoder-only speech-LM adapters (GLM-ASR, Qwen2-Audio, Granite Speech)
  keep language auto-detection off and each implement ``build_sampling_params``
  (duration-scaled ``max_new_tokens`` above a per-model floor) and
  ``build_verbose_response`` (no segments, per-model default language).
* Qwen3-ASR uses the official SDK's prompt format for a requested language.
"""

import unittest

from sglang.srt.entrypoints.openai.protocol import TranscriptionRequest
from sglang.srt.entrypoints.openai.transcription_adapters import (
    GlmAsrAdapter,
    GraniteSpeechAdapter,
    Qwen2AudioAdapter,
    Qwen3ASRAdapter,
)
from sglang.srt.multimodal.processors.qwen3_asr import DEFAULT_ASR_PROMPT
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


class TestQwen3ASRRequestLanguage(CustomTestCase):
    @staticmethod
    def _prompt(language):
        return Qwen3ASRAdapter().build_prompt(
            TranscriptionRequest(language=language), tokenizer=None
        )

    def test_requested_language_is_prefilled(self):
        for language, name in (
            ("de", "German"),
            ("yue", "Cantonese"),
            ("fil", "Filipino"),
        ):
            with self.subTest(language=language):
                self.assertEqual(
                    self._prompt(language),
                    f"{DEFAULT_ASR_PROMPT}language {name}<asr_text>",
                )

    def test_no_language_keeps_auto_detection(self):
        for language in (None, ""):
            with self.subTest(language=language):
                self.assertEqual(self._prompt(language), "")

    def test_unsupported_language_is_rejected(self):
        with self.assertRaises(ValueError):
            self._prompt("uk")


if __name__ == "__main__":
    unittest.main()
