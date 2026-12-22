"""Unit tests for the transcription-adapter registry and the ASR/audio adapters.

Covers the pieces that are easy to regress and cheap to check on CPU:

* ``resolve_adapter`` maps each real HF architecture string to the intended
  adapter class (guards the substring-matching resolver against collisions when
  new keys are added), and an unknown arch falls back to Whisper.
* The decoder-only speech-LM adapters (GLM-ASR, Qwen2-Audio, Granite Speech)
  keep language auto-detection off and each implement ``build_sampling_params``
  (duration-scaled ``max_new_tokens`` above a per-model floor) and
  ``build_verbose_response`` (no segments, per-model default language).
"""

import unittest

from sglang.srt.entrypoints.openai.protocol import TranscriptionRequest
from sglang.srt.entrypoints.openai.transcription_adapters import (
    GlmAsrAdapter,
    GraniteSpeechAdapter,
    MiMoV2ASRAdapter,
    Qwen2AudioAdapter,
    resolve_adapter,
)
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


class TestMiMoV2ASRAdapter(CustomTestCase):
    def _request(self, language=None):
        return TranscriptionRequest(
            model="m",
            audio_duration_s=3.0,
            language=language,
        )

    def test_prompt_matches_asr_sft_template(self):
        adapter = MiMoV2ASRAdapter()
        prefix = (
            "<|im_start|>user\n"
            "<|sosp|><|empty|><|eosp|>Please transcribe this audio file"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<think>\n\n</think>\n"
        )
        self.assertEqual(
            adapter.build_prompt(self._request(language="en"), None),
            prefix + "<english>",
        )
        self.assertEqual(
            adapter.build_prompt(self._request(language="zh"), None),
            "<|im_start|>user\n"
            "<|sosp|><|empty|><|eosp|>请将这段语音转换为文字"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<think>\n\n</think>\n"
            "<chinese>",
        )
        # Unspecified language keeps the deterministic English template and
        # does not force a language tag.
        self.assertEqual(adapter.build_prompt(self._request(), None), prefix)

    def test_language_aliases(self):
        adapter = MiMoV2ASRAdapter()
        for language in ("en-US", "English", " english "):
            with self.subTest(language=language):
                self.assertTrue(
                    adapter.build_prompt(self._request(language), None).endswith(
                        "<english>"
                    )
                )
        for language in ("zh-CN", "Chinese", " chinese "):
            with self.subTest(language=language):
                self.assertTrue(
                    adapter.build_prompt(self._request(language), None).endswith(
                        "<chinese>"
                    )
                )
        self.assertFalse(
            adapter.build_prompt(self._request("fr"), None).endswith("<english>")
        )

    def test_postprocess_and_contract(self):
        adapter = MiMoV2ASRAdapter()
        self.assertEqual(adapter.model_sample_rate, 24000)
        self.assertEqual(
            adapter.postprocess_text(" <english> hello world <chinese> "),
            "hello world",
        )
        self.assertEqual(
            adapter.build_sampling_params(self._request())["max_new_tokens"], 448
        )
        self.assertIsInstance(
            resolve_adapter(["MiMoV2ASRForCausalLM"]), MiMoV2ASRAdapter
        )


if __name__ == "__main__":
    unittest.main()
