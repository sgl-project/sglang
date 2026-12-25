"""Unit tests for the Whisper transcription adapter.

Focused on ``WhisperAdapter.parse_fused_output`` — a pure static method
that parses the fused auto-detect output into ``(language, user_visible_text)``.
``visible=None`` means "forced prefix not yet locatable; streaming callers
should keep buffering, non-streaming callers should fall back to a
best-effort scrub".
"""

import unittest

from sglang.srt.entrypoints.openai.protocol import TranscriptionRequest
from sglang.srt.entrypoints.openai.transcription_adapters.whisper import (
    WhisperAdapter,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestWhisperParseFusedOutput(CustomTestCase):
    """parse_fused_output: (language, visible) where visible=None means defer."""

    def test_missing_language_prefix_defers(self):
        # Partial prefix or raw untagged text — streaming callers should
        # keep buffering; non-streaming callers fall back to best-effort.
        self.assertEqual(
            WhisperAdapter.parse_fused_output("raw untagged output"), (None, None)
        )
        self.assertEqual(WhisperAdapter.parse_fused_output(""), (None, None))

    def test_missing_sentinel_defers(self):
        # Reviewer's repro: <|zh|> Hi — language tag in but no sentinel.
        self.assertEqual(WhisperAdapter.parse_fused_output("<|zh|> Hi"), (None, None))

    def test_truncated_after_transcribe_defers(self):
        self.assertEqual(
            WhisperAdapter.parse_fused_output("<|en|><|transcribe|>"), (None, None)
        )

    def test_unsupported_language_code_defers(self):
        # FSM regex only allows ISO639_1_SUPPORTED_LANGS. A bypassed-FSM
        # <|xx|> must not leak through as a valid detection.
        self.assertEqual(
            WhisperAdapter.parse_fused_output("<|xx|><|transcribe|><|notimestamps|>hi"),
            (None, None),
        )

    def test_malformed_prefix_without_transcribe_defers(self):
        # The parse must match the exact 3-token forced prefix, not
        # "lang tag + sentinel somewhere". A bypassed-FSM string that
        # skips <|transcribe|> must not parse as a valid detection.
        self.assertEqual(
            WhisperAdapter.parse_fused_output("<|en|>junk<|notimestamps|>text"),
            (None, None),
        )
        self.assertEqual(
            WhisperAdapter.parse_fused_output("<|en|><|0.00|> text"),
            (None, None),
        )

    def test_sentinel_in_but_whitespace_only_returns_empty_visible(self):
        # Prefix arrived at a chunk boundary before the first word. The
        # .strip() collapses to "" so streaming callers see no delta yet;
        # the language is still reported as soon as the sentinel lands.
        self.assertEqual(
            WhisperAdapter.parse_fused_output("<|en|><|transcribe|><|notimestamps|>"),
            ("en", ""),
        )
        self.assertEqual(
            WhisperAdapter.parse_fused_output("<|en|><|transcribe|><|notimestamps|>  "),
            ("en", ""),
        )

    def test_visible_grows_monotonically_across_snapshots(self):
        # Streaming property: cumulative text produces cumulative visible.
        snapshots = [
            "<|en|><|transcribe|>",
            "<|en|><|transcribe|><|notimestamps|>",
            "<|en|><|transcribe|><|notimestamps|> Hello",
            "<|en|><|transcribe|><|notimestamps|> Hello world",
            "<|en|><|transcribe|><|notimestamps|> Hello world<|endoftext|>",
        ]
        visibles = [WhisperAdapter.parse_fused_output(s)[1] for s in snapshots]
        # (None, "", "Hello", "Hello world", "Hello world")
        self.assertEqual(visibles, [None, "", "Hello", "Hello world", "Hello world"])
        # Every non-None entry is a prefix of the next non-None entry.
        real = [v for v in visibles if v is not None]
        for a, b in zip(real, real[1:]):
            self.assertTrue(b.startswith(a), f"monotonicity broken: {a!r} -> {b!r}")


class TestWhisperLangTokenCoverage(CustomTestCase):
    """The FSM regex must cover every Whisper language token, not just the
    narrower ISO639_1_SUPPORTED_LANGS set used for input validation."""

    def test_autodetect_codes_round_trip_through_input_validator(self):
        # A code returned by fused autodetect must be accepted as
        # ``language=`` on a follow-up request. Before the fix,
        # ``normalize_language_to_code("yue")`` raised ValueError even
        # though verbose_json could report ``"yue"`` from the same server.
        from sglang.srt.multimodal.processors.whisper import (
            normalize_language_to_code,
        )

        for code in ("yue", "haw", "jw", "ba", "su", "tt"):
            with self.subTest(lang=code):
                self.assertEqual(normalize_language_to_code(code), code)

    def test_unknown_language_token_id_raises_clean_error(self):
        # Some Whisper codes (yue, v3-only) aren't in older checkpoints'
        # vocabs. The explicit-language path must raise a clean ValueError
        # in that case instead of silently feeding the unk token into the
        # decoder and producing garbage. Mocks cover both "returns None"
        # and "returns unk_token_id" tokenizer behaviors.
        from unittest.mock import Mock

        from sglang.srt.multimodal.processors.whisper import WhisperProcessor

        proc = WhisperProcessor.__new__(WhisperProcessor)
        # Tokenizer where <|yue|> is not in the vocab → returns unk_id.
        tok = Mock()
        tok.convert_tokens_to_ids = Mock(return_value=100)  # arbitrary unk
        tok.unk_token_id = 100
        proc._tokenizer = tok
        with self.assertRaises(ValueError) as ctx:
            proc._get_language_token_id("yue")
        self.assertIn("yue", str(ctx.exception))

        # Known code (English) on the same tokenizer still works.
        tok.convert_tokens_to_ids = Mock(return_value=50259)  # <|en|>
        self.assertEqual(proc._get_language_token_id("en"), 50259)

        # Some tokenizers return None for unknown tokens instead of unk_id.
        tok2 = Mock()
        tok2.convert_tokens_to_ids = Mock(return_value=None)
        tok2.unk_token_id = 100
        proc._tokenizer = tok2
        with self.assertRaises(ValueError):
            proc._get_language_token_id("yue")


class TestWhisperTranscriptionPrompt(CustomTestCase):
    def test_context_keeps_recent_text_and_reserves_generation_space(self):
        import io

        import numpy as np
        import soundfile as sf
        from transformers import WhisperConfig, WhisperFeatureExtractor
        from transformers import WhisperProcessor as HFWhisperProcessor
        from transformers import WhisperTokenizer

        from sglang.srt.managers.io_struct import GenerateReqInput
        from sglang.srt.multimodal.processors.whisper import WhisperProcessor
        from sglang.srt.utils import get_or_create_event_loop

        special = [
            "<|startofprev|>",
            "<|startoftranscript|>",
            "<|en|>",
            "<|transcribe|>",
            "<|notimestamps|>",
        ]
        vocab = {
            token: i
            for i, token in enumerate(
                ["Ġ", "a", "b", "c", "d", "e", "<|endoftext|>", *special]
            )
        }
        tokenizer = WhisperTokenizer(
            vocab=vocab, merges=[], extra_special_tokens=special
        )
        processor = WhisperProcessor.__new__(WhisperProcessor)
        processor._tokenizer = tokenizer
        processor._processor = HFWhisperProcessor(WhisperFeatureExtractor(), tokenizer)
        processor.hf_config = WhisperConfig(
            max_target_positions=12, decoder_start_token_id=vocab[special[1]]
        )
        audio = io.BytesIO()
        sf.write(audio, np.zeros(1600), 16000, format="WAV")
        for fused, initial_budget, expected_budget in [(False, 12, 2), (True, 3, 3)]:
            with self.subTest(fused=fused):
                params = {
                    "transcription_prompt": "edcba abcde",
                    "max_new_tokens": initial_budget,
                }
                if fused:
                    params["_detect_language"] = True
                request = GenerateReqInput(text="", sampling_params=params)
                output = get_or_create_event_loop().run_until_complete(
                    processor.process_mm_data_async(
                        None, [audio.getvalue()], "", request
                    )
                )
                tail = special[1:2] if fused else special[1:]
                self.assertEqual(
                    output.input_ids, [vocab[t] for t in [special[0], *"abcde", *tail]]
                )
                self.assertEqual(params, {"max_new_tokens": expected_budget})


class TestWhisperStripSpecialTokens(CustomTestCase):
    """Fallback scrub used when parse_fused_output defers."""

    def test_preserves_spoken_angle_bracket_sequences(self):
        # The scrub must only remove actual Whisper special-token literals
        # (lang / control / <|X.XX|> timestamps), not arbitrary ``<|...|>``
        # patterns that can appear in transcribed speech (someone reading a
        # token name aloud, an AI-safety demo, code dictation, etc.).
        self.assertEqual(
            WhisperAdapter.strip_special_tokens("the token <|foo|> is unused"),
            "the token <|foo|> is unused",
        )
        # Real specials still scrubbed even when interleaved with bogus ones.
        self.assertEqual(
            WhisperAdapter.strip_special_tokens(
                "<|en|>hello <|foo|> world<|endoftext|>"
            ),
            "hello <|foo|> world",
        )


class _FakeTokenizer:
    """Decodes token ids to a deterministic placeholder string."""

    eos_token_id = 50257

    def decode(self, ids, skip_special_tokens=True):
        return " " + " ".join(f"tok{i}" for i in ids)


class TestWhisperChunkedVerboseResponse(CustomTestCase):
    """build_verbose_response_chunked for audio split into >30 s chunks.

    Whisper timestamp tokens are relative to each chunk's own 30 s window,
    so every chunk's segments must be shifted by the chunk's start offset
    in the original audio and segment ids must keep counting across chunks.
    """

    TS = WhisperAdapter.TIMESTAMP_BASE_TOKEN_ID  # <|0.00|>

    def test_segments_offset_by_chunk_start(self):
        request = TranscriptionRequest(
            model="whisper", language="en", audio_duration_s=57.06
        )
        from sglang.srt.entrypoints.openai.protocol import TranscriptionUsage

        usage = TranscriptionUsage(seconds=58)
        rets = [
            # chunk 0: one closed segment [0.00 → 5.00]
            {"output_ids": [100, 101, self.TS + 250]},
            # chunk 1: closed segment [0.00 → 2.00] + trailing unclosed text
            {"output_ids": [200, self.TS + 100, 300]},
        ]
        resp = WhisperAdapter().build_verbose_response_chunked(
            request, "你好世界", rets, [0.0, 29.3], _FakeTokenizer(), usage
        )

        self.assertEqual(resp.language, "en")
        self.assertEqual(resp.duration, 57.06)
        self.assertEqual(resp.text, "你好世界")
        self.assertEqual([s.id for s in resp.segments], [0, 1, 2])
        self.assertEqual(
            [(s.start, s.end) for s in resp.segments],
            [(0.0, 5.0), (29.3, 31.3), (31.3, 31.3)],
        )

    def test_single_chunk_at_zero_offset_matches_unchunked(self):
        request = TranscriptionRequest(
            model="whisper", language="en", audio_duration_s=10.0
        )
        from sglang.srt.entrypoints.openai.protocol import TranscriptionUsage

        usage = TranscriptionUsage(seconds=10)
        output_ids = [100, self.TS + 50]
        text, segments = WhisperAdapter._parse_segments(output_ids, _FakeTokenizer())
        chunked = WhisperAdapter().build_verbose_response_chunked(
            request,
            text,
            [{"output_ids": output_ids}],
            [0.0],
            _FakeTokenizer(),
            usage,
        )
        self.assertEqual(chunked.text, text)
        self.assertEqual(
            [(s.id, s.start, s.end) for s in chunked.segments],
            [(s.id, s.start, s.end) for s in segments],
        )


if __name__ == "__main__":
    unittest.main()
