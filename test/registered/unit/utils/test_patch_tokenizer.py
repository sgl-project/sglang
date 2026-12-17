import random
import unittest
from collections import namedtuple
from contextlib import contextmanager

from transformers import AutoTokenizer

from sglang.srt.environ import envs
from sglang.srt.utils.kimi_encode_fast import _PATCHED as _KIMI_PATCHED
from sglang.srt.utils.kimi_encode_fast import KimiEncodeFastPatcher
from sglang.srt.utils.patch_tokenizer import (
    _PadPaddingSideShim,
    _SpecialTokensCachePatcher,
    decode_without_hf_kwargs,
    unpatch_tokenizer,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=16, suite="extra-test-cpu-intel")


class TestPatchTokenizerEndToEndTest(unittest.TestCase):
    def test_patched_produces_same_results_as_raw(self):
        tokenizer = _load_tokenizer()
        test_texts = self._generate_test_texts(tokenizer)
        raw_results = self._run_tokenizer_ops(tokenizer, test_texts)

        _SpecialTokensCachePatcher.patch(tokenizer)
        patched_results = self._run_tokenizer_ops(tokenizer, test_texts)
        unpatch_tokenizer(tokenizer)

        self.assertEqual(raw_results, patched_results)

    @classmethod
    def _generate_test_texts(cls, tokenizer):
        special_tokens = tokenizer.all_special_tokens
        return [
            "Hello, world!",
            "This is a longer sentence with multiple words.",
            "Numbers 12345 and symbols !@#$%",
            "    leading and trailing spaces    ",
            "\n\nMultiple\n\nNewlines\n\n",
            *[f"Text with {tok} inside" for tok in special_tokens],
            " ".join(special_tokens),
            *[
                cls._random_text_from_tokens(tokenizer, num_tokens=100)
                for _ in range(5)
            ],
            *[
                cls._random_text_from_tokens(tokenizer, num_tokens=1000)
                for _ in range(3)
            ],
        ]

    @classmethod
    def _random_text_from_tokens(cls, tokenizer, num_tokens):
        token_ids = [
            random.randint(0, tokenizer.vocab_size - 1) for _ in range(num_tokens)
        ]
        return tokenizer.decode(token_ids)

    @classmethod
    def _run_tokenizer_ops(cls, tokenizer, texts):
        encode_results = [tokenizer.encode(t) for t in texts]
        batch_encode_results = tokenizer(texts)["input_ids"]
        return {
            "encode": encode_results,
            "batch_encode": batch_encode_results,
            "decode": [
                tokenizer.decode(ids, skip_special_tokens=True)
                for ids in encode_results
            ],
            "batch_decode": tokenizer.batch_decode(
                encode_results, skip_special_tokens=True
            ),
            "special_tokens": tokenizer.all_special_tokens,
            "special_ids": tokenizer.all_special_ids,
        }


class TestPatchTokenizerUnitTest(unittest.TestCase):
    def test_patch_unpatch_restores_original(self):
        tokenizer = _load_tokenizer()
        cls = type(tokenizer)

        original_ids = _get_class_attr_ids(cls)

        _SpecialTokensCachePatcher.patch(tokenizer)
        self.assertTrue(getattr(cls, "_sglang_special_tokens_patched", False))

        patched_ids = _get_class_attr_ids(cls)
        changed_attrs = [
            name
            for name in original_ids
            if name in patched_ids and patched_ids[name] != original_ids[name]
        ]
        self.assertGreater(len(changed_attrs), 0, "Patch should change some attributes")

        unpatch_tokenizer(tokenizer)
        self.assertFalse(getattr(cls, "_sglang_special_tokens_patched", False))

        restored_ids = _get_class_attr_ids(cls)
        for name in original_ids:
            if name.startswith("_sglang") or name.startswith("_original"):
                continue
            self.assertEqual(
                restored_ids.get(name),
                original_ids[name],
                f"Attribute {name} should be restored to original",
            )

    def test_patch_caches_special_tokens(self):
        with _patched_tokenizer() as tokenizer:
            tokens1 = tokenizer.all_special_tokens
            ids1 = tokenizer.all_special_ids
            tokens2 = tokenizer.all_special_tokens
            ids2 = tokenizer.all_special_ids

            self.assertIs(tokens1, tokens2)
            self.assertIs(ids1, ids2)

    def test_patch_blocks_add_special_tokens(self):
        with _patched_tokenizer() as tokenizer:
            with self.assertRaises(AssertionError) as ctx:
                tokenizer.add_special_tokens({"pad_token": "<pad>"})
            self.assertIn(
                "Cannot modify special tokens after patch", str(ctx.exception)
            )

    def test_patch_blocks_add_tokens_with_special_flag(self):
        with _patched_tokenizer() as tokenizer:
            with self.assertRaises(AssertionError) as ctx:
                tokenizer.add_tokens(["<new>"], special_tokens=True)
            self.assertIn("Cannot add special tokens after patch", str(ctx.exception))

            tokenizer.add_tokens(["<regular>"], special_tokens=False)

    def test_unpatch_clears_cache(self):
        with _patched_tokenizer() as tokenizer:
            _ = tokenizer.all_special_tokens
            _ = tokenizer.all_special_ids
            self.assertTrue(hasattr(tokenizer, "_sglang_cached_special_tokens"))
            self.assertTrue(hasattr(tokenizer, "_sglang_cached_special_ids"))

        self.assertFalse(hasattr(tokenizer, "_sglang_cached_special_tokens"))
        self.assertFalse(hasattr(tokenizer, "_sglang_cached_special_ids"))

    def test_double_patch_is_idempotent(self):
        tokenizer = _load_tokenizer()
        _SpecialTokensCachePatcher.patch(tokenizer)
        _SpecialTokensCachePatcher.patch(tokenizer)

        self.assertTrue(
            getattr(type(tokenizer), "_sglang_special_tokens_patched", False)
        )

        unpatch_tokenizer(tokenizer)

    def test_decode_without_hf_kwargs_uses_native_decode(self):
        tokenizer = _FakeDecodeTokenizer()

        self.assertEqual(
            decode_without_hf_kwargs(tokenizer, [1, 99, 2], True),
            "ab",
        )
        self.assertEqual(
            decode_without_hf_kwargs(tokenizer, [1, 99, 2], False),
            "a<special>b",
        )
        self.assertEqual(tokenizer.decode_calls, [[1, 2], [1, 99, 2]])


class TestPadPaddingSideShimUnitTest(unittest.TestCase):
    def test_patch_unpatch_restores_original(self):
        tokenizer = _FakeStaleTokenizer()
        cls = type(tokenizer)
        original_pad = cls._pad

        _PadPaddingSideShim.patch(tokenizer)
        self.addCleanup(unpatch_tokenizer, tokenizer)
        self.assertTrue(getattr(cls, "_sglang_pad_padding_side_patched", False))
        self.assertIsNot(cls._pad, original_pad)

        unpatch_tokenizer(tokenizer)
        self.assertFalse(getattr(cls, "_sglang_pad_padding_side_patched", False))
        self.assertIs(cls._pad, original_pad)

    def test_double_patch_is_idempotent(self):
        tokenizer = _FakeStaleTokenizer()
        cls = type(tokenizer)

        _PadPaddingSideShim.patch(tokenizer)
        self.addCleanup(unpatch_tokenizer, tokenizer)
        patched_once = cls._pad
        _PadPaddingSideShim.patch(tokenizer)

        self.assertIs(cls._pad, patched_once)
        self.assertTrue(getattr(cls, "_sglang_pad_padding_side_patched", False))

    def test_patch_applies_to_all_instances_of_the_class(self):
        tokenizer_a = _FakeStaleTokenizer(padding_side="left")
        tokenizer_b = _FakeStaleTokenizer(padding_side="right")
        self.assertIs(type(tokenizer_a), type(tokenizer_b))

        _PadPaddingSideShim.patch(tokenizer_a)
        try:
            self.assertTrue(
                getattr(type(tokenizer_b), "_sglang_pad_padding_side_patched", False)
            )

            tokenizer_a._pad({"input_ids": [1]})
            tokenizer_b._pad({"input_ids": [2]})

            self.assertEqual(tokenizer_a.pad_calls[-1][1], "left")
            self.assertEqual(tokenizer_b.pad_calls[-1][1], "right")
        finally:
            unpatch_tokenizer(tokenizer_a)

    def test_per_call_padding_side_override_applied_and_restored(self):
        tokenizer = _FakeStaleTokenizer(padding_side="right")
        _PadPaddingSideShim.patch(tokenizer)
        try:
            tokenizer._pad({"input_ids": [1]}, padding_side="left")
            self.assertEqual(tokenizer.pad_calls[-1][1], "left")
            self.assertEqual(tokenizer.padding_side, "right")
        finally:
            unpatch_tokenizer(tokenizer)

    def test_padding_side_override_matching_default_is_noop(self):
        tokenizer = _FakeStaleTokenizer(padding_side="right")
        _PadPaddingSideShim.patch(tokenizer)
        try:
            tokenizer._pad({"input_ids": [1]}, padding_side="right")
            self.assertEqual(tokenizer.pad_calls[-1][1], "right")
            self.assertEqual(tokenizer.padding_side, "right")
        finally:
            unpatch_tokenizer(tokenizer)

    def test_none_padding_side_passes_through(self):
        tokenizer = _FakeStaleTokenizer(padding_side="right")
        _PadPaddingSideShim.patch(tokenizer)
        try:
            tokenizer._pad({"input_ids": [1]})
            self.assertEqual(tokenizer.pad_calls[-1][1], "right")
        finally:
            unpatch_tokenizer(tokenizer)

    def test_padding_side_restored_after_pad_raises(self):
        tokenizer = _FakeRaisingTokenizer(padding_side="right")
        _PadPaddingSideShim.patch(tokenizer)
        try:
            with self.assertRaises(RuntimeError):
                tokenizer._pad(padding_side="left")
            self.assertEqual(tokenizer.padding_side, "right")
        finally:
            unpatch_tokenizer(tokenizer)


class TestKimiEncodeFastPatcherUnitTest(unittest.TestCase):
    """The segment cache and the run check must return exactly the token ids of
    the reference encoder, including for runs the encoder must split."""

    MAX_RUN = 25_000

    def _conversation(self, turns):
        long_word = "w" * (self.MAX_RUN + 7)
        # U+3000 is whitespace to both str.isspace() and re's \s.
        long_space = "\u3000" * (self.MAX_RUN + 3)
        segments = [_Segment("<|system|>", True), _Segment("Be brief.", False)]
        for turn in range(turns):
            segments += [
                _Segment("<|user|>", True),
                # The same text as plain user text: the cache key must keep
                # allow_special apart, or this would get the control-token id.
                _Segment("<|user|>", False),
                _Segment(f"question {turn} <|user|> literal", False),
                _Segment(f"x{long_word}y" if turn == 1 else "short", False),
                _Segment(f"a{long_space}b" if turn == 2 else "\n\t ", False),
                _Segment("<|assistant|>", True),
            ]
        return segments

    def test_cached_encoding_matches_reference_ids(self):
        tokenizer = _new_fake_kimi_tokenizer()
        conversations = [self._conversation(turns) for turns in range(1, 5)]
        reference = [tokenizer._encode_chat_segments(c) for c in conversations]

        # A small budget: the long segments skip the cache, the rest evict.
        budget = 64
        KimiEncodeFastPatcher.patch(tokenizer, max_chars=budget)
        self.addCleanup(KimiEncodeFastPatcher.unpatch, tokenizer)
        for _ in range(2):
            patched = [tokenizer._encode_chat_segments(c) for c in conversations]
            self.assertEqual(patched, reference)

        cache = KimiEncodeFastPatcher.segment_cache(tokenizer)
        self.assertGreater(cache.stats()["hits"], 0)
        self.assertLessEqual(cache.chars, budget)

    def test_unpatch_restores_the_class(self):
        tokenizer = _new_fake_kimi_tokenizer()
        cls = type(tokenizer)
        original = dict(vars(cls))

        KimiEncodeFastPatcher.patch(tokenizer, max_chars=64)
        self.assertIn(cls, _KIMI_PATCHED)
        KimiEncodeFastPatcher.unpatch(tokenizer)

        self.assertNotIn(cls, _KIMI_PATCHED)
        self.assertEqual(dict(vars(cls)), original)

    def test_unset_budget_keeps_the_reference_encoder(self):
        tokenizer = _new_fake_kimi_tokenizer()
        cls = type(tokenizer)
        original = cls._encode_chat_segments

        with envs.SGLANG_KIMI_ENCODE_CACHE_MAX_CHARS.override(0):
            KimiEncodeFastPatcher.patch(tokenizer)

        self.assertIs(cls._encode_chat_segments, original)
        self.assertNotIn(cls, _KIMI_PATCHED)

    def test_instance_level_encoder_skips_the_class_patch(self):
        # fastokens' Kimi path sets _encode_chat_segments on the instance,
        # which hides any class-level patch.
        tokenizer = _new_fake_kimi_tokenizer()
        cls = type(tokenizer)
        tokenizer._encode_chat_segments = lambda segments: []

        KimiEncodeFastPatcher.patch(tokenizer, max_chars=64)

        self.assertNotIn(cls, _KIMI_PATCHED)


_Segment = namedtuple("_Segment", ["text", "allow_special"])


def _new_fake_kimi_tokenizer():
    """A fresh class each call: the patch is class-level. Ids depend on the
    run split, so an unsplit long run changes them."""

    class _FakeKimiTokenizer:
        _SPECIAL = {"<|system|>": 1, "<|user|>": 2, "<|assistant|>": 3}

        @staticmethod
        def _split_whitespaces_or_nonwhitespaces(s, max_consecutive_slice_len):
            start = run = 0
            for i, ch in enumerate(s):
                if i and ch.isspace() == s[i - 1].isspace():
                    run += 1
                else:
                    run = 1
                if run > max_consecutive_slice_len:
                    yield s[start:i]
                    start, run = i, 1
            yield s[start:]

        def _encode_text_piece(self, text, allow_special_tokens):
            if allow_special_tokens and text in self._SPECIAL:
                return [self._SPECIAL[text]]
            ids = []
            for piece in self._split_whitespaces_or_nonwhitespaces(
                text, TestKimiEncodeFastPatcherUnitTest.MAX_RUN
            ):
                ids.append(0)  # piece boundary
                ids.extend(ord(ch) + 16 for ch in piece[:8])
                ids.append(len(piece))
            return ids

        def _encode_chat_segments(self, segments):
            ids = []
            for segment in segments:
                ids.extend(
                    self._encode_text_piece(
                        segment.text, allow_special_tokens=segment.allow_special
                    )
                )
            return ids

    return _FakeKimiTokenizer()


class _FakeStaleTokenizer:
    """Stand-in for a custom remote-code tokenizer whose _pad() predates
    transformers forwarding padding_side -- no padding_side param, no **kwargs."""

    def __init__(self, padding_side="right"):
        self.padding_side = padding_side
        self.pad_calls = []

    def _pad(self, encoded_inputs, max_length=None):
        self.pad_calls.append((encoded_inputs, self.padding_side))
        return encoded_inputs


class _FakeRaisingTokenizer:
    def __init__(self, padding_side="right"):
        self.padding_side = padding_side

    def _pad(self, *args, **kwargs):
        raise RuntimeError("boom")


def _get_class_attr_ids(cls):
    return {
        n: id(v.fget if isinstance(v, property) else v) for n, v in vars(cls).items()
    }


def _load_tokenizer():
    # The slowness is mainly observed in Kimi
    return AutoTokenizer.from_pretrained(
        "nvidia/Kimi-K2-Thinking-NVFP4", trust_remote_code=True
    )


@contextmanager
def _patched_tokenizer():
    tokenizer = _load_tokenizer()
    _SpecialTokensCachePatcher.patch(tokenizer)
    try:
        yield tokenizer
    finally:
        unpatch_tokenizer(tokenizer)


class _FakeDecodeTokenizer:
    all_special_ids_set = {99}

    def __init__(self):
        self.decode_calls = []

    def decode(self, token_ids):
        token_ids = list(token_ids)
        self.decode_calls.append(token_ids)
        token_text = {1: "a", 2: "b", 99: "<special>"}
        return "".join(token_text[token_id] for token_id in token_ids)


if __name__ == "__main__":
    unittest.main()
