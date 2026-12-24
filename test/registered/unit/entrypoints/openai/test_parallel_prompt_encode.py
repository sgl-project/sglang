"""Chunked prompt encoding must produce the ids the single encode produces.

`parallel_prompt_encode` cuts a rendered prompt and sends the pieces through
`backend.encode_batch`, so its whole contract is that the concatenated ids are
identical to `tokenizer.encode(text, **encode_kwargs)` — an off-by-one cut
point is not a crash, it is a silently different prompt. These cases pin the
identity on a ByteLevel-BPE tokenizer built in memory with the exact
Split-regex + ByteLevel + BPE pipeline the intra-gap cuts were verified for,
and pin the refusals: every tokenizer configuration outside that pipeline, and
every gate, must reach the original encode instead.

The tests never assert that the rayon pool actually ran the chunks in
parallel. The helper probes for a serial `encode_batch` once and then uses its
own threads, which is a correctness-preserving decision a CPU runner is free to
make; `_parallel_ok` is pinned per test so the id comparisons do not depend on
it.
"""

import os
import random
import sys
import threading
import time
import unittest
import unittest.mock
import weakref
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import pytest
from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)
from transformers import PreTrainedTokenizerFast

from sglang.srt.entrypoints.openai import parallel_prompt_encode as ppe
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

try:
    from fastokens._compat import _TokenizerShim
except ImportError:
    _TokenizerShim = None

register_cpu_ci(est_time=17, suite="base-a-test-cpu")

_TRAIN_CORPUS = [
    "the quick brown fox jumps over the lazy dog",
    "hello world, this is a test of the tokenizer",
    "def main(argv):\n    return 0\n",
    "it's they're I'm we'll you'd she's",
    "中文文本 日本語 한국어 émigré naïve Ωmega",
    "numbers 123 4567 89 1,234.56 <tag/> [bracket]",
]
_ALL_KWARGS = ({}, {"add_special_tokens": True}, {"add_special_tokens": False})
_SPECIALS = [
    "<|user|>",
    "<|assistant|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "[gMASK]",
    "<sop>",
    "/nothink",
]


@lru_cache(maxsize=1)
def _safe_backend_json():
    """A GLM / Llama-3 shaped backend: the pipeline `_intra_cut_pattern` accepts.

    Only the pre-tokenizer pipeline and the model type decide which cut points
    the helper takes, so a 900-token vocabulary exercises the same code path a
    real checkpoint does. The ByteLevel alphabet is seeded explicitly so every
    byte of the test corpus has a token and nothing is silently dropped.
    """
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(ppe._INTRA_SPLIT_REGEX), behavior="isolated", invert=False
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        _TRAIN_CORPUS * 20,
        trainers.BpeTrainer(
            vocab_size=900,
            show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=[],
        ),
    )
    backend.add_tokens(
        [AddedToken(t, normalized=False, special=True) for t in _SPECIALS]
    )
    return backend.to_str()


def _tokenizer(mutate=None, **kwargs):
    backend = Tokenizer.from_str(_safe_backend_json())
    if mutate is not None:
        mutate(backend)
    return PreTrainedTokenizerFast(tokenizer_object=backend, **kwargs)


def _chunk_ids(tokenizer, text, all_cuts=False):
    """Encode `text` chunk by chunk, the way the helper splits it.

    Each chunk goes through the backend on this thread, so the comparison is
    the plan's cut points against a single encode — not `encode_batch`'s
    threading.
    """
    backend, _, pattern, npattern, intra = ppe._plan_for(tokenizer)
    if all_cuts:
        # Target size 1: take every candidate cut point, not one per 2 KiB.
        with unittest.mock.patch.object(ppe, "_MIN_CHUNK_CHARS", 1):
            chunks = ppe.split_prompt(
                text, pattern, npattern, intra, max_chunks=1 << 30
            )
    else:
        chunks = ppe.split_prompt(text, pattern, npattern, intra)
    ids = []
    for chunk in chunks:
        ids.extend(backend.encode(chunk, add_special_tokens=False).ids)
    return ids, chunks


_EDGE_TEXTS = [
    "",
    "a",
    " ",
    "\n",
    "abc def",
    "no specials at all\nline two\r\nline3 foo",
    "<|user|>",
    "<|user|><|assistant|>",
    "<|user|>x<|assistant|>",
    "<|user|> hello world",
    "hello world <|assistant|>",
    "[gMASK]<sop><|user|>\nhi<|assistant|>\n<think>reasoning</think>answer",
    "/nothinking",
    "/nothinker",
    "<think",
    "think>",
    "<<think>>",
    "中文文本，没有空格。日本語のテキスト 한국어",
    "emoji 🙂🙃 x 👩‍👩‍👧 é é \u200b x",
    "tabs\tand  double  spaces\n\n\nX\n \nY \n  Z",
    "it's they're I'M we'll 'd x's",
    "\r\nA\rB\n\rC",
    "123456789 abc123def 1,234.56",
    "word Line Para",
    "Ωmega ΣΙΓΜΑ ßtraße İi",
    "a" * 5000 + " b",
    "x y\n" * 3000,
]


class _EncodeCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        # `_plans` and `_parallel_ok` are process-wide and sticky: a plan
        # cached for a mutated tokenizer, or a probe that fell back, would
        # leak into whatever case runs next.
        self.addCleanup(setattr, ppe, "_plans", ppe._plans)
        ppe._plans = weakref.WeakKeyDictionary()
        self.addCleanup(setattr, ppe, "_parallel_ok", ppe._parallel_ok)
        self.addCleanup(setattr, ppe, "_threads", ppe._threads)
        ppe._parallel_ok = True

    def _set_min_chars(self, value):
        override = envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.override(value)
        override.__enter__()
        self.addCleanup(override.__exit__, None, None, None)

    def _no_min_chars(self):
        self._set_min_chars(0)

    def _assert_matches_encode(self, tokenizer, text, kwargs_variants=_ALL_KWARGS):
        for encode_kwargs in kwargs_variants:
            self.assertEqual(
                ppe.parallel_prompt_encode(tokenizer, text, encode_kwargs),
                tokenizer.encode(text, **encode_kwargs),
                f"{encode_kwargs} on {text[:60]!r}",
            )


class TestSafePipelineIdsAreIdentical(_EncodeCase):
    def setUp(self):
        super().setUp()
        self._no_min_chars()
        self.tokenizer = _tokenizer()

    def test_edge_cases_encode_the_same_at_every_cut_point(self):
        texts = list(_EDGE_TEXTS)
        for text in _EDGE_TEXTS:
            texts += [
                "<think>" + text,
                text + "</think>",
                "<think>" + text + "</think>",
            ]
        for text in texts:
            reference = self.tokenizer.encode(text)
            self.assertEqual(
                _chunk_ids(self.tokenizer, text, all_cuts=True)[0], reference
            )
            self._assert_matches_encode(self.tokenizer, text)

    def _run_probe(self, thread_cpu):
        ppe._parallel_ok = None
        text = "hello world, this is a test\n" * 4000
        with (
            unittest.mock.patch.dict(os.environ),
            unittest.mock.patch.object(
                ppe.time, "perf_counter", side_effect=(1.0, 1.01)
            ),
            unittest.mock.patch.object(
                ppe.time, "thread_time", side_effect=(1.0, 1.0 + thread_cpu)
            ),
        ):
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
            ppe.parallel_prompt_encode(self.tokenizer, text, {})
        return ppe._parallel_ok

    def test_a_caller_that_does_the_encoding_itself_means_no_rayon(self):
        self.assertIs(self._run_probe(thread_cpu=0.0095), False)
        self.assertIs(self._run_probe(thread_cpu=0.0005), True)

    def test_concurrent_requests_all_use_our_threads_when_the_pool_is_off(self):
        ppe._parallel_ok = ppe._threads = None
        backend, seen = self.tokenizer._tokenizer, set()

        class Backend:
            def encode_batch(self, chunks, **kwargs):
                seen.add(threading.current_thread().name)
                return backend.encode_batch(chunks, **kwargs)

        chunks = [f"hello world {i} " * 300 for i in range(40)]
        expected = [
            e.ids for e in backend.encode_batch(chunks, add_special_tokens=False)
        ]
        with (
            unittest.mock.patch.dict(os.environ, TOKENIZERS_PARALLELISM="false"),
            ThreadPoolExecutor(6, thread_name_prefix="request") as requests,
        ):
            encodes = [
                requests.submit(ppe._encode_batch_ids, Backend(), chunks)
                for _ in range(24)
            ]
            for encode in encodes:
                self.assertEqual(encode.result(), expected)
        self.assertTrue(all(name.startswith("prompt-encode") for name in seen), seen)

    def test_without_rayon_a_long_prompt_is_shared_among_threads(self):
        ppe._parallel_ok = False
        backend, seen = self.tokenizer._tokenizer, set()

        class Backend:
            def encode_batch(self, chunks, **kwargs):
                seen.add(threading.current_thread().name)
                time.sleep(0.01)
                return backend.encode_batch(chunks, **kwargs)

        chunks = [f"hello world {i} " * 300 for i in range(40)] + ["", "tail"]
        self.assertEqual(
            ppe._encode_batch_ids(Backend(), chunks),
            [e.ids for e in backend.encode_batch(chunks, add_special_tokens=False)],
        )
        self.assertGreater(len(seen), 1)
        self.assertNotIn(threading.current_thread().name, seen)
        self._assert_matches_encode(self.tokenizer, "<think>".join(chunks))

    def test_a_fork_drops_the_threads_and_the_measurement(self):
        ppe._parallel_ok, ppe._threads = False, object()
        self.addCleanup(setattr, ppe, "_parallel_pid", ppe._parallel_pid)
        ppe._parallel_pid = -1
        self._assert_matches_encode(self.tokenizer, "hello world " * 900, ({},))
        self.assertIsNone(ppe._threads)
        self.assertIsNot(ppe._parallel_ok, False)


def _o200k_backend(backend, **kwargs):
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(kwargs.get("pattern", ppe._O200K_SPLIT_REGEX)),
                behavior=kwargs.get("behavior", "removed"),
                invert=kwargs.get("invert", True),
            ),
            pre_tokenizers.ByteLevel(
                add_prefix_space=kwargs.get("prefix", False),
                use_regex=kwargs.get("regex", False),
            ),
        ]
    )


class TestNFCWordCuts(_EncodeCase):
    def setUp(self):
        super().setUp()
        self._no_min_chars()

    def test_every_cut_matches_single_encode(self):
        def configure(backend):
            _o200k_backend(backend)
            # A raw added token can cover a would-be word boundary.
            backend.add_tokens(
                [AddedToken(t, normalized=False) for t in ("go now", "go now!")]
            )

        tokenizer = _tokenizer(configure)
        self.assertIs(ppe._plan_for(tokenizer)[4], ppe._O200K_CUT)
        self.assertEqual(
            _chunk_ids(tokenizer, "go now!\nHello world", all_cuts=True)[1],
            ["go now!", "\n", "Hello", " world"],
        )
        rng = random.Random(9)
        atoms = [
            "I'm",
            " they'd",
            " O'NEILL",
            "foo BAR",
            "a e\u0301",
            "a fo\u0308",
            "cafe\u0301",
            "go now!",
            "go now",
            "，中文",
            " 1234",
            "🤗",
            "β",
            " \r\n",
            "a!!/\n/",
            "\nNext",
            "\t\r\nWord",
            "  \n",
            "\u0301",
            "\u1100\u1161",
            "\u200b",
            "<|user|>",
            "<think>",
            "\x00",
        ]
        texts = list(_EDGE_TEXTS)
        texts.extend("".join(rng.choices(atoms, k=36)) for _ in range(300))
        for text in texts:
            self.assertEqual(
                _chunk_ids(tokenizer, text, all_cuts=True)[0],
                tokenizer.encode(text, add_special_tokens=False),
            )

    def test_unverified_pipelines_still_cut_only_at_raw_tokens(self):
        variants = [
            {"behavior": "isolated"},
            {"invert": False},
            {"prefix": True},
            {"regex": True},
            {"pattern": ppe._INTRA_SPLIT_REGEX},
        ]
        for options in variants:
            with self.subTest(options):
                tokenizer = _tokenizer(lambda b: _o200k_backend(b, **options))
                self.assertIsNone(ppe._plan_for(tokenizer)[4])

        def normalized(backend):
            backend.add_tokens([AddedToken("café now", normalized=True)])

        for mutate in (
            normalized,
            lambda b: setattr(b, "normalizer", normalizers.NFKC()),
            lambda b: setattr(b.model, "dropout", 0.1),
        ):

            def configure(backend, mutate=mutate):
                _o200k_backend(backend)
                mutate(backend)

            tokenizer = _tokenizer(configure)
            self.assertIsNone(ppe._plan_for(tokenizer)[4])
            text = "cafe\u0301 now see this\nnext turn"
            self.assertEqual(_chunk_ids(tokenizer, text, all_cuts=True)[1], [text])

    def test_cache_reuses_prefix_inside_one_long_turn(self):
        tokenizer = _tokenizer(_o200k_backend)
        encoder = ppe._segment_encoder_for(tokenizer)
        text = "hello world, it's fine\r\nAnother line. " * 1100
        with (
            envs.SGLANG_RENDERED_PROMPT_CACHE_TOKENS.override(1 << 20),
            unittest.mock.patch.object(ppe, "_parallel_ok", False),
            unittest.mock.patch.object(
                encoder, "_encode", wraps=encoder._encode
            ) as enc,
        ):
            self._assert_matches_encode(tokenizer, text)
            self.assertEqual(enc.call_count, 1)
            self.assertGreater(len(encoder.cache), 1)
            self._assert_matches_encode(tokenizer, text + "new words")
            self.assertEqual(enc.call_count, 2)
            self.assertLess(sum(map(len, enc.call_args.args[0])), 4096)


def _post_processor_adds_bos(backend):
    backend.post_processor = processors.TemplateProcessing(
        single="<think> $A",
        special_tokens=[("<think>", backend.token_to_id("<think>"))],
    )


def _post_processor_duplicates_sequence(backend):
    backend.post_processor = processors.TemplateProcessing(
        single="$A $A", special_tokens=[]
    )


def _post_processor_sequence(backend, duplicate=False):
    template = "$A $A" if duplicate else "<think> $A"
    backend.post_processor = processors.Sequence(
        [
            processors.ByteLevel(),
            processors.TemplateProcessing(
                single=template,
                special_tokens=[("<think>", backend.token_to_id("<think>"))],
            ),
        ]
    )


def _fastokens_tokenizer():
    tok = _tokenizer(_post_processor_adds_bos)
    tok._tokenizer = _TokenizerShim(tok._tokenizer.to_str())
    return tok


class TestUnsafeTokenizersFallBack(_EncodeCase):
    def setUp(self):
        super().setUp()
        self._no_min_chars()
        self.text = (
            "<think>Hello NORM world\nsecond line, it's fine </think> tail " * 200
        )

    def _assert_original_encode(self, tokenizer, kwargs_variants=_ALL_KWARGS):
        with unittest.mock.patch.object(
            ppe, "split_prompt", side_effect=AssertionError("chunked path taken")
        ):
            self._assert_matches_encode(tokenizer, self.text, kwargs_variants)

    def test_a_post_processor_that_adds_specials_falls_back_when_asked_for_them(self):
        tokenizer = _tokenizer(_post_processor_adds_bos)
        plan = ppe._plan_for(tokenizer)
        self.assertIsNotNone(plan)
        self.assertEqual(plan[1], 1)
        with unittest.mock.patch.object(
            ppe, "split_prompt", side_effect=AssertionError("chunked path taken")
        ):
            for encode_kwargs in ({}, {"add_special_tokens": True}):
                self.assertEqual(
                    ppe.parallel_prompt_encode(tokenizer, self.text, encode_kwargs),
                    tokenizer.encode(self.text, **encode_kwargs),
                )
        # Asked not to add them, the chunked path is exact again.
        encode_kwargs = {"add_special_tokens": False}
        self.assertEqual(
            ppe.parallel_prompt_encode(tokenizer, self.text, encode_kwargs),
            tokenizer.encode(self.text, **encode_kwargs),
        )
        self.assertEqual(
            _chunk_ids(tokenizer, self.text, all_cuts=True)[0],
            tokenizer.encode(self.text, add_special_tokens=False),
        )

    def test_a_post_processor_that_duplicates_ids_falls_back(self):
        tok = _tokenizer(_post_processor_duplicates_sequence)
        text = "hello world " + "<think>hello world</think> " * 2000
        self.assertIsNone(ppe._plan_for(tok))
        with unittest.mock.patch.object(
            ppe, "split_prompt", side_effect=AssertionError("chunked path taken")
        ):
            assert ppe.parallel_prompt_encode(
                tok, text, {"add_special_tokens": False}
            ) == tok.encode(text, add_special_tokens=False)

    def test_sequence_post_processors_are_checked_recursively(self):
        safe = _tokenizer(lambda b: _post_processor_sequence(b))
        unsafe = _tokenizer(lambda b: _post_processor_sequence(b, duplicate=True))
        self.assertIsNotNone(ppe._plan_for(safe))
        self.assertIsNone(ppe._plan_for(unsafe))
        self._assert_original_encode(unsafe)

    def test_backend_state_that_rewrites_the_ids_falls_back(self):
        """These three live on the backend, not in the plan, so the helper has
        to look at them per call.

        The mutation is applied after the wrapper is built (it copies the
        backend), and each case gets one call: falling back runs
        `tokenizer.encode`, which clears the backend's truncation and padding.
        """
        cases = {
            "truncation": lambda b: b.enable_truncation(50),
            "padding": lambda b: b.enable_padding(length=64),
            "encode_special_tokens": lambda b: setattr(
                b, "encode_special_tokens", True
            ),
        }
        for name, mutate in cases.items():
            with self.subTest(name):
                tokenizer = _tokenizer()
                mutate(tokenizer._tokenizer)
                self.assertIsNotNone(ppe._plan_for(tokenizer))
                self._assert_original_encode(tokenizer, ({},))

    @unittest.skipIf(_TokenizerShim is None, "fastokens package not installed")
    def test_fastokens_post_processor_falls_back(self):
        tok = _fastokens_tokenizer()
        self.assertIsNone(ppe._plan_for(tok))
        self._assert_original_encode(tok)


def _fuzz_segments():
    """Prompts as a renderer hands them over: specials on their own, between
    text that may end or start with part of a special, or hold whole ones."""
    rng = random.Random(1)
    partials = [s[:i] for s in _SPECIALS for i in range(1, len(s))]
    partials += [s[i:] for s in _SPECIALS for i in range(1, len(s))]
    atoms = list("aZ é中🙂'1 \n\r\t.,;:{}()<>/|[]_-") + _SPECIALS + partials

    def text():
        return "".join(rng.choice(atoms) for _ in range(rng.randint(0, 40)))

    return [
        [
            rng.choice(_SPECIALS) if rng.random() < 0.4 else text()
            for _ in range(rng.randint(0, 30))
        ]
        for _ in range(1500)
    ]


class TestPromptSegments(_EncodeCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(setattr, ppe, "_segment_encoders", ppe._segment_encoders)
        ppe._segment_encoders = weakref.WeakKeyDictionary()
        self.tokenizer = _tokenizer()

    def _assert_segments_match_encode(
        self, tokenizer, segments, kwargs_variants=_ALL_KWARGS
    ):
        text = "".join(segments)
        for encode_kwargs in kwargs_variants:
            # The second call reads the ids the first one cached.
            for _ in range(2):
                self.assertEqual(
                    ppe.encode_prompt_segments(tokenizer, segments, encode_kwargs),
                    tokenizer.encode(text, **encode_kwargs),
                    f"{encode_kwargs} on {segments[:8]!r}",
                )

    def test_ids_equal_one_encode_of_the_joined_prompt(self):
        edge_cases = [
            [],
            [""],
            ["<|user|>"],
            ["<|user|>", "<|assistant|>"],
            ["/no", "<think>", "think>"],
            ["<|user|", "<|user|>", "|>"],
            ["[gMASK]", "<sop>", "<|user|>", "hello <think> world", "<|assistant|>"],
        ]
        for segments in edge_cases + _fuzz_segments():
            self._assert_segments_match_encode(self.tokenizer, segments)

    def test_a_token_another_added_token_can_overlap_is_not_a_cut_point(self):
        tokenizer = _tokenizer(
            lambda b: b.add_tokens(
                [
                    AddedToken(token, normalized=False)
                    for token in ("x<|user|>", "ab<th", "<sop>!")
                ]
            )
        )
        encoder = ppe._segment_encoder_for(tokenizer)
        for token in ("<|user|>", "<think>", "<sop>"):
            self.assertIsNone(encoder.cut_id(token), token)
        self.assertIsNotNone(encoder.cut_id("<|assistant|>"))
        for segments in (
            ["x", "<|user|>", "q"],
            ["ab", "<think>", "ink"],
            ["<sop>", "!", "<|assistant|>"],
        ):
            self._assert_segments_match_encode(tokenizer, segments)

    def _assert_falls_back(self, tokenizer, segments, encode_kwargs):
        with (
            unittest.mock.patch.object(
                ppe._SegmentEncoder,
                "encode",
                side_effect=AssertionError("segment path taken"),
            ),
            unittest.mock.patch.object(
                ppe, "parallel_prompt_encode", wraps=ppe.parallel_prompt_encode
            ) as fallback,
        ):
            ids = ppe.encode_prompt_segments(tokenizer, segments, encode_kwargs)
        fallback.assert_called_once()
        self.assertEqual(ids, tokenizer.encode("".join(segments), **encode_kwargs))

    def test_rendered_history_reuses_stable_chunks_even_without_rayon(self):
        def configure(backend):
            backend.normalizer = normalizers.NFC()
            backend.add_tokens([AddedToken("<|user|>+", normalized=False)])

        tokenizer = _tokenizer(configure)
        history = "<|user|>" + "e\u0301 回答\n" * 650 + "<|assistant|>"
        reply = "answer <think>hello world</think> " * 130 + "<|user|>+"
        self._no_min_chars()
        encoder = ppe._segment_encoder_for(tokenizer)
        with (
            envs.SGLANG_RENDERED_PROMPT_CACHE_TOKENS.override(1 << 20),
            unittest.mock.patch.object(ppe, "_parallel_ok", False),
            unittest.mock.patch.object(
                encoder, "_encode", wraps=encoder._encode
            ) as enc,
        ):
            first = history + reply
            second = first + "follow-up" * 2000
            self._assert_matches_encode(tokenizer, first)
            self.assertEqual(enc.call_count, 1)
            self._assert_matches_encode(tokenizer, second)
            self.assertEqual(enc.call_count, 2)
            misses = enc.call_args.args[0]
            self.assertFalse(any("回答" in chunk for chunk in misses))
            self._assert_matches_encode(tokenizer, history + "changed" + reply)
            self.assertGreater(enc.call_count, 2)

    def test_rendered_cache_respects_truncation_and_mutable_outputs(self):
        self._no_min_chars()
        text = ("<|user|>" + "hello world! " * 320 + "<|assistant|>") * 2
        with envs.SGLANG_RENDERED_PROMPT_CACHE_TOKENS.override(1 << 20):
            expected = self.tokenizer.encode(text)
            ppe.parallel_prompt_encode(self.tokenizer, text).clear()
            self.assertEqual(ppe.parallel_prompt_encode(self.tokenizer, text), expected)
            self.tokenizer._tokenizer.enable_truncation(max_length=10)
            with unittest.mock.patch.object(
                self.tokenizer, "encode", return_value=[42]
            ) as encode:
                self.assertEqual(ppe.parallel_prompt_encode(self.tokenizer, text), [42])
                encode.assert_called_once_with(text)

    def test_rendered_cache_is_opt_in_and_bounded(self):
        self._no_min_chars()
        tokenizer = self.tokenizer
        text = ("<|user|>" + "hello world " * 300 + "<|assistant|>") * 3
        encoder = ppe._segment_encoder_for(tokenizer)
        with envs.SGLANG_RENDERED_PROMPT_CACHE_TOKENS.override(0):
            self._assert_matches_encode(tokenizer, text)
            self.assertFalse(encoder.cache)
        with envs.SGLANG_RENDERED_PROMPT_CACHE_TOKENS.override(2000):
            for i in range(6):
                prompt = text.replace("hello", f"word{i}")
                self._assert_matches_encode(tokenizer, prompt)
            self.assertGreater(encoder.cached_tokens, 0)
            self.assertLessEqual(encoder.cached_tokens, 2000)
            self.assertEqual(
                encoder.cached_tokens, sum(map(len, encoder.cache.values()))
            )

    def test_the_cache_keeps_to_its_token_budget(self):
        with (
            unittest.mock.patch.object(ppe, "_SEGMENT_CACHE_MAX_TOKENS", 40),
            unittest.mock.patch.object(ppe, "_SEGMENT_CACHE_MAX_ENTRY_TOKENS", 20),
        ):
            for i in range(30):
                self._assert_segments_match_encode(
                    self.tokenizer, ["<|user|>", f"turn {i} hello world"], ({},)
                )
            self._assert_segments_match_encode(
                self.tokenizer, ["<|user|>", "hello world " * 30], ({},)
            )
        encoder = ppe._segment_encoder_for(self.tokenizer)
        self.assertLessEqual(encoder.cached_tokens, 40)
        self.assertEqual(encoder.cached_tokens, sum(map(len, encoder.cache.values())))
        self.assertNotIn("hello world " * 30, encoder.cache)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
