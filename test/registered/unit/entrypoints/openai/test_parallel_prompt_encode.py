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
parallel. The helper probes for a serial `encode_batch` once and then disables
itself for the process, which is a correctness-preserving decision a CPU
runner is free to make; `_parallel_ok` is pinned per test so the id
comparisons do not depend on it.
"""

import random
import sys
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
# Text that NFC rewrites: combining marks after ASCII and non-ASCII letters,
# Hangul jamo that compose into syllables, singletons (Angstrom and Kelvin
# signs, Greek question mark), and non-ASCII digits.
_NFC_ATOMS = [
    "e\u0301",
    "A\u030a",
    "a\u0308\u0301",
    "\u00e9",
    "\u0301",
    "\u0327\u0301",
    "\u1100",
    "\u1161",
    "\u11a8",
    "\u1100\u1161\u11a8",
    "\u212b",
    "\u212a",
    "\u037e",
    "\u0663\u0664",
    "\uff11",
]
_NFC_CORPUS = [
    "cafe\u0301 na\u0308ive \u212bngstro\u0308m \u1100\u1161\u11a8 x\u0327\u0301",
    "line one\nTwo e\u0301 a\u0308 o\u0302 \u0663\u0664 12 345\n",
]


@lru_cache(maxsize=1)
def _safe_backend_json():
    """A GLM / Llama-3 shaped backend: the pipeline `_intra_cut_safe` accepts.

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


@lru_cache(maxsize=1)
def _qwen35_backend_json():
    """A Qwen3.5 shaped backend: NFC normalizer, then the Qwen3.5 Split regex
    (letter runs take combining marks, single digits) + ByteLevel + BPE."""
    backend = Tokenizer(models.BPE())
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(ppe._QWEN35_SPLIT_REGEX), behavior="isolated", invert=False
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        (_TRAIN_CORPUS + _NFC_CORPUS) * 20,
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


def _tokenizer(mutate=None, backend_json=_safe_backend_json, **kwargs):
    backend = Tokenizer.from_str(backend_json())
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

    def _run_probe(self, process_cpu, thread_cpu):
        ppe._parallel_ok = None
        text = "hello world, this is a test\n" * 4000
        with (
            unittest.mock.patch.object(
                ppe.time, "perf_counter", side_effect=(1.0, 1.01)
            ),
            unittest.mock.patch.object(
                ppe.time, "thread_time", side_effect=(1.0, 1.0 + thread_cpu)
            ),
            unittest.mock.patch.object(
                ppe.time,
                "process_time",
                side_effect=(1.0, 1.0 + process_cpu),
                create=True,
            ),
        ):
            ppe.parallel_prompt_encode(self.tokenizer, text, {})
        return ppe._parallel_ok


class TestQwen35PipelineIdsAreIdentical(_EncodeCase):
    def setUp(self):
        super().setUp()
        self._no_min_chars()
        self.tokenizer = _tokenizer(backend_json=_qwen35_backend_json)

    def test_edge_cases_encode_the_same_at_every_cut_point(self):
        # Without cuts inside the gaps the comparisons below would hold anyway.
        self.assertEqual(
            _chunk_ids(self.tokenizer, "abcd e\u0301fgh\nijk", all_cuts=True)[1],
            ["abcd", " e\u0301fgh\n", "ijk"],
        )
        texts = list(_EDGE_TEXTS) + ["".join(_NFC_ATOMS), " ".join(_NFC_ATOMS)]
        texts += ["x " + a + " y\n" + a for a in _NFC_ATOMS]
        for text in list(texts):
            texts += ["<think>" + text, text + "</think>"]
        for text in texts:
            reference = self.tokenizer.encode(text)
            self.assertEqual(
                _chunk_ids(self.tokenizer, text, all_cuts=True)[0],
                reference,
                repr(text[:80]),
            )
            self._assert_matches_encode(self.tokenizer, text)

    def test_a_normalized_added_token_turns_the_intra_gap_cuts_off(self):
        """Under a normalizer, tokens matched on normalized text are not cut
        points, so an intra-gap cut could split one ("foo bar" below)."""
        tokenizer = _tokenizer(
            lambda b: b.add_tokens([AddedToken("foo bar", normalized=True)]),
            backend_json=_qwen35_backend_json,
        )
        plan = ppe._plan_for(tokenizer)
        self.assertIsNotNone(plan, "the raw added tokens are still cut points")
        self.assertIsNone(plan[4])
        text = "<think>" + "x foo bar y\nfoo bar\n" * 500
        self.assertEqual(
            _chunk_ids(tokenizer, text, all_cuts=True)[0], tokenizer.encode(text)
        )
        self._assert_matches_encode(tokenizer, text)


class _CountingPool(ThreadPoolExecutor):
    """A pool for the helper that counts the jobs submitted to it."""

    def __init__(self):
        super().__init__(max_workers=4)
        self.jobs = 0

    def submit(self, *args, **kwargs):
        self.jobs += 1
        return super().submit(*args, **kwargs)


def _new_chat_segments(turns):
    """A renderer's segments for a chat of many short turns, none seen before."""
    segments = ["[gMASK]", "<sop>"]
    for i in range(turns):
        segments += [
            "<|user|>",
            f"\nquestion {i}: does the quick brown fox jump?",
            "<|assistant|>",
            "<think>",
            f"turn {i}",
            "</think>",
            f"yes, over the lazy dog {i}",
        ]
    return segments


class TestThreadPoolWhenRayonIsOff(_EncodeCase):
    """SGLang turns tokenizers' pool off for multimodal models
    (TOKENIZERS_PARALLELISM=false); the pieces then go through a thread pool,
    at most 64 ordered jobs per request, with the same ids, and a forked child
    cannot use its parent's pool."""

    def setUp(self):
        super().setUp()
        self._no_min_chars()
        env = unittest.mock.patch.dict(ppe.os.environ, TOKENIZERS_PARALLELISM="false")
        env.start()
        self.addCleanup(env.stop)
        cpus = unittest.mock.patch.object(ppe.os, "cpu_count", return_value=4)
        cpus.start()
        self.addCleanup(cpus.stop)
        self.addCleanup(setattr, ppe, "_encode_pool", ppe._encode_pool)
        self.addCleanup(setattr, ppe, "_encode_pool_pid", ppe._encode_pool_pid)
        self.addCleanup(setattr, ppe, "_parallel_pid", ppe._parallel_pid)
        self.addCleanup(setattr, ppe, "_segment_encoders", ppe._segment_encoders)
        self.text = (
            "<|user|>\n" + "the quick brown fox jumps over the lazy dog\n" * 2000
        )

    def _counting_pool(self):
        ppe._segment_encoders = weakref.WeakKeyDictionary()
        pool = _CountingPool()
        self.addCleanup(pool.shutdown)
        ppe._encode_pool, ppe._encode_pool_pid = pool, ppe.os.getpid()
        return pool

    def test_a_long_new_chat_submits_at_most_64_jobs(self):
        """All 900 texts of a 300-turn chat miss the cache: they go out as at
        most 64 ordered jobs, the cap one long text has, not one job each, with
        the ids of one encode of the joined prompt."""
        tokenizer = _tokenizer()
        segments = _new_chat_segments(300)
        pool = self._counting_pool()
        self.assertEqual(
            ppe.encode_prompt_segments(tokenizer, segments, {}),
            tokenizer.encode("".join(segments)),
        )
        self.assertGreaterEqual(pool.jobs, 2)
        self.assertLessEqual(pool.jobs, 64)

    def test_without_a_spare_cpu_a_long_new_chat_is_encoded_on_this_thread(self):
        """One CPU, or a probe that saw only one CPU busy: the same ids and no
        job submitted."""
        tokenizer = _tokenizer()
        segments = _new_chat_segments(300)
        reference = tokenizer.encode("".join(segments))
        for cpus, parallel_ok in ((1, True), (4, False)):
            pool = self._counting_pool()
            ppe._parallel_ok = parallel_ok
            with unittest.mock.patch.object(ppe.os, "cpu_count", return_value=cpus):
                ids = ppe.encode_prompt_segments(tokenizer, segments, {})
            self.assertEqual(ids, reference, (cpus, parallel_ok))
            self.assertEqual(pool.jobs, 0, (cpus, parallel_ok))

    def test_a_long_new_chat_runs_the_cpu_probe(self):
        """The segment path shares the probe: a parallel encode of more than
        5 ms that kept one CPU busy turns the pool off for later requests; a
        shorter one cannot tell and decides nothing."""
        tokenizer = _tokenizer()
        ppe._parallel_ok = None
        for wall, verdict in ((0.004, None), (0.01, False)):
            self._counting_pool()
            with (
                unittest.mock.patch.object(
                    ppe.time, "perf_counter", side_effect=(1.0, 1.0 + wall)
                ),
                unittest.mock.patch.object(
                    ppe.time, "process_time", side_effect=(1.0, 1.0 + wall)
                ),
            ):
                ppe.encode_prompt_segments(tokenizer, _new_chat_segments(300), {})
            self.assertIs(ppe._parallel_ok, verdict)
        pool = self._counting_pool()
        segments = _new_chat_segments(300)
        self.assertEqual(
            ppe.encode_prompt_segments(tokenizer, segments, {}),
            tokenizer.encode("".join(segments)),
        )
        self.assertEqual(pool.jobs, 0)

    def test_ids_are_identical_through_the_thread_pool(self):
        ppe._encode_pool = None
        tokenizer = _tokenizer(backend_json=_qwen35_backend_json)
        self.assertEqual(
            ppe.parallel_prompt_encode(tokenizer, self.text, {}),
            tokenizer.encode(self.text),
        )
        self.assertIsNotNone(ppe._encode_pool)

    def test_a_forked_process_gets_its_own_pool(self):
        tokenizer = _tokenizer()
        ppe.parallel_prompt_encode(tokenizer, self.text, {})
        parent_pool = ppe._encode_pool
        with unittest.mock.patch.object(
            ppe.os, "getpid", return_value=ppe._encode_pool_pid + 1
        ):
            self.assertEqual(
                ppe.parallel_prompt_encode(tokenizer, self.text, {}),
                tokenizer.encode(self.text),
            )
        self.assertIsNot(ppe._encode_pool, parent_pool)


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

    def test_what_another_caller_sets_on_the_tokenizer_does_not_reach_the_segments(
        self,
    ):
        """A media request turns padding on for the tokenizer while a text request
        is about to encode: its segments came back padded to the longest one, and
        the cache kept the padded ids for the requests after it."""
        segments = ["<|user|>", "hi", "<|assistant|>", "hello world, this is a test"]
        reference = _tokenizer().encode("".join(segments))
        encode = ppe._SegmentEncoder._encode
        settings = {
            "padding": lambda backend: backend.enable_padding(),
            "truncation": lambda backend: backend.enable_truncation(2),
        }
        for name, set_on in settings.items():
            with self.subTest(name):
                tokenizer = _tokenizer()

                def encode_after_the_other_caller(encoder, texts):
                    set_on(tokenizer._tokenizer)
                    return encode(encoder, texts)

                with unittest.mock.patch.object(
                    ppe._SegmentEncoder, "_encode", encode_after_the_other_caller
                ):
                    ids = ppe.encode_prompt_segments(tokenizer, segments, {})
                self.assertEqual(ids, reference)
                # The next plain call clears the setting; this one reads the cache.
                tokenizer._tokenizer.no_padding()
                tokenizer._tokenizer.no_truncation()
                self.assertEqual(
                    ppe.encode_prompt_segments(tokenizer, segments, {}), reference
                )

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

    def test_the_cache_keeps_to_its_token_budget(self):
        # An entry may take an eighth of the budget: 20 of these 160 tokens.
        with envs.SGLANG_PROMPT_SEGMENT_CACHE_MAX_TOKENS.override(160):
            for i in range(60):
                self._assert_segments_match_encode(
                    self.tokenizer, ["<|user|>", f"turn {i} hello world"], ({},)
                )
            self._assert_segments_match_encode(
                self.tokenizer, ["<|user|>", "hello world " * 30], ({},)
            )
        encoder = ppe._segment_encoder_for(self.tokenizer)
        self.assertLessEqual(encoder.cached_tokens, 160)
        self.assertLess(len(encoder.cache), 60)
        self.assertEqual(encoder.cached_tokens, sum(map(len, encoder.cache.values())))
        self.assertNotIn("hello world " * 30, encoder.cache)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
