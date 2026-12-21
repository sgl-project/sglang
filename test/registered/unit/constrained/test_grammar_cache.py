"""Unit tests for the bounded (LRU) compiled-grammar cache in BaseGrammarBackend.

Target path upstream: test/registered/unit/constrained/test_grammar_cache.py
(mirrors python/sglang/srt/constrained/base_grammar_backend.py)
"""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that may pull in sgl_kernel

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Optional

from xgrammar import TokenizerInfo

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarBackend,
    BaseGrammarObject,
    GrammarCompilationQueueFullError,
    InvalidGrammarObject,
)
from sglang.srt.constrained.reasoner_grammar_backend import (
    ReasonerGrammarBackend,
    ReasonerGrammarObject,
)
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.test.test_utils import CustomTestCase

NOMINAL = BaseGrammarBackend.NOMINAL_GRAMMAR_BYTES


def _kb(key_string: str, key_type: str = "json") -> int:
    """Bytes the cache charges for the key text itself."""
    return BaseGrammarBackend.key_bytes((key_type, key_string))


# Every entry in the LRU tests costs 1 byte plus its ("json", "sN") key.
UNIT = 1 + _kb("s0")


class _DummyGrammar(BaseGrammarObject):
    """Minimal grammar object: copy() returns a distinct instance like real backends.

    ``size`` is what memory_size_bytes() reports; None mimics a backend without
    a size API (outlines, llguidance).
    """

    def __init__(self, tag: str, size: Optional[int] = None):
        super().__init__()
        self.tag = tag
        self.size = size
        self.copies = 0
        self.reasoning_init: Optional[bool] = None

    def copy(self):
        self.copies += 1
        return _DummyGrammar(self.tag, self.size)

    def memory_size_bytes(self):
        return self.size

    def maybe_init_reasoning(self, require_reasoning: bool):
        self.reasoning_init = require_reasoning


class _StubBackend(BaseGrammarBackend):
    """Backend whose dispatch is synchronous and counts compilations."""

    def __init__(self, cache_limit_bytes=None, **kwargs):
        super().__init__(cache_limit_bytes=cache_limit_bytes, **kwargs)
        self.compiled = []

    def dispatch_json(self, key_string: str) -> BaseGrammarObject:
        self.compiled.append(key_string)
        return _DummyGrammar(key_string)


def _fill(backend: _StubBackend, n: int, prefix: str = "s", size=None):
    for i in range(n):
        key = ("json", f"{prefix}{i}")
        backend.set_cache(key, _DummyGrammar(key[1], size))


def _keys(backend: BaseGrammarBackend):
    return [k[1] for k in backend.cache]


class TestGrammarCacheLRU(CustomTestCase):
    """LRU behaviour under the byte budget; entries here cost UNIT bytes
    each (1 byte plus the key), so the budget doubles as an entry count."""

    def test_evicts_oldest_when_full(self):
        b = _StubBackend(cache_limit_bytes=3 * UNIT)
        _fill(b, 5, size=1)
        self.assertEqual(len(b.cache), 3)
        self.assertEqual(_keys(b), ["s2", "s3", "s4"])

    def test_hit_refreshes_recency(self):
        b = _StubBackend(cache_limit_bytes=3 * UNIT)
        _fill(b, 3, size=1)  # s0 s1 s2
        value, cached = b.get_cached_or_future_value(
            ("json", "s0"), require_reasoning=False
        )
        self.assertTrue(cached)
        self.assertIsInstance(value, _DummyGrammar)
        b.set_cache(("json", "s3"), _DummyGrammar("s3", 1))  # evicts s1, not s0
        self.assertEqual(_keys(b), ["s2", "s0", "s3"])

    def test_hit_returns_copy_not_cached_instance(self):
        b = _StubBackend(cache_limit_bytes=2 * UNIT)
        original = _DummyGrammar("x", 1)
        b.set_cache(("json", "x"), original)
        value, cached = b.get_cached_or_future_value(
            ("json", "x"), require_reasoning=False
        )
        self.assertTrue(cached)
        self.assertIsNot(value, original)
        self.assertEqual(original.copies, 1)

    def test_eviction_does_not_affect_in_flight_copy(self):
        b = _StubBackend(cache_limit_bytes=UNIT)
        b.set_cache(("json", "a"), _DummyGrammar("a", 1))
        in_flight, _ = b.get_cached_or_future_value(
            ("json", "a"), require_reasoning=False
        )
        b.set_cache(("json", "b"), _DummyGrammar("b", 1))  # evicts "a"
        self.assertNotIn(("json", "a"), b.cache)
        self.assertEqual(in_flight.tag, "a")  # request still holds a usable grammar


class TestGrammarCacheByteBudget(CustomTestCase):
    """Byte-budget LRU eviction (DEFAULT_CACHE_LIMIT_BYTES)."""

    def test_evicts_oldest_past_byte_budget(self):
        b = _StubBackend(cache_limit_bytes=3 * 40 + 2 * _kb("s0"))
        _fill(b, 3, size=40)  # three entries exceed the budget -> s0 goes
        self.assertEqual(_keys(b), ["s1", "s2"])
        self.assertEqual(b.cache_size_bytes, 2 * (40 + _kb("s0")))

    def test_key_text_is_charged(self):
        """The cache retains the schema text as the key; a 60 KB schema
        costs 60 KB even if the backend reports a tiny grammar."""
        b = _StubBackend(cache_limit_bytes=0)
        big_key = "x" * 60_000
        b.set_cache(("json", big_key), _DummyGrammar("g", 1))
        self.assertEqual(b.cache_size_bytes, 1 + len("json") + 60_000)

    def test_invalid_grammar_is_charged_key_and_message(self):
        b = _StubBackend(cache_limit_bytes=0)
        b.set_cache(("json", "bad"), InvalidGrammarObject("boom"))
        self.assertEqual(b.cache_size_bytes, _kb("bad") + len("boom"))

    def test_distinct_invalid_grammars_do_not_accumulate(self):
        """The scheduler caches failed compilations; a stream of distinct
        invalid schemas must be evicted like any other entry."""
        b = _StubBackend(cache_limit_bytes=500)
        for i in range(200):
            b.set_cache(("json", f"broken-{i:04d}"), InvalidGrammarObject("bad"))
        self.assertLess(len(b.cache), 200)
        self.assertLessEqual(b.cache_size_bytes, 500)
        self.assertEqual(_keys(b)[-1], "broken-0199")  # newest kept

    def test_single_oversized_entry_is_kept(self):
        """A grammar larger than the whole budget must still be cached, or a
        client repeating it would recompile on every request."""
        b = _StubBackend(cache_limit_bytes=100)
        b.set_cache(("json", "small"), _DummyGrammar("small", 10))
        b.set_cache(("json", "huge"), _DummyGrammar("huge", 1000))
        self.assertEqual(_keys(b), ["huge"])
        self.assertEqual(b.cache_size_bytes, 1000 + _kb("huge"))
        _, cached = b.get_cached_or_future_value(
            ("json", "huge"), require_reasoning=False
        )
        self.assertTrue(cached)


def _tiny_xgrammar_backend(**kwargs) -> XGrammarGrammarBackend:
    vocab = [chr(i) for i in range(128)] + ["<eos>"]
    info = TokenizerInfo(vocab, stop_token_ids=[128])
    tokenizer = SimpleNamespace(init_xgrammar=lambda: (info, None))
    return XGrammarGrammarBackend(tokenizer, len(vocab), **kwargs)


class TestXGrammarCompilerCacheBudget(CustomTestCase):
    """xgrammar's GrammarCompiler keeps its own cache of the same compiled
    grammars; it must share the budget or evicting from ours frees nothing."""

    SCHEMA = '{"type": "object", "properties": {"a": {"type": "integer"}}}'

    def test_compiled_grammar_reports_its_size(self):
        b = _tiny_xgrammar_backend(cache_limit_bytes=1 << 20)
        grammar = b.dispatch_json(self.SCHEMA)
        self.assertNotIsInstance(grammar, InvalidGrammarObject)
        size = grammar.memory_size_bytes()
        self.assertIsInstance(size, int)
        self.assertGreater(size, 0)
        b.set_cache(("json", self.SCHEMA), grammar)
        self.assertEqual(b.cache_size_bytes, size + _kb(self.SCHEMA))
        self.assertGreater(b.grammar_compiler.get_cache_size_bytes(), 0)


class _DummyTokenizer:
    def __init__(self, token_map):
        self._token_map = token_map

    def encode(self, text, add_special_tokens=False):
        return list(self._token_map.get(text, []))

    def decode(self, token_ids, **kwargs):
        return ""


def _reasoner_parts():
    detector = SimpleNamespace(
        think_start_token="<think>",
        think_end_token="</think>",
        think_excluded_tokens=["<tool_call>", "</tool_call>"],
        get_think_end_token_ids=lambda tokenizer: tokenizer.encode(
            "</think>", add_special_tokens=False
        ),
        get_answer_frame=lambda: None,
    )
    tokenizer = _DummyTokenizer(
        {"<think>": [1], "</think>": [2], "<tool_call>": [3], "</tool_call>": [4]}
    )
    return SimpleNamespace(detector=detector), tokenizer


class TestReasonerGrammarBackendCache(CustomTestCase):
    def test_reset_reaches_the_wrapped_backend(self):
        """/flush_cache calls reset() on the outer backend only; with a
        reasoning parser the xgrammar compiler cache lives in the inner one."""
        parser, tokenizer = _reasoner_parts()
        inner = _StubBackend(cache_limit_bytes=0)
        inner.set_cache(("json", "inner"), _DummyGrammar("inner", 10))
        reasoner = ReasonerGrammarBackend(inner, parser, tokenizer)
        reasoner.set_cache(("json", "outer"), _DummyGrammar("outer", 10))
        reasoner.reset()
        self.assertEqual(len(reasoner.cache), 0)
        self.assertEqual(reasoner.cache_size_bytes, 0)
        self.assertEqual(len(inner.cache), 0)
        self.assertEqual(inner.cache_size_bytes, 0)

    def test_byte_budget_applies_to_wrapped_grammars(self):
        parser, tokenizer = _reasoner_parts()
        inner = _StubBackend(cache_limit_bytes=3 * 40 + 2 * _kb("s0"))
        reasoner = ReasonerGrammarBackend(inner, parser, tokenizer)
        for i in range(3):
            reasoner.set_cache(
                ("json", f"s{i}"),
                ReasonerGrammarObject(_DummyGrammar(f"s{i}", 40), think_end_ids=[2]),
            )
        self.assertEqual(_keys(reasoner), ["s1", "s2"])
        self.assertEqual(reasoner.cache_size_bytes, 2 * (40 + _kb("s0")))


class _BlockingBackend(BaseGrammarBackend):
    """Backend whose dispatch blocks on an Event so concurrency can be driven deterministically."""

    def __init__(self, *, max_workers: int = 2, **kwargs):
        super().__init__(max_workers=max_workers, **kwargs)
        self.started = threading.Event()
        self.release = threading.Event()
        self.compile_count = 0
        self._count_lock = threading.Lock()

    def dispatch_json(self, key_string: str) -> BaseGrammarObject:
        with self._count_lock:
            self.compile_count += 1
        self.started.set()
        self.release.wait(timeout=5)
        return _DummyGrammar(key_string, size=10)


class TestGrammarCompilationBounds(CustomTestCase):
    def test_default_bounds_and_cache_max_size_eviction(self):
        default_b = _StubBackend()
        self.addCleanup(default_b.executor.shutdown, wait=True)
        self.assertEqual(
            default_b.cache_limit_bytes, BaseGrammarBackend.DEFAULT_CACHE_LIMIT_BYTES
        )
        self.assertEqual(
            default_b.cache_max_size, BaseGrammarBackend.DEFAULT_CACHE_MAX_SIZE
        )
        self.assertEqual(
            default_b.max_cache_entry_bytes,
            BaseGrammarBackend.DEFAULT_MAX_CACHE_ENTRY_BYTES,
        )
        self.assertEqual(default_b.max_workers, BaseGrammarBackend.DEFAULT_MAX_WORKERS)
        self.assertEqual(
            default_b.max_pending_compilations,
            BaseGrammarBackend.DEFAULT_MAX_PENDING_COMPILATIONS,
        )
        self.assertEqual(
            default_b.max_input_bytes, BaseGrammarBackend.DEFAULT_MAX_INPUT_BYTES
        )
        with self.assertRaises(ValueError):
            _StubBackend(max_workers=0)

        b = _StubBackend(cache_limit_bytes=0, cache_max_size=3)
        self.addCleanup(b.executor.shutdown, wait=True)
        _fill(b, 6, size=1)
        self.assertEqual(len(b.cache), 3)
        self.assertEqual(_keys(b), ["s3", "s4", "s5"])

    def test_in_flight_dedup_and_single_caller_cancel_isolation(self):
        b = _BlockingBackend(max_workers=2)
        self.addCleanup(b.executor.shutdown, wait=True)
        key = ("json", "shared")

        f1, hit1 = b.get_cached_or_future_value(key, require_reasoning=True)
        self.assertTrue(b.started.wait(timeout=2))
        f2, hit2 = b.get_cached_or_future_value(key, require_reasoning=False)
        f3, hit3 = b.get_cached_or_future_value(key, require_reasoning=True)
        self.assertFalse(hit1 or hit2 or hit3)
        self.assertEqual(b._pending_compilations, 1)

        # Cancelling caller 1 must not cancel callers 2 and 3.
        self.assertTrue(f1.cancel())
        b.release.set()

        g2 = f2.result(timeout=5)
        g3 = f3.result(timeout=5)
        self.assertEqual(b.compile_count, 1)
        self.assertIsNot(g2, g3)
        self.assertIs(g2.reasoning_init, False)
        self.assertIs(g3.reasoning_init, True)
        self.assertEqual(b._pending_compilations, 0)

    def test_admission_queue_backpressure_and_slot_recovery(self):
        b = _BlockingBackend(max_workers=1, max_pending_compilations=2)
        self.addCleanup(b.executor.shutdown, wait=True)
        b.set_cache(("json", "cached"), _DummyGrammar("cached", 1))

        # Fill active (1) + queued (1) = 2 slots.
        f_active, _ = b.get_cached_or_future_value(("json", "k1"), False)
        self.assertTrue(b.started.wait(timeout=2))
        f_queued, _ = b.get_cached_or_future_value(("json", "k2"), False)
        self.assertEqual(b._pending_compilations, 2)

        # Distinct uncached key rejects immediately without consuming a slot.
        f_rej, hit_rej = b.get_cached_or_future_value(("json", "k3"), False)
        self.assertFalse(hit_rej)
        self.assertTrue(f_rej.done())
        with self.assertRaises(GrammarCompilationQueueFullError):
            f_rej.result()

        # Cache hits and in-flight dedup joins still succeed while saturated.
        cached_val, cached_hit = b.get_cached_or_future_value(("json", "cached"), False)
        self.assertTrue(cached_hit)
        self.assertEqual(cached_val.tag, "cached")
        f_join, _ = b.get_cached_or_future_value(("json", "k1"), False)

        # Cancelling the queued (not-yet-started) entry releases its slot immediately.
        self.assertTrue(f_queued.cancel())
        self.assertEqual(b._pending_compilations, 1)

        b.release.set()
        self.assertEqual(f_active.result(timeout=5).tag, "k1")
        self.assertEqual(f_join.result(timeout=5).tag, "k1")
        self.assertEqual(b._pending_compilations, 0)

        # Capacity recovers completely after draining.
        f_after, _ = b.get_cached_or_future_value(("json", "k4"), False)
        self.assertEqual(f_after.result(timeout=5).tag, "k4")
        self.assertEqual(b._pending_compilations, 0)

    def test_timeout_late_completion_avoids_recompile_and_reset_blocks_stale(self):
        b = _BlockingBackend(max_workers=2)
        self.addCleanup(lambda: b.executor.shutdown(wait=True))
        key = ("json", "slow")

        f1, _ = b.get_cached_or_future_value(key, False)
        self.assertTrue(b.started.wait(timeout=2))
        self.assertTrue(f1.cancel())

        # Retry while still running coalesces onto the active compile.
        f2, _ = b.get_cached_or_future_value(key, False)
        self.assertTrue(f2.cancel())
        b.release.set()

        # Wait for the running worker to finish and stage the completed grammar.
        b.executor.shutdown(wait=True)
        b.executor = ThreadPoolExecutor(max_workers=2)
        self.assertEqual(b.compile_count, 1)
        self.assertEqual(b._pending_compilations, 0)

        # Subsequent retry reuses the completed compilation without recompiling.
        f3, hit3 = b.get_cached_or_future_value(key, False)
        self.assertFalse(hit3)
        self.assertTrue(f3.done())
        self.assertEqual(f3.result().tag, "slow")
        self.assertEqual(b.compile_count, 1)

        # reset() mid-flight prevents stale pre-reset completion from populating cache.
        b.started.clear()
        b.release.clear()
        stale_key = ("json", "pre_reset")
        f_stale, _ = b.get_cached_or_future_value(stale_key, False)
        self.assertTrue(b.started.wait(timeout=2))
        b.reset()
        b.release.set()
        self.assertEqual(f_stale.result(timeout=5).tag, "pre_reset")
        self.assertNotIn(stale_key, b.cache)
        self.assertNotIn(stale_key, b._completed_cache)
        self.assertEqual(b._pending_compilations, 0)

    def test_background_staging_never_evicts_committed_cache(self):
        """Worker completions into _completed_cache must never evict self.cache
        entries, must skip entries exceeding cache_limit_bytes, and must bound
        fitting staged entries within budget."""
        # Oversized staged entry (10 + key_bytes > UNIT) is skipped, not retained.
        b_small = _BlockingBackend(
            max_workers=2, cache_limit_bytes=UNIT, cache_max_size=1
        )
        self.addCleanup(lambda: b_small.executor.shutdown(wait=True))
        b_small.set_cache(("json", "s0"), _DummyGrammar("s0", size=1))
        b_small.release.set()
        fut, hit = b_small.get_cached_or_future_value(("json", "bg0"), False)
        self.assertFalse(hit)
        self.assertEqual(fut.result(timeout=5).tag, "bg0")
        self.assertEqual(_keys(b_small), ["s0"])
        self.assertEqual(len(b_small._completed_cache), 0)
        self.assertEqual(b_small._completed_size_bytes, 0)

        # Fitting staged entries stay bounded without touching self.cache.
        fit_limit = 10 + _kb("bg0")
        b_fit = _BlockingBackend(
            max_workers=2, cache_limit_bytes=fit_limit, cache_max_size=1
        )
        self.addCleanup(lambda: b_fit.executor.shutdown(wait=True))
        b_fit.set_cache(("json", "s0"), _DummyGrammar("s0", size=1))
        b_fit.release.set()
        for i in range(4):
            fut, hit = b_fit.get_cached_or_future_value(("json", f"bg{i}"), False)
            self.assertFalse(hit)
            self.assertEqual(fut.result(timeout=5).tag, f"bg{i}")
        self.assertEqual(_keys(b_fit), ["s0"])
        self.assertEqual(len(b_fit._completed_cache), 1)
        self.assertLessEqual(b_fit._completed_size_bytes, fit_limit)

    def test_oversized_input_rejected_before_dispatch(self):
        b = _BlockingBackend(max_workers=1, max_input_bytes=32)
        self.addCleanup(b.executor.shutdown, wait=True)
        val, hit = b.get_cached_or_future_value(("json", "x" * 64), False)
        self.assertTrue(hit)
        self.assertIsInstance(val, InvalidGrammarObject)
        self.assertIn("exceeds maximum", val.error_message)
        # Non-string input fails closed instead of raising TypeError.
        bad_val, bad_hit = b.get_cached_or_future_value(("json", True), False)
        self.assertTrue(bad_hit)
        self.assertIsInstance(bad_val, InvalidGrammarObject)
        self.assertIn("must be a string", bad_val.error_message)
        self.assertEqual(b.compile_count, 0)
        self.assertEqual(b._pending_compilations, 0)

    def test_cancelled_queued_work_does_not_accumulate_in_executor(self):
        b = _BlockingBackend(max_workers=2, max_pending_compilations=4)
        self.addCleanup(b.executor.shutdown, wait=True)

        # Saturate both worker threads so subsequent distinct keys stay queued.
        f_run1, _ = b.get_cached_or_future_value(("json", "run1"), False)
        f_run2, _ = b.get_cached_or_future_value(("json", "run2"), False)
        self.assertTrue(b.started.wait(timeout=2))

        for i in range(100):
            fq, hit = b.get_cached_or_future_value(("json", f"churn_{i}"), False)
            self.assertFalse(hit)
            self.assertTrue(fq.cancel())

        self.assertEqual(len(b._queued_entries), 0)
        self.assertEqual(b._pending_compilations, 2)
        self.assertLessEqual(b.executor._work_queue.qsize(), b.max_workers)

        b.release.set()
        self.assertEqual(f_run1.result(timeout=5).tag, "run1")
        self.assertEqual(f_run2.result(timeout=5).tag, "run2")
        self.assertEqual(b.compile_count, 2)
        self.assertEqual(b._pending_compilations, 0)

    def test_get_or_compile_sync_promotes_queued_entry(self):
        class _SelectiveBlockingBackend(BaseGrammarBackend):
            def __init__(self):
                super().__init__(max_workers=1, max_pending_compilations=4)
                self.started = threading.Event()
                self.release = threading.Event()
                self.compiles = []
                self._lock_c = threading.Lock()

            def dispatch_json(self, key_string: str) -> BaseGrammarObject:
                with self._lock_c:
                    self.compiles.append(key_string)
                if key_string == "blocker":
                    self.started.set()
                    self.release.wait(timeout=5)
                return _DummyGrammar(key_string, size=10)

        b = _SelectiveBlockingBackend()
        self.addCleanup(lambda: (b.release.set(), b.executor.shutdown(wait=True)))

        f_block, _ = b.get_cached_or_future_value(("json", "blocker"), False)
        self.assertTrue(b.started.wait(timeout=2))

        q_key = ("json", "queued_shared")
        f_q1, _ = b.get_cached_or_future_value(q_key, False)
        f_q2, _ = b.get_cached_or_future_value(q_key, True)
        self.assertIn(q_key, b._queued_entries)

        # Synchronous recovery promotes the queued entry, compiles once, and
        # resolves all queued waiters from that single result.
        sync_g = b.get_or_compile_sync(q_key, True)
        self.assertNotIn(q_key, b._queued_entries)
        g1 = f_q1.result(timeout=2)
        g2 = f_q2.result(timeout=2)
        self.assertEqual(b.compiles.count("queued_shared"), 1)
        self.assertIsNot(sync_g, g1)
        self.assertIsNot(g1, g2)
        self.assertIs(g1.reasoning_init, False)
        self.assertIs(g2.reasoning_init, True)
        self.assertIs(sync_g.reasoning_init, True)

        b.release.set()
        self.assertEqual(f_block.result(timeout=5).tag, "blocker")
        self.assertEqual(b._pending_compilations, 0)

    def test_max_cache_entry_bytes_skips_oversized_without_evicting_hot_entries(self):
        entry_cap = 50
        b = _BlockingBackend(
            max_workers=2,
            cache_limit_bytes=100,
            max_cache_entry_bytes=entry_cap,
        )
        self.addCleanup(b.executor.shutdown, wait=True)
        hot_key = ("json", "hot")
        b.set_cache(hot_key, _DummyGrammar("hot", size=20))
        hot_bytes = b.cache_size_bytes

        # Oversized entry (> max_cache_entry_bytes) must be skipped without evicting hot_key.
        big_key = ("json", "big")
        b.set_cache(big_key, _DummyGrammar("big", size=80))
        self.assertEqual(_keys(b), ["hot"])
        self.assertEqual(b.cache_size_bytes, hot_bytes)

        # Updating an existing key with an oversized entry drops the stale entry cleanly.
        b.set_cache(hot_key, _DummyGrammar("hot_big", size=80))
        self.assertEqual(_keys(b), [])
        self.assertEqual(b.cache_size_bytes, 0)

        # Background staging also skips entries exceeding max_cache_entry_bytes.
        b_stage = _BlockingBackend(
            max_workers=1,
            cache_limit_bytes=100,
            max_cache_entry_bytes=5,
        )
        self.addCleanup(b_stage.executor.shutdown, wait=True)
        b_stage.release.set()
        fut, hit = b_stage.get_cached_or_future_value(("json", "bg"), False)
        self.assertFalse(hit)
        self.assertEqual(fut.result(timeout=5).tag, "bg")
        self.assertEqual(len(b_stage._completed_cache), 0)

        # ReasonerGrammarBackend inherits max_cache_entry_bytes and max_workers.
        parser, tokenizer = _reasoner_parts()
        inner = _StubBackend(
            cache_limit_bytes=200, max_cache_entry_bytes=50, max_workers=2
        )
        self.addCleanup(inner.executor.shutdown, wait=True)
        reasoner = ReasonerGrammarBackend(inner, parser, tokenizer)
        self.addCleanup(reasoner.executor.shutdown, wait=True)
        self.assertEqual(reasoner.max_cache_entry_bytes, 50)
        self.assertEqual(reasoner.max_workers, 2)
        reasoner.set_cache(
            ("json_budget_v1", "huge"),
            ReasonerGrammarObject(_DummyGrammar("huge", 80), think_end_ids=[2]),
        )
        self.assertEqual(len(reasoner.cache), 0)
        self.assertEqual(len(reasoner._budget_variant_keys), 0)


if __name__ == "__main__":
    unittest.main()
