"""Unit tests for sglang.srt.entrypoints.openai.utils — no server, no model loading."""

import gc
import unittest
import weakref
from unittest.mock import patch

from sglang.srt.entrypoints.openai import utils as openai_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _DummyTokenizer:
    def __init__(self, is_byte_level: bool):
        self.is_byte_level = is_byte_level


class _CountingTokenizer:
    def __init__(self, is_byte_level: bool):
        self._is_byte_level = is_byte_level
        self.reads = 0

    @property
    def is_byte_level(self) -> bool:
        self.reads += 1
        return self._is_byte_level


class _UnhashableTokenizer:
    __hash__ = None

    def __init__(self, is_byte_level: bool):
        self.is_byte_level = is_byte_level

    def __eq__(self, other) -> bool:
        return self is other


class _NonWeakrefTokenizer:
    __slots__ = ("is_byte_level",)

    def __init__(self, is_byte_level: bool):
        self.is_byte_level = is_byte_level


class TestByteLevelVerdictCache(CustomTestCase):
    def setUp(self):
        pre_existing_keys = set(openai_utils._BYTE_LEVEL_VERDICTS)

        def _cleanup():
            for key in list(openai_utils._BYTE_LEVEL_VERDICTS):
                if key not in pre_existing_keys:
                    openai_utils._BYTE_LEVEL_VERDICTS.pop(key, None)

        self.addCleanup(_cleanup)

    def test_caches_verdict_for_live_tokenizer(self):
        tokenizer = _CountingTokenizer(True)
        self.assertTrue(openai_utils._is_byte_level_tokenizer(tokenizer))
        self.assertTrue(openai_utils._is_byte_level_tokenizer(tokenizer))
        self.assertEqual(tokenizer.reads, 1)

    def test_evicts_entry_when_tokenizer_is_garbage_collected(self):
        def _probe_and_drop():
            tok = _DummyTokenizer(True)
            tid = id(tok)
            self.assertTrue(openai_utils._is_byte_level_tokenizer(tok))
            self.assertIn(tid, openai_utils._BYTE_LEVEL_VERDICTS)
            return tid

        tid = _probe_and_drop()
        gc.collect()
        self.assertNotIn(tid, openai_utils._BYTE_LEVEL_VERDICTS)

    def test_recomputes_when_dead_ref_shares_id_and_preserves_new_entry(self):
        def _make_dead_ref():
            old = _DummyTokenizer(True)
            return weakref.ref(old)

        dead_ref = _make_dead_ref()
        gc.collect()
        self.assertIsNone(dead_ref())

        new_tok = _DummyTokenizer(False)
        tid = id(new_tok)

        # Simulate id() reuse before the old tokenizer's eviction callback runs.
        captured_callbacks = []
        original_ref = openai_utils.weakref.ref

        def _capture_callback(obj, callback=None):
            if callback is not None:
                captured_callbacks.append(callback)
            return original_ref(obj, callback)

        openai_utils._BYTE_LEVEL_VERDICTS[tid] = (dead_ref, True)
        with patch.object(openai_utils.weakref, "ref", side_effect=_capture_callback):
            self.assertFalse(openai_utils._is_byte_level_tokenizer(new_tok))

        live_ref, verdict = openai_utils._BYTE_LEVEL_VERDICTS[tid]
        self.assertIs(live_ref(), new_tok)
        self.assertFalse(verdict)
        self.assertEqual(len(captured_callbacks), 1)

        # Running the old callback must not evict the replacement entry.
        captured_callbacks[0](dead_ref)
        live_ref_after, verdict_after = openai_utils._BYTE_LEVEL_VERDICTS[tid]
        self.assertIs(live_ref_after(), new_tok)
        self.assertFalse(verdict_after)

        # Running the current callback must evict the entry cleanly.
        captured_callbacks[0](live_ref_after)
        self.assertNotIn(tid, openai_utils._BYTE_LEVEL_VERDICTS)

    def test_supports_id_reuse_across_gc(self):
        def _probe_and_drop():
            tok = _DummyTokenizer(True)
            tid = id(tok)
            self.assertTrue(openai_utils._is_byte_level_tokenizer(tok))
            return tid

        tid = _probe_and_drop()
        gc.collect()
        held = []
        reused = None
        for _ in range(1000):
            candidate = _DummyTokenizer(False)
            if id(candidate) == tid:
                reused = candidate
                break
            held.append(candidate)

        if reused is not None:
            self.assertFalse(openai_utils._is_byte_level_tokenizer(reused))
        else:
            self.assertNotIn(tid, openai_utils._BYTE_LEVEL_VERDICTS)

    def test_handles_unhashable_tokenizer(self):
        tok = _UnhashableTokenizer(False)
        tid = id(tok)
        self.assertFalse(openai_utils._is_byte_level_tokenizer(tok))
        self.assertIn(tid, openai_utils._BYTE_LEVEL_VERDICTS)
        self.assertFalse(openai_utils._is_byte_level_tokenizer(tok))

    def test_handles_non_weakrefable_tokenizer(self):
        tok = _NonWeakrefTokenizer(True)
        tid = id(tok)
        self.assertTrue(openai_utils._is_byte_level_tokenizer(tok))
        self.assertNotIn(tid, openai_utils._BYTE_LEVEL_VERDICTS)


if __name__ == "__main__":
    unittest.main()
