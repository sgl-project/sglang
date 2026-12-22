"""Regression tests for draining HiCache backups before aborting the last decode request."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.managers.schedule_batch import retract_decode
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_req(rid: str, length: int):
    return SimpleNamespace(
        rid=rid,
        output_ids=[0] * length,
        origin_input_ids=[0] * 4,
        priority=None,
        beam_group=None,
    )


class _FakeBatch:
    def __init__(self, reqs, tree_cache, can_fit):
        self.reqs = list(reqs)
        self.tree_cache = tree_cache
        self._can_fit = can_fit
        self.kept_indices = None

    def check_decode_mem(self, selected_indices=None):
        return self._can_fit(selected_indices)

    def filter_batch(self, keep_indices):
        self.kept_indices = list(keep_indices)
        self.reqs = [self.reqs[i] for i in keep_indices]


class _FakeTreeCache:
    def __init__(self, on_drain=None):
        self.drain_calls = 0
        self._on_drain = on_drain

    def drain_inflight_backups(self) -> bool:
        self.drain_calls += 1
        if self._on_drain is None:
            return False
        return bool(self._on_drain())


class TestRetractDecodeHiCacheBackup(unittest.TestCase):
    def _run(self, batch, request_retirer):
        with (
            patch(
                "sglang.srt.managers.schedule_batch.decode_retraction_order",
                side_effect=lambda reqs: list(range(len(reqs))),
            ),
            patch(
                "sglang.srt.managers.schedule_batch.beam_retraction_order",
                side_effect=lambda indices, reqs: indices,
            ),
            patch(
                "sglang.srt.managers.schedule_batch.NewTokenRatioTracker.estimate_new_token_ratio_after_retract",
                return_value=1.0,
            ),
        ):
            return retract_decode(batch=batch, request_retirer=request_retirer)

    def test_last_request_survives_when_backup_drain_frees_memory(self):
        state = {"locked": True}

        def unlock():
            state["locked"] = False
            return True

        tree_cache = _FakeTreeCache(on_drain=unlock)
        req = _make_req("req-a", 200)
        batch = _FakeBatch([req], tree_cache, can_fit=lambda _sel: not state["locked"])
        retirer = Mock()

        retracted, _, aborted = self._run(batch, retirer)

        self.assertEqual(tree_cache.drain_calls, 1)
        self.assertEqual(retracted, [])
        self.assertEqual(aborted, [])
        self.assertEqual(batch.reqs, [req])
        retirer.retract_to_abort.assert_not_called()

    def test_last_request_aborts_when_memory_remains_full_after_drain(self):
        tree_cache = _FakeTreeCache(on_drain=lambda: True)
        req = _make_req("req-oom", 200)
        batch = _FakeBatch([req], tree_cache, can_fit=lambda _sel: False)
        retirer = Mock()

        _, _, aborted = self._run(batch, retirer)

        self.assertEqual(tree_cache.drain_calls, 1)
        self.assertEqual(aborted, [req])
        retirer.retract_to_abort.assert_called_once()
        reason = retirer.retract_to_abort.call_args.kwargs["reason"]
        self.assertIn(
            "Out of memory even after retracting all other requests", reason.message
        )

    def test_retract_other_then_drain_saves_last_request(self):
        state = {"locked": True}
        req_a = _make_req("req-a", 200)
        req_b = _make_req("req-b", 10)
        tree_cache = _FakeTreeCache(
            on_drain=lambda: state.__setitem__("locked", False) or True
        )
        batch = _FakeBatch(
            [req_a, req_b], tree_cache, can_fit=lambda _sel: not state["locked"]
        )
        retirer = Mock()

        with patch(
            "sglang.srt.managers.schedule_batch.retract_victim", return_value=True
        ):
            retracted, _, aborted = self._run(batch, retirer)

        self.assertEqual(retracted, [req_b])
        self.assertEqual(aborted, [])
        self.assertEqual(batch.reqs, [req_a])
        self.assertEqual(tree_cache.drain_calls, 1)
        retirer.retract_to_abort.assert_not_called()

    def test_unified_radix_cache_drain_inflight_backups_calls_writing_check(self):
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.cache_controller = None
        cache.buffer_pipeline = None
        cache.queued_backups = {}
        cache.ongoing_write_through = {}
        cache.writing_check = Mock()
        self.assertFalse(cache.drain_inflight_backups())
        cache.writing_check.assert_not_called()

        cache.cache_controller = object()
        self.assertFalse(cache.drain_inflight_backups())
        cache.writing_check.assert_not_called()

        cache.ongoing_write_through = {7: object()}
        self.assertTrue(cache.drain_inflight_backups())
        cache.writing_check.assert_called_once_with(write_back=True)

        cache.writing_check.reset_mock()
        cache.ongoing_write_through = {}
        cache.queued_backups = {8: object()}
        self.assertTrue(cache.drain_inflight_backups())
        cache.writing_check.assert_called_once_with(write_back=True)

        cache.buffer_pipeline = object()
        self.assertFalse(cache.drain_inflight_backups())


if __name__ == "__main__":
    unittest.main()
