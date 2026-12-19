"""Waiting-queue admission and priority eviction limits."""

import unittest
from array import array
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.srt.runtime_context import get_context, get_schedule
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.scheduler_test_utils import idle_sampling_params_pool

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _req(rid, *, tokens=1, priority=0, wait_entry=1.0):
    req = Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", [0]) * tokens,
        sampling_params=SamplingParams(),
        priority=priority,
    )
    req.time_stats.set_wait_queue_entry_time(wait_entry)
    return req


class TestQueuedLimitAbort(CustomTestCase):
    def setUp(self):
        enter_scope(self, get_context().override_server_args(weight_version="v0"))

    def _queue(
        self, queue, *, max_tokens, max_requests=None, priority=False, low_first=False
    ):
        enter_scope(self, get_schedule().override(max_queued_tokens=max_tokens))
        s = SimpleNamespace(
            waiting_queue=IndexedReqList(ListKind.WAITING),
            max_queued_requests=max_requests,
            enable_priority_scheduling=priority,
            schedule_low_priority_values_first=low_first,
            tree_cache=MagicMock(spec=["finish"]),
            beam_coordinator=MagicMock(),
            send_abort_output=MagicMock(),
        )
        move(queue, s.waiting_queue)
        s.request_retirer = RequestRetirer(
            tree_cache=s.tree_cache,
            beam_coordinator=s.beam_coordinator,
            hisparse_coordinator=None,
            uocr_runtime=None,
            sampling_params_pool=idle_sampling_params_pool(),
            send_abort_output=s.send_abort_output,
            stream_output=MagicMock(),
        )
        s._abort_unavailable = partial(Scheduler._abort_unavailable, s)
        return s

    def test_token_boundary_counts_cached_inputs_but_not_output(self):
        queued = _req("queued", tokens=6)
        queued.prefix_len = 6
        queued.output_ids = array("q", [0]) * 100
        incoming = _req("incoming", tokens=4)
        s = self._queue([queued], max_tokens=10)
        self.assertFalse(Scheduler._abort_on_queued_limit(s, incoming))
        incoming.origin_input_ids.append(0)
        self.assertTrue(Scheduler._abort_on_queued_limit(s, incoming))
        output = s.send_abort_output.call_args.args[0]
        self.assertEqual(output.finished_reason["status_code"], 503)
        self.assertEqual(list(s.waiting_queue), [queued])

    def test_both_limits_apply_and_removed_requests_release_budget(self):
        queued = _req("queued", tokens=6)
        s = self._queue([queued], max_requests=2, max_tokens=10)
        self.assertTrue(Scheduler._abort_on_queued_limit(s, _req("too_long", tokens=5)))
        s.max_queued_requests = 1
        self.assertTrue(Scheduler._abort_on_queued_limit(s, _req("too_many")))
        move([queued], IndexedReqList(ListKind.DECODING))
        self.assertFalse(Scheduler._abort_on_queued_limit(s, _req("fits", tokens=5)))

    def test_priority_evicts_multiple_requests_in_preference_order(self):
        for low_first in (False, True):
            with self.subTest(low_first=low_first):
                direction = 1 if low_first else -1
                old = _req("old", tokens=3, priority=2 * direction, wait_entry=1)
                new = _req("new", tokens=3, priority=2 * direction, wait_entry=2)
                better = _req("better", tokens=3, priority=direction)
                incoming = _req("incoming", tokens=7)
                s = self._queue(
                    [old, better, new],
                    max_tokens=10,
                    priority=True,
                    low_first=low_first,
                )
                self.assertFalse(Scheduler._abort_on_queued_limit(s, incoming))
                self.assertEqual(list(s.waiting_queue), [better])
                outputs = s.send_abort_output.call_args_list
                self.assertEqual([c.args[0].rid for c in outputs], ["new", "old"])
                self.assertEqual(s.tree_cache.finish.call_count, 2)
                self.assertEqual(s.beam_coordinator.retire_group.call_count, 2)

    def test_invalid_request_cannot_evict_valid_work(self):
        """Queue pressure must preserve a pending validation error and valid work."""
        queued = _req("queued", tokens=10, priority=-1)
        incoming = _req("invalid", tokens=1)
        incoming.request_finish(FINISH_ABORT("invalid logprob_start_len", 400))
        s = self._queue([queued], max_tokens=10, priority=True)

        self.assertTrue(Scheduler._abort_on_queued_limit(s, incoming))
        self.assertEqual(list(s.waiting_queue), [queued])
        self.assertEqual(incoming.finished_reason.status_code, 400)
        s.request_retirer.stream_output.assert_called_once_with([incoming], False)

    def test_rid_conflict_preserves_unrelated_eviction_candidates(self):
        """A conflicting request ID must not cost other requests their queue slots."""
        other = _req("other", tokens=4, priority=-2)
        conflict = _req("same", tokens=4, priority=-1)
        incoming = _req("same", tokens=7)
        s = self._queue([other, conflict], max_tokens=10, priority=True)

        self.assertTrue(Scheduler._abort_on_queued_limit(s, incoming))
        self.assertEqual(list(s.waiting_queue), [other])
        self.assertTrue(conflict.finished() and incoming.finished())

    def test_failed_priority_admission_does_not_evict_any_requests(self):
        for incoming_tokens in (8, 11):
            with self.subTest(incoming_tokens=incoming_tokens):
                worse = _req("worse", tokens=3, priority=-1)
                equal = _req("equal", tokens=4)
                incoming = _req("incoming", tokens=incoming_tokens)
                s = self._queue([worse, equal], max_tokens=10, priority=True)
                self.assertTrue(Scheduler._abort_on_queued_limit(s, incoming))
                self.assertEqual(list(s.waiting_queue), [worse, equal])
                s.tree_cache.finish.assert_called_once_with(
                    incoming.cache_request_handle, CacheRequestOutcome.ABORT
                )

    def test_zero_limits_reject_without_selecting_from_an_empty_queue(self):
        s = self._queue([], max_tokens=0, priority=True)
        self.assertTrue(Scheduler._abort_on_queued_limit(s, _req("nonempty")))
        self.assertFalse(Scheduler._abort_on_queued_limit(s, _req("empty", tokens=0)))
        s.max_queued_requests = 0
        self.assertTrue(Scheduler._abort_on_queued_limit(s, _req("no_slots", tokens=0)))


if __name__ == "__main__":
    unittest.main()
