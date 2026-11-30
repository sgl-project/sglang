"""prealloc_{full,window}_token_usage: KV held by PD decode requests whose
transfer is pending, on the capacity basis of full/window_token_usage."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    SchedulerMetricsReporter,
)
from sglang.srt.managers.scheduler_components.pool_stats_observer import (
    PoolStats,
    WindowPoolStats,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.observability.metrics_collector import (
    SchedulerStats,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, decode_queue
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 64


def _transfer_req(fill_len, *, swa_tail_len=None, host_staged=False):
    # What _pre_alloc leaves on the request: the whole fill allocated, and for
    # a tail-preallocating SWA pool the head [0, fill - tail) already evicted.
    kv = ReqKvInfo(kv_allocated_len=fill_len, kv_committed_len=fill_len)
    if swa_tail_len is not None:
        kv.set_evicted_seqlen("window_128", fill_len - swa_tail_len)
    return SimpleNamespace(req=FakeReq(kv=kv), host_staged=host_staged)


def _queue(reqs):
    queue = object.__new__(DecodePreallocQueue)
    queue.transfer_queue = SimpleNamespace(
        queue=decode_queue(ListKind.PD_RECEIVING, reqs)
    )
    queue.token_to_kv_pool_allocator = SimpleNamespace(page_size=PAGE)
    return queue


def _waiting_req(input_len, output_len):
    return FakeReq(origin_input_ids=[0] * input_len, output_ids=[0] * output_len)


class TestNumTokensPendingPrealloc(CustomTestCase):
    def test_counts_prealloc_and_retracted_reqs(self):
        queue = object.__new__(DecodePreallocQueue)
        queue.queue = decode_queue(
            ListKind.PD_PREALLOC, [SimpleNamespace(req=_waiting_req(100, 0))]
        )
        queue.retracted_queue = IndexedReqList(ListKind.PD_RETRACTED)
        move([_waiting_req(50, 11)], queue.retracted_queue)
        # The last output id of a retracted req is the pending decode input.
        self.assertEqual(queue.num_tokens_pending_prealloc, 100 + 50 + 10)


class TestPreAllocatedTokenCounts(CustomTestCase):
    def test_counts_page_charged_kv_of_transfer_queue_reqs(self):
        queue = _queue(
            [
                _transfer_req(100),  # 2 pages
                _transfer_req(PAGE * 3, swa_tail_len=PAGE),  # 3 full, 1 swa page
                _transfer_req(5000, host_staged=True),  # host-staged: no device KV
            ]
        )
        self.assertEqual(
            queue.pre_allocated_token_counts(("window_128",)),
            (5 * PAGE, {"window_128": 2 * PAGE + PAGE}),
        )

    def test_each_window_is_charged_by_its_own_cursor(self):
        further = "window_64"
        req = _transfer_req(PAGE * 4, swa_tail_len=PAGE * 2)
        req.req.kv.set_evicted_seqlen(further, PAGE * 3)
        self.assertEqual(
            _queue([req]).pre_allocated_token_counts(("window_128", further)),
            (4 * PAGE, {"window_128": 2 * PAGE, further: PAGE}),
        )


def _reporter(*, counts, pool_stats, pending=0):
    reporter = SchedulerMetricsReporter.__new__(SchedulerMetricsReporter)
    reporter.stats = SchedulerStats()
    reporter.scheduler = SimpleNamespace(
        disagg_decode_prealloc_queue=SimpleNamespace(
            queue=[],
            num_tokens_pending_prealloc=pending,
            pre_allocated_token_counts=lambda windows: counts,
        ),
        disagg_decode_transfer_queue=SimpleNamespace(
            queue=[], num_pending_deferred_releases=lambda: 0
        ),
        pool_stats_observer=SimpleNamespace(get_pool_stats=lambda: pool_stats),
        max_total_num_tokens=1000,
    )
    return reporter


def _window(name, capacity):
    return WindowPoolStats(
        name=name,
        sub_pool=name,
        capacity=capacity,
        available_size=0,
        evictable_size=0,
        num_used=0,
        token_usage=0.0,
    )


def _swa_pool_stats(full_capacity, swa_capacity, *further):
    return PoolStats(
        full_num_used=0,
        full_token_usage=0.0,
        full_available_size=0,
        full_evictable_size=0,
        full_capacity=full_capacity,
        windows=(_window("window_128", swa_capacity), *further),
        target_window="window_128",
    )


class TestDecodeQueueStats(CustomTestCase):
    def _update(self, reporter):
        with mock.patch(
            "sglang.srt.managers.scheduler_components.metrics_reporter.get_disagg",
            return_value=SimpleNamespace(
                disaggregation_decode_host_receive_threshold=1
            ),
        ):
            reporter._update_decode_queue_stats(False)

    def test_hybrid_swa_ratios_use_each_pool_capacity(self):
        reporter = _reporter(
            counts=(250, {"window_128": 40}), pool_stats=_swa_pool_stats(1000, 200)
        )
        self._update(reporter)
        self.assertEqual(reporter.stats.prealloc_full_token_usage, 0.25)
        self.assertEqual(
            reporter.stats.prealloc_window_token_usage, {"window_128": 0.2}
        )

    def test_pending_prealloc_share_of_max_total_num_tokens(self):
        reporter = _reporter(
            counts=(0, {"window_128": 0}),
            pool_stats=_swa_pool_stats(1000, 200),
            pending=1500,
        )
        self._update(reporter)
        self.assertEqual(reporter.stats.pending_prealloc_token_usage, 1.5)


if __name__ == "__main__":
    unittest.main()
