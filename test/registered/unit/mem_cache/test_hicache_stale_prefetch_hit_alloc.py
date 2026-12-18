"""Unit tests guarding stale superseded prefetch ops in hit-alloc drain."""

import unittest
from array import array
from collections import defaultdict, deque
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.buffer_mode.storage_existence_cache import (
    StorageExistenceCache,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    PrefetchOperation,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries
from sglang.srt.mem_cache.unified_radix_cache import (
    UnifiedRadixCache,
    _OngoingPrefetch,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_minimal_buffer_cache(page_size: int = 128) -> UnifiedRadixCache:
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.tree_core = SimpleNamespace(page_size=page_size, is_eagle=False)
    cache.host_memory_mode = "buffer_only"
    cache.prefetch_threshold = 2 * page_size
    cache.enable_storage_metrics = False
    cache.storage_metrics_collector = None
    cache.storage_prefetch_retries = StoragePrefetchRetries()
    cache.storage_existence_cache = StorageExistenceCache()
    cache._heals_storage_swa_gap = False
    cache._prefetch_outcome_stats = defaultdict(int)
    cache._storage_prefetch_hit_remaining_by_reqid = {}
    cache.ongoing_prefetch = {}
    cache.components = {}
    cache._record_storage_prefetch_hit = Mock()
    cache._resolve_storage_prefetch_tokens = Mock()
    cache._finish_storage_prefetch = Mock()
    cache.discard_storage_prefetch_accounting = Mock()
    cache._retire_ongoing_prefetch = Mock(
        side_effect=lambda req, *a, **kw: cache.ongoing_prefetch.pop(req, None)
    )
    cache.buffer_pipeline = SimpleNamespace(
        pending_hit_allocs=deque(),
        try_lock_anchor=Mock(return_value=("no_anchor", 0)),
        staged_span_covered=Mock(return_value=False),
        allocate_and_queue_prefetch=Mock(return_value=True),
    )
    cache.cache_controller = SimpleNamespace(
        prefetch_hit_queue=Queue(),
        ack_prefetch_queue=Queue(),
        ack_backup_queue=Queue(),
        host_mem_release_queue=Queue(),
        extra_host_mem_release_queues={},
        prefetch_rate_limited=lambda: False,
        _finish_op_trace=Mock(),
    )
    return cache


class TestStalePrefetchHitAllocGuard(CustomTestCase):
    def test_stale_terminated_op_in_hit_queue_preserves_live_retry(self):
        cache = _make_minimal_buffer_cache()
        handle = CacheRequestHandle("r_retry_term", 0)

        op1 = PrefetchOperation(handle, [1] * 512)
        op1.mark_terminate()
        op1.storage_hit_count = 0
        op1.stats_requested_tokens = 512

        op2 = PrefetchOperation(handle, [1] * 512)
        op2.storage_hit_count = 512
        op2.host_indices = torch.arange(512, dtype=torch.int64)
        cache.ongoing_prefetch[handle] = _OngoingPrefetch(
            0, RadixKey(array("q", [1] * 512)), op2.host_indices, op2, None, {}
        )

        cache.cache_controller.prefetch_hit_queue.put(op1)
        cache._drain_storage_control_queues_impl(
            n_storage_hit=1,
            n_ack_prefetch=0,
            n_backup=0,
            n_release=0,
            extra_release_counts={},
            log_metrics=False,
        )

        self.assertIn(handle, cache.ongoing_prefetch)
        self.assertIs(cache.ongoing_prefetch[handle].operation, op2)
        self.assertEqual(len(cache.buffer_pipeline.pending_hit_allocs), 0)
        cache.discard_storage_prefetch_accounting.assert_not_called()

    def test_stale_hit_op_in_hit_queue_does_not_overwrite_or_park_live_retry(self):
        cache = _make_minimal_buffer_cache()
        handle = CacheRequestHandle("r_retry_hit", 0)

        op1 = PrefetchOperation(handle, [1] * 512)
        op1.storage_hit_count = 512
        op1.stats_requested_tokens = 512

        op2 = PrefetchOperation(handle, [1] * 512)
        op2.storage_hit_count = 512
        op2.host_indices = torch.arange(512, dtype=torch.int64)
        cache.ongoing_prefetch[handle] = _OngoingPrefetch(
            0, RadixKey(array("q", [1] * 512)), op2.host_indices, op2, None, {}
        )

        cache.cache_controller.prefetch_hit_queue.put(op1)
        cache._drain_storage_control_queues_impl(
            n_storage_hit=1,
            n_ack_prefetch=0,
            n_backup=0,
            n_release=0,
            extra_release_counts={},
            log_metrics=False,
        )

        self.assertIs(cache.ongoing_prefetch[handle].operation, op2)
        self.assertEqual(len(cache.buffer_pipeline.pending_hit_allocs), 0)
        cache.buffer_pipeline.allocate_and_queue_prefetch.assert_not_called()
        cache.discard_storage_prefetch_accounting.assert_not_called()

    def test_stale_op_in_pending_hit_allocs_is_dropped_without_touching_live_retry(
        self,
    ):
        for terminated in (True, False):
            with self.subTest(terminated=terminated):
                cache = _make_minimal_buffer_cache()
                handle = CacheRequestHandle("r_parked_retry", 0)

                op1 = PrefetchOperation(handle, [1] * 512)
                if terminated:
                    op1.mark_terminate()
                op1.storage_hit_count = 512
                cache.buffer_pipeline.pending_hit_allocs.append(op1)

                op2 = PrefetchOperation(handle, [1] * 512)
                op2.host_indices = torch.arange(512, dtype=torch.int64)
                cache.ongoing_prefetch[handle] = _OngoingPrefetch(
                    0,
                    RadixKey(array("q", [1] * 512)),
                    op2.host_indices,
                    op2,
                    None,
                    {},
                )

                cache._drain_storage_control_queues_impl(
                    n_storage_hit=0,
                    n_ack_prefetch=0,
                    n_backup=0,
                    n_release=0,
                    extra_release_counts={},
                    log_metrics=False,
                )

                self.assertIn(handle, cache.ongoing_prefetch)
                self.assertIs(cache.ongoing_prefetch[handle].operation, op2)
                self.assertEqual(len(cache.buffer_pipeline.pending_hit_allocs), 0)
                cache.buffer_pipeline.allocate_and_queue_prefetch.assert_not_called()

    def test_aborted_request_with_positive_hit_still_discards_accounting(self):
        cache = _make_minimal_buffer_cache()
        handle = CacheRequestHandle("r_aborted", 0)

        op1 = PrefetchOperation(handle, [1] * 512)
        op1.storage_hit_count = 512
        op1.stats_requested_tokens = 512
        # Request was already aborted and removed from ongoing_prefetch.
        cache.cache_controller.prefetch_hit_queue.put(op1)

        cache._drain_storage_control_queues_impl(
            n_storage_hit=1,
            n_ack_prefetch=0,
            n_backup=0,
            n_release=0,
            extra_release_counts={},
            log_metrics=False,
        )

        cache.discard_storage_prefetch_accounting.assert_called_once_with(handle)

    def test_fresh_hit_checks_ongoing_prefetch_only_once(self):
        class CountingDict(dict):
            def __init__(self):
                super().__init__()
                self.get_calls = 0

            def get(self, key, default=None):
                self.get_calls += 1
                return super().get(key, default)

        cache = _make_minimal_buffer_cache()
        counting = CountingDict()
        cache.ongoing_prefetch = counting
        cache._trim_buffer_prefetch_full_head = Mock(
            side_effect=lambda _req, info, _op, _full, hit: (info, hit, hit)
        )
        handle = CacheRequestHandle("r_fresh", 0)
        op = PrefetchOperation(handle, [1] * 512)
        op.storage_hit_count = 512
        op.stats_requested_tokens = 512
        info = _OngoingPrefetch(0, RadixKey(array("q", [1] * 512)), None, op, None, {})
        counting[handle] = info
        cache.cache_controller.prefetch_hit_queue.put(op)

        cache._drain_storage_control_queues_impl(
            n_storage_hit=1,
            n_ack_prefetch=0,
            n_backup=0,
            n_release=0,
            extra_release_counts={},
            log_metrics=False,
        )

        self.assertEqual(counting.get_calls, 1)
        cache.buffer_pipeline.allocate_and_queue_prefetch.assert_called_once_with(
            op, info, 512, 512
        )


if __name__ == "__main__":
    unittest.main()
