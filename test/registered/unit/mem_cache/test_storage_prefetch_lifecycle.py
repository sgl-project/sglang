"""Staged L3 prefetch lifecycle through the buffer pipeline; no GPU kernels."""

import tempfile
import threading
import unittest
from array import array
from collections import defaultdict, deque
from datetime import timedelta
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.schedule_batch import split_cached_prefix_by_tier
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    IncLockRefResult,
    InitLoadBackParams,
)
from sglang.srt.mem_cache.buffer_mode.pipeline import (
    BufferModePipeline,
    _StagedPrefetch,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import (
    UnifiedRadixCache,
    _OngoingPrefetch,
)
from sglang.srt.mem_cache.utils import get_hash_str
from sglang.srt.multimodal.cache.prefix_identity import (
    MediaCacheSpan,
    MediaPrefixIdentity,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks
from sglang.test.tree_slots import index_slots, tree_slots_of


def _window_hit(req):
    """The one window's ``Req.window_host_hit_lengths`` entry, read off a
    stand-in request."""
    from sglang.srt.managers.req import Req

    return max(Req.window_host_hit_lengths.fget(req).values(), default=0)


register_cpu_ci(est_time=88, suite="base-a-test-cpu")

_REQ = CacheRequestHandle("r", 0)


def _staged_fixture(full_match=2):
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.tree_core = SimpleNamespace(
        page_size=2,
        is_eagle=False,
        enable_storage=True,
        prefetch_anchor_info=lambda node: (None, None),
        match_full_device_prefix=Mock(return_value=(full_match, 1, full_match)),
        collect_full_device_indices=Mock(return_value=torch.arange(8)),
        swa_tombstone_ranges=Mock(
            side_effect=lambda key, start, end, **kwargs: [(start, end)]
        ),
        root_node_handle=lambda extra_key=None: 0,
        inc_full_pin=Mock(),
        dec_full_pin=Mock(),
        empty_match_result=SimpleNamespace(last_device_node=0),
    )
    cache.host_memory_mode = "buffer_only"
    cache.linker = None
    # The one window slot, by the sub-pool name its hits go by.
    cache.__dict__["_window_slot_sub_pools"] = {ComponentType.SWA: "swa"}
    cache.storage_prefetch_retries = StoragePrefetchRetries()
    cache._storage_prefetch_wait = {}
    cache.prefetch_loaded_tokens_by_reqid = {_REQ: 6}
    cache.prefetch_loaded_storage_start_by_reqid = {_REQ: 2}
    cache._storage_prefetch_hit_remaining_by_reqid = {}
    cache.enable_storage_metrics = False
    cache.storage_metrics_collector = None
    cache.ongoing_prefetch = {}
    cache._prefetch_outcome_stats = defaultdict(int)
    # Backup-retry state reset() sets; read by the tick of #47626 (inert here).
    cache._host_capacity_backup_retries = {}
    cache._backup_write_specs = {}
    cache.tree_components = []
    cache.components = {}
    index_slots(cache, cache.components)
    cache.prefetch_threshold = 2
    cache._build_sidecar_transfers = Mock(return_value=[])
    cache.supports_swa = lambda: True
    cache.evict_for_alloc = Mock()
    cache.token_to_kv_pool_allocator = SimpleNamespace(
        full_available_size=Mock(return_value=100), pools_share_memory=False
    )
    cc = HybridCacheController.__new__(HybridCacheController)
    # Worker-thread state __init__ sets; read by the tick of #47617 (inert here, no workers started).
    cc.storage_stop_event = threading.Event()
    cc._storage_worker_failures = {}
    cc.prefetch_thread = cc.prefetch_io_aux_thread = None
    cc.prefetch_sync_thread = cc.backup_thread = None
    cc.pp_prefetch_command_group = None
    cc.page_size = 2
    cc.get_hash_str = get_hash_str
    cc.prefetch_queue = Queue()
    cc.prefetch_tokens_occupied = 6
    cc.prefetch_rate_limited = lambda: False
    cc.load = Mock(return_value=None)
    cc.storage_backend = Mock()
    cc.storage_backend.batch_exists.return_value = 0
    cc.mem_pool_host = SimpleNamespace(
        free=Mock(),
        anchor_entry=SimpleNamespace(host_pool=SimpleNamespace()),
        entry_map={
            PoolName.SWA: SimpleNamespace(
                host_pool=SimpleNamespace(free=Mock()),
            )
        },
    )
    cache.cache_controller = cc
    pipeline = BufferModePipeline.__new__(BufferModePipeline)
    pipeline._cache = cache
    pipeline._swa_component = SimpleNamespace(
        pool_name=PoolName.SWA,
        component_type=ComponentType.SWA,
        full_window_pages=2,
    )
    pipeline._further_window_components = ()
    pipeline.reset()
    cache.buffer_pipeline = pipeline
    pipeline.staged_prefetches[_REQ] = _StagedPrefetch(
        request=_REQ,
        key_tokens=array("q", range(8)),
        extra_key=None,
        cache_salt=None,
        matched_len=2,
        num_tokens=6,
        occupied_tokens=6,
        host_indices=torch.arange(6),
        aux_xfers=[PoolTransfer(name=PoolName.SWA, host_indices=torch.arange(4))],
        hash_values=["a", "b", "c"],
        operation_id=1,
    )
    req = SimpleNamespace(
        rid="r",
        cache_request_handle=_REQ,
        prefix_len=2,
        last_node=1,
        bidir_prefix_len=-1,
        kv=ReqKvInfo(cache_protected_len=2),
        extra_key=None,
        cache_salt=None,
        _user_cache_salt=None,
        host_hit_length=0,
        host_hit_is_storage=False,
        host_loaded_length=0,
        storage_prefetch_last_match_len=4,
        storage_prefetch_retry_attempts=0,
    )
    return cache, pipeline, req


def _hit_drain_fixture():
    """A buffer-mode cache whose hit drain and outcome accounting are real."""
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.host_memory_mode = "buffer_only"
    cache.prefetch_threshold = 2
    cache.enable_storage_metrics = False
    cache.storage_metrics_collector = None
    cache.storage_prefetch_retries = StoragePrefetchRetries()
    cache._storage_prefetch_wait = {}
    cache._prefetch_outcome_stats = defaultdict(int)
    # Backup-retry state reset() sets; read by the tick of #47626 (inert here).
    cache._host_capacity_backup_retries = {}
    cache._backup_write_specs = {}
    cache._storage_prefetch_hit_remaining_by_reqid = {}
    cache._record_storage_prefetch_hit = Mock()
    cache.revoke_pending_prefetch = Mock(wraps=cache.revoke_pending_prefetch)
    cache._retire_ongoing_prefetch = Mock()
    cache.buffer_pipeline = SimpleNamespace(pending_hit_allocs=deque())
    cache.cache_controller = SimpleNamespace(
        _finish_op_trace=Mock(),
        dead_storage_workers=lambda: [],
        prefetch_hit_queue=Queue(),
        ack_prefetch_queue=Queue(),
        ack_backup_queue=Queue(),
        host_mem_release_queue=Queue(),
        extra_host_mem_release_queues={},
    )
    cache.ongoing_prefetch = {}
    return cache


def _terminated_query(cache, rid, hit_tokens):
    handle = CacheRequestHandle(rid, 0)
    operation = SimpleNamespace(
        request_id=rid,
        handle=handle,
        storage_hit_count=hit_tokens,
        stats_requested_tokens=8,
        all_hash_values=None,
        deadline_expired=False,
        is_terminated=lambda: True,
    )
    cache.ongoing_prefetch[handle] = _OngoingPrefetch(
        0, RadixKey(array("q", range(8))), None, operation, None, {}
    )
    cache.cache_controller.prefetch_hit_queue.put(operation)


def _prefetch_fixture(mode, policy="timeout"):
    cache, pipeline, req = _staged_fixture()
    pipeline.staged_prefetches.clear()
    cache.host_memory_mode = mode
    if mode == "cache":
        cache.buffer_pipeline = None
    cache.prefetch_stop_policy = policy
    cache.prefetch_timeout_base = 1.0
    cache.prefetch_timeout_per_page = 0.25
    cache.pp_rank = 0
    cache._all_reduce = lambda tensor, op: None
    cache.inc_host_lock_ref = Mock()
    cache.dec_host_lock_ref = Mock()
    cache.cache_controller.pp_prefetch_decisions = {}
    return cache, req


def _timeout_fixture(mode="buffer_only", policy="timeout"):
    cache, _ = _prefetch_fixture(mode, policy)
    cache.cache_controller.prefetch_tokens_occupied = 0
    cache.prefetch_from_storage(_REQ, 0, list(range(8)))
    return cache, cache.ongoing_prefetch[_REQ].operation


def _arm_tick(cache, sync_counts=False):
    """Let check_hicache_events run on the CPU fixture: the drains are
    stubbed, the deadline vote and the polls are real. With sync_counts the
    ready-count sync is real too (gloo path, empty queues), so its piggybacked
    live-prefetch digest check runs."""
    cache.pp_size = 1
    cache.enable_storage = True
    cache._bound_async_work = Mock()
    cache.flush_pending_backups = Mock()
    if sync_counts:
        cc = cache.cache_controller
        cache.tree_core.write_back_duplicate_reclaim_digest = 0
        cache._shm_count_exchange = lambda: None
        cc.ack_write_queue = []
        cc.ack_load_queue = []
        for name in (
            "prefetch_hit_queue",
            "ack_prefetch_queue",
            "ack_backup_queue",
            "host_mem_release_queue",
        ):
            setattr(cc, name, Queue())
        cc.extra_host_mem_release_queues = {}
    else:
        cache._sync_hicache_ready_counts = Mock(return_value=(0, 0, (0, 0, 0, 0), ()))
    cache.writing_check = Mock()
    cache.loading_check = Mock()
    cache._drain_storage_control_queues_impl = Mock()


def _counting_all_reduce(reduces):
    """Records each collective's agreed (post-reduce) value and op."""

    def all_reduce(tensor, op):
        torch.distributed.all_reduce(tensor, op=op)
        reduces.append((tensor.tolist(), op))

    return all_reduce


def _assert_ranks_agree(snapshot):
    snapshots = [None, None]
    torch.distributed.all_gather_object(snapshots, snapshot)
    assert snapshots[0] == snapshots[1], snapshots


def _two_rank_divergent_live_sets(rank, rendezvous):
    """The #30760 shape after a verdict: a True poll retires per rank, so a
    rank that left the admission loop early holds one more live prefetch than
    its peer. The next tick must raise on both ranks at the ready-count sync
    instead of voting on tensors of different length (a hang until the gloo
    timeout)."""
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        cache, _ = _timeout_fixture()
        _arm_tick(cache, sync_counts=True)
        reduces = []
        cache._all_reduce = _counting_all_reduce(reduces)
        other = CacheRequestHandle("r1", 0)
        cache.prefetch_from_storage(other, 0, list(range(8)))
        handles = [_REQ, other]
        min_op, max_op = torch.distributed.ReduceOp.MIN, torch.distributed.ReduceOp.MAX
        with patch("time.perf_counter", return_value=100.0):
            for handle in handles:
                assert not cache.check_prefetch_progress(handle)
        with patch("time.perf_counter", return_value=103.0):
            cache.check_hicache_events()
            assert [op for _, op in reduces] == [min_op, max_op], reduces
            assert reduces[1][0] == [1, 1], reduces
            # Rank 1 trips batch_is_full after one request; rank 0 polls both.
            for handle in handles[: 2 - rank]:
                assert cache.check_prefetch_progress(handle)
            assert len(cache.ongoing_prefetch) == rank
            try:
                cache.check_hicache_events()
            except AssertionError as error:
                outcome = "diverged" in str(error)
            else:
                outcome = "no raise"
        # Same tick, every rank: the sync raised before any vote was issued.
        _assert_ranks_agree((outcome, [op for _, op in reduces]))
        assert outcome is True
        assert [op for _, op in reduces] == [min_op, max_op, min_op]
    finally:
        torch.distributed.destroy_process_group()


class TestWaitingStorageSpan(unittest.TestCase):
    def test_media_identity_survives_prefetch_trim_and_staging(self):
        cache, pipeline, req = _staged_fixture(full_match=4)
        pipeline.staged_prefetches.clear()
        identity = MediaPrefixIdentity.from_spans(
            [MediaCacheSpan(1, 2, bytes(32)), MediaCacheSpan(6, 7, bytes([1]) * 32)]
        )
        cache.prefetch_from_storage(
            _REQ,
            0,
            list(range(2, 8)),
            matched_prefix_tokens=[0, 1],
            media_identity=identity,
        )
        info = cache.ongoing_prefetch[_REQ]
        self.assertEqual(info.prefetch_key.media_identity, identity.slice(2, 8))
        self.assertEqual(
            pipeline.prefetch_prefix_key(_REQ).media_identity, identity.slice(0, 2)
        )
        operation = info.operation
        # Use the real trim path: the retained suffix must keep prior media history.
        operation.hash_value = ["a", "b", "c"]
        operation.all_hash_values = list(operation.hash_value)
        info, hit_tokens, _ = cache._trim_buffer_prefetch_full_head(
            _REQ, info, operation, 4, 6
        )
        self.assertEqual(info.prefetch_key.media_identity, identity.slice(4, 8))
        self.assertEqual(
            pipeline.prefetch_prefix_key(_REQ).media_identity, identity.slice(0, 4)
        )
        info = info._replace(host_indices=torch.arange(4))
        staged = pipeline._build_staged_prefetch(
            _REQ,
            info,
            list(range(4)),
            hit_tokens,
            ["b", "c"],
            [],
            4,
            media_identity=identity,
        )
        self.assertEqual(staged.media_identity, identity)
        pipeline.staged_prefetches[_REQ] = staged
        self.assertTrue(pipeline.prepare_staged_prefetch(req))
        matched_key = cache.tree_core.match_full_device_prefix.call_args.args[0]
        self.assertEqual(matched_key.media_identity, identity)

    def test_query_result_waits_for_scheduler_acceptance(self):
        cache, pipeline, _ = _staged_fixture()
        pipeline.staged_prefetches.clear()
        operation = SimpleNamespace(
            storage_start=2,
            storage_hit_count=6,
            host_indices=torch.arange(6),
        )
        cache.ongoing_prefetch[_REQ] = _OngoingPrefetch(
            0, RadixKey(range(6)), None, operation, None, {}
        )

        self.assertIsNone(cache.waiting_storage_span(_REQ))
        cache.ongoing_prefetch[_REQ] = cache.ongoing_prefetch[_REQ]._replace(
            host_indices=operation.host_indices
        )
        self.assertEqual(cache.waiting_storage_span(_REQ), (2, 8))

    def test_accepted_span_uses_logical_length_not_worker_progress(self):
        for host_length in (0, 2, 6):
            with self.subTest(host_length=host_length):
                cache, pipeline, _ = _staged_fixture()
                pipeline.staged_prefetches.clear()
                operation = SimpleNamespace(
                    storage_start=2,
                    storage_hit_count=6,
                    host_indices=None,
                    completed_tokens=0,
                    is_terminated=Mock(return_value=True),
                )
                cache.ongoing_prefetch[_REQ] = _OngoingPrefetch(
                    0,
                    RadixKey(range(6)),
                    torch.arange(host_length),
                    operation,
                    None,
                    {},
                )

                self.assertEqual(cache.waiting_storage_span(_REQ), (2, 8))
                operation.completed_tokens = 4
                self.assertEqual(cache.waiting_storage_span(_REQ), (2, 8))
                operation.is_terminated.assert_not_called()
                del cache.ongoing_prefetch[_REQ]
                self.assertIsNone(cache.waiting_storage_span(_REQ))

    def test_staged_span_disappears_when_the_hold_is_released(self):
        cache, pipeline, _ = _staged_fixture()
        self.assertEqual(cache.waiting_storage_span(_REQ), (2, 8))
        self.assertIsNone(cache.waiting_storage_span(CacheRequestHandle("r", 1)))

        pipeline.release_staged_hold(_REQ)

        self.assertIsNone(cache.waiting_storage_span(_REQ))


class TestWindowedPrefetch(CustomTestCase):
    def _offer(self, mode="cache", *, poll_lookup=False):
        cache, req = _prefetch_fixture(mode)
        cache.prefetch_window = Mock()
        cc = cache.cache_controller
        cc.prefetch_rate_limited = Mock(return_value=False)
        cc.allocate_storage_hit = Mock(return_value=(torch.arange(4), 4))
        cc.prefetch_buffer = Queue()
        cc.prefetch_hit_queue = Queue()
        cc.ack_prefetch_queue = Queue()
        cc.ack_backup_queue = Queue()
        cc.host_mem_release_queue = Queue()
        # Existing reads own these slots. A queued lookup must not touch them.
        cc.prefetch_tokens_occupied = 6
        cache.prefetch_from_storage(
            _REQ, 1, list(range(2, 10)), matched_prefix_tokens=[0, 1]
        )
        op = cc.prefetch_queue.get_nowait()
        if poll_lookup:
            self.assertFalse(cache.check_prefetch_progress(_REQ))
        op.storage_hit_count = 4
        op.hash_value = ["a", "b"]
        op.all_hash_values = None
        cc.prefetch_hit_queue.put(op)
        cache._drain_storage_control_queues_impl(1, 0, 0, 0, {}, False)
        request, end, start = cache.prefetch_window.offer.call_args.args
        self.assertEqual((request, end), (_REQ, 6))
        cc.prefetch_rate_limited.assert_not_called()
        cc.allocate_storage_hit.assert_not_called()
        cache.inc_host_lock_ref.assert_not_called()
        self.assertEqual(cc.prefetch_tokens_occupied, 6)
        return cache, req, start

    def test_window_wait_does_not_spend_read_timeout(self):
        """Polling a slow lookup must not expire a hit waiting for a window slot."""
        for mode in ("cache", "buffer_only"):
            with self.subTest(mode=mode), patch("time.perf_counter") as clock:
                clock.return_value = 100.0
                cache, req, start = self._offer(mode, poll_lookup=True)
                op = cache.ongoing_prefetch[_REQ].operation
                clock.return_value = 110.0  # Longer than the two-second budget.
                cache._vote_prefetch_deadlines()
                self.assertFalse(op.is_terminated())

                if mode == "cache":
                    req.last_host_node = 1
                    cache.tree_core.is_root = lambda node: True
                else:
                    # Admission polls the blocked head while a write ACK frees pages.
                    self.assertFalse(cache.check_prefetch_progress(_REQ))
                    cache.buffer_pipeline.anchor_lock_cap_tokens = 100
                    cache.buffer_pipeline.staged_span_covered = Mock(return_value=False)
                    cache.cache_controller.can_fit_prefetch_host_buffers = Mock(
                        return_value=True
                    )
                clock.return_value = 111.0
                start(req)
                self.assertIs(cache.cache_controller.prefetch_buffer.get_nowait(), op)

                # The ACK wait would have expired, but the read still has time.
                clock.return_value = 112.25
                cache._vote_prefetch_deadlines()
                self.assertFalse(op.is_terminated())
                # A stalled read must expire even without another admission poll.
                clock.return_value = 114.0
                cache._vote_prefetch_deadlines()
                self.assertTrue(op.is_terminated())
                self.assertTrue(op.deadline_expired)

    def test_cache_charges_actual_read_and_pins_published_host_node(self):
        cache, req, start = self._offer()
        cc = cache.cache_controller
        req.last_host_node = 2  # Same length, different live node after lookup.
        cache.tree_core.is_root = lambda node: False
        cache.tree_core.is_backuped = lambda node: True
        start(req)
        cache.inc_host_lock_ref.assert_called_once_with(2)
        cache.prefetch_window.protect_device.assert_called_once_with(
            _REQ, req.last_node
        )
        self.assertEqual(cc.prefetch_tokens_occupied, 10)
        op = cc.prefetch_buffer.get_nowait()
        op.completed_tokens = 4
        cache.tree_core.insert_host = Mock(
            return_value=SimpleNamespace(
                inserted_host_node=3,
                prefix_len=0,
                host_insert_dropped=False,
                cache_actions=[],
            )
        )
        cache.tree_core.commit_hicache_transfers = Mock()
        cache._handle_prefetch_result(op)
        self.assertEqual(cc.prefetch_tokens_occupied, 6)
        cache.prefetch_window.protect_host.assert_called_once_with(_REQ, 3)
        cache.prefetch_window.release.assert_not_called()
        cache.dec_host_lock_ref.assert_called_once()
        cache._abandon_attempt(_REQ)
        cache.prefetch_window.release.assert_called_once_with(_REQ)

    def test_cancel_before_start_does_not_debit_another_read(self):
        cache, req, start = self._offer()
        cache._abandon_attempt(_REQ)
        start(req)
        cache.prefetch_window.release.assert_called_once_with(_REQ)
        cache.cache_controller.allocate_storage_hit.assert_not_called()
        cache.dec_host_lock_ref.assert_not_called()
        self.assertEqual(cache.cache_controller.prefetch_tokens_occupied, 6)

    def test_shrunk_prefix_replans_without_charging_or_reading(self):
        cache, req, start = self._offer()
        # The prefix can disappear while the head waits for a write ACK.
        with patch("time.perf_counter", return_value=100.0):
            self.assertFalse(cache.check_prefetch_progress(_REQ))
        req.prefix_len = 0
        req.last_host_node = 0
        start(req)
        self.assertEqual(cache.ongoing_prefetch, {})
        cache.prefetch_window.release.assert_called_once_with(_REQ)
        cache.cache_controller.allocate_storage_hit.assert_not_called()
        self.assertEqual(cache.cache_controller.prefetch_tokens_occupied, 6)
        self.assertEqual(
            cache.storage_prefetch_retries.pop_ready([req], 0, 8), [(req, 6)]
        )
        # The replacement query shares the handle, but has not been polled.
        cache.prefetch_from_storage(_REQ, 0, list(range(8)), storage_hit_end=6)
        with patch("time.perf_counter", return_value=110.0):
            cache._vote_prefetch_deadlines()
        self.assertFalse(cache.ongoing_prefetch[_REQ].operation.is_terminated())

    def test_buffer_declines_unprotected_read_above_anchor_cap(self):
        cache, req, start = self._offer("buffer_only")
        pipeline = cache.buffer_pipeline
        pipeline.try_lock_anchor = Mock(return_value=("cap_skip", 2))
        pipeline.allocate_and_queue_prefetch = Mock()
        start(req)
        pipeline.allocate_and_queue_prefetch.assert_not_called()
        cache.prefetch_window.release.assert_called_once_with(_REQ)
        self.assertFalse(cache.ongoing_prefetch)

    def test_buffer_pressure_cannot_bypass_window_via_parked_hits(self):
        cache, req, start = self._offer("buffer_only")
        cache.cache_controller.prefetch_rate_limited.return_value = True
        start(req)
        self.assertFalse(cache.buffer_pipeline.pending_hit_allocs)
        self.assertFalse(cache.ongoing_prefetch)
        cache.prefetch_window.release.assert_called_once_with(_REQ)
        self.assertEqual(cache.cache_controller.prefetch_tokens_occupied, 6)


class TestStoragePrefetchTimeout(unittest.TestCase):
    def test_polls_never_reduce_and_the_tick_votes_once(self):
        """N waiting requests polled in one pass issue no collective; the tick
        issues exactly one MAX vote packed over every live prefetch, and only
        that vote can expire a request, however late its poll."""
        cache, _ = _timeout_fixture()
        polled = [_REQ] + [CacheRequestHandle(f"r{i}", 0) for i in range(1, 4)]
        never_polled = CacheRequestHandle("parked", 0)
        for handle in polled[1:] + [never_polled]:
            cache.prefetch_from_storage(handle, 0, list(range(8)))
        _arm_tick(cache)
        reduces = []
        cache._all_reduce = lambda tensor, op: reduces.append((tensor.tolist(), op))
        max_op = torch.distributed.ReduceOp.MAX

        with patch("time.perf_counter", return_value=100.0):
            for handle in polled:
                self.assertFalse(cache.check_prefetch_progress(handle))
        self.assertEqual(reduces, [])
        with patch("time.perf_counter", return_value=100.5):
            cache.check_hicache_events()
        self.assertEqual(reduces, [([0, 0, 0, 0, 0], max_op)])

        # Budget 1.0 + 4 pages * 0.25 is long spent, yet a poll cannot cut.
        with patch("time.perf_counter", return_value=200.0):
            for handle in polled:
                self.assertFalse(cache.check_prefetch_progress(handle))
            self.assertEqual(len(reduces), 1)
            cache.check_hicache_events()
            # A wait that never started (no blocked poll) contributes 0.
            self.assertEqual(reduces[1], ([1, 1, 1, 1, 0], max_op))
            # The vote terminates (the worker and the hit drain stop spending
            # on the span); the poll retires, with the deadline reason.
            self.assertFalse(
                cache.ongoing_prefetch[never_polled].operation.is_terminated()
            )
            for handle in polled:
                self.assertTrue(cache._storage_prefetch_wait[handle].expired)
                self.assertTrue(
                    cache.ongoing_prefetch[handle].operation.is_terminated()
                )
                self.assertTrue(cache.check_prefetch_progress(handle))
        self.assertEqual(list(cache.ongoing_prefetch), [never_polled])
        self.assertEqual(cache.storage_prefetch_retries._pending, {})
        self.assertEqual(len(reduces), 2)

        # The other policies never vote, and no live prefetch means no collective.
        for policy in ("best_effort", "wait_complete"):
            cache.prefetch_stop_policy = policy
            cache.check_hicache_events()
        cache.prefetch_stop_policy = "timeout"
        cache.ongoing_prefetch.clear()
        cache.check_hicache_events()
        self.assertEqual(len(reduces), 2)

    def test_divergent_live_prefetch_sets_raise_on_every_rank_in_the_same_tick(
        self,
    ):
        """Uneven polls after a verdict leave the ranks with different live
        prefetch sets; the next tick's ready-count sync fails loud on both
        ranks before the vote could be issued with mismatched lengths."""
        with tempfile.TemporaryDirectory() as tmpdir:
            fork_ranks(
                _two_rank_divergent_live_sets, args=(f"{tmpdir}/gloo",), nprocs=2
            )


class TestStagedPrefetchLifecycle(unittest.TestCase):
    def test_trim_and_stage_preserve_raw_token_boundaries(self):
        for bigram in (False, True):
            for trims in ((2,), (2, 2), (8,), (2, 6)):
                with self.subTest(bigram=bigram, trims=trims):
                    cache, pipeline, req = _staged_fixture()
                    pipeline.staged_prefetches.clear()
                    cache.tree_core.is_eagle = bigram
                    tokens = array("q", range(10 + int(bigram)))
                    cache.prefetch_from_storage(
                        req.cache_request_handle,
                        0,
                        tokens[2:],
                        matched_prefix_tokens=tokens[:2],
                        storage_hit_end=10,
                    )
                    info = cache.ongoing_prefetch[req.cache_request_handle]
                    operation = info.operation
                    self.assertEqual(len(info.prefetch_key), 8)
                    self.assertTrue(operation.assume_stored)
                    operation.hash_value = ["h0", "h1", "h2", "h3"]
                    operation.storage_hit_count = 8
                    self.assertIsNone(
                        cache.waiting_storage_span(req.cache_request_handle)
                    )
                    matched_len, hit_tokens = 2, 8
                    for trim in trims:
                        matched_len += trim
                        info, hit_tokens, aux_tokens = (
                            cache._trim_buffer_prefetch_full_head(
                                req.cache_request_handle,
                                info,
                                operation,
                                matched_len,
                                hit_tokens,
                            )
                        )
                        self.assertEqual(aux_tokens, 8)
                        self.assertEqual(
                            pipeline._prefetch_prefix_ctx[req.cache_request_handle][0],
                            list(tokens[:matched_len]),
                        )
                        self.assertEqual(
                            list(info.prefetch_key.raw_token_ids()),
                            list(tokens[matched_len:]),
                        )
                    # A capacity retry must retain the endpoint even when
                    # there is no FULL suffix and only SWA remains to load.
                    cache.tree_core.match_full_device_prefix.return_value = (
                        matched_len,
                        1,
                        matched_len,
                    )
                    pipeline.anchor_lock_cap_tokens = 100
                    pipeline.try_lock_anchor(req.cache_request_handle, hit_tokens)
                    anchor_key = (
                        cache.tree_core.match_full_device_prefix.call_args.args[0]
                    )
                    self.assertEqual(anchor_key.raw_token_ids(), tokens)
                    pipeline.release_anchor_lock(req.cache_request_handle)
                    cache.tree_core.match_full_device_prefix.reset_mock()
                    swa = PoolTransfer(name=PoolName.SWA, host_indices=torch.arange(4))
                    operation.pool_transfers = [swa]
                    operation.host_indices = torch.arange(hit_tokens)
                    operation.buffer_host_occupied_units = hit_tokens
                    cache.ongoing_prefetch[req.cache_request_handle] = info._replace(
                        host_indices=operation.host_indices, comp_xfers={"swa": [swa]}
                    )
                    cache.cache_controller.prefetch_tokens_occupied = hit_tokens
                    cache.storage_existence_cache = Mock()
                    if hit_tokens:
                        self.assertEqual(
                            cache.waiting_storage_span(req.cache_request_handle),
                            (matched_len, 10),
                        )
                    pipeline.stage_completed_prefetch(
                        req.cache_request_handle, hit_tokens, operation.hash_value
                    )
                    held = pipeline.staged_prefetches[req.cache_request_handle]
                    self.assertEqual(held.key_tokens, tokens)
                    self.assertEqual(held.matched_len, matched_len)
                    self.assertEqual(held.num_tokens, hit_tokens)
                    self.assertEqual(
                        cache.waiting_storage_span(req.cache_request_handle),
                        (matched_len, 10),
                    )
                    self.assertEqual(
                        len(RadixKey(held.key_tokens, is_bigram=bigram)), 10
                    )
                    # A joint match counts bigrams, not their extra raw boundary token.
                    req.prefix_len = 10
                    req.kv.cache_protected_len = 10
                    self.assertTrue(pipeline.prepare_staged_prefetch(req))
                    self.assertFalse(pipeline.has_staged(req.cache_request_handle))
                    cache.tree_core.match_full_device_prefix.assert_not_called()

    def test_storage_credit_starts_at_the_joint_device_match(self):
        """At admission, storage is credited with everything past the device's
        joint FULL+aux match, resident FULL the fetched aux tail unlocks
        included; only hit tokens that match covers are device_covered."""
        cache, pipeline, req = _staged_fixture()
        pipeline.staged_prefetches.clear()
        handle = req.cache_request_handle
        tokens = array("q", range(10))
        cache.prefetch_from_storage(
            handle,
            0,
            tokens[2:],
            matched_prefix_tokens=tokens[:2],
            storage_hit_end=10,
        )
        info = cache.ongoing_prefetch[handle]
        operation = info.operation
        operation.hash_value = ["h0", "h1", "h2", "h3"]
        operation.storage_hit_count = 8
        collector = cache.storage_metrics_collector = Mock()
        cache._storage_prefetch_hit_remaining_by_reqid[handle] = 8
        # FULL [2, 8) is on device: only [8, 10) and the SWA tail are fetched.
        info, hit_tokens, _ = cache._trim_buffer_prefetch_full_head(
            handle, info, operation, 8, 8
        )
        swa = PoolTransfer(name=PoolName.SWA, host_indices=torch.arange(4))
        operation.pool_transfers = [swa]
        operation.host_indices = torch.arange(hit_tokens)
        cache.ongoing_prefetch[handle] = info._replace(
            host_indices=operation.host_indices, comp_xfers={"swa": [swa]}
        )
        cache.storage_existence_cache = Mock()
        pipeline.stage_completed_prefetch(handle, hit_tokens, operation.hash_value)

        # A twin made [0, 6) jointly reusable while the fetch was held.
        cache.tree_core.match_full_device_prefix.return_value = (8, 1, 8)
        req.prefix_len = 6
        self.assertTrue(pipeline.prepare_staged_prefetch(req))
        self.assertEqual(
            split_cached_prefix_by_tier(
                prefix_len=10,
                host_hit_len=req.host_hit_length,
                storage_hit_len=req.storage_hit_length,
                storage_hit_start=req.storage_hit_start,
                host_hit_is_storage=req.host_hit_is_storage,
            ),
            (6, 0, 4),
        )
        collector.log_storage_prefetch_unfulfilled_tokens.assert_not_called()
        cache._settle_storage_prefetch_hit(handle, credited_tokens=4)
        collector.log_storage_prefetch_unfulfilled_tokens.assert_called_once_with(
            4, "device_covered"
        )

    def test_next_pass_uses_fresh_joint_match(self):
        cache, pipeline, req = _staged_fixture(full_match=8)
        self.assertTrue(cache.buffer_pipeline.prepare_staged_prefetch(req))
        self.assertEqual(
            (
                req.host_hit_length,
                _window_hit(req),
            ),
            (0, 4),
        )
        self.assertEqual(req.kv.cache_protected_len, 8)
        plan = req.staged_prefetch_plan
        self.assertIs(
            plan.key.token_ids,
            pipeline.staged_prefetches[req.cache_request_handle].key_tokens,
        )
        cache.tree_core.match_full_device_prefix.assert_called_once()
        # A twin finished first: the next pass's joint match runs past the
        # staged span and is kept as is (a shrink would strand its recompute).
        req.prefix_len = 12
        req.last_node = 9
        req.kv.cache_protected_len = 12
        self.assertTrue(cache.buffer_pipeline.prepare_staged_prefetch(req))
        self.assertIsNone(req.staged_prefetch_plan)
        self.assertEqual(req.prefix_len, 12)
        self.assertEqual((req.last_node, req.kv.cache_protected_len), (9, 12))
        self.assertEqual(
            (
                req.host_hit_length,
                _window_hit(req),
            ),
            (0, 0),
        )
        self.assertFalse(pipeline.has_staged(req.cache_request_handle))
        self.assertEqual(cache.cache_controller.prefetch_tokens_occupied, 0)
        cache.cache_controller.mem_pool_host.free.assert_called_once()
        cache.tree_core.match_full_device_prefix.assert_called_once()

    def test_capacity_retry_keeps_buffers_without_a_storage_retry(self):
        for available in (0, 100):
            with self.subTest(full_available=available):
                cache, pipeline, req = _staged_fixture()
                cache.cache_controller.load.return_value = None
                cache.token_to_kv_pool_allocator.full_available_size.return_value = (
                    available
                )
                held = pipeline.staged_prefetches[req.cache_request_handle]
                pipeline.anchor_lock_cap_tokens = 8
                pipeline.set_prefix_ctx(req.cache_request_handle, [0, 1])
                self.assertEqual(
                    pipeline.try_lock_anchor(req.cache_request_handle, 0), ("locked", 2)
                )
                anchor = pipeline.anchor_locks[req.cache_request_handle]
                cache.tree_core.match_full_device_prefix.reset_mock()
                for attempt in range(1, 4):
                    req.prefix_len = 2
                    self.assertTrue(cache.buffer_pipeline.prepare_staged_prefetch(req))
                    self.assertIsNone(
                        cache.init_load_back(
                            InitLoadBackParams(
                                best_match_node=None,
                                host_hit_length=req.host_hit_length,
                                req=req,
                            )
                        )
                    )
                    self.assertIs(
                        pipeline.staged_prefetches[req.cache_request_handle], held
                    )
                    self.assertIs(
                        pipeline.anchor_locks[req.cache_request_handle], anchor
                    )
                    self.assertEqual(pipeline.anchor_locked_tokens_, 2)
                    self.assertEqual(
                        cache.storage_prefetch_retries.pop_ready([req], 0, 8), []
                    )
                    self.assertEqual(
                        cache.tree_core.match_full_device_prefix.call_count, attempt
                    )
                    self.assertEqual(
                        cache.tree_core.collect_full_device_indices.call_count, attempt
                    )
                cache.cache_controller.mem_pool_host.free.assert_not_called()
                self.assertEqual(cache.cache_controller.prefetch_tokens_occupied, 6)
                cache.tree_core.dec_full_pin.assert_not_called()
                pipeline.release_staged_hold(req.cache_request_handle)
                cache.tree_core.dec_full_pin.assert_called_once_with(anchor.node_id)
                self.assertEqual(pipeline.anchor_locked_tokens_, 0)

    def test_next_pass_replans_growth_and_refetches_anchor_loss_once(self):
        cache, pipeline, req = _staged_fixture()
        self.assertTrue(cache.buffer_pipeline.prepare_staged_prefetch(req))
        self.assertEqual(
            (
                req.host_hit_length,
                _window_hit(req),
            ),
            (6, 4),
        )

        # Tree changes occur while queued, before the next preparation pass.
        cache.tree_core.match_full_device_prefix.return_value = (6, 1, 6)
        req.prefix_len = 2
        self.assertTrue(cache.buffer_pipeline.prepare_staged_prefetch(req))
        self.assertEqual(
            (
                req.host_hit_length,
                _window_hit(req),
            ),
            (2, 4),
        )
        self.assertTrue(pipeline.has_staged(req.cache_request_handle))
        self.assertEqual(cache.storage_prefetch_retries.pop_ready([req], 0, 8), [])

        cache.tree_core.match_full_device_prefix.return_value = (0, 0, 0)
        req.prefix_len = 0
        self.assertFalse(cache.buffer_pipeline.prepare_staged_prefetch(req))
        self.assertFalse(pipeline.has_staged(req.cache_request_handle))
        self.assertEqual(
            cache.storage_prefetch_retries.pop_ready([req], 0, 8), [(req, 8)]
        )
        self.assertEqual(cache.storage_prefetch_retries.pop_ready([req], 0, 8), [])
        self.assertEqual(cache.cache_controller.prefetch_tokens_occupied, 0)
        cache.cache_controller.load.assert_not_called()

    def test_retry_budget_bounds_reissues_and_paces_capacity_misses(self):
        """Past --hicache-storage-prefetch-retry-max-attempts a request stops
        re-issuing; a rate-limited cache-mode query is paced, not re-issued."""
        retries = StoragePrefetchRetries()
        head = SimpleNamespace(rid="head", storage_prefetch_retry_attempts=0)
        req = SimpleNamespace(rid="r", storage_prefetch_retry_attempts=8)
        retries.refetch(req.rid, 8)
        self.assertEqual(retries.pop_ready([head, req], 0, 8), [])
        req.storage_prefetch_retry_attempts = 7
        retries.refetch(req.rid, 8)
        self.assertEqual(retries.pop_ready([head, req], 0, 8), [(req, 8)])
        # A paced retry yields to the queue head; an immediate one is re-issued.
        retries.poll_miss(head.rid)
        retries.refetch(req.rid, 8)
        self.assertEqual(retries.pop_ready([head, req], 2, 8), [(req, 8)])

        cache, _, req = _staged_fixture()
        cache.host_memory_mode = "cache"
        cache.buffer_pipeline = None
        cache.cache_controller.prefetch_rate_limited = lambda: True
        tokens = array("q", range(10))
        cache.prefetch_from_storage(
            req.cache_request_handle,
            0,
            tokens[2:],
            matched_prefix_tokens=tokens[:2],
            storage_hit_end=10,
        )
        self.assertEqual(cache.ongoing_prefetch, {})
        retries = cache.storage_prefetch_retries
        self.assertEqual(retries.pop_ready([head, req], 2, 8), [])
        self.assertEqual(retries.pop_ready([head, req], 2, 8), [])
        self.assertEqual(retries.pop_ready([head, req], 2, 8), [(req, 10)])

    def test_staged_hold_drops_after_bounded_admission_deferrals(self):
        """A hold that cannot be materialized after max_staged_admission_defers
        passes is released, and the request re-plans without a new L3 query."""
        cache, pipeline, req = _staged_fixture()
        cache.cache_controller.load.return_value = None
        pipeline.max_staged_admission_defers = 3
        params = lambda: InitLoadBackParams(None, req.host_hit_length, req=req)
        for attempt in range(1, 4):
            req.prefix_len = 2
            self.assertTrue(pipeline.prepare_staged_prefetch(req))
            self.assertIsNone(cache.init_load_back(params()))
            self.assertEqual(pipeline.has_staged(req.cache_request_handle), attempt < 3)
        self.assertEqual(cache.cache_controller.prefetch_tokens_occupied, 0)
        self.assertEqual(cache.storage_prefetch_retries.pop_ready([req], 0, 8), [])
        self.assertTrue(pipeline.prepare_staged_prefetch(req))
        self.assertEqual((req.staged_prefetch_plan, req.storage_hit_length), (None, 0))

    def test_controller_terminated_query_counts_as_an_l3_miss(self):
        """A query the controller terminated (store miss or short hit) must feed
        the L3-miss counters, or a store that lost pages reads as zero misses."""
        cache = _hit_drain_fixture()
        _terminated_query(cache, "miss", hit_tokens=0)
        _terminated_query(cache, "short", hit_tokens=2)
        cache._drain_storage_control_queues_impl(
            n_storage_hit=2,
            n_ack_prefetch=0,
            n_backup=0,
            n_release=0,
            extra_release_counts={},
            log_metrics=False,
        )
        stats = cache._prefetch_outcome_stats
        self.assertEqual(
            (
                stats["revoked_full_miss"],
                stats["revoked_insufficient"],
                stats["l3_miss_tokens"],
            ),
            (1, 1, 14),
        )
        self.assertEqual(cache.revoke_pending_prefetch.call_count, 2)
        head = SimpleNamespace(rid="head", storage_prefetch_retry_attempts=0)
        req = SimpleNamespace(rid="miss", storage_prefetch_retry_attempts=0)
        retries = cache.storage_prefetch_retries
        self.assertEqual(retries.pop_ready([head, req], 1, 8), [])
        self.assertEqual(retries.pop_ready([head, req], 1, 8), [(req, None)])

    def test_unservable_anchor_declines_before_any_staging(self):
        """A resident but unreadable device prefix must decline the fetch
        outright: nothing is allocated or parked for a retry, and the loss is
        counted under its own reason rather than anchor loss or host capacity."""
        cache = _hit_drain_fixture()
        handle = CacheRequestHandle("unservable", 0)
        operation = SimpleNamespace(
            request_id="unservable",
            handle=handle,
            storage_hit_count=6,
            stats_requested_tokens=8,
            is_terminated=lambda: False,
            all_hash_values=None,
            deadline_expired=False,
        )
        cache.ongoing_prefetch[handle] = _OngoingPrefetch(
            0, RadixKey(array("q", range(8))), None, operation, None, {}
        )
        cache.buffer_pipeline.try_lock_anchor = Mock(return_value=("unservable", 2))
        cache.cache_controller.prefetch_rate_limited = lambda: False
        cache.cache_controller.prefetch_hit_queue.put(operation)
        cache._storage_prefetch_hit_remaining_by_reqid[handle] = 6
        cache.storage_metrics_collector = Mock()
        cache._drain_storage_control_queues_impl(
            n_storage_hit=1,
            n_ack_prefetch=0,
            n_backup=0,
            n_release=0,
            extra_release_counts={},
            log_metrics=False,
        )
        stats = cache._prefetch_outcome_stats
        self.assertEqual(
            (stats["declined_unservable_prefix"], stats["declined_anchor_lost"]),
            (1, 0),
        )
        self.assertEqual(list(cache.buffer_pipeline.pending_hit_allocs), [])
        cache.revoke_pending_prefetch.assert_called_once_with(
            handle, reason="unservable_prefix"
        )
        collector = cache.storage_metrics_collector
        collector.log_storage_prefetch_unfulfilled_tokens.assert_called_once_with(
            6, "unservable_prefix"
        )


class TestPrefetchWindowAdvance(CustomTestCase):
    def _new_cache(self):
        return UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=self.gpu,
                page_size=1,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )

    def setUp(self):
        from sglang.srt.managers.scheduler_components.prefetch_window import (
            PrefetchWindow,
        )
        from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator

        self.started, self.abandoned, self.pins = [], [], []
        self.gpu = TokenToKVPoolAllocator(64, torch.float16, "cpu", None, False)
        self.gpu.alloc(4)  # All requests share one initially evictable prefix.
        self.cache = cache = self._new_cache()
        cache.prefetch_stop_policy = "timeout"
        cache.cache_controller = SimpleNamespace(prefetch_capacity_limit=10)
        cache.evictable_size = lambda: 0 if self.pins else 4
        cache.inc_lock_ref = self._pin
        cache.dec_lock_ref = lambda node, receipt, skip_swa: self.pins.remove(node)
        cache.finish = self._finish
        self.waiting = []
        self.window = PrefetchWindow(cache, self.waiting, self._offer)

    def _pin(self, node, skip_components):
        self.pins.append(node)
        return IncLockRefResult()

    def _finish(self, handle, outcome):
        from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome

        self.assertEqual(outcome, CacheRequestOutcome.ABORT)
        self.abandoned.append(handle)
        self.window.release(handle)

    def _req(self, rid, read=4, host=0):
        end = 4 + host + read
        req = SimpleNamespace(
            cache_request_handle=CacheRequestHandle(rid, 0),
            owner_list=None,
            origin_input_ids=range(end + 1),
            output_ids=[],
            beam_group=None,
            sampling_params=SimpleNamespace(max_new_tokens=0, ignore_eos=True),
            last_node=1,
            prefix_len=4,
            host_hit_length=host,
            init_next_round_input=lambda cache, cow_mamba: None,
        )
        req.advance_cache_request_handle = lambda: Req.advance_cache_request_handle(req)
        return req

    def _offer(self, req):
        def start(r):
            self.started.append(r)
            self.window.protect_device(r.cache_request_handle, r.last_node)

        self.window.offer(
            req.cache_request_handle, len(req.origin_input_ids) - 1, start
        )

    def _advance(self, *reqs, limit=4, reserve=0, tokens=64):
        self.waiting[:] = reqs
        running = self._req("running")
        running.sampling_params.max_new_tokens = reserve
        self.window.advance(
            iter(reqs), limit=limit, tokens=tokens, running=[running], ratio=1.0
        )

    def _scheduler(self, *reqs):
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.scheduler_components.request_list import (
            IndexedReqList,
            ListKind,
            move,
        )

        class WindowScheduler:
            chunked_req = None
            _advance_prefetch_window = Scheduler._advance_prefetch_window
            _get_new_batch_prefill_raw = Scheduler._get_new_batch_prefill_raw

        scheduler = WindowScheduler()
        scheduler.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        scheduler.enable_priority_preemption = False
        scheduler.is_hybrid_swa = False
        scheduler.schedule_planner = Mock(admission_candidates=iter)
        scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
        move(reqs, scheduler.waiting_queue)
        self.window.waiting_queue = scheduler.waiting_queue
        scheduler.prefetch_window = self.window
        scheduler.min_free_slots_delayer = None
        scheduler.get_num_allocatable_reqs = Mock(return_value=0)
        scheduler.get_admission_cap = lambda: 2
        scheduler.max_prefill_tokens = 64
        scheduler.chunked_prefill_size = None
        scheduler.new_token_ratio_tracker = SimpleNamespace(current=1.0)
        scheduler._ack_waiting_health_checks = Mock()
        scheduler.processed_tokens_counter = 0
        scheduler.disagg_prefill_bootstrap_queue = None
        scheduler.prefill_delayer = SimpleNamespace(coalesce=True)
        scheduler._coalesce_pending_tokens = lambda: 0
        return scheduler

    def test_scheduler_prefetch_window_is_opt_in(self):
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.runtime_context import get_context

        for mode in ("cache", "buffer_only", "prefetch", "layer_wise"):
            with self.subTest(mode=mode):
                cache = self._new_cache()
                scheduler = SimpleNamespace(
                    tree_cache=cache,
                    waiting_queue=[],
                    dllm_config=None,
                    enable_hicache_storage=mode in ("cache", "buffer_only"),
                    prefetch_window=None,
                    _prefetch_kvcache=self._offer,
                )
                if scheduler.enable_hicache_storage:
                    cache.host_memory_mode = mode
                else:
                    cache.linker = SimpleNamespace(load_mode=mode)

                with get_context().override_server_args():
                    Scheduler.init_prefetch_window(scheduler)
                self.assertIsNone(scheduler.prefetch_window)
                self.assertIsNone(cache.prefetch_window)

                with get_context().override_server_args(enable_l3_prefetch_window=True):
                    Scheduler.init_prefetch_window(scheduler)
                if mode == "layer_wise":
                    self.assertIsNone(scheduler.prefetch_window)
                else:
                    self.assertIsNotNone(scheduler.prefetch_window)
                self.assertIs(cache.prefetch_window, scheduler.prefetch_window)

    def test_prefetch_tracks_the_scheduler_admission_cap(self):
        from sglang.srt.runtime_context import get_context

        reqs = [self._req(rid, read=2) for rid in ("a", "b", "c")]
        for req in reqs:
            self._offer(req)
        scheduler = self._scheduler(*reqs)
        batch = SimpleNamespace(reqs=[])
        with get_context().override_server_args(enable_l3_prefetch_window=True):
            scheduler._advance_prefetch_window(batch)
            self.assertEqual(self.started, reqs[:2])

            scheduler.get_admission_cap = lambda: 3
            scheduler._advance_prefetch_window(batch)
            self.assertEqual(self.started, reqs)

    def test_prefetch_follows_the_latest_admission_order(self):
        from sglang.srt.runtime_context import get_context

        a, b = self._req("a"), self._req("b")
        self._offer(a)
        self._offer(b)
        scheduler = self._scheduler(a, b)
        batch = SimpleNamespace(
            reqs=[self._req("running")], batch_is_full=False, is_empty=lambda: False
        )
        # End each pass before batch construction so both requests stay queued.
        delay = Mock()
        delay.negotiate_coalesce.return_value = False
        with get_context().override_server_args(
            enable_l3_prefetch_window=True, prefill_max_requests=1
        ):
            scheduler._get_new_batch_prefill_raw(delay, batch)
            self.assertTrue(batch.batch_is_full)
            scheduler._get_new_batch_prefill_raw(delay, batch)
            self.assertFalse(self.started)
            self.assertFalse(self.pins)

            # A prefetch that cannot fit must not suppress the next ranking pass.
            batch.batch_is_full = False
            scheduler.get_num_allocatable_reqs.return_value = 1
            pages = self.gpu.alloc(60)
            scheduler.schedule_planner.calc_priority.return_value = [a, b]
            scheduler._get_new_batch_prefill_raw(delay, batch)
            scheduler.schedule_planner.calc_priority.return_value = [b, a]
            scheduler._get_new_batch_prefill_raw(delay, batch)
            self.assertEqual(list(scheduler.waiting_queue), [b, a])
            self.assertFalse(self.started)
            self.assertFalse(self.pins)

            self.gpu.free(pages)
            scheduler._get_new_batch_prefill_raw(delay, batch)
            self.assertEqual(self.started, [b])

    def test_device_pressure_never_skips_to_a_smaller_read(self):
        for mode in ("cache", "buffer_only", "direct"):
            with self.subTest(mode=mode):
                self.cache.linker = (
                    SimpleNamespace(prefetches={}) if mode == "direct" else None
                )
                self.cache.host_memory_mode = mode
                a, b = self._req("a", read=10), self._req("b", read=2)
                self._offer(a)
                self._offer(b)
                # Only b fits. It may start once the scheduler puts it first.
                pages = self.gpu.alloc(52)
                self._advance(a, b)
                self.assertFalse(self.started)
                self.assertFalse(self.pins)
                self._advance(b, a)
                self.assertEqual(self.started, [b])
                self.gpu.free(pages)
                self.window.reset()
                self.started.clear()

    def test_direct_read_requires_capacity_on_every_rank(self):
        self.cache.linker = SimpleNamespace(prefetches={})
        req = self._req("a")
        self._offer(req)
        votes = []

        def reject(value, op):
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            votes.append(value.item())
            value.zero_()

        with patch.object(self.cache, "_all_reduce_attn_groups", reject):
            self._advance(req)  # Only the peer is out of space.
            self._advance(req, reserve=60)  # This rank must still vote.
        self.assertEqual(votes, [1, 0])
        self.assertFalse(self.started)
        self.assertFalse(self.pins)
        self._advance(req)
        self.assertEqual(self.started, [req])

    def test_later_lookup_cannot_overtake_unresolved_head(self):
        a, b = self._req("a"), self._req("b")
        self.cache.ongoing_prefetch[a.cache_request_handle] = object()
        self._offer(b)
        self.assertTrue(self.window.deferred(b.cache_request_handle))
        self.assertFalse(self.window.deferred(a.cache_request_handle))
        self._advance(a, b)
        self.assertFalse(self.started)
        self._offer(a)
        self._advance(a, b, limit=1)
        self.assertEqual(self.started, [a])
        self._advance(a, b, tokens=1)
        self.assertEqual(self.started, [a])
        # Each read fits in ten rows alone, but both need twelve.
        self._advance(a, b, reserve=50)
        self.assertEqual(self.started, [a])
        self._advance(a, b, reserve=46)
        self.assertEqual(self.started, [a, b])
        self.window.reset()
        self.assertFalse(self.pins)

    def test_ready_local_prefix_precedes_later_reads(self):
        a, b = self._req("a"), self._req("b")
        self._offer(b)
        self._advance(a, b)
        self.assertFalse(self.started)
        self._advance(b)
        self.assertEqual(self.started, [b])

    def test_finished_decode_offload_still_owns_device_pages(self):
        self.cache.linker = SimpleNamespace(prefetches={}, pending_offloads=[1])
        self._check_read_after_write_ack(self.cache.linker.pending_offloads)

    def test_cache_write_through_keeps_head_read_pending(self):
        self.cache.ongoing_write_through[1] = object()
        self._check_read_after_write_ack(self.cache.ongoing_write_through)

    def test_queued_backup_keeps_head_read_pending(self):
        """A queued backup pins device pages even before the D2H batch starts."""
        self.cache.queued_backups[1] = None
        self._check_read_after_write_ack(self.cache.queued_backups)

    def test_buffer_only_write_through_keeps_head_read_pending(self):
        """The last decode can finish before its D2H copy releases the GPU prefix."""
        writes = {1: object()}
        self.cache.buffer_pipeline = SimpleNamespace(ongoing_write_through=writes)
        self._check_read_after_write_ack(writes)

    def _check_read_after_write_ack(self, writes):
        req = self._req("a")
        self._offer(req)
        pages = self.gpu.alloc(56)
        self.window.advance([req], limit=1, tokens=8, running=[], ratio=1.0)
        self.assertFalse(self.started)
        self.assertFalse(self.abandoned)
        self.assertFalse(self.window.deferred(req.cache_request_handle))
        writes.clear()
        self.gpu.free(pages)
        self.window.advance([req], limit=1, tokens=8, running=[], ratio=1.0)
        self.assertEqual(self.started, [req])

    def test_reoffer_during_start_keeps_new_plan_and_stops_lookahead(self):
        a, b = self._req("a"), self._req("b")
        handle = a.cache_request_handle

        def replan(req):
            self.assertIn(handle, self.window.active)
            self.assertNotIn(handle, self.window.pending)
            self.assertEqual(self.pins, [req.last_node])
            self.window.release(handle)
            self._offer(req)

        self.window.offer(handle, len(a.origin_input_ids) - 1, replan)
        self._offer(b)
        self._advance(a, b)
        self.assertFalse(self.started)
        self.assertFalse(self.pins)
        self.assertFalse(self.window.active)
        self._advance(a, b)
        self.assertEqual(self.started, [a, b])

    def test_new_priority_head_reclaims_a_full_window(self):
        a, b = self._req("a"), self._req("b")
        old = a.cache_request_handle
        self._offer(a)
        self._offer(b)
        self._advance(a, b, limit=1)
        self._advance(b, a, limit=1)
        self.assertEqual(self.abandoned, [old])
        self._advance(b, a, limit=1)
        self.assertEqual(self.started, [a, b])
        self.assertEqual(self.pins, [1])

    def test_host_pressure_never_skips_to_smaller_read(self):
        a, b, c = self._req("a", 6), self._req("b", 6), self._req("c", 4)
        for req in (a, b, c):
            self._offer(req)
        self._advance(a, b, c)
        self._advance(a, b, c)
        self.assertEqual(self.started, [a])
        self.window.release(a.cache_request_handle)
        self._advance(b, c)
        self.assertEqual(self.started, [a, b, c])
        self.assertEqual(self.pins, [1, 1])
        old_b, old_c = b.cache_request_handle, c.cache_request_handle
        self.assertTrue(self.window.yield_capacity())
        self.assertEqual(self.abandoned, [old_c])
        self.assertEqual(self.pins, [1])
        self.assertTrue(self.window.yield_capacity())
        self.assertEqual(self.abandoned, [old_c, old_b])
        self.assertFalse(self.window.yield_capacity())
        self.assertFalse(self.window.active)
        self.assertFalse(self.pins)

    def test_busy_head_reclaims_only_the_current_queue_tail_and_retries_in_window(self):
        head, a, b = self._req("head", 6), self._req("a"), self._req("b")
        for req in (a, b, head):
            self._offer(req)
        self._advance(a, b)
        old = a.cache_request_handle
        # The last issued read is b, but a is now last in the queue.
        self._advance(head, b, a)
        self.assertEqual(self.abandoned, [old])
        self.assertEqual(list(self.window.active), [b.cache_request_handle])
        self.assertTrue(self.window.deferred(a.cache_request_handle))
        self._advance(head, b, a)
        self.assertEqual(self.started, [a, b, head])
        self.assertFalse(self.window.yield_capacity(blocked=b))

        # Once the head leaves, a can look up and read again behind b.
        # Neither operation needs b to reach prefill.
        self.window.release(head.cache_request_handle)
        self._advance(b, a, limit=1)
        self.assertEqual(self.started, [a, b, head])
        self._advance(b, a)
        self.assertEqual(self.started, [a, b, head, a])
        self.assertEqual(self.abandoned, [old])
        self.window.reset()
        self.assertFalse(self.pins)

    def test_rejected_head_uses_reclaimed_capacity_before_tail_can_repin(self):
        head, middle, tail = [self._req(rid, read=2) for rid in ("h", "m", "t")]
        for req in (head, middle, tail):
            self._offer(req)
        self._advance(head, middle, tail)
        old = tail.cache_request_handle
        self.assertTrue(self.window.retry_admission(head))
        self._advance(head, middle, tail)
        self.assertEqual(self.abandoned, [old])
        self.assertEqual(self.pins, [1, 1])
        self.assertEqual(self.started, [head, middle, tail])
        self.window.release(head.cache_request_handle)
        self._advance(middle, tail)
        self.assertEqual(self.started, [head, middle, tail, tail])
        self.assertEqual(self.pins, [1, 1])

    def test_oversized_read_falls_back_even_while_busy(self):
        req = self._req("oversized", 11)
        self._offer(req)
        self._advance(req)
        self.assertEqual(self.abandoned, [req.cache_request_handle])
        self.assertFalse(self.window.pending)
        self.assertFalse(self.started)
        self.assertFalse(self.pins)

    def test_host_hit_needs_device_space_and_pinned_prefix_is_not_evictable(self):
        req = self._req("a", read=8, host=8)
        self._offer(req)
        # 16 free rows cannot hold both hits plus the uncached token.
        self._advance(req, reserve=44)
        self.assertFalse(self.started)
        self.assertFalse(self.pins)
        self._advance(req, reserve=40)
        self.assertEqual(self.started, [req])
        self.assertEqual(self.gpu.available_size(), 60)
        self.window.release(req.cache_request_handle)
        self.assertFalse(self.pins)


if __name__ == "__main__":
    unittest.main()
