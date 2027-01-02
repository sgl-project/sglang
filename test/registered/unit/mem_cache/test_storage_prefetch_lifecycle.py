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

from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.schedule_batch import split_cached_prefix_by_tier
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    InitLoadBackParams,
)
from sglang.srt.mem_cache.buffer_mode.pipeline import (
    BufferModePipeline,
    _StagedPrefetch,
)
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
)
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
from sglang.test.tree_slots import index_slots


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
    cache.revoke_pending_prefetch = Mock()
    cache.buffer_pipeline = SimpleNamespace(pending_hit_allocs=deque())
    cache.cache_controller = SimpleNamespace(
        dead_storage_workers=lambda: [],
        prefetch_hit_queue=Queue(),
        ack_prefetch_queue=Queue(),
        ack_backup_queue=Queue(),
        host_mem_release_queue=Queue(),
        extra_host_mem_release_queues={},
    )
    cache.ongoing_prefetch = {}
    return cache


class TestSharedStorageRead(CustomTestCase):
    def setUp(self):
        self.cache, self.owner = _timeout_fixture(mode="cache")
        cache = self.cache
        cache.pp_size = 1
        cache.tree_components = (ComponentType.FULL,)
        cache._shared_storage_reads = {}
        cache._retry_storage_reads = {}
        cache.tree_core.insert_host = Mock(
            return_value=SimpleNamespace(
                host_insert_dropped=False, prefix_len=0, cache_actions=[]
            )
        )
        cache.tree_core.commit_hicache_transfers = Mock()
        cc = cache.cache_controller
        for name in (
            "prefetch_hit_queue",
            "prefetch_buffer",
            "ack_prefetch_queue",
            "ack_backup_queue",
            "host_mem_release_queue",
        ):
            setattr(cc, name, Queue())
        cc.allocate_storage_hit = Mock(
            side_effect=lambda op, length, **kwargs: (torch.arange(length), length)
        )
        cc.append_host_mem_release = Mock()
        self.hit(self.owner)

    def hit(self, op):
        # Supply the same confirmed hash even for distinct request namespaces.
        op.storage_hit_count = 8
        op.hash_value = ["a", "b", "c", "d"]
        self.cache.cache_controller.prefetch_hit_queue.put(op)

    def add(self, rid, **kwargs):
        handle = CacheRequestHandle(rid, 0)
        self.cache.prefetch_from_storage(handle, 0, list(range(8)), **kwargs)
        op = self.cache.ongoing_prefetch[handle].operation
        self.hit(op)
        return op

    def drain(self):
        cc = self.cache.cache_controller
        self.cache._drain_storage_control_queues_impl(
            cc.prefetch_hit_queue.qsize(), 0, 0, 0, {}, log_metrics=True
        )
        return list(cc.prefetch_buffer.queue)

    def test_waiter_deadline_before_owner_ack(self):
        self._check_waiter_deadline_accounting(poll_first=True)

    def test_owner_ack_before_waiter_deadline_poll(self):
        self._check_waiter_deadline_accounting(poll_first=False)

    def _check_waiter_deadline_accounting(self, *, poll_first):
        """A successful owner ACK must retain a waiter's prior deadline verdict,
        even when admission has not polled it yet; live waiters remain cache hits.
        """
        cache = self.cache
        cache.enable_storage_metrics = True
        cache.storage_metrics_collector = Mock()
        expired = self.add("expired")
        waiting = self.add("waiting")
        self.assertEqual(self.drain(), [self.owner])
        with patch("time.perf_counter", return_value=100.0):
            self.assertFalse(cache.check_prefetch_progress(expired.handle))
        with patch("time.perf_counter", return_value=200.0):
            self.assertFalse(cache.check_prefetch_progress(waiting.handle))
            cache._vote_prefetch_deadlines()
        self.assertTrue(expired.deadline_expired)
        self.assertFalse(waiting.deadline_expired)
        self.assertFalse(self.owner.deadline_expired)
        if poll_first:
            self.assertTrue(cache.check_prefetch_progress(expired.handle))
            self.assertEqual(set(cache.ongoing_prefetch), {_REQ, waiting.handle})

        cache.cache_controller.ack_prefetch_queue.put(
            SimpleNamespace(
                operation=self.owner,
                completed_tokens=8,
                pool_hits=None,
                completed_req=True,
            )
        )
        cache._drain_storage_control_queues_impl(0, 1, 0, 0, {}, log_metrics=True)
        self.assertTrue(cache.check_prefetch_progress(expired.handle))
        self.assertTrue(cache.check_prefetch_progress(waiting.handle))
        self.assertEqual(cache.ongoing_prefetch, {})
        self.assertEqual(cache._shared_storage_reads, {})
        self.assertEqual(cache._retry_storage_reads, {})
        # The owner settles its published hit when admission consumes it.
        self.assertEqual(cache._storage_prefetch_hit_remaining_by_reqid, {_REQ: 8})
        self.assertEqual(cache.cache_controller.prefetch_tokens_occupied, 0)
        self.assertEqual(cache.dec_host_lock_ref.call_count, 3)
        cache.tree_core.insert_host.assert_called_once()
        unfulfilled = (
            cache.storage_metrics_collector.log_storage_prefetch_unfulfilled_tokens
        )
        self.assertCountEqual(
            [call.args for call in unfulfilled.call_args_list],
            [(8, "deadline"), (8, "already_cached")],
        )

    def test_cancelled_owner_promotes_live_waiter(self):
        cancelled = self.add("cancelled")
        next_owner = self.add("next")
        waiting = self.add("waiting")
        self.assertEqual(self.drain(), [self.owner])
        self.assertFalse(self.cache.check_prefetch_progress(next_owner.handle))
        deadline = self.cache._storage_prefetch_wait[next_owner.handle]
        self.cache._abandon_attempt(_REQ)
        self.cache._abandon_attempt(cancelled.handle)
        self.assertEqual(self.drain(), [self.owner, next_owner])
        self.assertIs(self.cache._storage_prefetch_wait[next_owner.handle], deadline)
        self.assertIsNone(waiting.host_indices)
        next_owner.completed_tokens = 8
        self.cache._handle_prefetch_result(next_owner)
        self.assertEqual(self.cache.ongoing_prefetch, {})
        self.assertEqual(self.cache.cache_controller.prefetch_tokens_occupied, 0)

    def test_incomplete_read_does_not_finish_waiter(self):
        waiting = self.add("waiting")
        self.assertEqual(self.drain(), [self.owner])
        self.owner.completed_tokens = 4
        self.cache._handle_prefetch_result(self.owner)
        self.assertEqual(self.drain(), [self.owner, waiting])

    def test_same_hash_in_different_namespaces(self):
        salt = self.add("salt", cache_salt="tenant")
        extra = self.add("extra", extra_key="adapter")
        self.add("same-salt", cache_salt="tenant")
        self.assertEqual(self.drain(), [self.owner, salt, extra])

    def test_distinct_span_and_request_specific_reads(self):
        offset = self.add("offset", matched_prefix_tokens=[8, 9])
        shorter = self.add("shorter")
        shorter.hash_value = ["b", "d"]
        shorter.storage_hit_count = 4
        hinted = self.add("hinted")
        hinted.storage_read_metadata = {"location": "private"}
        self.assertEqual(self.drain(), [self.owner, offset, shorter, hinted])

    def test_hybrid_model_keeps_independent_staging(self):
        other = self.add("other")
        self.cache.tree_components = (ComponentType.FULL, ComponentType.SWA)
        self.assertEqual(self.drain(), [self.owner, other])

    def test_sharded_reads_keep_independent_rotation_and_publication(self):
        """Reads in different KVShard layouts must keep their own host placement."""
        other = self.add("other")
        cache = self.cache
        cc = cache.cache_controller
        cc.storage_config = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=4,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=False,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name=None,
            kv_sharded_store=True,
        )
        cache.tree_core.is_root = lambda node: True
        cache.tree_core.rotation_base_below = lambda node, key: None
        cache.token_to_kv_pool_allocator.least_full_class = Mock(side_effect=[1, 2])
        cc.allocate_storage_hit.side_effect = lambda op, length, **kwargs: (
            torch.arange(length) + 100 * kwargs["start_owner"],
            length,
        )
        self.assertEqual(self.drain(), [self.owner, other])
        self.assertEqual(cache._shared_storage_reads, {})
        for operation, rotation in ((self.owner, 1), (other, 2)):
            self.assertEqual(
                cache.ongoing_prefetch[operation.handle].rotation_base, rotation
            )
            self.assertEqual(
                operation.host_indices.tolist(),
                list(range(100 * rotation, 100 * rotation + 8)),
            )
            operation.completed_tokens = 8
            cache._handle_prefetch_result(operation)
            args, kwargs = cache.tree_core.insert_host.call_args
            self.assertEqual(
                args[2].tolist(), list(range(100 * rotation, 100 * rotation + 8))
            )
            self.assertEqual(kwargs["rotation_base"], rotation)
        self.assertEqual(cache.ongoing_prefetch, {})
        self.assertEqual(cc.prefetch_tokens_occupied, 0)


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


def _timeout_fixture(mode="buffer_only", policy="timeout"):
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
    cache.pp_sync_send_window = PPSyncSendWindow(rounds=1)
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
        cache.revoke_pending_prefetch.assert_called_once_with(handle)
        collector = cache.storage_metrics_collector
        collector.log_storage_prefetch_unfulfilled_tokens.assert_called_once_with(
            6, "unservable_prefix"
        )


if __name__ == "__main__":
    unittest.main()
