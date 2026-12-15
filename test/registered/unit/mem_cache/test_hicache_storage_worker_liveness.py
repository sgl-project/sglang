"""HiCache storage workers: ordinary backend failures keep the per-operation
ack sequence, a worker that died fails its rank loudly in the next tick, and a
stop drains in lockstep without backend calls."""

import os
import tempfile
import threading
import time
import unittest
from contextlib import nullcontext
from datetime import timedelta
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.managers import cache_controller
from sglang.srt.managers.cache_controller import HiCacheController, PrefetchOperation
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    PrefetchOperation as HybridPrefetchOperation,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_cpu_ci(est_time=118, suite="base-a-test-cpu")

PAGE = 2


def _controller(cls=HiCacheController):
    """A controller with the state its storage workers and stop path read."""
    cc = cls.__new__(cls)
    cc.page_size = PAGE
    cc.storage_stop_event = threading.Event()
    cc.prefetch_thread = cc.prefetch_io_aux_thread = None
    cc.prefetch_sync_thread = cc.backup_thread = None
    cc._storage_worker_failures = {}
    for name in (
        "prefetch_queue",
        "prefetch_buffer",
        "prefetch_sync_queue",
        "prefetch_hit_queue",
        "ack_prefetch_queue",
        "backup_queue",
        "ack_backup_queue",
        "host_mem_release_queue",
    ):
        setattr(cc, name, Queue())
    cc.ack_write_queue = []
    cc.ack_load_queue = []
    cc.extra_host_mem_release_queues = {}
    cc.prefetch_hits_sync_groups = []
    cc.prefetch_completion_sync_groups = []
    # The sidecar ack reduce agrees the host-pool names once per group set.
    cc._host_pool_schemas = []
    if cls is HybridCacheController:
        cc.pp_prefetch_command_thread = None
        cc.pp_prefetch_state_lock = threading.Lock()
        cc.pp_prefetch_states = {}
    return cc


def _tick_check(cc):
    """The tick's rank-local dead-worker check over a bare cache."""
    cache = object.__new__(UnifiedRadixCache)
    cache.tree_core = SimpleNamespace(enable_storage=True)
    cache.cache_controller = cc
    return cache._raise_if_storage_workers_died


def _init_two_ranks(rank, rendezvous):
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )


def _wait_for(queue, count, timeout=30.0):
    items = []
    while len(items) < count:
        items.append(queue.get(timeout=timeout))
    return items


def _same_on_both_ranks(value):
    gathered = [None, None]
    torch.distributed.all_gather_object(gathered, value)
    assert gathered[0] == gathered[1], gathered
    return gathered[0]


def _hybrid_operation(rid, pool_transfers):
    op = HybridPrefetchOperation(
        CacheRequestHandle(rid, 0),
        list(range(2 * PAGE)),
        pool_transfers=pool_transfers,
    )
    op.hash_value = ["h0", "h1"]
    op.host_indices = torch.arange(2 * PAGE)
    return op


def _two_rank_backend_failures_keep_the_ack_sequence(rank, rendezvous):
    """Ordinary backend failures on one rank do not change what that rank
    publishes: a sidecar read that raises still publishes its ack, with zero
    hits on every pool after the MIN; a hit query that raises still joins the
    hits reduce with zero hits. The workers stay up and both ranks see the
    same sequences."""
    _init_two_ranks(rank, rendezvous)
    try:
        cc = _controller(HybridCacheController)
        world = [torch.distributed.group.WORLD]
        cc.prefetch_hits_sync_groups = cc.prefetch_completion_sync_groups = world
        cc.mem_pool_host = SimpleNamespace(
            layout_lease=nullcontext,
            entry_map={PoolName.KV: None, PoolName.SWA: None},
        )
        cc._page_transfer_kv_batch = lambda op, hashes, *_: len(hashes)
        fail = {"sidecar_read": False, "query": False}

        def batch_get_v2(transfers, extra_info=None):
            if fail["sidecar_read"] and rank == 1:
                raise RuntimeError("sidecar read failed")
            return {str(t.name): [True] * len(t.keys) for t in transfers}

        def storage_hit_query(operation):
            if fail["query"] and rank == 1:
                raise RuntimeError("hit query failed")
            return list(operation.hash_value), len(operation.hash_value) * PAGE

        cc._sync_trailing_keys = lambda *_: None
        cc.storage_backend = SimpleNamespace(batch_get_v2=batch_get_v2)
        cc._storage_hit_query = storage_hit_query
        cc._start_storage_worker_threads()

        swa = [PoolTransfer(name=PoolName.SWA, keys=["h0", "h1"])]
        transfer_summaries = []
        with patch.object(cache_controller, "STORAGE_BATCH_SIZE", 2):
            for rid, failure in (("ok", None), ("read", "sidecar_read")):
                fail[failure] = True if failure else False
                cc.prefetch_buffer.put(_hybrid_operation(rid, swa))
                acks = _wait_for(cc.ack_prefetch_queue, 3)
                fail["sidecar_read"] = False
                transfer_summaries.append(
                    [
                        (a.rid, a.completed_tokens, a.pool_hits, a.completed_req)
                        for a in acks
                    ]
                )
                assert cc.prefetch_io_aux_thread.is_alive(), rid
            fail["query"] = True
            cc.prefetch_queue.put(_hybrid_operation("query", None))
            queried = cc.prefetch_hit_queue.get(timeout=30)
            fail["query"] = False
            assert cc.prefetch_thread.is_alive()
        agreed = _same_on_both_ranks(
            (transfer_summaries, (queried.storage_hit_count, queried.hash_value))
        )
        no_pool_hits = {str(PoolName.KV): 0, str(PoolName.SWA): 0}
        # A healthy read agrees the two window pages on both ranks; the read
        # that raised on rank 1 becomes zero hits on every pool for both.
        assert agreed == (
            [
                [
                    ("ok", 2 * PAGE, None, None),
                    ("ok", None, {str(PoolName.KV): 0, str(PoolName.SWA): 2}, None),
                    ("ok", None, None, True),
                ],
                [
                    ("read", 2 * PAGE, None, None),
                    ("read", None, no_pool_hits, None),
                    ("read", None, None, True),
                ],
            ],
            (0, []),
        ), agreed
        assert cc.dead_storage_workers() == []
        cc._stop_storage_threads()
        assert cc._storage_worker_threads() == []
    finally:
        torch.distributed.destroy_process_group()


def _two_rank_stop_drains_in_flight_transfers(rank, rendezvous):
    """A stop that meets transfers in flight: at the stop event rank 0's IO
    worker is inside operation X's first batch and rank 1's is still inside
    operation W's first batch with X queued behind it. Both ranks publish the
    same ack sequence for W and X (no backend read after the event, the
    queued X taken and acked on rank 1), both sync threads reduce them all,
    and both stops succeed."""
    _init_two_ranks(rank, rendezvous)
    sync_group = torch.distributed.new_group(ranks=[0, 1], backend="gloo")
    try:
        cc = _controller()
        cc.prefetch_hits_sync_groups = cc.prefetch_completion_sync_groups = [sync_group]
        gated = "x" if rank == 0 else "w"
        entered, release = threading.Event(), threading.Event()
        reads = []

        def kv_batch(operation, hashes, *_):
            reads.append((operation.request_id, cc.storage_stop_event.is_set()))
            if operation.request_id == gated and len(reads) == (4 if rank == 0 else 1):
                entered.set()
                release.wait(30)
            return len(hashes)

        cc._page_transfer_kv_batch = kv_batch

        def operation(rid):
            op = PrefetchOperation(rid, list(range(3 * PAGE)))
            op.hash_value = ["h0", "h1", "h2"]
            op.host_indices = torch.arange(3 * PAGE)
            return op

        with patch.object(cache_controller, "STORAGE_BATCH_SIZE", 1):
            # The read order below is the serial batch loop's; parallel batches
            # of one operation start together, so pin the serial loop.
            with envs.SGLANG_HICACHE_STORAGE_PREFETCH_IO_THREADS.override(1):
                cc._start_storage_worker_threads()
            assert cc._prefetch_io_pool is None
            cc.prefetch_buffer.put(operation("w"))
            cc.prefetch_buffer.put(operation("x"))
            assert entered.wait(30)
            # Both IO workers are inside their gated batch; stop in lockstep.
            _same_on_both_ranks("blocked")
            threading.Timer(0.3, release.set).start()
            started = time.monotonic()
            with patch.object(cache_controller, "STORAGE_STOP_JOIN_S", 20.0):
                cc._stop_storage_threads()
            stop_seconds = time.monotonic() - started
            acks = _wait_for(cc.ack_prefetch_queue, 8)
        assert cc._storage_worker_threads() == []
        assert cc.dead_storage_workers() == []
        assert stop_seconds < 10, stop_seconds
        # No backend read was issued after the stop event on either rank.
        assert all(not stopped for _, stopped in reads), reads
        assert [rid for rid, _ in reads] == (
            ["w", "w", "w", "x"] if rank == 0 else ["w"]
        ), reads
        agreed = _same_on_both_ranks(
            [(a.rid, a.completed_tokens, a.completed_req) for a in acks]
        )
        # W: rank 1 read one page before the stop, rank 0 all three; the MIN
        # keeps one. X: rank 0 read one page, rank 1 never read it: zero.
        assert agreed == [
            ("w", PAGE, None),
            ("w", PAGE, None),
            ("w", PAGE, None),
            ("w", None, True),
            ("x", 0, None),
            ("x", 0, None),
            ("x", 0, None),
            ("x", None, True),
        ], agreed
    finally:
        torch.distributed.destroy_process_group()


def _two_rank_parallel_stop_drains_in_flight_batches(rank, rendezvous):
    """A stop with parallel batches in flight on both ranks: queued batches
    issue no read and both ranks publish the same acks."""
    _init_two_ranks(rank, rendezvous)
    sync_group = torch.distributed.new_group(ranks=[0, 1], backend="gloo")
    cc = None
    try:
        cc = _controller()
        cc.prefetch_hits_sync_groups = cc.prefetch_completion_sync_groups = [sync_group]
        gated = "x" if rank == 0 else "w"
        entered, release = threading.Semaphore(0), threading.Event()
        reads, reads_lock = [], threading.Lock()

        def page_get(operation, hashes, host_indices, extra_info=None):
            with reads_lock:
                reads.append(
                    (
                        operation.request_id,
                        tuple(hashes),
                        cc.storage_stop_event.is_set(),
                    )
                )
            if operation.request_id == gated and hashes[0] in ("h0", "h1"):
                entered.release()
                assert release.wait(30)
            return len(hashes)

        # The real batch helper reads through page_get_func; no KV-derived pool.
        cc.page_get_func = page_get
        cc.storage_backend = SimpleNamespace(
            batch_get_v2=Mock(side_effect=AssertionError("no KV-derived pool")),
            supports_concurrent_reads=True,
        )

        def operation(rid):
            op = PrefetchOperation(rid, list(range(3 * PAGE)))
            op.hash_value = ["h0", "h1", "h2"]
            op.host_indices = torch.arange(3 * PAGE)
            return op

        with patch.object(cache_controller, "STORAGE_BATCH_SIZE", 1):
            with envs.SGLANG_HICACHE_STORAGE_PREFETCH_IO_THREADS.override(2):
                cc._start_storage_worker_threads()
            cc.prefetch_buffer.put(operation("w"))
            cc.prefetch_buffer.put(operation("x"))
            # Both pool threads are inside a gated read, so h2 is still queued.
            assert entered.acquire(timeout=30) and entered.acquire(timeout=30)
            _same_on_both_ranks("blocked")
            # The event is set before the reads are released (no timer): every
            # batch that has not started yet sees it.
            cc.storage_stop_event.set()
            release.set()
            started = time.monotonic()
            with patch.object(cache_controller, "STORAGE_STOP_JOIN_S", 20.0):
                cc._stop_storage_threads()
            stop_seconds = time.monotonic() - started
            acks = _wait_for(cc.ack_prefetch_queue, 8)
        assert cc._storage_worker_threads() == []
        assert cc._prefetch_io_pool is None
        assert cc.dead_storage_workers() == []
        assert stop_seconds < 10, stop_seconds
        cc.storage_backend.batch_get_v2.assert_not_called()
        # No backend read was issued after the stop event on either rank.
        assert all(not stopped for *_, stopped in reads), reads
        # Batches of one operation start together, so compare as sets.
        expected_reads = (
            [("w", ("h0",)), ("w", ("h1",)), ("w", ("h2",))]
            + [("x", ("h0",)), ("x", ("h1",))]
            if rank == 0
            else [("w", ("h0",)), ("w", ("h1",))]
        )
        assert sorted((rid, keys) for rid, keys, _ in reads) == expected_reads, reads
        agreed = _same_on_both_ranks(
            [(a.rid, a.completed_tokens, a.completed_req) for a in acks]
        )
        # W: rank 0 read all three pages, rank 1 the two in flight; the MIN
        # keeps two (one after the first batch). X: rank 0 read two pages,
        # rank 1 none: zero.
        assert agreed == [
            ("w", PAGE, None),
            ("w", 2 * PAGE, None),
            ("w", 2 * PAGE, None),
            ("w", None, True),
            ("x", 0, None),
            ("x", 0, None),
            ("x", 0, None),
            ("x", None, True),
        ], agreed
    finally:
        if cc is not None:
            cc._stop_prefetch_io_pool()
        torch.distributed.destroy_process_group()


def _two_rank_parallel_stop_skips_sidecar_reads(rank, rendezvous):
    """A stop between a parallel batch's KV read and its indexer read skips
    the indexer read; both ranks agree on the shorter prefix."""
    _init_two_ranks(rank, rendezvous)
    sync_group = torch.distributed.new_group(ranks=[0, 1], backend="gloo")
    cc = None
    try:
        cc = _controller()
        cc.prefetch_hits_sync_groups = cc.prefetch_completion_sync_groups = [sync_group]
        entered, release = threading.Semaphore(0), threading.Event()
        sidecars_read = threading.Semaphore(0)
        lock, kv_reads, sidecar_reads = threading.Lock(), [], []

        def page_get(operation, hashes, host_indices, extra_info=None):
            with lock:
                kv_reads.append((tuple(hashes), cc.storage_stop_event.is_set()))
            if rank == 1 and hashes[0] in ("h1", "h2"):
                entered.release()
                assert release.wait(30)
            return len(hashes)

        def batch_get_v2(transfers, extra_info=None):
            with lock:
                sidecar_reads.append(
                    (
                        tuple(k for t in transfers for k in t.keys),
                        cc.storage_stop_event.is_set(),
                    )
                )
            sidecars_read.release()
            return {str(t.name): [True] * len(t.keys) for t in transfers}

        cc.page_get_func = page_get
        cc.storage_backend = SimpleNamespace(
            batch_get_v2=batch_get_v2, supports_concurrent_reads=True
        )
        op = PrefetchOperation("s", list(range(3 * PAGE)))
        op.pool_transfers = [
            PoolTransfer(name=PoolName.INDEXER, indices_from_pool=PoolName.KV)
        ]
        op.hash_value = ["h0", "h1", "h2"]
        op.host_indices = torch.arange(3 * PAGE)

        with patch.object(cache_controller, "STORAGE_BATCH_SIZE", 1):
            with envs.SGLANG_HICACHE_STORAGE_PREFETCH_IO_THREADS.override(2):
                cc._start_storage_worker_threads()
            cc.prefetch_buffer.put(op)
            if rank == 0:
                # All three indexer reads issued (nothing after them checks stop).
                for _ in range(3):
                    assert sidecars_read.acquire(timeout=30)
            else:
                # h0 done (KV and indexer); h1 and h2 inside their KV reads.
                assert entered.acquire(timeout=30) and entered.acquire(timeout=30)
            _same_on_both_ranks("ready")
            cc.storage_stop_event.set()
            release.set()
            with patch.object(cache_controller, "STORAGE_STOP_JOIN_S", 20.0):
                cc._stop_storage_threads()
            acks = _wait_for(cc.ack_prefetch_queue, 4)
        assert cc._storage_worker_threads() == []
        assert cc.dead_storage_workers() == []
        assert all(not stopped for _, stopped in kv_reads), kv_reads
        # No sidecar read after the stop event on either rank.
        assert all(not stopped for _, stopped in sidecar_reads), sidecar_reads
        assert sorted(keys for keys, _ in kv_reads) == [("h0",), ("h1",), ("h2",)]
        assert sorted(keys for keys, _ in sidecar_reads) == (
            [("h0",), ("h1",), ("h2",)] if rank == 0 else [("h0",)]
        ), sidecar_reads
        agreed = _same_on_both_ranks(
            [(a.rid, a.completed_tokens, a.completed_req) for a in acks]
        )
        # Rank 0 completed three pages, rank 1 one; the MIN keeps one.
        assert agreed == [
            ("s", PAGE, None),
            ("s", PAGE, None),
            ("s", PAGE, None),
            ("s", None, True),
        ], agreed
    finally:
        if cc is not None:
            cc._stop_prefetch_io_pool()
        torch.distributed.destroy_process_group()


def _two_rank_parallel_partial_miss(rank, rendezvous):
    """A partial hit on one rank with batches completing out of order: no
    read starts after the known miss and both ranks agree on its prefix."""
    _init_two_ranks(rank, rendezvous)
    sync_group = torch.distributed.new_group(ranks=[0, 1], backend="gloo")
    cc = None
    try:
        cc = _controller()
        cc.prefetch_hits_sync_groups = cc.prefetch_completion_sync_groups = [sync_group]
        finished = threading.Semaphore(0)
        reads, reads_lock = [], threading.Lock()

        class CountingPool(cache_controller._PrefetchReadPool):
            def submit(self, fn, *args):
                def counted():
                    try:
                        return fn(*args)
                    finally:
                        finished.release()

                return super().submit(counted)

        def page_get(operation, hashes, host_indices, extra_info=None):
            with reads_lock:
                reads.append(hashes[0])
            if hashes[0] == "h0":
                for _ in range(3):
                    assert finished.acquire(timeout=30)
            if rank == 0 and hashes[0] == "h2":
                return 1
            return len(hashes)

        cc.page_get_func = page_get
        cc.storage_backend = SimpleNamespace(supports_concurrent_reads=True)
        op = PrefetchOperation("p", list(range(8 * PAGE)))
        op.hash_value = [f"h{i}" for i in range(8)]
        op.host_indices = torch.arange(8 * PAGE)
        with (
            patch.object(cache_controller, "STORAGE_BATCH_SIZE", 2),
            patch.object(cache_controller, "_PrefetchReadPool", CountingPool),
            envs.SGLANG_HICACHE_STORAGE_PREFETCH_IO_THREADS.override(2),
        ):
            cc._start_storage_worker_threads()
            cc.prefetch_buffer.put(op)
            acks = _wait_for(cc.ack_prefetch_queue, 5)
            with patch.object(cache_controller, "STORAGE_STOP_JOIN_S", 20.0):
                cc._stop_storage_threads()
        assert cc.dead_storage_workers() == []
        assert sorted(reads) == (
            ["h0", "h2"] if rank == 0 else ["h0", "h2", "h4", "h6"]
        ), reads
        agreed = _same_on_both_ranks(
            [(a.rid, a.completed_tokens, a.completed_req) for a in acks]
        )
        assert agreed == [
            ("p", 2 * PAGE, None),
            ("p", 3 * PAGE, None),
            ("p", 3 * PAGE, None),
            ("p", 3 * PAGE, None),
            ("p", None, True),
        ], agreed
    finally:
        if cc is not None:
            cc._stop_prefetch_io_pool()
        torch.distributed.destroy_process_group()


def _two_rank_read_thread_failure(rank, rendezvous):
    """Rank 0's read threads cannot initialize: it still publishes every ack,
    both ranks agree on nothing loaded, and rank 0's IO worker fails."""
    _init_two_ranks(rank, rendezvous)
    sync_group = torch.distributed.new_group(ranks=[0, 1], backend="gloo")
    cc = None
    try:
        cc = _controller()
        cc.prefetch_hits_sync_groups = cc.prefetch_completion_sync_groups = [sync_group]
        if rank == 0:
            cc._init_prefetch_read_thread = Mock(side_effect=RuntimeError("init"))
        cc.page_get_func = lambda operation, hashes, *_: len(hashes)
        cc.storage_backend = SimpleNamespace(supports_concurrent_reads=True)
        op = PrefetchOperation("f", list(range(3 * PAGE)))
        op.hash_value = ["h0", "h1", "h2"]
        op.host_indices = torch.arange(3 * PAGE)
        with (
            patch.object(cache_controller, "STORAGE_BATCH_SIZE", 1),
            envs.SGLANG_HICACHE_STORAGE_PREFETCH_IO_THREADS.override(2),
        ):
            cc._start_storage_worker_threads()
            cc.prefetch_buffer.put(op)
            acks = _wait_for(cc.ack_prefetch_queue, 4)
        agreed = _same_on_both_ranks(
            [(a.rid, a.completed_tokens, a.completed_req) for a in acks]
        )
        assert agreed == [
            ("f", 0, None),
            ("f", 0, None),
            ("f", 0, None),
            ("f", None, True),
        ], agreed
        cc.prefetch_io_aux_thread.join(timeout=30)
        assert cc.dead_storage_workers() == (
            ["hicache-prefetch-io"] if rank == 0 else []
        ), cc.dead_storage_workers()
        _same_on_both_ranks("checked")
        with patch.object(cache_controller, "STORAGE_STOP_JOIN_S", 20.0):
            if rank == 0:
                try:
                    cc._stop_storage_threads()
                except RuntimeError as exc:
                    assert "hicache-prefetch-io" in str(exc), exc
                else:
                    raise AssertionError("stop must report the failed IO worker")
            else:
                cc._stop_storage_threads()
    finally:
        if cc is not None:
            cc._stop_prefetch_io_pool()
        torch.distributed.destroy_process_group()


def _gated_parallel_batches(cls, trigger):
    """Run three one-page batches with an indexer pool on two threads; the
    first two KV reads block until the trigger fires."""
    cc = _controller(cls)
    entered, release = threading.Semaphore(0), threading.Event()
    lock, kv_reads, sidecar_reads = threading.Lock(), [], []
    indexer = [PoolTransfer(name=PoolName.INDEXER, indices_from_pool=PoolName.KV)]
    if cls is HybridCacheController:
        cc.mem_pool_host = SimpleNamespace(layout_lease=nullcontext)
        cc._sync_trailing_keys = lambda *_: None
        op = HybridPrefetchOperation(
            CacheRequestHandle("r", 0), list(range(3 * PAGE)), pool_transfers=indexer
        )
    else:
        op = PrefetchOperation("r", list(range(3 * PAGE)))
        op.pool_transfers = indexer
    op.hash_value = ["h0", "h1", "h2"]
    op.host_indices = torch.arange(3 * PAGE)

    def halted():
        return op.is_terminated() or cc.storage_stop_event.is_set()

    def page_get(operation, hashes, host_indices, extra_info=None):
        with lock:
            kv_reads.append((tuple(hashes), halted()))
        if hashes[0] != "h2":
            entered.release()
            assert release.wait(30)
        return len(hashes)

    def batch_get_v2(transfers, extra_info=None):
        with lock:
            sidecar_reads.append(
                (tuple(k for t in transfers for k in t.keys), halted())
            )
        return {str(t.name): [True] * len(t.keys) for t in transfers}

    cc.page_get_func = page_get
    cc.storage_backend = SimpleNamespace(
        batch_get_v2=batch_get_v2, supports_concurrent_reads=True
    )
    with envs.SGLANG_HICACHE_STORAGE_PREFETCH_IO_THREADS.override(2):
        cc._start_prefetch_io_pool()
    with patch.object(cache_controller, "STORAGE_BATCH_SIZE", 1):
        worker = threading.Thread(target=cc._page_transfer, args=(op,), daemon=True)
        worker.start()
        assert entered.acquire(timeout=30) and entered.acquire(timeout=30)
        if trigger == "stop":
            cc.storage_stop_event.set()
        else:
            op.mark_terminate()
        release.set()
        worker.join(timeout=30)
    assert not worker.is_alive()
    cc._stop_prefetch_io_pool()
    acks = []
    while not cc.prefetch_sync_queue.empty():
        acks.append(cc.prefetch_sync_queue.get_nowait())
    tokens = [a.completed_tokens for a in acks if a.completed_tokens is not None]
    return sorted(kv_reads), sorted(sidecar_reads), tokens


class TestParallelBatchStop(CustomTestCase):
    def test_no_sidecar_read_after_a_stop_mid_batch(self):
        """A stop or termination during a parallel KV read skips its indexer read."""
        for cls in (HiCacheController, HybridCacheController):
            for trigger in ("stop", "terminate"):
                with self.subTest(controller=cls.__name__, trigger=trigger):
                    kv_reads, sidecar_reads, tokens = _gated_parallel_batches(
                        cls, trigger
                    )
                    self.assertEqual(kv_reads, [(("h0",), False), (("h1",), False)])
                    self.assertEqual(sidecar_reads, [])
                    self.assertEqual(tokens, [0, 0, 0])

    def test_rejects_unsafe_parallel_reads(self):
        """More than one thread on a backend without concurrent reads, or a
        count below one, fails instead of starting a pool."""
        for threads, concurrent in ((2, False), (0, True)):
            with self.subTest(threads=threads, concurrent=concurrent):
                cc = _controller()
                cc.storage_backend = SimpleNamespace(
                    supports_concurrent_reads=concurrent
                )
                with envs.SGLANG_HICACHE_STORAGE_PREFETCH_IO_THREADS.override(threads):
                    with self.assertRaises(ValueError):
                        cc._start_prefetch_io_pool()
                self.assertIsNone(cc._prefetch_io_pool)

    def test_a_missed_batch_ends_the_prefix(self):
        """A miss that returns after later batches were read ends the prefix."""
        cc = _controller()
        op = PrefetchOperation("m", list(range(4 * PAGE)))
        op.hash_value = ["h0", "h1", "h2", "h3"]
        op.host_indices = torch.arange(4 * PAGE)
        later_read = threading.Event()

        def page_get(operation, hashes, *_):
            if hashes[0] == "h1":
                assert later_read.wait(30)
                return 0
            if hashes[0] == "h3":
                later_read.set()
            return len(hashes)

        cc.page_get_func = page_get
        cc.storage_backend = SimpleNamespace(supports_concurrent_reads=True)
        with envs.SGLANG_HICACHE_STORAGE_PREFETCH_IO_THREADS.override(2):
            cc._start_prefetch_io_pool()
        self.addCleanup(cc._stop_prefetch_io_pool)
        with patch.object(cache_controller, "STORAGE_BATCH_SIZE", 1):
            self.assertEqual(cc._page_transfer(op), 1)
        acks = [cc.prefetch_sync_queue.get_nowait() for _ in range(4)]
        self.assertEqual([a.completed_tokens for a in acks], [PAGE] * 4)
        self.assertTrue(cc.prefetch_sync_queue.empty())

    def test_no_sidecar_read_after_an_earlier_batch_missed(self):
        """A KV read that ends after an earlier batch missed skips its indexer read."""
        cc = _controller()
        op = PrefetchOperation("s", list(range(2 * PAGE)))
        op.pool_transfers = [
            PoolTransfer(name=PoolName.INDEXER, indices_from_pool=PoolName.KV)
        ]
        op.hash_value = ["h0", "h1"]
        op.host_indices = torch.arange(2 * PAGE)
        h1_reading, first_ack, sidecar_reads = threading.Event(), threading.Event(), []
        put = cc.prefetch_sync_queue.put

        def put_ack(ack):
            put(ack)
            first_ack.set()

        def page_get(operation, hashes, *_):
            if hashes[0] == "h0":
                assert h1_reading.wait(30)
                return 0
            h1_reading.set()
            assert first_ack.wait(30)
            return len(hashes)

        def batch_get_v2(transfers, extra_info=None):
            sidecar_reads.extend(k for t in transfers for k in t.keys)
            return {str(t.name): [True] * len(t.keys) for t in transfers}

        cc.prefetch_sync_queue.put = put_ack
        cc.page_get_func = page_get
        cc.storage_backend = SimpleNamespace(
            batch_get_v2=batch_get_v2, supports_concurrent_reads=True
        )
        with envs.SGLANG_HICACHE_STORAGE_PREFETCH_IO_THREADS.override(2):
            cc._start_prefetch_io_pool()
        self.addCleanup(cc._stop_prefetch_io_pool)
        with patch.object(cache_controller, "STORAGE_BATCH_SIZE", 1):
            self.assertEqual(cc._page_transfer(op), 0)
        self.assertEqual(sidecar_reads, ["h0"])

    def test_pool_restarts_with_the_storage_workers(self):
        """Flush and detach restart the pool, also with a read in flight at the
        stop, without leaking threads."""
        cc = _controller()
        cc.storage_backend = SimpleNamespace(supports_concurrent_reads=True)
        entered, release = threading.Event(), threading.Event()

        def page_get(operation, hashes, *_):
            if operation.request_id == "gated":
                entered.set()
                assert release.wait(30)
            return len(hashes)

        def pool_threads():
            return [
                t
                for t in threading.enumerate()
                if t.name.startswith("hicache-prefetch-read")
            ]

        def operation(rid):
            op = PrefetchOperation(rid, list(range(3 * PAGE)))
            op.hash_value = ["h0", "h1", "h2"]
            op.host_indices = torch.arange(3 * PAGE)
            return op

        def stop(errors):
            try:
                cc._stop_storage_threads()
            except Exception as exc:
                errors.append(exc)

        cc.page_get_func = page_get
        with (
            patch.object(cache_controller, "STORAGE_BATCH_SIZE", 1),
            patch.object(cache_controller, "STORAGE_STOP_JOIN_S", 20.0),
        ):
            for cycle in range(6):
                with envs.SGLANG_HICACHE_STORAGE_PREFETCH_IO_THREADS.override(2):
                    cc._start_storage_worker_threads()
                cc.prefetch_buffer.put(operation(f"r{cycle}"))
                acks = _wait_for(cc.ack_prefetch_queue, 4)
                self.assertEqual(
                    [a.completed_tokens for a in acks],
                    [PAGE, 2 * PAGE, 3 * PAGE, None],
                )
                self.assertEqual(len(pool_threads()), 2)
                self.assertTrue(all(t.daemon for t in pool_threads()))
                errors = []
                if cycle % 2:
                    entered.clear()
                    release.clear()
                    cc.prefetch_buffer.put(operation("gated"))
                    self.assertTrue(entered.wait(30))
                    # The read is released only once the stop is pending.
                    stopper = threading.Thread(target=stop, args=(errors,))
                    stopper.start()
                    self.assertTrue(cc.storage_stop_event.wait(30))
                    release.set()
                    stopper.join(30)
                    self.assertFalse(stopper.is_alive())
                else:
                    stop(errors)
                self.assertEqual(errors, [])
                self.assertIsNone(cc._prefetch_io_pool)
                self.assertEqual(pool_threads(), [])
                for queue in (cc.prefetch_buffer, cc.prefetch_sync_queue):
                    queue.queue.clear()
                cc.ack_prefetch_queue.queue.clear()
                cc.storage_stop_event.clear()

    def test_parallel_reads_restore_every_page_bitwise(self):
        """Parallel file-backend reads put the same KV and indexer bytes in the
        same host rows as the serial loop."""
        pages, kv_bytes, indexer_bytes = 64, 4096, 512
        kv = torch.randint(0, 256, (pages, kv_bytes), dtype=torch.uint8)
        indexer = torch.randint(0, 256, (pages, indexer_bytes), dtype=torch.uint8)
        keys = [f"page{i}" for i in range(pages)]
        rows = torch.randperm(pages)

        class Rows:
            page_size = PAGE

            def __init__(self, page_bytes):
                self.rows = torch.zeros(pages, page_bytes, dtype=torch.uint8)

            def get_dummy_flat_data_page(self):
                return torch.empty_like(self.rows[0])

            def set_from_flat_data_page(self, index, data_page):
                self.rows[int(index) // PAGE].copy_(data_page)

        with tempfile.TemporaryDirectory(prefix="hicache-parallel-") as directory:
            with envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(directory):
                backend = HiCacheFile(
                    HiCacheStorageConfig(
                        tp_rank=0,
                        tp_size=1,
                        pp_rank=0,
                        pp_size=1,
                        attn_cp_rank=0,
                        attn_cp_size=1,
                        is_mla_model=False,
                        enable_storage_metrics=False,
                        is_page_first_layout=False,
                        model_name="parallel-reads",
                    )
                )
            for key, kv_page, indexer_page in zip(keys, kv, indexer):
                self.assertTrue(backend.set(key, kv_page))
                self.assertTrue(
                    backend.set(backend._log_key(PoolName.INDEXER, key), indexer_page)
                )

            def load(threads):
                cc = _controller()
                cc.storage_backend = backend
                cc.storage_host_pool = Rows(kv_bytes)
                indexer_rows = Rows(indexer_bytes)
                backend.register_mem_host_pool_v2(indexer_rows, PoolName.INDEXER)
                cc.page_get_func = cc._generic_page_get
                with envs.SGLANG_HICACHE_STORAGE_PREFETCH_IO_THREADS.override(threads):
                    cc._start_prefetch_io_pool()
                self.addCleanup(cc._stop_prefetch_io_pool)
                op = PrefetchOperation("b", list(range(pages * PAGE)))
                op.pool_transfers = [
                    PoolTransfer(name=PoolName.INDEXER, indices_from_pool=PoolName.KV)
                ]
                op.hash_value = keys
                op.host_indices = (rows[:, None] * PAGE + torch.arange(PAGE)).reshape(
                    -1
                )
                with patch.object(cache_controller, "STORAGE_BATCH_SIZE", 4):
                    loaded = cc._page_transfer(op)
                restored = rows[:loaded]
                return (
                    loaded,
                    cc.storage_host_pool.rows[restored],
                    indexer_rows.rows[restored],
                )

            for missing in (None, 37):
                if missing is not None:
                    os.remove(
                        os.path.join(
                            directory, backend._get_suffixed_key(keys[missing]) + ".bin"
                        )
                    )
                expected = pages if missing is None else missing
                with self.subTest(missing=missing):
                    for threads in (1, 4):
                        loaded, kv_rows, indexer_rows = load(threads)
                        self.assertEqual(loaded, expected)
                        self.assertTrue(torch.equal(kv_rows, kv[:expected]))
                        self.assertTrue(torch.equal(indexer_rows, indexer[:expected]))


class TestStorageWorkersAcrossRanks(CustomTestCase):
    def _spawn(self, fn):
        with tempfile.TemporaryDirectory(prefix="hicache-workers-") as directory:
            fork_ranks(fn, args=(f"{directory}/store",), nprocs=2)

    def test_backend_failures_keep_the_ack_sequence(self):
        self._spawn(_two_rank_backend_failures_keep_the_ack_sequence)

    def test_stop_drains_in_flight_transfers_on_every_rank(self):
        self._spawn(_two_rank_stop_drains_in_flight_transfers)

    def test_parallel_stop_drains_in_flight_batches_on_every_rank(self):
        self._spawn(_two_rank_parallel_stop_drains_in_flight_batches)

    def test_parallel_stop_skips_sidecar_reads_on_every_rank(self):
        self._spawn(_two_rank_parallel_stop_skips_sidecar_reads)

    def test_parallel_partial_miss_agrees_on_every_rank(self):
        self._spawn(_two_rank_parallel_partial_miss)

    def test_read_thread_failure_keeps_the_ack_sequence(self):
        self._spawn(_two_rank_read_thread_failure)


class TestStorageWorkerLiveness(unittest.TestCase):
    def test_dead_worker_fails_the_rank_in_its_tick(self):
        """A started worker that exited makes this rank's next tick raise,
        naming it; live workers, a controller that started none, and a worker
        finishing under a pending stop do not."""
        cc = _controller()
        _tick_check(cc)()
        release = threading.Event()
        cc.backup_thread = threading.Thread(
            target=release.wait, name="hicache-backup", daemon=True
        )
        cc.backup_thread.start()
        _tick_check(cc)()
        dead = threading.Thread(target=lambda: None, name="hicache-prefetch-io")
        dead.start()
        dead.join()
        cc.prefetch_io_aux_thread = dead
        with self.assertRaises(RuntimeError) as raised:
            _tick_check(cc)()
        self.assertEqual(
            str(raised.exception),
            "HiCache storage worker thread(s) exited on this rank: hicache-prefetch-io",
        )
        # Under a pending stop a finished worker did what it was asked, but a
        # recorded crash is a death regardless.
        cc.storage_stop_event.set()
        _tick_check(cc)()
        cc._storage_worker_failures["hicache-backup"] = "RuntimeError('boom')"
        with self.assertRaises(RuntimeError) as raised:
            _tick_check(cc)()
        self.assertIn("hicache-backup", str(raised.exception))
        release.set()

    def test_invariant_violation_before_the_sidecar_ack_kills_the_worker(self):
        """A sidecar key re-alignment that fails is not a backend failure: it
        propagates, the IO worker exits, the death is recorded, the tick
        raises and so does the stop, naming the worker and the error."""
        cc = _controller(HybridCacheController)
        cc.mem_pool_host = SimpleNamespace(layout_lease=nullcontext)
        cc._page_transfer_kv_batch = lambda op, hashes, *_: len(hashes)
        cc._sync_trailing_keys = Mock(
            side_effect=AssertionError("trailing-page sidecar keys misaligned")
        )
        cc._start_storage_worker_threads()
        with self.assertLogs(cache_controller.logger, level="ERROR"):
            cc.prefetch_buffer.put(
                _hybrid_operation(
                    "r", [PoolTransfer(name=PoolName.SWA, keys=["h0", "h1"])]
                )
            )
            cc.prefetch_io_aux_thread.join(timeout=30)
        self.assertFalse(cc.prefetch_io_aux_thread.is_alive())
        self.assertEqual(cc.dead_storage_workers(), ["hicache-prefetch-io"])
        with self.assertRaises(RuntimeError):
            _tick_check(cc)()
        with self.assertRaises(RuntimeError) as raised:
            cc._stop_storage_threads()
        self.assertIn("hicache-prefetch-io (AssertionError(", str(raised.exception))


class TestHostResourceRelease(CustomTestCase):
    def test_release_waits_for_storage_workers(self):
        """Shutdown must keep host buffers readable until storage workers exit."""
        for controller_type in (HiCacheController, HybridCacheController):
            with self.subTest(controller=controller_type.__name__):
                cc = _controller(controller_type)
                buffer, reads = [42], Queue()
                cache = object.__new__(UnifiedRadixCache)
                cache.cache_controller = cc
                cache.linker = None
                cache.host_pool_group = SimpleNamespace(destroy=buffer.clear)
                cache._pending_restore_backups = []
                cache._backup_copy_events = []

                def backup():
                    cc.storage_stop_event.wait()
                    reads.put(buffer.copy())

                worker = cc._start_storage_worker("hicache-backup", backup)
                cc.backup_thread = worker
                try:
                    cache.release_host_resources()
                finally:
                    cc.storage_stop_event.set()
                    worker.join(timeout=5)
                self.assertFalse(worker.is_alive())
                self.assertEqual(reads.get_nowait(), [42])
                self.assertEqual(buffer, [])


if __name__ == "__main__":
    unittest.main()
