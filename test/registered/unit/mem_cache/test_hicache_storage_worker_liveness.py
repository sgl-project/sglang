"""HiCache storage workers: ordinary backend failures keep the per-operation
ack sequence, a worker that died fails its rank loudly in the next tick, and a
stop drains in lockstep without backend calls."""

import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers import cache_controller
from sglang.srt.managers.cache_controller import HiCacheController, PrefetchOperation
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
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
            cc._start_storage_worker_threads()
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


class TestStorageWorkersAcrossRanks(unittest.TestCase):
    def _spawn(self, fn):
        with tempfile.TemporaryDirectory(prefix="hicache-workers-") as directory:
            fork_ranks(fn, args=(f"{directory}/store",), nprocs=2)

    def test_backend_failures_keep_the_ack_sequence(self):
        self._spawn(_two_rank_backend_failures_keep_the_ack_sequence)

    def test_stop_drains_in_flight_transfers_on_every_rank(self):
        self._spawn(_two_rank_stop_drains_in_flight_transfers)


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


class TestConcurrentPrefetchReads(CustomTestCase):
    def test_read_ahead_keeps_the_hit_prefix_and_waits_for_in_flight_reads(self):
        """A miss freezes the ack prefix but later reads still own their rows."""
        cc = _controller()
        cc.storage_backend = SimpleNamespace(supports_concurrent_prefetch=True)
        cc._init_prefetch_executors(2)
        self.addCleanup(cc._shutdown_prefetch_executors)
        operation = PrefetchOperation("r", list(range(8 * PAGE)), prefix_keys=["p"])
        operation.hash_value = [f"h{i}" for i in range(8)]
        operation.host_indices = torch.arange(8 * PAGE)
        overlap = threading.Barrier(2)
        release, finished = threading.Event(), threading.Event()
        prefixes = {}

        def kv_get(op, hashes, rows, extra_info):
            prefixes[hashes[0]] = extra_info.prefix_keys
            overlap.wait(timeout=10)
            if hashes[0] == "h0":
                return 1
            if release.wait(timeout=10):
                finished.set()
            return len(hashes)

        cc.page_get_func = kv_get
        with (
            patch.object(cache_controller, "STORAGE_BATCH_SIZE", 2),
            ThreadPoolExecutor(1) as io,
        ):
            transfer = io.submit(cc._page_transfer, operation)
            try:
                acks = _wait_for(cc.prefetch_sync_queue, 4, timeout=10)
                self.assertEqual([a.completed_tokens for a in acks], [PAGE] * 4)
                self.assertFalse(transfer.done())
            finally:
                release.set()
            self.assertEqual(transfer.result(timeout=10), 1)
            self.assertTrue(finished.is_set())
        self.assertEqual(prefixes, {"h0": ["p"], "h2": ["p", "h0", "h1"]})
        self.assertTrue(cc.prefetch_sync_queue.empty())

    def test_kv_and_kv_derived_pools_are_read_concurrently(self):
        """Only the common prefix is usable when concurrent pool reads disagree."""
        cc = _controller()
        overlap = threading.Barrier(2)

        def kv_get(op, hashes, *_):
            overlap.wait(timeout=10)
            return len(hashes)

        def sidecar_get(transfers, extra_info=None):
            overlap.wait(timeout=10)
            return {"indexer": [True, False]}

        cc.page_get_func = kv_get
        cc.storage_backend = SimpleNamespace(
            supports_concurrent_prefetch=True, batch_get_v2=sidecar_get
        )
        cc._init_prefetch_executors(2)
        self.addCleanup(cc._shutdown_prefetch_executors)
        hits = cc._page_transfer_kv_batch(
            PrefetchOperation("r", list(range(2 * PAGE))),
            ["h0", "h1"],
            torch.arange(2 * PAGE),
            None,
            [PoolTransfer(name=PoolName.INDEXER, indices_from_pool=PoolName.KV)],
        )
        self.assertEqual(hits, 1)


if __name__ == "__main__":
    unittest.main()
