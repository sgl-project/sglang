"""Unit tests for SGLANG_HICACHE_STORAGE_SWA_WINDOWS_PER_PATH
(SwaStorageWindowRetention), its StorageMaintenance worker, the batch_remove_v2
storage interface with its Mooncake implementation, and its startup validation.
"""

import logging
import threading
import time
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.arg_groups.hicache_hook import (
    handle_hicache,
    handle_hicache_ratio_default,
)
from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache import storage_maintenance
from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline
from sglang.srt.mem_cache.buffer_mode.storage_existence_cache import (
    StorageExistenceCache,
)
from sglang.srt.mem_cache.hicache_storage import (
    BatchRemoveResult,
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageFailureInjector,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MOONCAKE_OBJECT_HAS_LEASE,
    MooncakeStore,
)
from sglang.srt.mem_cache.storage_maintenance import StorageMaintenance
from sglang.srt.mem_cache.unified_cache import swa_storage_retention
from sglang.srt.mem_cache.unified_cache.swa_storage_retention import (
    RemovedWindowPages,
    SwaStorageWindowRetention,
    build_swa_storage_window_retention,
    window_pages,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
    BufferBackupSnapshot,
)
from sglang.srt.server_args import ServerArgs
from sglang.test import hicache_write_back_fixtures as fixtures
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.hicache_write_back_fixtures import PAGE
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

KV, SWA = PoolName.KV, PoolName.SWA


# ---------------------------------------------------------------- fakes


class _Backend:
    """A storage backend recording batch_remove_v2 calls."""

    def __init__(self, *, remove=True, misses=0, held=(), error=None):
        self._remove = remove
        self._misses = misses
        self.held = set(held)
        self._error = error
        self.calls = []

    def supports_batch_remove(self):
        return self._remove

    def _call(self, op, keys, pool_transfers, include_kv):
        if self._error is not None:
            raise self._error
        self.calls.append((op, list(keys), pool_transfers, include_kv))
        return self._misses

    def batch_remove_v2(
        self, keys, pool_transfers=None, extra_info=None, *, include_kv=True
    ):
        held = [k for k in keys if k in self.held]
        return BatchRemoveResult(
            self._call("remove", keys, pool_transfers, include_kv), held
        )


def _sync_maintenance(backend):
    return StorageMaintenance(lambda: backend, synchronous=True)


class _TreeCore:
    """Node id -> (parent id, page hashes); 0 is the root."""

    def __init__(self):
        self.nodes = {}

    def add(self, node_id, parent, hashes):
        self.nodes[node_id] = (parent, list(hashes))

    def _chain(self, node_id):
        chain = []
        while node_id != 0:
            chain.append(node_id)
            node_id = self.nodes[node_id][0]
        return chain[::-1]

    def get_prefix_hash_values(self, node_id):
        parent = self.nodes[node_id][0]  # KeyError: node gone
        return (
            [h for n in self._chain(parent) for h in self.nodes[n][1]] if parent else []
        )


def _pages(name, n=2):
    return [f"{name}.{i}" for i in range(n)]


def _snapshot(tree, node_id):
    parent = tree.nodes[node_id][0] if node_id in tree.nodes else None
    return BufferBackupSnapshot(
        node_id=node_id,
        parent_node_id=parent or 0,
        parent_is_root=not parent,
        parent_last_hash=tree.nodes[parent][1][-1] if parent else None,
        hash_values=tree.nodes[node_id][1],
        key=RadixKey(array("q", [])),
        prefix_keys=None,
    )


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class _BlockingBackend(_Backend):
    """A backend whose removal call runs until ``release`` is set."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.started = threading.Event()
        self.release = threading.Event()

    def batch_remove_v2(self, keys, *args, **kwargs):
        self.started.set()
        self.release.wait(10)
        return super().batch_remove_v2(keys, *args, **kwargs)


def _wait_for(condition):
    deadline = time.monotonic() + 10
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


# ---------------------------------------------------------------- storage interface


class TestStorageInterface(CustomTestCase):
    def test_a_backend_does_not_remove_by_default(self):
        class Bare(HiCacheStorage):
            pass

        Bare.__abstractmethods__ = frozenset()
        backend = Bare()
        self.assertFalse(backend.supports_batch_remove())
        with self.assertRaises(NotImplementedError):
            backend.batch_remove_v2(["p"])

    def test_failure_injector_forwards_and_fails_every_key(self):
        backend = _Backend(misses=1)
        wrapped = HiCacheStorageFailureInjector(backend, 0.0, 0.0)
        transfers = [PoolTransfer(name=SWA)]
        self.assertTrue(wrapped.supports_batch_remove())
        self.assertEqual(
            wrapped.batch_remove_v2(["a"], transfers, include_kv=False),
            BatchRemoveResult(1),
        )
        self.assertEqual(wrapped.batch_remove_v2(["b"]), BatchRemoveResult(1))
        self.assertEqual(
            backend.calls,
            [("remove", ["a"], transfers, False), ("remove", ["b"], None, True)],
        )
        failing = HiCacheStorageFailureInjector(_Backend(), 0.0, 1.0)
        self.assertEqual(failing.batch_remove_v2(["a", "b"]), BatchRemoveResult(2))
        self.assertEqual(failing._backend.calls, [])


class _MooncakeBinding:
    def __init__(self, *, has_remove=True, stuck=(), leased=()):
        self.stuck = set(stuck)
        self.leased = set(leased)
        self.calls = []
        if has_remove:
            self.batch_remove = self._batch_remove

    def _batch_remove(self, keys, force):
        self.calls.append(("batch_remove", list(keys), force))
        return [
            -1
            if k in self.stuck
            else MOONCAKE_OBJECT_HAS_LEASE
            if k in self.leased
            else 0
            for k in keys
        ]

    def setup(self, *args, **kwargs):
        return 0


def _component_keys(page_keys, transfer):
    return [f"{p}_{PoolName(transfer.name).value}" for p in page_keys], 1


def _mooncake(binding, *, mla=False, kv_buffer=True, prefix=None):
    # TP rank 3; an MLA store is PP rank 0 of 2, so its objects carry "_0".
    extra_config = {
        "master_server_address": "127.0.0.1:50051",
        "check_server": False,
        "global_segment_size": 1024 * 1024,
        "local_buffer_size": 0,
    }
    if prefix is not None:
        extra_config["extra_backend_tag"] = prefix
    config = HiCacheStorageConfig(
        tp_rank=3,
        tp_size=4,
        pp_rank=0,
        pp_size=2 if mla else 1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=mla,
        enable_storage_metrics=False,
        is_page_first_layout=False,
        model_name=None,
        extra_config=extra_config,
    )
    with (
        patch.object(
            MooncakeStore, "_import_mooncake_store", return_value=lambda: binding
        ),
        patch.object(
            MooncakeStore,
            "_import_mooncake_group_semantics",
            return_value=(None, False),
        ),
    ):
        store = MooncakeStore(config)
    # What register_mem_pool_host and register_mem_host_pool_v2 record.
    store.mem_pool_host = SimpleNamespace(kv_buffer=object() if kv_buffer else None)
    store.registered_pools = {SWA: object()}
    store._get_hybrid_page_component_keys = _component_keys
    return store


class TestMooncakeRemoveTouch(CustomTestCase):
    def test_remove_is_not_forced_and_counts_objects_left(self):
        binding = _MooncakeBinding(stuck={"p0_swa"})
        store = _mooncake(binding)
        self.assertTrue(store.supports_batch_remove())
        result = store.batch_remove_v2(
            ["p0", "p1"], [PoolTransfer(name=SWA)], include_kv=False
        )
        self.assertEqual(result, BatchRemoveResult(1))
        self.assertEqual(binding.calls, [("batch_remove", ["p0_swa", "p1_swa"], False)])

    def test_objects_a_reader_holds_are_reported_by_page(self):
        # p0: both objects leased; p1: one leased, one gone; p2: removed.
        binding = _MooncakeBinding(
            leased={"p0_3_k", "p0_3_v", "p1_3_v"}, stuck={"p1_3_k"}
        )
        result = _mooncake(binding).batch_remove_v2(["p0", "p1", "p2"])
        self.assertEqual(result, BatchRemoveResult(1, ["p0", "p1"]))
        self.assertEqual(
            binding.calls[0][1],
            ["p0_3_k", "p0_3_v", "p1_3_k", "p1_3_v", "p2_3_k", "p2_3_v"],
        )

    def test_object_names(self):
        cases = [
            # (store kwargs, transfers, include_kv, expected object keys)
            ({"mla": True}, None, True, ["p0_0_k"]),
            ({"prefix": "cfg"}, None, True, ["cfg_p0_3_k", "cfg_p0_3_v"]),
            # A logical KV anchor stores no KV object.
            ({"kv_buffer": False}, [PoolTransfer(name=SWA)], True, ["p0_swa"]),
            # An unregistered pool, or KV passed as a transfer, names nothing extra.
            ({}, [PoolTransfer(name=PoolName.MAMBA)], False, []),
            ({}, [PoolTransfer(name=KV)], False, []),
        ]
        for kwargs, transfers, include_kv, expected in cases:
            with self.subTest(kwargs=kwargs, transfers=transfers):
                binding = _MooncakeBinding()
                store = _mooncake(binding, **kwargs)
                self.assertEqual(
                    store.batch_remove_v2(["p0"], transfers, include_kv=include_kv),
                    BatchRemoveResult(),
                )
                expected_calls = [("batch_remove", expected, False)] if expected else []
                self.assertEqual(binding.calls, expected_calls)

    def test_an_old_client_cannot_remove(self):
        self.assertFalse(
            _mooncake(_MooncakeBinding(has_remove=False)).supports_batch_remove()
        )


# ---------------------------------------------------------------- maintenance worker


class TestStorageMaintenance(CustomTestCase):
    def test_kv_and_window_pools_name_their_objects(self):
        backend = _Backend(misses=1)
        maintenance = _sync_maintenance(backend)
        maintenance.remove(SWA, ["a", "b"])
        maintenance.remove(KV, ["c"])
        self.assertEqual(
            backend.calls,
            [
                ("remove", ["a", "b"], [PoolTransfer(name=SWA)], False),
                ("remove", ["c"], None, True),
            ],
        )
        stats = maintenance.stats
        self.assertEqual(
            (stats["remove_ops"], stats["remove_pages"], stats["remove_misses"]),
            (2, 3, 2),
        )
        self.assertEqual(
            maintenance.pool_stats,
            {("remove", "swa"): [1, 2, 1], ("remove", "kv"): [1, 1, 1]},
        )

    def test_a_pool_given_by_its_plain_name_is_counted_and_logged(self):
        maintenance = _sync_maintenance(_Backend())
        maintenance.remove("swa", ["a"])
        maintenance.LOG_INTERVAL_S = 0.0
        with self.assertLogs(storage_maintenance.logger, level=logging.INFO) as logs:
            maintenance._maybe_log()
        self.assertIn("remove:swa=1/1/0", logs.output[-1])

    def test_nothing_to_do_without_pages_or_backend(self):
        backend = _Backend()
        _sync_maintenance(backend).remove(SWA, [])
        self.assertEqual(backend.calls, [])
        maintenance = StorageMaintenance(lambda: None, synchronous=True)
        with self.assertNoLogs(storage_maintenance.logger, level=logging.WARNING):
            maintenance.remove(KV, ["a"])
        self.assertFalse(maintenance.supports_remove())

    def test_an_unsupporting_backend_warns_once(self):
        backend = _Backend(remove=False)
        maintenance = _sync_maintenance(backend)
        with self.assertLogs(storage_maintenance.logger, level=logging.WARNING) as logs:
            for _ in range(3):
                maintenance.remove(SWA, ["a"])
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(backend.calls, [])

    def test_a_backend_error_is_counted_not_raised(self):
        maintenance = _sync_maintenance(_Backend(error=RuntimeError("down")))
        with self.assertLogs(storage_maintenance.logger, level=logging.WARNING):
            maintenance.remove(SWA, ["a"])
        self.assertEqual(maintenance.stats["errors"], 1)
        self.assertEqual(maintenance.stats["remove_ops"], 0)

    def test_background_thread_runs_queued_operations(self):
        backend = _Backend()
        maintenance = StorageMaintenance(lambda: backend)
        maintenance.remove(KV, ["a"])
        maintenance.remove(SWA, ["b"])
        deadline = time.monotonic() + 10
        while len(backend.calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual([c[1] for c in backend.calls], [["a"], ["b"]])
        self.assertEqual(maintenance._thread.name, "hicache-storage-maintenance")
        self.assertTrue(maintenance._thread.daemon)

    def test_pause_drops_queued_operations_until_resumed(self):
        backend = _Backend()
        maintenance = StorageMaintenance(lambda: backend)
        with patch.object(maintenance, "_ensure_thread"):  # nothing drains
            maintenance.remove(SWA, ["a"])
            stale = maintenance._queue.get_nowait()
            self.assertTrue(maintenance.pause())
            maintenance.remove(SWA, ["b"])
            self.assertTrue(maintenance._queue.empty())
            # One the worker took off the queue just before the pause.
            maintenance._queue.put_nowait(stale)
            maintenance.resume()
            maintenance.remove(SWA, ["c"])
        maintenance._ensure_thread()
        deadline = time.monotonic() + 10
        while not backend.calls and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual([c[1] for c in backend.calls], [["c"]])

    def test_pause_gives_up_on_a_stuck_backend_call(self):
        class Short(StorageMaintenance):
            PAUSE_TIMEOUT_S = 0.01

        maintenance = Short(lambda: _Backend())
        with maintenance._apply_lock:  # a backend call in progress
            with self.assertLogs(storage_maintenance.logger, level=logging.WARNING):
                self.assertFalse(maintenance.pause())

    def test_a_full_queue_drops_the_operation(self):
        class Small(StorageMaintenance):
            QUEUE_LIMIT = 1

        maintenance = Small(lambda: _Backend())
        with patch.object(maintenance, "_ensure_thread"):  # nothing drains
            maintenance.remove(KV, ["a"])
            maintenance.remove(KV, ["b"])
        self.assertEqual(maintenance.stats["dropped"], 1)

    def _held_maintenance(self, backend):
        clock = _Clock()
        maintenance = StorageMaintenance(lambda: backend, synchronous=True, clock=clock)
        return maintenance, clock

    def test_a_held_page_is_removed_again_after_the_delay(self):
        backend = _Backend(held={"a"})
        maintenance, clock = self._held_maintenance(backend)
        maintenance.remove(SWA, ["a", "b"])
        backend.held.clear()  # the reader's lease runs out
        clock.now += StorageMaintenance.RETRY_DELAYS_S[0] - 0.1
        maintenance.run_due_retries()
        self.assertEqual([c[1] for c in backend.calls], [["a", "b"]])
        clock.now += 0.1
        maintenance.run_due_retries()
        self.assertEqual([c[1] for c in backend.calls], [["a", "b"], ["a"]])
        self.assertEqual(maintenance._retries, [])
        stats = maintenance.stats
        self.assertEqual(
            (
                stats["remove_ops"],
                stats["remove_pages"],
                stats["remove_held"],
                stats["remove_abandoned"],
            ),
            (1, 2, 1, 0),
        )
        self.assertEqual(maintenance.pool_stats, {("remove", "swa"): [1, 2, 0]})

    def test_a_page_held_past_the_last_delay_is_left_to_the_backend(self):
        backend = _Backend(held={"a"})
        maintenance, clock = self._held_maintenance(backend)
        maintenance.remove(SWA, ["a"])
        for delay in StorageMaintenance.RETRY_DELAYS_S:
            clock.now += delay
            maintenance.run_due_retries()
        self.assertEqual(len(backend.calls), 1 + len(StorageMaintenance.RETRY_DELAYS_S))
        self.assertEqual(maintenance._retries, [])
        self.assertEqual(maintenance._removing, {})
        self.assertEqual(
            (maintenance.stats["remove_held"], maintenance.stats["remove_abandoned"]),
            (1 + len(StorageMaintenance.RETRY_DELAYS_S), 1),
        )

    def test_dropping_pending_work_drops_held_removals(self):
        for drop in ("drop_pending", "pause"):
            with self.subTest(drop=drop):
                backend = _Backend(held={"a"})
                maintenance, clock = self._held_maintenance(backend)
                maintenance.remove(SWA, ["a"])
                self.assertTrue(getattr(maintenance, drop)())
                self.assertEqual(maintenance._retries, [])
                clock.now += max(StorageMaintenance.RETRY_DELAYS_S)
                maintenance.run_due_retries()
                self.assertEqual(len(backend.calls), 1)

    def test_a_held_removal_queued_before_a_drop_is_skipped(self):
        backend = _Backend(held={"a"})
        maintenance, clock = self._held_maintenance(backend)
        maintenance.remove(SWA, ["a"])
        stale = list(maintenance._retries)
        maintenance.drop_pending()
        maintenance._retries.extend(stale)  # one the worker popped just before
        clock.now += StorageMaintenance.RETRY_DELAYS_S[0]
        maintenance.run_due_retries()
        self.assertEqual(len(backend.calls), 1)

    def test_too_many_held_removals_are_left_to_the_backend(self):
        class Small(StorageMaintenance):
            QUEUE_LIMIT = 1

        backend = _Backend(held={"a", "b"})
        maintenance = Small(lambda: backend, synchronous=True, clock=_Clock())
        maintenance.remove(SWA, ["a"])
        maintenance.remove(SWA, ["b"])
        self.assertEqual(len(maintenance._retries), 1)
        self.assertEqual(maintenance.stats["remove_abandoned"], 1)

    def test_background_thread_retries_a_held_page(self):
        class Quick(StorageMaintenance):
            RETRY_DELAYS_S = (0.05,)

        backend = _Backend(held={"a"})
        maintenance = Quick(lambda: backend)
        maintenance.remove(SWA, ["a"])
        deadline = time.monotonic() + 10
        while not backend.calls and time.monotonic() < deadline:
            time.sleep(0.01)
        backend.held.clear()
        while len(backend.calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual([c[1] for c in backend.calls], [["a"], ["a"]])
        self.assertEqual(maintenance.stats["remove_abandoned"], 0)

    def test_a_settled_removal_decision_is_forgotten(self):
        cases = {
            "removed": _Backend(),
            "missing": _Backend(misses=1),
            "failed": _Backend(error=RuntimeError("boom")),
        }
        for name, backend in cases.items():
            with self.subTest(name):
                maintenance = _sync_maintenance(backend)
                with patch.object(storage_maintenance.logger, "exception"):
                    maintenance.remove(SWA, ["a"])
                self.assertEqual(maintenance._removing, {})
                self.assertEqual(maintenance._removing_now, set())

        class Small(StorageMaintenance):
            QUEUE_LIMIT = 1

        maintenance = Small(lambda: _Backend())
        with patch.object(maintenance, "_ensure_thread"):  # nothing drains
            maintenance.remove(SWA, ["a"])
            maintenance.remove(SWA, ["b"])
        self.assertEqual(set(maintenance._removing), {("swa", "a")})

    def test_a_page_written_again_is_not_removed_by_an_earlier_decision(self):
        backend = _Backend(held={"a", "b"})
        maintenance, clock = self._held_maintenance(backend)
        maintenance.remove(SWA, ["a", "b"])
        maintenance.cancel_removals(SWA, ["a"])  # "a" is written again
        backend.held.clear()
        clock.now += StorageMaintenance.RETRY_DELAYS_S[0]
        maintenance.run_due_retries()
        self.assertEqual([c[1] for c in backend.calls], [["a", "b"], ["b"]])
        self.assertEqual(maintenance._removing, {})
        maintenance.remove(SWA, ["a"])  # a later decision stands
        self.assertEqual(backend.calls[-1][1], ["a"])

    def test_a_queued_removal_skips_a_page_written_again(self):
        backend = _Backend()
        maintenance = StorageMaintenance(lambda: backend)
        with maintenance._apply_lock:  # the worker waits to run it
            maintenance.remove(SWA, ["a", "b"])
            maintenance.cancel_removals(SWA, ["b"])
        self.assertTrue(_wait_for(lambda: backend.calls))
        self.assertEqual([c[1] for c in backend.calls], [["a"]])

    def test_a_write_waits_for_a_running_removal_of_its_pages(self):
        backend = _BlockingBackend(held={"a"})
        clock = _Clock()
        maintenance = StorageMaintenance(lambda: backend, clock=clock)
        maintenance.remove(SWA, ["a", "b"])
        self.assertTrue(backend.started.wait(10))
        maintenance.cancel_removals(SWA, ["a"])  # never waits
        written = threading.Event()

        def write():
            maintenance.wait_for_removals([(KV, ["a"]), (SWA, ["a"])])
            written.set()

        threading.Thread(target=write, daemon=True).start()
        self.assertFalse(written.wait(0.2))
        maintenance.wait_for_removals([(SWA, ["c"]), ("swa", [])])  # no wait
        backend.release.set()
        self.assertTrue(written.wait(10))
        clock.now += max(StorageMaintenance.RETRY_DELAYS_S)
        with maintenance._apply_lock:
            maintenance.run_due_retries()
            self.assertEqual(maintenance._removing, {})
        self.assertEqual(len(backend.calls), 1)

    def test_a_waiting_write_warns_and_ends_when_storage_stops(self):
        class Short(StorageMaintenance):
            WRITE_WAIT_LOG_S = 0.5

        maintenance = Short(lambda: _Backend())
        maintenance._removing_now.add(("swa", "a"))
        calls = []

        def stopping():
            calls.append(None)
            return len(calls) > 3

        with self.assertLogs(storage_maintenance.logger, level=logging.WARNING):
            maintenance.wait_for_removals([(SWA, ["a"])], stopping)
        self.assertEqual(len(calls), 4)

    def test_a_rejected_removal_keeps_the_running_one(self):
        class Small(StorageMaintenance):
            QUEUE_LIMIT = 1

        backend = _BlockingBackend()
        maintenance = Small(lambda: backend)
        maintenance.remove(SWA, ["a"])
        self.assertTrue(backend.started.wait(10))
        maintenance.remove(SWA, ["x"])  # fills the queue
        maintenance.remove(SWA, ["a"])  # dropped
        self.assertEqual(maintenance.stats["dropped"], 1)
        self.assertIn(("swa", "a"), maintenance._removing_now)
        self.assertIn(("swa", "a"), maintenance._removing)
        written = threading.Event()

        def write():
            maintenance.wait_for_removals([(SWA, ["a"])])
            written.set()

        threading.Thread(target=write, daemon=True).start()
        self.assertFalse(written.wait(0.2))
        backend.release.set()
        self.assertTrue(written.wait(10))

    def test_a_held_result_after_a_drop_gave_up_is_not_retried(self):
        class Short(StorageMaintenance):
            PAUSE_TIMEOUT_S = 0.01

        backend = _BlockingBackend(held={"a"})
        clock = _Clock()
        maintenance = Short(lambda: backend, clock=clock)
        maintenance.remove(SWA, ["a"])
        self.assertTrue(backend.started.wait(10))
        with self.assertLogs(storage_maintenance.logger, level=logging.WARNING):
            self.assertFalse(maintenance.pause())
        backend.release.set()
        self.assertTrue(_wait_for(lambda: maintenance.stats["remove_held"]))
        clock.now += max(StorageMaintenance.RETRY_DELAYS_S)
        with maintenance._apply_lock:  # the call is over
            self.assertEqual(maintenance._retries, [])
            maintenance.run_due_retries()
        self.assertEqual(len(backend.calls), 1)


# ---------------------------------------------------------------- SWA window retention


class TestRemovedWindowPages(CustomTestCase):
    def test_covers(self):
        beliefs = StorageExistenceCache().pool(SWA)
        beliefs.add(["s1"])
        removed = RemovedWindowPages()
        self.assertFalse(removed.covers(SWA, ["r1"], beliefs))  # none removed
        removed.add(SWA, ["r1", "r2"])
        self.assertTrue(removed.covers(SWA, ["r1", "r2"], beliefs))
        self.assertTrue(removed.covers(SWA, ["r1", "s1"], beliefs))
        self.assertFalse(removed.covers(SWA, ["r1", "x"], beliefs))
        self.assertFalse(removed.covers(SWA, ["x"], beliefs))
        self.assertFalse(removed.covers(KV, ["r1"], beliefs))
        self.assertEqual(removed.covered_hits, 3)

    def test_bounded(self):
        removed = RemovedWindowPages(max_pages=2)
        removed.add(SWA, ["a", "b", "c"])
        self.assertEqual(len(removed), 2)
        beliefs = StorageExistenceCache().pool(SWA)
        self.assertFalse(removed.covers(SWA, ["a"], beliefs))
        self.assertTrue(removed.covers(SWA, ["c"], beliefs))


class TestSwaStorageWindowRetention(CustomTestCase):
    WINDOW = 2

    def setUp(self):
        self.tree = _TreeCore()
        self.beliefs = StorageExistenceCache()
        self.backend = _Backend()

    def _retention(self, k, backend=None):
        return SwaStorageWindowRetention(
            k, _sync_maintenance(backend or self.backend), RemovedWindowPages()
        )

    def _ack(self, retention, node_id, parent=None):
        if node_id not in self.tree.nodes:
            self.tree.add(node_id, parent, _pages(f"n{node_id}"))
        pages = self.tree.nodes[node_id][1]
        self.beliefs.pool(SWA).add(pages)
        retention.on_window_written(
            SWA,
            _snapshot(self.tree, node_id),
            pages,
            self.WINDOW,
            self.tree,
            self.beliefs,
        )

    def _removed(self):
        out = [c[1] for c in self.backend.calls if c[0] == "remove"]
        self.backend.calls.clear()
        return out

    def test_keeps_the_newest_k_windows_per_path(self):
        retention = self._retention(2)
        self._ack(retention, 1, 0)
        self._ack(retention, 2, 1)
        self.assertEqual(self._removed(), [])
        self._ack(retention, 3, 2)
        self.assertEqual(self._removed(), [_pages("n1")])
        self.assertFalse(self.beliefs.pool(SWA).covered(_pages("n1")))
        self.assertTrue(self.beliefs.pool(SWA).covered(_pages("n2")))
        self.assertTrue(
            retention.removed.covers(SWA, _pages("n1"), self.beliefs.pool(SWA))
        )
        self._ack(retention, 4, 3)
        self.assertEqual(self._removed(), [_pages("n2")])
        self.assertEqual(len(retention), 2)

    def test_only_the_rank_that_writes_a_pool_removes_it(self):
        # TP ranks can share one object; its writer removes it, and every
        # rank still treats it as removed.
        writer, peer = _Backend(), _Backend()
        retentions, beliefs = [], []
        for backend, writes in ((writer, True), (peer, False)):
            retention = SwaStorageWindowRetention(
                2,
                _sync_maintenance(backend),
                RemovedWindowPages(),
                removes_pool=lambda pool, writes=writes: writes,
            )
            self.beliefs = StorageExistenceCache()
            for node_id in (1, 2, 3):
                self._ack(retention, node_id, node_id - 1)
            retentions.append(retention)
            beliefs.append(self.beliefs)
        self.assertEqual([c[1] for c in writer.calls], [_pages("n1")])
        self.assertEqual(peer.calls, [])
        for retention, rank_beliefs in zip(retentions, beliefs):
            self.assertIn((SWA, "n1.0"), retention.removed._pages)
            self.assertFalse(rank_beliefs.pool(SWA).covered(_pages("n1")))

    def test_k_of_three(self):
        retention = self._retention(3)
        for node_id in range(1, 5):
            self._ack(retention, node_id, node_id - 1)
        self.assertEqual(self._removed(), [_pages("n1")])

    def test_a_window_another_branch_keeps_stays(self):
        retention = self._retention(2)
        self._ack(retention, 1, 0)
        self._ack(retention, 2, 1)
        self._ack(retention, 12, 1)  # a sibling branch keeps window 1
        self._ack(retention, 3, 2)
        self.assertEqual(self._removed(), [])
        self.assertEqual(retention.stats["fork_kept"], 1)
        # Window 1 stays while any window that once kept it is still
        # recorded off the acking path (window 2 here).
        self._ack(retention, 13, 12)
        self.assertEqual(self._removed(), [])
        self._ack(retention, 4, 3)
        self.assertEqual(self._removed(), [_pages("n2")])
        # Both keepers are gone or on the path now.
        self._ack(retention, 14, 13)
        self.assertEqual(self._removed(), [_pages("n12") + _pages("n1")])

    def test_a_gone_node_removes_nothing(self):
        for k in (2, 3):
            with self.subTest(k=k):
                self.tree = _TreeCore()
                retention = self._retention(k)
                self._ack(retention, 1, 0)
                self._ack(retention, 2, 1)
                self.tree.add(3, 2, _pages("n3"))
                snapshot = _snapshot(self.tree, 3)
                del self.tree.nodes[3]  # evicted before its ack
                retention.on_window_written(
                    SWA, snapshot, _pages("n3"), self.WINDOW, self.tree, self.beliefs
                )
                self.assertEqual(self._removed(), [])
                self.assertEqual(retention.stats["node_gone"], 1)

    def test_clear_forgets_windows_and_removed_pages(self):
        retention = self._retention(2)
        for node_id in range(1, 4):
            self._ack(retention, node_id, node_id - 1)
        self.assertEqual(self._removed(), [_pages("n1")])
        retention.clear()
        self.assertEqual(len(retention), 0)
        self.assertEqual(len(retention.removed), 0)

    def test_a_backend_without_remove_keeps_everything(self):
        retention = self._retention(2, backend=_Backend(remove=False))
        with self.assertLogs(storage_maintenance.logger, level=logging.WARNING):
            for node_id in range(1, 4):
                self._ack(retention, node_id, node_id - 1)
        self.assertEqual(len(retention.removed), 0)
        self.assertTrue(self.beliefs.pool(SWA).covered(_pages("n1")))

    def test_an_empty_write_records_nothing(self):
        retention = self._retention(2)
        self.tree.add(1, 0, _pages("n1"))
        retention.on_window_written(
            SWA, _snapshot(self.tree, 1), [], self.WINDOW, self.tree, self.beliefs
        )
        self.assertEqual(len(retention), 0)

    def test_window_pages_and_builder(self):
        self.assertEqual(window_pages(SimpleNamespace(sliding_window_size=8), 4), 3)
        self.assertEqual(window_pages(SimpleNamespace(sliding_window_size=9), 4), 4)
        maintenance, removed = _sync_maintenance(_Backend()), RemovedWindowPages()
        self.assertIsNone(
            build_swa_storage_window_retention(0, maintenance, removed, True)
        )
        with self.assertLogs(swa_storage_retention.logger, level=logging.WARNING):
            self.assertIsNone(
                build_swa_storage_window_retention(2, maintenance, removed, False)
            )
        built = build_swa_storage_window_retention(2, maintenance, removed, True)
        self.assertEqual(built.windows_per_path, 2)
        self.assertIs(built.removed, removed)
        with self.assertRaises(ValueError):
            SwaStorageWindowRetention(0, maintenance, removed)


# ---------------------------------------------------------------- buffer pipeline hooks


def _pipeline(tree, retention=None):
    # A device pool with no sliding-window sub-pool, sized only for the anchor-lock cap.
    kvcache = SimpleNamespace(
        size=64 * PAGE, layer_router=SimpleNamespace(sub_pool=lambda kind: None)
    )
    cache = SimpleNamespace(
        storage_existence_cache=StorageExistenceCache(),
        page_size=PAGE,
        tree_core=tree,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: kvcache),
    )
    pipeline = BufferModePipeline(
        cache,
        SimpleNamespace(pool_name=SWA, sliding_window_size=PAGE),
        write_backlog_cap=1 << 30,
    )
    pipeline._free_staging_now = MagicMock()
    pipeline._finish_inflight = MagicMock()
    if retention is not None:
        pipeline.swa_window_retention = retention
    return pipeline


def _controller():
    # A one-layer CPU device pool; the transfer engine's streams need a device.
    device_pool = SimpleNamespace(
        layer_router=SimpleNamespace(wrapped_view=lambda: None),
        device="cpu",
        layer_num=1,
        register_layer_transfer_counter=lambda counter: None,
    )
    with patch("sglang.srt.managers.cache_controller.L2TransferEngine"):
        return HiCacheController(
            token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: device_pool),
            mem_pool_host=None,
            page_size=PAGE,
            tp_group=None,
            load_cache_event=threading.Event(),
        )


def _entry(tree, node_id, pool=SWA):
    return SimpleNamespace(
        intent=SimpleNamespace(pool=pool, snapshot=_snapshot(tree, node_id)),
        keys_by_pool={pool: tree.nodes[node_id][1]},
        host_indices=None,
        aux_xfers=[],
        occupied_units=0,
    )


class TestBufferPipelineHooks(CustomTestCase):
    def setUp(self):
        self.tree = _TreeCore()
        for node_id in range(1, 4):
            self.tree.add(node_id, node_id - 1, _pages(f"n{node_id}"))
        self.backend = _Backend()

    def _ack_all(self, pipeline):
        for op, node_id in enumerate(range(1, 4)):
            pipeline.ongoing_backup[op] = _entry(self.tree, node_id)
            pipeline.finish_storage_write_ack(op)

    def test_window_acks_remove_superseded_windows_and_block_their_rewrite(self):
        pipeline = _pipeline(self.tree)
        retention = SwaStorageWindowRetention(
            2, _sync_maintenance(self.backend), pipeline.removed_window_pages
        )
        pipeline.swa_window_retention = retention
        self._ack_all(pipeline)
        self.assertEqual(
            [c[:2] for c in self.backend.calls], [("remove", _pages("n1"))]
        )
        self.assertEqual(pipeline._free_staging_now.call_count, 3)
        beliefs = pipeline._cache.storage_existence_cache.pool(SWA)
        self.assertFalse(beliefs.covered(_pages("n1")))
        self.assertTrue(pipeline._pool_covered(SWA, _pages("n1")))
        self.assertFalse(pipeline._pool_covered(KV, _pages("n1")))
        self.assertFalse(pipeline._pool_covered(SWA, ["unknown"]))

    def _stage(self, pipeline, keys_by_pool, host_indices):
        cache = pipeline._cache
        cache.cache_controller = MagicMock()
        cache.cache_controller.write.return_value = host_indices
        cache.inc_lock_ref = MagicMock()
        cache.builds_storage_kv_event_metadata = False
        pipeline._backup_ack_seq = 0
        pipeline.ongoing_write_through = {}
        pipeline._release_queued_span = MagicMock()
        intent = SimpleNamespace(pool=SWA, snapshot=_snapshot(self.tree, 1))
        with (
            patch.object(pipeline, "_kv_shard_host_pool", return_value=None),
            patch.object(pipeline, "host_allocation_units", return_value=1),
        ):
            return pipeline._stage_backup_intent(intent, MagicMock(), [], keys_by_pool)

    def test_a_rewrite_staged_while_a_removal_is_held_keeps_the_page(self):
        backend = _Backend(held=set(_pages("n1")))
        clock = _Clock()
        maintenance = StorageMaintenance(lambda: backend, synchronous=True, clock=clock)
        pipeline = _pipeline(self.tree)
        pipeline.swa_window_retention = SwaStorageWindowRetention(
            2, maintenance, pipeline.removed_window_pages
        )
        self._ack_all(pipeline)  # n1's window is removed, but held
        keys = {KV: _pages("n1"), SWA: _pages("n1")}
        self.assertFalse(self._stage(pipeline, keys, host_indices=None))
        self.assertEqual(len(pipeline.removed_window_pages), 2)
        self.assertTrue(self._stage(pipeline, keys, host_indices=MagicMock()))
        self.assertEqual(len(pipeline.removed_window_pages), 0)
        backend.held.clear()
        clock.now += max(StorageMaintenance.RETRY_DELAYS_S)
        maintenance.run_due_retries()
        self.assertEqual([c[1] for c in backend.calls], [_pages("n1")])

    def test_the_backup_thread_runs_the_write_fence_first(self):
        controller = _controller()
        order = []
        controller._page_backup = lambda operation: order.append("write")
        self.assertIsNone(controller.storage_write_fence)
        controller._page_backup_or_log(SimpleNamespace(completed_tokens=0))
        controller.storage_write_fence = lambda operation: order.append("fence")
        controller._page_backup_or_log(SimpleNamespace(completed_tokens=0))
        self.assertEqual(order, ["write", "fence", "write"])

    def test_off_by_default(self):
        pipeline = _pipeline(self.tree)
        self.assertIsNone(pipeline.swa_window_retention)
        self._ack_all(pipeline)
        self.assertEqual(self.backend.calls, [])
        self.assertIsNone(pipeline._removed_window_pages)
        self.assertFalse(pipeline._pool_covered(SWA, ["unknown"]))

    def test_a_non_window_pool_ack_is_ignored(self):
        retention = MagicMock()
        pipeline = _pipeline(self.tree, retention)
        pipeline.ongoing_backup[0] = _entry(self.tree, 1, pool=KV)
        pipeline.finish_storage_write_ack(0)
        retention.on_window_written.assert_not_called()

    def test_a_retention_error_does_not_break_the_ack(self):
        retention = MagicMock()
        retention.on_window_written.side_effect = RuntimeError("boom")
        pipeline = _pipeline(self.tree, retention)
        pipeline.ongoing_backup[0] = _entry(self.tree, 1)
        with self.assertLogs(
            "sglang.srt.mem_cache.buffer_mode.pipeline", logging.WARNING
        ):
            pipeline.finish_storage_write_ack(0, written_pages=1)
        args = retention.on_window_written.call_args.args
        self.assertEqual(args[2], ["n1.0"])  # the written prefix only
        self.assertEqual(args[3], 2)  # a PAGE-token window spans 2 pages
        pipeline._free_staging_now.assert_called_once()
        pipeline._finish_inflight.assert_called_once()


# ---------------------------------------------------------------- cache wiring


def _hybrid_cache(backend):
    return fixtures.hybrid_write_back_cache(
        backend,
        device_tokens=64 * PAGE,
        swa_device_tokens=64 * PAGE,
        host_tokens=64 * PAGE,
        swa_host_tokens=64 * PAGE,
        sliding_window=2 * PAGE,
    )[0]


class TestCacheWiring(CustomTestCase):
    def _init(self, cache, windows=0, pipeline=True):
        if pipeline:
            cache.buffer_pipeline = SimpleNamespace(
                removed_window_pages=RemovedWindowPages(), swa_window_retention=None
            )
        with envs.SGLANG_HICACHE_STORAGE_SWA_WINDOWS_PER_PATH.override(windows):
            cache._init_storage_retention()

    def _check_write_fence(self, cache):
        controller = cache.cache_controller
        self.assertEqual(controller.storage_write_fence, cache._fence_storage_write)
        controller.storage_stop_event = threading.Event()  # the fixture has none
        operation = SimpleNamespace(
            hash_value=["k"],
            pool_transfers=[
                PoolTransfer(name=SWA, keys=["s"]),
                PoolTransfer(name=PoolName.DRAFT),
            ],
        )
        retention = cache.buffer_pipeline.swa_window_retention
        self.assertEqual(retention._removes_pool, cache._writes_storage_pool)
        controller.should_backup = MagicMock(return_value=False)
        self.assertFalse(cache._writes_storage_pool(SWA))
        (transfer,) = controller.should_backup.call_args.args
        self.assertEqual(transfer.name, SWA)
        with patch.object(cache.storage_maintenance, "wait_for_removals") as wait:
            cache._fence_storage_write(operation)
        pool_pages, stopping = wait.call_args.args
        self.assertEqual(pool_pages, [(KV, ["k"]), (SWA, ["s"])])
        self.assertIs(stopping.__self__, controller.storage_stop_event)

    def test_variable_installs_the_policy(self):
        cache = _hybrid_cache("python")
        self._init(cache, windows=2)
        retention = cache.buffer_pipeline.swa_window_retention
        self.assertEqual(retention.windows_per_path, 2)
        self.assertIs(retention.removed, cache.buffer_pipeline.removed_window_pages)
        self._check_write_fence(cache)

    def test_default_installs_nothing(self):
        cache = _hybrid_cache("python")
        self._init(cache)
        self.assertIsNone(getattr(cache.cache_controller, "storage_write_fence", None))
        self.assertIsNone(cache.buffer_pipeline.swa_window_retention)
        self.assertIsNone(cache._storage_maintenance)

    def test_windows_without_a_window_component_warn(self):
        cache = fixtures.write_back_cache(
            "python", device_tokens=64 * PAGE, host_tokens=64 * PAGE
        )[0]
        with self.assertLogs(swa_storage_retention.logger, level=logging.WARNING):
            self._init(cache, windows=2)
        self.assertIsNone(cache.buffer_pipeline.swa_window_retention)

    def test_emptying_or_detaching_storage_forgets_retention(self):
        cache = _hybrid_cache("python")
        self._init(cache, windows=2)
        retention = cache.buffer_pipeline.swa_window_retention
        attachment = MagicMock()
        attachment.clear.return_value = True
        attachment.attach.return_value = (True, "")
        attachment.detach.return_value = (True, "")
        cache._storage_attachment = attachment
        with patch.object(retention, "clear") as clear:
            self.assertTrue(cache.clear_storage_backend())
            self.assertEqual(clear.call_count, 1)
            # Attaching the backend already attached only updates policies.
            self.assertEqual(cache.attach_storage_backend("mooncake"), (True, ""))
            self.assertEqual(clear.call_count, 1)
            self.assertEqual(cache.detach_storage_backend(), (True, ""))
            self.assertEqual(clear.call_count, 2)
            attachment.clear.return_value = False
            attachment.detach.return_value = (False, "refused")
            cache.clear_storage_backend()
            cache.detach_storage_backend()
        self.assertEqual(clear.call_count, 2)

    def test_clear_drops_queued_removals(self):
        cache = _hybrid_cache("python")
        cache.cache_controller.storage_backend = _Backend()
        maintenance = cache.storage_maintenance
        attachment = MagicMock()
        attachment.clear.return_value = True
        cache._storage_attachment = attachment
        with patch.object(maintenance, "_ensure_thread"):  # nothing drains
            maintenance.remove(SWA, ["a"])
            self.assertTrue(cache.clear_storage_backend())
            self.assertTrue(maintenance._queue.empty())
            maintenance.remove(SWA, ["b"])
            self.assertEqual(maintenance._queue.qsize(), 1)
            with patch.object(maintenance, "drop_pending", return_value=False):
                self.assertTrue(cache.clear_storage_backend())
        self.assertEqual(attachment.clear.call_count, 2)

    def test_maintenance_pauses_while_the_backend_goes_away(self):
        cache = _hybrid_cache("python")
        cache.cache_controller.storage_backend = _Backend()
        maintenance = cache.storage_maintenance
        attachment = MagicMock()
        cache._storage_attachment = attachment
        detach_result = [(True, "")]
        queued = []

        def submit_while_closing():
            # As an ack drained by the detach would.
            maintenance.remove(SWA, ["a"])
            queued.append(maintenance._queue.qsize())
            return detach_result[0]

        attachment.detach.side_effect = submit_while_closing
        attachment.shutdown.side_effect = submit_while_closing
        attachment.attach.return_value = (True, "")
        with patch.object(maintenance, "_ensure_thread"):  # nothing drains
            self.assertEqual(cache.detach_storage_backend(), (True, ""))
            self.assertTrue(maintenance._paused)
            self.assertEqual(cache.attach_storage_backend("mooncake"), (True, ""))
            self.assertFalse(maintenance._paused)
            detach_result[0] = (False, "refused")
            self.assertEqual(cache.detach_storage_backend(), (False, "refused"))
            self.assertFalse(maintenance._paused)
            with patch.object(maintenance, "pause", return_value=False):
                ok, _ = cache.detach_storage_backend()
            self.assertFalse(ok)
            self.assertFalse(maintenance._paused)
            self.assertEqual(attachment.detach.call_count, 2)
            cache.shutdown()
            attachment.shutdown.reset_mock()
            with patch.object(maintenance, "pause", return_value=False):
                cache.shutdown()
            attachment.shutdown.assert_not_called()
        self.assertEqual(queued, [0, 0, 0])

    def test_maintenance_follows_the_attached_backend(self):
        cache = _hybrid_cache("python")
        cache.cache_controller.storage_backend = None
        maintenance = cache.storage_maintenance
        self.assertIs(cache.storage_maintenance, maintenance)
        self.assertFalse(maintenance.supports_remove())
        cache.cache_controller.storage_backend = _Backend()
        self.assertTrue(maintenance.supports_remove())


# ---------------------------------------------------------------- server arguments


class TestStartupValidation(CustomTestCase):
    def setUp(self):
        # Server-argument resolution reconfigures the root logger.
        root = logging.getLogger()
        saved = (list(root.handlers), root.level)

        def restore():
            root.handlers = saved[0]
            root.setLevel(saved[1])

        self.addCleanup(restore)

    def _handle(self, windows=0, **overrides):
        args = ServerArgs(model_path="dummy", **overrides)
        handle_hicache_ratio_default(args)
        with envs.SGLANG_HICACHE_STORAGE_SWA_WINDOWS_PER_PATH.override(windows):
            handle_hicache(args)

    def test_default_is_off(self):
        self.assertEqual(envs.SGLANG_HICACHE_STORAGE_SWA_WINDOWS_PER_PATH.default, 0)
        with envs.SGLANG_HICACHE_STORAGE_SWA_WINDOWS_PER_PATH.override("2"):
            self.assertEqual(envs.SGLANG_HICACHE_STORAGE_SWA_WINDOWS_PER_PATH.get(), 2)

    def test_validation(self):
        storage = dict(
            enable_hierarchical_cache=True,
            hicache_storage_backend="file",
            hicache_host_memory_mode="buffer_only",
        )
        rejected = [
            (dict(windows=-1), "must be >= 0"),
            (dict(windows=2), "--enable-hierarchical-cache"),
            (
                dict(windows=2, enable_hierarchical_cache=True),
                "--hicache-storage-backend",
            ),
            (
                dict(storage, hicache_host_memory_mode="cache", windows=2),
                "buffer_only",
            ),
        ]
        for overrides, message in rejected:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, message):
                    self._handle(**overrides)
        for overrides in (
            {},
            dict(storage, windows=2),
            dict(storage, hicache_host_memory_mode="cache"),
        ):
            with self.subTest(overrides=overrides):
                self._handle(**overrides)


if __name__ == "__main__":
    unittest.main()
