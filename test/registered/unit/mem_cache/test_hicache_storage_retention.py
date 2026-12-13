"""Unit tests for HiCache storage-tier retention:
SGLANG_HICACHE_STORAGE_TOUCH_INTERVAL (StorageTouchOnHit) and
SGLANG_HICACHE_STORAGE_SWA_WINDOWS_PER_PATH (SwaStorageWindowRetention), the
StorageMaintenance worker they share, the batch_remove_v2 / batch_touch_v2
storage interface with its Mooncake implementation, and the startup validation
of both variables.
"""

import logging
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
from sglang.srt.managers.req import Req
from sglang.srt.mem_cache import storage_maintenance, unified_radix_cache
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline
from sglang.srt.mem_cache.buffer_mode.storage_existence_cache import (
    StorageExistenceCache,
)
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageFailureInjector,
    PoolName,
    PoolTransfer,
    SidecarPoolSpec,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.srt.mem_cache.storage_maintenance import (
    StorageMaintenance,
    StorageTouchOnHit,
)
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
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test import hicache_write_back_fixtures as fixtures
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.hicache_write_back_fixtures import PAGE, insert_hybrid_seq
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

KV, SWA = PoolName.KV, PoolName.SWA


# ---------------------------------------------------------------- fakes


class _Backend:
    """A storage backend recording batch_remove_v2 / batch_touch_v2 calls."""

    def __init__(self, *, remove=True, touch=True, misses=0, error=None):
        self._remove = remove
        self._touch = touch
        self._misses = misses
        self._error = error
        self.calls = []

    def supports_batch_remove(self):
        return self._remove

    def supports_batch_touch(self):
        return self._touch

    def _call(self, op, keys, pool_transfers, include_kv):
        if self._error is not None:
            raise self._error
        self.calls.append((op, list(keys), pool_transfers, include_kv))
        return self._misses

    def batch_remove_v2(
        self, keys, pool_transfers=None, extra_info=None, *, include_kv=True
    ):
        return self._call("remove", keys, pool_transfers, include_kv)

    def batch_touch_v2(
        self, keys, pool_transfers=None, extra_info=None, *, include_kv=True
    ):
        return self._call("touch", keys, pool_transfers, include_kv)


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

    def collect_path_info(self, end_node_ids):
        return tuple(
            tuple(SimpleNamespace(node_id=n) for n in self._chain(node_id))
            for node_id in end_node_ids
        )

    def get_hash_values(self, node_id):
        return list(self.nodes[node_id][1])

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


# ---------------------------------------------------------------- storage interface


class TestStorageInterface(CustomTestCase):
    def test_a_backend_neither_removes_nor_touches_by_default(self):
        class Bare(HiCacheStorage):
            pass

        Bare.__abstractmethods__ = frozenset()
        backend = Bare()
        self.assertFalse(backend.supports_batch_remove())
        self.assertFalse(backend.supports_batch_touch())
        with self.assertRaises(NotImplementedError):
            backend.batch_remove_v2(["p"])
        with self.assertRaises(NotImplementedError):
            backend.batch_touch_v2(["p"])

    def test_failure_injector_forwards_and_fails_every_key(self):
        backend = _Backend(misses=1)
        wrapped = HiCacheStorageFailureInjector(backend, 0.0, 0.0)
        transfers = [PoolTransfer(name=SWA)]
        self.assertTrue(wrapped.supports_batch_remove())
        self.assertTrue(wrapped.supports_batch_touch())
        self.assertEqual(wrapped.batch_remove_v2(["a"], transfers, include_kv=False), 1)
        self.assertEqual(wrapped.batch_touch_v2(["b"]), 1)
        self.assertEqual(
            backend.calls,
            [("remove", ["a"], transfers, False), ("touch", ["b"], None, True)],
        )
        failing = HiCacheStorageFailureInjector(_Backend(), 0.0, 1.0)
        self.assertEqual(failing.batch_remove_v2(["a", "b"]), 2)
        self.assertEqual(failing.batch_touch_v2(["a", "b", "c"]), 3)
        self.assertEqual(failing._backend.calls, [])


class _MooncakeBinding:
    def __init__(self, *, has_remove=True, missing=(), stuck=()):
        self.missing = set(missing)
        self.stuck = set(stuck)
        self.calls = []
        if has_remove:
            self.batch_remove = self._batch_remove

    def batch_is_exist(self, keys):
        self.calls.append(("batch_is_exist", list(keys)))
        return [0 if k in self.missing else 1 for k in keys]

    def _batch_remove(self, keys, force):
        self.calls.append(("batch_remove", list(keys), force))
        return [-1 if k in self.stuck else 0 for k in keys]


def _component_keys(page_keys, transfer):
    return [f"{p}_{PoolName(transfer.name).value}" for p in page_keys], 1


def _mooncake(binding, *, mla=False, kv_buffer=True, prefix=None):
    store = MooncakeStore.__new__(MooncakeStore)
    store.store = binding
    store.config_prefix = prefix
    store.unified_suffixes = None
    store.is_mla_backend = mla
    store.mla_suffix = "0"
    store.should_split_heads = False
    store.mha_suffix = "3"
    store.mem_pool_host = SimpleNamespace(kv_buffer=object() if kv_buffer else None)
    store.registered_pools = {SWA: object()}
    store._get_hybrid_page_component_keys = _component_keys
    return store


class TestMooncakeRemoveTouch(CustomTestCase):
    def test_touch_checks_existence_of_every_named_object(self):
        binding = _MooncakeBinding(missing={"p1_swa"})
        store = _mooncake(binding)
        self.assertTrue(store.supports_batch_touch())
        misses = store.batch_touch_v2(["p0", "p1"], [PoolTransfer(name=SWA)])
        self.assertEqual(misses, 1)
        self.assertEqual(
            binding.calls,
            [
                (
                    "batch_is_exist",
                    ["p0_3_k", "p0_3_v", "p1_3_k", "p1_3_v", "p0_swa", "p1_swa"],
                )
            ],
        )

    def test_remove_is_not_forced_and_counts_objects_left(self):
        binding = _MooncakeBinding(stuck={"p0_swa"})
        store = _mooncake(binding)
        self.assertTrue(store.supports_batch_remove())
        misses = store.batch_remove_v2(
            ["p0", "p1"], [PoolTransfer(name=SWA)], include_kv=False
        )
        self.assertEqual(misses, 1)
        self.assertEqual(binding.calls, [("batch_remove", ["p0_swa", "p1_swa"], False)])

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
                    store.batch_touch_v2(["p0"], transfers, include_kv=include_kv), 0
                )
                expected_calls = [("batch_is_exist", expected)] if expected else []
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
        maintenance.touch(KV, ["c"])
        self.assertEqual(
            backend.calls,
            [
                ("remove", ["a", "b"], [PoolTransfer(name=SWA)], False),
                ("touch", ["c"], None, True),
            ],
        )
        stats = maintenance.stats
        self.assertEqual(
            (stats["remove_ops"], stats["remove_pages"], stats["remove_misses"]),
            (1, 2, 1),
        )
        self.assertEqual(
            (stats["touch_ops"], stats["touch_pages"], stats["touch_misses"]),
            (1, 1, 1),
        )

    def test_nothing_to_do_without_pages_or_backend(self):
        backend = _Backend()
        _sync_maintenance(backend).remove(SWA, [])
        self.assertEqual(backend.calls, [])
        maintenance = StorageMaintenance(lambda: None, synchronous=True)
        with self.assertNoLogs(storage_maintenance.logger, level=logging.WARNING):
            maintenance.touch(KV, ["a"])
        self.assertFalse(maintenance.supports("touch"))

    def test_an_unsupporting_backend_warns_once(self):
        backend = _Backend(remove=False, touch=False)
        maintenance = _sync_maintenance(backend)
        with self.assertLogs(storage_maintenance.logger, level=logging.WARNING) as logs:
            for _ in range(3):
                maintenance.remove(SWA, ["a"])
                maintenance.touch(KV, ["a"])
        self.assertEqual(len(logs.output), 2)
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
        maintenance.touch(KV, ["a"])
        maintenance.remove(SWA, ["b"])
        deadline = time.monotonic() + 10
        while len(backend.calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual([c[0] for c in backend.calls], ["touch", "remove"])
        self.assertEqual(maintenance._thread.name, "hicache-storage-maintenance")
        self.assertTrue(maintenance._thread.daemon)

    def test_a_full_queue_drops_the_operation(self):
        class Small(StorageMaintenance):
            QUEUE_LIMIT = 1

        maintenance = Small(lambda: _Backend())
        with patch.object(maintenance, "_ensure_thread"):  # nothing drains
            maintenance.touch(KV, ["a"])
            maintenance.touch(KV, ["b"])
        self.assertEqual(maintenance.stats["dropped"], 1)


# ---------------------------------------------------------------- touch on hit


def _touch_cache(tree, *, window_pages_=3, specs=()):
    return SimpleNamespace(
        tree_core=tree,
        window_slots=lambda: ("swa_slot",),
        components={
            "swa_slot": SimpleNamespace(pool_name=SWA, full_window_pages=window_pages_)
        },
        sidecar_pool_specs=list(specs),
    )


class TestStorageTouchOnHit(CustomTestCase):
    def setUp(self):
        self.clock = _Clock()
        patcher = patch.object(storage_maintenance.time, "monotonic", self.clock)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tree = _TreeCore()
        for node_id, parent in ((1, 0), (2, 1), (3, 2)):
            self.tree.add(node_id, parent, _pages(f"n{node_id}"))
        self.backend = _Backend()
        self.specs = [
            SidecarPoolSpec(PoolName.DRAFT, KV),
            SidecarPoolSpec(PoolName.DRAFT_SWA, SWA),
        ]
        self.touch = StorageTouchOnHit(
            _touch_cache(self.tree, specs=self.specs),
            10.0,
            _sync_maintenance(self.backend),
        )

    def _touched(self):
        calls = [(c[2][0].name if c[2] else KV, c[1]) for c in self.backend.calls]
        self.backend.calls.clear()
        return calls

    def test_first_hit_touches_the_path_and_its_window(self):
        self.touch.on_device_hit(3)
        path = _pages("n3") + _pages("n2") + _pages("n1")  # deepest first
        window = ["n2.1", "n3.0", "n3.1"]  # the path's last 3 pages
        self.assertEqual(
            self._touched(),
            [
                (KV, path),
                (PoolName.DRAFT, path),
                (SWA, window),
                (PoolName.DRAFT_SWA, window),
            ],
        )
        self.assertEqual((self.touch.touches, self.touch.pages), (1, 6))

    def test_each_node_is_touched_at_most_once_per_interval(self):
        self.touch.on_device_hit(3)
        self._touched()
        self.clock.now += 5
        self.touch.on_device_hit(3)
        self.touch.on_device_hit(2)
        self.assertEqual(self._touched(), [])
        # A new deepest node: only its pages, plus the window ending there.
        self.tree.add(4, 3, _pages("n4"))
        self.touch.on_device_hit(4)
        self.assertEqual(
            self._touched(),
            [
                (KV, _pages("n4")),
                (PoolName.DRAFT, _pages("n4")),
                (SWA, ["n3.1", "n4.0", "n4.1"]),
                (PoolName.DRAFT_SWA, ["n3.1", "n4.0", "n4.1"]),
            ],
        )

    def test_a_stale_ancestor_under_a_fresh_end_skips_the_window(self):
        self.touch.on_device_hit(1)
        self.clock.now += 5
        self.touch.on_device_hit(2)
        self._touched()
        self.clock.now += 6  # node 1 is 11 s old, node 2 is 6 s old
        self.touch.on_device_hit(2)
        self.assertEqual(
            self._touched(), [(KV, _pages("n1")), (PoolName.DRAFT, _pages("n1"))]
        )

    def test_a_backend_without_touch_does_nothing(self):
        touch = StorageTouchOnHit(
            _touch_cache(self.tree), 10.0, _sync_maintenance(_Backend(touch=False))
        )
        with self.assertLogs(storage_maintenance.logger, level=logging.WARNING):
            touch.on_device_hit(3)
        self.assertEqual(touch.touches, 0)
        self.assertEqual(len(touch._touched_at), 0)

    def test_tracked_nodes_are_bounded(self):
        self.touch.MAX_TRACKED_NODES = 2
        self.touch.on_device_hit(3)
        self.assertEqual(list(self.touch._touched_at), [2, 1])

    def test_only_nodes_touched_within_the_interval_stay_tracked(self):
        self.touch.on_device_hit(1)
        self.clock.now += 5
        self.tree.add(9, 0, _pages("n9"))
        self.touch.on_device_hit(9)
        self.assertEqual(list(self.touch._touched_at), [1, 9])
        self.clock.now += 5  # node 1's stamp has expired
        self.touch.on_device_hit(9)
        self.assertEqual(list(self.touch._touched_at), [9])
        self._touched()
        self.touch.on_device_hit(1)  # forgotten = stale: touched again
        self.assertEqual(self._touched()[0], (KV, _pages("n1")))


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

    def test_a_gone_node_removes_the_window_two_generations_up(self):
        retention = self._retention(3)
        self._ack(retention, 1, 0)
        self._ack(retention, 2, 1)
        self.tree.add(3, 2, _pages("n3"))
        snapshot = _snapshot(self.tree, 3)
        del self.tree.nodes[3]  # evicted before its ack
        retention.on_window_written(
            SWA, snapshot, _pages("n3"), self.WINDOW, self.tree, self.beliefs
        )
        self.assertEqual(self._removed(), [_pages("n1")])
        self.assertEqual(retention.stats["node_gone"], 1)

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
    pipeline = BufferModePipeline.__new__(BufferModePipeline)
    pipeline._cache = SimpleNamespace(
        storage_existence_cache=StorageExistenceCache(),
        page_size=PAGE,
        tree_core=tree,
    )
    pipeline._swa_component = SimpleNamespace(pool_name=SWA, sliding_window_size=PAGE)
    pipeline._further_window_components = ()
    pipeline.ongoing_backup = {}
    pipeline.write_staged_tokens_ = 0
    pipeline._free_staging_now = MagicMock()
    pipeline._finish_inflight = MagicMock()
    if retention is not None:
        pipeline.swa_window_retention = retention
    return pipeline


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
    def _init(self, cache, touch=0.0, windows=0, pipeline=True):
        if pipeline:
            cache.buffer_pipeline = SimpleNamespace(
                removed_window_pages=RemovedWindowPages(), swa_window_retention=None
            )
        with (
            envs.SGLANG_HICACHE_STORAGE_TOUCH_INTERVAL.override(touch),
            envs.SGLANG_HICACHE_STORAGE_SWA_WINDOWS_PER_PATH.override(windows),
        ):
            cache._init_storage_retention()

    def test_variables_install_the_policies(self):
        cache = _hybrid_cache("python")
        self._init(cache, touch=30.0, windows=2)
        self.assertEqual(cache.storage_touch_on_hit.interval_s, 30.0)
        retention = cache.buffer_pipeline.swa_window_retention
        self.assertEqual(retention.windows_per_path, 2)
        self.assertIs(retention.removed, cache.buffer_pipeline.removed_window_pages)

    def test_defaults_install_nothing(self):
        cache = _hybrid_cache("python")
        self._init(cache)
        self.assertIsNone(cache.storage_touch_on_hit)
        self.assertIsNone(cache.buffer_pipeline.swa_window_retention)
        self.assertIsNone(cache._storage_maintenance)

    def test_windows_without_a_window_component_warn(self):
        cache = fixtures.write_back_cache(
            "python", device_tokens=64 * PAGE, host_tokens=64 * PAGE
        )[0]
        with self.assertLogs(swa_storage_retention.logger, level=logging.WARNING):
            self._init(cache, windows=2)
        self.assertIsNone(cache.buffer_pipeline.swa_window_retention)

    def test_maintenance_follows_the_attached_backend(self):
        cache = _hybrid_cache("python")
        cache.cache_controller.storage_backend = None
        maintenance = cache.storage_maintenance
        self.assertIs(cache.storage_maintenance, maintenance)
        self.assertFalse(maintenance.supports("touch"))
        cache.cache_controller.storage_backend = _Backend()
        self.assertTrue(maintenance.supports("touch"))

    def test_a_device_hit_with_a_request_is_touched(self):
        for backend in ("python", "rust"):
            with self.subTest(backend=backend):
                cache = _hybrid_cache(backend)
                seq = list(range(1, 4 * PAGE + 1))
                insert_hybrid_seq(cache, cache.token_to_kv_pool_allocator, seq)
                cache.enable_storage = True
                cache.storage_touch_on_hit = MagicMock()
                key = RadixKey(array("q", seq))
                req = Req("r", "", array("q", seq), SamplingParams())
                result = cache.match_prefix(MatchPrefixParams(key=key, req=req))
                cache.storage_touch_on_hit.on_device_hit.assert_called_once_with(
                    result.last_device_node
                )
                # Scheduler-internal lookups carry no request.
                cache.match_prefix(MatchPrefixParams(key=key))
                self.assertEqual(cache.storage_touch_on_hit.on_device_hit.call_count, 1)
                # A failing touch never breaks matching.
                cache.storage_touch_on_hit.on_device_hit.side_effect = RuntimeError()
                with self.assertLogs(unified_radix_cache.logger, logging.WARNING):
                    cache.match_prefix(MatchPrefixParams(key=key, req=req))

    def test_touch_walks_a_python_tree_core_path(self):
        cache = _hybrid_cache("python")
        tree = cache.tree_core
        seq = list(range(1, 2 * PAGE + 1))
        insert_hybrid_seq(cache, cache.token_to_kv_pool_allocator, seq)
        longer = seq + list(range(100, 100 + 2 * PAGE))
        insert_hybrid_seq(cache, cache.token_to_kv_pool_allocator, longer)
        req = Req("r", "", array("q", longer), SamplingParams())
        params = MatchPrefixParams(key=RadixKey(array("q", longer)), req=req)
        end = cache.match_prefix(params).last_device_node
        (path,) = tree.collect_path_info([end])
        self.assertEqual(len(path), 2)
        # The fixtures build no page hashes (storage is off); give each node its own.
        for info in path:
            tree.node_by_id(info.node_id).hash_value = _pages(f"h{info.node_id}")
        backend = _Backend()
        touch = StorageTouchOnHit(cache, 10.0, _sync_maintenance(backend))
        touch.on_device_hit(end)
        deep, shallow = (_pages(f"h{info.node_id}") for info in reversed(path))
        window = (shallow + deep)[
            -cache.components[cache.window_slots()[0]].full_window_pages :
        ]
        self.assertEqual(
            [(c[2][0].name if c[2] else KV, c[1]) for c in backend.calls],
            [(KV, deep + shallow), (SWA, window)],
        )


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

    def _handle(self, touch=0.0, windows=0, **overrides):
        args = ServerArgs(model_path="dummy", **overrides)
        handle_hicache_ratio_default(args)
        with (
            envs.SGLANG_HICACHE_STORAGE_TOUCH_INTERVAL.override(touch),
            envs.SGLANG_HICACHE_STORAGE_SWA_WINDOWS_PER_PATH.override(windows),
        ):
            handle_hicache(args)

    def test_defaults_are_off(self):
        self.assertEqual(envs.SGLANG_HICACHE_STORAGE_TOUCH_INTERVAL.default, 0.0)
        self.assertEqual(envs.SGLANG_HICACHE_STORAGE_SWA_WINDOWS_PER_PATH.default, 0)
        with (
            envs.SGLANG_HICACHE_STORAGE_TOUCH_INTERVAL.override("30"),
            envs.SGLANG_HICACHE_STORAGE_SWA_WINDOWS_PER_PATH.override("2"),
        ):
            self.assertEqual(envs.SGLANG_HICACHE_STORAGE_TOUCH_INTERVAL.get(), 30.0)
            self.assertEqual(envs.SGLANG_HICACHE_STORAGE_SWA_WINDOWS_PER_PATH.get(), 2)

    def test_validation(self):
        storage = dict(
            enable_hierarchical_cache=True,
            hicache_storage_backend="file",
            hicache_host_memory_mode="buffer_only",
        )
        rejected = [
            (dict(touch=-1.0), "must be >= 0"),
            (dict(windows=-1), "must be >= 0"),
            (dict(touch=30.0), "--enable-hierarchical-cache"),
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
            dict(storage, touch=30.0, windows=2),
            dict(storage, hicache_host_memory_mode="cache", touch=30.0),
        ):
            with self.subTest(overrides=overrides):
                self._handle(**overrides)


if __name__ == "__main__":
    unittest.main()
