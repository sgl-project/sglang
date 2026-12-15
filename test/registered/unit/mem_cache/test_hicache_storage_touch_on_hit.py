"""Unit tests for SGLANG_HICACHE_STORAGE_TOUCH_INTERVAL (StorageTouchOnHit), its
StorageMaintenance worker, the batch_touch_v2 storage interface with its
Mooncake implementation, and its startup validation.
"""

import logging
import time
import types
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.arg_groups.hicache_hook import (
    handle_hicache,
    handle_hicache_ratio_default,
)
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.mem_cache import storage_maintenance, unified_radix_cache
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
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
    """A storage backend recording batch_touch_v2 calls."""

    def __init__(self, *, touch=True, misses=0, error=None):
        self._touch = touch
        self._misses = misses
        self._error = error
        self.calls = []

    def supports_batch_touch(self):
        return self._touch

    def _call(self, op, keys, pool_transfers, include_kv):
        if self._error is not None:
            raise self._error
        self.calls.append((op, list(keys), pool_transfers, include_kv))
        return self._misses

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


def _pages(name, n=2):
    return [f"{name}.{i}" for i in range(n)]


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


# ---------------------------------------------------------------- storage interface


class TestStorageInterface(CustomTestCase):
    def test_a_backend_does_not_touch_by_default(self):
        class Bare(HiCacheStorage):
            pass

        Bare.__abstractmethods__ = frozenset()
        backend = Bare()
        self.assertFalse(backend.supports_batch_touch())
        with self.assertRaises(NotImplementedError):
            backend.batch_touch_v2(["p"])

    def test_failure_injector_forwards_and_fails_every_key(self):
        backend = _Backend(misses=1)
        wrapped = HiCacheStorageFailureInjector(backend, 0.0, 0.0)
        transfers = [PoolTransfer(name=SWA)]
        self.assertTrue(wrapped.supports_batch_touch())
        self.assertEqual(wrapped.batch_touch_v2(["a"], transfers, include_kv=False), 1)
        self.assertEqual(wrapped.batch_touch_v2(["b"]), 1)
        self.assertEqual(
            backend.calls,
            [("touch", ["a"], transfers, False), ("touch", ["b"], None, True)],
        )
        failing = HiCacheStorageFailureInjector(_Backend(), 0.0, 1.0)
        self.assertEqual(failing.batch_touch_v2(["a", "b", "c"]), 3)
        self.assertEqual(failing._backend.calls, [])


class _MooncakeBinding:
    """A MooncakeDistributedStore whose setup and warmup succeed; it records
    batch_is_exist calls."""

    def __init__(self, *, missing=()):
        self.missing = set(missing)
        self.calls = []
        self.objects = {}

    def setup(self, *args, **kwargs):
        return 0

    def register_buffer(self, ptr, size):
        return 0

    def put(self, key, value, *args):
        self.objects[key] = value
        return 0

    def is_exist(self, key):
        return 1 if key in self.objects else 0

    def get(self, key):
        return self.objects.get(key)

    def batch_is_exist(self, keys):
        self.calls.append(("batch_is_exist", list(keys)))
        return [0 if k in self.missing else 1 for k in keys]


def _component_keys(page_keys, transfer):
    return [f"{p}_{PoolName(transfer.name).value}" for p in page_keys], 1


def _mooncake(binding, *, mla=False, kv_buffer=True, prefix=None):
    """A MooncakeStore built by its constructor over ``binding`` as TP rank 3:
    MHA keys end in ``_3``; MLA keys, on PP stage 0 of 2, in ``_0``."""
    mooncake = types.ModuleType("mooncake")
    mooncake_store = types.ModuleType("mooncake.store")
    mooncake_store.MooncakeDistributedStore = lambda: binding
    extra_config = {
        "master_server_address": "127.0.0.1:50051",
        "check_server": False,
        "global_segment_size": 0,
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
    with patch.dict(
        "sys.modules", {"mooncake": mooncake, "mooncake.store": mooncake_store}
    ):
        store = MooncakeStore(config)
    store.register_mem_pool_host(
        SimpleNamespace(kv_buffer=torch.zeros(1) if kv_buffer else None)
    )
    store.register_mem_host_pool_v2(SimpleNamespace(), SWA)
    store._get_hybrid_page_component_keys = _component_keys
    return store


class TestMooncakeTouch(CustomTestCase):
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


# ---------------------------------------------------------------- maintenance worker


class TestStorageMaintenance(CustomTestCase):
    def test_kv_and_window_pools_name_their_objects(self):
        backend = _Backend(misses=1)
        maintenance = _sync_maintenance(backend)
        maintenance.touch(SWA, ["a", "b"])
        maintenance.touch(KV, ["c"])
        self.assertEqual(
            backend.calls,
            [
                ("touch", ["a", "b"], [PoolTransfer(name=SWA)], False),
                ("touch", ["c"], None, True),
            ],
        )
        stats = maintenance.stats
        self.assertEqual(
            (stats["touch_ops"], stats["touch_pages"], stats["touch_misses"]),
            (2, 3, 2),
        )
        self.assertEqual(
            maintenance.pool_stats,
            {("touch", "swa"): [1, 2, 1], ("touch", "kv"): [1, 1, 1]},
        )

    def test_a_pool_given_by_its_plain_name_is_counted_and_logged(self):
        maintenance = _sync_maintenance(_Backend())
        maintenance.touch("swa", ["a"])
        maintenance.LOG_INTERVAL_S = 0.0
        with self.assertLogs(storage_maintenance.logger, level=logging.INFO) as logs:
            maintenance._maybe_log()
        self.assertIn("touch:swa=1/1/0", logs.output[-1])

    def test_nothing_to_do_without_pages_or_backend(self):
        backend = _Backend()
        _sync_maintenance(backend).touch(SWA, [])
        self.assertEqual(backend.calls, [])
        maintenance = StorageMaintenance(lambda: None, synchronous=True)
        with self.assertNoLogs(storage_maintenance.logger, level=logging.WARNING):
            maintenance.touch(KV, ["a"])
        self.assertFalse(maintenance.supports_touch())

    def test_an_unsupporting_backend_warns_once(self):
        backend = _Backend(touch=False)
        maintenance = _sync_maintenance(backend)
        with self.assertLogs(storage_maintenance.logger, level=logging.WARNING) as logs:
            for _ in range(3):
                maintenance.touch(KV, ["a"])
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(backend.calls, [])

    def test_a_backend_error_is_counted_not_raised(self):
        maintenance = _sync_maintenance(_Backend(error=RuntimeError("down")))
        with self.assertLogs(storage_maintenance.logger, level=logging.WARNING):
            maintenance.touch(SWA, ["a"])
        self.assertEqual(maintenance.stats["errors"], 1)
        self.assertEqual(maintenance.stats["touch_ops"], 0)

    def test_background_thread_runs_queued_operations(self):
        backend = _Backend()
        maintenance = StorageMaintenance(lambda: backend)
        maintenance.touch(KV, ["a"])
        maintenance.touch(SWA, ["b"])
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
            maintenance.touch(SWA, ["a"])
            stale = maintenance._queue.get_nowait()
            self.assertTrue(maintenance.pause())
            maintenance.touch(SWA, ["b"])
            self.assertTrue(maintenance._queue.empty())
            # One the worker took off the queue just before the pause.
            maintenance._queue.put_nowait(stale)
            maintenance.resume()
            maintenance.touch(SWA, ["c"])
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
    def _init(self, cache, touch=0.0):
        with envs.SGLANG_HICACHE_STORAGE_TOUCH_INTERVAL.override(touch):
            cache._init_storage_retention()

    def test_variable_installs_the_policy(self):
        cache = _hybrid_cache("python")
        self._init(cache, touch=30.0)
        self.assertEqual(cache.storage_touch_on_hit.interval_s, 30.0)

    def test_default_installs_nothing(self):
        cache = _hybrid_cache("python")
        self._init(cache)
        self.assertIsNone(cache.storage_touch_on_hit)
        self.assertIsNone(cache._storage_maintenance)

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
            maintenance.touch(SWA, ["a"])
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
        self.assertFalse(maintenance.supports_touch())
        cache.cache_controller.storage_backend = _Backend()
        self.assertTrue(maintenance.supports_touch())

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

    def _handle(self, touch=0.0, **overrides):
        args = ServerArgs(model_path="dummy", **overrides)
        handle_hicache_ratio_default(args)
        with envs.SGLANG_HICACHE_STORAGE_TOUCH_INTERVAL.override(touch):
            handle_hicache(args)

    def test_default_is_off(self):
        self.assertEqual(envs.SGLANG_HICACHE_STORAGE_TOUCH_INTERVAL.default, 0.0)
        with envs.SGLANG_HICACHE_STORAGE_TOUCH_INTERVAL.override("30"):
            self.assertEqual(envs.SGLANG_HICACHE_STORAGE_TOUCH_INTERVAL.get(), 30.0)

    def test_validation(self):
        storage = dict(enable_hierarchical_cache=True, hicache_storage_backend="file")
        rejected = [
            (dict(touch=-1.0), "must be >= 0"),
            (dict(touch=30.0), "--enable-hierarchical-cache"),
            (
                dict(touch=30.0, enable_hierarchical_cache=True),
                "--hicache-storage-backend",
            ),
        ]
        for overrides, message in rejected:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, message):
                    self._handle(**overrides)
        for overrides in (
            {},
            dict(storage, touch=30.0, hicache_host_memory_mode="buffer_only"),
            dict(storage, touch=30.0, hicache_host_memory_mode="cache"),
        ):
            with self.subTest(overrides=overrides):
                self._handle(**overrides)


if __name__ == "__main__":
    unittest.main()
