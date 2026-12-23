"""Mooncake eviction write-back offload unit tests."""

import threading
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.storage.mooncake_store import (
    mooncake_direct_linker as mooncake_linker_mod,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.storage.supernode import linker as supernode_linker_mod
from sglang.srt.mem_cache.storage.supernode.linker import SupernodeLinker
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class FakePoolGroup:
    def __init__(self, expanded):
        self.expanded = list(expanded)
        self.calls = []
        self.entry_map = {
            PoolName.KV: SimpleNamespace(
                placement=None, tp_replicated=False, dcp_sharded=False
            )
        }
        self.num_layers = 1
        self.rank_replicated = False

    def resolve_transfers(self, transfers, allow_partial=False):
        self.calls.append((list(transfers), allow_partial))
        return list(self.expanded)


class FakeStorage:
    def __init__(self, results=None, error=None):
        self.results = results if results is not None else {PoolName.KV: [True]}
        self.error = error
        self.calls = []

    def batch_set_v2(self, expanded, extra_info):
        self.calls.append((list(expanded), extra_info))
        if self.error is not None:
            raise self.error
        return self.results

    def close(self):
        pass


class FakeReady:
    def __init__(self):
        self.synchronize_calls = 0

    def synchronize(self):
        self.synchronize_calls += 1


def kv_transfer(keys=("k0",)):
    return PoolTransfer(name=PoolName.KV, keys=list(keys))


def make_linker(testcase, expanded=None, results=None, error=None):
    pool_group = FakePoolGroup([kv_transfer()] if expanded is None else expanded)
    storage = FakeStorage(results=results, error=error)
    params = SimpleNamespace(
        page_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        attn_tp_cache_group=None,
        tp_cache_group=None,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: None),
    )
    with (
        patch.object(
            mooncake_linker_mod,
            "resolve_hybrid_device_pool_group",
            return_value=pool_group,
        ),
        patch.object(
            mooncake_linker_mod,
            "device_module",
            SimpleNamespace(current_device=lambda: None),
        ),
        patch.object(
            mooncake_linker_mod,
            "get_parallel",
            return_value=SimpleNamespace(tp_size=1, attn_dcp_size=1, attn_dcp_rank=0),
        ),
        patch.object(
            mooncake_linker_mod,
            "get_model",
            return_value=SimpleNamespace(model_path="test-model"),
        ),
        patch.object(MooncakeDirectLinker, "register_buffers", return_value=None),
    ):
        linker = MooncakeDirectLinker(
            SimpleNamespace(enable_linker_mla_dedup=False),
            params,
            components=set(),
            storage=storage,
        )
    testcase.addCleanup(linker.close)
    linker.ready = FakeReady()
    linker.record_transfer_ready = lambda: linker.ready
    linker.freeze_gc_once = lambda: None
    return linker


class TestMooncakeSyncEvictionOffload(CustomTestCase):
    def test_empty_resolution_fails_without_a_storage_write(self):
        linker = make_linker(self, expanded=[])

        self.assertFalse(linker.offload_sync([kv_transfer()]))

        self.assertEqual(linker.storage.calls, [])
        self.assertEqual(linker.ready.synchronize_calls, 0)

    def test_wait_ready_synchronizes_before_batch_write(self):
        linker = make_linker(self)

        self.assertTrue(linker.offload_sync([kv_transfer()], wait_ready=True))

        self.assertEqual(linker.ready.synchronize_calls, 1)
        self.assertEqual(len(linker.storage.calls), 1)
        self.assertEqual(linker.stats["evict_offload"], 1)

    def test_wait_ready_false_skips_synchronization(self):
        linker = make_linker(self)

        self.assertTrue(linker.offload_sync([kv_transfer()], wait_ready=False))

        self.assertEqual(linker.ready.synchronize_calls, 0)
        self.assertEqual(len(linker.storage.calls), 1)

    def test_partial_write_failure_returns_false(self):
        linker = make_linker(self, results={PoolName.KV: [True, False]})

        self.assertFalse(linker.offload_sync([kv_transfer()]))

    def test_write_exception_returns_false(self):
        linker = make_linker(self, error=RuntimeError("write failed"))

        with self.assertLogs(level="WARNING"):
            self.assertFalse(linker.offload_sync([kv_transfer()]))

    def test_resolve_exception_returns_false(self):
        linker = make_linker(self)
        linker.pool_group.resolve_transfers = lambda *args, **kwargs: (
            _ for _ in ()
        ).throw(RuntimeError("resolve failed"))

        with self.assertLogs(level="WARNING"):
            self.assertFalse(linker.offload_sync([kv_transfer()]))


class TestMooncakeAsyncEvictionOffload(CustomTestCase):
    def test_supports_async_evict_offload(self):
        linker = make_linker(self)

        self.assertTrue(linker.supports_async_evict_offload)

    def test_empty_resolution_returns_false_future(self):
        linker = make_linker(self, expanded=[])

        future = linker.offload_async_evict([kv_transfer()])

        self.assertIsInstance(future, Future)
        self.assertFalse(future.result(timeout=5))
        self.assertEqual(linker.storage.calls, [])

    def test_non_owner_rank_returns_true_future_without_a_storage_write(self):
        linker = make_linker(self)
        linker.offload_pools = set()

        future = linker.offload_async_evict([kv_transfer()])

        self.assertIsInstance(future, Future)
        self.assertTrue(future.result(timeout=5))
        self.assertEqual(linker.storage.calls, [])

    def test_cuda_indices_record_ready_even_when_wait_ready_false(self):
        for field in ("host_indices", "device_indices"):
            with self.subTest(field=field):
                transfer = kv_transfer()
                setattr(transfer, field, SimpleNamespace(is_cuda=True))
                linker = make_linker(self, expanded=[transfer])

                future = linker.offload_async_evict([kv_transfer()], wait_ready=False)

                self.assertTrue(future.result(timeout=5))
                self.assertEqual(linker.ready.synchronize_calls, 1)
                self.assertEqual(len(linker.storage.calls), 1)

    def test_returns_future_and_synchronizes_when_wait_ready(self):
        linker = make_linker(self)

        future = linker.offload_async_evict([kv_transfer()], wait_ready=True)

        self.assertIsInstance(future, Future)
        self.assertTrue(future.result(timeout=5))
        self.assertEqual(linker.ready.synchronize_calls, 1)
        self.assertEqual(len(linker.storage.calls), 1)

    def test_wait_ready_false_skips_synchronization(self):
        linker = make_linker(self)

        future = linker.offload_async_evict([kv_transfer()], wait_ready=False)

        self.assertTrue(future.result(timeout=5))
        self.assertEqual(linker.ready.synchronize_calls, 0)

    def test_reset_drains_inflight_eviction_write_back(self):
        linker = make_linker(self)
        started = threading.Event()
        release = threading.Event()

        def blocking_write(expanded, extra_info):
            started.set()
            if not release.wait(5):
                raise RuntimeError("test write was not released")
            return {PoolName.KV: [True]}

        linker.storage.batch_set_v2 = blocking_write

        future = linker.offload_async_evict([kv_transfer()], wait_ready=False)
        self.assertTrue(started.wait(5))
        resetting = threading.Thread(target=linker.reset)
        resetting.start()
        resetting.join(0.05)
        self.assertTrue(resetting.is_alive())

        release.set()
        resetting.join(5)
        self.assertFalse(resetting.is_alive())
        self.assertTrue(future.result(timeout=5))
        self.assertEqual(linker.stats["evict_offload"], 1)

    def test_partial_write_failure_returns_false_future(self):
        linker = make_linker(self, results={PoolName.KV: [False]})

        future = linker.offload_async_evict([kv_transfer()])

        self.assertFalse(future.result(timeout=5))

    def test_write_exception_returns_false_future(self):
        linker = make_linker(self, error=RuntimeError("write failed"))

        future = linker.offload_async_evict([kv_transfer()])

        self.assertFalse(future.result(timeout=5))


class TestSupernodeMooncakeEvictionOffloadDelegation(CustomTestCase):
    def test_supernode_delegates_eviction_offload_to_mooncake(self):
        mooncake = make_linker(self)
        with (
            patch.object(supernode_linker_mod, "create_peer_tier", return_value=None),
            patch.object(
                supernode_linker_mod,
                "_create_fallback_linkers",
                return_value=((mooncake,), mooncake),
            ),
        ):
            linker = SupernodeLinker(
                SimpleNamespace(),
                SimpleNamespace(page_size=1),
                set(),
                {},
            )
        self.addCleanup(linker.lookup_workers.shutdown)
        transfers = [kv_transfer()]

        self.assertTrue(linker.supports_async_evict_offload)
        self.assertTrue(linker.offload_sync(transfers, wait_ready=False))
        future = linker.offload_async_evict(transfers, wait_ready=False)

        self.assertIsInstance(future, Future)
        self.assertTrue(future.result(timeout=5))
        self.assertEqual(len(mooncake.storage.calls), 2)
        self.assertEqual(mooncake.ready.synchronize_calls, 0)


if __name__ == "__main__":
    unittest.main()
