"""Unit tests for sglang.srt.mem_cache.storage.npu_memcache.npu_memcache_store.

Covers host-pool registration, warmup probing, and v1 batch I/O. The page
buffers are plain torch tensors and only the external object store is a fake,
since no memcache server is running in CI.
"""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.storage.npu_memcache import npu_memcache_store as mod
from sglang.srt.mem_cache.storage.npu_memcache.npu_memcache_store import (
    NpuMemcacheStore,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=3, suite="extra-a-test-npu")


class _FakeObjectStore:
    """Stand-in for ``memcache_hybrid.DistributedObjectStore``."""

    def __init__(self, *, exist=None, get_codes=None, put_codes=None, register=0):
        self.registered = []
        self.exist = exist or {}
        self.get_codes = get_codes or {}
        self.put_codes = put_codes or {}
        self.register_code = register
        self.get_calls = []
        self.put_calls = []
        self.kv = {}

    def register_buffer(self, ptr, size):
        self.registered.append((ptr, size))
        return self.register_code

    def put(self, key, value):
        self.kv[key] = bytearray(value)
        return 0

    def is_exist(self, key):
        return 1 if key in self.kv else 0

    def get(self, key):
        return self.kv.get(key)

    def batch_is_exist(self, keys):
        return [self.exist.get(key, 0) for key in keys]

    def batch_get_into(self, keys, ptrs, sizes):
        self.get_calls.append(list(keys))
        return [self.get_codes.get(key, -1) for key in keys]

    def batch_put_from(self, keys, ptrs, sizes):
        self.put_calls.append(list(keys))
        return [self.put_codes.get(key, 0) for key in keys]


class _FakeHostPool:
    def __init__(self, *, page_size=2, num_pages=2, layout="page_first"):
        self.layout = layout
        self.page_size = page_size
        self.kv_buffer = torch.zeros(
            num_pages * page_size * 16, dtype=torch.bfloat16, device="cpu"
        )
        self.v_buffer = torch.zeros(8, dtype=torch.bfloat16, device="cpu")
        self.index_k_buffer = torch.zeros(4, dtype=torch.uint8, device="cpu")
        self.index_k_scale_buffer = torch.zeros(4, dtype=torch.float32, device="cpu")
        self.meta_calls = []

    def get_ksize_per_token(self):
        return 32

    def get_page_buffer_meta(self, indices):
        self.meta_calls.append(indices)
        key_count = len(indices) // self.page_size
        return [1000 + i for i in range(2 * key_count)], [16] * (2 * key_count)

    def get_hybrid_pool_buffer(self):
        return [self.v_buffer]


def _host_pool(**kwargs) -> Any:
    """A HostKVCache stand-in carrying CPU page buffers."""
    return _FakeHostPool(**kwargs)


def _new_store(**attrs):
    store = object.__new__(NpuMemcacheStore)
    store.store = None
    store.storage_config = None
    store.is_mla_backend = False
    store.extra_backend_tag = None
    store.enable_storage_metrics = False
    store.split_factor = 0
    store.mha_suffix = "0"
    store.mla_suffix = ""
    store.registered_pools = {}
    store.gb_per_page = None
    store.prefetch_pgs = []
    store.backup_pgs = []
    store.prefetch_bandwidth = []
    store.backup_bandwidth = []
    for key, value in attrs.items():
        setattr(store, key, value)
    return store


class TestRegisterMemPoolHost(CustomTestCase):
    def test_registers_kv_buffer_and_page_bytes(self):
        backend = _FakeObjectStore()
        store = _new_store(store=backend, is_mla_backend=False)
        host_pool = _host_pool()

        store.register_mem_pool_host(host_pool)

        self.assertIs(store.mem_pool_host, host_pool)
        assert store.gb_per_page is not None
        self.assertEqual(
            backend.registered,
            [(host_pool.kv_buffer.data_ptr(), host_pool.kv_buffer.numel() * 2)],
        )
        self.assertAlmostEqual(store.gb_per_page, 32 * 2 / (1 << 30))

    def test_registers_kv_split_buffers(self):
        backend = _FakeObjectStore()
        store = _new_store(store=backend, is_mla_backend=True, mla_suffix="0")
        host_pool = _host_pool(layout="page_first_kv_split")

        store.register_mem_pool_host(host_pool)

        pointers = [ptr for ptr, _ in backend.registered]
        self.assertEqual(
            pointers,
            [
                host_pool.kv_buffer.data_ptr(),
                host_pool.v_buffer.data_ptr(),
                host_pool.index_k_buffer.data_ptr(),
                host_pool.index_k_scale_buffer.data_ptr(),
            ],
        )

    def test_unsupported_layout_raises(self):
        store = _new_store(store=_FakeObjectStore(), is_mla_backend=False)
        with self.assertRaisesRegex(AssertionError, "only support"):
            store.register_mem_pool_host(_host_pool(layout="page_last"))

    def test_register_buffer_error_propagates(self):
        store = _new_store(store=_FakeObjectStore(register=3), is_mla_backend=False)
        with self.assertRaisesRegex(RuntimeError, "error code: 3"):
            store.register_mem_pool_host(_host_pool())

    def test_warmup_probe_runs_only_when_enabled(self):
        backend_enabled = _FakeObjectStore()
        store_enabled = _new_store(store=backend_enabled, is_mla_backend=False)
        with patch.object(
            mod.envs,
            "SGLANG_NPU_MEMCACHE_ENABLE_WARMUP",
            SimpleNamespace(get=lambda: True),
        ):
            store_enabled.register_mem_pool_host(_host_pool())

        self.assertEqual(len(backend_enabled.kv), 1)
        warmup_key, warmup_payload = next(iter(backend_enabled.kv.items()))
        self.assertTrue(warmup_key.startswith("sglang_npu_memcache_store_warmup_key"))
        self.assertEqual(len(warmup_payload), 4 * 1024)

        backend_disabled = _FakeObjectStore()
        store_disabled = _new_store(store=backend_disabled, is_mla_backend=False)
        with patch.object(
            mod.envs,
            "SGLANG_NPU_MEMCACHE_ENABLE_WARMUP",
            SimpleNamespace(get=lambda: False),
        ):
            store_disabled.register_mem_pool_host(_host_pool())

        self.assertEqual(backend_disabled.kv, {})


class TestRegisterMemHostPoolV2(CustomTestCase):
    def test_kv_pool_is_skipped(self):
        backend = _FakeObjectStore()
        store = _new_store(store=backend)

        store.register_mem_host_pool_v2(_host_pool(), mod.PoolName.KV)

        self.assertEqual(backend.registered, [])
        self.assertNotIn(mod.PoolName.KV, store.registered_pools)

    def test_hybrid_pool_registers_exposed_buffers(self):
        backend = _FakeObjectStore()
        store = _new_store(store=backend)
        host_pool = _host_pool()

        name = mod.PoolName.MAMBA
        store.register_mem_host_pool_v2(host_pool, name)

        self.assertIs(store.registered_pools[name], host_pool)
        self.assertEqual(
            backend.registered,
            [(host_pool.v_buffer.data_ptr(), host_pool.v_buffer.numel() * 2)],
        )


class TestBatchGetV1(CustomTestCase):
    def test_reads_pages_into_host_buffer(self):
        backend = _FakeObjectStore(get_codes={"k0_0_k": 0, "k0_0_v": 0})
        store = _new_store(
            store=backend,
            enable_storage_metrics=True,
            gb_per_page=0.5,
            mem_pool_host=_host_pool(),
        )

        result = store.batch_get_v1(["k0"], torch.tensor([0, 1]))

        self.assertEqual(result, [True])
        self.assertEqual(backend.get_calls, [["k0_0_k", "k0_0_v"]])
        self.assertEqual(backend.put_calls, [])
        self.assertEqual(len(store.prefetch_pgs), 1)
        self.assertEqual(len(store.prefetch_bandwidth), 1)

    def test_missing_component_fails_page(self):
        backend = _FakeObjectStore(get_codes={"tag_k0_0_k": -7, "tag_k0_0_v": 0})
        store = _new_store(
            store=backend, mem_pool_host=_host_pool(), extra_backend_tag="tag"
        )

        result = store.batch_get_v1(["k0"], torch.tensor([0, 1]))

        self.assertEqual(result, [False])


class TestBatchSetV1(CustomTestCase):
    def test_puts_only_missing_pages(self):
        backend = _FakeObjectStore(
            exist={"k0_0_k": 1, "k0_0_v": 1, "k1_0_k": 0, "k1_0_v": 0}
        )
        store = _new_store(store=backend, mem_pool_host=_host_pool())

        result = store.batch_set_v1(["k0", "k1"], torch.tensor([0, 1, 2, 3]))

        self.assertEqual(result, [True, True])
        self.assertEqual(backend.put_calls, [["k1_0_k", "k1_0_v"]])

    def test_all_pages_exist_skips_put(self):
        backend = _FakeObjectStore(exist={"k0_0_k": 1, "k0_0_v": 1})
        store = _new_store(store=backend, mem_pool_host=_host_pool())

        result = store.batch_set_v1(["k0"], torch.tensor([0, 1]))

        self.assertEqual(result, [True])
        self.assertEqual(backend.put_calls, [])


if __name__ == "__main__":
    unittest.main()
