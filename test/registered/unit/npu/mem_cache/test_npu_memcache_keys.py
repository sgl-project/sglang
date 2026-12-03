"""Unit tests for key layout and buffer metadata in sglang.srt.mem_cache.storage.npu_memcache.npu_memcache_store."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.storage.npu_memcache import npu_memcache_store as mod
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=4, suite="extra-a-test-npu")


def _store(**overrides):
    store = object.__new__(mod.NpuMemcacheStore)
    attrs = dict(
        extra_backend_tag=None,
        is_mla_backend=False,
        mem_pool_host=None,
        mha_suffix="0",
        mla_suffix="",
        split_factor=1,
        storage_config=None,
        registered_pools={},
    )
    attrs.update(overrides)
    for key, value in attrs.items():
        setattr(store, key, value)
    return store


class TestTagKeys(CustomTestCase):
    def test_no_tag_returns_keys_unchanged(self):
        keys = ["a", "b"]
        self.assertIs(_store()._tag_keys(keys), keys)

    def test_tag_prefixes_each_key(self):
        self.assertEqual(
            _store(extra_backend_tag="node1")._tag_keys(["a", "b"]),
            ["node1_a", "node1_b"],
        )


class TestMlaPredicates(CustomTestCase):
    def test_uses_kv_split(self):
        self.assertFalse(_store()._mla_uses_kv_split())
        self.assertFalse(
            _store(
                is_mla_backend=True, mem_pool_host=SimpleNamespace(layout="x")
            )._mla_uses_kv_split()
        )
        self.assertTrue(
            _store(
                is_mla_backend=True,
                mem_pool_host=SimpleNamespace(layout="page_first_kv_split"),
            )._mla_uses_kv_split()
        )

    def test_index_buffers(self):
        pool = SimpleNamespace(
            index_k_buffer=torch.zeros(1), index_k_scale_buffer=torch.zeros(1)
        )
        store = _store(mem_pool_host=pool)
        self.assertTrue(store._mla_has_index_k())
        self.assertTrue(store._mla_has_index_scale())
        self.assertFalse(_store()._mla_has_index_k())
        self.assertFalse(_store()._mla_has_index_scale())

    def test_fp8_packed_kv(self):
        self.assertTrue(
            _store(
                mem_pool_host=SimpleNamespace(dsa_kv_cache_store_fp8=True)
            )._mla_fp8_packed_kv()
        )
        self.assertFalse(_store()._mla_fp8_packed_kv())

    def test_key_multiplier(self):
        self.assertEqual(_store()._mla_key_multiplier(), 1)
        split = SimpleNamespace(layout="page_first_kv_split")
        self.assertEqual(
            _store(is_mla_backend=True, mem_pool_host=split)._mla_key_multiplier(),
            2,
        )
        fp8 = SimpleNamespace(layout="page_first_kv_split", dsa_kv_cache_store_fp8=True)
        self.assertEqual(
            _store(is_mla_backend=True, mem_pool_host=fp8)._mla_key_multiplier(), 1
        )
        indexed = SimpleNamespace(
            layout="page_first_kv_split",
            index_k_buffer=torch.zeros(1),
            index_k_scale_buffer=torch.zeros(1),
        )
        self.assertEqual(
            _store(is_mla_backend=True, mem_pool_host=indexed)._mla_key_multiplier(),
            4,
        )


class TestHybridComponentKeys(CustomTestCase):
    def _keys(self, store, name, transfer=None):
        transfer = transfer or PoolTransfer(name=name)
        return store._get_hybrid_page_component_keys(["p0"], transfer)

    def test_indexer_uses_mla_suffix(self):
        store = _store(mla_suffix="1_0")
        keys, multiplier = self._keys(store, PoolName.INDEXER)
        self.assertEqual(keys, ["p0_1_0_indexer"])
        self.assertEqual(multiplier, 1)

    def test_draft_has_k_and_v(self):
        keys, multiplier = self._keys(_store(), PoolName.DRAFT)
        self.assertEqual(keys, ["p0_0_k", "p0_0_v"])
        self.assertEqual(multiplier, 2)

    def test_mamba_temporal_and_conv(self):
        pool = SimpleNamespace(conv_buffer=[1, 2], temporal_state_elem_size=1)
        store = _store(registered_pools={PoolName.MAMBA: pool})
        keys, multiplier = self._keys(store, PoolName.MAMBA)
        self.assertEqual(keys, ["p0_0_temporal", "p0_0_conv_0", "p0_0_conv_1"])
        self.assertEqual(multiplier, 3)

    def test_mamba_drops_temporal_when_absent(self):
        pool = SimpleNamespace(conv_buffer=[1], temporal_state_elem_size=0)
        store = _store(registered_pools={PoolName.MAMBA: pool})
        keys, multiplier = self._keys(store, PoolName.MAMBA)
        self.assertEqual(keys, ["p0_0_conv_0"])
        self.assertEqual(multiplier, 1)

    def test_mamba_without_components_raises(self):
        pool = SimpleNamespace(conv_buffer=[], temporal_state_elem_size=0)
        store = _store(registered_pools={PoolName.MAMBA: pool})
        with self.assertRaisesRegex(ValueError, "No storage component keys"):
            self._keys(store, PoolName.MAMBA)

    def test_unsupported_pool_raises(self):
        with self.assertRaisesRegex(ValueError, "Unsupported hybrid pool"):
            self._keys(_store(), PoolName.KV)


class TestBufferMeta(CustomTestCase):
    def _pool(self, n_ptrs=4):
        pool = MagicMock()
        pool.get_page_buffer_meta.return_value = (
            list(range(n_ptrs)),
            [10] * n_ptrs,
        )
        pool.get_split_heads_page_buffer_meta.return_value = (
            list(range(n_ptrs)),
            [10] * n_ptrs,
        )
        return pool

    def test_mha_keys(self):
        store = _store(mem_pool_host=self._pool(n_ptrs=4))
        keys, ptrs, sizes = store._get_mha_buffer_meta(["a", "b"], [0, 1])
        self.assertEqual(keys, ["a_0_k", "a_0_v", "b_0_k", "b_0_v"])
        self.assertEqual(len(ptrs), 4)
        self.assertEqual(len(sizes), 4)

    def test_mha_split_heads_keys(self):
        store = _store(mem_pool_host=self._pool(n_ptrs=4), mha_suffix=["2", "3"])
        keys, _, _ = store._get_mha_split_heads_buffer_meta(["a"], [0])
        self.assertEqual(
            keys,
            ["a_2_k", "a_2_v", "a_3_k", "a_3_v"],
        )

    def test_mla_keys_with_index_buffers(self):
        pool = self._pool(n_ptrs=8)
        pool.layout = "page_first_kv_split"
        pool.index_k_buffer = torch.zeros(1)
        pool.index_k_scale_buffer = torch.zeros(1)
        pool.dsa_kv_cache_store_fp8 = False
        store = _store(is_mla_backend=True, mem_pool_host=pool, mla_suffix="1_0")
        keys, _, _ = store._get_mla_buffer_meta(["a", "b"], [0, 1])
        self.assertEqual(
            keys,
            [
                "a_1_0_k",
                "a_1_0_v",
                "a_1_0_index_k",
                "a_1_0_scale",
                "b_1_0_k",
                "b_1_0_v",
                "b_1_0_index_k",
                "b_1_0_scale",
            ],
        )

    def test_mla_fp8_packed_skips_v(self):
        pool = self._pool(n_ptrs=2)
        pool.layout = "page_first_kv_split"
        pool.index_k_buffer = None
        pool.index_k_scale_buffer = None
        pool.dsa_kv_cache_store_fp8 = True
        store = _store(is_mla_backend=True, mem_pool_host=pool)
        keys, _, _ = store._get_mla_buffer_meta(["a", "b"], [0, 1])
        self.assertEqual(keys, ["a__k", "b__k"])

    def test_mla_non_split_has_only_k(self):
        store = _store(
            is_mla_backend=True,
            mem_pool_host=self._pool(n_ptrs=2),
        )
        keys, _, _ = store._get_mla_buffer_meta(["a", "b"], [0, 1])
        self.assertEqual(keys, ["a__k", "b__k"])

    def test_meta_length_mismatch_asserts(self):
        store = _store(mem_pool_host=self._pool(n_ptrs=2))
        with self.assertRaises(AssertionError):
            store._get_mha_buffer_meta(["a", "b"], [0, 1])


class TestPreprocess(CustomTestCase):
    @staticmethod
    def _pool_host(n_ptrs):
        pool = MagicMock()
        pool.page_size = 4
        pool.get_page_buffer_meta.return_value = (list(range(n_ptrs)), [10] * n_ptrs)
        pool.get_split_heads_page_buffer_meta.return_value = (
            list(range(n_ptrs)),
            [10] * n_ptrs,
        )
        return pool

    def test_mla_dispatch(self):
        store = _store(is_mla_backend=True, mem_pool_host=self._pool_host(1))
        keys, ptrs, sizes = store._batch_preprocess(["a"], list(range(4)))
        self.assertEqual(keys, ["a__k"])
        self.assertEqual(ptrs, [0])
        self.assertEqual(sizes, [10])

    def test_split_heads_dispatch(self):
        store = _store(
            mem_pool_host=self._pool_host(4),
            mha_suffix=["2", "3"],
            split_factor=2,
            storage_config=SimpleNamespace(should_split_heads=True),
        )
        keys, ptrs, sizes = store._batch_preprocess(["a"], list(range(4)))
        self.assertEqual(keys, ["a_2_k", "a_2_v", "a_3_k", "a_3_v"])
        self.assertEqual(len(ptrs), 4)
        self.assertEqual(sizes, [10, 10, 10, 10])

    def test_plain_mha_dispatch(self):
        store = _store(mem_pool_host=self._pool_host(2))
        keys, ptrs, sizes = store._batch_preprocess(["a"], list(range(4)))
        self.assertEqual(keys, ["a_0_k", "a_0_v"])
        self.assertEqual(ptrs, [0, 1])
        self.assertEqual(sizes, [10, 10])

    def test_invalid_inputs_assert(self):
        store = _store(mem_pool_host=SimpleNamespace(page_size=4))
        for case, keys, indices in (("empty", [], []), ("mismatch", ["a"], [0, 1])):
            with self.subTest(case=case), self.assertRaises(AssertionError):
                store._batch_preprocess(keys, indices)


class TestKeyMultiplierAndPostprocess(CustomTestCase):
    def test_key_multiplier_paths(self):
        mla_store = _store(
            is_mla_backend=True,
            mem_pool_host=SimpleNamespace(
                layout="page_first_kv_split",
                index_k_buffer=torch.zeros(1),
                index_k_scale_buffer=None,
                dsa_kv_cache_store_fp8=False,
            ),
        )
        self.assertEqual(mla_store._get_key_multiplier(), 3)
        self.assertEqual(
            _store(
                storage_config=SimpleNamespace(should_split_heads=True),
                split_factor=2,
            )._get_key_multiplier(),
            4,
        )
        self.assertEqual(_store()._get_key_multiplier(), 2)

    def test_postprocess_read_groups(self):
        store = _store()
        self.assertEqual(store._batch_postprocess([10, 20, 30, -1]), [True, False])

    def test_postprocess_set_groups(self):
        store = _store()
        self.assertEqual(
            store._batch_postprocess([0, 0, 0, -1], is_set_operate=True),
            [True, False],
        )

    def test_postprocess_uses_custom_multiplier(self):
        store = _store()
        self.assertEqual(
            store._batch_postprocess([1, 2, 3, 4], key_multiplier=4), [True]
        )


if __name__ == "__main__":
    unittest.main()
