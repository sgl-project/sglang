"""Unit tests for sglang.srt.mem_cache.storage.npu_memcache.npu_memcache_store."""

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.storage.npu_memcache import npu_memcache_store as mod
from sglang.srt.mem_cache.storage.npu_memcache.npu_memcache_store import (
    NpuMemcacheStore,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=12, suite="extra-a-test-npu")


def _dp_store(**overrides) -> Any:
    store = object.__new__(mod.NpuMemcacheStore)
    attrs = dict(
        store=MagicMock(),
        is_mla_backend=False,
        mha_suffix="0",
        mla_suffix="",
        split_factor=1,
        storage_config=None,
        extra_backend_tag=None,
        enable_storage_metrics=False,
        prefetch_pgs=[],
        backup_pgs=[],
        prefetch_bandwidth=[],
        backup_bandwidth=[],
        gb_per_page=1.0,
        registered_pools={},
        mem_pool_host=SimpleNamespace(page_size=4),
    )
    attrs.update(overrides)
    for key, value in attrs.items():
        setattr(store, key, value)
    return store


class TestZeroCopyWrappers(CustomTestCase):
    def test_get_maps_codes_to_signed_sizes(self):
        store = _dp_store()
        store.store.batch_get_into.return_value = [0, -3, 5]
        out = store._get_batch_zero_copy_impl(["a", "b", "c"], [1, 2, 3], [10, 20, 30])
        self.assertEqual(out, [10, -3, -5])

    def test_put_and_exist_delegate(self):
        store = _dp_store()
        store.store.batch_put_from.return_value = [0]
        store.store.batch_is_exist.return_value = [1]
        self.assertEqual(store._put_batch_zero_copy_impl(["a"], [1], [10]), [0])
        self.assertEqual(store._batch_exist(["a"]), [1])
        store.store.batch_put_from.assert_called_once_with(["a"], [1], [10])
        store.store.batch_is_exist.assert_called_once_with(["a"])


class TestExistsAndGet(CustomTestCase):
    def test_exists(self):
        store = _dp_store()
        store.store.batch_is_exist.return_value = [1]
        self.assertTrue(store.exists("a"))
        store.store.batch_is_exist.return_value = [0]
        self.assertFalse(store.exists("a"))

    def test_get_success_and_failure(self):
        store = _dp_store()
        store.store.batch_get_into.return_value = [0]
        self.assertTrue(store.get("a", 1, 10))
        store.store.batch_get_into.return_value = [5]
        self.assertFalse(store.get("a", 1, 10))

    def test_get_requires_targets(self):
        with self.assertRaises(AssertionError):
            _dp_store().get("a")


class TestBatchGet(CustomTestCase):
    def test_non_mla_returns_page_count(self):
        store = _dp_store()
        store.store.batch_get_into.return_value = [0, 0]
        self.assertEqual(store.batch_get(["a", "b"], [1, 2], [10, 20]), 1)

    def test_non_mla_stops_at_first_error(self):
        store = _dp_store()
        store.store.batch_get_into.return_value = [0, 1]
        self.assertEqual(store.batch_get(["a", "b"], [1, 2], [10, 20]), 0)

    def test_empty_returns_zero(self):
        self.assertEqual(_dp_store().batch_get([], [], []), 0)

    def test_mla_uses_component_multiplier(self):
        store = _dp_store(
            is_mla_backend=True,
            mem_pool_host=SimpleNamespace(
                page_size=4,
                layout="page_first_kv_split",
                index_k_buffer=object(),
                index_k_scale_buffer=object(),
                dsa_kv_cache_store_fp8=False,
            ),
        )
        store.store.batch_get_into.return_value = [0] * 8
        self.assertEqual(store.batch_get(list("abcdefgh"), [0] * 8, [1] * 8), 2)
        store.store.batch_get_into.return_value = [0] * 5 + [1] + [0] * 2
        self.assertEqual(store.batch_get(list("abcdefgh"), [0] * 8, [1] * 8), 1)


class TestSingleSet(CustomTestCase):
    def test_existing_key_is_a_hit(self):
        store = _dp_store()
        store.store.batch_is_exist.return_value = [1]
        self.assertTrue(store.set("a", target_location=1, target_sizes=10))
        store.store.batch_put_from.assert_not_called()

    def test_missing_key_is_written(self):
        store = _dp_store()
        store.store.batch_is_exist.return_value = [0]
        store.store.batch_put_from.return_value = [0]
        self.assertTrue(store.set("a", target_location=1, target_sizes=10))
        store.store.batch_put_from.assert_called_once_with(["a"], [1], [10])

    def test_write_failure_returns_false(self):
        store = _dp_store()
        store.store.batch_is_exist.return_value = [0]
        store.store.batch_put_from.return_value = [-2]
        self.assertFalse(store.set("a", target_location=1, target_sizes=10))

    def test_requires_targets(self):
        with self.assertRaises(AssertionError):
            _dp_store().set("a")


class TestBatchSet(CustomTestCase):
    def test_empty_or_null_entries_return_false(self):
        self.assertFalse(
            _dp_store().batch_set([], target_locations=[], target_sizes=[])
        )
        store = _dp_store()
        self.assertFalse(
            store.batch_set(["a"], target_locations=[None], target_sizes=[1])
        )
        self.assertFalse(
            store.batch_set([None], target_locations=[1], target_sizes=[1])
        )
        self.assertFalse(
            store.batch_set(["a"], target_locations=[1], target_sizes=[None])
        )

    def test_only_missing_keys_are_written(self):
        store = _dp_store()
        store.store.batch_is_exist.return_value = [1, 0]
        store.store.batch_put_from.return_value = [0]
        self.assertTrue(
            store.batch_set(["a", "b"], target_locations=[1, 2], target_sizes=[10, 20])
        )
        store.store.batch_put_from.assert_called_once_with(["b"], [2], [20])

    def test_partial_write_failure_returns_false(self):
        store = _dp_store()
        store.store.batch_is_exist.return_value = [0, 0]
        store.store.batch_put_from.return_value = [0, -1]
        self.assertFalse(
            store.batch_set(["a", "b"], target_locations=[1, 2], target_sizes=[10, 20])
        )

    def test_metrics_are_recorded(self):
        store = _dp_store(enable_storage_metrics=True)
        store.store.batch_is_exist.return_value = [0]
        store.store.batch_put_from.return_value = [0]
        with patch.object(mod.time, "perf_counter", side_effect=[0.0, 1.0]):
            self.assertTrue(
                store.batch_set(["a"], target_locations=[1], target_sizes=[10])
            )
        self.assertEqual(store.backup_pgs, [1])
        self.assertEqual(store.backup_bandwidth, [1.0])


class TestBatchExists(CustomTestCase):
    def test_mha_two_components_per_page(self):
        store = _dp_store()
        store.store.batch_is_exist.return_value = [1, 1]
        self.assertEqual(store.batch_exists(["a"]), 1)
        store.store.batch_is_exist.assert_called_once_with(["a_0_k", "a_0_v"])

    def test_mha_missing_component_limits_pages(self):
        store = _dp_store()
        store.store.batch_is_exist.return_value = [1, 0]
        self.assertEqual(store.batch_exists(["a"]), 0)

    def test_tag_prefix_is_applied(self):
        store = _dp_store(extra_backend_tag="n1")
        store.store.batch_is_exist.return_value = [1, 1]
        store.batch_exists(["a"])
        store.store.batch_is_exist.assert_called_once_with(["n1_a_0_k", "n1_a_0_v"])

    def test_split_heads_uses_four_components(self):
        store = _dp_store(
            mha_suffix=["2", "3"],
            split_factor=2,
            storage_config=SimpleNamespace(should_split_heads=True),
        )
        store.store.batch_is_exist.return_value = [1, 1, 1, 1]
        self.assertEqual(store.batch_exists(["a"]), 1)
        store.store.batch_is_exist.assert_called_once_with(
            ["a_2_k", "a_2_v", "a_3_k", "a_3_v"]
        )

    def test_mla_split_keys(self):
        pool = SimpleNamespace(
            layout="page_first_kv_split",
            index_k_buffer=None,
            index_k_scale_buffer=None,
            dsa_kv_cache_store_fp8=False,
        )
        store = _dp_store(is_mla_backend=True, mem_pool_host=pool, mla_suffix="1_0")
        store.store.batch_is_exist.return_value = [1, 1]
        self.assertEqual(store.batch_exists(["a"]), 1)
        store.store.batch_is_exist.assert_called_once_with(["a_1_0_k", "a_1_0_v"])


class TestBatchExistsV2(CustomTestCase):
    def test_no_transfers_returns_kv_hit(self):
        store = _dp_store()
        store.store.batch_is_exist.return_value = [1, 1, 1, 1]
        result = store.batch_exists_v2(["a", "b"])
        self.assertEqual(result.kv_hit_pages, 2)
        self.assertEqual(result.extra_pool_hit_pages, {PoolName.KV: 2})

    def test_zero_kv_hit_has_empty_extra_map(self):
        store = _dp_store()
        store.store.batch_is_exist.return_value = [0, 0]
        result = store.batch_exists_v2(["a"])
        self.assertEqual(result.kv_hit_pages, 0)
        self.assertEqual(result.extra_pool_hit_pages, {})

    def test_all_pages_boundary_stops_at_missing(self):
        store = _dp_store()
        store.store.batch_is_exist.side_effect = [[1, 1, 1, 1], [1, 0]]
        transfer = PoolTransfer(
            name=PoolName.INDEXER, hit_policy=PoolHitPolicy.ALL_PAGES
        )
        result = store.batch_exists_v2(["a", "b"], [transfer])
        self.assertEqual(result.kv_hit_pages, 1)
        self.assertEqual(result.extra_pool_hit_pages[PoolName.INDEXER], 1)
        self.assertEqual(
            store.store.batch_is_exist.call_args_list[1].args[0],
            ["a__indexer", "b__indexer"],
        )

    def test_trailing_pages_uses_suffix_window(self):
        mamba_pool = SimpleNamespace(conv_buffer=[1], temporal_state_elem_size=0)
        store = _dp_store(registered_pools={PoolName.MAMBA: mamba_pool})
        store.store.batch_is_exist.side_effect = [[1] * 6, [1, 0, 1]]
        transfer = PoolTransfer(
            name=PoolName.MAMBA,
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
            keys=["a", "b", "c"],
        )
        result = store.batch_exists_v2(["a", "b", "c"], [transfer])
        # Trailing window is 3; the 0 middle page forces a boundary at 1.
        self.assertEqual(result.kv_hit_pages, 1)
        self.assertEqual(result.extra_pool_hit_pages[PoolName.MAMBA], 1)


class TestBatchIoV2(CustomTestCase):
    def _host_pool(self):
        return SimpleNamespace(
            page_size=1,
            get_page_buffer_meta=MagicMock(return_value=([1, 2], [10, 20])),
        )

    def _transfer(self):
        return PoolTransfer(name=PoolName.INDEXER, keys=["a", "b"], host_indices=[0, 1])

    def test_unregistered_pool_raises(self):
        with self.assertRaisesRegex(RuntimeError, "not registered"):
            _dp_store()._batch_io_v2([self._transfer()], is_set=False)

    def test_invalid_transfer_inputs_raise(self):
        store = _dp_store(registered_pools={PoolName.INDEXER: self._host_pool()})
        cases = (
            (
                "empty keys",
                PoolTransfer(name=PoolName.INDEXER, keys=[], host_indices=[0]),
            ),
            (
                "null host_indices",
                PoolTransfer(name=PoolName.INDEXER, keys=["a"], host_indices=None),
            ),
            (
                "mismatch",
                PoolTransfer(name=PoolName.INDEXER, keys=["a"], host_indices=[0, 1]),
            ),
        )
        for pattern, transfer in cases:
            with (
                self.subTest(pattern=pattern),
                self.assertRaisesRegex(ValueError, pattern),
            ):
                store._batch_io_v2([transfer], is_set=False)

    def test_get_path_returns_page_results(self):
        store = _dp_store(registered_pools={PoolName.INDEXER: self._host_pool()})
        store.store.batch_get_into.return_value = [0, 0]
        result = store.batch_get_v2([self._transfer()])
        self.assertEqual(result[PoolName.INDEXER], [True, True])
        store.store.batch_get_into.assert_called_once_with(
            ["a__indexer", "b__indexer"], [1, 2], [10, 20]
        )

    def test_set_path_only_writes_missing_components(self):
        store = _dp_store(registered_pools={PoolName.INDEXER: self._host_pool()})
        store.store.batch_is_exist.return_value = [1, 0]
        store.store.batch_put_from.return_value = [0]
        result = store.batch_set_v2([self._transfer()])
        self.assertEqual(result[PoolName.INDEXER], [True, True])
        store.store.batch_put_from.assert_called_once_with(["b__indexer"], [2], [20])


class TestClearCloseStats(CustomTestCase):
    def test_clear_calls_remove_all(self):
        store = _dp_store()
        store.clear()
        store.store.remove_all.assert_called_once_with()

    def test_close_without_store_is_noop(self):
        store = _dp_store(store=None)
        store.close()
        self.assertIsNone(store.store)

    def test_close_swallows_errors(self):
        store = _dp_store()
        store.store.close.side_effect = RuntimeError("gone")
        store.close()
        self.assertIsNone(store.store)

    def test_get_stats_transfers_and_clears_lists(self):
        store = _dp_store()
        store.prefetch_pgs = [1, 2]
        store.backup_pgs = [3]
        store.prefetch_bandwidth = [4.0]
        store.backup_bandwidth = [5.0]
        metrics = store.get_stats()
        self.assertEqual(list(metrics.prefetch_pgs), [1, 2])
        self.assertEqual(list(metrics.backup_pgs), [3])
        self.assertEqual(list(metrics.prefetch_bandwidth), [4.0])
        self.assertEqual(list(metrics.backup_bandwidth), [5.0])
        self.assertEqual(store.prefetch_pgs, [])
        self.assertEqual(store.backup_pgs, [])
        self.assertEqual(store.prefetch_bandwidth, [])
        self.assertEqual(store.backup_bandwidth, [])


def _keys_store(**overrides):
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
        self.assertIs(_keys_store()._tag_keys(keys), keys)

    def test_tag_prefixes_each_key(self):
        self.assertEqual(
            _keys_store(extra_backend_tag="node1")._tag_keys(["a", "b"]),
            ["node1_a", "node1_b"],
        )


class TestMlaPredicates(CustomTestCase):
    def test_uses_kv_split(self):
        self.assertFalse(_keys_store()._mla_uses_kv_split())
        self.assertFalse(
            _keys_store(
                is_mla_backend=True, mem_pool_host=SimpleNamespace(layout="x")
            )._mla_uses_kv_split()
        )
        self.assertTrue(
            _keys_store(
                is_mla_backend=True,
                mem_pool_host=SimpleNamespace(layout="page_first_kv_split"),
            )._mla_uses_kv_split()
        )

    def test_index_buffers(self):
        pool = SimpleNamespace(
            index_k_buffer=torch.zeros(1), index_k_scale_buffer=torch.zeros(1)
        )
        store = _keys_store(mem_pool_host=pool)
        self.assertTrue(store._mla_has_index_k())
        self.assertTrue(store._mla_has_index_scale())
        self.assertFalse(_keys_store()._mla_has_index_k())
        self.assertFalse(_keys_store()._mla_has_index_scale())

    def test_fp8_packed_kv(self):
        self.assertTrue(
            _keys_store(
                mem_pool_host=SimpleNamespace(dsa_kv_cache_store_fp8=True)
            )._mla_fp8_packed_kv()
        )
        self.assertFalse(_keys_store()._mla_fp8_packed_kv())

    def test_key_multiplier(self):
        self.assertEqual(_keys_store()._mla_key_multiplier(), 1)
        split = SimpleNamespace(layout="page_first_kv_split")
        self.assertEqual(
            _keys_store(is_mla_backend=True, mem_pool_host=split)._mla_key_multiplier(),
            2,
        )
        fp8 = SimpleNamespace(layout="page_first_kv_split", dsa_kv_cache_store_fp8=True)
        self.assertEqual(
            _keys_store(is_mla_backend=True, mem_pool_host=fp8)._mla_key_multiplier(), 1
        )
        indexed = SimpleNamespace(
            layout="page_first_kv_split",
            index_k_buffer=torch.zeros(1),
            index_k_scale_buffer=torch.zeros(1),
        )
        self.assertEqual(
            _keys_store(
                is_mla_backend=True, mem_pool_host=indexed
            )._mla_key_multiplier(),
            4,
        )


class TestHybridComponentKeys(CustomTestCase):
    def _keys(self, store, name, transfer=None):
        transfer = transfer or PoolTransfer(name=name)
        return store._get_hybrid_page_component_keys(["p0"], transfer)

    def test_indexer_uses_mla_suffix(self):
        store = _keys_store(mla_suffix="1_0")
        keys, multiplier = self._keys(store, PoolName.INDEXER)
        self.assertEqual(keys, ["p0_1_0_indexer"])
        self.assertEqual(multiplier, 1)

    def test_draft_has_k_and_v(self):
        keys, multiplier = self._keys(_keys_store(), PoolName.DRAFT)
        self.assertEqual(keys, ["p0_0_k", "p0_0_v"])
        self.assertEqual(multiplier, 2)

    def test_mamba_temporal_and_conv(self):
        pool = SimpleNamespace(conv_buffer=[1, 2], temporal_state_elem_size=1)
        store = _keys_store(registered_pools={PoolName.MAMBA: pool})
        keys, multiplier = self._keys(store, PoolName.MAMBA)
        self.assertEqual(keys, ["p0_0_temporal", "p0_0_conv_0", "p0_0_conv_1"])
        self.assertEqual(multiplier, 3)

    def test_mamba_drops_temporal_when_absent(self):
        pool = SimpleNamespace(conv_buffer=[1], temporal_state_elem_size=0)
        store = _keys_store(registered_pools={PoolName.MAMBA: pool})
        keys, multiplier = self._keys(store, PoolName.MAMBA)
        self.assertEqual(keys, ["p0_0_conv_0"])
        self.assertEqual(multiplier, 1)

    def test_mamba_without_components_raises(self):
        pool = SimpleNamespace(conv_buffer=[], temporal_state_elem_size=0)
        store = _keys_store(registered_pools={PoolName.MAMBA: pool})
        with self.assertRaisesRegex(ValueError, "No storage component keys"):
            self._keys(store, PoolName.MAMBA)

    def test_unsupported_pool_raises(self):
        with self.assertRaisesRegex(ValueError, "Unsupported hybrid pool"):
            self._keys(_keys_store(), PoolName.KV)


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
        store = _keys_store(mem_pool_host=self._pool(n_ptrs=4))
        keys, ptrs, sizes = store._get_mha_buffer_meta(["a", "b"], [0, 1])
        self.assertEqual(keys, ["a_0_k", "a_0_v", "b_0_k", "b_0_v"])
        self.assertEqual(len(ptrs), 4)
        self.assertEqual(len(sizes), 4)

    def test_mha_split_heads_keys(self):
        store = _keys_store(mem_pool_host=self._pool(n_ptrs=4), mha_suffix=["2", "3"])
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
        store = _keys_store(is_mla_backend=True, mem_pool_host=pool, mla_suffix="1_0")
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
        store = _keys_store(is_mla_backend=True, mem_pool_host=pool)
        keys, _, _ = store._get_mla_buffer_meta(["a", "b"], [0, 1])
        self.assertEqual(keys, ["a__k", "b__k"])

    def test_mla_non_split_has_only_k(self):
        store = _keys_store(
            is_mla_backend=True,
            mem_pool_host=self._pool(n_ptrs=2),
        )
        keys, _, _ = store._get_mla_buffer_meta(["a", "b"], [0, 1])
        self.assertEqual(keys, ["a__k", "b__k"])

    def test_meta_length_mismatch_asserts(self):
        store = _keys_store(mem_pool_host=self._pool(n_ptrs=2))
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
        store = _keys_store(is_mla_backend=True, mem_pool_host=self._pool_host(1))
        keys, ptrs, sizes = store._batch_preprocess(["a"], list(range(4)))
        self.assertEqual(keys, ["a__k"])
        self.assertEqual(ptrs, [0])
        self.assertEqual(sizes, [10])

    def test_split_heads_dispatch(self):
        store = _keys_store(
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
        store = _keys_store(mem_pool_host=self._pool_host(2))
        keys, ptrs, sizes = store._batch_preprocess(["a"], list(range(4)))
        self.assertEqual(keys, ["a_0_k", "a_0_v"])
        self.assertEqual(ptrs, [0, 1])
        self.assertEqual(sizes, [10, 10])

    def test_invalid_inputs_assert(self):
        store = _keys_store(mem_pool_host=SimpleNamespace(page_size=4))
        for case, keys, indices in (("empty", [], []), ("mismatch", ["a"], [0, 1])):
            with self.subTest(case=case), self.assertRaises(AssertionError):
                store._batch_preprocess(keys, indices)


class TestKeyMultiplierAndPostprocess(CustomTestCase):
    def test_key_multiplier_paths(self):
        mla_store = _keys_store(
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
            _keys_store(
                storage_config=SimpleNamespace(should_split_heads=True),
                split_factor=2,
            )._get_key_multiplier(),
            4,
        )
        self.assertEqual(_keys_store()._get_key_multiplier(), 2)

    def test_postprocess_read_groups(self):
        store = _keys_store()
        self.assertEqual(store._batch_postprocess([10, 20, 30, -1]), [True, False])

    def test_postprocess_set_groups(self):
        store = _keys_store()
        self.assertEqual(
            store._batch_postprocess([0, 0, 0, -1], is_set_operate=True),
            [True, False],
        )

    def test_postprocess_uses_custom_multiplier(self):
        store = _keys_store()
        self.assertEqual(
            store._batch_postprocess([1, 2, 3, 4], key_multiplier=4), [True]
        )


def _storage_config(**overrides) -> Any:
    """A namespace-shaped storage config; only fields the code reads are set."""
    values = dict(
        extra_config=None,
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=False,
        enable_storage_metrics=False,
        should_split_heads=False,
        tp_lcm_size=1,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class TestNpuMemcacheConfig(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def _write_config(self, payload):
        path = os.path.join(self._tmp.name, "memcache.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        return path

    def test_empty_sources(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_HICACHE_MEMCACHE_CONFIG_PATH", None)
            config = mod.NpuMemcacheConfig.from_sources(None)
        self.assertEqual(config.local_fields, {})
        self.assertEqual(config.ctrl, {})

    def test_file_and_ctrl_keys_are_split(self):
        path = self._write_config(
            {"device_id": 3, "max_size": 10, "metrics_url": "http://metrics"}
        )
        with patch.dict(os.environ, {"SGLANG_HICACHE_MEMCACHE_CONFIG_PATH": path}):
            config = mod.NpuMemcacheConfig.from_sources(None)
        self.assertEqual(config.local_fields, {"max_size": 10})
        self.assertEqual(config.ctrl, {"device_id": 3, "metrics_url": "http://metrics"})

    def test_extra_config_overrides_file(self):
        path = self._write_config({"max_size": 1, "device_id": 3})
        with patch.dict(os.environ, {"SGLANG_HICACHE_MEMCACHE_CONFIG_PATH": path}):
            config = mod.NpuMemcacheConfig.from_sources(
                _storage_config(extra_config={"max_size": 2})
            )
        self.assertEqual(config.local_fields, {"max_size": 2})
        self.assertEqual(config.ctrl, {"device_id": 3})

    def test_bad_path_is_ignored(self):
        missing = os.path.join(self._tmp.name, "missing.json")
        with patch.dict(os.environ, {"SGLANG_HICACHE_MEMCACHE_CONFIG_PATH": missing}):
            config = mod.NpuMemcacheConfig.from_sources(None)
        self.assertEqual(config.local_fields, {})
        self.assertEqual(config.ctrl, {})

    def test_apply_to_local_config_sets_known_and_reports_unknown(self):
        local = SimpleNamespace(max_size=0)
        config = mod.NpuMemcacheConfig(
            local_fields={"max_size": 7, "unknown_key": 1}, ctrl={}
        )
        unknown = config.apply_to_local_config(local)
        self.assertEqual(local.max_size, 7)
        self.assertEqual(unknown, ["unknown_key"])


class TestDeviceId(CustomTestCase):
    def test_default_uses_npu_current_device(self):
        fake = SimpleNamespace(
            is_available=MagicMock(return_value=True),
            current_device=MagicMock(return_value=5),
        )
        with patch.object(torch, "npu", fake, create=True):
            self.assertEqual(mod._default_memcache_device_id(None), 5)

    def test_default_falls_back_to_tp_rank(self):
        fake = SimpleNamespace(
            is_available=MagicMock(side_effect=RuntimeError("no device")),
            current_device=MagicMock(),
        )
        with patch.object(torch, "npu", fake, create=True):
            self.assertEqual(
                mod._default_memcache_device_id(_storage_config(tp_rank=3)), 3
            )

    def test_default_without_storage_config_is_zero(self):
        with patch.object(torch, "npu", None, create=True):
            self.assertEqual(mod._default_memcache_device_id(None), 0)

    def test_resolve_uses_default_when_absent(self):
        with patch.object(torch, "npu", None, create=True):
            self.assertEqual(
                mod._resolve_memcache_device_id({}, _storage_config(tp_rank=2)), 2
            )

    def test_resolve_dict_by_int_and_str_key(self):
        self.assertEqual(
            mod._resolve_memcache_device_id(
                {"device_id": {1: 4}}, _storage_config(tp_rank=1)
            ),
            4,
        )
        self.assertEqual(
            mod._resolve_memcache_device_id(
                {"device_id": {"1": 6}}, _storage_config(tp_rank=1)
            ),
            6,
        )

    def test_resolve_json_string(self):
        self.assertEqual(
            mod._resolve_memcache_device_id(
                {"device_id": '{"2": 8}'}, _storage_config(tp_rank=2)
            ),
            8,
        )

    def test_resolve_dict_missing_rank_falls_back(self):
        with patch.object(torch, "npu", None, create=True):
            self.assertEqual(
                mod._resolve_memcache_device_id(
                    {"device_id": {0: 4}}, _storage_config(tp_rank=3)
                ),
                3,
            )

    def test_resolve_scalar(self):
        self.assertEqual(
            mod._resolve_memcache_device_id(
                {"device_id": 7}, _storage_config(tp_rank=0, tp_size=1)
            ),
            7,
        )
        # A shared device id on multi-card deployments is only warned about.
        self.assertEqual(
            mod._resolve_memcache_device_id(
                {"device_id": 7}, _storage_config(tp_rank=0, tp_size=2)
            ),
            7,
        )


class TestStoreInitError(CustomTestCase):
    def test_missing_memcache_hybrid_raises_actionable_error(self):
        with patch.dict(sys.modules, {"memcache_hybrid": None}):
            with self.assertRaisesRegex(ImportError, "memcache_hybrid"):
                mod.NpuMemcacheStore(storage_config=None)


class TestRuntimeFields(CustomTestCase):
    def _store(self, config=None):
        store = object.__new__(mod.NpuMemcacheStore)
        store.storage_config = config
        return store

    def test_defaults_without_storage_config(self):
        store = self._store(None)
        store._init_runtime_fields(None)
        self.assertFalse(store.is_mla_backend)
        self.assertEqual(
            (store.local_rank, store.pp_size, store.attn_cp_size), (0, 1, 1)
        )
        self.assertFalse(store.enable_pp)
        self.assertFalse(store.enable_cp)
        self.assertEqual(store.mha_suffix, "0")
        self.assertEqual(store.mla_suffix, "")
        self.assertEqual(store.split_factor, 0)
        self.assertEqual(store.registered_pools, {})

    def test_pp_and_cp_suffixes(self):
        config = _storage_config(
            tp_rank=3, pp_rank=1, pp_size=2, attn_cp_rank=0, attn_cp_size=2
        )
        store = self._store(config)
        store._init_runtime_fields(config)
        self.assertTrue(store.enable_pp)
        self.assertTrue(store.enable_cp)
        self.assertEqual(store.mha_suffix, "3_1_0")
        self.assertEqual(store.mla_suffix, "1_0")

    def test_split_heads_produces_rank_suffixes(self):
        config = _storage_config(
            tp_rank=1,
            tp_size=2,
            tp_lcm_size=4,
            should_split_heads=True,
            enable_storage_metrics=True,
        )
        store = self._store(config)
        store._init_runtime_fields(config)
        self.assertEqual(store.split_factor, 2)
        self.assertEqual(store.mha_suffix, ["2", "3"])
        self.assertTrue(store.enable_storage_metrics)


class TestRegisterBuffer(CustomTestCase):
    def _store(self, store):
        instance = object.__new__(mod.NpuMemcacheStore)
        instance.store = store
        return instance

    def test_uninitialized_store_raises(self):
        with self.assertRaisesRegex(RuntimeError, "not initialized"):
            self._store(None).register_buffer(torch.zeros(4))

    def test_success_forwards_pointer_and_size(self):
        backend = MagicMock()
        backend.register_buffer.return_value = 0
        tensor = torch.zeros(4, dtype=torch.float32)
        self._store(backend).register_buffer(tensor)
        backend.register_buffer.assert_called_once_with(tensor.data_ptr(), 16)

    def test_error_code_raises(self):
        backend = MagicMock()
        backend.register_buffer.return_value = 3
        with self.assertRaisesRegex(RuntimeError, "error code: 3"):
            self._store(backend).register_buffer(torch.zeros(1))


class TestCheckServer(CustomTestCase):
    def _store(self, url):
        instance = object.__new__(mod.NpuMemcacheStore)
        instance._memcache_metrics_url = url
        return instance

    def test_missing_url_is_skipped(self):
        with patch.object(mod.requests, "get") as get:
            self._store(None).check_server()
        get.assert_not_called()

    def test_ready_endpoint_returns(self):
        response = SimpleNamespace(status_code=200)
        with patch.object(mod.requests, "get", return_value=response) as get:
            self._store("http://metrics").check_server()
        get.assert_called_once_with("http://metrics", timeout=3)

    def test_timeout_raises(self):
        with patch.object(mod, "SETUP_TIMEOUT", 0):
            with self.assertRaisesRegex(TimeoutError, "Timed out"):
                self._store("http://metrics").check_server()

    def test_request_errors_are_retried_until_timeout(self):
        with (
            patch.object(mod, "SETUP_TIMEOUT", 1),
            patch.object(mod.time, "perf_counter", side_effect=[0.0, 0.2, 0.5, 1.5]),
            patch.object(mod.time, "sleep") as sleep,
            patch.object(mod.requests, "get", side_effect=RuntimeError("down")) as get,
        ):
            with self.assertRaisesRegex(TimeoutError, "Timed out"):
                self._store("http://metrics").check_server()
        get.assert_called_once_with("http://metrics", timeout=3)
        sleep.assert_called_once_with(3)


class TestWarmup(CustomTestCase):
    def _store(self, put_return, exist_return=1, get_return=None):
        instance = object.__new__(mod.NpuMemcacheStore)
        instance.store = MagicMock()
        instance.store.put.return_value = put_return
        instance.store.is_exist.return_value = exist_return
        instance.store.get.return_value = (
            bytearray(4 * 1024) if get_return is None else get_return
        )
        return instance

    def test_warmup_puts_probe_value(self):
        store = self._store(0)
        store.warmup()
        key, value = store.store.put.call_args.args
        self.assertTrue(key.startswith("sglang_npu_memcache_store_warmup_key"))
        self.assertIsInstance(value, bytearray)
        self.assertEqual(len(value), 4 * 1024)
        store.store.is_exist.assert_called_once_with(key)
        store.store.get.assert_called_once_with(key)

    def test_warmup_failure_raises(self):
        with self.assertRaisesRegex(RuntimeError, "warmup put failed"):
            self._store(1).warmup()

    def test_warmup_is_exist_failure_raises(self):
        with self.assertRaisesRegex(RuntimeError, "warmup is_exist failed"):
            self._store(0, exist_return=0).warmup()

    def test_warmup_payload_mismatch_raises(self):
        with self.assertRaisesRegex(RuntimeError, "payload mismatch"):
            self._store(0, get_return=bytearray(1)).warmup()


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
