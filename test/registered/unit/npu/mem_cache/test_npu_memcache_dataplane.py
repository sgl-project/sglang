"""Unit tests for data-plane I/O in sglang.srt.mem_cache.storage.npu_memcache.npu_memcache_store."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.storage.npu_memcache import npu_memcache_store as mod
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=4, suite="extra-a-test-npu")


def _store(**overrides) -> Any:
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
        store = _store()
        store.store.batch_get_into.return_value = [0, -3, 5]
        out = store._get_batch_zero_copy_impl(["a", "b", "c"], [1, 2, 3], [10, 20, 30])
        self.assertEqual(out, [10, -3, -5])

    def test_put_and_exist_delegate(self):
        store = _store()
        store.store.batch_put_from.return_value = [0]
        store.store.batch_is_exist.return_value = [1]
        self.assertEqual(store._put_batch_zero_copy_impl(["a"], [1], [10]), [0])
        self.assertEqual(store._batch_exist(["a"]), [1])
        store.store.batch_put_from.assert_called_once_with(["a"], [1], [10])
        store.store.batch_is_exist.assert_called_once_with(["a"])


class TestExistsAndGet(CustomTestCase):
    def test_exists(self):
        store = _store()
        store.store.batch_is_exist.return_value = [1]
        self.assertTrue(store.exists("a"))
        store.store.batch_is_exist.return_value = [0]
        self.assertFalse(store.exists("a"))

    def test_get_success_and_failure(self):
        store = _store()
        store.store.batch_get_into.return_value = [0]
        self.assertTrue(store.get("a", 1, 10))
        store.store.batch_get_into.return_value = [5]
        self.assertFalse(store.get("a", 1, 10))

    def test_get_requires_targets(self):
        with self.assertRaises(AssertionError):
            _store().get("a")


class TestBatchGet(CustomTestCase):
    def test_non_mla_returns_page_count(self):
        store = _store()
        store.store.batch_get_into.return_value = [0, 0]
        self.assertEqual(store.batch_get(["a", "b"], [1, 2], [10, 20]), 1)

    def test_non_mla_stops_at_first_error(self):
        store = _store()
        store.store.batch_get_into.return_value = [0, 1]
        self.assertEqual(store.batch_get(["a", "b"], [1, 2], [10, 20]), 0)

    def test_empty_returns_zero(self):
        self.assertEqual(_store().batch_get([], [], []), 0)

    def test_mla_uses_component_multiplier(self):
        store = _store(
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
        store = _store()
        store.store.batch_is_exist.return_value = [1]
        self.assertTrue(store.set("a", target_location=1, target_sizes=10))
        store.store.batch_put_from.assert_not_called()

    def test_missing_key_is_written(self):
        store = _store()
        store.store.batch_is_exist.return_value = [0]
        store.store.batch_put_from.return_value = [0]
        self.assertTrue(store.set("a", target_location=1, target_sizes=10))
        store.store.batch_put_from.assert_called_once_with(["a"], [1], [10])

    def test_write_failure_returns_false(self):
        store = _store()
        store.store.batch_is_exist.return_value = [0]
        store.store.batch_put_from.return_value = [-2]
        self.assertFalse(store.set("a", target_location=1, target_sizes=10))

    def test_requires_targets(self):
        with self.assertRaises(AssertionError):
            _store().set("a")


class TestBatchSet(CustomTestCase):
    def test_empty_or_null_entries_return_false(self):
        self.assertFalse(_store().batch_set([], target_locations=[], target_sizes=[]))
        store = _store()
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
        store = _store()
        store.store.batch_is_exist.return_value = [1, 0]
        store.store.batch_put_from.return_value = [0]
        self.assertTrue(
            store.batch_set(["a", "b"], target_locations=[1, 2], target_sizes=[10, 20])
        )
        store.store.batch_put_from.assert_called_once_with(["b"], [2], [20])

    def test_partial_write_failure_returns_false(self):
        store = _store()
        store.store.batch_is_exist.return_value = [0, 0]
        store.store.batch_put_from.return_value = [0, -1]
        self.assertFalse(
            store.batch_set(["a", "b"], target_locations=[1, 2], target_sizes=[10, 20])
        )

    def test_metrics_are_recorded(self):
        store = _store(enable_storage_metrics=True)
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
        store = _store()
        store.store.batch_is_exist.return_value = [1, 1]
        self.assertEqual(store.batch_exists(["a"]), 1)
        store.store.batch_is_exist.assert_called_once_with(["a_0_k", "a_0_v"])

    def test_mha_missing_component_limits_pages(self):
        store = _store()
        store.store.batch_is_exist.return_value = [1, 0]
        self.assertEqual(store.batch_exists(["a"]), 0)

    def test_tag_prefix_is_applied(self):
        store = _store(extra_backend_tag="n1")
        store.store.batch_is_exist.return_value = [1, 1]
        store.batch_exists(["a"])
        store.store.batch_is_exist.assert_called_once_with(["n1_a_0_k", "n1_a_0_v"])

    def test_split_heads_uses_four_components(self):
        store = _store(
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
        store = _store(is_mla_backend=True, mem_pool_host=pool, mla_suffix="1_0")
        store.store.batch_is_exist.return_value = [1, 1]
        self.assertEqual(store.batch_exists(["a"]), 1)
        store.store.batch_is_exist.assert_called_once_with(["a_1_0_k", "a_1_0_v"])


class TestBatchExistsV2(CustomTestCase):
    def test_no_transfers_returns_kv_hit(self):
        store = _store()
        store.store.batch_is_exist.return_value = [1, 1, 1, 1]
        result = store.batch_exists_v2(["a", "b"])
        self.assertEqual(result.kv_hit_pages, 2)
        self.assertEqual(result.extra_pool_hit_pages, {PoolName.KV: 2})

    def test_zero_kv_hit_has_empty_extra_map(self):
        store = _store()
        store.store.batch_is_exist.return_value = [0, 0]
        result = store.batch_exists_v2(["a"])
        self.assertEqual(result.kv_hit_pages, 0)
        self.assertEqual(result.extra_pool_hit_pages, {})

    def test_all_pages_boundary_stops_at_missing(self):
        store = _store()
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
        store = _store(registered_pools={PoolName.MAMBA: mamba_pool})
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
            _store()._batch_io_v2([self._transfer()], is_set=False)

    def test_invalid_transfer_inputs_raise(self):
        store = _store(registered_pools={PoolName.INDEXER: self._host_pool()})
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
        store = _store(registered_pools={PoolName.INDEXER: self._host_pool()})
        store.store.batch_get_into.return_value = [0, 0]
        result = store.batch_get_v2([self._transfer()])
        self.assertEqual(result[PoolName.INDEXER], [True, True])
        store.store.batch_get_into.assert_called_once_with(
            ["a__indexer", "b__indexer"], [1, 2], [10, 20]
        )

    def test_set_path_only_writes_missing_components(self):
        store = _store(registered_pools={PoolName.INDEXER: self._host_pool()})
        store.store.batch_is_exist.return_value = [1, 0]
        store.store.batch_put_from.return_value = [0]
        result = store.batch_set_v2([self._transfer()])
        self.assertEqual(result[PoolName.INDEXER], [True, True])
        store.store.batch_put_from.assert_called_once_with(["b__indexer"], [2], [20])


class TestClearCloseStats(CustomTestCase):
    def test_clear_calls_remove_all(self):
        store = _store()
        store.clear()
        store.store.remove_all.assert_called_once_with()

    def test_close_without_store_is_noop(self):
        store = _store(store=None)
        store.close()
        self.assertIsNone(store.store)

    def test_close_swallows_errors(self):
        store = _store()
        store.store.close.side_effect = RuntimeError("gone")
        store.close()
        self.assertIsNone(store.store)

    def test_get_stats_transfers_and_clears_lists(self):
        store = _store()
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


if __name__ == "__main__":
    unittest.main()
