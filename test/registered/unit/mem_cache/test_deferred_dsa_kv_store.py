import unittest
from unittest import mock

import torch

from sglang.srt.mem_cache import memory_pool
from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool, dsa_kv_store_writer
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _pool() -> MLATokenToKVPool:
    return MLATokenToKVPool(
        size=8,
        page_size=1,
        dtype=torch.bfloat16,
        kv_lora_rank=4,
        qk_rope_head_dim=2,
        layer_num=1,
        device="cpu",
        enable_memory_saver=False,
    )


class TestDeferredDsaKvStore(unittest.TestCase):
    """A deferred KV store must be written exactly once: by the launch that
    takes it from its pool, or at the end of the block."""

    def setUp(self):
        patcher = mock.patch.object(memory_pool, "quantize_k_cache_store")
        self.store = patcher.start()
        self.addCleanup(patcher.stop)
        self.pool = _pool()

    def test_a_record_nobody_takes_is_launched_at_exit(self):
        with self.pool.defer_dsa_kv_store() as pending:
            pending.append({"loc": 1})
            self.store.assert_not_called()
        self.store.assert_called_once_with(loc=1)
        self.assertIsNone(self.pool.take_deferred_dsa_kv_store())

    def test_a_taken_record_is_not_launched_again(self):
        with self.pool.defer_dsa_kv_store() as pending:
            pending.append({"loc": 1})
            self.assertEqual(self.pool.take_deferred_dsa_kv_store(), {"loc": 1})
            self.assertIsNone(self.pool.take_deferred_dsa_kv_store())
        self.store.assert_not_called()

    def test_only_a_single_pending_record_is_handed_out(self):
        self.assertIsNone(self.pool.take_deferred_dsa_kv_store())
        with self.pool.defer_dsa_kv_store() as pending:
            pending.extend([{"loc": 1}, {"loc": 2}])
            self.assertIsNone(self.pool.take_deferred_dsa_kv_store())
        self.assertEqual(self.store.call_count, 2)

    def test_records_are_launched_when_the_block_raises(self):
        with self.assertRaises(RuntimeError):
            with self.pool.defer_dsa_kv_store() as pending:
                pending.append({"loc": 1})
                raise RuntimeError
        self.store.assert_called_once_with(loc=1)
        with self.pool.defer_dsa_kv_store():
            pass

    def test_pools_do_not_share_deferred_stores(self):
        other = _pool()
        with self.pool.defer_dsa_kv_store() as pending:
            pending.append({"loc": 1})
            self.assertIsNone(other.take_deferred_dsa_kv_store())
            with other.defer_dsa_kv_store() as other_pending:
                other_pending.append({"loc": 2})
            self.store.assert_called_once_with(loc=2)
            self.assertEqual(self.pool.take_deferred_dsa_kv_store(), {"loc": 1})
        self.store.assert_called_once_with(loc=2)

    def test_a_plain_pool_is_its_layers_store_writer(self):
        """The deferring attention and the indexer front both find the pool to
        defer on through the layer router; for a plain pool it is the pool."""
        self.assertIs(dsa_kv_store_writer(self.pool.layer_router.layer(0)), self.pool)


if __name__ == "__main__":
    unittest.main()
