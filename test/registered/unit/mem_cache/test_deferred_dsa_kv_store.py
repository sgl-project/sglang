import unittest
from unittest import mock

from sglang.srt.mem_cache import memory_pool
from sglang.srt.mem_cache.memory_pool import (
    defer_dsa_kv_store,
    take_deferred_dsa_kv_store,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDeferredDsaKvStore(unittest.TestCase):
    """A deferred KV store must be written exactly once: by the launch that
    takes it, or at the end of the block."""

    def setUp(self):
        patcher = mock.patch.object(memory_pool, "quantize_k_cache_store")
        self.store = patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_record_nobody_takes_is_launched_at_exit(self):
        with defer_dsa_kv_store() as pending:
            pending.append({"loc": 1})
            self.store.assert_not_called()
        self.store.assert_called_once_with(loc=1)
        self.assertIsNone(take_deferred_dsa_kv_store())

    def test_a_taken_record_is_not_launched_again(self):
        with defer_dsa_kv_store() as pending:
            pending.append({"loc": 1})
            self.assertEqual(take_deferred_dsa_kv_store(), {"loc": 1})
            self.assertIsNone(take_deferred_dsa_kv_store())
        self.store.assert_not_called()

    def test_only_a_single_pending_record_is_handed_out(self):
        self.assertIsNone(take_deferred_dsa_kv_store())
        with defer_dsa_kv_store() as pending:
            pending.extend([{"loc": 1}, {"loc": 2}])
            self.assertIsNone(take_deferred_dsa_kv_store())
        self.assertEqual(self.store.call_count, 2)

    def test_records_are_launched_when_the_block_raises(self):
        with self.assertRaises(RuntimeError):
            with defer_dsa_kv_store() as pending:
                pending.append({"loc": 1})
                raise RuntimeError
        self.store.assert_called_once_with(loc=1)
        with defer_dsa_kv_store():
            pass


if __name__ == "__main__":
    unittest.main()
