import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.index_key_cache import IndexKeyCache
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    HybridLinearKVPool,
    MLATokenToKVPool,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")


class TestMLAPostCaptureLayout(CustomTestCase):
    """KV-sharing consumer layers get 0 rows, and PD registration reports the rows
    at the current pool size, not a larger reserved buffer."""

    def _dsa_pool(self, *, size, reserved_rows):
        pool = object.__new__(DSATokenToKVPool)
        pool.size = size
        pool.page_size = 64
        pool.layer_num = 3
        pool.skip_kv_layers = [False, True, False]
        pool.kv_cache_dim = 8
        pool.store_dtype = torch.uint8
        pool.kv_buffer = [
            torch.empty((0 if skip else reserved_rows, 1, 8), dtype=torch.uint8)
            for skip in pool.skip_kv_layers
        ]
        return pool

    def test_kv_sharing_consumer_layers_get_no_rows(self):
        pool = self._dsa_pool(size=128, reserved_rows=192)
        self.assertEqual([pool.layer_buffer_rows(i) for i in range(3)], [192, 0, 192])

    def test_registration_covers_rows_at_current_size(self):
        # A post-capture buffer reserved 1024 rows; the finalized pool has 128 slots.
        pool = self._dsa_pool(size=128, reserved_rows=1024)
        _, lens, item_lens = pool.get_contiguous_buf_infos()
        self.assertEqual(lens, [192 * 8, 0, 192 * 8])
        self.assertEqual(item_lens, [64 * 8, 0, 64 * 8])

    def test_index_key_registration_covers_rows_at_current_size(self):
        cache = object.__new__(IndexKeyCache)
        cache.pool = SimpleNamespace(
            page_size=64,
            index_buf_size=128,
            layer_num=2,
            skip_topk_layers=[False, True],
        )
        cache.buffer = [
            torch.empty((16, 32), dtype=torch.uint8),
            torch.empty((0, 32), dtype=torch.uint8),
        ]
        _, lens, item_lens = cache.state_buf_infos()
        self.assertEqual(lens, [3 * 32, 0])
        self.assertEqual(item_lens, [32, 0])

    def test_mla_get_post_capture_buffer_spans_unpacks_owners(self):
        pool = object.__new__(MLATokenToKVPool)
        owner_a = SimpleNamespace(get_final_buffer_spans=lambda: {0x1000: 4096})
        owner_b = SimpleNamespace(
            get_final_buffer_spans=lambda: {0x2000: 8192, 0x4000: 2048}
        )
        pool._post_capture_owners = [
            (owner_a, lambda n: n),
            (owner_b, lambda n: n // 2),
        ]
        self.assertEqual(
            pool.get_post_capture_buffer_spans(),
            {0x1000: 4096, 0x2000: 8192, 0x4000: 2048},
        )

    def test_hybrid_linear_forwards_get_post_capture_buffer_spans(self):
        mla_pool = object.__new__(MLATokenToKVPool)
        owner = SimpleNamespace(get_final_buffer_spans=lambda: {0x3000: 16384})
        mla_pool._post_capture_owners = [(owner, lambda n: n)]

        hybrid_pool = object.__new__(HybridLinearKVPool)
        hybrid_pool.full_kv_pool = mla_pool
        self.assertEqual(
            hybrid_pool.get_post_capture_buffer_spans(),
            {0x3000: 16384},
        )


if __name__ == "__main__":
    unittest.main()
