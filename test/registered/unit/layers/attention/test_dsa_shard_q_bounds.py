import unittest

import torch

from sglang.srt.layers.attention.dsa.utils import (
    kv_balanced_row_bounds,
    sparse_attention_balanced,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

TOP_K, WORLD = 2048, 8


def _bounds_balanced(seq_lens, extend_lens):
    seq = torch.tensor(seq_lens)
    rows = sum(extend_lens)
    bounds = kv_balanced_row_bounds(seq, extend_lens, rows, WORLD)
    return bounds, sparse_attention_balanced(bounds, seq, extend_lens, TOP_K)


class TestDsaShardQBounds(CustomTestCase):
    def test_cold_prefill_is_not_shared(self):
        for rows in (2048, 4096, 16384):
            with self.subTest(rows=rows):
                bounds, ok = _bounds_balanced([rows], [rows])
                self.assertGreater(bounds[1], 2 * rows // WORLD)
                self.assertFalse(ok)

    def test_short_prefix_is_not_shared(self):
        _, ok = _bounds_balanced([8192 + 16384], [16384])
        self.assertFalse(ok)

    def test_long_prefix_is_shared(self):
        _, ok = _bounds_balanced([114688 + 16384], [16384])
        self.assertTrue(ok)

    def test_even_bounds_on_capped_rows(self):
        seq = torch.tensor([200000])
        bounds = [r * 2048 for r in range(WORLD + 1)]
        self.assertTrue(sparse_attention_balanced(bounds, seq, [16384], TOP_K))

    def test_unknown_lengths_are_not_shared(self):
        bounds = [r * 2048 for r in range(WORLD + 1)]
        self.assertFalse(
            sparse_attention_balanced(bounds, torch.tensor([16384]), [100], TOP_K)
        )

    def test_empty_leading_block_is_not_balanced(self):
        bounds = [0, 0, 2048, 4096, 6144, 8192, 10240, 12288, 16384]
        self.assertFalse(
            sparse_attention_balanced(bounds, torch.tensor([200000]), [16384], TOP_K)
        )


if __name__ == "__main__":
    unittest.main()
