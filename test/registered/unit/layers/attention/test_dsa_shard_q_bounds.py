import unittest
from bisect import bisect_right
from itertools import accumulate

import torch

from sglang.srt.layers.attention.dsa.utils import (
    kv_balanced_row_bounds,
    sparse_attention_balanced,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TOP_K, WORLD = 2048, 8


def _bounds_balanced(seq_lens, extend_lens):
    seq = torch.tensor(seq_lens)
    rows = sum(extend_lens)
    bounds = kv_balanced_row_bounds(seq, extend_lens, rows, WORLD)
    return bounds, sparse_attention_balanced(bounds, seq, extend_lens, TOP_K)


class TestDsaShardQBounds(CustomTestCase):
    def test_bounds_match_explicit_row_costs(self):
        cases = [
            ([32768 + 117], [117], 8),
            ([9, 32, 128, 7], [0, 5, 17, 0], 8),
            ([0, 5], [6, 7], 4),
            ([1048576, 16384], [32768, 512], 8),
            ([32, 33, 34, 35], [1, 1, 1, 1], 4),
        ]
        for lengths, extend_lens, parts in cases:
            with self.subTest(lengths=lengths, extend_lens=extend_lens, parts=parts):
                num_rows = sum(extend_lens)
                # Exact cost-boundary hits and zero-length requests must follow
                # searchsorted(right=True), including final nonempty-rank clamping.
                costs = list(
                    accumulate(
                        max(length - ext + pos + 1, 1)
                        for length, ext in zip(lengths, extend_lens)
                        for pos in range(ext)
                    )
                )
                expected = [0]
                for rank in range(1, parts):
                    cut = bisect_right(costs, costs[-1] * rank // parts)
                    expected.append(
                        min(max(cut, expected[-1] + 1), num_rows - (parts - rank))
                    )
                expected.append(num_rows)
                self.assertEqual(
                    kv_balanced_row_bounds(
                        torch.tensor(lengths, dtype=torch.int32),
                        extend_lens,
                        num_rows,
                        parts,
                    ),
                    expected,
                )

    def test_bounds_keep_even_fallback_for_unknown_lengths(self):
        self.assertEqual(
            kv_balanced_row_bounds(torch.tensor([128, 256]), [32], 64, 4),
            [0, 16, 32, 48, 64],
        )

    def test_sparse_balance_matches_explicit_row_costs(self):
        cases = [
            ([32768 + 117], [117], [0, 1, 8, 32, 64, 117], 8),
            ([9, 32, 128, 7], [0, 5, 17, 0], [0, 1, 5, 6, 17, 22], 4),
            ([0, 5], [6, 7], [0, 6, 7, 13], 2),
            ([1048576, 16384], [32768, 512], [0, 1, 512, 32768, 33280], 2048),
            ([32, 33, 34, 35], [1, 1, 1, 1], [0, 1, 2, 3, 4], 1),
            ([9, 32, 128, 7], [0, 5, 17, 0], [0, 1, 5, 22], 0),
            ([9, 32, 128, 7], [0, 5, 17, 0], [0, 1, 5, 22], -2),
            ([0, 0], [0, 0], [0, 0, 0], 2048),
        ]
        for lengths, extend_lens, bounds, top_k in cases:
            row_costs = [
                top_k + min(max(length - ext + pos + 1, 1), top_k)
                for length, ext in zip(lengths, extend_lens)
                for pos in range(ext)
            ]
            cumulative = [0, *accumulate(row_costs)]
            block = [
                cumulative[right] - cumulative[left]
                for left, right in zip(bounds, bounds[1:])
            ]
            for tolerance in (0.5, 1.0, 1.1, 2.0):
                with self.subTest(
                    lengths=lengths,
                    extend_lens=extend_lens,
                    bounds=bounds,
                    top_k=top_k,
                    tolerance=tolerance,
                ):
                    expected = (
                        max(block) * (len(bounds) - 1) <= tolerance * cumulative[-1]
                    )
                    self.assertEqual(
                        sparse_attention_balanced(
                            bounds,
                            torch.tensor(lengths, dtype=torch.int32),
                            extend_lens,
                            top_k,
                            tolerance,
                        ),
                        expected,
                    )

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
