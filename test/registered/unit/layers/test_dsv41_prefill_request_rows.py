import itertools
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import _request_rows
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def extend(pool_indices, seq_lens, rows, ratio):
    """An extend batch: each request's rows are contiguous and end at its newest token."""
    positions = torch.cat(
        [torch.arange(s - n, s) for s, n in zip(seq_lens, rows)]
    ).long()
    req = torch.repeat_interleave(torch.tensor(pool_indices), torch.tensor(rows))
    inputs = SimpleNamespace(
        req_rows=req,
        req_pool_indices=torch.tensor(pool_indices),
        rows_per_request=list(rows),
        seq_lens_cpu=list(seq_lens),
        compress_ratio=ratio,
        rows_grouped=True,
    )
    k_starts = list(itertools.accumulate((s // ratio for s in seq_lens), initial=0))
    return inputs, req, (positions + 1) // ratio, k_starts


def collect(inputs, req, compress_lens, k_starts):
    return [
        (k_start, tok.tolist(), lens.tolist(), lc)
        for k_start, tok, lens, lc in _request_rows(
            inputs, req, compress_lens, k_starts
        )
    ]


class TestPrefillRequestRows(CustomTestCase):
    def test_host_lengths_match_the_device_read(self):
        cases = [
            ([7, 2, 5], [10, 4, 33], [3, 0, 5], 4),
            ([0], [300_000], [207], 4),
            ([3, 1, 4, 2], [2, 9, 17, 64], [2, 9, 1, 64], 1),
            ([6, 8], [3, 130], [1, 128], 2),
        ]
        for pool_indices, seq_lens, rows, ratio in cases:
            with self.subTest(seq_lens=seq_lens, rows=rows, ratio=ratio):
                inputs, req, compress_lens, k_starts = extend(
                    pool_indices, seq_lens, rows, ratio
                )
                fast = collect(inputs, req, compress_lens, k_starts)
                inputs.rows_grouped = False  # forces the device read
                self.assertEqual(fast, collect(inputs, req, compress_lens, k_starts))
                self.assertEqual(len(fast), sum(n > 0 for n in rows))

    def test_prefill_cp_rows_are_read_back(self):
        # Under prefill CP a rank holds part of each request's positions, not
        # always its newest one, and req_rows is None: the width is read back.
        ratio, seq_lens = 2, [12, 20]
        positions = torch.tensor([0, 1, 2, 3, 8, 9, 10, 11]).long()
        req = torch.tensor([4, 4, 4, 4, 9, 9, 9, 9])
        inputs = SimpleNamespace(
            req_rows=None,
            req_pool_indices=torch.tensor([4, 9]),
            rows_per_request=[4, 4],
            seq_lens_cpu=seq_lens,
            compress_ratio=ratio,
            rows_grouped=False,
        )
        got = collect(inputs, req, (positions + 1) // ratio, [0, 6])
        self.assertEqual(
            got,
            [(0, [0, 1, 2, 3], [0, 1, 1, 2], 2), (6, [4, 5, 6, 7], [4, 5, 5, 6], 6)],
        )
        self.assertNotEqual([lc for *_, lc in got], [s // ratio for s in seq_lens])

    def test_ungrouped_rows_are_read_back(self):
        # Rows given in another order than req_pool_indices, with counts that
        # still add up, keep each row with its own request's K columns.
        ratio, seq_lens = 2, [20, 0, 20]
        req = torch.tensor([7, 5, 7])
        positions = torch.tensor([12, 8, 14]).long()
        inputs = SimpleNamespace(
            req_rows=req,
            req_pool_indices=torch.tensor([5, 2, 7]),
            rows_per_request=[1, 0, 2],
            seq_lens_cpu=seq_lens,
            compress_ratio=ratio,
            rows_grouped=False,
        )
        got = collect(inputs, req, (positions + 1) // ratio, [0, 10, 10])
        self.assertEqual(
            got,
            [(10, [0, 2], [6, 7], 7), (0, [1], [4], 4), (10, [0, 2], [6, 7], 7)],
        )


if __name__ == "__main__":
    unittest.main()
