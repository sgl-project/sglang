from __future__ import annotations

import itertools
import unittest

import torch

from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import prefill_k_slots
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestDSV41PrefillKSlots(CustomTestCase):
    def setUp(self):
        super().setUp()
        torch.manual_seed(123)
        self.device = torch.device("cuda")

    def _check_slots(self, table, indices, lengths, ratio):
        actual = prefill_k_slots(
            req_to_token=table,
            req_pool_indices=indices,
            seq_lens_cpu=lengths,
            ratio=ratio,
        )
        chunks = [
            table[row, : length // ratio * ratio : ratio]
            for row, length in zip(indices.tolist(), lengths, strict=True)
        ]
        slots = torch.cat(chunks) if chunks else table.new_empty(0)
        torch.testing.assert_close(actual, slots.long() // ratio, rtol=0, atol=0)

    def test_ratios_and_dtypes(self):
        dtypes = (torch.int32, torch.int64)
        for table_dtype in dtypes:
            table = torch.randint(
                0, 2_000_000, (48, 8192), dtype=table_dtype, device=self.device
            )
            for idx_dtype, ratio, lengths in itertools.product(
                dtypes,
                (1, 2, 4),
                ([1, 2, 3], [0, 17, 1024, 1025, 4097, 0, 63], [4096] * 16),
            ):
                with self.subTest(
                    table=table_dtype, index=idx_dtype, ratio=ratio, lengths=lengths
                ):
                    indices = torch.randperm(48, dtype=idx_dtype, device=self.device)[
                        : len(lengths)
                    ]
                    self._check_slots(table, indices, lengths, ratio)

    def test_empty_output(self):
        table = torch.empty(3, 4, dtype=torch.int32, device=self.device)
        for lengths in ([], [0, 0, 0]):
            with self.subTest(lengths=lengths):
                indices = torch.arange(len(lengths), device=self.device)
                self._check_slots(table, indices, lengths, 1)

    def test_strided_row_table_and_negative_values(self):
        backing = torch.randint(
            -100, 1000, (16, 4096), dtype=torch.int32, device=self.device
        )
        indices = torch.tensor([3, 11, 0, 7], dtype=torch.int32, device=self.device)
        for ratio in (1, 2, 3, 4):
            with self.subTest(ratio=ratio):
                self._check_slots(
                    backing[:, :2048], indices, [1500, 7, 2048, 513], ratio
                )

    def test_peak_allocation_tracks_output(self):
        kwargs = dict(
            req_to_token=torch.randint(
                0, 1_000_000, (32, 32768), dtype=torch.int32, device=self.device
            ),
            req_pool_indices=torch.arange(16, dtype=torch.int32, device=self.device),
            seq_lens_cpu=[32768] * 16,
            ratio=1,
        )
        prefill_k_slots(**kwargs)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(self.device)
        base = torch.cuda.memory_allocated(self.device)
        out = prefill_k_slots(**kwargs)
        torch.cuda.synchronize()
        peak_delta = torch.cuda.max_memory_allocated(self.device) - base
        # Allow allocator rounding but no extra per-column int64 tensor.
        self.assertLess(peak_delta, int(out.nbytes * 1.25))


if __name__ == "__main__":
    unittest.main()
