"""GPU unit tests for fused chunked DeepSeek-V4.1 prefill_k_slots."""

from __future__ import annotations

import itertools
import unittest

import torch

from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import prefill_k_slots
from sglang.srt.utils.device import async_h2d
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


def _reference_prefill_k_slots(
    *,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens_cpu: list[int],
    ratio: int,
) -> torch.Tensor:
    device = req_pool_indices.device
    lens_per_request = [s // ratio for s in seq_lens_cpu]
    columns = sum(lens_per_request)
    if columns == 0:
        return torch.empty(0, dtype=torch.int64, device=device)
    starts = list(itertools.accumulate(lens_per_request, initial=0))[:-1]
    lens = async_h2d(lens_per_request, dtype=torch.int64, device=device)
    starts_dev = async_h2d(starts, dtype=torch.int64, device=device)
    request = torch.repeat_interleave(
        torch.arange(len(lens_per_request), device=device), lens, output_size=columns
    )
    position = torch.arange(columns, device=device) - starts_dev[request]
    pool_rows = req_pool_indices.to(torch.int64)[request]
    return req_to_token[pool_rows, position * ratio].to(torch.int64) // ratio


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestDSV41PrefillKSlots(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.device = torch.device("cuda")

    def test_exact_parity_across_ratios_dtypes_and_shapes(self):
        max_reqs, max_seq = 48, 8192
        for r2t_dtype in (torch.int32, torch.int64):
            req_to_token = torch.randint(
                0, 2_000_000, (max_reqs, max_seq), dtype=r2t_dtype, device=self.device
            )
            for idx_dtype in (torch.int32, torch.int64):
                for ratio in (1, 2, 4):
                    for seq_lens in (
                        [],
                        [0, 0, 0],
                        [1, 2, 3],
                        [0, 17, 1024, 1025, 4097, 0, 63],
                        [4096] * 16,
                    ):
                        req_pool_indices = torch.randperm(
                            max_reqs, dtype=idx_dtype, device=self.device
                        )[: len(seq_lens)]
                        got = prefill_k_slots(
                            req_to_token=req_to_token,
                            req_pool_indices=req_pool_indices,
                            seq_lens_cpu=seq_lens,
                            ratio=ratio,
                        )
                        ref = _reference_prefill_k_slots(
                            req_to_token=req_to_token,
                            req_pool_indices=req_pool_indices,
                            seq_lens_cpu=seq_lens,
                            ratio=ratio,
                        )
                        self.assertEqual(got.dtype, torch.int64)
                        self.assertTrue(
                            torch.equal(got, ref),
                            f"Mismatch for r2t={r2t_dtype}, idx={idx_dtype}, ratio={ratio}, seq_lens={seq_lens}",
                        )

    def test_strided_row_table_and_negative_values(self):
        # Stride(0) > shape(1) (sliced table) and negative sentinel entries
        backing = torch.randint(
            -100, 1000, (16, 4096), dtype=torch.int32, device=self.device
        )
        req_to_token = backing[:, :2048]
        req_pool_indices = torch.tensor(
            [3, 11, 0, 7], dtype=torch.int32, device=self.device
        )
        seq_lens = [1500, 7, 2048, 513]
        for ratio in (1, 2, 3, 4):
            got = prefill_k_slots(
                req_to_token=req_to_token,
                req_pool_indices=req_pool_indices,
                seq_lens_cpu=seq_lens,
                ratio=ratio,
            )
            ref = _reference_prefill_k_slots(
                req_to_token=req_to_token,
                req_pool_indices=req_pool_indices,
                seq_lens_cpu=seq_lens,
                ratio=ratio,
            )
            self.assertTrue(torch.equal(got, ref))

    def test_zero_large_intermediate_allocation(self):
        # Under high prefix hit (16 x 32K = 512K columns, 4 MB output), peak allocation
        # must stay near output size rather than allocating ~20 MB of int64 intermediates.
        req_to_token = torch.randint(
            0, 1_000_000, (32, 32768), dtype=torch.int32, device=self.device
        )
        req_pool_indices = torch.arange(16, dtype=torch.int32, device=self.device)
        seq_lens = [32768] * 16
        # Warm up Triton compilation first
        _ = prefill_k_slots(
            req_to_token=req_to_token,
            req_pool_indices=req_pool_indices,
            seq_lens_cpu=seq_lens,
            ratio=1,
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(self.device)
        base = torch.cuda.memory_allocated(self.device)
        out = prefill_k_slots(
            req_to_token=req_to_token,
            req_pool_indices=req_pool_indices,
            seq_lens_cpu=seq_lens,
            ratio=1,
        )
        torch.cuda.synchronize()
        peak_delta = torch.cuda.max_memory_allocated(self.device) - base
        # Output is 4 MiB; metadata is 256 B. Allow small allocator rounding margin (< 1.25x output).
        self.assertLess(peak_delta, int(out.nbytes * 1.25))


if __name__ == "__main__":
    unittest.main()
