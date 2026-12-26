"""Without a tuned config, the block-FP8 Triton matmul picks its tile from M.
Rows must not depend on the tile: each output element accumulates K in the
same order whatever M is, which batch-invariant serving relies on."""

import unittest

import torch

from sglang.kernels.ops.gemm.fp8_kernel import (
    get_w8a8_block_fp8_configs,
    w8a8_block_fp8_matmul_triton,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

BLOCK = [128, 128]
# No tuned config file exists for this shape, so the default path is taken.
# N is not a multiple of the weight block, so N tiles narrower than the block
# straddle a partial weight-scale block.
N, K = 320, 1024
# The small-M tile ends at 64 rows; 65 rows take the 64x128 tile.
LARGE_M = 65
SMALL_MS = (1, 2, 3, 16, 17, 32, 33, 64)


def _random_inputs(m: int, n: int, k: int, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn(m, k, device="cuda", generator=gen).to(torch.float8_e4m3fn)
    b = torch.randn(n, k, device="cuda", generator=gen).to(torch.float8_e4m3fn)
    a_s = torch.rand(m, k // BLOCK[1], device="cuda", generator=gen) + 0.5
    b_s = (
        torch.rand(
            (n + BLOCK[0] - 1) // BLOCK[0], k // BLOCK[1], device="cuda", generator=gen
        )
        + 0.5
    )
    return a, b, a_s, b_s


def _reference(a, b, a_s, b_s):
    a_deq = a.float() * a_s.repeat_interleave(BLOCK[1], dim=1)
    b_s_full = b_s.repeat_interleave(BLOCK[0], dim=0)[: b.shape[0]]
    b_deq = b.float() * b_s_full.repeat_interleave(BLOCK[1], dim=1)
    return a_deq @ b_deq.t()


class TestBlockFp8MatmulDefaultConfig(CustomTestCase):
    def setUp(self):
        self.assertIsNone(get_w8a8_block_fp8_configs(N, K, BLOCK[0], BLOCK[1]))

    def test_small_m_rows_match_large_m_rows_bitwise(self):
        a, b, a_s, b_s = _random_inputs(LARGE_M, N, K, seed=0)
        full = w8a8_block_fp8_matmul_triton(
            A=a, B=b, As=a_s, Bs=b_s, block_size=BLOCK, output_dtype=torch.bfloat16
        )
        for m in SMALL_MS:
            with self.subTest(m=m):
                out = w8a8_block_fp8_matmul_triton(
                    A=a[:m].contiguous(),
                    B=b,
                    As=a_s[:m].contiguous(),
                    Bs=b_s,
                    block_size=BLOCK,
                    output_dtype=torch.bfloat16,
                )
                self.assertTrue(torch.equal(out, full[:m]))

    def test_small_m_matches_reference(self):
        for m in SMALL_MS:
            with self.subTest(m=m):
                a, b, a_s, b_s = _random_inputs(m, N, K, seed=m)
                out = w8a8_block_fp8_matmul_triton(
                    A=a,
                    B=b,
                    As=a_s,
                    Bs=b_s,
                    block_size=BLOCK,
                    output_dtype=torch.float32,
                )
                # Outputs are O(30); a wrong weight-scale block is off by O(1)
                torch.testing.assert_close(
                    out, _reference(a, b, a_s, b_s), rtol=1e-2, atol=1e-1
                )


if __name__ == "__main__":
    unittest.main()
