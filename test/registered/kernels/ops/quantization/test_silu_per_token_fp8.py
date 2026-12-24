"""Unit tests for fused SwiGLU + per-token dynamic FP8 quantization."""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

import unittest

import torch

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.kernels.ops.quantization.silu_per_token_fp8 import (
    _supports_cluster4,
    silu_and_mul_per_token_quant_fp8,
)
from sglang.srt.layers.activation import SiluAndMul
from sglang.test.test_utils import CustomTestCase


def _has_fp8_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)


class TestSiluPerTokenFp8(CustomTestCase):
    @unittest.skipUnless(_has_fp8_cuda(), "FP8 E4M3 requires SM89+ CUDA GPU")
    def test_matches_unfused_silu_and_per_token_quant_exact(self):
        act_fn = SiluAndMul()
        cta_modes = (1, 2, 4) if _supports_cluster4() else (1,)
        for k in (256, 8192, 28672):
            for m in (0, 1, 16, 32, 50, 64, 100, 128):
                if k == 256 and m > 64:
                    continue
                torch.manual_seed(123 + m + k)
                gate_up = (
                    torch.randn(m, 2 * k, dtype=torch.bfloat16, device="cuda") * 2.0
                )
                if m == 0:
                    q, s = silu_and_mul_per_token_quant_fp8(gate_up)
                    self.assertEqual(q.shape, (0, k))
                    self.assertEqual(s.shape, (0, 1))
                    continue

                ref_q, ref_s = sglang_per_token_quant_fp8(act_fn(gate_up))
                for ctas in cta_modes:
                    got_q, got_s = silu_and_mul_per_token_quant_fp8(
                        gate_up, ctas_per_row=ctas
                    )
                    self.assertTrue(
                        torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8)),
                        f"FP8 byte mismatch at m={m}, k={k}, ctas={ctas}",
                    )
                    self.assertTrue(
                        torch.equal(got_s, ref_s),
                        f"Scale mismatch at m={m}, k={k}, ctas={ctas}",
                    )

    @unittest.skipUnless(_has_fp8_cuda(), "FP8 E4M3 requires SM89+ CUDA GPU")
    def test_zeros_extremes_and_cuda_graph(self):
        act_fn = SiluAndMul()
        k = 28672
        gate_up = torch.zeros(32, 2 * k, dtype=torch.bfloat16, device="cuda")
        gate_up[1] = 1e-4
        gate_up[2] = -30.0
        gate_up[3] = torch.randn(2 * k, dtype=torch.bfloat16, device="cuda") * 50.0

        ref_q, ref_s = sglang_per_token_quant_fp8(act_fn(gate_up))
        got_q, got_s = silu_and_mul_per_token_quant_fp8(gate_up)
        # Non-zero rows match sglang_per_token_quant_fp8 byte-for-byte; all-zero rows
        # cleanly emit zero (scale=0, q=0) without dividing by zero.
        self.assertTrue(
            torch.equal(got_q[1:4].view(torch.uint8), ref_q[1:4].view(torch.uint8))
        )
        self.assertTrue(torch.all(got_q[0].view(torch.uint8) == 0))
        self.assertTrue(torch.all(got_q[4:].view(torch.uint8) == 0))
        self.assertTrue(torch.equal(got_s, ref_s))

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_q, cg_s = silu_and_mul_per_token_quant_fp8(gate_up)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(cg_q.view(torch.uint8), got_q.view(torch.uint8)))
        self.assertTrue(torch.equal(cg_s, got_s))


if __name__ == "__main__":
    unittest.main()
