import unittest

import torch

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.kernels.ops.quantization.silu_per_token_fp8 import (
    _supports_cluster4,
    silu_and_mul_per_token_quant_fp8,
)
from sglang.srt.layers.activation import SiluAndMul
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9),
    "FP8 E4M3 requires CUDA SM89+",
)
class TestSiluPerTokenFp8(CustomTestCase):
    def test_matches_unfused_quantization(self):
        act_fn = SiluAndMul()
        cta_modes = (1, 2, 4) if _supports_cluster4() else (1,)
        for k, rows in (
            (256, (0, 1, 16)),
            (8192, (1, 64, 65)),
            (28672, (1, 50, 128)),
        ):
            for m in rows:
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
                    with self.subTest(m=m, k=k, ctas=ctas):
                        q, scale = silu_and_mul_per_token_quant_fp8(
                            gate_up, ctas_per_row=ctas
                        )
                        torch.testing.assert_close(
                            q.view(torch.uint8), ref_q.view(torch.uint8)
                        )
                        torch.testing.assert_close(scale, ref_s, rtol=0, atol=0)

    def test_zeros_extremes_and_cuda_graph(self):
        torch.manual_seed(0)
        act_fn = SiluAndMul()
        k = 28672
        gate_up = torch.zeros(32, 2 * k, dtype=torch.bfloat16, device="cuda")
        gate_up[1] = 1e-4
        gate_up[2] = -30.0
        gate_up[3] = torch.randn(2 * k, dtype=torch.bfloat16, device="cuda") * 50.0

        ref_q, ref_s = sglang_per_token_quant_fp8(act_fn(gate_up))
        got_q, got_s = silu_and_mul_per_token_quant_fp8(gate_up)
        # Zero rows must produce zero bytes even when the scale is zero.
        self.assertTrue(
            torch.equal(got_q[1:4].view(torch.uint8), ref_q[1:4].view(torch.uint8))
        )
        self.assertTrue(torch.all(got_q[0].view(torch.uint8) == 0))
        self.assertTrue(torch.all(got_q[4:].view(torch.uint8) == 0))
        self.assertTrue(torch.equal(got_s, ref_s))

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_q, cg_s = silu_and_mul_per_token_quant_fp8(gate_up)
        gate_up[3].neg_()
        g.replay()
        got_q, got_s = silu_and_mul_per_token_quant_fp8(gate_up)
        self.assertTrue(torch.equal(cg_q.view(torch.uint8), got_q.view(torch.uint8)))
        self.assertTrue(torch.equal(cg_s, got_s))


if __name__ == "__main__":
    unittest.main()
