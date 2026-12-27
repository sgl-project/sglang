"""Hopper small-M bf16 GEMM against an fp64 reference, in one CTA column and split over K."""

import unittest

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@unittest.skipIf(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    "requires an SM90 GPU",
)
class TestHopperSmallMGemm(CustomTestCase):
    def _check(self, m, n, k, gated):
        from sglang.kernels.ops.gemm import hopper_small_m_gemm as ops

        self.assertTrue(ops.can_use_hopper_small_m_gemm(n, k, gated=gated))
        torch.manual_seed(m)
        x = torch.randn(m, k, device="cuda").bfloat16()
        w = (torch.randn(n, k, device="cuda") * 0.02).bfloat16()
        exact = x.double() @ w.double().T
        if gated:
            gate, up = exact.chunk(2, dim=-1)
            exact = F.silu(gate) * up
            out = ops.hopper_small_m_swiglu_gemm(x, w)
        else:
            out = ops.hopper_small_m_gemm(x, w)
        self.assertEqual(out.shape, exact.shape)
        # One bf16 rounding is at most 2^-8 of the value. The rest covers fp32 accumulation.
        bound = exact.abs() * 2.0**-8 + 2e-5
        self.assertTrue(bool(((out.double() - exact).abs() <= bound).all()), (m, n, k))
        # A second rounding on the way changes at least a fifth of the outputs.
        self.assertGreater(
            float((out == exact.bfloat16()).double().mean()), 0.99, (m, n, k)
        )

    def test_shapes_and_rows(self):
        for n, k, gated in (
            (10240, 2048, False),
            (16384, 2048, True),
            (2048, 8192, False),
            (2048, 4096, False),
            (2048, 1024, False),
        ):
            for m in (1, 50, 64):
                self._check(m, n, k, gated)


if __name__ == "__main__":
    unittest.main()
