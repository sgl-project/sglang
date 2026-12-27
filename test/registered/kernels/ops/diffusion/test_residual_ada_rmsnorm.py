"""Gated residual update plus modulated RMS norm against fp64."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipIf(not torch.cuda.is_available(), "requires CUDA")
class TestResidualAdaRmsNorm(CustomTestCase):
    def test_against_fp64(self):
        from sglang.kernels.ops.diffusion import residual_ada_rmsnorm

        rows, width, eps = 50, 2048, 1e-6
        torch.manual_seed(0)
        hidden = torch.randn(rows, width, device="cuda") * 3
        branch = torch.randn(rows, width, device="cuda").bfloat16()
        gate, gain, shift = torch.randn(3, width, device="cuda")
        for residual, dtype in ((True, torch.bfloat16), (False, torch.float32)):
            state = hidden.clone()
            want = hidden.double()
            extra = ()
            if residual:
                want = want + branch.double() * gate.double()
                extra = (branch, gate)
            out = residual_ada_rmsnorm(state, gain, shift, eps, *extra, out_dtype=dtype)
            self.assertLess(float((state.double() - want).abs().max()), 1e-5)
            inv = torch.rsqrt(want.pow(2).mean(-1, keepdim=True) + eps)
            exact = want * inv * gain.double() + shift.double()
            # One bf16 rounding is at most 2^-8 of the value.
            bound = exact.abs() * (2.0**-8 if dtype == torch.bfloat16 else 0.0) + 1e-5
            self.assertTrue(bool(((out.double() - exact).abs() <= bound).all()))


if __name__ == "__main__":
    unittest.main()
