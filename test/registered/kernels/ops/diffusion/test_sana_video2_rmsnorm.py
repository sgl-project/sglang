# SPDX-License-Identifier: Apache-2.0
"""Check the one-pass ordered width-2560 RMSNorm on CUDA."""

import unittest

import torch

from sglang.kernels.ops.diffusion import rmsnorm_cast_after_weight_bitexact
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestSanaVideo2RMSNorm(CustomTestCase):
    def test_one_pass_matches_round_after_weight(self):
        generator = torch.Generator(device="cuda").manual_seed(42)
        w = torch.randn(2560, device="cuda", generator=generator)
        for batch, tokens, eps in ((2, 4290, 1e-5), (1, 4096, 1e-6), (1, 16, 1e-5)):
            x = torch.randn(
                batch, tokens, 2560, device="cuda", generator=generator
            ).bfloat16()
            x32 = x.float()
            rstd = x32.pow(2).mean(-1, keepdim=True).add(eps).rsqrt()
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(tokens=tokens, eps=eps, weight_dtype=dtype):
                    weight = w.to(dtype)
                    expected = (x32 * rstd * weight.float()).bfloat16()
                    actual = rmsnorm_cast_after_weight_bitexact(x, weight, eps)
                    self.assertEqual(actual.dtype, torch.bfloat16)
                    self.assertTrue(torch.equal(actual, expected))

    def test_rejects_other_widths(self):
        x = torch.ones(1, 16, 2240, device="cuda", dtype=torch.bfloat16)
        weight = torch.ones(2240, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "width 2560"):
            rmsnorm_cast_after_weight_bitexact(x, weight)


if __name__ == "__main__":
    unittest.main()
