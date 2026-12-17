# SPDX-License-Identifier: Apache-2.0
"""Check the FP32 epilogue and its single BF16 store on CUDA."""

import unittest

import torch

from sglang.kernels.ops.diffusion import apply_rms_weight_bf16
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestSanaWMRMSWeight(CustomTestCase):
    def test_weighted_reciprocal_rms(self):
        generator = torch.Generator(device="cuda").manual_seed(42)
        x = torch.randn(2, 3, 2240, device="cuda", generator=generator)
        rstd = (x.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        w = torch.randn(2240, device="cuda", generator=generator)
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(weight_dtype=dtype):
                weight = w.to(dtype)
                expected = (x * rstd * weight.float()).bfloat16()
                actual = apply_rms_weight_bf16(x, rstd, weight)
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(actual, expected))

    def test_rejects_invalid_statistics(self):
        x = torch.ones(1, 3, 2240, device="cuda", dtype=torch.float32)
        weight = torch.ones(2240, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "reciprocal RMS"):
            apply_rms_weight_bf16(x, x[:, 0, 0], weight)


if __name__ == "__main__":
    unittest.main()
