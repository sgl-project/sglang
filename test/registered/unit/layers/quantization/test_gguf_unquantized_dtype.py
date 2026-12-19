"""Regression: unquantized GGUF matmuls preserve the activation dtype."""

import unittest

import torch
from gguf.constants import GGMLQuantizationType

from sglang.srt.layers.quantization.gguf import fused_mul_mat_gguf
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestGGUFUnquantizedDtype(CustomTestCase):
    def test_bf16_weight_fp32_input(self):
        x = torch.randn(2, 8, dtype=torch.float32)
        weight = torch.randn(16, 8, dtype=torch.bfloat16)
        out = fused_mul_mat_gguf(x, weight, GGMLQuantizationType.BF16)
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(out.shape, (2, 16))
        torch.testing.assert_close(out, x @ weight.to(torch.float32).T)

    def test_fp32_weight_fp16_input(self):
        x = torch.randn(2, 8, dtype=torch.float16)
        weight = torch.randn(16, 8, dtype=torch.float32)
        out = fused_mul_mat_gguf(x, weight, GGMLQuantizationType.F32)
        self.assertEqual(out.dtype, torch.float16)
        torch.testing.assert_close(out, x @ weight.to(torch.float16).T)


if __name__ == "__main__":
    unittest.main()
