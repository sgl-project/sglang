"""Check that the runner delegates clipped INT8 SwiGLU to the fused operator."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.moe.activation import NPUSwigluDeepEPKernel
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=1, suite="extra-a-test-npu")


class TestClippedSwigluQuant(unittest.TestCase):
    def test_passes_unmodified_input_and_limit_to_fused_operator(self):
        x = torch.tensor([[8.0, -8.0, -4.0, 4.0]], dtype=torch.bfloat16)
        counts = torch.tensor([1], dtype=torch.int64)
        original = x.clone()
        out = torch.zeros((1, 2), dtype=torch.int8)
        scale = torch.ones(1, dtype=torch.float32)

        with patch(
            "sgl_kernel_npu.operators.activation.swiglu_quant",
            return_value=(out, scale),
        ) as kernel:
            activation = NPUSwigluDeepEPKernel(swiglu_limit=2.5)
            quantized, per_token_scale = activation._apply_activation(
                x, counts, group_list_type=1
            )

        kernel.assert_called_once_with(
            x, counts, 1, need_quant=True, do_limit=True, limit=2.5
        )
        torch.testing.assert_close(x, original, rtol=0, atol=0)
        self.assertIs(quantized, out)
        self.assertIs(per_token_scale, scale)


if __name__ == "__main__":
    unittest.main()
