"""Check the clamp order and valid grouped rows of the NPU SwiGLU fast path."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.moe import activation as npu_activation
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


class TestClippedSwigluQuant(unittest.TestCase):
    def test_fused_activation_clamps_gate_before_silu(self):
        # Include one zero row and one unused row in a graph-sized buffer.
        width = 2048
        x = torch.zeros((3, 2 * width), device="npu", dtype=torch.bfloat16)
        x[0, :width] = 3
        x[0, width:] = -4
        x[2].fill_(float("nan"))
        counts = torch.tensor([0, 2], device=x.device, dtype=torch.int64)

        activation = npu_activation.NPUSwigluDeepEPKernel(swiglu_limit=2.0)
        with patch.object(
            npu_activation, "_clipped_swiglu_quant", side_effect=AssertionError
        ):
            quantized, scale = activation._apply_activation(
                x, counts, group_list_type=1
            )

        # With gate clamped before SiLU, the first row is -2 * SiLU(2).
        # A clamp after SiLU would produce -4 instead.
        value = -2 * torch.nn.functional.silu(torch.tensor(2.0, device="cpu"))
        expected = torch.stack(
            (value.expand(width), torch.zeros(width, dtype=torch.float32, device="cpu"))
        )
        dequantized = quantized[:2].float() * scale[:2, None]
        torch.testing.assert_close(dequantized.cpu(), expected, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
