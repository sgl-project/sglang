"""Load-time MXFP4 quantization against the MXFP4 dequantizer."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

from sglang.srt.layers.quantization.mxfp4 import (  # noqa: E402
    _dequant_mxfp4_to_bf16_torch,
    quantize_to_mxfp4,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestQuantizeToMxfp4(CustomTestCase):
    def test_round_trip_error_is_within_half_a_step(self):
        generator = torch.Generator().manual_seed(0)
        # Rows of very different magnitude, so blocks land on different scales.
        row_magnitude = torch.logspace(-4, 2, 16).unsqueeze(-1)
        weight = (torch.randn(16, 256, generator=generator) * row_magnitude).to(
            torch.bfloat16
        )
        weight[0, :32] = 0

        packed, scale = quantize_to_mxfp4(weight)
        dequantized = _dequant_mxfp4_to_bf16_torch(packed, scale).float()

        self.assertEqual(packed.shape, (16, 128))
        self.assertEqual(scale.shape, (16, 8))
        block_scale = torch.ldexp(torch.ones(()), scale.int() - 127).unsqueeze(-1)
        blocks = weight.float().reshape(16, 8, 32)
        error_in_steps = (dequantized.reshape(16, 8, 32) - blocks).abs() / block_scale
        # E2M1's widest gap is 2 (between 4 and 6), and nothing is clipped.
        self.assertLessEqual(error_in_steps.max().item(), 1.0)
        # The scale is the smallest one that fits: the largest magnitude of a
        # nonzero block maps above 3, half of E2M1's maximum.
        largest = blocks.abs().amax(dim=-1, keepdim=True) / block_scale
        self.assertGreater(largest[largest > 0].min().item(), 3.0)
        self.assertTrue(torch.all(dequantized[0, :32] == 0))

    def test_packs_element_pairs_low_nibble_first(self):
        weight = torch.zeros(1, 32)
        # Codes: 6.0 -> 7, -0.5 -> 1 with the sign bit.
        weight[0, 0], weight[0, 1] = 6.0, -0.5

        packed, scale = quantize_to_mxfp4(weight)

        self.assertEqual(packed[0, 0].item(), 7 | ((8 | 1) << 4))
        self.assertEqual(scale[0, 0].item(), 127)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
