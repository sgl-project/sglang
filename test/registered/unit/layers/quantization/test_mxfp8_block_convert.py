"""CPU tests for MXFP8 UE8M0 scale decoding in mxfp8_block_convert."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import math
import unittest

import torch

from sglang.srt.layers.quantization.mxfp8_block_convert import (
    _ue8m0_to_fp32,
    dequant_mxfp8_2d_to_bf16,
)
from sglang.test.test_utils import CustomTestCase


class TestUe8m0ToFp32(CustomTestCase):
    def test_endpoint_codes(self):
        scale_u8 = torch.tensor([0, 1, 127, 254, 255], dtype=torch.uint8)
        decoded = _ue8m0_to_fp32(scale_u8)
        self.assertEqual(decoded[0].item(), 2.0**-127)
        self.assertEqual(decoded[1].item(), 2.0**-126)
        self.assertEqual(decoded[2].item(), 1.0)
        self.assertEqual(decoded[3].item(), 2.0**127)
        self.assertTrue(math.isnan(decoded[4].item()))

    def test_dequant_endpoint_scales(self):
        weight = torch.full((2, 32), 16.0, dtype=torch.float8_e4m3fn)
        scale_u8 = torch.tensor([[0], [255]], dtype=torch.uint8)
        dequantized = dequant_mxfp8_2d_to_bf16(weight, scale_u8)
        self.assertEqual(dequantized[0, 0].item(), (16.0 * 2.0**-127))
        self.assertTrue(math.isnan(dequantized[1, 0].item()))


if __name__ == "__main__":
    unittest.main()
