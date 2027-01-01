"""Unit tests for sglang.srt.hardware_backend.npu.quantization.dtype_utils."""

import unittest

import torch

from sglang.srt.hardware_backend.npu.quantization import dtype_utils as du
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class TestDecodeMxfpScale(CustomTestCase):
    def test_integer_like_values_are_used_as_bytes(self):
        scale = torch.tensor([0.0, 128.0, 255.0])
        decoded = du._decode_fp32_mxfp_scale(scale)
        self.assertEqual(decoded.dtype, torch.uint8)
        self.assertTrue(
            torch.equal(decoded, torch.tensor([0, 128, 255], dtype=torch.uint8))
        )

    def test_power_of_two_values_use_exponent_field(self):
        scale = torch.tensor([1.0, 2.0, 0.5])
        decoded = du._decode_fp32_mxfp_scale(scale)
        self.assertTrue(
            torch.equal(decoded, torch.tensor([127, 128, 126], dtype=torch.uint8))
        )

    def test_non_integer_non_power_values_use_exponent(self):
        decoded = du._decode_fp32_mxfp_scale(torch.tensor([3.5]))
        bits = torch.tensor([3.5]).view(torch.int32)
        expected = ((bits >> 23) & 0xFF).to(torch.uint8)
        self.assertTrue(torch.equal(decoded, expected))


class TestDequantE4M3(CustomTestCase):
    def test_known_values(self):
        payload = torch.tensor([0x00, 0x38, 0xB8, 0x01], dtype=torch.uint8)
        decoded = du._dequant_e4m3fn_to_float32(payload)
        expected = torch.tensor([0.0, 1.0, -1.0, 1.0 / 512.0])
        self.assertTrue(torch.allclose(decoded, expected))

    def test_max_finite_value(self):
        decoded = du._dequant_e4m3fn_to_float32(torch.tensor([0x7E], dtype=torch.uint8))
        self.assertAlmostEqual(decoded.item(), 448.0)

    def test_nan_pattern(self):
        decoded = du._dequant_e4m3fn_to_float32(torch.tensor([0x7F], dtype=torch.uint8))
        self.assertTrue(torch.isnan(decoded).item())


if __name__ == "__main__":
    unittest.main()
