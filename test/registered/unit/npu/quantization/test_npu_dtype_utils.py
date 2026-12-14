"""Unit tests for sglang.srt.hardware_backend.npu.quantization.dtype_utils."""

import sys
import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.quantization import dtype_utils as du
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class TestFloat8Resolution(CustomTestCase):
    def test_reads_torch_attribute(self):
        sentinel = object()
        with patch.object(torch, "float8_e8m0fnu", sentinel, create=True):
            self.assertIs(du._get_float8_e8m0fnu_dtype(), sentinel)

    def test_missing_torch_attribute_returns_none(self):
        with patch.object(torch, "float8_e8m0fnu", None, create=True):
            self.assertIsNone(du._get_float8_e8m0fnu_dtype())


class TestFloat4Resolution(CustomTestCase):
    def _torch_npu(self, dtype):
        module = types.ModuleType("torch_npu")
        setattr(module, "float4_e2m1fn_x2", dtype)
        return module

    def test_prefers_torch_npu_dtype(self):
        sentinel = object()
        with (
            patch("sglang.srt.utils.is_npu", return_value=True),
            patch.dict(sys.modules, {"torch_npu": self._torch_npu(sentinel)}),
        ):
            self.assertIs(du._get_float4_e2m1fn_x2_dtype(), sentinel)

    def test_falls_back_to_torch_when_npu_lacks_dtype(self):
        sentinel = object()
        with (
            patch("sglang.srt.utils.is_npu", return_value=True),
            patch.dict(sys.modules, {"torch_npu": self._torch_npu(None)}),
            patch.object(torch, "float4_e2m1fn_x2", sentinel, create=True),
        ):
            self.assertIs(du._get_float4_e2m1fn_x2_dtype(), sentinel)

    def test_non_npu_uses_torch_dtype(self):
        sentinel = object()
        with (
            patch("sglang.srt.utils.is_npu", return_value=False),
            patch.object(torch, "float4_e2m1fn_x2", sentinel, create=True),
        ):
            self.assertIs(du._get_float4_e2m1fn_x2_dtype(), sentinel)

    def test_both_missing_returns_none(self):
        with (
            patch("sglang.srt.utils.is_npu", return_value=False),
            patch.object(torch, "float4_e2m1fn_x2", None, create=True),
        ):
            self.assertIsNone(du._get_float4_e2m1fn_x2_dtype())


class TestRequireE8M0(CustomTestCase):
    def setUp(self):
        du._E8M0_DTYPE = None
        self.addCleanup(setattr, du, "_E8M0_DTYPE", None)

    def test_prefers_torch_npu_and_caches(self):
        sentinel = object()
        module = types.ModuleType("torch_npu")
        setattr(module, "float8_e8m0fnu", sentinel)
        with (
            patch("sglang.srt.utils.is_npu", return_value=True),
            patch.dict(sys.modules, {"torch_npu": module}),
        ):
            self.assertIs(du._require_e8m0_dtype(), sentinel)
        # Second call uses the cached value even outside the NPU patch context.
        self.assertIs(du._require_e8m0_dtype(), sentinel)

    def test_falls_back_to_torch(self):
        sentinel = object()
        with (
            patch("sglang.srt.utils.is_npu", return_value=False),
            patch.object(torch, "float8_e8m0fnu", sentinel, create=True),
        ):
            self.assertIs(du._require_e8m0_dtype(), sentinel)

    def test_missing_dtype_raises(self):
        with (
            patch("sglang.srt.utils.is_npu", return_value=False),
            patch.object(torch, "float8_e8m0fnu", None, create=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "float8_e8m0fnu dtype not found"):
                du._require_e8m0_dtype()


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
