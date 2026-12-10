import os
import unittest
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.layers.quantization.weight_only_fp8 import (
    FP8_WEIGHT_DTYPE,
    WeightOnlyFP8Linear,
    dequantize_rowwise_fp8_weight,
)
from sglang.test.test_utils import CustomTestCase


def _make_linear(device: torch.device) -> WeightOnlyFP8Linear:
    torch.manual_seed(0)
    linear = WeightOnlyFP8Linear(64, 32, bias=True, compute_dtype=torch.bfloat16)
    linear.weight.data = (torch.randn(32, 64, device=device) * 0.1).to(FP8_WEIGHT_DTYPE)
    linear.weight_scale.data = torch.rand(32, device=device, dtype=torch.float32) + 0.5
    linear.bias.data = torch.randn(32, device=device, dtype=torch.bfloat16)
    return linear.to(device)


def _reference(linear: WeightOnlyFP8Linear, x: torch.Tensor) -> torch.Tensor:
    dequant = dequantize_rowwise_fp8_weight(
        linear.weight, linear.weight_scale, torch.bfloat16
    )
    return torch.nn.functional.linear(x, dequant, linear.bias)


class TestWeightOnlyFP8DequantCache(CustomTestCase):
    def test_cpu_forward_stays_fp8(self):
        linear = _make_linear(torch.device("cpu"))
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        reference = _reference(linear, x)
        self.assertTrue(torch.equal(reference, linear(x)))
        self.assertEqual(linear.weight.dtype, FP8_WEIGHT_DTYPE)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_first_forward_promotes_bit_identically(self):
        linear = _make_linear(torch.device("cuda"))
        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        reference = _reference(linear, x)

        out = linear(x)
        self.assertEqual(linear.weight.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(reference, out))
        self.assertTrue(torch.equal(reference, linear(x)))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_promotion_dtype_follows_input_when_unset(self):
        linear = _make_linear(torch.device("cuda"))
        linear.compute_dtype = None
        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        linear(x)
        self.assertEqual(linear.weight.dtype, torch.bfloat16)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_inference_mode_promotion_supports_torch_compile(self):
        linear = _make_linear(torch.device("cuda"))
        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        reference = _reference(linear, x)

        with torch.inference_mode():
            eager_out = linear(x)
        self.assertFalse(linear.weight.is_inference())

        compiled = torch.compile(linear, fullgraph=True)
        with torch.inference_mode():
            compiled_out = compiled(x)
        self.assertTrue(torch.equal(reference, eager_out))
        self.assertTrue(torch.equal(reference, compiled_out))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_env_kill_switch(self):
        linear = _make_linear(torch.device("cuda"))
        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        reference = _reference(linear, x)
        with patch.dict(os.environ, {"SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE": "0"}):
            out = linear(x)
        self.assertEqual(linear.weight.dtype, FP8_WEIGHT_DTYPE)
        self.assertTrue(torch.equal(reference, out))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_low_memory_keeps_fp8(self):
        linear = _make_linear(torch.device("cuda"))
        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        with patch("torch.cuda.mem_get_info", return_value=(0, 0)):
            linear(x)
        self.assertEqual(linear.weight.dtype, FP8_WEIGHT_DTYPE)


def _gfx950() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is not None
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    )


@unittest.skipUnless(_gfx950(), "ROCm rowwise W8A8 path is gfx950-only")
class TestRocmRowwiseW8A8(CustomTestCase):
    def _linear(self, out_features, bias):
        from sglang.multimodal_gen.runtime.layers.quantization.weight_only_fp8 import (
            WeightOnlyFP8Linear,
        )

        linear = WeightOnlyFP8Linear(
            256,
            out_features,
            bias=bias,
            compute_dtype=torch.bfloat16,
            enable_fused_w8a8=True,
        ).cuda()
        with torch.no_grad():
            weight = torch.randn(out_features, 256, device="cuda") / 16
            scale = weight.abs().amax(1) / 448
            linear.weight.copy_((weight / scale[:, None]).to(FP8_WEIGHT_DTYPE))
            linear.weight_scale.copy_(scale)
            if bias:
                linear.bias.copy_(torch.randn(out_features, device="cuda"))
        return linear

    def test_matches_dequantized_reference(self):
        torch.manual_seed(0)
        linear = self._linear(512, bias=True)
        x = torch.randn(2, 37, 256, device="cuda", dtype=torch.bfloat16)
        out = linear(x)
        self.assertEqual(linear.weight.dtype, FP8_WEIGHT_DTYPE)
        expected = _reference(linear, x)
        rel = (out.float() - expected.float()).abs().max() / expected.abs().max()
        self.assertLess(rel.item(), 0.05)  # FP8 activation rounding

    def test_shared_input_gemm_matches_separate_linears(self):
        from sglang.multimodal_gen.runtime.layers.quantization.weight_only_fp8 import (
            w8a8_shared_input_gemm,
        )

        torch.manual_seed(0)
        first, second = self._linear(512, bias=False), self._linear(768, bias=False)
        x = torch.randn(1, 129, 256, device="cuda", dtype=torch.bfloat16)
        separate = torch.cat([first(x), second(x)], dim=-1)
        merged = w8a8_shared_input_gemm([first, second], x)
        self.assertIsNotNone(merged)
        torch.testing.assert_close(merged, separate, atol=2e-2, rtol=2e-2)
        # packed once, then reused without another copy
        storage = first.weight.untyped_storage().data_ptr()
        w8a8_shared_input_gemm([first, second], x)
        self.assertEqual(first.weight.untyped_storage().data_ptr(), storage)
        self.assertEqual(second.weight.untyped_storage().data_ptr(), storage)


if __name__ == "__main__":
    unittest.main()
