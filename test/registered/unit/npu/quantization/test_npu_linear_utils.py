"""Unit tests for sglang.srt.hardware_backend.npu.quantization.linear_utils."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch

import sglang.srt.layers.quantization  # noqa: F401
from sglang.srt.hardware_backend.npu.quantization import linear_utils as lu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")


class TestCacheLinearBiasFp32(CustomTestCase):
    def test_caches_bf16_bias(self):
        layer: Any = SimpleNamespace(bias=torch.zeros(4, dtype=torch.bfloat16))
        lu.cache_linear_bias_fp32(layer)
        self.assertIsNotNone(layer.bias_fp32)
        self.assertEqual(layer.bias_fp32.dtype, torch.float32)

    def test_fp32_bias_not_cached(self):
        layer: Any = SimpleNamespace(bias=torch.zeros(4, dtype=torch.float32))
        lu.cache_linear_bias_fp32(layer)
        self.assertIsNone(layer.bias_fp32)

    def test_no_bias(self):
        layer: Any = SimpleNamespace()
        lu.cache_linear_bias_fp32(layer)
        self.assertIsNone(layer.bias_fp32)


class TestGetLinearBiasFp32(CustomTestCase):
    def test_none_bias(self):
        self.assertIsNone(lu.get_linear_bias_fp32(SimpleNamespace(), None))

    def test_uses_cached(self):
        bias = torch.zeros(4, dtype=torch.bfloat16)
        layer: Any = SimpleNamespace(bias=bias, bias_fp32="cached")
        self.assertEqual(lu.get_linear_bias_fp32(layer, bias), "cached")

    def test_converts_uncached(self):
        out = lu.get_linear_bias_fp32(
            SimpleNamespace(),
            torch.tensor([1.0, -2.0, 0.5, 4.0], dtype=torch.bfloat16),
        )
        self.assertIsNotNone(out)
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.equal(out, torch.tensor([1.0, -2.0, 0.5, 4.0])))


class TestPrepareW8A8Int8Weights(CustomTestCase):
    def _layer(self, with_offset=True) -> Any:
        layer = SimpleNamespace(
            weight=SimpleNamespace(data=torch.arange(8).reshape(2, 4).float()),
            weight_scale=SimpleNamespace(data=torch.arange(4).reshape(4, 1).float()),
        )
        if with_offset:
            layer.weight_offset = SimpleNamespace(
                data=torch.arange(4).reshape(4, 1).float()
            )
        return layer

    def test_transposes_and_flattens(self):
        layer = self._layer()
        orig = layer.weight.data.clone()
        with patch.object(lu, "npu_format_cast", side_effect=lambda t: t):
            lu.prepare_w8a8_int8_linear_weights(layer)
        self.assertEqual(layer.weight.data.shape, (4, 2))
        self.assertTrue(layer.weight.data.is_contiguous())
        self.assertTrue(torch.equal(layer.weight.data, orig.T))
        self.assertEqual(layer.weight_scale.data.shape, (4,))
        self.assertEqual(layer.weight_offset.data.shape, (4,))

    def test_no_weight_scale_required_without_attr(self):
        orig = torch.arange(8).reshape(2, 4).float()
        layer: Any = SimpleNamespace(
            weight=SimpleNamespace(data=orig.clone()),
        )
        with patch.object(lu, "npu_format_cast", side_effect=lambda t: t):
            lu.prepare_w8a8_int8_linear_weights(layer, weight_scale_required=False)
        self.assertTrue(torch.equal(layer.weight.data, orig.T))
        self.assertFalse(hasattr(layer, "weight_scale"))

    def test_missing_weight_scale_raises_when_required(self):
        layer: Any = SimpleNamespace(weight=SimpleNamespace(data=torch.zeros(2, 4)))
        with patch.object(lu, "npu_format_cast", side_effect=lambda t: t):
            with self.assertRaises(AttributeError):
                lu.prepare_w8a8_int8_linear_weights(layer, weight_scale_required=True)


class TestBatchNpuArch35WoAWeights(CustomTestCase):
    def _layer(self, num_groups=2, rank=4, hidden_dim=64) -> Any:
        output_dim = num_groups * rank
        scale_k64 = hidden_dim // 64
        return SimpleNamespace(
            _dsv4_num_groups=num_groups,
            _dsv4_o_lora_rank=rank,
            weight=torch.nn.Parameter(
                torch.arange(hidden_dim * output_dim, dtype=torch.float32).reshape(
                    hidden_dim, output_dim
                ),
                requires_grad=False,
            ),
            weight_scale_inv=torch.nn.Parameter(
                torch.arange(scale_k64 * output_dim * 2, dtype=torch.float32).reshape(
                    scale_k64, output_dim, 2
                ),
                requires_grad=False,
            ),
        )

    def test_reshapes(self):
        layer = self._layer()
        orig_weight = layer.weight.data.clone()
        orig_scale = layer.weight_scale_inv.data.clone()
        lu.batch_npu_arch35_wo_a_weights(layer)
        self.assertEqual(layer.weight.data.shape, (2, 64, 4))
        self.assertEqual(layer.weight_scale_inv.data.shape, (2, 1, 4, 2))
        for g in range(2):
            self.assertTrue(
                torch.equal(layer.weight.data[g], orig_weight[:, g * 4 : (g + 1) * 4])
            )
            self.assertTrue(
                torch.equal(
                    layer.weight_scale_inv.data[g],
                    orig_scale[:, g * 4 : (g + 1) * 4, :],
                )
            )

    def test_bad_weight_shape_raises(self):
        layer = self._layer()
        layer.weight.data = torch.zeros(64, 3)
        with self.assertRaises(ValueError):
            lu.batch_npu_arch35_wo_a_weights(layer)

    def test_bad_scale_shape_raises(self):
        layer = self._layer()
        layer.weight_scale_inv.data = torch.zeros(1, 7, 2)
        with self.assertRaises(ValueError):
            lu.batch_npu_arch35_wo_a_weights(layer)

    def test_bad_scale_k_raises(self):
        layer = self._layer()
        layer.weight_scale_inv.data = torch.zeros(2, 8, 2)
        with self.assertRaises(ValueError):
            lu.batch_npu_arch35_wo_a_weights(layer)


if __name__ == "__main__":
    unittest.main()
