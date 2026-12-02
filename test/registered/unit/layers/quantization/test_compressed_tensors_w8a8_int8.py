"""Unit tests for compressed-tensors W8A8 INT8 per-tensor weights — CPU-only."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    compressed_tensors_w8a8_int8 as w8a8_int8,
)
from sglang.test.test_utils import CustomTestCase


def _create_layer(scheme, logical_widths):
    layer = torch.nn.Module()
    scheme.create_weights(
        layer,
        output_partition_sizes=logical_widths,
        input_size_per_partition=16,
        params_dtype=torch.float16,
        weight_loader=Mock(),
    )
    return layer


def _load_weight(layer):
    row = torch.tensor(
        [124, 125, 126, 127, -127, -128, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        dtype=torch.int8,
    )
    weight = row.repeat(layer.weight.size(0), 1)
    weight[:, -1] = torch.arange(weight.size(0), dtype=torch.int8)
    layer.weight.copy_(weight)
    return weight


def _load_unfused_layer(scheme):
    layer = _create_layer(scheme, [32, 32])
    weight = _load_weight(layer)
    layer.weight_scale.copy_(torch.tensor([0.01, 0.04], dtype=torch.float32))
    expected_scales = torch.tensor([[0.01]] * 32 + [[0.04]] * 32, dtype=torch.float32)
    return layer, weight, expected_scales


@patch.object(w8a8_int8, "_is_cpu", False)
class TestCompressedTensorsW8A8Int8(CustomTestCase):
    def setUp(self):
        self.scheme = w8a8_int8.CompressedTensorsW8A8Int8(
            w8a8_int8.QuantizationStrategy.TENSOR,
            is_static_input_scheme=False,
            input_symmetric=True,
        )

    def test_create_weights_initializes_per_tensor_scales(self):
        layer = _create_layer(self.scheme, [32, 32])

        expected = torch.full((2,), torch.finfo(torch.float32).min, dtype=torch.float32)
        torch.testing.assert_close(layer.weight_scale, expected, rtol=0, atol=0)

    def test_unfused_scales_preserve_int8_weights_and_matmul(self):
        """FP8 rounding can wrap large positive INT8 weights to -128."""
        layer, weight, expected_scales = _load_unfused_layer(self.scheme)
        x = torch.arange(32, dtype=torch.float32).reshape(2, 16) - 16

        self.scheme.process_weights_after_loading(layer)

        torch.testing.assert_close(layer.weight, weight.t(), rtol=0, atol=0)
        self.assertEqual(layer.weight.stride(0), 1)
        self.assertTrue(layer.weight_scale.is_contiguous())
        torch.testing.assert_close(layer.weight_scale, expected_scales, rtol=0, atol=0)
        actual = x @ (layer.weight.float() * layer.weight_scale.t())
        expected = x @ (weight.float() * expected_scales).t()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_fused_checkpoint_broadcasts_loaded_scale(self):
        layer = _create_layer(self.scheme, [32, 32])
        weight = _load_weight(layer)
        layer.weight_scale.load_merged_column_weight(
            torch.tensor([0.02], dtype=torch.float32), shard_id=0
        )

        self.scheme.process_weights_after_loading(layer)

        torch.testing.assert_close(layer.weight, weight.t(), rtol=0, atol=0)
        expected = torch.full((64, 1), 0.02, dtype=torch.float32)
        torch.testing.assert_close(layer.weight_scale, expected, rtol=0, atol=0)

    def test_single_shard_accepts_vector_and_scalar_scales(self):
        for value in ([0.02], 0.02):
            scale = torch.tensor(value, dtype=torch.float32)
            with self.subTest(shape=scale.shape):
                layer = _create_layer(self.scheme, [32])
                weight = _load_weight(layer)
                layer.weight_scale.data = scale

                self.scheme.process_weights_after_loading(layer)

                torch.testing.assert_close(layer.weight, weight.t(), rtol=0, atol=0)
                expected = torch.full((32, 1), 0.02, dtype=torch.float32)
                torch.testing.assert_close(layer.weight_scale, expected, rtol=0, atol=0)

    def test_asymmetric_adjustment_uses_original_int8_column_sums(self):
        for is_static in (False, True):
            with self.subTest(is_static=is_static):
                scheme = w8a8_int8.CompressedTensorsW8A8Int8(
                    w8a8_int8.QuantizationStrategy.TENSOR,
                    is_static_input_scheme=is_static,
                    input_symmetric=False,
                )
                layer, weight, _ = _load_unfused_layer(scheme)
                expected = weight.sum(dim=1, dtype=torch.int32).unsqueeze(0)
                if is_static:
                    zero_point = -3
                    layer.input_scale.fill_(0.125)
                    layer.input_zero_point.fill_(zero_point)
                    expected = zero_point * expected

                scheme.process_weights_after_loading(layer)

                torch.testing.assert_close(layer.azp_adj, expected, rtol=0, atol=0)

    def test_apply_weights_meets_int8_scaled_mm_contract(self):
        """The CUDA matmul requires one contiguous FP32 scale per output column."""
        layer, weight, expected_scales = _load_unfused_layer(self.scheme)
        self.scheme.process_weights_after_loading(layer)
        x_q = (torch.arange(32, dtype=torch.int8) - 16).reshape(2, 16)
        x_scale = torch.tensor([[0.125], [0.25]], dtype=torch.float32)
        x = (x_q.float() * x_scale).half()
        bias = torch.linspace(-1, 1, 64, dtype=x.dtype)

        def scaled_mm(mat_a, mat_b, scales_a, scales_b, out_dtype, bias):
            self.assertEqual(mat_b.stride(0), 1)
            self.assertEqual(mat_b.dtype, torch.int8)
            self.assertEqual(scales_b.numel(), mat_b.size(1))
            self.assertTrue(scales_b.is_contiguous())
            self.assertEqual(scales_b.dtype, torch.float32)
            accum = mat_a.int() @ mat_b.int()
            return (accum * scales_a * scales_b.reshape(1, -1) + bias).to(out_dtype)

        with (
            patch.object(
                w8a8_int8, "per_token_quant_int8", return_value=(x_q, x_scale)
            ),
            patch.object(w8a8_int8, "int8_scaled_mm", new=scaled_mm, create=True),
        ):
            actual = self.scheme.apply_weights(layer, x, bias)

        expected = (x.float() @ (weight.float() * expected_scales).t() + bias).half()
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
