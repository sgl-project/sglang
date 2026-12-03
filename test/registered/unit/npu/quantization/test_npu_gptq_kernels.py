"""Unit tests for sglang.srt.hardware_backend.npu.quantization.gptq_kernels."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")

maybe_stub_modules("sgl_kernel_npu")

from sglang.srt.hardware_backend.npu.quantization import gptq_kernels  # noqa: E402


def _config(weight_bits=4, checkpoint_format="gptq_v2", group_size=32) -> Any:
    return SimpleNamespace(
        weight_bits=weight_bits,
        checkpoint_format=checkpoint_format,
        group_size=group_size,
    )


def _linear_layer(*, weight_bits=4, K=64, N=8, G=2) -> Any:
    pack_factor = 32 // weight_bits
    layer = torch.nn.Module()
    layer.qzeros = torch.nn.Parameter(
        torch.zeros(G, N // pack_factor, dtype=torch.int32), requires_grad=False
    )
    layer.qweight = torch.nn.Parameter(
        torch.zeros(K, N // pack_factor, dtype=torch.int32), requires_grad=False
    )
    layer.scales = torch.nn.Parameter(torch.ones(G, N))
    return layer


def _moe_layer(*, weight_bits=4, E=1, K=8, P=1, G=2, scales=None) -> Any:
    layer = torch.nn.Module()
    for name in ("w13_qweight", "w2_qweight"):
        setattr(
            layer,
            name,
            torch.nn.Parameter(
                torch.zeros(E, K, P, dtype=torch.int32), requires_grad=False
            ),
        )
    for name in ("w13_qzeros", "w2_qzeros"):
        setattr(
            layer,
            name,
            torch.nn.Parameter(
                torch.zeros(E, G, P, dtype=torch.int32), requires_grad=False
            ),
        )
    for name in ("w13_scales", "w2_scales"):
        values = torch.ones(E, G, P) if scales is None else scales.clone()
        setattr(layer, name, torch.nn.Parameter(values))
    return layer


class TestUnpackFromInt32(CustomTestCase):
    def test_requires_int32(self):
        with self.assertRaisesRegex(AssertionError, "torch.int32"):
            gptq_kernels.unpack_from_int32(torch.zeros(1, 1, dtype=torch.float32), 4)

    def test_requires_at_most_eight_bits(self):
        with self.assertRaisesRegex(AssertionError, "not be larger than 8"):
            gptq_kernels.unpack_from_int32(torch.zeros(1, 1, dtype=torch.int32), 9)

    def test_packed_dim_one_extracts_nibbles_low_to_high(self):
        weight = torch.tensor([[0x76543210]], dtype=torch.int32)
        unpacked = gptq_kernels.unpack_from_int32(weight, 4, packed_dim=1)
        expected = torch.tensor([[-8, -7, -6, -5, -4, -3, -2, -1]], dtype=torch.int8)
        self.assertTrue(torch.equal(unpacked, expected))
        self.assertEqual(unpacked.dtype, torch.int8)

    def test_packed_dim_zero_extracts_nibbles_into_rows(self):
        weight = torch.tensor([[0x76543210]], dtype=torch.int32)
        unpacked = gptq_kernels.unpack_from_int32(weight, 4, packed_dim=0)
        expected = torch.tensor(
            [[-8], [-7], [-6], [-5], [-4], [-3], [-2], [-1]], dtype=torch.int8
        )
        self.assertTrue(torch.equal(unpacked, expected))

    def test_eight_bit_unpacking_uses_four_ways(self):
        weight = torch.tensor([[0x00000102]], dtype=torch.int32)
        unpacked = gptq_kernels.unpack_from_int32(weight, 8, packed_dim=1)
        expected = torch.tensor([[-126, -127, -128, -128]], dtype=torch.int8)
        self.assertTrue(torch.equal(unpacked, expected))


class TestGptqLinearProcessWeights(CustomTestCase):
    def setUp(self):
        self.pack = MagicMock(return_value=torch.zeros(4, dtype=torch.int32))
        self.fake_npu = SimpleNamespace(npu_convert_weight_to_int4pack=self.pack)
        self._patch = patch.object(torch.ops, "npu", self.fake_npu, create=True)
        self._patch.start()
        self.addCleanup(self._patch.stop)

    def test_v2_format_keeps_zero_points(self):
        layer = _linear_layer()
        gptq_kernels.GPTQLinearAscendKernel(
            _config(checkpoint_format="gptq_v2")
        ).process_weights_after_loading(layer)
        self.assertTrue(torch.equal(layer.qzeros.data, torch.full((2, 8), -8.0)))
        self.pack.assert_called_once()
        self.assertEqual(layer.qweight.dtype, torch.int32)

    def test_non_v2_format_shifts_zero_points_by_one(self):
        layer = _linear_layer()
        gptq_kernels.GPTQLinearAscendKernel(
            _config(checkpoint_format="awq")
        ).process_weights_after_loading(layer)
        self.assertTrue(torch.equal(layer.qzeros.data, torch.full((2, 8), -7.0)))

    def test_non_four_bit_skips_int4_pack(self):
        layer = _linear_layer(weight_bits=8)
        gptq_kernels.GPTQLinearAscendKernel(
            _config(weight_bits=8)
        ).process_weights_after_loading(layer)
        self.pack.assert_not_called()
        self.assertEqual(layer.qweight.dtype, torch.int8)
        self.assertEqual(layer.qweight.shape, (256, 2))


class TestGptqLinearApply(CustomTestCase):
    def setUp(self):
        self.matmul = MagicMock(return_value=torch.zeros(2, 8))
        self._patch = patch.object(
            gptq_kernels,
            "npu_matmul_ops",
            SimpleNamespace(weight_quant_batchmatmul=self.matmul),
        )
        self._patch.start()
        self.addCleanup(self._patch.stop)

    def test_four_bit_output_shape_and_bias_cast(self):
        layer = torch.nn.Module()
        layer.qweight = torch.nn.Parameter(
            torch.zeros(64, 1, dtype=torch.int32), requires_grad=False
        )
        layer.scales = torch.nn.Parameter(torch.ones(2, 8))
        layer.qzeros = torch.nn.Parameter(torch.zeros(2, 8), requires_grad=False)
        bias = torch.zeros(8, dtype=torch.bfloat16)
        out = gptq_kernels.GPTQLinearAscendKernel(_config(weight_bits=4)).apply(
            layer, torch.randn(2, 64), bias=bias
        )
        self.assertEqual(out.shape, (2, 8))
        kwargs = self.matmul.call_args.kwargs
        self.assertEqual(kwargs["bias"].dtype, torch.float32)
        self.assertEqual(kwargs["antiquant_group_size"], 32)

    def test_eight_bit_uses_raw_last_dim(self):
        layer = torch.nn.Module()
        layer.qweight = torch.nn.Parameter(
            torch.zeros(64, 8, dtype=torch.int32), requires_grad=False
        )
        layer.scales = torch.nn.Parameter(torch.ones(2, 8))
        layer.qzeros = torch.nn.Parameter(torch.zeros(2, 8), requires_grad=False)
        out = gptq_kernels.GPTQLinearAscendKernel(_config(weight_bits=8)).apply(
            layer, torch.randn(2, 64)
        )
        self.assertEqual(out.shape, (2, 8))
        self.assertIsNone(self.matmul.call_args.kwargs["bias"])


class TestGptqMoEProcessWeights(CustomTestCase):
    def setUp(self):
        self.pack = MagicMock(side_effect=lambda x: torch.zeros_like(x))
        self.fake_npu = SimpleNamespace(npu_convert_weight_to_int4pack=self.pack)
        self._patch = patch.object(torch.ops, "npu", self.fake_npu, create=True)
        self._patch.start()
        self.addCleanup(self._patch.stop)

    def test_v2_flag(self):
        self.assertTrue(
            gptq_kernels.GPTQMoEAscendKernel(
                _config(checkpoint_format="gptq_v2")
            ).use_v2_format
        )
        self.assertFalse(
            gptq_kernels.GPTQMoEAscendKernel(
                _config(checkpoint_format="awq")
            ).use_v2_format
        )

    def test_eight_bit_unpacks_without_int4_pack(self):
        layer = _moe_layer(weight_bits=8)
        gptq_kernels.GPTQMoEAscendKernel(
            _config(weight_bits=8)
        ).process_weights_after_loading(layer)
        self.pack.assert_not_called()
        self.assertEqual(layer.w13_qweight.dtype, torch.int8)
        self.assertEqual(layer.w13_qweight.shape, (1, 32, 1))
        self.assertEqual(layer.w13_qzeros.shape, (1, 2, 4))
        # gptq_v2 keeps the unpacked zero point (-128 for 8-bit zeros).
        self.assertTrue(
            torch.equal(layer.w13_qzeros.data, torch.full((1, 2, 4), -128.0))
        )

    def test_non_v2_shifts_zero_points_by_one(self):
        layer = _moe_layer(weight_bits=8)
        gptq_kernels.GPTQMoEAscendKernel(
            _config(weight_bits=8, checkpoint_format="awq")
        ).process_weights_after_loading(layer)
        self.assertTrue(
            torch.equal(layer.w13_qzeros.data, torch.full((1, 2, 4), -127.0))
        )
        self.assertTrue(
            torch.equal(layer.w2_qzeros.data, torch.full((1, 2, 4), -127.0))
        )

    def test_four_bit_packs_matching_scales(self):
        layer = _moe_layer(weight_bits=4)
        gptq_kernels.GPTQMoEAscendKernel(
            _config(weight_bits=4)
        ).process_weights_after_loading(layer)
        self.assertEqual(self.pack.call_count, 2)
        self.assertEqual(layer.w13_qzeros.shape, (1, 2, 8))
        self.assertEqual(layer.w13_qweight.shape, (1, 64, 1))
        self.assertTrue(torch.all(layer.w13_scales.data > 0))

    def test_negative_scales_flip_and_clamp_weights(self):
        scales = torch.tensor([[[-1.0], [1.0]]])
        layer = _moe_layer(weight_bits=4, scales=scales)
        gptq_kernels.GPTQMoEAscendKernel(
            _config(weight_bits=4)
        ).process_weights_after_loading(layer)
        self.assertTrue(torch.all(layer.w13_scales.data >= 0))
        self.assertTrue(torch.all(layer.w2_scales.data >= 0))
        # All unpacked weights were -8; only the first group (negative scale)
        # is flipped to 8 and then clamped to 7.
        for call in self.pack.call_args_list:
            packed_input = call.args[0]
            self.assertTrue(torch.equal(packed_input[:32, 0], torch.full((32,), 7)))
            self.assertTrue(torch.equal(packed_input[32:, 0], torch.full((32,), -8)))

    def test_scale_mismatch_warns_and_packs_without_correction(self):
        scales = torch.tensor([[[-1.0]]])
        layer = _moe_layer(weight_bits=4, G=1, scales=scales)
        with patch.object(gptq_kernels.logger, "warning_once", create=True) as warning:
            gptq_kernels.GPTQMoEAscendKernel(
                _config(weight_bits=4)
            ).process_weights_after_loading(layer)
        self.assertEqual(warning.call_count, 2)
        self.assertEqual(self.pack.call_count, 2)
        self.assertTrue(torch.equal(layer.w13_scales.data, scales))
        self.assertTrue(torch.equal(layer.w2_scales.data, scales))
        self.assertTrue(
            torch.equal(
                self.pack.call_args_list[0].args[0],
                torch.full((64, 1), -8, dtype=torch.int32),
            )
        )


if __name__ == "__main__":
    unittest.main()
