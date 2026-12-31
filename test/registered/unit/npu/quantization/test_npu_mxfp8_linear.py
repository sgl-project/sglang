import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=1, suite="extra-a-test-npu")

# Initialize the quantization registry as in model-config loading.
import sglang.srt.layers.quantization  # noqa: F401
from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
    NPUMXFP8LinearMethod,
    npu_w8a8_mxfp8_linear,
)
from sglang.srt.hardware_backend.npu.quantization.linear_utils import (
    process_npu_arch35_mxfp8_linear_weights,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config


class TestNPUW8A8BlockFP8Linear(CustomTestCase):
    def test_serialized_mxfp8_preserves_weight_and_scale_bytes(self):
        """An odd final scale block must be padded within each output row."""
        from sglang.srt.layers.linear import ColumnParallelLinear

        config = Fp8Config.from_config(
            {"quant_method": "mxfp8", "activation_scheme": "dynamic"}
        )
        with patch("sglang.srt.layers.quantization.fp8.is_npu", return_value=True):
            layer = ColumnParallelLinear(
                96,
                2,
                bias=False,
                quant_config=config,
                params_dtype=torch.bfloat16,
                parallel_group="replicated",
            )
        self.assertIsInstance(layer.quant_method, NPUMXFP8LinearMethod)
        weight = torch.arange(192, dtype=torch.uint8).view(2, 96)
        layer.weight.weight_loader(layer.weight, weight.view(torch.float8_e4m3fn))
        scale = layer.weight_scale_inv
        self.assertEqual(scale.dtype, torch.uint8)
        scale.weight_loader(scale, torch.arange(1, 7, dtype=torch.uint8).view(2, 3))
        layer.quant_method.process_weights_after_loading(layer)

        torch.testing.assert_close(layer.weight.T.view(torch.uint8), weight)
        expected = torch.tensor([[[1, 2], [4, 5]], [[3, 0], [6, 0]]], dtype=torch.uint8)
        torch.testing.assert_close(layer.weight_scale_inv, expected)

    def test_tp8_qkv_preserves_e8m0_bytes_on_replicated_kv_heads(self):
        from sglang.srt.layers import linear

        config = Fp8Config.from_config(
            {"quant_method": "mxfp8", "activation_scheme": "dynamic"}
        )
        q = torch.arange(120, 136, dtype=torch.uint8).reshape(8, 2)
        k, v = q[:4] - 8, q[:4] + 16
        for rank in range(8):
            group = SimpleNamespace(rank_in_group=rank, world_size=8)
            with (
                self.subTest(rank=rank),
                patch("sglang.srt.layers.quantization.fp8.is_npu", return_value=True),
                patch.object(
                    linear, "get_parallel", return_value=SimpleNamespace(tp_group=group)
                ),
            ):
                layer = linear.QKVParallelLinear(
                    64, 1, 8, 4, bias=False, quant_config=config
                )
                scale = layer.weight_scale_inv
                for shard, raw in zip("qkv", (q, k, v)):
                    scale.weight_loader(scale, raw.view(torch.float8_e8m0fnu), shard)
                expected = torch.stack((q[rank], k[rank // 2], v[rank // 2]))
                torch.testing.assert_close(scale, expected)

    def test_fp8_config_preserves_ue8m0_scale_format(self):
        quant_config = Fp8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "scale_fmt": "ue8m0",
            }
        )

        self.assertEqual(quant_config.scale_fmt, "ue8m0")

    def test_layout_only_ue8m0_conversion_preserves_fp8_weight(self):
        original_weight = torch.randint(1, 255, (128, 64), dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        layer = SimpleNamespace(
            weight=torch.nn.Parameter(original_weight.clone(), requires_grad=False),
            weight_scale_inv=torch.nn.Parameter(
                torch.tensor([[2**-12]], dtype=torch.float32), requires_grad=False
            ),
        )

        process_npu_arch35_mxfp8_linear_weights(layer, [128, 128], scale_fmt="ue8m0")

        self.assertEqual(layer.weight.shape, (64, 128))
        torch.testing.assert_close(
            layer.weight.data.T.contiguous().view(torch.uint8),
            original_weight.view(torch.uint8),
        )
        self.assertEqual(layer.weight_scale_inv.shape, (1, 128, 2))
        self.assertTrue(
            torch.equal(
                layer.weight_scale_inv.data,
                torch.full((1, 128, 2), 0x73, dtype=torch.uint8),
            )
        )
        self.assertTrue(layer.weight_scale_inv.format_ue8m0)

    def test_rejects_unaligned_non_ue8m0_weight(self):
        layer = SimpleNamespace(weight=torch.empty(128, 65, dtype=torch.float8_e4m3fn))
        with self.assertRaisesRegex(ValueError, "requires K to be divisible by 64"):
            process_npu_arch35_mxfp8_linear_weights(
                layer, [128, 128], scale_fmt="float32"
            )

    def test_rejects_non_fp8_weight(self):
        with self.assertRaisesRegex(ValueError, "expects float8_e4m3fn weights"):
            npu_w8a8_mxfp8_linear(
                torch.empty(1, 128, dtype=torch.bfloat16),
                torch.empty(128, 64, dtype=torch.bfloat16),
                [128, 128],
                torch.empty(1),
            )

    def test_quantizes_flattened_input_and_restores_batch_shape(self):
        input_tensor = torch.randn(2, 3, 128, dtype=torch.bfloat16)
        weight = torch.empty(128, 64, dtype=torch.float8_e4m3fn)
        weight_scale = torch.empty(2, 64, 2, dtype=torch.uint8)
        bias = torch.randn(64, dtype=torch.float32)
        quantized = torch.empty(6, 128, dtype=torch.float8_e4m3fn)
        input_scale = torch.empty(6, 2, 2, dtype=torch.uint8)
        matmul_output = torch.randn(6, 64, dtype=torch.bfloat16)

        npu_ops = MagicMock()
        npu_ops.dynamic_mx_quant.return_value = (quantized, input_scale)
        npu_ops.quant_matmul.return_value = matmul_output
        with patch.multiple(
            "sglang.srt.hardware_backend.npu.quantization.linear_method_npu",
            npu_quant_ops=npu_ops,
            npu_matmul_ops=npu_ops,
            create=True,
        ):
            output = npu_w8a8_mxfp8_linear(
                input_tensor,
                weight,
                [64, 128],
                weight_scale,
                bias=bias,
            )

        self.assertEqual(output.shape, (2, 3, 64))
        quant_call = npu_ops.dynamic_mx_quant.call_args
        self.assertEqual(quant_call.args[0].shape, (6, 128))
        self.assertEqual(quant_call.kwargs["dst_type"], torch.float8_e4m3fn)

        matmul_call = npu_ops.quant_matmul.call_args
        self.assertIs(matmul_call.args[0], quantized)
        self.assertIs(matmul_call.args[1], weight)
        self.assertIs(matmul_call.kwargs["scale"], weight_scale)
        self.assertIs(matmul_call.kwargs["pertoken_scale"], input_scale)
        self.assertIs(matmul_call.kwargs["bias"], bias)
        self.assertEqual(matmul_call.kwargs["group_sizes"], (1, 1, 32))

    def test_rejects_noncontiguous_input(self):
        input_tensor = torch.randn(2, 3, 128, dtype=torch.bfloat16).transpose(0, 1)
        weight = torch.empty(128, 64, dtype=torch.float8_e4m3fn)
        weight_scale = torch.empty(2, 64, 2, dtype=torch.uint8)

        with self.assertRaisesRegex(RuntimeError, "view size is not compatible"):
            npu_w8a8_mxfp8_linear(input_tensor, weight, [64, 128], weight_scale)

    def test_converts_bias_to_float32(self):
        input_tensor = torch.randn(2, 128, dtype=torch.bfloat16)
        weight = torch.empty(128, 64, dtype=torch.float8_e4m3fn)
        weight_scale = torch.empty(2, 64, 2, dtype=torch.uint8)
        bias = torch.randn(64, dtype=torch.bfloat16)
        npu_ops = MagicMock()
        npu_ops.dynamic_mx_quant.return_value = (
            torch.empty(2, 128, dtype=torch.float8_e4m3fn),
            torch.empty(2, 2, 2, dtype=torch.uint8),
        )
        npu_ops.quant_matmul.return_value = torch.empty(2, 64)

        with patch.multiple(
            "sglang.srt.hardware_backend.npu.quantization.linear_method_npu",
            npu_quant_ops=npu_ops,
            npu_matmul_ops=npu_ops,
            create=True,
        ):
            npu_w8a8_mxfp8_linear(
                input_tensor,
                weight,
                [128, 128],
                weight_scale,
                bias=bias,
            )

        quant_bias = npu_ops.quant_matmul.call_args.kwargs["bias"]
        self.assertEqual(quant_bias.dtype, torch.float32)
        torch.testing.assert_close(quant_bias, bias.float())

    def test_mxfp8_linear_method_apply_dynamic_input(self):
        input_tensor = torch.randn(2, 3, 128, dtype=torch.bfloat16)
        weight = torch.empty(128, 64, dtype=torch.float8_e4m3fn)
        weight_scale = torch.empty(2, 64, 2, dtype=torch.uint8)
        bias = torch.randn(64, dtype=torch.bfloat16)
        bias_fp32 = bias.to(torch.float32)
        layer = SimpleNamespace(
            weight=weight,
            weight_scale_inv=weight_scale,
            bias=bias,
            bias_fp32=bias_fp32,
        )
        quantized = torch.empty(6, 128, dtype=torch.float8_e4m3fn)
        input_scale = torch.empty(6, 2, 2, dtype=torch.uint8)
        matmul_output = torch.randn(6, 64, dtype=torch.bfloat16)
        e8m0_dtype = object()

        npu_ops = MagicMock()
        npu_ops.dynamic_mx_quant.return_value = (quantized, input_scale)
        npu_ops.quant_matmul.return_value = matmul_output
        with (
            patch.multiple(
                "sglang.srt.hardware_backend.npu.quantization.linear_method_npu",
                npu_quant_ops=npu_ops,
                npu_matmul_ops=npu_ops,
                create=True,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.quantization.linear_method_npu._get_float8_e8m0fnu_dtype",
                return_value=e8m0_dtype,
            ),
        ):
            output = NPUMXFP8LinearMethod().apply(layer, input_tensor, bias=bias)

        self.assertEqual(output.shape, (2, 3, 64))
        quant_call = npu_ops.dynamic_mx_quant.call_args
        self.assertEqual(quant_call.args[0].shape, (6, 128))
        self.assertEqual(quant_call.kwargs["dst_type"], torch.float8_e4m3fn)

        matmul_call = npu_ops.quant_matmul.call_args
        self.assertIs(matmul_call.args[0], quantized)
        self.assertIs(matmul_call.args[1], weight)
        self.assertIs(matmul_call.kwargs["scale"], weight_scale)
        self.assertIs(matmul_call.kwargs["scale_dtype"], e8m0_dtype)
        self.assertIs(matmul_call.kwargs["pertoken_scale"], input_scale)
        self.assertIs(matmul_call.kwargs["pertoken_scale_dtype"], e8m0_dtype)
        self.assertIs(matmul_call.kwargs["bias"], bias_fp32)
        self.assertEqual(matmul_call.kwargs["output_dtype"], torch.bfloat16)
        self.assertEqual(matmul_call.kwargs["group_sizes"], (1, 1, 32))

    def test_mxfp8_linear_method_apply_prequantized_mla_tuple(self):
        qx = torch.empty(4, 128, dtype=torch.float8_e4m3fn)
        raw_scale = torch.arange(16, dtype=torch.uint8).reshape(4, 4)
        weight = torch.empty(128, 64, dtype=torch.float8_e4m3fn)
        weight_scale = torch.empty(2, 64, 2, dtype=torch.uint8)
        layer = SimpleNamespace(weight=weight, weight_scale_inv=weight_scale)
        matmul_output = torch.randn(4, 64, dtype=torch.bfloat16)
        e8m0_dtype = getattr(torch, "float8_e8m0fnu", torch.uint8)

        npu_ops = MagicMock()
        npu_ops.quant_matmul.return_value = matmul_output
        with (
            patch.multiple(
                "sglang.srt.hardware_backend.npu.quantization.linear_method_npu",
                npu_quant_ops=npu_ops,
                npu_matmul_ops=npu_ops,
                create=True,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.quantization.linear_method_npu._get_float8_e8m0fnu_dtype",
                return_value=e8m0_dtype,
            ),
        ):
            output = NPUMXFP8LinearMethod().apply(layer, (qx, raw_scale))

        npu_ops.dynamic_mx_quant.assert_not_called()
        self.assertEqual(output.shape, (4, 64))
        matmul_call = npu_ops.quant_matmul.call_args
        self.assertIs(matmul_call.args[0], qx)
        self.assertIs(matmul_call.args[1], weight)
        self.assertIs(matmul_call.kwargs["scale"], weight_scale)
        self.assertIs(matmul_call.kwargs["scale_dtype"], e8m0_dtype)
        self.assertEqual(matmul_call.kwargs["pertoken_scale"].shape, (4, 2, 2))
        self.assertEqual(matmul_call.kwargs["pertoken_scale"].dtype, e8m0_dtype)
        self.assertIs(matmul_call.kwargs["pertoken_scale_dtype"], e8m0_dtype)
        self.assertIsNone(matmul_call.kwargs["bias"])
        self.assertEqual(matmul_call.kwargs["output_dtype"], torch.bfloat16)
        self.assertEqual(matmul_call.kwargs["group_sizes"], (1, 1, 32))


if __name__ == "__main__":
    unittest.main()
