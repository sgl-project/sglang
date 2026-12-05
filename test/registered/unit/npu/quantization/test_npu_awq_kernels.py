"""Unit tests for sglang.srt.hardware_backend.npu.quantization.awq_kernels."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch
import torch.nn.functional as F

from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

maybe_stub_modules("sgl_kernel_npu")

# Importing the quantization package first avoids a circular import between
# awq_kernels -> moe_methods -> base_config -> quantization.__init__.
import sglang.srt.layers.quantization  # noqa: F401, E402
from sglang.srt.hardware_backend.npu.quantization import awq_kernels  # noqa: E402


def _linear_layer(*, K=64, N=8, num_groups=2, pack_factor=8) -> Any:
    layer = torch.nn.Module()
    layer.scales = torch.nn.Parameter(torch.ones(num_groups, N))
    layer.qweight = torch.nn.Parameter(
        torch.zeros(K, N // pack_factor, dtype=torch.int32), requires_grad=False
    )
    layer.qzeros = torch.nn.Parameter(
        torch.zeros(num_groups, N // pack_factor, dtype=torch.int32),
        requires_grad=False,
    )
    return layer


def _config(pack_factor=8) -> Any:
    return SimpleNamespace(pack_factor=pack_factor)


class TestAwqLinearProcessWeights(CustomTestCase):
    def test_fast_path_repacks_unsigned_nibbles(self):
        layer = _linear_layer()
        awq_kernels.AWQAscendLinearKernel(_config()).process_weights_after_loading(
            layer
        )
        # Zero weights XOR 0x88888888 -> signed int32 bit pattern.
        self.assertTrue(
            torch.equal(
                layer.weight.data,
                torch.full_like(layer.weight.data, -2004318072),
            )
        )
        self.assertEqual(layer.weight.shape, (64, 1))
        self.assertTrue(torch.equal(layer.zeros.data, torch.full((2, 8), 8.0)))
        self.assertTrue(layer.use_npu_matmul)
        self.assertEqual(layer.npu_group_size, 32)
        self.assertFalse(hasattr(layer, "qweight"))
        self.assertFalse(hasattr(layer, "qzeros"))

    def test_fallback_dequantises_to_bf16(self):
        layer = _linear_layer(K=64, N=8, num_groups=1)
        layer.qweight.data.fill_(0x76543210)
        layer.scales.data.fill_(2.0)
        awq_kernels.AWQAscendLinearKernel(_config()).process_weights_after_loading(
            layer
        )
        self.assertFalse(layer.use_npu_matmul)
        self.assertEqual(layer.weight.shape, (8, 64))
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        # AWQ extracts nibbles in order [0, 4, 1, 5, 2, 6, 3, 7] and scales by 2.0.
        expected = (
            torch.tensor(
                [0.0, 8.0, 2.0, 10.0, 4.0, 12.0, 6.0, 14.0],
                dtype=torch.bfloat16,
            )
            .unsqueeze(1)
            .expand(8, 64)
        )
        self.assertTrue(torch.equal(layer.weight.data, expected))
        self.assertFalse(hasattr(layer, "scales"))
        self.assertFalse(hasattr(layer, "qweight"))
        self.assertFalse(hasattr(layer, "qzeros"))

    def test_non_divisible_k_raises(self):
        layer = _linear_layer(K=64, N=8, num_groups=3)
        with self.assertRaisesRegex(RuntimeError, "not divisible"):
            awq_kernels.AWQAscendLinearKernel(_config()).process_weights_after_loading(
                layer
            )


class TestAwqLinearApply(CustomTestCase):
    def test_fallback_uses_f_linear(self):
        layer = torch.nn.Module()
        setattr(layer, "use_npu_matmul", False)
        layer.weight = torch.nn.Parameter(torch.randn(8, 64))
        x = torch.randn(2, 64)
        out = awq_kernels.AWQAscendLinearKernel(_config()).apply(layer, x)
        self.assertTrue(torch.allclose(out, F.linear(x, layer.weight)))

    def test_npu_path_calls_quant_matmul(self):
        layer = torch.nn.Module()
        setattr(layer, "use_npu_matmul", True)
        layer.weight = torch.nn.Parameter(
            torch.zeros(64, 1, dtype=torch.int32), requires_grad=False
        )
        layer.scales = torch.nn.Parameter(torch.ones(2, 8))
        layer.zeros = torch.nn.Parameter(torch.zeros(2, 8))
        setattr(layer, "npu_group_size", 32)
        bias = torch.zeros(8, dtype=torch.bfloat16)
        mock_mm = MagicMock(
            side_effect=lambda x, w, **kwargs: torch.zeros(
                x.shape[0], w.shape[1] * 8, dtype=x.dtype
            )
        )
        x = torch.randn(2, 3, 64)
        with patch.object(
            awq_kernels,
            "npu_matmul_ops",
            SimpleNamespace(weight_quant_batchmatmul=mock_mm),
        ):
            out = awq_kernels.AWQAscendLinearKernel(_config()).apply(
                layer, x, bias=bias
            )
        self.assertEqual(out.shape, (2, 3, 8))
        kwargs = mock_mm.call_args.kwargs
        self.assertEqual(kwargs["antiquant_group_size"], 32)
        self.assertEqual(kwargs["bias"].dtype, torch.float32)
        self.assertTrue(torch.equal(kwargs["antiquant_scale"], layer.scales))
        self.assertTrue(torch.equal(kwargs["antiquant_offset"], layer.zeros))


class TestAwqMoe(CustomTestCase):
    def _layer(self) -> Any:
        layer = torch.nn.Module()
        for name, shape, dtype in (
            ("w13_qweight", (2, 64, 1), torch.int32),
            ("w2_qweight", (2, 64, 1), torch.int32),
            ("w13_qzeros", (2, 1, 1), torch.int32),
            ("w2_qzeros", (2, 1, 1), torch.int32),
            ("w13_scales", (2, 1, 8), torch.float32),
            ("w2_scales", (2, 1, 8), torch.float32),
        ):
            setattr(
                layer,
                name,
                torch.nn.Parameter(
                    torch.zeros(shape, dtype=dtype), requires_grad=False
                ),
            )
        return layer

    def test_register_new_parameter(self):
        layer = torch.nn.Module()
        awq_kernels.AWQAscendMoEKernel._register_or_replace_parameter(
            layer, "new_param", torch.zeros(2)
        )
        self.assertIsInstance(layer.new_param, torch.nn.Parameter)

    def test_replace_existing_parameter(self):
        layer = torch.nn.Module()
        layer.existing = torch.nn.Parameter(torch.zeros(2))
        awq_kernels.AWQAscendMoEKernel._register_or_replace_parameter(
            layer, "existing", torch.ones(2)
        )
        self.assertTrue(torch.equal(layer.existing.data, torch.ones(2)))

    def test_process_weights_repacks_all_four_tensors(self):
        layer = self._layer()
        kernel = awq_kernels.AWQAscendMoEKernel(_config())
        kernel.process_weights_after_loading(layer)
        for name, expected_val in (
            ("w13_qweight", -2004318072),
            ("w2_qweight", -2004318072),
        ):
            param = getattr(layer, name)
            self.assertEqual(param.shape, (2, 64, 1))
            self.assertTrue(
                torch.equal(param.data, torch.full_like(param.data, expected_val))
            )
        for name in ("w13_qzeros", "w2_qzeros"):
            param = getattr(layer, name)
            self.assertEqual(param.shape, (2, 1, 8))
            self.assertTrue(torch.equal(param.data, torch.full((2, 1, 8), 8.0)))


if __name__ == "__main__":
    unittest.main()
