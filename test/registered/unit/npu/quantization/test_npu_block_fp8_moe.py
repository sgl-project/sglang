"""Unit tests for Ascend block-FP8 MoE kernel wrapper and quant method."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch
import torch_npu  # noqa: F401

import sglang.srt.layers.quantization  # noqa: F401
from sglang.srt.hardware_backend.npu.moe import standard_dispatch
from sglang.srt.hardware_backend.npu.quantization import block_fp8_moe as mod
from sglang.srt.hardware_backend.npu.quantization.block_fp8_moe import (
    NPUBlockFp8MoEMethod,
    _NPUBlockFp8MoEKernel,
)
from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=20, suite="extra-b-test-1-npu-a3")
register_npu_ci(est_time=20, suite="nightly-test-1-npu-a3", nightly=True)

# The requantization test only exercises the layout assembly (the arch35 helper
# is stubbed), and this runtime cannot copy FP8 storage, so the payload uses the
# byte-compatible uint8 dtype.
_PAYLOAD_DTYPE = torch.uint8


def _new_method(**attrs) -> NPUBlockFp8MoEMethod:
    method = object.__new__(NPUBlockFp8MoEMethod)
    method.weight_block_size = [128, 128]
    setattr(method, "quant_config", SimpleNamespace(scale_fmt=None))
    method.requant_block_fp8 = False
    method._weights_prepared = False
    method._force_bf16_dispatch = False
    for key, value in attrs.items():
        setattr(method, key, value)
    return method


class TestBlockFp8KernelApply(CustomTestCase):
    def test_forwards_prefixed_weight_and_scale(self):
        kernel = _NPUBlockFp8MoEKernel()
        weight = torch.empty(1, 8, 16, device="npu", dtype=torch.float8_e4m3fn)
        weight_scale = torch.zeros(1, 1, 1, device="npu", dtype=torch.float32)
        quant_info = SimpleNamespace(w13_weight=weight, w13_weight_scale=weight_scale)
        hidden_states = torch.zeros(4, 16, device="npu", dtype=torch.bfloat16)
        expert_tokens = torch.tensor([4], device="npu", dtype=torch.int32)
        output = torch.zeros(4, 8, device="npu", dtype=torch.bfloat16)

        with patch.object(
            mod, "npu_w8a8_block_fp8_grouped_matmul", return_value=output
        ) as grouped_matmul:
            result = kernel.apply(
                quant_info,
                hidden_states,
                expert_tokens,
                None,
                torch.bfloat16,
                "w13",
                0,
            )

        self.assertIs(result, output)
        grouped_matmul.assert_called_once_with(
            hidden_states,
            weight,
            weight_scale,
            expert_tokens,
            0,
            torch.bfloat16,
        )

    def test_prefix_selects_w2_attributes(self):
        kernel = _NPUBlockFp8MoEKernel()
        quant_info = SimpleNamespace(w2_weight="w2w", w2_weight_scale="w2s")

        with patch.object(
            mod, "npu_w8a8_block_fp8_grouped_matmul", return_value="out"
        ) as grouped_matmul:
            kernel.apply(quant_info, "x", "tokens", None, torch.bfloat16, "w2", 1)

        self.assertEqual(grouped_matmul.call_args.args[:3], ("x", "w2w", "w2s"))
        self.assertEqual(grouped_matmul.call_args.args[4:], (1, torch.bfloat16))


class TestBlockFp8CreateWeights(CustomTestCase):
    def test_rejects_expert_bias(self):
        method = _new_method()
        with self.assertRaisesRegex(ValueError, "expert bias"):
            method.create_weights(torch.nn.Module(), with_bias=True)

    def test_delegates_without_bias(self):
        method = _new_method()
        layer = torch.nn.Module()
        with patch.object(Fp8MoEMethod, "create_weights") as parent:
            method.create_weights(layer, 8, 16, 32, 64, torch.bfloat16)

        parent.assert_called_once_with(
            layer, 8, 16, 32, 64, torch.bfloat16, with_bias=False
        )


class TestBlockFp8ProcessWeights(CustomTestCase):
    def _layer(self, **attrs) -> Any:
        layer = torch.nn.Module()
        layer.dispatcher = MagicMock()
        for key, value in attrs.items():
            setattr(layer, key, value)
        return layer

    def test_native_gb_keeps_checkpoint_layout(self):
        method = _new_method(requant_block_fp8=False)
        layer = self._layer()
        method.process_weights_after_loading(layer)

        self.assertEqual(
            getattr(layer, standard_dispatch._DISPATCH_DTYPE_ATTR),
            standard_dispatch.DispatcherOutputDtype.BF16.value,
        )
        layer.dispatcher.set_quant_config.assert_called_once_with(
            {
                "dispatcher_output_dtype": "bf16",
                "normal_dispatcher_output_dtype": "bf16",
                "low_latency_dispatcher_output_dtype": "bf16",
            }
        )
        self.assertFalse(method._weights_prepared)

    def test_requant_skips_already_prepared_weights(self):
        method = _new_method(requant_block_fp8=True, _weights_prepared=True)
        layer = self._layer(w13_weight=MagicMock(), w2_weight=MagicMock())

        with patch.object(mod, "process_npu_arch35_mxfp8_linear_weights") as requant:
            method.process_weights_after_loading(layer)

        requant.assert_not_called()
        layer.dispatcher.set_quant_config.assert_not_called()
        self.assertEqual(
            getattr(layer, standard_dispatch._DISPATCH_DTYPE_ATTR),
            standard_dispatch.DispatcherOutputDtype("mxfp8").value,
        )

    def test_requant_repacks_each_expert(self):
        experts, rows, cols = 1, 4, 128
        device = torch.device("npu")
        method = _new_method(requant_block_fp8=True)
        layer = self._layer(
            w13_weight=torch.nn.Parameter(
                torch.empty(experts, rows, cols, device=device, dtype=_PAYLOAD_DTYPE),
                requires_grad=False,
            ),
            w13_weight_scale_inv=torch.nn.Parameter(
                torch.zeros(experts, rows // 128 + 1, cols // 128 + 1, device=device),
                requires_grad=False,
            ),
            w2_weight=torch.nn.Parameter(
                torch.empty(experts, rows, cols, device=device, dtype=_PAYLOAD_DTYPE),
                requires_grad=False,
            ),
            w2_weight_scale_inv=torch.nn.Parameter(
                torch.zeros(experts, rows // 128 + 1, cols // 128 + 1, device=device),
                requires_grad=False,
            ),
        )

        def _fake_requant(expert_layer, weight_block_size, scale_fmt):
            # Mirror the real helper's output layout: weight [K, N] and scale
            # [K // 64, N, 2] where the incoming expert weight is [N, K].
            expert_weight = expert_layer.weight
            out_dim, in_dim = expert_weight.shape
            expert_layer.weight = torch.empty(
                out_dim, in_dim, device=expert_weight.device, dtype=_PAYLOAD_DTYPE
            ).transpose(0, 1)
            expert_layer.weight_scale_inv = torch.zeros(
                in_dim // 64, out_dim, 2, device=expert_weight.device, dtype=torch.uint8
            )

        with patch.object(
            mod,
            "process_npu_arch35_mxfp8_linear_weights",
            side_effect=_fake_requant,
        ) as requant:
            method.process_weights_after_loading(layer)

        self.assertEqual(requant.call_count, 2)
        self.assertTrue(method._weights_prepared)
        for prefix in ("w13", "w2"):
            weight = getattr(layer, f"{prefix}_weight").data
            scale = getattr(layer, f"{prefix}_weight_scale_inv").data
            self.assertEqual(tuple(weight.shape), (experts, cols, rows))
            self.assertEqual(tuple(scale.shape), (experts, cols // 64, rows, 2))
        layer.dispatcher.set_quant_config.assert_called_once_with(
            dict(NPUBlockFp8MoEMethod.DISPATCHER_QUANT_CONFIG)
        )


if __name__ == "__main__":
    unittest.main()
