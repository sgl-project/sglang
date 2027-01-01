"""Unit tests for online MXFP8 hot reload and CUDA graph buffer stability (#56522)."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.mxfp8_block_convert import (
    dequant_mxfp8_2d_to_bf16,
)
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _cpu_mxfp8_group_quantize(weight: torch.Tensor):
    """Minimal CPU reference matching mxfp8_group_quantize's dtype contract."""
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise RuntimeError(
            f"Unsupported dtype {weight.dtype}. Supported: float16, bfloat16, float32"
        )
    n, k = weight.shape
    blocks = weight.float().view(n, k // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    # Power-of-two UE8M0 scale so dequant -> quant is lossless on exact FP8 values.
    exp = torch.where(
        amax > 0,
        torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127),
        torch.zeros_like(amax),
    )
    scale_u8 = (exp.to(torch.int32) + 127).to(torch.uint8)
    scale_f32 = (scale_u8.to(torch.int32) << 23).view(torch.float32).unsqueeze(-1)
    qweight = (blocks / scale_f32).view(n, k).to(torch.float8_e4m3fn).contiguous()
    return qweight, scale_u8.contiguous()


def _make_online_mxfp8_layer(
    n: int = 64, k: int = 64, dtype: torch.dtype = torch.bfloat16
):
    cfg = Fp8Config(
        is_checkpoint_fp8_serialized=False,
        weight_block_size=[1, 32],
        activation_scheme="dynamic",
        use_mxfp8=True,
    )
    method = Fp8LinearMethod(cfg)
    layer = nn.Module()
    layer.quant_method = method
    method.create_weights(
        layer,
        k,
        [n],
        k,
        n,
        params_dtype=dtype,
        skip_block_quant_check=True,
    )
    return method, layer


class TestFp8OnlineMxfp8Reload(CustomTestCase):
    def test_hot_reload_restores_dtype_and_preserves_storage_pointers(self):
        method, layer = _make_online_mxfp8_layer(64, 64)
        w1 = torch.ones((64, 64), dtype=torch.bfloat16) * 2.0
        w2 = torch.ones((64, 64), dtype=torch.bfloat16) * 4.0
        layer.weight.data.copy_(w1)

        with (
            patch(
                "sglang.srt.layers.quantization.fp8.mxfp8_group_quantize",
                side_effect=_cpu_mxfp8_group_quantize,
            ),
            patch.object(method, "_process_mxfp8_linear_weight_scale"),
            patch.object(method.mxfp8_dense_backend, "is_halops", return_value=False),
        ):
            method._quantize_mxfp8_weights(layer)
            self.assertEqual(layer.weight.data.dtype, torch.float8_e4m3fn)
            orig_weight_ptr = layer.weight.data.data_ptr()
            orig_scale_ptr = layer.weight_scale_inv.data.data_ptr()

            DefaultModelLoader.restore_weights_before_loading(
                layer, torch.device("cpu")
            )
            self.assertEqual(layer.weight.data.dtype, torch.bfloat16)

            layer.weight.data.copy_(w2)
            method._quantize_mxfp8_weights(layer)

        self.assertEqual(layer.weight.data.dtype, torch.float8_e4m3fn)
        self.assertEqual(layer.weight.data.data_ptr(), orig_weight_ptr)
        self.assertEqual(layer.weight_scale_inv.data.data_ptr(), orig_scale_ptr)
        deq = dequant_mxfp8_2d_to_bf16(layer.weight.data, layer.weight_scale_inv.data)
        self.assertTrue(torch.allclose(deq, w2))

    def test_filtered_reload_preserves_untouched_layer_weights(self):
        """A filtered reload runs restore -> load(other layers) -> postprocess;
        an untouched layer must retain its original weights and buffer pointers."""
        method, layer = _make_online_mxfp8_layer(64, 64)
        w1 = torch.arange(64 * 64, dtype=torch.bfloat16).reshape(64, 64) / 256.0
        layer.weight.data.copy_(w1)

        with (
            patch(
                "sglang.srt.layers.quantization.fp8.mxfp8_group_quantize",
                side_effect=_cpu_mxfp8_group_quantize,
            ),
            patch.object(method, "_process_mxfp8_linear_weight_scale"),
            patch.object(method.mxfp8_dense_backend, "is_halops", return_value=False),
        ):
            method._quantize_mxfp8_weights(layer)
            expected = dequant_mxfp8_2d_to_bf16(
                layer.weight.data, layer.weight_scale_inv.data
            ).clone()
            orig_weight_ptr = layer.weight.data.data_ptr()
            orig_scale_ptr = layer.weight_scale_inv.data.data_ptr()

            # Restore and re-quantize without writing new weights into this layer.
            method.restore_weights_before_loading(layer)
            # Calling restore twice must stay idempotent and keep the packed buffer.
            method.restore_weights_before_loading(layer)
            method._quantize_mxfp8_weights(layer)

        self.assertEqual(layer.weight.data.data_ptr(), orig_weight_ptr)
        self.assertEqual(layer.weight_scale_inv.data.data_ptr(), orig_scale_ptr)
        actual = dequant_mxfp8_2d_to_bf16(
            layer.weight.data, layer.weight_scale_inv.data
        )
        self.assertTrue(torch.allclose(actual, expected))

    def test_halops_reload_preserves_all_storage_pointers(self):
        method, layer = _make_online_mxfp8_layer(128, 128)
        layer.weight.data.fill_(1.0)

        def fake_halops_quantize(weight):
            qweight, scale = _cpu_mxfp8_group_quantize(weight)
            return qweight, scale.clone(), scale

        with (
            patch.object(method.mxfp8_dense_backend, "is_halops", return_value=True),
            patch(
                "sglang.srt.layers.quantization.halops_mxfp8.weight_supported",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.quantization.halops_mxfp8.quantize_weight",
                side_effect=fake_halops_quantize,
            ),
        ):
            method._quantize_mxfp8_weights(layer)
            weight_ptr = layer.weight.data.data_ptr()
            scale_ptr = layer.weight_scale_inv.data.data_ptr()
            halops_ptr = layer.weight_scale_inv_halops.data.data_ptr()

            method.restore_weights_before_loading(layer)
            layer.weight.data.fill_(3.0)
            method._quantize_mxfp8_weights(layer)

        self.assertEqual(layer.weight.data.data_ptr(), weight_ptr)
        self.assertEqual(layer.weight_scale_inv.data.data_ptr(), scale_ptr)
        self.assertEqual(layer.weight_scale_inv_halops.data.data_ptr(), halops_ptr)

    def test_deepgemm_fallback_preserves_swizzled_scale_pointer(self):
        method, layer = _make_online_mxfp8_layer(48, 64)
        qweight, scale = _cpu_mxfp8_group_quantize(torch.ones((48, 64)))
        layer.weight.data = qweight
        layer.register_parameter(
            "weight_scale_inv", nn.Parameter(scale, requires_grad=False)
        )

        fake_flashinfer = types.ModuleType("flashinfer")
        fake_flashinfer.block_scale_interleave = lambda t: t.clone()
        fake_dg_cfg = types.ModuleType("sglang.srt.layers.deep_gemm_wrapper.configurer")
        fake_dg_cfg.DEEPGEMM_SCALE_UE8M0 = False
        fake_backend = SimpleNamespace(
            is_flashinfer_trtllm=lambda: False,
            is_flashinfer_cutlass=lambda: False,
            is_flashinfer_cutedsl=lambda: False,
            is_xpu_scaled_mm=lambda: False,
            is_gfx95=lambda: False,
            is_deep_gemm=lambda: True,
            is_halops=lambda: False,
        )

        with (
            patch.dict(
                sys.modules,
                {
                    "flashinfer": fake_flashinfer,
                    "sglang.srt.layers.deep_gemm_wrapper.configurer": fake_dg_cfg,
                },
            ),
            patch.object(method, "_mxfp8_below_flashinfer_min", return_value=False),
            patch.object(method, "mxfp8_dense_backend", fake_backend),
            patch(
                "sglang.srt.layers.quantization.fp8.get_platform",
                return_value=SimpleNamespace(is_blackwell=True),
            ),
            patch(
                "sglang.srt.layers.quantization.fp8.is_flashinfer_available",
                return_value=True,
            ),
        ):
            method._process_mxfp8_linear_weight_scale(layer)
            swizzled_ptr = layer.weight_scale_inv_swizzled.data.data_ptr()
            dg_ptr = layer.weight_scale_inv_deepgemm.data.data_ptr()

            layer.weight_scale_inv.data.fill_(128)
            method._process_mxfp8_linear_weight_scale(layer)

        self.assertEqual(layer.weight_scale_inv_swizzled.data.data_ptr(), swizzled_ptr)
        self.assertEqual(layer.weight_scale_inv_deepgemm.data.data_ptr(), dg_ptr)


if __name__ == "__main__":
    unittest.main(verbosity=3)
