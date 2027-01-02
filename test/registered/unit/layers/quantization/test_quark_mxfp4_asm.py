"""CPU-only tests for Quark MXFP4 AITER layouts."""

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=5, stage="base-b", runner_config="1-gpu-small-amd")

import importlib
import sys
import unittest
from unittest import mock

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from sglang.srt.layers.quantization.quark.schemes import quark_w4a4_mxfp4
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4 import (
    _asm_fp4_prequantized_input,
    _shuffle_asm_fp4_act_scale,
    _swizzle_asm_fp4_scale,
)
from sglang.srt.utils import is_hip
from sglang.test.test_utils import CustomTestCase


class TestQuarkMxfp4AsmScaleLayout(CustomTestCase):
    def test_swizzle_matches_aiter_tile_permutation(self):
        scale = torch.arange(32 * 8, dtype=torch.int32).view(32, 8)
        expected = (
            scale.view(1, 2, 16, 1, 2, 4, 1)
            .permute(0, 3, 5, 2, 4, 1, 6)
            .contiguous()
            .view(32, 8)
        )
        actual = _swizzle_asm_fp4_scale(scale)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(actual.shape, scale.shape)
        self.assertTrue(actual.is_contiguous())


class TestQuarkMxfp4AsmTupleInput(CustomTestCase):
    def test_act_scale_shuffle_matches_aiter_padded_layout(self):
        """Row-major (M, K/32) activation scales from the Triton fused-quant
        kernels must land in the (pad256(M), pad8(K/32)) tile order that
        per_1x32_f4_quant(shuffle=True) emits, with E8M0 1.0 in the padding."""
        rows, cols = 3, 6
        scale = torch.randint(0, 0x7F, (rows, cols), dtype=torch.uint8)

        shuffled = _shuffle_asm_fp4_act_scale(scale)

        self.assertEqual(shuffled.dtype, torch.float8_e8m0fnu)
        self.assertEqual(tuple(shuffled.shape), (256, 8))
        # Invert the AITER tile permutation (0, 3, 5, 2, 4, 1, 6).
        unshuffled = (
            shuffled.view(torch.uint8)
            .view(256 // 32, 8 // 8, 4, 16, 2, 2, 1)
            .permute(0, 5, 3, 1, 4, 2, 6)
            .reshape(256, 8)
        )
        expected = torch.full((256, 8), 0x7F, dtype=torch.uint8)
        expected[:rows, :cols] = scale
        torch.testing.assert_close(unshuffled, expected, rtol=0, atol=0)

    def test_only_quantized_pair_is_accepted(self):
        rows, k = 4, 64
        x_q = torch.zeros((rows, k // 2), dtype=torch.uint8)
        x_scales = torch.full((rows, k // 32), 0x7F, dtype=torch.uint8)

        a, a_scales = _asm_fp4_prequantized_input((x_q, x_scales))
        self.assertEqual(a.dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(a.data_ptr(), x_q.data_ptr())
        self.assertEqual(tuple(a_scales.shape), (256, 8))

        # The 3- and 5-tuples ask for Triton-only fused epilogues; they must not
        # be silently unpacked as (x, x_scales).
        for fused in ((x_q, x_scales, torch.empty(0)), (x_q,) * 5):
            with self.assertRaises(NotImplementedError):
                _asm_fp4_prequantized_input(fused)


class TestQuarkMxfp4AsmNarrowLayer(CustomTestCase):
    def test_narrow_layer_stays_on_triton(self):
        """With the ASM flag on, a layer with N <= 128 (Qwen3.8 GDN in_proj_ba,
        N=96) must keep the Triton GEMM: AITER's untuned ASM heuristic returns
        wrong rows 1..M-1 for it at small batch sizes."""
        n, k = 96, 5120
        layer = torch.nn.Module()
        weight = torch.nn.Parameter(
            torch.zeros((n, k // 2), dtype=torch.uint8), requires_grad=False
        )
        layer.weight = weight
        layer.weight_scale = torch.nn.Parameter(
            torch.zeros((n, k // 32), dtype=torch.uint8), requires_grad=False
        )
        scheme = quark_w4a4_mxfp4.QuarkW4A4MXFP4({}, {})

        with (
            mock.patch.object(quark_w4a4_mxfp4, "_use_aiter_asm_fp4_gemm", True),
            mock.patch.object(
                quark_w4a4_mxfp4, "is_gfx95_supported", return_value=True
            ),
            mock.patch.object(quark_w4a4_mxfp4, "_dequant_linear_to_bf16", False),
        ):
            scheme.process_weights_after_loading(layer)

        self.assertFalse(layer.use_aiter_asm_fp4_gemm)
        self.assertIs(layer.weight, weight)


class TestQuarkMxfp4LazyAiterImport(CustomTestCase):
    def test_module_imports_without_aiter_mxfp4_kernels(self):
        """Importing the scheme on ROCm must not need AITER's MXFP4 kernels:
        every ROCm model imports this module, and older AITER builds lack them."""
        blocked = {
            name: None
            for name in (
                "aiter.ops.triton.gemm",
                "aiter.ops.triton.gemm.fused",
                "aiter.ops.triton.gemm.fused.fused_gemm_afp4wfp4_split_cat",
                "aiter.ops.triton.gemm_afp4wfp4",
                "aiter.ops.triton.gemm_afp4wfp4_pre_quant_atomic",
            )
        }
        try:
            with (
                mock.patch.dict(sys.modules, blocked),
                mock.patch("sglang.srt.utils.is_hip", return_value=True),
                mock.patch(
                    "sglang.srt.utils.custom_op.direct_register_custom_op"
                ) as register,
            ):
                module = importlib.reload(quark_w4a4_mxfp4)
                self.assertTrue(module._is_hip)
                self.assertTrue(register.called)
                for mod_name, op_name in module._AITER_MXFP4_TRITON_OPS[1:]:
                    with self.assertRaisesRegex(ImportError, f"{mod_name}.{op_name}"):
                        module._aiter_mxfp4_op(mod_name, op_name)
                # The MXFP4 scheme resolves its kernels at construction, so a
                # partial AITER fails at model load, not during graph capture.
                with self.assertRaisesRegex(
                    ImportError, "Quark MXFP4 on ROCm requires"
                ):
                    module.QuarkW4A4MXFP4({}, {})
        finally:
            importlib.reload(quark_w4a4_mxfp4)

    def test_constructor_binds_quant_callable_before_forward(self):
        module = quark_w4a4_mxfp4
        kernel = mock.Mock(return_value=("quantized", "scales"))
        bindings = {
            "_bound_" + name: getattr(module, "_bound_" + name)
            for _, name in module._AITER_MXFP4_TRITON_OPS
        }
        with (
            mock.patch.object(module, "_is_hip", True),
            mock.patch.object(module, "_dequant_linear_to_bf16", False),
            mock.patch.object(module, "_use_aiter_asm_fp4_gemm", False),
            mock.patch.object(
                module, "_aiter_mxfp4_op", return_value=kernel
            ) as resolve,
        ):
            try:
                module.QuarkW4A4MXFP4({}, {})
                assert resolve.call_count == len(module._AITER_MXFP4_TRITON_OPS)
                resolve.side_effect = AssertionError("resolver in forward")
                for _ in range(3):
                    assert module._dynamic_mxfp4_quant_orig("input") == (
                        "quantized",
                        "scales",
                    )
                assert kernel.call_count == 3
            finally:
                for name, value in bindings.items():
                    setattr(module, name, value)

    def test_direct_first_use_binds_once(self):
        module = quark_w4a4_mxfp4
        kernel = mock.Mock(return_value="result")
        with (
            mock.patch.object(
                module,
                "_bound_dynamic_mxfp4_quant",
                module._lazy_aiter_mxfp4_op(
                    "aiter.ops.triton.quant", "dynamic_mxfp4_quant"
                ),
            ),
            mock.patch.object(
                module, "_aiter_mxfp4_op", return_value=kernel
            ) as resolve,
        ):
            for _ in range(3):
                assert module._dynamic_mxfp4_quant_orig("input") == "result"
            resolve.assert_called_once()
            assert kernel.call_count == 3

    def test_failed_lookup_is_cached(self):
        with (
            mock.patch.dict(quark_w4a4_mxfp4._aiter_mxfp4_ops, clear=True),
            mock.patch.object(
                quark_w4a4_mxfp4.importlib,
                "import_module",
                side_effect=ModuleNotFoundError("No module named 'aiter.x'"),
            ) as import_module,
        ):
            for _ in range(3):
                with self.assertRaisesRegex(ImportError, "aiter.x.op") as ctx:
                    quark_w4a4_mxfp4._aiter_mxfp4_op("aiter.x", "op")
                self.assertIsInstance(ctx.exception.__cause__, ModuleNotFoundError)
            import_module.assert_called_once_with("aiter.x")

    def test_successful_lookup_is_cached(self):
        kernel = object()
        with (
            mock.patch.dict(quark_w4a4_mxfp4._aiter_mxfp4_ops, clear=True),
            mock.patch.object(
                quark_w4a4_mxfp4.importlib,
                "import_module",
                return_value=mock.Mock(op=kernel),
            ) as import_module,
        ):
            for _ in range(3):
                self.assertIs(quark_w4a4_mxfp4._aiter_mxfp4_op("aiter.x", "op"), kernel)
            import_module.assert_called_once_with("aiter.x")


@unittest.skipUnless(is_hip(), "needs a ROCm build with aiter")
class TestQuarkMxfp4DynamicQuantFake(CustomTestCase):
    def test_fake_scale_matches_aiter_column_major_layout(self):
        """The fake must report aiter's column-major (1, M) scale strides;
        any other layout fails Inductor's assert_size_stride under torch.compile."""
        m, n = 37, 2080
        with FakeTensorMode():
            x = torch.empty((m, n), dtype=torch.bfloat16)
            x_fp4, scale = torch.ops.sglang.aiter_dynamic_mxfp4_quant(x)

        self.assertEqual(tuple(x_fp4.shape), (m, n // 2))
        self.assertEqual(tuple(scale.shape), (m, n // 32))
        self.assertEqual(scale.stride(), (1, m))


if __name__ == "__main__":
    unittest.main()
