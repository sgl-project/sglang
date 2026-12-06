"""Unit tests for sglang.srt.hardware_backend.npu.moe.activation."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu.moe import activation as act_mod
from sglang.srt.hardware_backend.npu.moe.activation import (
    AllGatherActivationWrapper,
    NPUGeluAndMul,
    NPUSitu,
    NPUSituMXFP8Quant,
    NPUSwiglu,
    NPUSwigluDeepEPKernel,
    NPUSwigluMxfp8Quant,
    NPUSwigluOAI,
    NPUSwigluQuant,
    NPUSwigluQuantWithScales,
    NPUSwigluStepAndMul,
    NPUSwigluWithLimit,
    _clipped_swiglu_quant,
    get_swiglu_variant,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")


def _npu_ops(**ops):
    return patch.object(torch.ops, "npu", SimpleNamespace(**ops), create=True)


def _activation_kernels(**kernels):
    """Stub sgl_kernel_npu.operators.activation for the lazy imports."""
    module = types.ModuleType("sgl_kernel_npu.operators.activation")
    defaults = {
        "swiglu_quant": MagicMock(return_value=("quant", "scale")),
        "swiglu_oai_quant": MagicMock(return_value=("oai_quant", "scale")),
        "swiglu_oai": MagicMock(return_value="oai"),
        "situ": MagicMock(return_value=("situ", "scale")),
        "situ_mxfp8_quant": MagicMock(return_value=("situ_mx", "scale")),
        "swiglu_group_quant": MagicMock(return_value=("mx", "scale", None)),
    }
    defaults.update(kernels)
    for name, value in defaults.items():
        setattr(module, name, value)
    stubs = {
        "sgl_kernel_npu": types.ModuleType("sgl_kernel_npu"),
        "sgl_kernel_npu.operators": types.ModuleType("sgl_kernel_npu.operators"),
        "sgl_kernel_npu.operators.activation": module,
    }
    return patch.dict(sys.modules, stubs), module


class TestNPUSwiglu(CustomTestCase):
    def test_delegates_to_npu_op(self):
        op = MagicMock(return_value="swiglu")
        x = torch.zeros(2, 4)
        with patch.object(
            act_mod, "npu_activation_ops", SimpleNamespace(swiglu=op), create=True
        ):
            out, scale = NPUSwiglu()._apply_activation(x)
        self.assertEqual(out, "swiglu")
        self.assertIsNone(scale)
        op.assert_called_once_with(x)


class TestNPUSwigluWithLimit(CustomTestCase):
    def test_clips_and_preserves_dtype(self):
        x = torch.tensor([[100.0, -100.0, 100.0, -100.0]])
        out, scale = NPUSwigluWithLimit(limit=7.0)._apply_activation(x)
        self.assertIsNone(scale)
        self.assertEqual(out.dtype, x.dtype)
        # gate = x[..., :2] clamped to 7, up = x[..., 2:] clamped to 7.
        expected = torch.nn.functional.silu(torch.tensor([7.0])) * torch.tensor([7.0])
        self.assertAlmostEqual(float(out[0, 0]), float(expected), places=6)


class TestNPUSwigluQuant(CustomTestCase):
    def test_returns_quant_output_and_scale(self):
        op = MagicMock(return_value=("q", "scale"))
        with _npu_ops(npu_dequant_swiglu_quant=op):
            out, scale = NPUSwigluQuant()._apply_activation(torch.zeros(2, 4))
        self.assertEqual(out, "q")
        self.assertEqual(scale, "scale")
        kwargs = op.call_args.kwargs
        self.assertEqual(kwargs["quant_mode"], 1)
        self.assertTrue(kwargs["activate_left"])

    def test_clipped_swiglu_quant_and_group_masking(self):
        q, scale = NPUSwigluQuant(swiglu_limit=7.0)._apply_activation(
            torch.tensor([[100.0, -100.0, 100.0, 100.0]])
        )
        self.assertEqual((q.dtype, scale.dtype), (torch.int8, torch.float32))
        self.assertEqual(int(q[0, 0]), 127)
        # 3D fixed-capacity buffer: unused rows beyond counts are zero-masked before SiLU.
        x3d = torch.full((2, 3, 4), float("nan"))
        x3d[0, :1] = 1.0
        x3d[1, :2] = 2.0
        q3d, scale3d = _clipped_swiglu_quant(x3d, 7.0, torch.tensor([1, 2]), 1)
        self.assertFalse(torch.isnan(scale3d).any())
        self.assertTrue(torch.all(q3d[0, 1:] == 0))
        self.assertTrue(torch.all(q3d[1, 2:] == 0))
        # Cumulative (type 0) 2D masking also avoids trailing NaNs; bad type raises.
        x2d = torch.full((4, 4), float("nan"))
        x2d[:3] = 1.0
        q2d, _ = _clipped_swiglu_quant(x2d, 7.0, torch.tensor([1, 3]), 0)
        self.assertTrue(torch.all(q2d[3:] == 0))
        with self.assertRaises(ValueError):
            _clipped_swiglu_quant(x2d, 7.0, torch.tensor([1, 3]), 2)


class TestNPUSwigluQuantWithScales(CustomTestCase):
    def test_forwards_all_scales(self):
        op = MagicMock(return_value=("q", "scale"))
        with _npu_ops(npu_dequant_swiglu_quant=op):
            out, scale = NPUSwigluQuantWithScales()._apply_activation(
                torch.zeros(2, 4),
                weight_scale="ws",
                activation_scale="as",
                group_index="gi",
                bias="b",
                quant_scale="qs",
                quant_offset="qo",
            )
        self.assertEqual((out, scale), ("q", "scale"))
        kwargs = op.call_args.kwargs
        self.assertEqual(kwargs["weight_scale"], "ws")
        self.assertEqual(kwargs["activation_scale"], "as")
        self.assertEqual(kwargs["group_index"], "gi")
        self.assertEqual(kwargs["bias"], "b")
        self.assertEqual(kwargs["quant_scale"], "qs")
        self.assertEqual(kwargs["quant_offset"], "qo")


class TestNPUSwigluDeepEPKernel(CustomTestCase):
    def test_selects_plain_kernel_without_alpha(self):
        patcher, module = _activation_kernels()
        with patcher:
            kernel = NPUSwigluDeepEPKernel(need_quant=True)
        self.assertIs(kernel._kernel, module.swiglu_quant)
        self.assertFalse(kernel._use_oai)

    def test_selects_oai_kernel_with_alpha_and_limit(self):
        patcher, module = _activation_kernels()
        with patcher:
            kernel = NPUSwigluDeepEPKernel(alpha=1.0, limit=7.0)
        self.assertIs(kernel._kernel, module.swiglu_oai_quant)
        self.assertTrue(kernel._use_oai)

    def test_apply_oai_passes_alpha_and_limit(self):
        patcher, module = _activation_kernels()
        with patcher:
            kernel = NPUSwigluDeepEPKernel(alpha=1.0, limit=7.0)
            out, scale = kernel._apply_activation(torch.zeros(2, 4), "gl", 1)
        self.assertEqual((out, scale), ("oai_quant", "scale"))
        kwargs = module.swiglu_oai_quant.call_args.kwargs
        self.assertEqual(kwargs["group_list"], "gl")
        self.assertEqual(kwargs["group_list_type"], 1)

    def test_apply_plain_without_quant_returns_no_scale(self):
        patcher, module = _activation_kernels()
        with patcher:
            kernel = NPUSwigluDeepEPKernel(need_quant=False)
            out, scale = kernel._apply_activation(torch.zeros(2, 4), "gl", 1)
        self.assertEqual(out, "quant")
        self.assertIsNone(scale)
        module.swiglu_quant.assert_called_once()


class TestSituVariants(CustomTestCase):
    def test_situ_forwards_params(self):
        patcher, module = _activation_kernels()
        with patcher:
            kernel = NPUSitu(need_quant=True, beta=2.0, linear_beta=10.0)
            out = kernel._apply_activation(torch.zeros(2, 4), "gl", 1)
        self.assertEqual(out, ("situ", "scale"))
        kwargs = module.situ.call_args.kwargs
        self.assertTrue(kwargs["need_quant"])
        self.assertEqual(kwargs["beta"], 2.0)
        self.assertEqual(kwargs["linear_beta"], 10.0)

    def test_situ_linear_beta_none(self):
        patcher, module = _activation_kernels()
        with patcher:
            kernel = NPUSitu(need_quant=False, linear_beta=None)
            kernel._apply_activation(torch.zeros(2, 4), "gl", 0)
        self.assertIsNone(module.situ.call_args.kwargs["linear_beta"])

    def test_situ_mxfp8_forwards_params(self):
        patcher, module = _activation_kernels()
        with patcher:
            kernel = NPUSituMXFP8Quant(beta=3.0, linear_beta=20.0)
            out = kernel._apply_activation(torch.zeros(2, 4), "gl", 1)
        self.assertEqual(out, ("situ_mx", "scale"))
        kwargs = module.situ_mxfp8_quant.call_args.kwargs
        self.assertEqual(kwargs["beta"], 3.0)
        self.assertEqual(kwargs["linear_beta"], 20.0)


class TestGeluAndMul(CustomTestCase):
    def test_matches_reference(self):
        x = torch.randn(3, 8)
        out, scale = NPUGeluAndMul()._apply_activation(x)
        self.assertIsNone(scale)
        expected = torch.nn.functional.gelu(x[..., :4], approximate="tanh") * x[..., 4:]
        self.assertTrue(torch.allclose(out, expected, atol=1e-5))


class TestSwigluOAI(CustomTestCase):
    def test_defaults_to_alpha_one(self):
        patcher, module = _activation_kernels()
        with patcher:
            out, scale = NPUSwigluOAI()._apply_activation(torch.zeros(2, 8))
        self.assertEqual((out, scale), ("oai", None))
        args = module.swiglu_oai.call_args.args
        self.assertEqual(args[1], 8)
        self.assertEqual(args[2], 1.0)
        self.assertIsNone(args[3])

    def test_uses_runner_config(self):
        patcher, module = _activation_kernels()
        config = SimpleNamespace(gemm1_alpha=1.5, gemm1_clamp_limit=9.0)
        with patcher:
            NPUSwigluOAI(config)._apply_activation(torch.zeros(2, 8))
        args = module.swiglu_oai.call_args.args
        self.assertEqual(args[2], 1.5)
        self.assertEqual(args[3], 9.0)


class TestSwigluStepAndMul(CustomTestCase):
    def test_without_clamp_uses_npu_swiglu(self):
        op = MagicMock(return_value="swiglu")
        x = torch.zeros(2, 4)
        with patch.object(
            act_mod, "npu_activation_ops", SimpleNamespace(swiglu=op), create=True
        ):
            out, scale = NPUSwigluStepAndMul()._apply_activation(x)
        self.assertEqual(out, "swiglu")
        self.assertIsNone(scale)
        op.assert_called_once_with(x)

    def test_with_clamp_uses_local_kernel(self):
        x = torch.tensor([[100.0, 100.0, 100.0, 100.0]])
        out, scale = NPUSwigluStepAndMul(clamp_limit=7.0)._apply_activation(x)
        self.assertIsNone(scale)
        # clamp happens after SiLU on the gate, so the product saturates at 7 * 7.
        self.assertAlmostEqual(float(out[0, 0]), 49.0, places=4)

    def test_static_kernel_clips(self):
        x = torch.tensor([[-1.0, 7.0, 1.0, 1.0]])
        out = NPUSwigluStepAndMul._swiglustep_and_mul(x, limit=1.0)
        # gate: silu(-1) kept, silu(7) clamped to 1; up is 1 for both rows.
        self.assertAlmostEqual(float(out[0, 0]), -0.2689414, places=5)
        self.assertAlmostEqual(float(out[0, 1]), 1.0, places=5)


class TestSwigluMxfp8Quant(CustomTestCase):
    def test_rejects_cumulative_group_list(self):
        with self.assertRaises(ValueError):
            NPUSwigluMxfp8Quant(limit=7.0)._apply_activation(torch.zeros(2, 4), "gl", 0)

    def test_forwards_quant_contract(self):
        patcher, module = _activation_kernels()
        with patcher:
            out, scale = NPUSwigluMxfp8Quant(limit=7.0)._apply_activation(
                torch.zeros(2, 4), "gl", 1
            )
        self.assertEqual((out, scale), ("mx", "scale"))
        kwargs = module.swiglu_group_quant.call_args.kwargs
        self.assertEqual(kwargs["quant_mode"], 2)
        self.assertEqual(kwargs["group_list_type"], 0)
        self.assertEqual(kwargs["clamp_value"], 7.0)


class TestAllGatherWrapper(CustomTestCase):
    def test_single_tp_skips_gather(self):
        inner = MagicMock()
        inner._apply_activation.return_value = ("out", "scale")
        wrapper = AllGatherActivationWrapper(inner, dim=1)
        with (
            patch.object(
                act_mod,
                "get_parallel",
                MagicMock(return_value=SimpleNamespace(tp_size=1)),
            ),
            patch.object(act_mod, "tensor_model_parallel_all_gather") as gather,
        ):
            out, scale = wrapper._apply_activation(torch.zeros(2, 4))
        self.assertEqual((out, scale), ("out", "scale"))
        gather.assert_not_called()

    def test_multi_tp_all_gathers(self):
        inner = MagicMock()
        inner._apply_activation.return_value = ("out", "scale")
        wrapper = AllGatherActivationWrapper(inner, dim=1)
        with (
            patch.object(
                act_mod,
                "get_parallel",
                MagicMock(return_value=SimpleNamespace(tp_size=2)),
            ),
            patch.object(
                act_mod, "tensor_model_parallel_all_gather", MagicMock(return_value="g")
            ) as gather,
        ):
            out, scale = wrapper._apply_activation(torch.zeros(2, 4))
        self.assertEqual(out, "g")
        gather.assert_called_once_with("out", dim=1)


class TestGetSwigluVariant(CustomTestCase):
    def test_maps_known_names(self):
        self.assertIsInstance(get_swiglu_variant("standard"), NPUSwiglu)
        self.assertIsInstance(
            get_swiglu_variant("dequant_swiglu_quant"), NPUSwigluQuant
        )
        self.assertIsInstance(
            get_swiglu_variant("dequant_swiglu_quant_with_scales"),
            NPUSwigluQuantWithScales,
        )
        self.assertIsInstance(get_swiglu_variant("gelu_and_mul"), NPUGeluAndMul)

    def test_deepep_variant_uses_construction_kwargs(self):
        patcher, _ = _activation_kernels()
        with patcher:
            variant = get_swiglu_variant("swiglu_quant_deepep_kernel")
            explicit = NPUSwigluDeepEPKernel(alpha=1.0, limit=7.0)
        self.assertIsInstance(variant, NPUSwigluDeepEPKernel)
        # The factory builds the no-alpha form; alpha/limit are passed by the runner.
        self.assertFalse(variant._use_oai)
        self.assertTrue(explicit._use_oai)

    def test_oai_and_step_variants(self):
        patcher, _ = _activation_kernels()
        with patcher:
            self.assertIsInstance(get_swiglu_variant("swiglu_oai"), NPUSwigluOAI)
        step = get_swiglu_variant("swiglustep_and_mul", clamp_limit=5.0)
        self.assertIsInstance(step, NPUSwigluStepAndMul)
        self.assertEqual(step._clamp_limit, 5.0)

    def test_unknown_variant_raises(self):
        with self.assertRaises(ValueError):
            get_swiglu_variant("nope")


if __name__ == "__main__":
    unittest.main()
