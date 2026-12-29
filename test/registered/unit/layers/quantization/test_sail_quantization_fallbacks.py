"""SAIL FP8 dense, mixed MXFP4 checkpoints and unquantized MoE routing."""

import unittest
from unittest.mock import Mock, patch, sentinel

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization import fp8_utils, mxfp4, unquant
from sglang.srt.runtime_context import get_context, get_flags
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=5, suite="extra-test-1-gpu-ppu")


class TestSailQuantizationFallbacks(CustomTestCase):
    def setUp(self):
        self.enterContext(get_context().override_server_args())
        self.enterContext(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.AUTO, a2a_backend=MoeA2ABackend.NONE
            )
        )
        self.enterContext(patch.object(deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True))

    def test_fp8_disabled_dense_bypasses_sail(self):
        for jit, dense in ((False, True), (True, False)):
            with (
                self.subTest(jit=jit, dense=dense),
                patch.object(deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", jit),
                envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(dense),
                patch.object(
                    fp8_utils,
                    "_sail_channelwise_fp8_linear",
                    side_effect=AssertionError("disabled SAIL helper"),
                ),
                patch.object(
                    fp8_utils, "_apply_fallback_scaled_mm", return_value=sentinel.output
                ),
            ):
                actual = fp8_utils.apply_fp8_linear(
                    torch.ones(2, 4).to(torch.float8_e4m3fn),
                    torch.ones(4, 8).to(torch.float8_e4m3fn),
                    torch.ones(8, 1),
                    torch.ones(2, 1),
                    cutlass_fp8_supported=False,
                )
                self.assertIs(actual, sentinel.output)

    def test_fp8_channelwise_dense_requires_unpadded_row_scales(self):
        from sglang.srt.hardware_backend.sail.quantization import fp8 as sail_fp8

        def gemm(x, scale, weight, weight_scale, out):
            self.assertEqual(scale.shape, (x.shape[0], 1))
            out.copy_((x.float() * scale) @ (weight.float() * weight_scale).t())

        weight = torch.ones(4, 8).to(torch.float8_e4m3fn)
        with (
            envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True),
            patch.object(sail_fp8, "get_device_sm", return_value=90),
            patch.object(fp8_utils, "gemm_nt_f8f8bf16", gemm),
            patch.object(
                fp8_utils, "_apply_fallback_scaled_mm", return_value=sentinel.fallback
            ),
        ):
            for shape, scale, supported in (
                ((2, 3, 4), torch.arange(1, 7).float(), True),
                ((2, 3, 4), torch.ones(()), False),
                ((1, 4), torch.ones(()), True),
            ):
                with self.subTest(shape=shape, scale_shape=scale.shape):
                    actual = fp8_utils.apply_fp8_linear(
                        torch.ones(shape).to(torch.float8_e4m3fn),
                        weight,
                        torch.ones(8, 1),
                        scale,
                        cutlass_fp8_supported=False,
                        pre_quant_output_dtype=torch.float16,
                    )
                    if supported:
                        expected = (
                            (4 * scale).view(*shape[:-1], 1).expand(*shape[:-1], 8)
                        )
                        torch.testing.assert_close(actual, expected.half())
                    else:
                        self.assertIs(actual, sentinel.fallback)

            # Quantization can pad the activation to 17 rows for torch._scaled_mm.
            padded = (torch.ones(17, 4).to(torch.float8_e4m3fn), torch.ones(17, 1))
            with patch.object(fp8_utils, "scaled_fp8_quant", return_value=padded):
                actual = fp8_utils.apply_fp8_linear(
                    torch.ones(2, 3, 4, dtype=torch.bfloat16),
                    weight,
                    torch.ones(8, 1),
                    cutlass_fp8_supported=False,
                    compressed_tensor_quant=True,
                )
                self.assertIs(actual, sentinel.fallback)

    def test_mixed_mxfp4_fused_projections(self):
        from sglang.srt.hardware_backend.sail.quantization import mxfp4 as sail_mxfp4
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod

        metadata = {
            "quant_method": "mxfp4",
            "ignored_layers": ["in_proj_b", "in_proj_a"],
            "fp8_channelwise_layers": ["in_proj_qkv", "in_proj_z"],
            "packed_modules_mapping": {
                "in_proj_ba": ["in_proj_b", "in_proj_a"],
                "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
            },
        }
        with patch.object(sail_mxfp4, "get_device_sm", return_value=90):
            config = mxfp4.Mxfp4Config.from_config(metadata)
            for name, method in (
                ("in_proj_ba", unquant.UnquantizedLinearMethod),
                ("in_proj_qkvz", W8A8Fp8LinearMethod),
                ("other_proj", sail_mxfp4.Mxfp4LinearMethod),
            ):
                with self.subTest(name=name):
                    layer = LinearBase(
                        input_size=128,
                        output_size=128,
                        quant_config=config,
                        prefix=f"model.layers.0.{name}",
                    )
                    self.assertIsInstance(layer.quant_method, method)
            self.assertIsNone(config.get_quant_method(torch.nn.Module(), "self_attn"))

        with patch.object(mxfp4, "_is_sail", False):
            config = mxfp4.Mxfp4Config.from_config(metadata)
            self.assertEqual(config.packed_modules_mapping, {})
            self.assertIsNone(config.ignored_layers)
            self.assertIsNone(config.fp8_channelwise_layers)
            with self.assertRaises(NotImplementedError):
                config.get_quant_method(torch.nn.Module(), "self_attn")

    def test_mxfp4_maps_mixed_precision_layers(self):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod
        from sglang.srt.model_loader.auto_loader import WeightsMapper

        config = mxfp4.Mxfp4Config(
            ignored_layers=["model.block_sparse_moe.gate"],
            fp8_channelwise_layers=[
                "model.block_sparse_moe.shared_experts.gate_proj",
                "model.block_sparse_moe.shared_experts.up_proj",
            ],
            packed_modules_mapping={"gate_up_proj": ["gate_proj", "up_proj"]},
            is_checkpoint_mxfp4_serialized=True,
        )
        config.apply_weight_name_mapper(
            WeightsMapper(orig_to_new_substr={".block_sparse_moe.": ".mlp."})
        )
        for name, method in (
            ("gate", unquant.UnquantizedLinearMethod),
            ("shared_experts.gate_up_proj", W8A8Fp8LinearMethod),
        ):
            layer = LinearBase(
                128, 128, quant_config=config, prefix=f"model.mlp.{name}"
            )
            self.assertIsInstance(layer.quant_method, method)

    def test_int8_maps_shared_expert_ignore_list(self):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
        from sglang.srt.model_loader.auto_loader import WeightsMapper

        prefix = "model.block_sparse_moe.shared_experts"
        config = W8A8Int8Config(
            {
                "ignore": [f"{prefix}.{name}_proj" for name in ("gate", "up", "down")],
                "packed_modules_mapping": {"gate_up_proj": ["gate_proj", "up_proj"]},
            }
        )
        config.apply_weight_name_mapper(
            WeightsMapper(orig_to_new_substr={".block_sparse_moe.": ".mlp."})
        )
        self.assertEqual(config.quant_description["ignore"], config.ignore)
        for name in ("gate_up_proj", "down_proj"):
            layer = LinearBase(
                128, 128, quant_config=config, prefix=f"model.mlp.shared_experts.{name}"
            )
            self.assertIsInstance(layer.quant_method, unquant.UnquantizedLinearMethod)

    def test_int8_maps_ignored_fused_moe(self):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization.w8a8_int8 import (
            W8A8Int8Config,
            W8A8Int8MoEMethod,
        )
        from sglang.srt.model_loader.auto_loader import WeightsMapper

        config = W8A8Int8Config({"ignore": ["model.block_sparse_moe.experts"]})
        config.apply_weight_name_mapper(
            WeightsMapper(orig_to_new_substr={".block_sparse_moe.": ".mlp."})
        )
        layer = Mock(spec=FusedMoE)
        self.assertIsInstance(
            config.get_quant_method(layer, "model.mlp.experts"),
            unquant.UnquantizedFusedMoEMethod,
        )
        self.assertIsInstance(
            config.get_quant_method(layer, "other.mlp.experts"), W8A8Int8MoEMethod
        )

    def test_mxfp4_ignored_draft_moe_preserves_bf16_on_sail_only(self):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        # Routing only needs the layer type. A full MoE allocates expert weights.
        layer = Mock(spec=FusedMoE)
        config = mxfp4.Mxfp4Config(
            ignored_layers=["mtp.layers.0.mlp.experts"],
            is_checkpoint_mxfp4_serialized=True,
        )
        for sail, draft_method in (
            (True, unquant.UnquantizedFusedMoEMethod),
            (False, mxfp4.Mxfp4MoEMethod),
        ):
            with self.subTest(sail=sail), patch.object(mxfp4, "_is_sail", sail):
                self.assertIsInstance(
                    config.get_quant_method(layer, "model.mtp.layers.0.mlp.experts"),
                    draft_method,
                )
                self.assertIsInstance(
                    config.get_quant_method(layer, "model.layers.0.mlp.experts"),
                    mxfp4.Mxfp4MoEMethod,
                )

    def test_unquant_moe_bias_and_activation_guard(self):
        layer = torch.nn.Module()
        for bias, gated, activation, expected in (
            (False, True, "silu", MoeRunnerBackend.DEEP_GEMM),
            (False, True, "situ", MoeRunnerBackend.DEEP_GEMM),
            (True, True, "silu", MoeRunnerBackend.TRITON),
            (False, False, "silu", MoeRunnerBackend.TRITON),
            (False, True, "gelu", MoeRunnerBackend.TRITON),
        ):
            with (
                self.subTest(bias=bias, gated=gated, activation=activation),
                envs.SGLANG_SAIL_DEEPGEMM_MOE.override(True),
            ):
                config = MoeRunnerConfig(activation=activation, is_gated=gated)
                method = unquant.UnquantizedFusedMoEMethod()
                method.with_bias = bias
                method.create_moe_runner(layer, config)
                self.assertIs(method.get_moe_runner_backend(layer), expected)
                if expected == MoeRunnerBackend.TRITON:
                    explicit = unquant.UnquantizedFusedMoEMethod(use_deep_gemm=True)
                    explicit.with_bias = bias
                    with self.assertRaisesRegex(ValueError, "cannot run this layer"):
                        explicit.create_moe_runner(layer, config)


if __name__ == "__main__":
    unittest.main()
