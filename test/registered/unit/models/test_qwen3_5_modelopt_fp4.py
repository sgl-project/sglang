"""modelopt_fp4 Qwen3.5: attention exclusion, baked KV-scale loading, and the
dense-MLP SiLU+FP4 fusion."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers.quantization import fp4_utils
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW4A4Fp4,
)
from sglang.srt.layers.quantization.fp4_utils import Fp4GemmRunnerBackend
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    ModelOptFp4LinearMethod,
)
from sglang.srt.layers.quantization.silu_fp4_quant_fusion import (
    can_run_silu_fp4_quant_fusion,
    maybe_enable_silu_fp4_quant_fusion,
    silu_and_mul_fp4_quant,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3_5 import QWEN3_5_KV_SCALE_MAPPER
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


class TestModelOptFp4AttentionExclusion(CustomTestCase):
    def test_moe_only_checkpoint_excludes_attention(self):
        cfg = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo="FP8",
            group_size=16,
            exclude_modules=["*self_attn*", "lm_head"],
        )

        self.assertTrue(cfg.is_layer_excluded("model.layers.0.self_attn.qkv_proj"))
        self.assertTrue(cfg.is_layer_excluded("lm_head"))
        self.assertFalse(
            cfg.is_layer_excluded("model.layers.0.mlp.experts.3.gate_up_proj")
        )

    def test_uniform_w4a4_checkpoint_quantizes_attention(self):
        cfg = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo="FP8",
            group_size=16,
            exclude_modules=["lm_head"],
        )

        self.assertFalse(cfg.is_layer_excluded("model.layers.0.self_attn.qkv_proj"))
        self.assertFalse(
            cfg.is_layer_excluded("model.layers.0.linear_attn.in_proj_qkvz")
        )
        self.assertTrue(cfg.is_layer_excluded("lm_head"))


class TestQwen3_5KvScaleMapper(CustomTestCase):
    def test_maps_baked_kv_scale_names_onto_radix_attention(self):
        weights = [
            ("model.layers.3.self_attn.k_proj.k_scale", torch.tensor(0.0347)),
            ("model.layers.3.self_attn.v_proj.v_scale", torch.tensor(0.0128)),
        ]

        mapped = list(QWEN3_5_KV_SCALE_MAPPER.apply(weights))

        self.assertEqual(
            [name for name, _ in mapped],
            ["model.layers.3.attn.k_scale", "model.layers.3.attn.v_scale"],
        )
        torch.testing.assert_close(mapped[0][1], torch.tensor(0.0347))
        torch.testing.assert_close(mapped[1][1], torch.tensor(0.0128))

    def test_mapped_scale_loads_via_default_weight_loader(self):
        # default_weight_loader's scalar path tolerates a 0-dim param vs a shape-[1] tensor.
        scale_param = torch.nn.Parameter(
            torch.tensor(-1.0, dtype=torch.float32), requires_grad=False
        )
        loaded_weight = torch.tensor([0.0347], dtype=torch.float32)

        weight_loader = getattr(scale_param, "weight_loader", default_weight_loader)
        weight_loader(scale_param, loaded_weight)

        self.assertAlmostEqual(scale_param.item(), 0.0347, places=6)


class TestSiluFp4QuantFusionGates(CustomTestCase):
    @staticmethod
    def _enabled_mlp(down_proj) -> SimpleNamespace:
        return SimpleNamespace(_enable_silu_fp4_quant_fusion=True, down_proj=down_proj)

    def test_skips_a_lora_wrapped_down_proj(self):
        # Shaped like RowParallelLinearWithLoRA: a base_layer, no params_dtype.
        mlp = self._enabled_mlp(SimpleNamespace(base_layer=SimpleNamespace()))
        self.assertFalse(can_run_silu_fp4_quant_fusion(mlp, torch.empty(2, 32)))

    def test_skips_an_activation_of_another_dtype(self):
        mlp = self._enabled_mlp(SimpleNamespace(params_dtype=torch.bfloat16))
        x = torch.empty(2, 32, dtype=torch.float16)
        self.assertFalse(can_run_silu_fp4_quant_fusion(mlp, x))
        self.assertTrue(can_run_silu_fp4_quant_fusion(mlp, x.bfloat16()))

    @staticmethod
    def _fusion_turns_on(
        *, is_awq: bool, backend: Fp4GemmRunnerBackend, down_proj_k: int = 128
    ) -> bool:
        method = MagicMock(spec=ModelOptFp4LinearMethod, quant_mode="w4a4")
        method.quant_config = SimpleNamespace(is_awq=is_awq)
        mlp = SimpleNamespace(
            _enable_silu_fp4_quant_fusion=False,
            gate_up_proj=SimpleNamespace(quant_method=method),
            down_proj=SimpleNamespace(
                quant_method=method, input_size_per_partition=down_proj_k
            ),
        )
        flashinfer = SimpleNamespace(silu_and_mul_scaled_nvfp4_experts_quantize=None)
        with (
            patch.dict(sys.modules, {"flashinfer": flashinfer}),
            patch.object(fp4_utils, "FP4_GEMM_RUNNER_BACKEND", backend),
        ):
            maybe_enable_silu_fp4_quant_fusion(mlp)
        return mlp._enable_silu_fp4_quant_fusion

    def test_stays_off_for_nvfp4_awq(self):
        self.assertFalse(
            self._fusion_turns_on(
                is_awq=True, backend=Fp4GemmRunnerBackend.FLASHINFER_CUTLASS
            )
        )

    def test_stays_off_when_k_is_not_a_multiple_of_64(self):
        """K = 1376 pads the scale columns; the kernel never writes the padding."""
        self.assertFalse(
            self._fusion_turns_on(
                is_awq=False,
                backend=Fp4GemmRunnerBackend.FLASHINFER_CUTLASS,
                down_proj_k=1376,
            )
        )

    def test_stays_off_for_the_marlin_backend(self):
        self.assertFalse(
            self._fusion_turns_on(is_awq=False, backend=Fp4GemmRunnerBackend.MARLIN)
        )


class TestSiluFp4QuantFusionCompressedTensors(CustomTestCase):
    @staticmethod
    def _mlp(gate_up_scheme, down_scheme, down_proj_k: int = 128) -> SimpleNamespace:
        return SimpleNamespace(
            _enable_silu_fp4_quant_fusion=False,
            _masked_m_cache={},
            _down_input_scale_inv_1d=None,
            gate_up_proj=SimpleNamespace(quant_method=object(), scheme=gate_up_scheme),
            down_proj=SimpleNamespace(
                quant_method=object(),
                scheme=down_scheme,
                input_size_per_partition=down_proj_k,
                _accepts_prequantized_fp4=False,
            ),
        )

    def test_quantizes_with_the_down_proj_input_global_scale(self):
        mlp = self._mlp(CompressedTensorsW4A4Fp4(), CompressedTensorsW4A4Fp4())
        mlp.down_proj.input_global_scale = torch.tensor(42.0)
        self.assertEqual(self._fused_scale(mlp), [42.0])

    def test_modelopt_quantizes_with_the_down_proj_input_scale_inv(self):
        mlp = self._mlp(None, None)
        mlp.down_proj.input_scale_inv = torch.tensor([7.0])
        self.assertEqual(self._fused_scale(mlp), [7.0])

    def test_reuses_masked_m_tensor_across_mlps_on_same_device(self):
        mlp_a = self._mlp(None, None)
        mlp_b = self._mlp(None, None)
        mlp_a.down_proj.input_scale_inv = torch.tensor([1.0])
        mlp_b.down_proj.input_scale_inv = torch.tensor([2.0])
        seen_masked_m = []

        def fake_kernel(x, masked_m, global_scale):
            seen_masked_m.append(masked_m)
            m, k = x.shape[1], x.shape[2] // 2
            return (
                torch.zeros(m, k // 2, 1, dtype=torch.uint8),
                torch.zeros(32, 4, 1, 4, k // 64, 1, dtype=torch.uint8),
            )

        flashinfer = SimpleNamespace(
            silu_and_mul_scaled_nvfp4_experts_quantize=fake_kernel
        )
        with patch.dict(sys.modules, {"flashinfer": flashinfer}):
            silu_and_mul_fp4_quant(mlp_a, torch.zeros(16, 256, dtype=torch.bfloat16))
            silu_and_mul_fp4_quant(mlp_b, torch.zeros(16, 256, dtype=torch.bfloat16))
            # A cold shape during CUDA graph capture reuses the pre-built table
            # without recording torch.full.
            with (
                patch.object(torch.Tensor, "is_cuda", property(lambda _self: True)),
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=True
                ),
                patch.object(
                    torch,
                    "full",
                    side_effect=AssertionError("torch.full must not run in capture"),
                ),
            ):
                silu_and_mul_fp4_quant(
                    mlp_a, torch.zeros(37, 256, dtype=torch.bfloat16)
                )
                silu_and_mul_fp4_quant(
                    mlp_b, torch.zeros(37, 256, dtype=torch.bfloat16)
                )
        self.assertEqual(len(seen_masked_m), 4)
        self.assertIs(seen_masked_m[0], seen_masked_m[1])
        self.assertEqual(seen_masked_m[0].tolist(), [16])
        self.assertIs(seen_masked_m[2], seen_masked_m[3])
        self.assertEqual(seen_masked_m[2].tolist(), [37])

    def test_nvfp4_norm_quant_skips_lora_and_reads_live_scale(self):
        from sglang.srt.layers.quantization.nvfp4_norm_quant_fusion import (
            can_enable_nvfp4_norm_quant_fusion,
            get_nvfp4_input_scale,
            maybe_enable_nvfp4_norm_quant_fusion,
        )

        linear = SimpleNamespace(
            quant_method=None,
            scheme=CompressedTensorsW4A4Fp4(),
            input_size_per_partition=128,
            input_global_scale=torch.tensor(3.0),
        )
        with (
            patch(
                "sglang.srt.layers.quantization.nvfp4_norm_quant_fusion.is_cuda",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.quantization.nvfp4_norm_quant_fusion.get_platform",
                return_value=SimpleNamespace(is_sm100=True),
            ),
            patch(
                "sglang.srt.layers.quantization.fp4_utils.get_fp4_gemm_runner_backend",
                return_value=Fp4GemmRunnerBackend.FLASHINFER_CUTLASS,
            ),
        ):
            with patch(
                "sglang.srt.layers.quantization.nvfp4_norm_quant_fusion.get_lora",
                return_value=SimpleNamespace(enable_lora=False, lora_paths=None),
            ):
                self.assertTrue(can_enable_nvfp4_norm_quant_fusion(linear))
            with patch(
                "sglang.srt.layers.quantization.nvfp4_norm_quant_fusion.get_lora",
                return_value=SimpleNamespace(enable_lora=True, lora_paths=None),
            ):
                self.assertFalse(can_enable_nvfp4_norm_quant_fusion(linear))
            with patch(
                "sglang.srt.layers.quantization.nvfp4_norm_quant_fusion.get_lora",
                return_value=SimpleNamespace(enable_lora=None, lora_paths={"a": "/x"}),
            ):
                self.assertFalse(can_enable_nvfp4_norm_quant_fusion(linear))
            with patch(
                "sglang.srt.layers.quantization.nvfp4_norm_quant_fusion.get_lora",
                return_value=SimpleNamespace(enable_lora=False, lora_paths={"a": "/x"}),
            ):
                self.assertTrue(maybe_enable_nvfp4_norm_quant_fusion(linear))

        self.assertEqual(linear._nvfp4_input_scale_attr, "input_global_scale")
        self.assertEqual(get_nvfp4_input_scale(linear).item(), 3.0)
        updated = torch.tensor(9.5)
        linear.input_global_scale = updated
        self.assertIs(get_nvfp4_input_scale(linear), updated)

    @staticmethod
    def _fused_scale(mlp) -> list:
        seen = {}

        def fake_kernel(x, masked_m, global_scale):
            seen["scale"] = global_scale
            m, k = x.shape[1], x.shape[2] // 2
            # Expert-grouped layouts for one expert of m <= 128 rows.
            return (
                torch.zeros(m, k // 2, 1, dtype=torch.uint8),
                torch.zeros(32, 4, 1, 4, k // 64, 1, dtype=torch.uint8),
            )

        flashinfer = SimpleNamespace(
            silu_and_mul_scaled_nvfp4_experts_quantize=fake_kernel
        )
        with patch.dict(sys.modules, {"flashinfer": flashinfer}):
            x_fp4, x_sf = silu_and_mul_fp4_quant(
                mlp, torch.zeros(8, 256, dtype=torch.bfloat16)
            )
        assert tuple(x_fp4.shape) == (8, 64) and tuple(x_sf.shape) == (128, 8)
        return seen["scale"].tolist()


if __name__ == "__main__":
    unittest.main()
