import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

from sglang.srt.layers.linear import MergedColumnParallelLinear, QKVParallelLinear
from sglang.srt.layers.parameter import PerTensorScaleParameter
from sglang.srt.layers.quantization import modelopt_quant
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    ModelOptFp4LinearMethod,
    ModelOptMixedPrecisionConfig,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.glm4_moe import GlmMoeDsaForCausalLM
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestModelOptNvfp4(CustomTestCase):
    def _make_layer(self):
        return MergedColumnParallelLinear(
            input_size=16,
            output_sizes=[16, 16],
            bias=False,
            parallel_group="replicated",
        )

    def _make_qkv_layer(self):
        return QKVParallelLinear(
            hidden_size=16,
            head_size=8,
            total_num_heads=2,
            total_num_kv_heads=2,
            bias=False,
            parallel_group="replicated",
        )

    def test_fused_scalar_scale_load_fills_all_logical_slots(self):
        layer = self._make_layer()
        scale = PerTensorScaleParameter(
            data=torch.empty(2, dtype=torch.float32),
            weight_loader=layer.weight_loader_v2,
        )

        layer.weight_loader_v2(scale, torch.tensor(0.25, dtype=torch.float32))

        torch.testing.assert_close(scale, torch.tensor([0.25, 0.25]))

    def test_fused_scalar_scale_load_rejects_non_scalar(self):
        layer = self._make_layer()
        scale = PerTensorScaleParameter(
            data=torch.empty(2, dtype=torch.float32),
            weight_loader=layer.weight_loader_v2,
        )

        with self.assertRaisesRegex(ValueError, "Expected scalar scale"):
            layer.weight_loader_v2(scale, torch.tensor([0.25, 0.5]))

    def test_explicit_shard_scale_loads_stay_independent(self):
        layer = self._make_layer()
        scale = PerTensorScaleParameter(
            data=torch.empty(2, dtype=torch.float32),
            weight_loader=layer.weight_loader_v2,
        )

        layer.weight_loader_v2(scale, torch.tensor(0.25, dtype=torch.float32), 0)
        layer.weight_loader_v2(scale, torch.tensor(0.5, dtype=torch.float32), 1)

        torch.testing.assert_close(scale, torch.tensor([0.25, 0.5]))

    def test_missing_input_scale_defaults_to_one_and_checkpoint_overwrites(self):
        config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            use_per_token_activation=False,
        )
        layer = nn.Module()
        ModelOptFp4LinearMethod(config).create_weights(
            layer,
            input_size_per_partition=16,
            output_partition_sizes=[16],
            input_size=16,
            output_size=16,
            params_dtype=torch.bfloat16,
            weight_loader=default_weight_loader,
        )

        torch.testing.assert_close(layer.input_scale, torch.ones(1))
        default_weight_loader(layer.input_scale, torch.tensor(0.25))
        torch.testing.assert_close(layer.input_scale, torch.tensor([0.25]))

    def test_shared_expert_fusion_requires_matching_fp4_precision(self):
        quantized_shared = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
        )
        bf16_shared = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            exclude_modules=["model.layers.*.mlp.shared_experts*"],
        )

        gate_only_bf16 = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            exclude_modules=["model.layers.*.mlp.shared_expert_gate"],
        )

        self.assertTrue(quantized_shared.can_fuse_shared_expert())
        self.assertFalse(bf16_shared.can_fuse_shared_expert())
        # Only the gate is BF16 (Qwen3-Next NVFP4): the FP4 body still fuses.
        self.assertTrue(gate_only_bf16.can_fuse_shared_expert())

    def test_mixed_shared_expert_fusion_requires_matching_precision(self):
        layer = "model.layers.3.mlp"
        projections = ("gate_proj", "up_proj", "down_proj")
        for shared_name, shared_projections, excluded, expected in (
            ("shared_experts", (), [], False),  # GLM-5.3 keeps shared experts in BF16.
            ("shared_experts", projections, [], True),
            ("shared_experts", ("gate_proj", "up_proj"), [], False),
            ("shared_experts", ("gate_proj", "down_proj"), [], False),
            ("shared_experts", ("down_proj",), [], False),
            (
                "shared_experts",
                projections,
                ["model.layers.*.mlp.shared_experts*"],
                False,
            ),
            (
                "shared_experts",
                projections,
                ["model.layers.*.mlp.shared_expert_gate"],
                True,
            ),
            (
                "shared_experts",
                projections,
                [
                    f"{layer}.shared_experts.gate_proj",
                    f"{layer}.shared_experts.up_proj",
                ],
                False,
            ),
            ("shared_expert", (), [], False),
            ("shared_expert", projections, [], True),
            # A BF16 MTP layer listed module by module does not veto the table's layers.
            (
                "shared_experts",
                projections,
                [f"model.layers.61.mlp.shared_experts.{proj}" for proj in projections],
                True,
            ),
        ):
            with self.subTest(
                name=shared_name, shared=shared_projections, excluded=excluded
            ):
                layers = {f"{layer}.experts.0.gate_proj": {"quant_algo": "NVFP4"}}
                layers.update(
                    {
                        f"{layer}.{shared_name}.{proj}": {"quant_algo": "NVFP4"}
                        for proj in shared_projections
                    }
                )
                config = ModelOptMixedPrecisionConfig.from_config(
                    {
                        "quant_algo": "MIXED_PRECISION",
                        "quantized_layers": layers,
                        "exclude_modules": excluded,
                    }
                )
                config.update_packed_modules_mapping(
                    GlmMoeDsaForCausalLM.packed_modules_mapping
                )
                self.assertEqual(config.can_fuse_shared_expert(), expected)

    def test_mixed_shared_expert_fusion_checks_every_layer(self):
        layers = {
            f"model.layers.{layer}.mlp.{part}": {"quant_algo": algo}
            for layer, algo in ((0, "FP8"), (3, "NVFP4"))
            for part in (
                "experts",
                "shared_experts.gate_proj",
                "shared_experts.up_proj",
                "shared_experts.down_proj",
            )
        }
        config = ModelOptMixedPrecisionConfig.from_config(
            {"quant_algo": "MIXED_PRECISION", "quantized_layers": layers}
        )
        self.assertTrue(config.can_fuse_shared_expert())
        del layers["model.layers.3.mlp.shared_experts.down_proj"]
        self.assertFalse(config.can_fuse_shared_expert())

    def test_mixed_shared_expert_fusion_reads_checkpoint_module_names(self):
        # The fusion gate runs on Mistral Large 4's checkpoint names, before the
        # model renames them to model.layers.N.mlp.*.
        for shared_algo, expected in (("FP8_PB_WO", False), ("NVFP4", True)):
            with self.subTest(shared_algo=shared_algo):
                layers = {"layers.1.experts": {"quant_algo": "NVFP4"}}
                layers.update(
                    {
                        f"layers.1.shared_experts.{proj}": {"quant_algo": shared_algo}
                        for proj in ("w1", "w2", "w3")
                    }
                )
                config = ModelOptMixedPrecisionConfig.from_config(
                    {"quant_algo": "MIXED_PRECISION", "quantized_layers": layers}
                )
                self.assertEqual(config.can_fuse_shared_expert(), expected)

    def test_mixed_nvfp4_routed_experts_reads_the_nested_layer_table(self):
        """A null "quantization" entry reads as no layer table instead of raising."""
        has_nvfp4 = ModelOptMixedPrecisionConfig.has_nvfp4_routed_experts
        experts = {"model.layers.1.mlp.experts": {"quant_algo": "NVFP4"}}
        nested = {"quantization": {"quantized_layers": experts}}
        self.assertTrue(has_nvfp4(nested, "modelopt_mixed"))
        self.assertFalse(has_nvfp4({"quantization": None}, "modelopt_mixed"))


class TestModelOptNvfp4FusedWeightScale2(CustomTestCase):
    """The NVFP4 GEMMs take one weight_scale_2 per layer, the largest of the
    fused projections'; the others get theirs back on the output."""

    def _layer(self, method):
        layer = nn.Module()
        method.create_weights(
            layer,
            input_size_per_partition=16,
            output_partition_sizes=[16, 16],
            input_size=16,
            output_size=32,
            params_dtype=torch.bfloat16,
            weight_loader=default_weight_loader,
        )
        layer.weight_scale_2.data.copy_(torch.tensor([0.25, 1.0]))
        return layer

    def test_nvfp4a16_linear_keeps_largest_and_a_ratio(self):
        config = ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True, group_size=16)
        method = modelopt_quant.ModelOptNvFp4A16LinearMethod(config)
        layer = self._layer(method)
        with patch.object(modelopt_quant, "prepare_nvfp4_layer_for_marlin"):
            method.process_weights_after_loading(layer)
        self.assertEqual(layer.weight_global_scale.item(), 1.0)
        torch.testing.assert_close(
            layer.fused_global_scale_ratio,
            torch.cat([torch.full((16,), 0.25), torch.ones(16)]),
        )

    def test_fp4_linear_post_load_computes_the_ratio(self):
        config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            use_per_token_activation=False,
        )
        method = ModelOptFp4LinearMethod(config)
        layer = self._layer(method)

        class Checked(Exception):
            pass

        real = modelopt_quant.fused_global_scale_ratio
        seen = {}

        def record(*args, **kwargs):
            seen["result"] = real(*args, **kwargs)
            seen["divisor"] = kwargs["divisor"]
            raise Checked

        with patch.object(
            modelopt_quant, "fused_global_scale_ratio", side_effect=record
        ):
            with self.assertRaises(Checked):
                method.process_weights_after_loading(layer)
        kept, ratio = seen["result"]
        self.assertFalse(seen["divisor"])
        self.assertEqual(kept.item(), 1.0)
        torch.testing.assert_close(
            ratio, torch.cat([torch.full((16,), 0.25), torch.ones(16)])
        )


if __name__ == "__main__":
    unittest.main()
