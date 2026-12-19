import unittest

import torch
import torch.nn as nn

from sglang.srt.layers.linear import MergedColumnParallelLinear, QKVParallelLinear
from sglang.srt.layers.parameter import PerTensorScaleParameter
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


class TestModelOptFp4Config(CustomTestCase):
    @staticmethod
    def _flat_config(input_group_size=16, weight_group_size=16):
        return {
            "config_groups": {
                "group_0": {
                    "input_activations": {"group_size": input_group_size},
                    "weights": {"group_size": weight_group_size},
                }
            },
            "ignore": ["lm_head"],
            "kv_cache_scheme": {"type": "float", "num_bits": 8},
            "quant_algo": "NVFP4",
        }

    def test_parses_flat_config(self):
        result = ModelOptFp4Config.from_config(self._flat_config())

        self.assertEqual(result.group_size, 16)
        self.assertEqual(result.kv_cache_quant_algo, "FP8")
        self.assertEqual(result.exclude_modules, ["lm_head"])

    def test_parses_legacy_config(self):
        result = ModelOptFp4Config.from_config(
            {
                "quantization": {
                    "exclude_modules": ["lm_head"],
                    "group_size": 16,
                    "kv_cache_quant_algo": "FP8",
                    "quant_algo": "NVFP4",
                }
            }
        )

        self.assertEqual(result.group_size, 16)
        self.assertEqual(result.kv_cache_quant_algo, "FP8")
        self.assertEqual(result.exclude_modules, ["lm_head"])

    def test_missing_group_size_defaults_to_nvfp4_block_size(self):
        config = self._flat_config()
        del config["config_groups"]["group_0"]["input_activations"]["group_size"]
        del config["config_groups"]["group_0"]["weights"]["group_size"]

        result = ModelOptFp4Config.from_config(config)

        self.assertEqual(result.group_size, 16)

    def test_accepts_equal_group_sizes_across_groups(self):
        config = self._flat_config()
        config["config_groups"]["group_1"] = {
            "group_size": 16,
            "weights": {"group_size": 16},
        }

        result = ModelOptFp4Config.from_config(config)

        self.assertEqual(result.group_size, 16)

    def test_rejects_inconsistent_group_sizes(self):
        across_groups = self._flat_config()
        across_groups["config_groups"]["group_1"] = {"weights": {"group_size": 32}}
        top_level = self._flat_config()
        top_level["group_size"] = 32

        for name, config in (
            ("within_group", self._flat_config(input_group_size=32)),
            ("across_groups", across_groups),
            ("top_level", top_level),
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(
                    ValueError, r"Inconsistent group_size values: \[16, 32\]"
                ):
                    ModelOptFp4Config.from_config(config)

    def test_rejects_unsupported_group_size(self):
        config = self._flat_config(input_group_size=32, weight_group_size=32)

        with self.assertRaisesRegex(
            ValueError, "ModelOpt NVFP4 requires group_size=16, got 32"
        ):
            ModelOptFp4Config.from_config(config)

    def test_rejects_non_integer_group_sizes(self):
        for value in ("32", 32.0, True):
            with self.subTest(value=value):
                config = self._flat_config(input_group_size=value)
                del config["config_groups"]["group_0"]["weights"]["group_size"]

                with self.assertRaisesRegex(
                    ValueError, "group_size must be an integer"
                ):
                    ModelOptFp4Config.from_config(config)


if __name__ == "__main__":
    unittest.main()
