"""CPU tests for MiniMax hybrid-checkpoint naming and packed layouts."""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is None:
    CustomTestCase = unittest.TestCase
else:
    from sglang.test.test_utils import CustomTestCase


def _load_utils():
    path = (
        Path(__file__).resolve().parents[4]
        / "python/sglang/srt/layers/quantization/npu_mxfp4_utils.py"
    )
    base_config = types.ModuleType(
        "sglang.srt.layers.quantization.base_config"
    )

    class QuantizationConfig:
        @classmethod
        def get_from_keys_or(cls, config, keys, default):
            return next((config[key] for key in keys if key in config), default)

    base_config.QuantizationConfig = QuantizationConfig
    spec = importlib.util.spec_from_file_location(
        "_minimax_hybrid_layout_under_test", path
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(
        sys.modules,
        {
            "torch": types.ModuleType("torch"),
            "sglang.srt.layers.quantization.base_config": base_config,
        },
    ):
        spec.loader.exec_module(module)
    return module


utils = _load_utils()


class TestMiniMaxM3HybridContracts(CustomTestCase):
    def test_fp8_layer_name_prefix_normalization_is_exact(self):
        layers = utils.normalize_layer_names(
            ["language_model.model.layers.3.self_attn.index_q_proj"]
        )
        self.assertTrue(
            utils.is_layer_named(
                "language_model.model.layers.3.self_attn.index_q_proj", layers
            )
        )
        self.assertFalse(
            utils.is_layer_named(
                "language_model.model.layers.3.self_attn.q_proj", layers
            )
        )
        fused = utils.normalize_layer_names(
            [
                "language_model.model.layers.0.mlp.gate_proj",
                "language_model.model.layers.0.mlp.up_proj",
            ]
        )
        self.assertTrue(
            utils.is_layer_named(
                "language_model.model.layers.0.mlp.gate_up_proj", fused
            )
        )

    def test_moe_and_language_model_aliases_compose(self):
        layers = utils.normalize_layer_names(
            ["model.layers.3.block_sparse_moe.shared_experts.down_proj"]
        )
        self.assertTrue(
            utils.is_layer_named(
                "language_model.model.layers.3.mlp.shared_experts.down_proj",
                layers,
            )
        )
        fused = utils.normalize_layer_names(
            [
                "model.layers.3.block_sparse_moe.shared_experts.gate_proj",
                "model.layers.3.block_sparse_moe.shared_experts.up_proj",
            ]
        )
        self.assertTrue(
            utils.is_layer_named(
                "language_model.model.layers.3.mlp.shared_experts.gate_up_proj",
                fused,
            )
        )

    def test_partial_fused_projection_is_rejected(self):
        prefix = "language_model.model.layers.0.mlp.gate_up_proj"
        with self.assertRaisesRegex(ValueError, "missing up_proj"):
            utils.is_layer_named(
                prefix,
                utils.normalize_layer_names(
                    ["model.layers.0.block_sparse_moe.gate_proj"]
                ),
            )

        qkv_prefix = "model.layers.0.self_attn.qkv_proj"
        qkv_names = utils.normalize_layer_names(
            [
                "language_model.model.layers.0.self_attn.q_proj",
                "language_model.model.layers.0.self_attn.k_proj",
            ]
        )
        with self.assertRaisesRegex(ValueError, "missing v_proj"):
            utils.is_layer_named(qkv_prefix, qkv_names)

    def test_serialized_moe_selection_is_independent_of_fp8_linears(self):
        configs = [
            utils.NpuMxfp4ConfigBase.from_config({"quant_method": "online"}),
            utils.NpuMxfp4ConfigBase.from_config({"quant_method": "mxfp4"}),
            utils.NpuMxfp4ConfigBase.from_config(
                {
                    "quant_method": "hybrid",
                    "fp8_channelwise_layers": ["model.layers.0.mlp.down_proj"],
                }
            ),
            utils.NpuMxfp4ConfigBase.from_config(
                {
                    "quant_method": "mxfp4",
                    "fp8_channelwise_layers": ["model.layers.0.mlp.down_proj"],
                    "is_checkpoint_mxfp4_serialized": False,
                }
            ),
        ]
        self.assertEqual(
            [config.is_checkpoint_mxfp4_serialized for config in configs],
            [False, True, True, False],
        )
        self.assertFalse(
            utils.NpuMxfp4ConfigBase(
                fp8_channelwise_layers=["model.layers.0.mlp.down_proj"]
            ).is_checkpoint_mxfp4_serialized
        )

    def test_tp8_packed_expert_layout_for_each_projection_direction(self):
        for projection in ("w1", "w3"):
            with self.subTest(projection=projection):
                self.assertEqual(
                    utils.tp_mxfp4_expert_shapes(
                        projection,
                        hidden_size=6144,
                        intermediate_size=3072,
                        tp_size=8,
                    ),
                    ((384, 3072), (384, 192)),
                )
        self.assertEqual(
            utils.tp_mxfp4_expert_shapes(
                "w2", hidden_size=6144, intermediate_size=3072, tp_size=8
            ),
            ((6144, 192), (6144, 12)),
        )

    def test_layout_checker_refuses_unpacked_or_misdirected_scale(self):
        utils.validate_mxfp4_layout(
            (384, 3072), (384, 192), output_size=384, input_size=6144
        )
        with self.assertRaisesRegex(ValueError, "Invalid MXFP4 checkpoint layout"):
            utils.validate_mxfp4_layout(
                (384, 6144), (384, 192), output_size=384, input_size=6144
            )

    def test_fp8_scale_is_one_channel_value_before_tp_relayout(self):
        utils.validate_fp8_channelwise_layout((8192, 6144), (8192, 1))
        with self.assertRaisesRegex(ValueError, "Invalid FP8 channelwise layout"):
            utils.validate_fp8_channelwise_layout((8192, 6144), (6144, 1))


if __name__ == "__main__":
    unittest.main()
