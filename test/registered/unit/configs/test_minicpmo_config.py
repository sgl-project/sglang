"""Unit tests for MiniCPM-o checkpoint config parsing and SM100 overrides."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from transformers import PretrainedConfig, Qwen2Config, Qwen3Config

from sglang.srt.arg_groups.overrides import collect_model_override_declarations
from sglang.srt.configs.minicpmo import MiniCPMOConfig, is_minicpm_o_hybrid_config
from sglang.srt.configs.qwen3_5 import Qwen3_5MoeTextConfig
from sglang.srt.hf_transformers import get_config
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_BASE_CONFIG = {
    "architectures": ["MiniCPMO"],
    "model_type": "minicpmo",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 1000,
}

_HYBRID_CONFIG = {
    **_BASE_CONFIG,
    "version": "5.0",
    "text_model_type": "qwen3_5_moe_text",
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 32,
    "layer_types": ["linear_attention", "full_attention"],
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 2,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 2,
    "linear_attn_config": {},
}


class TestMiniCPMOConfig(CustomTestCase):
    def _load(self, config: dict):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        (Path(directory.name) / "config.json").write_text(json.dumps(config))
        return get_config(directory.name, trust_remote_code=False)

    def test_2_6_selects_dense_qwen2_text_config(self):
        config = self._load({**_BASE_CONFIG, "version": "2.6"})
        self.assertIsInstance(config, MiniCPMOConfig)
        self.assertIsInstance(config.text_config, Qwen2Config)
        self.assertFalse(is_minicpm_o_hybrid_config(config))

    def test_4_5_selects_dense_qwen3_text_config(self):
        config = self._load({**_BASE_CONFIG, "version": "4.5"})
        self.assertIsInstance(config.text_config, Qwen3Config)
        self.assertFalse(is_minicpm_o_hybrid_config(config))

    def test_hybrid_checkpoint_selects_qwen3_5_moe_text_config(self):
        config = self._load(_HYBRID_CONFIG)
        self.assertTrue(is_minicpm_o_hybrid_config(config))
        self.assertIsInstance(config.text_config, Qwen3_5MoeTextConfig)
        self.assertEqual(config.text_config.num_experts, 4)
        self.assertEqual(config.vision_config.insert_layer_id, 6)
        self.assertEqual(config.vision_config.window_kernel_size, (2, 2))

    def test_hybrid_checkpoint_without_full_attention_interval_derives_it(self):
        """A hybrid config carrying only layer_types still builds layers_block_type."""
        config = self._load(_HYBRID_CONFIG)
        self.assertEqual(config.text_config.full_attention_interval, 2)
        self.assertEqual(
            config.text_config.layers_block_type,
            ["linear_attention", "attention"],
        )

    def test_four_layer_period_matches_explicit_full_attention_interval(self):
        layer_types = ["linear_attention"] * 3 + ["full_attention"]
        layer_types = layer_types * 2
        base = {**_HYBRID_CONFIG, "num_hidden_layers": len(layer_types)}
        derived = self._load({**base, "layer_types": layer_types})
        explicit = self._load(
            {
                **base,
                "layer_types": layer_types,
                "full_attention_interval": 4,
            }
        )
        self.assertEqual(derived.text_config.full_attention_interval, 4)
        self.assertEqual(
            derived.text_config.layers_block_type,
            explicit.text_config.layers_block_type,
        )

    def test_irregular_layer_types_raise_instead_of_picking_a_wrong_period(self):
        with self.assertRaisesRegex(ValueError, "full_attention_interval"):
            self._load(
                {
                    **_HYBRID_CONFIG,
                    "layer_types": [
                        "full_attention",
                        "linear_attention",
                    ],
                }
            )

    def test_unknown_layer_type_raises_instead_of_being_read_as_linear(self):
        """layer_types other than full_attention/linear_attention must not be misread."""
        with self.assertRaisesRegex(
            ValueError, "unknown layer_type 'chunked_attention'"
        ):
            self._load(
                {
                    **_HYBRID_CONFIG,
                    "layer_types": ["linear_attention", "chunked_attention"],
                }
            )

    def test_final_vision_config_fields_parse(self):
        config = self._load(
            {
                **_HYBRID_CONFIG,
                "insert_layer_id": 6,
                "vision_config": {
                    **_BASE_CONFIG,
                    "model_type": "minicpmv4_7_vision",
                    "hidden_size": 1152,
                    "intermediate_size": 4304,
                    "num_hidden_layers": 27,
                    "num_attention_heads": 16,
                    "image_size": 980,
                    "patch_size": 14,
                    "insert_layer_id": 6,
                    "window_kernel_size": [2, 2],
                },
            }
        )
        self.assertEqual(config.version, "5.0")
        self.assertEqual(config.vision_config.insert_layer_id, 6)
        self.assertEqual(config.vision_config.window_kernel_size, (2, 2))

    def test_tts_config_accepts_pretrained_config_instance(self):
        """Re-instantiating from an existing config must not raise TypeError."""
        config = MiniCPMOConfig(
            **_BASE_CONFIG,
            version="5.0",
            tts_config=PretrainedConfig(hidden_size=16),
        )
        self.assertEqual(config.tts_config.hidden_size, 16)


class TestMiniCPMOOverrides(CustomTestCase):
    def _declared(self, architecture: str, hf_config) -> dict:
        args = SimpleNamespace(attention_backend=None)
        with override_platform(is_sm100=True):
            declarations = collect_model_override_declarations(
                architecture, args, hf_config
            )
        return {
            field: value
            for _, declaration in declarations
            for field, value in declaration.items()
        }

    def test_hybrid_minicpmo_uses_triton_on_sm100(self):
        self.assertEqual(
            self._declared("MiniCPMO", MiniCPMOConfig(**_HYBRID_CONFIG)),
            {"attention_backend": "triton"},
        )

    def test_dense_minicpmo_keeps_default_backend_on_sm100(self):
        self.assertEqual(
            self._declared("MiniCPMO", MiniCPMOConfig(**_BASE_CONFIG, version="4.5")),
            {},
        )


if __name__ == "__main__":
    unittest.main()
