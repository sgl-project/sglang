import json
import tempfile
import unittest
from pathlib import Path

from sglang.srt.configs.qwen3_next import Qwen3NextConfig
from sglang.srt.hf_transformers import get_config, get_rope_config
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_LAYER_TYPES = (["linear_attention"] * 3 + ["full_attention"]) * 2


class TestQwen3NextConfig(CustomTestCase):
    def test_config_saved_by_transformers_5_has_only_layer_types(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["Qwen3NextForCausalLM"],
                        "model_type": "qwen3_next",
                        "num_hidden_layers": 8,
                        "layer_types": _LAYER_TYPES,
                        "transformers_version": "5.10.1",
                    }
                )
            )
            config = get_config(directory, trust_remote_code=False)

        self.assertIsInstance(config, Qwen3NextConfig)
        self.assertEqual(config.full_attention_interval, 4)
        self.assertEqual(config.full_attention_layer_ids, [3, 7])
        self.assertEqual(config.linear_layer_ids, [0, 1, 2, 4, 5, 6])

    def test_rope_settings_saved_by_transformers_5_are_kept(self):
        rope_parameters = {
            "partial_rotary_factor": 0.5,
            "rope_theta": 5000000,
            "rope_type": "default",
        }
        config = Qwen3NextConfig(
            num_hidden_layers=8,
            layer_types=_LAYER_TYPES,
            rope_parameters=rope_parameters,
        )

        self.assertEqual(config.rope_theta, 5000000)
        self.assertEqual(config.partial_rotary_factor, 0.5)
        self.assertEqual(get_rope_config(config), (5000000, rope_parameters))

    def test_rope_settings_saved_by_transformers_4_are_kept(self):
        yarn = {"rope_type": "yarn", "factor": 4.0}
        for rope_scaling in (None, yarn):
            with self.subTest(rope_scaling=rope_scaling):
                config = Qwen3NextConfig(
                    num_hidden_layers=8,
                    full_attention_interval=4,
                    rope_theta=10000000,
                    rope_scaling=rope_scaling,
                )
                self.assertEqual(get_rope_config(config), (10000000, rope_scaling))

    def test_interval_of_the_checkpoint_is_kept(self):
        for layer_types in (None, _LAYER_TYPES):
            with self.subTest(layer_types=layer_types):
                config = Qwen3NextConfig(
                    num_hidden_layers=8,
                    full_attention_interval=4,
                    layer_types=layer_types,
                )
                self.assertEqual(config.full_attention_layer_ids, [3, 7])

    def test_layer_types_without_a_fixed_interval_are_refused(self):
        full, linear = "full_attention", "linear_attention"
        for layer_types in (
            [linear, full, linear, linear],
            [linear, full, full, full],
            [linear] * 4,
        ):
            with self.subTest(layer_types=layer_types):
                with self.assertRaisesRegex(ValueError, "fixed interval"):
                    Qwen3NextConfig(num_hidden_layers=4, layer_types=layer_types)


if __name__ == "__main__":
    unittest.main()
