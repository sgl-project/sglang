"""Unit tests for the MiniCPM-o 5.5 4.7-layout weight name mapping."""

import unittest

from sglang.srt.models.minicpmv import _v4_7_to_v4_6_weight_name
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestMiniCPMO5_5WeightNames(unittest.TestCase):
    def test_final_layout_maps_to_4_6_names(self):
        cases = {
            "llm.model.layers.0.linear_attn.in_proj_a.weight": (
                "model.language_model.layers.0.linear_attn.in_proj_a.weight"
            ),
            "llm.lm_head.weight": "lm_head.weight",
            "vpm.vit_merger.self_attn.q_proj.weight": (
                "model.vision_tower.vit_merger.self_attn.q_proj.weight"
            ),
            "vpm.vit_merger.layer_norm1.weight": (
                "model.vision_tower.vit_merger.layer_norm1.weight"
            ),
            "resampler.mlp.0.linear_1.weight": "model.merger.mlp.0.linear_1.weight",
            "resampler.mlp.0.pre_norm.weight": "model.merger.mlp.0.pre_norm.weight",
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(_v4_7_to_v4_6_weight_name(name), expected)

    def test_legacy_layout_still_maps(self):
        cases = {
            "vit_merger.self_attn.q_proj.weight": (
                "model.vision_tower.vit_merger.self_attn.q_proj.weight"
            ),
            "resampler.mlp.0.mlp.0.weight": "model.merger.mlp.0.linear_1.weight",
            "resampler.mlp.0.mlp.2.bias": "model.merger.mlp.0.linear_2.bias",
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(_v4_7_to_v4_6_weight_name(name), expected)


if __name__ == "__main__":
    unittest.main()
