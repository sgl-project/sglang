"""Quark GLM-4.7 checkpoints exclude q/k/v_proj; the fused qkv_proj must follow."""

import unittest

from sglang.srt.layers.quantization.quark.utils import should_ignore_layer
from sglang.srt.models.glm4_moe import Glm4MoeForCausalLM
from sglang.srt.models.glm4_moe_nextn import Glm4MoeForCausalLMNextN
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# The layout of amd/GLM-4.7-MXFP4: attention and the dense MLPs stay BF16.
EXCLUDE = [
    f"model.layers.0.{name}_proj"
    for name in (
        *(f"self_attn.{p}" for p in ("q", "k", "v", "o")),
        *(f"mlp.{p}" for p in ("gate", "up", "down")),
    )
]


class TestGlm4MoePackedModulesMapping(CustomTestCase):
    def test_fused_layers_follow_their_excluded_shards(self):
        for model in (Glm4MoeForCausalLM, Glm4MoeForCausalLMNextN):
            for layer, excluded in (
                ("model.layers.0.self_attn.qkv_proj", True),
                ("model.layers.0.mlp.gate_up_proj", True),
                ("model.layers.3.mlp.shared_experts.gate_up_proj", False),
            ):
                with self.subTest(model=model.__name__, layer=layer):
                    self.assertEqual(
                        should_ignore_layer(
                            layer, EXCLUDE, model.packed_modules_mapping
                        ),
                        excluded,
                    )


if __name__ == "__main__":
    unittest.main()
