"""Unit tests for the GLM-5.3 shared-expert fusion disable gate.

When shared experts stay unquantized (bf16) while routed experts are quantized
(AWQ/AWQ-Marlin, or ModelOpt FP4), fusing the shared expert into the quantized
MoE slot leaves that always-on slot uninitialized. The gate must report a
disable reason for any such quantization method, not only ModelOpt FP4.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest

from sglang.srt.layers.quantization.awq.awq import AWQConfig, AWQMarlinConfig
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.test.test_utils import CustomTestCase


class _TextConfig:
    first_k_dense_replace = 3
    num_hidden_layers = 45
    n_shared_experts = 1


class _FakeQuantConfig:
    def __init__(self, can_fuse):
        self._can_fuse = can_fuse

    def get_name(self):
        return "fake"

    def can_fuse_shared_expert(self):
        return self._can_fuse


def _marlin(excludes):
    return AWQMarlinConfig(
        weight_bits=4,
        group_size=128,
        zero_point=True,
        lm_head_quantized=False,
        modules_to_not_convert=excludes,
        full_config={
            "quant_method": "awq",
            "bits": 4,
            "group_size": 128,
            "zero_point": True,
        },
    )


class TestGlm5SharedExpertFusionGate(CustomTestCase):
    def _reason(self, quant_config):
        return Glm5NextForConditionalGeneration.shared_experts_fusion_disable_reason(
            _TextConfig, quant_config
        )

    def test_gate_disables_fusion_when_quant_config_blocks_it(self):
        self.assertIn("unquantized", self._reason(_FakeQuantConfig(False)))

    def test_awq_shared_unquantized_routed_quantized_cannot_fuse(self):
        cfg = AWQConfig(4, 128, True, [".self_attn.", ".shared_experts."])
        self.assertFalse(cfg.can_fuse_shared_expert())
        self.assertIn("unquantized", self._reason(cfg))

    def test_awq_marlin_shared_unquantized_routed_quantized_cannot_fuse(self):
        cfg = _marlin([".self_attn.", ".shared_experts."])
        self.assertFalse(cfg.can_fuse_shared_expert())
        self.assertIn("unquantized", self._reason(cfg))

    def test_awq_nothing_excluded_can_fuse(self):
        cfg = AWQConfig(4, 128, True, [".self_attn."])
        self.assertTrue(cfg.can_fuse_shared_expert())

    def test_awq_both_shared_and_routed_excluded_can_fuse(self):
        cfg = AWQConfig(4, 128, True, [".shared_experts.", ".experts."])
        self.assertTrue(cfg.can_fuse_shared_expert())


if __name__ == "__main__":
    unittest.main()
