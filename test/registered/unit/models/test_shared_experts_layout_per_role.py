"""A real model class decides each role's shared-expert layout under the MoE
choices that role's layers are built with.

DeepSeek-V3's fusion gate rejects a DeepEP all-to-all backend, so an EAGLE
draft that builds with its own DeepEP backend gets an unfused layout while the
target (no all-to-all) fuses its shared expert. The platform is pinned to an
sm100 CUDA device; the gate, the fusable count and the per-role MoE choices
are the production ones.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.configs.model_execution import ModelRole, build_moe_backends
from sglang.srt.layers.moe.utils import (
    initialize_moe_config,
    resolve_shared_experts_config,
)
from sglang.srt.models import deepseek_v2
from sglang.srt.models.deepseek_v2 import DeepseekV3ForCausalLM
from sglang.srt.runtime_context import get_context, get_model
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_DEEPSEEK_V3 = SimpleNamespace(
    architectures=["DeepseekV3ForCausalLM"],
    n_routed_experts=256,
    n_shared_experts=1,
)


class TestSharedExpertsLayoutPerRole(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args(
            moe_a2a_backend="none",
            moe_runner_backend="triton",
            speculative_algorithm="EAGLE",
            speculative_moe_a2a_backend="deepep",
            disable_shared_experts_fusion=False,
        )
        override.install()
        self.addCleanup(override.restore)
        initialize_moe_config()

    def _layout(self, role):
        with (
            patch.object(deepseek_v2, "_is_cuda", True),
            patch("torch.cuda.get_device_capability", return_value=(10, 0)),
            get_model().override(moe_backends=build_moe_backends(role)),
        ):
            return resolve_shared_experts_config(
                DeepseekV3ForCausalLM, _DEEPSEEK_V3, None
            )

    def test_target_fuses_and_deepep_draft_does_not(self):
        target = self._layout(ModelRole.TARGET)
        self.assertFalse(target.fusion_disabled)
        self.assertEqual(target.num_fused_shared_experts, 1)
        draft = self._layout(ModelRole.DRAFT)
        self.assertTrue(draft.fusion_disabled)
        self.assertEqual(draft.num_fused_shared_experts, 0)


if __name__ == "__main__":
    unittest.main()
