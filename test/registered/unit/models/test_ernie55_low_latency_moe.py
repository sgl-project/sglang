import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.models import ernie55
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestErnie55LowLatencyMoE(CustomTestCase):
    def test_shared_expert_layout_and_workspace(self):
        config = SimpleNamespace(
            n_routed_experts=2,
            n_shared_experts=1,
            num_experts_per_tok=1,
            norm_topk_prob=True,
            hidden_size=8,
            moe_latent_size=8,
            moe_intermediate_size=8,
            activation_situ_beta=1.0,
            activation_situ_linear_beta=1.0,
            rms_norm_eps=1e-6,
        )
        quant = SimpleNamespace(is_fp4_experts=True)
        for tp_size, shared_group in (
            (1, None),
            (2, "replicated"),
            (4, None),
            (8, "replicated"),
        ):
            halops = Mock()
            with (
                self.subTest(tp_size=tp_size),
                envs.SGLANG_ERNIE55_LOW_LATENCY_DECODE.override(True),
                get_parallel().override(
                    tp_size=tp_size,
                    moe_tp_size=tp_size,
                    tp_group=Mock(world_size=tp_size),
                ),
                patch.dict(sys.modules, halops=halops),
                patch.object(ernie55.Ernie5_5LowLatencyMoE, "_workspaces", ()),
                patch.object(ernie55, "TopK"),
                patch.object(ernie55, "get_moe_impl_class"),
                patch.object(ernie55, "Ernie5_5MLP") as shared,
                patch.object(ernie55, "ReplicatedLinear"),
                patch.object(
                    ernie55, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE
                ),
            ):
                ernie55.Ernie5_5Moe(config, 0, quant, "")
                self.assertEqual(
                    shared.call_args.kwargs["parallel_group"], shared_group
                )
                self.assertEqual(
                    halops.get_workspace_for_moe.called, shared_group is None
                )


if __name__ == "__main__":
    unittest.main()
