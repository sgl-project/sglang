"""Pin the NemotronH routing-scale handoff to the standard Ascend TP runner."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from sglang.srt.layers.moe.utils import (
    MoeA2ABackend,
    MoeRunnerBackend,
    RoutingMethodType,
)
from sglang.srt.models import nemotron_h
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestNemotronHRoutedScaling(unittest.TestCase):
    def test_topk_receives_scaling_only_for_the_matching_runner_contract(self):
        config = SimpleNamespace(
            hidden_size=8,
            routed_scaling_factor=2.5,
            n_routed_experts=4,
            n_shared_experts=0,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            mlp_hidden_act="relu2",
            topk_group=1,
            n_group=1,
            norm_topk_prob=True,
        )
        ep_group = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
        parallel = SimpleNamespace(moe_ep_group=SimpleNamespace(device_group=ep_group))
        execution = SimpleNamespace(moe=SimpleNamespace(ep_num_redundant_experts=0))

        cases = (
            ("standard Ascend TP", True, {}),
            ("no selected runner", False, {"runner_backend": None}),
            ("FP16 experts", False, {"params_dtype": torch.float16}),
            ("quantized experts", False, {"quant_config": object()}),
            (
                "Ascend expert parallel",
                False,
                {"a2a_backend": MoeA2ABackend.ASCEND_OPS},
            ),
            (
                "existing runner opt-in",
                True,
                {
                    "runner_backend": None,
                    "should_fuse_routed_scaling_factor_in_topk": True,
                },
            ),
        )
        for name, expected, overrides in cases:
            with self.subTest(name=name):
                options = {
                    "runner_backend": MoeRunnerBackend.ASCEND,
                    "params_dtype": torch.bfloat16,
                    "should_fuse_routed_scaling_factor_in_topk": False,
                    **overrides,
                }
                a2a = options.pop("a2a_backend", MoeA2ABackend.NONE)
                quant = options.pop("quant_config", None)
                experts = SimpleNamespace(
                    routing_method_type=RoutingMethodType.DeepSeekV3, **options
                )
                topk = Mock()
                with patch.multiple(
                    nemotron_h,
                    get_moe_a2a_backend=Mock(return_value=a2a),
                    get_moe_impl_class=Mock(return_value=Mock(return_value=experts)),
                    get_parallel=Mock(return_value=parallel),
                    get_exec=Mock(return_value=execution),
                    ReplicatedLinear=Mock(return_value=nn.Module()),
                    TopK=topk,
                ):
                    nemotron_h.NemotronHMoE(config, layer_idx=1, quant_config=quant)
                self.assertEqual(topk.call_args.kwargs["routed_scaling_factor"], 2.5)
                self.assertIs(
                    topk.call_args.kwargs["apply_routed_scaling_factor_on_output"],
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
