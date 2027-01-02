import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.moe.fused_moe_native import (
    fused_moe_forward_native,
    moe_forward_native,
)
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class TestFusedMoeNative(CustomTestCase):
    def test_noncontiguous_topk_ids(self):
        torch.manual_seed(0)
        layer = SimpleNamespace(
            num_experts=3,
            w13_weight=torch.randn(3, 4, 2),
            w2_weight=torch.randn(3, 2, 2),
        )
        hidden_states = torch.randn(3, 2)
        topk_weights = torch.tensor(
            [[0.75, 0.25], [0.4, 0.6], [0.9, 0.1]], dtype=torch.float32
        )
        padded_topk_ids = torch.tensor(
            [[0, -1, 2, -1], [1, -1, 0, -1], [2, -1, 1, -1]],
            dtype=torch.int64,
        )
        topk_ids = padded_topk_ids[:, ::2]
        self.assertFalse(topk_ids.is_contiguous())

        config = MoeRunnerConfig(activation="silu")
        output = moe_forward_native(
            layer,
            hidden_states,
            (topk_weights, topk_ids, None),
            config,
        )
        reference = moe_forward_native(
            layer,
            hidden_states,
            (topk_weights, topk_ids.contiguous(), None),
            config,
        )

        torch.testing.assert_close(output, reference)

    def test_native_activation_limits(self):
        x = torch.tensor([[20.0, -12.0]])
        layer = SimpleNamespace(
            num_experts=1,
            w13_weight=torch.cat([torch.eye(2), -torch.eye(2)]).unsqueeze(0),
            w2_weight=torch.eye(2).unsqueeze(0),
        )
        topk = (torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.long), None)
        dispatch = StandardDispatchOutput(
            hidden_states=x, hidden_states_scale=None, topk_output=topk
        )
        silu = torch.nn.functional.silu(torch.tensor([[10.0, -12.0]]))
        situ = 4.0 * torch.tanh(x / 4.0) * torch.sigmoid(x)
        cases = (
            (MoeRunnerConfig(swiglu_limit=10.0), silu * torch.tensor([[-10.0, 10.0]])),
            (
                MoeRunnerConfig(
                    activation="situ", gemm1_alpha=4.0, gemm1_clamp_limit=25.0
                ),
                situ * (25.0 * torch.tanh(-x / 25.0)),
            ),
        )
        for config, expected in cases:
            with self.subTest(activation=config.activation):
                layer.moe_runner_config = config
                loop = moe_forward_native(layer, x, topk, config)
                fused = fused_moe_forward_native(layer, dispatch).hidden_states
                torch.testing.assert_close(loop, expected)
                torch.testing.assert_close(fused, expected)

    def test_relu2_non_gated_matches_between_native_paths(self):
        torch.manual_seed(0)
        hidden_states = torch.randn(3, 4)
        topk_weights = torch.tensor(
            [[0.75, 0.25], [0.4, 0.6], [0.9, 0.1]], dtype=torch.float32
        )
        topk_ids = torch.tensor([[0, 2], [1, 0], [2, 1]], dtype=torch.int64)
        config = SimpleNamespace(
            activation="relu2",
            apply_router_weight_on_input=False,
            gemm1_alpha=None,
            gemm1_clamp_limit=None,
        )
        layer = SimpleNamespace(
            num_experts=3,
            w13_weight=torch.randn(3, 6, 4),
            w2_weight=torch.randn(3, 4, 6),
            moe_runner_config=config,
        )
        fused_out = fused_moe_forward_native(
            layer,
            StandardDispatchOutput(
                hidden_states=hidden_states,
                hidden_states_scale=None,
                topk_output=(topk_weights, topk_ids, None),
            ),
        ).hidden_states
        loop_out = moe_forward_native(
            layer,
            hidden_states,
            (topk_weights, topk_ids, None),
            config,
        )
        torch.testing.assert_close(fused_out, loop_out)


if __name__ == "__main__":
    unittest.main()
