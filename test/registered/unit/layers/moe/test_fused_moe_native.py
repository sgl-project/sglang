import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.moe.fused_moe_native import (
    fused_moe_forward_native,
    moe_forward_native,
)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class TestFusedMoeNative(CustomTestCase):
    def test_nonlocal_experts_do_not_contribute(self):
        """An EP rank must sum only its local routes, without renormalizing them."""
        torch.manual_seed(56747)
        layer = SimpleNamespace(
            w13_weight=torch.randn(3, 8, 4),
            w2_weight=torch.randn(3, 4, 4),
            moe_runner_config=MoeRunnerConfig(),
        )
        hidden_states = torch.randn(3, 4)
        topk_ids = torch.tensor([[-1, 1], [0, -1], [-1, -1]])
        topk_weights = torch.tensor([[0.75, 0.25], [0.4, 0.6], [0.9, 0.1]])
        dispatch = StandardDispatchOutput(
            hidden_states=hidden_states,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(topk_weights, topk_ids, None),
        )
        expected = torch.zeros_like(hidden_states)
        for token, expert, weight in [(0, 1, 0.25), (1, 0, 0.4)]:
            gate, up = torch.nn.functional.linear(
                hidden_states[token], layer.w13_weight[expert]
            ).chunk(2)
            expected[token] = weight * torch.nn.functional.linear(
                torch.nn.functional.silu(gate) * up, layer.w2_weight[expert]
            )

        output = fused_moe_forward_native(layer, dispatch).hidden_states

        torch.testing.assert_close(output, expected)
        self.assertEqual(torch.count_nonzero(output[2]).item(), 0)

    def test_dropped_expert_nonfinite_values_do_not_leak(self):
        """Dropped routes must stay zero even if their gather slot is nonfinite."""
        for nonfinite in (float("nan"), float("inf")):
            with self.subTest(nonfinite=nonfinite):
                layer = SimpleNamespace(
                    w13_weight=torch.ones(3, 4, 2),
                    w2_weight=torch.ones(3, 2, 2),
                    moe_runner_config=MoeRunnerConfig(),
                )
                layer.w13_weight[[0, 2]] = nonfinite
                hidden_states = torch.ones(2, 2)
                hidden_states[1] = nonfinite
                dispatch = StandardDispatchOutput(
                    hidden_states=hidden_states,
                    hidden_states_scale=None,
                    topk_output=StandardTopKOutput(
                        torch.tensor([[nonfinite, 0.25], [nonfinite, nonfinite]]),
                        torch.tensor([[-1, 1], [-1, -1]]),
                        None,
                    ),
                )
                expected = torch.zeros_like(hidden_states)
                expected[0] = torch.nn.functional.silu(torch.tensor(2.0))

                output = fused_moe_forward_native(layer, dispatch).hidden_states

                torch.testing.assert_close(output, expected)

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

        config = SimpleNamespace(
            activation="silu",
            apply_router_weight_on_input=False,
            gemm1_alpha=None,
            gemm1_clamp_limit=None,
        )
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


if __name__ == "__main__":
    unittest.main()
