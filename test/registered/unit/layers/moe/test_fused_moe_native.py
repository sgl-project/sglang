import unittest
from itertools import product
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
    def _forward(self, layer, dispatch, fused):
        if fused:
            return fused_moe_forward_native(layer, dispatch).hidden_states
        return moe_forward_native(
            layer, dispatch.hidden_states, dispatch.topk_output, layer.moe_runner_config
        )

    def _activate(self, value, activation, fused):
        if activation == "gelu":
            # Preserve each entry point's existing GELU approximation.
            return torch.nn.functional.gelu(
                value, approximate="none" if fused else "tanh"
            )
        return torch.nn.functional.silu(value)

    def _expert_output(self, layer, hidden_state, expert, activation, fused):
        gate_up = torch.nn.functional.linear(hidden_state, layer.w13_weight[expert])
        if activation == "relu2":
            activated = torch.nn.functional.relu(gate_up).square()
        else:
            gate, up = gate_up.chunk(2)
            activated = self._activate(gate, activation, fused) * up
        return torch.nn.functional.linear(activated, layer.w2_weight[expert])

    def test_nonlocal_experts_do_not_contribute(self):
        """An EP rank must sum only its local routes, without renormalizing them."""
        for activation, fused in product(("silu", "gelu", "relu2"), (True, False)):
            with self.subTest(activation=activation, fused=fused):
                torch.manual_seed(56747)
                layer = SimpleNamespace(
                    num_experts=3,
                    w13_weight=torch.randn(3, 4 if activation == "relu2" else 8, 4),
                    w2_weight=torch.randn(3, 4, 4),
                    moe_runner_config=MoeRunnerConfig(activation=activation),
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
                    expected[token] = weight * self._expert_output(
                        layer, hidden_states[token], expert, activation, fused
                    )

                output = self._forward(layer, dispatch, fused)

                torch.testing.assert_close(output, expected)
                self.assertEqual(torch.count_nonzero(output[2]).item(), 0)

    def test_dropped_expert_nonfinite_values_do_not_leak(self):
        """Dropped routes must stay zero even if their gather slot is nonfinite."""
        for nonfinite, activation, fused in product(
            (float("nan"), float("inf")), ("silu", "gelu", "relu2"), (True, False)
        ):
            with self.subTest(nonfinite=nonfinite, activation=activation, fused=fused):
                layer = SimpleNamespace(
                    num_experts=3,
                    w13_weight=torch.ones(3, 2 if activation == "relu2" else 4, 2),
                    w2_weight=torch.ones(3, 2, 2),
                    moe_runner_config=MoeRunnerConfig(activation=activation),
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
                expected[0] = 0.25 * self._expert_output(
                    layer, hidden_states[0], 1, activation, fused
                )

                output = self._forward(layer, dispatch, fused)

                torch.testing.assert_close(output, expected)

    def test_native_all_routes_dropped(self):
        """A rank with no local routes returns a correctly shaped zero tensor."""
        layer = SimpleNamespace(
            num_experts=3,
            w13_weight=torch.full((3, 4, 2), float("nan")),
            w2_weight=torch.full((3, 2, 2), float("nan")),
            moe_runner_config=MoeRunnerConfig(),
        )
        for num_tokens in (0, 2):
            with self.subTest(num_tokens=num_tokens):
                hidden_states = torch.full((num_tokens, 2), float("nan"))
                topk_ids = torch.full((num_tokens, 2), -1, dtype=torch.int32)
                topk_weights = torch.full((num_tokens, 2), float("nan"))

                output = moe_forward_native(
                    layer,
                    hidden_states,
                    StandardTopKOutput(topk_weights, topk_ids, None),
                    layer.moe_runner_config,
                )

                torch.testing.assert_close(output, torch.zeros_like(hidden_states))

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
