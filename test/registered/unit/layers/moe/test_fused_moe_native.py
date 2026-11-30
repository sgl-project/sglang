import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch.nn import functional as F

from sglang.srt.layers.moe import fused_moe_native, topk
from sglang.srt.layers.moe.fused_moe_native import (
    fused_moe_forward_native,
    moe_forward_native,
)
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.moe.topk import (
    StandardTopKOutput,
    TopKConfig,
    fused_shared_expert_weight,
    is_routed_scaling_factor_fused_in_topk,
    select_experts,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_config(
    activation: str, is_gated: bool, routed_scaling_factor: float | None = None
) -> SimpleNamespace:
    return SimpleNamespace(
        activation=activation,
        is_gated=is_gated,
        apply_router_weight_on_input=False,
        gemm1_alpha=None,
        gemm1_clamp_limit=None,
        routed_scaling_factor=routed_scaling_factor,
    )


def _reference_moe(
    hidden_states: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str,
    is_gated: bool,
) -> torch.Tensor:
    activations = {
        "silu": F.silu,
        "gelu": F.gelu,
        "relu2": lambda x: F.relu(x) ** 2,
    }
    output = torch.zeros_like(hidden_states)
    for token_index in range(hidden_states.shape[0]):
        for slot_index in range(topk_ids.shape[1]):
            expert_id = int(topk_ids[token_index, slot_index])
            up = w13_weight[expert_id] @ hidden_states[token_index]
            if is_gated:
                gate, up = up.chunk(2)
                intermediate = activations[activation](gate) * up
            else:
                intermediate = activations[activation](up)
            output[token_index] += topk_weights[token_index, slot_index] * (
                w2_weight[expert_id] @ intermediate
            )
    return output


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

        config = _make_config(activation="silu", is_gated=True)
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

    def test_native_paths_match_reference(self):
        """Both native paths honor is_gated, including non-gated relu2 experts."""
        num_experts, hidden_size, intermediate_size, top_k = 4, 8, 6, 2
        cases = [
            ("silu", True),
            ("relu2", False),
            ("silu", False),
            ("gelu", False),
        ]
        for activation, is_gated in cases:
            with self.subTest(activation=activation, is_gated=is_gated):
                torch.manual_seed(0)
                w13_rows = intermediate_size * (2 if is_gated else 1)
                config = _make_config(activation=activation, is_gated=is_gated)
                layer = SimpleNamespace(
                    num_experts=num_experts,
                    w13_weight=torch.randn(num_experts, w13_rows, hidden_size),
                    w2_weight=torch.randn(num_experts, hidden_size, intermediate_size),
                    moe_runner_config=config,
                )
                hidden_states = torch.randn(5, hidden_size)
                topk_weights = torch.rand(5, top_k)
                topk_ids = torch.stack(
                    [torch.randperm(num_experts)[:top_k] for _ in range(5)]
                )
                reference = _reference_moe(
                    hidden_states,
                    layer.w13_weight,
                    layer.w2_weight,
                    topk_weights,
                    topk_ids,
                    activation,
                    is_gated,
                )

                fused_output = fused_moe_forward_native(
                    layer,
                    SimpleNamespace(
                        hidden_states=hidden_states,
                        topk_output=(topk_weights, topk_ids, None),
                    ),
                ).hidden_states
                looped_output = moe_forward_native(
                    layer,
                    hidden_states,
                    (topk_weights, topk_ids, None),
                    config,
                )

                torch.testing.assert_close(fused_output, reference)
                torch.testing.assert_close(looped_output, reference)

    def test_fused_native_applies_routed_scaling_factor(self):
        num_experts, hidden_size, intermediate_size, top_k = 4, 8, 6, 2
        cases = [
            (activation, is_gated, fused_in_topk, use_aiter)
            for activation, is_gated in (("relu2", False), ("silu", True))
            for fused_in_topk in (False, True)
            for use_aiter in (False, True)
        ]
        for activation, is_gated, fused_in_topk, use_aiter in cases:
            with (
                self.subTest(
                    activation=activation,
                    is_gated=is_gated,
                    fused_in_topk=fused_in_topk,
                    use_aiter=use_aiter,
                ),
                mock.patch.object(fused_moe_native, "_use_aiter", use_aiter),
            ):
                torch.manual_seed(0)
                w13_rows = intermediate_size * (2 if is_gated else 1)
                layer = SimpleNamespace(
                    w13_weight=torch.randn(num_experts, w13_rows, hidden_size),
                    w2_weight=torch.randn(num_experts, hidden_size, intermediate_size),
                    moe_runner_config=_make_config(
                        activation=activation,
                        is_gated=is_gated,
                        routed_scaling_factor=2.5,
                    ),
                    should_fuse_routed_scaling_factor_in_topk=fused_in_topk,
                )
                hidden_states = torch.randn(5, hidden_size)
                topk_weights = torch.rand(5, top_k)
                topk_ids = torch.stack(
                    [torch.randperm(num_experts)[:top_k] for _ in range(5)]
                )
                reference = _reference_moe(
                    hidden_states,
                    layer.w13_weight,
                    layer.w2_weight,
                    topk_weights,
                    topk_ids,
                    activation,
                    is_gated,
                )
                topk_output = (
                    StandardTopKOutput(topk_weights, topk_ids, None)
                    if is_gated
                    else (topk_weights, topk_ids, None)
                )

                output = fused_moe_forward_native(
                    layer,
                    SimpleNamespace(
                        hidden_states=hidden_states,
                        topk_output=topk_output,
                    ),
                ).hidden_states

                expected = (
                    reference if (fused_in_topk or use_aiter) else 2.5 * reference
                )
                torch.testing.assert_close(output, expected)

        torch.manual_seed(0)
        unit_layer = SimpleNamespace(
            w13_weight=torch.randn(num_experts, intermediate_size, hidden_size),
            w2_weight=torch.randn(num_experts, hidden_size, intermediate_size),
            moe_runner_config=_make_config(
                activation="relu2",
                is_gated=False,
                routed_scaling_factor=1.0,
            ),
            should_fuse_routed_scaling_factor_in_topk=False,
        )
        hidden_states = torch.randn(1, hidden_size)
        topk_weights = torch.rand(1, top_k)
        topk_ids = torch.tensor([[0, 2]])
        captured_graphs = []

        def _capture_backend(gm, example_inputs):
            captured_graphs.append(gm)
            return gm.forward

        with mock.patch.object(fused_moe_native, "_use_aiter", False):
            torch._dynamo.reset()
            compiled = torch.compile(
                lambda x, w, i: (
                    fused_moe_forward_native(
                        unit_layer,
                        StandardDispatchOutput(
                            hidden_states=x,
                            hidden_states_scale=None,
                            topk_output=StandardTopKOutput(w, i, None),
                        ),
                    ).hidden_states
                ),
                backend=_capture_backend,
                fullgraph=True,
            )
            unit_output = compiled(hidden_states, topk_weights, topk_ids)
            torch._dynamo.reset()

        self.assertEqual(len(captured_graphs), 1)
        self.assertFalse(
            any(
                node.op == "call_function" and 1.0 in node.args
                for node in captured_graphs[0].graph.nodes
            )
        )
        torch.testing.assert_close(
            unit_output,
            _reference_moe(
                hidden_states,
                unit_layer.w13_weight,
                unit_layer.w2_weight,
                topk_weights,
                topk_ids,
                "relu2",
                False,
            ),
        )

    def test_routed_scaling_factor_applied_once_per_router(self):
        num_experts, hidden_size, intermediate_size, top_k = 8, 8, 6, 2
        factor = 2.5
        biased_weights = torch.tensor([[0.7, 0.3]])
        biased_ids = torch.tensor([[1, 5]])
        cases = [
            (False, False, False),
            (False, True, False),
            (True, False, False),
            (True, True, False),
            (True, True, True),
        ]
        for use_aiter, has_bias, with_shared_slot in cases:

            def biased_grouped_topk(**kwargs):
                scale = kwargs["routed_scaling_factor"] if use_aiter else 1.0
                return biased_weights * scale, biased_ids

            with (
                self.subTest(
                    use_aiter=use_aiter,
                    has_bias=has_bias,
                    with_shared_slot=with_shared_slot,
                ),
                mock.patch.object(topk, "_use_aiter", use_aiter),
                mock.patch.object(fused_moe_native, "_use_aiter", use_aiter),
                mock.patch.object(topk, "biased_grouped_topk", biased_grouped_topk),
            ):
                torch.manual_seed(0)
                total_experts = num_experts + (1 if with_shared_slot else 0)
                layer = SimpleNamespace(
                    w13_weight=torch.randn(
                        total_experts, intermediate_size, hidden_size
                    ),
                    w2_weight=torch.randn(
                        total_experts, hidden_size, intermediate_size
                    ),
                    moe_runner_config=_make_config(
                        activation="relu2",
                        is_gated=False,
                        routed_scaling_factor=factor,
                    ),
                    should_fuse_routed_scaling_factor_in_topk=False,
                )
                hidden_states = torch.randn(1, hidden_size)
                topk_config = TopKConfig(
                    top_k=top_k,
                    use_grouped_topk=True,
                    topk_group=1,
                    num_expert_group=2,
                    correction_bias=torch.zeros(num_experts) if has_bias else None,
                    routed_scaling_factor=factor,
                )
                topk_output = select_experts(
                    hidden_states=hidden_states,
                    router_logits=torch.randn(1, num_experts),
                    topk_config=topk_config,
                )
                fused_in_topk = is_routed_scaling_factor_fused_in_topk(topk_config)
                self.assertEqual(fused_in_topk, use_aiter and has_bias)
                if with_shared_slot:
                    shared_weight = torch.full(
                        (1, 1),
                        fused_shared_expert_weight(
                            routed_scaling_factor=factor,
                            fused_in_topk=fused_in_topk,
                        ),
                    )
                    shared_id = torch.tensor([[num_experts]], dtype=torch.int64)
                    topk_output = StandardTopKOutput(
                        torch.cat([topk_output.topk_weights, shared_weight], dim=-1),
                        torch.cat([topk_output.topk_ids, shared_id], dim=-1),
                        topk_output.router_logits,
                    )

                output = fused_moe_forward_native(
                    layer,
                    SimpleNamespace(
                        hidden_states=hidden_states, topk_output=topk_output
                    ),
                ).hidden_states
                if use_aiter and not fused_in_topk:
                    # Mirrors DeepseekV2MoE scaling after the runner on AITER.
                    expected_before_model = _reference_moe(
                        hidden_states,
                        layer.w13_weight,
                        layer.w2_weight,
                        topk_output.topk_weights,
                        topk_output.topk_ids,
                        "relu2",
                        False,
                    )
                    torch.testing.assert_close(output, expected_before_model)
                    output = output * factor

                unscaled_routed_weights = (
                    biased_weights if has_bias else topk_output.topk_weights
                )
                expected = factor * _reference_moe(
                    hidden_states,
                    layer.w13_weight,
                    layer.w2_weight,
                    unscaled_routed_weights,
                    biased_ids if has_bias else topk_output.topk_ids,
                    "relu2",
                    False,
                )
                if with_shared_slot:
                    expected = expected + _reference_moe(
                        hidden_states,
                        layer.w13_weight,
                        layer.w2_weight,
                        torch.ones((1, 1)),
                        torch.tensor([[num_experts]], dtype=torch.int64),
                        "relu2",
                        False,
                    )

                torch.testing.assert_close(output, expected)

    def test_non_gated_rejects_unknown_activation(self):
        layer = SimpleNamespace(
            num_experts=2,
            w13_weight=torch.randn(2, 4, 3),
            w2_weight=torch.randn(2, 3, 4),
            moe_runner_config=_make_config(activation="situ", is_gated=False),
        )
        hidden_states = torch.randn(2, 3)
        topk_output = (torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.int64), None)
        with self.assertRaises(ValueError):
            fused_moe_forward_native(
                layer,
                SimpleNamespace(hidden_states=hidden_states, topk_output=topk_output),
            )


if __name__ == "__main__":
    unittest.main()
