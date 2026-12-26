"""Routed and shared contributions must each receive their scale exactly once."""

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=62, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.batch_overlap.operations import _StateDict
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.topk import TopKConfig
from sglang.srt.layers.moe.utils import MoeA2ABackend, RoutingMethodType
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.models.glm4_moe import Glm4MoeSparseMoeBlock
from sglang.srt.models.minicpm5 import MiniCPM5Moe
from sglang.srt.runtime_context import get_context, get_flags, get_model, get_parallel
from sglang.test.test_utils import CustomTestCase


class TestFusedSharedExpertScaling(CustomTestCase):
    # 256 physical routed experts over ep_size=8 -> 32 local routed per rank.
    NUM_PHYSICAL_ROUTED = 256
    EP_SIZE = 8
    EP_RANK = 0
    ROUTED_SCALING_FACTOR = 2.5

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(torch._dynamo.config, "disable", True))

    def test_two_batch_overlap_epilogue_applies_factor_once(self):
        """The overlap epilogue must apply the routed scale exactly once."""
        torch.manual_seed(0)
        routed = torch.randn(4, 6)
        shared = torch.randn(4, 6)
        for folded_in_topk in (False, True):
            for has_shared in (False, True):
                with self.subTest(folded_in_topk=folded_in_topk, has_shared=has_shared):
                    moe = SimpleNamespace(
                        routed_scaling_factor=self.ROUTED_SCALING_FACTOR,
                        routed_scaling_factor_fused_in_topk=folded_in_topk,
                        moe_a2a_backend=MoeA2ABackend.DEEPEP,
                    )
                    state = _StateDict()
                    state.hidden_states_after_combine = routed.clone()
                    state.shared_output = shared.clone() if has_shared else None
                    DeepseekV2MoE.op_output(moe, state)

                    expected = routed * (
                        1.0 if folded_in_topk else self.ROUTED_SCALING_FACTOR
                    )
                    if has_shared:
                        expected = expected + shared
                    torch.testing.assert_close(state.hidden_states_mlp_output, expected)

    def test_per_token_bias_keeps_the_shared_coefficient_independent(self):
        """Dynamic routing must not scale shared output by the selected-score sum."""
        logits = torch.zeros(2, 16)
        rsf = self.ROUTED_SCALING_FACTOR
        for renormalize in (False, True):
            for folded in (False, True):
                with self.subTest(renormalize=renormalize, folded=folded):
                    weights, _ = topk_module.biased_grouped_topk_impl(
                        logits,
                        logits,
                        torch.zeros_like(logits),
                        topk=5,
                        renormalize=renormalize,
                        num_expert_group=4,
                        topk_group=2,
                        num_fused_shared_experts=1,
                        routed_scaling_factor=rsf,
                        apply_routed_scaling_factor_on_output=folded,
                    )
                    shared = weights[:, -1] * (1.0 if folded else rsf)
                    torch.testing.assert_close(shared, torch.ones_like(shared))

    def _route_with_per_rank_slots(self, *, num_fused_shared_experts, logits, bias):
        topk_config = TopKConfig(
            top_k=8 + num_fused_shared_experts,
            shared_experts=SharedExpertsConfig(
                num_fused_shared_experts=num_fused_shared_experts
            ),
            renormalize=True,
            correction_bias=bias,
            torch_native=True,
            scoring_func="sigmoid",
            routed_scaling_factor=self.ROUTED_SCALING_FACTOR,
            allow_routed_experts_capture=False,
        )
        with (
            patch.object(topk_module, "_use_aiter", False),
            patch.object(
                topk_module,
                "has_per_rank_fused_shared_slots",
                side_effect=lambda num_fused: num_fused > 0,
            ),
            get_parallel().override(moe_ep_size=self.EP_SIZE, moe_ep_rank=self.EP_RANK),
        ):
            out = topk_module.select_experts(
                torch.empty(logits.shape[0], 1), logits, topk_config
            )
        return out.topk_ids, out.topk_weights

    def test_per_rank_slot_routes_like_no_fusion(self):
        """With per-rank shared slots the router must pick and renormalize the
        routed experts alone. Asked for top_k with the shared slot counted, it
        renormalized over one routed expert too many, which the shared column
        then overwrote, so the kept routed weights summed to about 0.9."""
        torch.manual_seed(0)
        logits = torch.randn(16, self.NUM_PHYSICAL_ROUTED)
        bias = 0.1 * torch.randn(self.NUM_PHYSICAL_ROUTED)
        ref_ids, ref_weights = self._route_with_per_rank_slots(
            num_fused_shared_experts=0, logits=logits, bias=bias
        )
        ids, weights = self._route_with_per_rank_slots(
            num_fused_shared_experts=1, logits=logits, bias=bias
        )

        self.assertEqual(ids.shape, (16, 9))
        torch.testing.assert_close(weights[:, :8].sum(-1), torch.ones(16))
        # Rank r's routed block starts at r * (num_local_routed + 1).
        num_local_routed = self.NUM_PHYSICAL_ROUTED // self.EP_SIZE
        expected_ids = ref_ids + ref_ids // num_local_routed
        order, ref_order = ids[:, :8].argsort(-1), expected_ids.argsort(-1)
        self.assertTrue(
            torch.equal(
                ids[:, :8].gather(-1, order), expected_ids.gather(-1, ref_order)
            )
        )
        torch.testing.assert_close(
            weights[:, :8].gather(-1, order), ref_weights.gather(-1, ref_order)
        )

    def test_model_shared_scaling_matches_ep_layout(self):
        """Standard EP must scale fused shared slots by 1 / ep_size."""
        scenarios = (
            (4, MoeA2ABackend.NONE, 0.25, 0.25),
            (1, MoeA2ABackend.NONE, None, 1.0),
            (4, MoeA2ABackend.MEGAMOE, None, 1.0),
        )
        experts = SimpleNamespace(
            runner_backend=None,
            routing_method_type=RoutingMethodType.DeepSeekV3,
            should_fuse_routed_scaling_factor_in_topk=False,
        )

        def make_experts(**_):
            return experts

        config = SimpleNamespace(
            num_experts_per_tok=2,
            routed_scaling_factor=1.0,
            n_routed_experts=16,
            n_shared_experts=1,
            hidden_size=8,
            moe_intermediate_size=16,
            hidden_act="silu",
            norm_topk_prob=True,
            n_group=4,
            topk_group=2,
        )
        with (
            get_context().override_server_args(),
            get_model().override(
                shared_experts=SharedExpertsConfig(num_fused_shared_experts=1)
            ),
            patch.object(topk_module, "_is_cuda", False),
            patch.object(topk_module, "_is_hip", False),
            patch.object(topk_module, "_use_aiter", False),
            patch.object(
                topk_module,
                "biased_grouped_topk",
                topk_module.biased_grouped_topk_impl.eager,
            ),
            patch(
                "sglang.srt.models.glm4_moe.get_moe_impl_class",
                return_value=make_experts,
            ),
            patch(
                "sglang.srt.models.minicpm5.get_moe_impl_class",
                return_value=make_experts,
            ),
        ):
            for ep_size, backend, expected_factor, expected_weight in scenarios:
                with (
                    get_flags().moe.override(a2a_backend=backend),
                    get_parallel().override(
                        tp_size=ep_size,
                        attn_tp_size=ep_size,
                        moe_ep_size=ep_size,
                        moe_ep_rank=0,
                    ),
                ):
                    for model_cls in (Glm4MoeSparseMoeBlock, MiniCPM5Moe):
                        with self.subTest(
                            model=model_cls.__name__,
                            ep_size=ep_size,
                            backend=backend,
                        ):
                            model = model_cls(config, layer_id=0)
                            model.gate.e_score_correction_bias.data.zero_()
                            cfg = model.topk.topk_config
                            cfg.allow_routed_experts_capture = False
                            output = topk_module.select_experts(
                                torch.zeros(2, 8),
                                torch.zeros(2, 16),
                                cfg,
                            )
                            self.assertEqual(
                                cfg.fused_shared_experts_scaling_factor,
                                expected_factor,
                            )
                            torch.testing.assert_close(
                                output.topk_weights[:, -1],
                                torch.full((2,), expected_weight),
                            )


if __name__ == "__main__":
    unittest.main()
