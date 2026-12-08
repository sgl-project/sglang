"""MiniMax-M3 hands EPLB every per-expert tensor, NVFP4 MegaMoE alphas included."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.layers.moe.utils import filter_moe_weight_param_global_expert
from sglang.srt.layers.quantization.minimax_m3_nvfp4 import (
    _set_mega_moe_alphas,
    _set_trtllm_swiglu_params,
)
from sglang.srt.models.minimax_m3 import MiniMaxM3MoE, collect_routed_experts_weights
from sglang.srt.models.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NUM_LOCAL = 4


def _experts(num_local=NUM_LOCAL):
    experts = nn.Module()
    experts.num_local_experts = num_local
    for name, shape in (
        ("w13_weight_packed", (num_local, 8, 4)),
        ("w13_weight_global_scale", (num_local,)),
        ("w2_weight_global_scale", (num_local,)),
        ("w2_input_global_scale", (num_local,)),
    ):
        experts.register_parameter(
            name,
            nn.Parameter(torch.rand(shape) + 0.5, requires_grad=False),
        )
    # A layer-wide tensor EPLB must leave alone.
    experts.register_parameter(
        "layer_scale", nn.Parameter(torch.ones(1), requires_grad=False)
    )
    return experts


def _moe(experts, num_fused_shared=0):
    moe = MiniMaxM3MoE.__new__(MiniMaxM3MoE)
    nn.Module.__init__(moe)
    moe.experts = experts
    moe.num_fused_shared_experts = num_fused_shared
    return moe


class TestMegaMoeAlphasMoveWithExperts(CustomTestCase):
    def test_alphas_are_per_expert_parameters(self):
        experts = _experts()
        _set_mega_moe_alphas(experts)
        params = dict(experts.named_parameters())
        s13 = experts.w13_weight_global_scale.data
        s2 = experts.w2_weight_global_scale.data
        s2_in = experts.w2_input_global_scale.data
        expected = {
            "mega_l1_alphas": s13.float().reciprocal(),
            "mega_l2_act_scales": s2_in.float(),
            "mega_l2_alphas": s2.float().reciprocal() / s2_in,
        }
        for name, value in expected.items():
            self.assertIn(name, params)
            self.assertTrue(
                filter_moe_weight_param_global_expert(name, params[name], NUM_LOCAL)
            )
            torch.testing.assert_close(params[name].data, value)

    def test_act_scales_survive_in_place_source_update(self):
        experts = _experts()
        _set_mega_moe_alphas(experts)
        before = experts.mega_l2_act_scales.data.clone()
        experts.w2_input_global_scale.data.fill_(1.0)
        torch.testing.assert_close(experts.mega_l2_act_scales.data, before)


def _trtllm_experts(activation="swigluoai", clamp=7.0):
    experts = _experts()
    experts.register_parameter(
        "g1_alphas",
        nn.Parameter(torch.rand(NUM_LOCAL) + 0.5, requires_grad=False),
    )
    experts.moe_runner_config = SimpleNamespace(
        gemm1_alpha=1.702, gemm1_beta=1.0, gemm1_clamp_limit=clamp, swiglu_limit=None
    )
    experts._minimax_activation = activation
    return experts


class TestTrtllmSwigluParamsMoveWithExperts(CustomTestCase):
    def test_clamp_and_beta_are_per_expert_parameters(self):
        experts = _trtllm_experts()
        _set_trtllm_swiglu_params(experts)
        params = dict(experts.named_parameters())
        g1 = experts.g1_alphas.data
        expected = {
            "gemm1_clamp_limit": 7.0 / g1,
            "gemm1_beta": 1.0 / g1,
            "gemm1_alpha": torch.full_like(g1, 1.702),
        }
        for name, value in expected.items():
            self.assertIn(name, params)
            self.assertTrue(
                filter_moe_weight_param_global_expert(name, params[name], NUM_LOCAL)
            )
            torch.testing.assert_close(params[name].data, value)

    def test_eplb_moves_clamp_and_beta_with_g1(self):
        experts = _trtllm_experts()
        _set_trtllm_swiglu_params(experts)
        # A rebalance permutes every tensor it is handed, in place.
        perm = torch.tensor([2, 0, 3, 1])
        for weight in _moe(experts).get_moe_weights():
            weight.copy_(weight[perm].clone())
        g1 = experts.g1_alphas.data
        torch.testing.assert_close(experts.gemm1_clamp_limit.data, 7.0 / g1)
        torch.testing.assert_close(experts.gemm1_beta.data, 1.0 / g1)

    def test_plain_swiglu_without_a_clamp_registers_nothing(self):
        experts = _trtllm_experts(activation="swiglu", clamp=None)
        _set_trtllm_swiglu_params(experts)
        for name in ("gemm1_clamp_limit", "gemm1_alpha", "gemm1_beta"):
            self.assertIsNone(getattr(experts, name))
            self.assertNotIn(name, dict(experts.named_parameters()))

    def test_reprocessing_keeps_parameter_identity(self):
        experts = _trtllm_experts()
        _set_trtllm_swiglu_params(experts)
        clamp = experts.gemm1_clamp_limit
        experts.g1_alphas.data.mul_(2.0)
        _set_trtllm_swiglu_params(experts)
        self.assertIs(experts.gemm1_clamp_limit, clamp)
        torch.testing.assert_close(clamp.data, 7.0 / experts.g1_alphas.data)


class TestRoutedExpertsWeights(CustomTestCase):
    def test_get_moe_weights_includes_alphas_and_skips_layer_wide(self):
        experts = _experts()
        _set_mega_moe_alphas(experts)
        weights = _moe(experts).get_moe_weights()
        ptrs = {w.data_ptr() for w in weights}
        for name in ("w13_weight_packed", "mega_l1_alphas", "mega_l2_alphas"):
            self.assertIn(getattr(experts, name).data_ptr(), ptrs)
        self.assertNotIn(experts.layer_scale.data_ptr(), ptrs)
        self.assertTrue(all(w.shape[0] == NUM_LOCAL for w in weights))

    def test_fused_shared_slots_are_excluded(self):
        experts = _experts(num_local=NUM_LOCAL + 1)
        weights = _moe(experts, num_fused_shared=1).get_moe_weights()
        self.assertTrue(all(w.shape[0] == NUM_LOCAL for w in weights))

    def test_collect_keeps_only_sparse_layers_in_range(self):
        sparse = _moe(_experts())
        layers = [
            SimpleNamespace(mlp=nn.Identity()),
            SimpleNamespace(mlp=sparse),
            SimpleNamespace(mlp=_moe(_experts())),
        ]
        model = SimpleNamespace(layers=layers, start_layer=0, end_layer=2)
        out = collect_routed_experts_weights(model)
        self.assertEqual(list(out), [1])
        self.assertEqual(len(out[1]), len(sparse.get_moe_weights()))

    def test_loaded_architecture_exposes_the_eplb_hook(self):
        # The checkpoint loads the VL class, so EPLB reads the hook there.
        self.assertIsInstance(
            MiniMaxM3SparseForConditionalGeneration.__dict__.get(
                "routed_experts_weights_of_layer"
            ),
            property,
        )


if __name__ == "__main__":
    unittest.main()
