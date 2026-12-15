"""Gemma4 MoE experts use the checkpoint's tanh-approximated GELU, like HF."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Gemma4TextConfig
from transformers.activations import ACT2FN

from sglang.srt.layers.moe.fused_moe_native import fused_moe_forward_native
from sglang.srt.layers.moe.moe_runner import aiter as aiter_runner
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.models.gemma4_causal import gemma4_moe_activation
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _config(hidden_activation="gelu_pytorch_tanh"):
    return Gemma4TextConfig(
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=48,
        num_experts=8,
        top_k_experts=2,
        enable_moe_block=True,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=16,
        vocab_size=128,
        layer_types=["full_attention"],
        hidden_activation=hidden_activation,
        pad_token_id=0,
    )


def _hf_experts(config, x, w13, w2, topk_ids, topk_weights):
    """HF Gemma4TextExperts.forward, written out for explicit weights."""
    act = ACT2FN[config.hidden_activation]
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for k in range(topk_ids.shape[1]):
            e = int(topk_ids[t, k])
            gate, up = (x[t] @ w13[e].T).chunk(2, dim=-1)
            out[t] += (act(gate) * up) @ w2[e].T * topk_weights[t, k]
    return out


class TestGemma4MoeActivation(CustomTestCase):
    def test_selects_gelu_tanh_for_gelu_pytorch_tanh(self):
        self.assertEqual(gemma4_moe_activation(_config(), None), "gelu_tanh")
        fp8 = SimpleNamespace(get_name=lambda: "fp8")
        self.assertEqual(gemma4_moe_activation(_config(), fp8), "gelu_tanh")

    def test_modelopt_keeps_gelu(self):
        for name in ("modelopt_fp4", "modelopt_fp8", "modelopt_mixed"):
            qc = SimpleNamespace(get_name=lambda name=name: name)
            self.assertEqual(gemma4_moe_activation(_config(), qc), "gelu")

    def test_other_activation_keeps_gelu(self):
        self.assertEqual(gemma4_moe_activation(_config("gelu"), None), "gelu")

    def test_aiter_maps_gelu_tanh(self):
        fake_aiter = ModuleType("aiter")
        fake_aiter.ActivationType = SimpleNamespace(
            Silu="Silu", Gelu="Gelu", GeluTanh="GeluTanh"
        )
        with (
            patch.dict(sys.modules, {"aiter": fake_aiter}),
            patch.object(aiter_runner, "is_gfx95_supported", return_value=False),
        ):
            tanh = MoeRunnerConfig(activation="gelu_tanh")
            erf = MoeRunnerConfig(activation="gelu")
            self.assertEqual(aiter_runner._aiter_activation(tanh), "GeluTanh")
            self.assertEqual(aiter_runner._aiter_activation(erf), "Gelu")

    def test_native_moe_matches_hf_reference(self):
        config = _config()
        torch.manual_seed(0)
        T, H, I, E, K = 5, config.hidden_size, config.moe_intermediate_size, 8, 2
        x = torch.randn(T, H, dtype=torch.float64)
        w13 = torch.randn(E, 2 * I, H, dtype=torch.float64) * 0.5
        w2 = torch.randn(E, H, I, dtype=torch.float64) * 0.5
        topk_ids = torch.stack([torch.randperm(E)[:K] for _ in range(T)])
        topk_weights = torch.rand(T, K, dtype=torch.float64)
        ref = _hf_experts(config, x, w13, w2, topk_ids, topk_weights)

        def run(activation):
            layer = SimpleNamespace(
                w13_weight=w13,
                w2_weight=w2,
                moe_runner_config=MoeRunnerConfig(activation=activation),
            )
            dispatch = SimpleNamespace(
                hidden_states=x, topk_output=(topk_weights, topk_ids, None)
            )
            return fused_moe_forward_native(layer, dispatch).hidden_states

        tanh_out = run(gemma4_moe_activation(config, None))
        torch.testing.assert_close(tanh_out, ref, rtol=1e-10, atol=1e-10)
        erf_gap = (run("gelu") - ref).abs().max().item()
        self.assertGreater(erf_gap, 1e-6)


if __name__ == "__main__":
    unittest.main()
