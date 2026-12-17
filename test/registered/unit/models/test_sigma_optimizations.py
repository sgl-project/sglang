import unittest
from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.models.nemotron_labs_sigma import NemotronLabsSigmaModel
from sglang.srt.models.sigma_optimizations import (
    SigmaBlockGraph,
    SigmaRMSNorm,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=25, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestSigmaOptimizations(unittest.TestCase):
    def test_norm_residual_and_autograd(self):
        norm = SigmaRMSNorm(8, eps=1e-5)
        x = torch.randn(3, 8, requires_grad=True)
        residual = torch.randn_like(x)
        original = x.detach().clone()
        actual, r = norm(x, residual)
        summed = x + residual
        expected = (
            summed
            * torch.rsqrt(summed.square().mean(-1, keepdim=True) + 1e-5)
            * norm.weight
        )
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(r, summed)
        torch.testing.assert_close(x, original)
        actual.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(norm.weight.grad)

    def test_loader_packs_original_checkpoint_and_rejects_missing_part(self):
        model = NemotronLabsSigmaModel.__new__(NemotronLabsSigmaModel)
        nn.Module.__init__(model)
        model.config = SimpleNamespace(
            sigma_native_fusions=True,
            vocab_size=7,
            embed_dim=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            intermediate_size=12,
        )
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.qkv_proj = nn.Linear(8, 16, bias=False)
        layer.mlp = nn.Module()
        layer.mlp.gate_up_proj = nn.Linear(8, 24, bias=False)
        layer.mlp.down_proj = nn.Linear(12, 8, bias=False)
        model.layers = nn.ModuleList([layer])
        model.diffusion_head = nn.Linear(8, 7, bias=False)
        model.register_buffer("gamma_bounds", torch.empty(2))
        state = {
            "encoder.layers.0.self_attn.q_proj.weight": torch.randn(8, 8),
            "encoder.layers.0.self_attn.k_proj.weight": torch.randn(4, 8),
            "encoder.layers.0.self_attn.v_proj.weight": torch.randn(4, 8),
            "encoder.layers.0.mlp.gate_proj.weight": torch.randn(12, 8),
            "encoder.layers.0.mlp.up_proj.weight": torch.randn(12, 8),
            "encoder.layers.0.mlp.down_proj.weight": torch.randn(8, 12),
            "diffusion_head.weight": torch.randn(7, 8),
            "replaid_embedding_matrix.matrix": torch.randn(7, 2),
            "gamma_bounds.endpoint_values": torch.tensor([-2.0, 2.0]),
        }
        model.load_weights(state.items())
        torch.testing.assert_close(
            layer.self_attn.qkv_proj.weight,
            torch.cat(
                [
                    state["encoder.layers.0.self_attn." + s + ".weight"]
                    for s in ("q_proj", "k_proj", "v_proj")
                ]
            ),
        )
        torch.testing.assert_close(
            layer.mlp.gate_up_proj.weight,
            torch.cat(
                [
                    state["encoder.layers.0.mlp." + s + ".weight"]
                    for s in ("gate_proj", "up_proj")
                ]
            ),
        )
        del state["encoder.layers.0.self_attn.k_proj.weight"]
        with self.assertRaises(ValueError):
            model.load_weights(state.items())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_graph_replay_uses_fresh_inputs_and_metadata(self):
        with torch.no_grad():
            bias = torch.randn(4, 16, device="cuda")
            x = torch.randn_like(bias)
            fn = lambda inputs: inputs.sin() * 2 + bias
            graph = SigmaBlockGraph(fn, x, (bias,))
            torch.testing.assert_close(graph(x), fn(x))
            y = torch.randn_like(x)
            bias.add_(3)
            torch.testing.assert_close(graph(y), fn(y))
            self.assertEqual(graph.replays, 2)
            with self.assertRaises(ValueError):
                graph(y[:1])

    def test_graph_rejects_cpu(self):
        with self.assertRaises(ValueError):
            SigmaBlockGraph(lambda x: x * 2, torch.ones(2), ())


if __name__ == "__main__":
    unittest.main()
