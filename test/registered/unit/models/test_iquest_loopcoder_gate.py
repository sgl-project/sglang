"""Unit tests for IQuestLoopCoder gate weight loading and fused BF16 gate blend."""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.attention.loop_gate_blend import fused_loop_gate_blend
from sglang.srt.models.iquest_loopcoder import IQuestLoopCoderForCausalLM
from sglang.test.test_utils import CustomTestCase


class _ColumnShardedGateProj(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, tp_rank: int, tp_size: int):
        super().__init__()
        local_heads = num_heads // tp_size
        self.weight = nn.Parameter(torch.zeros(local_heads, head_dim))
        self.bias = nn.Parameter(torch.zeros(local_heads))

        def _col_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
            shard = loaded_weight.shape[0] // tp_size
            param.data.copy_(loaded_weight[tp_rank * shard : (tp_rank + 1) * shard])

        self.weight.weight_loader = _col_loader
        self.bias.weight_loader = _col_loader


class _LoopGateHolder(nn.Module):
    def __init__(
        self, num_layers: int, num_heads: int, head_dim: int, tp_rank: int, tp_size: int
    ):
        super().__init__()
        self.model = nn.Module()
        self.model.gate_projections = nn.ModuleList(
            [nn.Module() for _ in range(num_layers)]
        )
        for layer in self.model.gate_projections:
            layer.gate_proj = _ColumnShardedGateProj(
                num_heads, head_dim, tp_rank, tp_size
            )


def _hf_reference_gate_blend(
    q, global_attn, local_attn, weight, bias, num_heads, head_dim
):
    num_tokens = q.shape[0]
    q_4d = q.view(1, num_tokens, num_heads, head_dim).transpose(1, 2)
    gate_logits = torch.einsum("bhsd,hd->bhs", q_4d, weight) + bias[None, :, None]
    gate = torch.sigmoid(gate_logits).unsqueeze(-1)
    g_4d = global_attn.view(1, num_tokens, num_heads, head_dim).transpose(1, 2)
    l_4d = local_attn.view(1, num_tokens, num_heads, head_dim).transpose(1, 2)
    return (
        (g_4d * gate + l_4d * (1 - gate))
        .transpose(1, 2)
        .reshape(num_tokens, num_heads * head_dim)
    )


def _eager_loop_gate_blend(
    q, global_attn, local_attn, weight, bias, num_heads, head_dim
):
    num_tokens = q.shape[0]
    q_reshaped = q.view(num_tokens, num_heads, head_dim).transpose(0, 1)
    gate_logits = F.linear(q_reshaped.reshape(-1, head_dim), weight, bias).reshape(
        num_heads, num_tokens, num_heads
    )
    gate_logits = (
        torch.diagonal(gate_logits, dim1=0, dim2=2).transpose(0, 1).unsqueeze(-1)
    )
    gate = (
        torch.sigmoid(gate_logits)
        .transpose(0, 1)
        .expand(-1, -1, head_dim)
        .reshape(num_tokens, num_heads * head_dim)
    )
    return global_attn * gate + local_attn * (1 - gate)


class TestIQuestLoopGate(CustomTestCase):
    def test_load_weights_maps_model_gate_projections_tp1_and_tp2(self):
        """HF checkpoints store model.gate_projections.{i}.{weight,bias}; verify loading and TP sharding."""
        num_heads, head_dim, num_layers = 40, 128, 2
        for tp_size in (1, 2):
            for tp_rank in range(tp_size):
                holder = _LoopGateHolder(
                    num_layers, num_heads, head_dim, tp_rank, tp_size
                )
                torch.manual_seed(100 + tp_size)
                hf_weights = []
                expected = {}
                shard = num_heads // tp_size
                for layer_idx in range(num_layers):
                    full_w = torch.randn(num_heads, head_dim)
                    full_b = torch.randn(num_heads)
                    prefix = "model." if layer_idx == 0 else ""
                    hf_weights.append(
                        (f"{prefix}gate_projections.{layer_idx}.weight", full_w)
                    )
                    hf_weights.append(
                        (f"{prefix}gate_projections.{layer_idx}.bias", full_b)
                    )
                    expected[f"model.gate_projections.{layer_idx}.gate_proj.weight"] = (
                        full_w[tp_rank * shard : (tp_rank + 1) * shard]
                    )
                    expected[f"model.gate_projections.{layer_idx}.gate_proj.bias"] = (
                        full_b[tp_rank * shard : (tp_rank + 1) * shard]
                    )

                IQuestLoopCoderForCausalLM.load_weights(holder, hf_weights)

                params = dict(holder.named_parameters())
                for name, exp in expected.items():
                    self.assertTrue(
                        torch.equal(params[name], exp),
                        f"Mismatch for {name} at tp_size={tp_size}, tp_rank={tp_rank}",
                    )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fused_gate_blend_matches_hf_and_eager_with_cuda_graph(self):
        for num_heads in (40, 20):
            head_dim = 128
            for num_tokens in (0, 1, 16, 32, 64, 65):
                torch.manual_seed(42 + num_heads + num_tokens)
                q = torch.randn(
                    num_tokens,
                    num_heads * head_dim,
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                ga = torch.randn_like(q)
                la = torch.randn_like(q)
                w = (
                    torch.randn(
                        num_heads, head_dim, dtype=torch.bfloat16, device="cuda"
                    )
                    * 0.1
                )
                b = torch.randn(num_heads, dtype=torch.bfloat16, device="cuda") * 0.1

                got = fused_loop_gate_blend(q, ga, la, w, b, num_heads, head_dim)
                if num_tokens == 0:
                    self.assertEqual(got.shape, ga.shape)
                    continue

                ref_hf = _hf_reference_gate_blend(q, ga, la, w, b, num_heads, head_dim)
                ref_eager = _eager_loop_gate_blend(q, ga, la, w, b, num_heads, head_dim)
                torch.testing.assert_close(got, ref_hf, atol=4e-2, rtol=2e-2)
                torch.testing.assert_close(got, ref_eager, atol=4e-2, rtol=2e-2)

                ref_fp32 = _hf_reference_gate_blend(
                    q.float(),
                    ga.float(),
                    la.float(),
                    w.float(),
                    b.float(),
                    num_heads,
                    head_dim,
                ).to(torch.bfloat16)
                self.assertLessEqual(
                    (got.float() - ref_fp32.float()).abs().max().item(),
                    (ref_eager.float() - ref_fp32.float()).abs().max().item() + 2e-2,
                )

                if num_tokens in (1, 16, 64):
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        cg_out = fused_loop_gate_blend(
                            q, ga, la, w, b, num_heads, head_dim
                        )
                    g.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(cg_out, got))


if __name__ == "__main__":
    unittest.main()
