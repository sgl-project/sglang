import unittest

import torch
import torch.nn as nn

from sglang.kernels.ops.attention.loop_gate_blend import fused_loop_gate_blend
from sglang.srt.models.iquest_loopcoder import (
    IQuestLoopCoderForCausalLM,
    LoopGateProjection,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


def _hf_reference_gate_blend(q, global_attn, local_attn, weight, bias):
    heads, dim = weight.shape
    query = q.view(-1, heads, dim)
    gate = torch.sigmoid(torch.einsum("thd,hd->th", query, weight) + bias)
    gate = gate.unsqueeze(-1)
    return (
        global_attn.view_as(query) * gate + local_attn.view_as(query) * (1 - gate)
    ).flatten(1)


class TestIQuestLoopGate(CustomTestCase):
    def test_load_gate_shards(self):
        heads, dim = 40, 128
        torch.manual_seed(0)
        weights = [(torch.randn(heads, dim), torch.randn(heads)) for _ in range(2)]
        checkpoint = {}
        for i, (weight, bias) in enumerate(weights):
            prefix = "model." if i == 0 else ""
            checkpoint[f"{prefix}gate_projections.{i}.weight"] = weight
            checkpoint[f"{prefix}gate_projections.{i}.bias"] = bias

        for size, rank in ((1, 0), (2, 0), (2, 1)):
            with (
                self.subTest(size=size, rank=rank),
                published_topology(tp_size=size, ranks={"world_rank": rank}),
            ):
                model = nn.Module()
                model.model = nn.Module()
                gates = nn.ModuleList(LoopGateProjection(heads, dim) for _ in weights)
                model.model.gate_projections = gates
                IQuestLoopCoderForCausalLM.load_weights(model, checkpoint.items())
                for layer, (weight, bias) in zip(gates, weights):
                    torch.testing.assert_close(
                        layer.gate_proj.weight, weight.chunk(size)[rank], rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        layer.gate_proj.bias, bias.chunk(size)[rank], rtol=0, atol=0
                    )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.no_grad()
    def test_gate_blend(self):
        torch.manual_seed(42)
        dim = 128
        with published_topology():
            for heads in (40, 20):
                layer = LoopGateProjection(heads, dim).to("cuda", torch.bfloat16)
                w, b = layer.gate_proj.weight, layer.gate_proj.bias
                w.normal_(std=0.1)
                b.normal_(std=0.1)
                for tokens in (0, 1, 16, 32, 64, 65):
                    with self.subTest(heads=heads, tokens=tokens):
                        q = torch.randn(
                            tokens, heads * dim, dtype=w.dtype, device=w.device
                        )
                        global_attn, local_attn = (
                            torch.randn_like(q),
                            torch.randn_like(q),
                        )
                        args = (q, global_attn, local_attn, w, b)
                        got = fused_loop_gate_blend(*args, heads, dim)
                        if not tokens:
                            self.assertEqual(got.shape, q.shape)
                            continue

                        gate = layer(q.view(tokens, heads, dim).transpose(0, 1))
                        eager = global_attn * gate + local_attn * (1 - gate)
                        hf = _hf_reference_gate_blend(*args)
                        torch.testing.assert_close(got, hf, atol=4e-2, rtol=2e-2)
                        torch.testing.assert_close(got, eager, atol=4e-2, rtol=2e-2)
                        fp32 = _hf_reference_gate_blend(*(t.float() for t in args)).to(
                            w.dtype
                        )
                        self.assertLessEqual(
                            (got.float() - fp32.float()).abs().max().item(),
                            (eager.float() - fp32.float()).abs().max().item() + 2e-2,
                        )
                        if tokens in (1, 16, 64):
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                captured = layer.blend_attention(
                                    q, global_attn, local_attn
                                )
                            q.normal_()
                            graph.replay()
                            expected = fused_loop_gate_blend(*args, heads, dim)
                            torch.testing.assert_close(
                                captured, expected, rtol=0, atol=0
                            )


if __name__ == "__main__":
    unittest.main()
