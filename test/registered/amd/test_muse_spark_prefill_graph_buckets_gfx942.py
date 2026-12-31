"""Muse Spark's default prefill graph sizes on gfx942: the routing front and the row-major dense GEMMs capture at
every size. A server captures all of them at startup, so a tile that needs more than gfx942's 64 KB LDS stops it."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.arg_groups.muse_spark_hook import MUSE_SPARK_GFX942_PREFILL_GRAPH_TOKENS
from sglang.srt.utils import is_gfx942_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, stage="base-a", runner_config="1-gpu-small-amd")

HIDDEN, POOLED, EXPERTS, EPS = 8192, 4096, 256, 1e-6


def _rel_err(out, ref):
    return ((out.float() - ref).norm() / ref.norm()).item()


def _captured(launch):
    """The outputs of ``launch`` replayed from a graph."""
    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = launch()
    for out in outputs:
        out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    return outputs


@unittest.skipUnless(is_gfx942_supported(), "gfx942 (MI300X / MI325X) only")
class TestMuseSparkPrefillGraphBucketsGfx942(CustomTestCase):
    def setUp(self):
        self.gen = torch.Generator(device="cuda").manual_seed(0)

    def rand(self, *shape, scale=1.0, dtype=torch.bfloat16):
        x = torch.randn(*shape, device="cuda", generator=self.gen) * scale
        return x.to(dtype)

    def test_routing_front(self):
        from sglang.kernels.ops.moe.router_pooler_topk import (
            pack_joint_router_pooler_weight,
        )
        from sglang.srt.rocm_muse_spark import router_pooler

        router = self.rand(HIDDEN, EXPERTS, scale=0.02, dtype=torch.float32)
        packed = pack_joint_router_pooler_weight(
            router, self.rand(POOLED, HIDDEN, scale=0.02)
        )
        pooler = packed[:POOLED]
        norm = torch.ones(POOLED, device="cuda", dtype=torch.bfloat16)
        op = SimpleNamespace(
            router_score_normalization="sigmoid",
            num_valid_tokens=None,
            local_expert_mapping=None,
            sol_topk_out=None,
        )
        moe = SimpleNamespace(
            layer_idx=0,
            top_k=8,
            num_experts=EXPERTS,
            router_in_fp32=True,
            router=SimpleNamespace(weight=router),
            router_multiplier=1.0,
            route_scale=1.0,
            expert_bias=torch.zeros(EXPERTS, device="cuda"),
            pre_expert_proj=SimpleNamespace(weight=pooler, bias=None),
            pre_expert_norm=SimpleNamespace(
                weight=norm, eps=EPS, _get_effective_weight=lambda: norm
            ),
            router_pooler_packed_weight=packed,
            router_pooler_fp8_weight=None,
            _routing_op=lambda: op,
        )
        served = []
        for m in MUSE_SPARK_GFX942_PREFILL_GRAPH_TOKENS:
            x = self.rand(m, HIDDEN)
            if not router_pooler.can_share_router_pooler(moe, x):
                continue
            served.append(m)
            with self.subTest(rows=m):
                _, ids, expert_input = _captured(
                    lambda: router_pooler.route_with_shared_pooler(moe, x)[:3]
                )
                ref = x.float() @ pooler.float().T
                ref *= torch.rsqrt(ref.pow(2).mean(-1, keepdim=True) + EPS)
                self.assertLess(_rel_err(expert_input, ref), 1e-2)
                want = (x.float() @ router).topk(8, dim=-1).indices
                same = ids.long().sort(-1).values == want.sort(-1).values
                self.assertGreater(same.float().mean().item(), 0.97)
        self.assertEqual(served, [4, 8, 16, 24, 32, 48, 64, 80, 96, 128])

    def test_dense_gemms(self):
        from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import (
            rowmajor_gemm,
            rowmajor_gemm_applies,
        )

        launched = 0
        # One TP4 rank's attention output projection, and the MoE unpooler.
        for n, k in ((HIDDEN, 2048), (HIDDEN, POOLED)):
            weight = self.rand(n, k, scale=0.02)
            for m in MUSE_SPARK_GFX942_PREFILL_GRAPH_TOKENS:
                x = self.rand(m, k)
                if not rowmajor_gemm_applies(x, weight):
                    continue
                launched += 1
                with self.subTest(n=n, k=k, rows=m):
                    (y,) = _captured(lambda: (rowmajor_gemm(x, weight),))
                    self.assertLess(_rel_err(y, x.float() @ weight.float().T), 1e-2)
        self.assertGreater(launched, 0)


if __name__ == "__main__":
    unittest.main()
