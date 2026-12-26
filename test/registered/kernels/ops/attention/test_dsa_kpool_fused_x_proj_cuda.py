"""CUDA k-pool indexer: stacked x projection and fused write/quant parity."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd
from sglang.kernels.ops.quantization.act_quant_triton import act_quant
from sglang.srt.layers.attention.dsa.dsa_indexer import rotate_activation
from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool
from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
    INDEX_HEAD_DIM as D,
    kpool_write_tail_and_maybe_compress as kpool_write,
)
from sglang.srt.layers.layernorm import LayerNorm
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


def _bf16(*s, dtype=torch.bfloat16):
    return (torch.randn(*s, device="cuda") * 0.02).bfloat16().to(dtype)


class _Lin:
    def __init__(self, w):
        self.weight = w

    def __call__(self, x):
        return F.linear(x, self.weight), None


@unittest.skipUnless(torch.cuda.is_available() and is_cuda(), "requires CUDA")
class TestKPoolFusedXProjCuda(CustomTestCase):
    @torch.no_grad()
    def test_fused_x_proj_write_quant_and_cuda_graph(self):
        torch.manual_seed(0)
        nh, ps, n, bs, rows = 32, 4, 4, 3, 14
        idx = IndexerKPool.__new__(IndexerKPool)
        torch.nn.Module.__init__(idx)
        idx.layer_id, idx.head_dim, idx.n_heads, idx.block_size = 0, D, nh, D
        idx.rope_head_dim, idx.skip_rope, idx.softmax_scale = 0, True, D**-0.5
        idx.wq_b, idx.wk = _Lin(_bf16(nh * D, 256)), _Lin(_bf16(D, 512))
        idx.weights_proj = _Lin(_bf16(nh, 512, dtype=torch.float32))
        idx.index_kpool_compress_gate = torch.nn.Parameter(_bf16(D, 512), False)
        idx.k_norm = LayerNorm(D, dtype=torch.float32).cuda()
        idx.k_norm.weight.data.uniform_(0.5, 1.5)
        idx.k_norm.bias.data.uniform_(-0.1, 0.1)
        idx.x_proj_weight = None
        idx.fuse_x_projections()
        addr = idx.x_proj_weight.data_ptr()

        x = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16)
        ql = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16)
        q, k, gate, head = idx._get_q_k_fused_x_proj(ql, x)
        rq, rk, _, _ = idx._get_q_k_bf16(ql, x, None, False, None)
        rg = idx._compute_gate_score_if_missing(x, None)
        rh = idx._project_head_gates._torchdynamo_orig_callable(idx, x)
        self.assertTrue(torch.equal(q, rq))
        torch.testing.assert_close(k.float(), rk.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(
            gate.bfloat16().float(), rg.float(), atol=1e-3, rtol=1.6e-2
        )
        torch.testing.assert_close(head, rh, atol=1e-5, rtol=1e-4)

        p = SimpleNamespace(
            page_size=256,
            index_head_dim=D,
            index_page_size=64,
            index_kpool=ps,
            tail_extra_slots=n,
            quant_block_size=D,
        )
        kn = (idx.k_norm.weight, idx.k_norm.bias, idx.k_norm.variance_epsilon)
        tk0 = torch.randn(bs, ps + n, D, device="cuda", dtype=torch.bfloat16)
        ts0 = torch.randn_like(tk0)
        br = torch.zeros((2 * bs, 64 * (D + 4)), dtype=torch.uint8, device="cuda")
        tail_args = (
            torch.randn(ps, D, device="cuda"),
            torch.arange(bs, device="cuda"),
            torch.full((bs,), 3, dtype=torch.int32, device="cuda"),
            torch.zeros(bs, dtype=torch.int32, device="cuda"),
            torch.arange(bs, device="cuda").view(bs, 1),
            torch.arange(1, 13, device="cuda"),
            n,
        )

        def run(key, score, buf, tk, ts, rs, fq=None, hw=None):
            ex = (
                {}
                if fq is None
                else dict(
                    key_norm=kn,
                    query=fq,
                    head_weights=hw,
                    head_scale=nh**-0.5,
                    softmax_scale=idx.softmax_scale,
                )
            )
            return kpool_write(
                p, buf, key[:12], score[:12], tk, ts, *tail_args, rs, **ex
            )

        for rs in (True, False):
            qr, kr, gr, hr = idx._get_q_k_fused_x_proj(ql, x, norm_and_rotate=False)
            kref = torch.empty(rows, D, dtype=torch.bfloat16, device="cuda")
            _layer_norm_fwd(kr, *kn, out=kref)
            tkr, tsr, tkf, tsf = tk0.clone(), ts0.clone(), tk0.clone(), ts0.clone()
            run(kref, gr, torch.zeros_like(br), tkr, tsr, rs)
            wq, ws = act_quant(rotate_activation(qr), D, "ue8m0" if rs else None)
            ww = (hr * nh**-0.5).unsqueeze(-1) * ws * idx.softmax_scale
            fq, _, fw = run(kr, gr, torch.zeros_like(br), tkf, tsf, rs, qr, hr)
            self.assertLessEqual((tkf.float() - tkr.float()).abs().max().item(), 2e-2)
            self.assertTrue(torch.equal(tsf, tsr))
            torch.testing.assert_close(fq.float(), wq.float(), atol=0.5, rtol=0.1)
            torch.testing.assert_close(fw, ww, atol=1e-4, rtol=1e-2)

        g, bg, tkg, tsg = (
            torch.cuda.CUDAGraph(),
            torch.zeros_like(br),
            tk0.clone(),
            ts0.clone(),
        )

        def step(b, tk, ts):
            qr, kr, gr, hr = idx._get_q_k_fused_x_proj(ql, x, norm_and_rotate=False)
            return run(kr, gr, b, tk, ts, True, qr, hr)

        step(bg, tkg, tsg)
        with torch.cuda.graph(g):
            _, _, gw = step(bg, tkg, tsg)
        idx.wk.weight.copy_(_bf16(D, 512))
        idx.weights_proj.weight.copy_(_bf16(nh, 512, dtype=torch.float32))
        idx.fuse_x_projections()
        self.assertEqual(idx.x_proj_weight.data_ptr(), addr)
        tkg.copy_(tk0)
        tsg.copy_(ts0)
        bg.zero_()
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(
            torch.equal(gw, step(torch.zeros_like(bg), tk0.clone(), ts0.clone())[2])
        )


if __name__ == "__main__":
    unittest.main()
