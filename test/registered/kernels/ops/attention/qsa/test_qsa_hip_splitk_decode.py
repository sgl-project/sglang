"""QSA split-K decode (ROCm and SM8x) vs a torch sparse-GQA reference."""

import unittest

import torch

from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_decode_splitk_triton
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")
register_cuda_ci(est_time=30, stage="base-a-jit-kernel-unit")


def _torch_sparse_gqa_decode(
    q, k_cache, v_cache, req_to_token, row_req_pool_indices, indices, seq_lens, scale
):
    """Eager sparse GQA: gather selected pool slots, then attention in fp32."""
    rows, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group = num_q_heads // num_kv_heads
    out = torch.empty_like(q)
    for r in range(rows):
        req = int(row_req_pool_indices[r].item())
        sl = int(seq_lens[r].item())
        sel = indices[r]
        valid = (sel >= 0) & (sel < sl)
        pos = sel[valid].long()
        if pos.numel() == 0:
            out[r].zero_()
            continue
        slots = req_to_token[req, pos].long()
        k = k_cache[slots].float()  # [S, kv, d]
        v = v_cache[slots].float()
        qr = q[r].float()  # [qh, d]
        o_heads = []
        for qh in range(num_q_heads):
            kvh = qh // group
            scores = (qr[qh] @ k[:, kvh, :].T) * scale
            weights = torch.softmax(scores, dim=-1)
            o_heads.append(weights @ v[:, kvh, :])
        out[r] = torch.stack(o_heads, dim=0).to(q.dtype)
    return out


def _splitk_device() -> bool:
    if not torch.cuda.is_available():
        return False
    return is_hip() or torch.cuda.get_device_capability()[0] == 8


@unittest.skipUnless(_splitk_device(), "split-K decode runs on ROCm and SM8x")
class TestQsaHipSplitkDecode(CustomTestCase):
    def test_splitk_matches_torch_reference(self):
        torch.manual_seed(7)
        device = torch.device("cuda")
        rows, num_q_heads, num_kv_heads, head_dim, topk, pool = 4, 8, 2, 128, 128, 512
        scale = head_dim**-0.5
        q = torch.randn(
            rows, num_q_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        k_cache = torch.randn(
            pool, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        v_cache = torch.randn(
            pool, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        req_to_token = torch.arange(pool, dtype=torch.int32, device=device).view(1, -1)
        req_to_token = req_to_token.expand(2, -1).contiguous()
        row_req = torch.zeros(rows, dtype=torch.int32, device=device)
        row_req[rows // 2 :] = 1
        seq_lens = torch.full((rows,), 256, dtype=torch.int32, device=device)
        # Distinct contiguous windows so both kernels see the same selection.
        indices = torch.stack(
            [
                torch.arange(i * 16, i * 16 + topk, dtype=torch.int32, device=device)
                for i in range(rows)
            ]
        )
        indices = indices.clamp(max=255)

        got = sparse_gqa_decode_splitk_triton(
            q,
            k_cache,
            v_cache,
            req_to_token,
            row_req,
            indices,
            seq_lens,
            scale,
        )
        ref = _torch_sparse_gqa_decode(
            q,
            k_cache,
            v_cache,
            req_to_token,
            row_req,
            indices,
            seq_lens,
            scale,
        )
        torch.testing.assert_close(got.float(), ref.float(), rtol=2e-2, atol=2e-2)

    def test_splitk_ragged_selection(self):
        """Production geometry (8 q heads, 1 KV head, D=256, k=2048): -1 padding,
        positions past seq_len, a row with nothing visible, and verify rows of
        one request with increasing lengths."""
        torch.manual_seed(11)
        device = torch.device("cuda")
        rows, num_q_heads, num_kv_heads, head_dim, topk, pool = 8, 8, 1, 256, 2048, 6144
        scale = head_dim**-0.5
        q = torch.randn(
            rows, num_q_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        k_cache = torch.randn(
            pool, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        v_cache = torch.randn(
            pool, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        req_to_token = torch.stack(
            [torch.randperm(pool, device=device)[:3000] for _ in range(2)]
        ).to(torch.int32)
        row_req = torch.tensor(
            [0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32, device=device
        )
        seq_lens = torch.tensor(
            [2900, 2901, 2902, 2903, 37, 38, 0, 700], dtype=torch.int32, device=device
        )
        indices = torch.stack(
            [torch.randperm(3000, device=device)[:topk] for _ in range(rows)]
        ).to(torch.int32)
        indices[:, -300:] = -1
        got = sparse_gqa_decode_splitk_triton(
            q, k_cache, v_cache, req_to_token, row_req, indices, seq_lens, scale
        )
        ref = _torch_sparse_gqa_decode(
            q, k_cache, v_cache, req_to_token, row_req, indices, seq_lens, scale
        )
        torch.testing.assert_close(got.float(), ref.float(), rtol=2e-2, atol=2e-2)
        assert torch.all(got[6] == 0)

    def test_splitk_cuda_graph_replay(self):
        torch.manual_seed(5)
        device = torch.device("cuda")
        rows, heads, head_dim, topk, pool = 4, 8, 256, 2048, 4096
        scale = head_dim**-0.5
        q = torch.randn(rows, heads, head_dim, dtype=torch.bfloat16, device=device)
        k_cache = torch.randn(pool, 1, head_dim, dtype=torch.bfloat16, device=device)
        v_cache = torch.randn(pool, 1, head_dim, dtype=torch.bfloat16, device=device)
        req_to_token = torch.arange(pool, dtype=torch.int32, device=device).view(1, -1)
        row_req = torch.zeros(rows, dtype=torch.int32, device=device)
        seq_lens = torch.full((rows,), 3000, dtype=torch.int32, device=device)
        indices = torch.arange(topk, dtype=torch.int32, device=device).repeat(rows, 1)
        args = (q, k_cache, v_cache, req_to_token, row_req, indices, seq_lens, scale)
        sparse_gqa_decode_splitk_triton(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = sparse_gqa_decode_splitk_triton(*args)
        q.copy_(torch.randn_like(q))
        seq_lens.copy_(torch.tensor([100, 1500, 2999, 3000], dtype=torch.int32))
        indices.copy_(torch.randperm(3000, device=device)[:topk].repeat(rows, 1))
        graph.replay()
        ref = _torch_sparse_gqa_decode(*args)
        torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
