"""HIP QSA split-K decode vs a torch sparse-GQA reference."""

import unittest

import torch

from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_decode_splitk_triton
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")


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


@unittest.skipUnless(is_hip() and torch.cuda.is_available(), "ROCm-only kernel")
class TestQsaHipSplitkDecode(CustomTestCase):
    def test_splitk_matches_torch_reference(self):
        self._check_splitk(4, 8, 128, 128)

    def test_qwen4_mixed_decode(self):
        # Exercise both a full final tile and a partial one, with empty
        # partitions for the shorter requests in the same batch.
        for rows in (1, 2, 4):
            for topk in (2048, 2051):
                with self.subTest(rows=rows, topk=topk):
                    self._check_splitk(rows, 16, 256, topk)

    def _check_splitk(self, rows, num_q_heads, head_dim, topk):
        torch.manual_seed(7)
        device = torch.device("cuda")
        num_kv_heads, pool = 2, max(512, topk + rows * 16)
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
        if topk > 256:
            seq_lens[::2] = pool
            indices[:, -1] = -1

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


if __name__ == "__main__":
    unittest.main()
