"""QSA paged chunk prefill over an FP8 KV pool on gfx950.

``sparse_gqa_paged_prefill_triton`` runs one pipeline stage when the pool is
FP8 on gfx950, and its output must stay exactly the pack path's
(``pack_qsa_prefill_kv`` to BF16, then ``sparse_gqa_fwd_interface_triton_ck``):
FP8 e4m3 to BF16 is exact and the stage count does not change the arithmetic.
"""

import unittest

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.qsa import sparse_attn
from sglang.srt.layers.attention.qsa.sparse_attn import (
    pack_qsa_prefill_kv,
    sparse_gqa_fwd_interface_triton_ck,
    sparse_gqa_paged_prefill_triton,
)
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")


def _paged_and_packed(
    prefix_lens, extend_lens, *, q_heads, kv_heads, head_dim, topk, seed
):
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(seed)
    seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
    batch = len(seq_lens)
    capacity = sum(seq_lens) + 97
    k_pool, v_pool = [
        torch.randn((capacity, kv_heads, head_dim), generator=gen, device=device).to(
            torch.float8_e4m3fn
        )
        for _ in range(2)
    ]
    # Requests sit on shuffled rows of a wider table; slots are a permutation.
    req_to_token = torch.zeros(
        (batch + 3, max(seq_lens) + 16), dtype=torch.int32, device=device
    )
    req_indices = torch.randperm(batch + 3, generator=gen, device=device)[:batch]
    slots = torch.randperm(capacity, generator=gen, device=device).to(torch.int32)
    offset = 0
    for row, length in zip(req_indices.tolist(), seq_lens):
        req_to_token[row, :length] = slots[offset : offset + length]
        offset += length
    total_q = sum(extend_lens)
    q = torch.randn((total_q, q_heads, head_dim), generator=gen, device=device).to(
        torch.bfloat16
    )
    indices = torch.full((total_q, topk), -1, dtype=torch.int32)
    cpu_gen = torch.Generator().manual_seed(seed)
    row = 0
    for prefix, extend in zip(prefix_lens, extend_lens):
        for i in range(extend):
            picked = torch.randperm(prefix + i + 1, generator=cpu_gen)[:topk]
            indices[row, : picked.numel()] = picked.to(torch.int32)
            row += 1
    indices = indices.to(device)
    lens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    cu_k = F.pad(lens.cumsum(0), (1, 0)).to(torch.int32)
    cu_q = F.pad(torch.tensor(extend_lens, device=device).cumsum(0), (1, 0)).to(
        torch.int32
    )
    scale = head_dim**-0.5
    packed_k, packed_v = pack_qsa_prefill_kv(
        k=k_pool,
        v=v_pool,
        req_to_token=req_to_token,
        req_indices=req_indices,
        cu_k=cu_k,
        total_k=sum(seq_lens),
        max_k=max(seq_lens),
        output_dtype=q.dtype,
    )
    expected = sparse_gqa_fwd_interface_triton_ck(
        q, packed_k, packed_v, indices, cu_q, cu_k, lens, scale
    )
    actual = sparse_gqa_paged_prefill_triton(
        q,
        k_pool,
        v_pool,
        req_to_token[req_indices],
        indices,
        cu_q,
        lens,
        scale,
        max_q=max(extend_lens),
    )
    return expected, actual


@unittest.skipUnless(is_gfx95_supported(), "the one-stage FP8 rule is gfx950's")
class TestQsaPagedPrefillFp8(CustomTestCase):
    def test_fp8_pool_runs_one_stage(self):
        fp8 = torch.empty((1, 2, 64), dtype=torch.float8_e4m3fn, device="cuda")
        bf16 = torch.empty((1, 2, 64), dtype=torch.bfloat16, device="cuda")
        for total_q in (16, 100, 400, 4096):
            with self.subTest(total_q=total_q):
                table = sparse_attn._get_best_config(total_q)
                self.assertEqual(
                    sparse_attn._paged_prefill_config(total_q, fp8), table[:2] + (1,)
                )
                self.assertEqual(
                    sparse_attn._paged_prefill_config(total_q, bf16), table
                )

    def test_fp8_pool_matches_pack_path_bitwise(self):
        shapes = [
            # (prefix_lens, extend_lens, q_heads, kv_heads, head_dim, topk)
            ([5, 0], [9, 4], 8, 2, 64, 6),  # <= 32 query rows; -1 padding
            ([40, 3, 0], [33, 50, 1], 16, 2, 128, 67),  # <= 512 rows
            ([700, 1500], [600, 20], 24, 2, 256, 2051),  # > 512 rows, served dims
            ([2100, 4000], [40, 520], 24, 2, 256, 2051),  # full top-k, no padding
        ]
        for i, (prefix, extend, qh, kvh, hd, topk) in enumerate(shapes):
            with self.subTest(shape=i):
                expected, actual = _paged_and_packed(
                    prefix,
                    extend,
                    q_heads=qh,
                    kv_heads=kvh,
                    head_dim=hd,
                    topk=topk,
                    seed=i,
                )
                self.assertFalse(torch.isnan(expected).any())
                self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
