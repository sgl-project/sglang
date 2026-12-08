"""SM12x CUDA correctness, edge-case, and torch.compile tests for sm120_qsa_bf16_prefill."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention import sm120_qsa_bf16_prefill as sm120_qsa_mod
from sglang.kernels.ops.attention.sm120_qsa_bf16_prefill import (
    sm120_qsa_bf16_prefill,
)
from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_backend_mod
from sglang.srt.layers.attention.qsa.kernel import (
    expand_qsa_block_indices,
    qsa_sparse_attention_reference,
)
from sglang.srt.layers.attention.qsa.sparse_attn import (
    sparse_gqa_fwd_interface_triton,
)
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QwenSparseAttnBackend,
)
from sglang.srt.utils import is_sm120, is_sm120_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _reference_from_logical(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_lens: torch.Tensor,
    scale: float,
    *,
    cu_seqlens_k: torch.Tensor | None = None,
    req_to_token: torch.Tensor | None = None,
    req_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute FP32 oracle via qsa_sparse_attention_reference over physical slots."""
    total_q, topk = topk_indices.shape
    slots = torch.full((total_q, topk), -1, dtype=torch.int64, device=q.device)
    B = kv_lens.shape[0]
    cu_q_cpu = cu_seqlens_q.cpu().tolist()
    kv_lens_cpu = kv_lens.cpu().tolist()
    num_kv_rows = k.shape[0]
    for b in range(B):
        qs, qe = cu_q_cpu[b], cu_q_cpu[b + 1]
        kvl = max(0, kv_lens_cpu[b])
        if qe <= qs:
            continue
        sub = topk_indices[qs:qe].long()
        valid = (sub >= 0) & (sub < kvl)
        if cu_seqlens_k is not None:
            k_base = int(cu_seqlens_k[b].item())
            phys = sub + k_base
            valid = valid & (phys >= 0) & (phys < num_kv_rows)
            slots[qs:qe] = torch.where(valid, phys, torch.full_like(phys, -1))
        else:
            assert req_to_token is not None and req_indices is not None
            ridx = int(req_indices[b].item())
            if 0 <= ridx < req_to_token.shape[0]:
                valid = valid & (sub < req_to_token.shape[1])
                safe_sub = torch.where(valid, sub, torch.zeros_like(sub))
                phys = req_to_token[ridx, safe_sub].long()
                valid = valid & (phys >= 0) & (phys < num_kv_rows)
                slots[qs:qe] = torch.where(valid, phys, torch.full_like(phys, -1))
    return qsa_sparse_attention_reference(q, k, v, slots, scale)


def _assert_bf16_attn_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    self_fin = torch.isfinite(actual).all()
    assert self_fin, "Output contains NaN or Inf"
    torch.testing.assert_close(actual, expected, rtol=2.5e-2, atol=2.5e-2)
    if expected.float().norm() > 1e-3:
        cos = torch.nn.functional.cosine_similarity(
            actual.float().reshape(-1), expected.float().reshape(-1), dim=0
        ).item()
        assert cos > 0.9995, f"Cosine similarity too low: {cos}"


def _make_qsa_block_indices(
    extend_lens: list[int],
    kv_lens: list[int],
    *,
    block_topk: int = 512,
    compress_ratio: int = 4,
    seed: int = 0,
    device: torch.device,
) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    rows = sum(extend_lens)
    block_indices = torch.full((rows, block_topk), -1, dtype=torch.int32)
    q_pos = torch.empty((rows,), dtype=torch.int32)
    seq_lens_row = torch.empty((rows,), dtype=torch.int32)
    row = 0
    for ext, kvl in zip(extend_lens, kv_lens):
        prefix = kvl - ext
        # Share a realistic sliding anchor set across consecutive queries + local drift.
        max_blks = kvl // compress_ratio
        base_perm = (
            torch.randperm(max(1, max_blks), generator=g, dtype=torch.int32)
            if max_blks > 0
            else torch.empty((0,), dtype=torch.int32)
        )
        for j in range(ext):
            pos = prefix + j
            q_pos[row] = pos
            seq_lens_row[row] = kvl
            avail_blks = (pos + 1) // compress_ratio
            if avail_blks > 0:
                if avail_blks <= block_topk:
                    block_indices[row, :avail_blks] = torch.arange(
                        avail_blks, dtype=torch.int32
                    )
                else:
                    valid_perm = base_perm[base_perm < avail_blks]
                    shift = (j // 4) % max(1, valid_perm.numel() - block_topk + 1)
                    block_indices[row, :block_topk] = valid_perm[
                        shift : shift + block_topk
                    ]
            row += 1
    return expand_qsa_block_indices(
        block_indices.to(device),
        q_pos.to(device),
        seq_lens_row.to(device),
        compress_ratio=compress_ratio,
        token_topk=block_topk * compress_ratio,
    )


@unittest.skipUnless(
    is_sm120_supported(), "Requires NVIDIA SM12x GPU (sm_120 / sm_121)"
)
class TestSm120QsaBf16PrefillCuda(CustomTestCase):
    def setUp(self):
        torch.manual_seed(1234)
        self.device = torch.device("cuda")

    def test_all_supported_group_sizes_flat_and_paged(self):
        """Exact parity against FP32 reference across G in {4, 8, 12, 16}, flat & paged."""
        head_dim = 256
        scale = head_dim**-0.5
        for hkv, group_size in [(2, 4), (2, 8), (1, 8), (2, 12), (2, 16)]:
            with self.subTest(hkv=hkv, group_size=group_size):
                hq = hkv * group_size
                extend_lens = [19, 7]
                kv_lens_list = [67, 45]
                total_q = sum(extend_lens)
                total_k = sum(kv_lens_list)
                q = torch.randn(
                    (total_q, hq, head_dim), dtype=torch.bfloat16, device=self.device
                )
                k = torch.randn(
                    (total_k, hkv, head_dim), dtype=torch.bfloat16, device=self.device
                )
                v = torch.randn(
                    (total_k, hkv, head_dim), dtype=torch.bfloat16, device=self.device
                )
                cu_q = torch.tensor([0, 19, 26], dtype=torch.int32, device=self.device)
                cu_k = torch.tensor([0, 67, 112], dtype=torch.int32, device=self.device)
                kv_lens = torch.tensor(
                    kv_lens_list, dtype=torch.int32, device=self.device
                )
                topk = _make_qsa_block_indices(
                    extend_lens,
                    kv_lens_list,
                    block_topk=16,
                    seed=group_size,
                    device=self.device,
                )

                # Flat mode
                out_flat = sm120_qsa_bf16_prefill(
                    q,
                    k,
                    v,
                    topk,
                    cu_q,
                    kv_lens,
                    scale,
                    cu_seqlens_k=cu_k,
                    max_kv_len=max(kv_lens_list),
                )
                ref_flat = _reference_from_logical(
                    q, k, v, topk, cu_q, kv_lens, scale, cu_seqlens_k=cu_k
                )
                _assert_bf16_attn_close(out_flat, ref_flat)

                # Paged mode with shuffled physical pool slots and int64 req_indices
                pool_slots = 256
                k_pool = torch.randn(
                    (pool_slots, hkv, head_dim),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                v_pool = torch.randn_like(k_pool)
                req_to_token = torch.full(
                    (4, 128), -1, dtype=torch.int32, device=self.device
                )
                perm = torch.randperm(pool_slots, dtype=torch.int32, device=self.device)
                req_to_token[2, :67] = perm[:67]
                req_to_token[0, :45] = perm[67:112]
                req_indices = torch.tensor(
                    [2, 0], dtype=torch.int64, device=self.device
                )
                out_paged = sm120_qsa_bf16_prefill(
                    q,
                    k_pool,
                    v_pool,
                    topk,
                    cu_q,
                    kv_lens,
                    scale,
                    req_to_token=req_to_token,
                    req_indices=req_indices,
                    max_kv_len=max(kv_lens_list),
                )
                ref_paged = _reference_from_logical(
                    q,
                    k_pool,
                    v_pool,
                    topk,
                    cu_q,
                    kv_lens,
                    scale,
                    req_to_token=req_to_token,
                    req_indices=req_indices,
                )
                _assert_bf16_attn_close(out_paged, ref_paged)

    def test_split_k_and_non_split_k_qwen4_realistic_shapes(self):
        """Test split_k > 1 across all G in {4, 8, 12, 16} and split_k == 1 vs Triton."""
        head_dim = 256
        scale = head_dim**-0.5
        hkv = 2

        # Case 1: tiny prefix-hit suffix (Q=26, KV=4096 -> split_k > 1) across ALL G in {4, 8, 12, 16}
        # Exercises G=4 merge (z=8), G=8 merge (256T), G=12 merge (384T), and G=16 merge (512T).
        pool_k = torch.randn(
            (4608, hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        pool_v = torch.randn_like(pool_k)
        req_to_token = torch.randperm(4608, dtype=torch.int32, device=self.device)[
            :4096
        ].unsqueeze(0)
        req_indices = torch.tensor([0], dtype=torch.int32, device=self.device)
        cu_q = torch.tensor([0, 26], dtype=torch.int32, device=self.device)
        kv_lens = torch.tensor([4096], dtype=torch.int32, device=self.device)
        topk = _make_qsa_block_indices(
            [26], [4096], block_topk=512, seed=7, device=self.device
        )
        for group_size in (4, 8, 12, 16):
            with self.subTest(split_k_group_size=group_size):
                q = torch.randn(
                    (26, hkv * group_size, head_dim),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                out = sm120_qsa_bf16_prefill(
                    q,
                    pool_k,
                    pool_v,
                    topk,
                    cu_q,
                    kv_lens,
                    scale,
                    req_to_token=req_to_token,
                    req_indices=req_indices,
                    max_kv_len=4096,
                )
                ref = _reference_from_logical(
                    q,
                    pool_k,
                    pool_v,
                    topk,
                    cu_q,
                    kv_lens,
                    scale,
                    req_to_token=req_to_token,
                    req_indices=req_indices,
                )
                _assert_bf16_attn_close(out, ref)

        # Case 2: larger chunk (Q=2048 -> split_k == 1) vs Triton reference on fresh prefill
        hq = hkv * 8
        q2 = torch.randn((2048, hq, head_dim), dtype=torch.bfloat16, device=self.device)
        k2 = torch.randn(
            (2048, hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        v2 = torch.randn(
            (2048, hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        cu2 = torch.tensor([0, 2048], dtype=torch.int32, device=self.device)
        kvl2 = torch.tensor([2048], dtype=torch.int32, device=self.device)
        topk2 = _make_qsa_block_indices(
            [2048], [2048], block_topk=512, seed=11, device=self.device
        )
        out2 = sm120_qsa_bf16_prefill(
            q2, k2, v2, topk2, cu2, kvl2, scale, cu_seqlens_k=cu2, max_kv_len=2048
        )
        triton2 = sparse_gqa_fwd_interface_triton(q2, k2, v2, 2048, topk2, cu2, scale)
        _assert_bf16_attn_close(out2, triton2)

    def test_edge_cases_zero_keys_empty_req_unsorted_unaligned_and_strided_qkv(self):
        """Verify all-(-1) zero-key rows -> exact 0.0, empty reqs, unsorted/non-4-aligned indices, strided V."""
        head_dim = 256
        scale = head_dim**-0.5
        hkv, hq = 2, 16

        # Ragged batch with an empty middle request (extend_len == 0) and tiny kv_len < 4
        # Req 0: q_len=3, kv_len=3; Req 1: q_len=0, kv_len=0; Req 2: q_len=5, kv_len=35
        total_q = 8
        qkv = torch.randn(
            (total_q, hq + 2 * hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        q = qkv[:, :hq, :]  # non-contiguous stride(0)
        k_flat = torch.randn(
            (38, hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        v_flat_buf = torch.randn(
            (38, hkv + 2, head_dim), dtype=torch.bfloat16, device=self.device
        )
        v_flat = v_flat_buf[:, :hkv, :]  # non-contiguous stride(0)

        cu_q = torch.tensor([0, 3, 3, 8], dtype=torch.int32, device=self.device)
        cu_k = torch.tensor([0, 3, 3, 38], dtype=torch.int32, device=self.device)
        kv_lens = torch.tensor([3, 0, 35], dtype=torch.int32, device=self.device)

        # Unsorted, -1-interleaved, non-4-aligned, plus all-(-1) rows (row 1 and row 5)
        topk = torch.full((total_q, 17), -1, dtype=torch.int32, device=self.device)
        topk[0, :3] = torch.tensor([2, -1, 0], dtype=torch.int32, device=self.device)
        # row 1: ALL -1 -> MUST output exact 0.0 (no NaN)
        topk[2, :2] = torch.tensor([1, 2], dtype=torch.int32, device=self.device)
        topk[3, :6] = torch.tensor(
            [34, -1, 5, 1, 19, 13], dtype=torch.int32, device=self.device
        )
        topk[4, :4] = torch.tensor([0, 3, 7, 11], dtype=torch.int32, device=self.device)
        # row 5: ALL -1 -> MUST output exact 0.0
        topk[6, :5] = torch.tensor(
            [29, 30, 31, 32, 33], dtype=torch.int32, device=self.device
        )
        topk[7, :3] = torch.tensor(
            [100, -5, 17], dtype=torch.int32, device=self.device
        )  # OOB ignored

        out_poison = torch.full_like(q, float("nan"))
        self.assertTrue(torch.isnan(out_poison).all().item())
        torch.ops.sglang.sm120_qsa_bf16_prefill_flat(
            q, k_flat, v_flat, topk, cu_q, kv_lens, cu_k, out_poison, float(scale), 35
        )
        out = sm120_qsa_bf16_prefill(
            q,
            k_flat,
            v_flat,
            topk,
            cu_q,
            kv_lens,
            scale,
            cu_seqlens_k=cu_k,
            max_kv_len=35,
        )
        ref = _reference_from_logical(
            q, k_flat, v_flat, topk, cu_q, kv_lens, scale, cu_seqlens_k=cu_k
        )
        self.assertTrue((out[1] == 0).all())
        self.assertTrue((out[5] == 0).all())
        self.assertTrue((out_poison[1] == 0).all())
        self.assertTrue((out_poison[5] == 0).all())
        _assert_bf16_attn_close(out, ref)
        _assert_bf16_attn_close(out_poison, ref)

        # Also test all-(-1) under split_k > 1 (max_kv_len=4096, topk=512 triggers split_k=4)
        kv_lens_big = torch.tensor([4096], dtype=torch.int32, device=self.device)
        cu_q1 = torch.tensor([0, 8], dtype=torch.int32, device=self.device)
        cu_k1 = torch.tensor([0, 4096], dtype=torch.int32, device=self.device)
        k_big = torch.randn(
            (4096, hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        v_big = torch.randn_like(k_big)
        all_neg = torch.full((8, 512), -1, dtype=torch.int32, device=self.device)
        out_zero_poison = torch.full_like(q, float("nan"))
        self.assertTrue(torch.isnan(out_zero_poison).all().item())
        torch.ops.sglang.sm120_qsa_bf16_prefill_flat(
            q,
            k_big,
            v_big,
            all_neg,
            cu_q1,
            kv_lens_big,
            cu_k1,
            out_zero_poison,
            float(scale),
            4096,
        )
        self.assertTrue(torch.isfinite(out_zero_poison).all())
        self.assertTrue((out_zero_poison == 0).all())

    def test_duplicate_indices_and_overflow_rescue_all_group_sizes(self):
        """Stage 4 rescue matches FP32 oracle across G in {4,8,12,16} for duplicates, hash overflow, and compaction-cap overflow."""
        head_dim = 256
        scale = head_dim**-0.5
        hkv = 2

        # 1. Duplicate indices within a row + mixed normal tiles across ALL G in {4, 8, 12, 16}
        # Exercises G=4 (8 queries/tile), G=8 (2 head passes), G=12 (3 head passes), G=16 (4 head passes).
        k = torch.randn((128, hkv, head_dim), dtype=torch.bfloat16, device=self.device)
        v = torch.randn((128, hkv, head_dim), dtype=torch.bfloat16, device=self.device)
        cu_q = torch.tensor([0, 20], dtype=torch.int32, device=self.device)
        cu_k = torch.tensor([0, 128], dtype=torch.int32, device=self.device)
        kv_lens = torch.tensor([128], dtype=torch.int32, device=self.device)
        topk = torch.full((20, 12), -1, dtype=torch.int32, device=self.device)
        # Tile 0 (rows 0..3 for G>=8, rows 0..7 for G=4): row 3 repeats token 7 three times (3x softmax weight).
        for r in range(20):
            topk[r, :8] = torch.arange(8, dtype=torch.int32, device=self.device)
        topk[3, :8] = torch.tensor(
            [7, 7, 1, 2, 7, 3, 4, 5], dtype=torch.int32, device=self.device
        )

        # 2. Compaction-cap overflow (out_cnt > tile_cap_tokens) independently of 4096-slot hash overflow:
        # pass max_kv_len=32 hint (tile_cap=32) while actual union has 64 unique tokens (< 4096 blocks).
        topk_cap = (
            torch.arange(64, dtype=torch.int32, device=self.device)
            .unsqueeze(0)
            .expand(8, 64)
            .contiguous()
        )
        cu_q_cap = torch.tensor([0, 8], dtype=torch.int32, device=self.device)

        # 3. Hash-table overflow (>4096 unique 4-token blocks per tile): 4 rows/tile x 1200 stride-4 blocks = 4800 > 4096
        kv_n = 8 * 1200 * 4
        k_ov = torch.randn(
            (kv_n, hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        v_ov = torch.randn_like(k_ov)
        base = (
            torch.arange(8 * 1200, dtype=torch.int32, device=self.device).view(8, 1200)
            * 4
        )
        cu_q_ov = torch.tensor([0, 8], dtype=torch.int32, device=self.device)
        cu_k_ov = torch.tensor([0, kv_n], dtype=torch.int32, device=self.device)
        kvl_ov = torch.tensor([kv_n], dtype=torch.int32, device=self.device)

        for group_size in (4, 8, 12, 16):
            hq = hkv * group_size
            with self.subTest(rescue_group_size=group_size):
                q = torch.randn(
                    (20, hq, head_dim), dtype=torch.bfloat16, device=self.device
                )
                out_dup = sm120_qsa_bf16_prefill(
                    q,
                    k,
                    v,
                    topk,
                    cu_q,
                    kv_lens,
                    scale,
                    cu_seqlens_k=cu_k,
                    max_kv_len=128,
                )
                ref_dup = _reference_from_logical(
                    q, k, v, topk, cu_q, kv_lens, scale, cu_seqlens_k=cu_k
                )
                _assert_bf16_attn_close(out_dup, ref_dup)

                q_cap = q[:8]
                out_cap = sm120_qsa_bf16_prefill(
                    q_cap,
                    k,
                    v,
                    topk_cap,
                    cu_q_cap,
                    kv_lens,
                    scale,
                    cu_seqlens_k=cu_k,
                    max_kv_len=32,
                )
                ref_cap = _reference_from_logical(
                    q_cap, k, v, topk_cap, cu_q_cap, kv_lens, scale, cu_seqlens_k=cu_k
                )
                _assert_bf16_attn_close(out_cap, ref_cap)

                q_ov = torch.randn(
                    (8, hq, head_dim), dtype=torch.bfloat16, device=self.device
                )
                out_ov = sm120_qsa_bf16_prefill(
                    q_ov,
                    k_ov,
                    v_ov,
                    base,
                    cu_q_ov,
                    kvl_ov,
                    scale,
                    cu_seqlens_k=cu_k_ov,
                    max_kv_len=kv_n,
                )
                ref_ov = _reference_from_logical(
                    q_ov, k_ov, v_ov, base, cu_q_ov, kvl_ov, scale, cu_seqlens_k=cu_k_ov
                )
                _assert_bf16_attn_close(out_ov, ref_ov)

    def test_multi_chunk_stage0_and_workspace_tiling(self):
        """Verify Stage 0 multi-chunk scan (num_reqs=300 > 256 with empty reqs) and workspace chunking."""
        head_dim = 256
        scale = head_dim**-0.5
        hkv, hq = 2, 16

        # 1. Stage 0 num_reqs=300 (> 256 scan chunk boundary) with empty requests around index 256
        num_reqs = 300
        ext_list = [
            0 if (i in (0, 255, 256, 299)) else ((i % 5) + 1) for i in range(num_reqs)
        ]
        kv_list = [0 if e == 0 else max(e, 12) for e in ext_list]
        cu_q_vals = [0]
        cu_k_vals = [0]
        for e, kl in zip(ext_list, kv_list):
            cu_q_vals.append(cu_q_vals[-1] + e)
            cu_k_vals.append(cu_k_vals[-1] + kl)
        total_q = cu_q_vals[-1]
        total_k = cu_k_vals[-1]

        q = torch.randn(
            (total_q, hq, head_dim), dtype=torch.bfloat16, device=self.device
        )
        k = torch.randn(
            (total_k, hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        v = torch.randn(
            (total_k, hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        cu_q = torch.tensor(cu_q_vals, dtype=torch.int32, device=self.device)
        cu_k = torch.tensor(cu_k_vals, dtype=torch.int32, device=self.device)
        kv_lens = torch.tensor(kv_list, dtype=torch.int32, device=self.device)
        topk = (
            torch.arange(12, dtype=torch.int32, device=self.device)
            .unsqueeze(0)
            .expand(total_q, 12)
            .contiguous()
        )

        out_300 = sm120_qsa_bf16_prefill(
            q, k, v, topk, cu_q, kv_lens, scale, cu_seqlens_k=cu_k, max_kv_len=12
        )
        ref_300 = _reference_from_logical(
            q, k, v, topk, cu_q, kv_lens, scale, cu_seqlens_k=cu_k
        )
        _assert_bf16_attn_close(out_300, ref_300)

        # 2. Multi-chunk workspace execution (chunk_tiles < max_tiles) for both split_k==1 and split_k>1
        q_mc = torch.randn((40, hq, head_dim), dtype=torch.bfloat16, device=self.device)
        k_mc = torch.randn(
            (512, hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        v_mc = torch.randn_like(k_mc)
        cu_q_mc = torch.tensor([0, 40], dtype=torch.int32, device=self.device)
        cu_k_mc = torch.tensor([0, 512], dtype=torch.int32, device=self.device)
        kvl_mc = torch.tensor([512], dtype=torch.int32, device=self.device)
        topk_mc = _make_qsa_block_indices(
            [40], [512], block_topk=64, seed=23, device=self.device
        )
        ref_mc = _reference_from_logical(
            q_mc, k_mc, v_mc, topk_mc, cu_q_mc, kvl_mc, scale, cu_seqlens_k=cu_k_mc
        )
        # 8000 // (5 * 512) = 3 chunk_tiles < max_tiles = 10 -> 4 chunks!
        with mock.patch.object(sm120_qsa_mod, "_MAX_WORKSPACE_BYTES", 8000):
            out_mc_sk = sm120_qsa_bf16_prefill(
                q_mc,
                k_mc,
                v_mc,
                topk_mc,
                cu_q_mc,
                kvl_mc,
                scale,
                cu_seqlens_k=cu_k_mc,
                max_kv_len=512,
            )
            _assert_bf16_attn_close(out_mc_sk, ref_mc)
            with mock.patch.object(sm120_qsa_mod, "_get_sm_count", return_value=1):
                out_mc_nosk = sm120_qsa_bf16_prefill(
                    q_mc,
                    k_mc,
                    v_mc,
                    topk_mc,
                    cu_q_mc,
                    kvl_mc,
                    scale,
                    cu_seqlens_k=cu_k_mc,
                    max_kv_len=512,
                )
                _assert_bf16_attn_close(out_mc_nosk, ref_mc)

    def test_large_int64_slot_stride(self):
        """Verify slot * stride_k0 > 2^31-1 does not overflow int32."""
        # Allocate a 2-row buffer and craft a zero-copy strided view with stride(0) = 1 << 24
        # (slot 200 * (1<<24) = 3.35e9 > INT32_MAX, while mapping back to valid storage via slot=0/1?
        # Instead allocate 256 MB BF16 tensor: 262,144 slots x 2 x 256 = 134,217,728 elems; use a
        # real large-slot pool where slot * stride_k0 > 2^31 via stride_k0 on a large allocation if VRAM permits.)
        free_bytes, _ = torch.cuda.mem_get_info()
        # 4,200,000 slots * 2 * 256 * 2 B = 4.30 GB -> slot 4,199,999 * 512 = 2,150,399,488 > INT32_MAX!
        if free_bytes < 12 * (1024**3):
            self.skipTest(
                "Requires >= 12 GB free VRAM for >INT32_MAX element-offset test"
            )
        num_slots = 4_200_000
        hkv, hq, head_dim = 2, 16, 256
        scale = head_dim**-0.5
        k_pool = torch.empty(
            (num_slots, hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        v_pool = torch.empty(
            (num_slots, hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        high_slots = torch.arange(
            num_slots - 32, num_slots, dtype=torch.int32, device=self.device
        )
        k_pool[high_slots.long()] = torch.randn(
            (32, hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        v_pool[high_slots.long()] = torch.randn(
            (32, hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        q = torch.randn((8, hq, head_dim), dtype=torch.bfloat16, device=self.device)
        req_to_token = high_slots.unsqueeze(0).contiguous()
        req_indices = torch.tensor([0], dtype=torch.int32, device=self.device)
        cu_q = torch.tensor([0, 8], dtype=torch.int32, device=self.device)
        kv_lens = torch.tensor([32], dtype=torch.int32, device=self.device)
        topk = (
            torch.arange(32, dtype=torch.int32, device=self.device)
            .unsqueeze(0)
            .expand(8, 32)
            .contiguous()
        )

        out = sm120_qsa_bf16_prefill(
            q,
            k_pool,
            v_pool,
            topk,
            cu_q,
            kv_lens,
            scale,
            req_to_token=req_to_token,
            req_indices=req_indices,
            max_kv_len=32,
        )
        ref = _reference_from_logical(
            q,
            k_pool,
            v_pool,
            topk,
            cu_q,
            kv_lens,
            scale,
            req_to_token=req_to_token,
            req_indices=req_indices,
        )
        del k_pool, v_pool
        torch.cuda.empty_cache()
        _assert_bf16_attn_close(out, ref)

    def test_torch_compile_fullgraph_dynamic_and_backend_guard(self):
        """Verify torch.compile(fullgraph=True, dynamic=True) captures custom ops & executes accurately."""
        head_dim = 256
        scale = head_dim**-0.5
        hkv, hq = 2, 16

        captured_graphs = []

        def _capture_backend(gm, example_inputs):
            captured_graphs.append(gm)
            return gm

        def _paged_fn(
            q, k_pool, v_pool, topk, cu_q, kv_lens, req_to_token, req_indices
        ):
            return sm120_qsa_bf16_prefill(
                q,
                k_pool,
                v_pool,
                topk,
                cu_q,
                kv_lens,
                scale,
                req_to_token=req_to_token,
                req_indices=req_indices,
            )

        def _flat_fn(q, k, v, topk, cu_q, kv_lens, cu_k):
            return sm120_qsa_bf16_prefill(
                q,
                k,
                v,
                topk,
                cu_q,
                kv_lens,
                scale,
                cu_seqlens_k=cu_k,
            )

        k_pool = torch.randn(
            (256, hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        v_pool = torch.randn_like(k_pool)
        req_to_token = torch.arange(
            128, dtype=torch.int32, device=self.device
        ).unsqueeze(0)
        req_indices = torch.tensor([0], dtype=torch.int32, device=self.device)
        kv_lens = torch.tensor([128], dtype=torch.int32, device=self.device)
        cu_k = torch.tensor([0, 128], dtype=torch.int32, device=self.device)

        compiled_capture = torch.compile(
            _paged_fn, fullgraph=True, dynamic=True, backend=_capture_backend
        )
        compiled_inductor = torch.compile(_paged_fn, fullgraph=True, dynamic=True)
        compiled_flat = torch.compile(
            _flat_fn, fullgraph=True, dynamic=True, backend=_capture_backend
        )

        for total_q in (16, 37):
            q = torch.randn(
                (total_q, hq, head_dim), dtype=torch.bfloat16, device=self.device
            )
            cu_q = torch.tensor([0, total_q], dtype=torch.int32, device=self.device)
            topk = _make_qsa_block_indices(
                [total_q], [128], block_topk=16, seed=total_q, device=self.device
            )
            out_cap = compiled_capture(
                q, k_pool, v_pool, topk, cu_q, kv_lens, req_to_token, req_indices
            )
            out_ind = compiled_inductor(
                q, k_pool, v_pool, topk, cu_q, kv_lens, req_to_token, req_indices
            )
            out_flat = compiled_flat(
                q, k_pool[:128], v_pool[:128], topk, cu_q, kv_lens, cu_k
            )
            ref = _reference_from_logical(
                q,
                k_pool,
                v_pool,
                topk,
                cu_q,
                kv_lens,
                scale,
                req_to_token=req_to_token,
                req_indices=req_indices,
            )
            _assert_bf16_attn_close(out_cap, ref)
            _assert_bf16_attn_close(out_ind, ref)
            _assert_bf16_attn_close(out_flat, ref)

        self.assertGreaterEqual(len(captured_graphs), 2)
        op_names = [
            str(n.target)
            for gm in captured_graphs
            for n in gm.graph.nodes
            if n.op == "call_function"
        ]
        self.assertTrue(
            any("sm120_qsa_bf16_prefill_paged" in name for name in op_names),
            f"Expected sm120_qsa_bf16_prefill_paged custom op in FX graph, got: {op_names}",
        )
        self.assertTrue(
            any("sm120_qsa_bf16_prefill_flat" in name for name in op_names),
            f"Expected sm120_qsa_bf16_prefill_flat custom op in FX graph, got: {op_names}",
        )

    def test_backend_forward_extend_end_to_end_fresh_and_prefix(self):
        """End-to-end QwenSparseAttnBackend.forward_extend parity (SM120 fast path / SM121 fallback, fresh + prefix)."""
        head_dim = 256
        scale = head_dim**-0.5
        hkv, hq = 2, 16

        # Build minimal backend wired with real GPU pool buffers
        pool_k = torch.randn(
            (512, hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        pool_v = torch.randn_like(pool_k)
        req_to_token = torch.randperm(512, dtype=torch.int32, device=self.device)[
            :256
        ].view(2, 128)
        entry = SimpleNamespace(key=lambda: pool_k, value=lambda: pool_v)
        pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                read=lambda lid: entry,
                layer=lambda lid: SimpleNamespace(store=lambda *args, **kwargs: None),
            ),
            is_quantized_kv_cache=False,
            use_hnd=False,
            kv_cache_layout="nhd",
            dtype=torch.bfloat16,
            store_dtype=torch.bfloat16,
        )
        backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
        backend.qsa_profile = None
        backend.forward_metadata = None
        backend._fused_kv_pool_eligible = False
        backend._kv_shard_pool = None
        backend.token_to_kv_pool = pool
        backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
        backend._is_speculative_paged_mode = lambda mode: False

        layer = SimpleNamespace(
            layer_id=0, tp_q_head_num=hq, head_dim=head_dim, scaling=scale
        )
        extend_lens = [24, 12]
        total_q = sum(extend_lens)
        q = torch.randn(
            (total_q, hq, head_dim), dtype=torch.bfloat16, device=self.device
        )
        k = torch.randn(
            (total_q, hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        v = torch.randn(
            (total_q, hkv, head_dim), dtype=torch.bfloat16, device=self.device
        )
        for mode_name, seq_lens, save_kv in [
            ("fresh", extend_lens, False),
            ("prefix", [100, 80], True),
        ]:
            with self.subTest(mode=mode_name):
                topk = _make_qsa_block_indices(
                    extend_lens, seq_lens, block_topk=16, seed=99, device=self.device
                )
                fb = SimpleNamespace(
                    forward_mode=SimpleNamespace(),
                    extend_seq_lens_cpu=extend_lens,
                    seq_lens_cpu=seq_lens,
                    extend_seq_lens=torch.tensor(
                        extend_lens, dtype=torch.int32, device=self.device
                    ),
                    seq_lens=torch.tensor(
                        seq_lens, dtype=torch.int32, device=self.device
                    ),
                    req_pool_indices=torch.tensor(
                        [0, 1], dtype=torch.int32, device=self.device
                    ),
                    out_cache_loc=torch.arange(
                        total_q, dtype=torch.int32, device=self.device
                    ),
                )

                with (
                    qsa_backend_mod.envs.SGLANG_ENABLE_SM120_QSA_BF16_PREFILL.override(
                        False
                    ),
                    mock.patch.object(
                        qsa_backend_mod,
                        "sm120_qsa_bf16_prefill",
                        wraps=qsa_backend_mod.sm120_qsa_bf16_prefill,
                    ) as spy_off,
                ):
                    out_triton = backend.forward_extend(
                        q, k, v, layer, fb, save_kv_cache=save_kv, topk_indices=topk
                    )
                self.assertEqual(spy_off.call_count, 0)

                if is_sm120():
                    # Forbid silent fallback to any Triton path during SM120 E2E check.
                    def _forbid_fallback(*args, **kwargs):
                        raise AssertionError(
                            f"Unexpected Triton fallback during SM120 E2E ({mode_name})"
                        )

                    with (
                        qsa_backend_mod.envs.SGLANG_ENABLE_SM120_QSA_BF16_PREFILL.override(
                            True
                        ),
                        mock.patch.object(
                            qsa_backend_mod,
                            "sm120_qsa_bf16_prefill",
                            wraps=qsa_backend_mod.sm120_qsa_bf16_prefill,
                        ) as spy_on,
                        mock.patch.object(
                            qsa_backend_mod,
                            "sparse_gqa_fwd_interface_triton",
                            side_effect=_forbid_fallback,
                        ),
                        mock.patch.object(
                            qsa_backend_mod,
                            "sparse_gqa_paged_prefill_triton",
                            side_effect=_forbid_fallback,
                        ),
                        mock.patch.object(
                            qsa_backend_mod,
                            "pack_qsa_prefill_kv",
                            side_effect=_forbid_fallback,
                        ),
                        mock.patch.object(
                            qsa_backend_mod,
                            "sparse_gqa_fwd_interface_triton_ck",
                            side_effect=_forbid_fallback,
                        ),
                    ):
                        out_sm120 = backend.forward_extend(
                            q, k, v, layer, fb, save_kv_cache=save_kv, topk_indices=topk
                        )
                    self.assertEqual(spy_on.call_count, 1)
                    _assert_bf16_attn_close(out_sm120, out_triton)
                else:
                    # Auto-dispatch is gated to exact sm_120 ((12, 0)); sm_121 falls back.
                    with (
                        qsa_backend_mod.envs.SGLANG_ENABLE_SM120_QSA_BF16_PREFILL.override(
                            True
                        ),
                        mock.patch.object(
                            qsa_backend_mod,
                            "sm120_qsa_bf16_prefill",
                            wraps=qsa_backend_mod.sm120_qsa_bf16_prefill,
                        ) as spy_on,
                    ):
                        out_sm120 = backend.forward_extend(
                            q, k, v, layer, fb, save_kv_cache=save_kv, topk_indices=topk
                        )
                    self.assertEqual(spy_on.call_count, 0)
                    self.assertTrue(torch.equal(out_sm120, out_triton))


if __name__ == "__main__":
    unittest.main()
