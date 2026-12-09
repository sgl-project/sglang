"""Regression test for the QSA strided sparse-decode scratch zero-fill.

Poison the packed scratch with NaN, gather with the strided layout used by
`_forward_trtllm_sparse`, and require that (a) valid rows are copied exactly and
(b) every slot in [valid_count, stride) is zero, so the paged decode kernel can never
multiply masked probabilities into stale NaN/Inf bytes. Also checks the compact
(FA2 fallback) layout is unchanged. Intended for test/registered/kernels/ops/qsa/.
"""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=5, stage="base-a-jit-kernel-unit", runner_config="amd")

from sglang.srt.layers.attention.qsa.sparse_attn import (
    qwen_sparse_fa2_cu_seqlens_triton,
    qwen_sparse_kv_extraction_compact_triton,
)


# FP8 packed scratch is used only with an FP8 KV pool.
@pytest.mark.parametrize(
    "dtype,packed_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.bfloat16),
        (torch.float8_e4m3fn, torch.float8_e4m3fn),
    ],
)
def test_strided_gather_zero_fills_tail(dtype, packed_dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(0)
    device = torch.device("cuda")
    batch, topk, page, heads, dim = 3, 2051, 64, 2, 256
    pages_per_row = (topk + page - 1) // page
    stride = pages_per_row * page
    pool_rows = 8192
    k_pool = torch.randn(pool_rows, heads, dim, device=device, dtype=torch.bfloat16).to(
        dtype
    )
    v_pool = torch.randn(pool_rows, heads, dim, device=device, dtype=torch.bfloat16).to(
        dtype
    )
    seq_lens = torch.tensor([733, 109, 2500], device=device, dtype=torch.int32)
    req_to_token = (
        torch.randperm(pool_rows, device=device)[: batch * 2600]
        .reshape(batch, 2600)
        .to(torch.int32)
    )
    req_indices = torch.arange(batch, device=device, dtype=torch.int32)
    # top-k rows: the first min(seq_len, topk) logical positions, then -1 padding
    indices = torch.full((batch, topk), -1, device=device, dtype=torch.int32)
    for b in range(batch):
        n = min(int(seq_lens[b]), topk)
        indices[b, :n] = torch.arange(n, device=device, dtype=torch.int32)
    cu_strided = torch.arange(batch + 1, device=device, dtype=torch.int32) * stride
    packed_k = torch.full(
        (batch * stride, heads, dim), float("nan"), device=device, dtype=packed_dtype
    )
    packed_v = packed_k.clone()

    qwen_sparse_kv_extraction_compact_triton(
        k_pool,
        v_pool,
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        cu_strided,
        packed_k,
        packed_v,
        batch,
        topk,
        zero_fill_cols=stride,
    )
    pk, pv = (
        packed_k.float().view(batch, stride, heads, dim),
        packed_v.float().view(batch, stride, heads, dim),
    )
    assert torch.isfinite(pk).all() and torch.isfinite(pv).all()
    for b in range(batch):
        n = min(int(seq_lens[b]), topk)
        slots = req_to_token[b, :n].long()
        torch.testing.assert_close(pk[b, :n], k_pool[slots].to(packed_dtype).float())
        torch.testing.assert_close(pv[b, :n], v_pool[slots].to(packed_dtype).float())
        assert (pk[b, n:] == 0).all() and (pv[b, n:] == 0).all()


@pytest.mark.parametrize("k_stride,v_stride", [(1, 1), (3, 5)])
def test_compact_gather_unchanged(k_stride, v_stride):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(0)
    device = torch.device("cuda")
    batch, topk, heads, dim = 2, 2051, 2, 256
    k_pool = torch.randn(
        4096 * k_stride, heads, dim, device=device, dtype=torch.bfloat16
    )[::k_stride]
    v_pool = torch.randn(
        4096 * v_stride, heads, dim, device=device, dtype=torch.bfloat16
    )[::v_stride]
    seq_lens = torch.tensor([300, 50], device=device, dtype=torch.int32)
    req_to_token = torch.arange(batch * 512, device=device, dtype=torch.int32).reshape(
        batch, 512
    )
    req_indices = torch.arange(batch, device=device, dtype=torch.int32)
    indices = torch.full((batch, topk), -1, device=device, dtype=torch.int32)
    for b in range(batch):
        indices[b, : int(seq_lens[b])] = torch.arange(
            int(seq_lens[b]), device=device, dtype=torch.int32
        )
    counts = torch.empty(batch, device=device, dtype=torch.int32)
    cu_k = torch.empty(batch + 1, device=device, dtype=torch.int32)
    qwen_sparse_fa2_cu_seqlens_triton(seq_lens, indices, counts, cu_k, batch, topk)
    assert cu_k.tolist() == [0, 300, 350]
    packed_k = torch.full(
        (batch * topk, heads, dim), float("nan"), device=device, dtype=torch.bfloat16
    )
    packed_v = packed_k.clone()
    qwen_sparse_kv_extraction_compact_triton(
        k_pool,
        v_pool,
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        cu_k,
        packed_k,
        packed_v,
        batch,
        topk,
    )
    torch.testing.assert_close(packed_k[:300], k_pool[req_to_token[0, :300].long()])
    torch.testing.assert_close(packed_k[300:350], k_pool[req_to_token[1, :50].long()])
    torch.testing.assert_close(packed_v[:300], v_pool[req_to_token[0, :300].long()])
    torch.testing.assert_close(packed_v[300:350], v_pool[req_to_token[1, :50].long()])
    # compact layout leaves the region past the packed rows untouched (still NaN)
    assert torch.isnan(packed_k[350:]).all()


def test_strided_gather_addresses_pool_beyond_int32_elements():
    """Slots past 2^31 / (heads * dim) must be addressed with 64-bit offsets.

    An FP8 KV pool on one GB300 holds ~7.6M tokens for Qwen3.8-Flash-Next (2 kv heads x 256),
    so slot indices above 4,194,304 occur in production; int32 element offsets wrap there.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_properties(0).total_memory < 6 * 1024**3:
        pytest.skip("needs ~2.5 GB of device memory")
    torch.manual_seed(0)
    device = torch.device("cuda")
    heads, dim = 2, 256
    threshold = (1 << 31) // (heads * dim)  # 4,194,304
    pool_rows = threshold + 4096
    k_pool = torch.zeros(
        pool_rows, heads, dim, device=device, dtype=torch.float8_e4m3fn
    )
    v_pool = torch.zeros(
        pool_rows, heads, dim, device=device, dtype=torch.float8_e4m3fn
    )
    hi = torch.arange(threshold + 64, threshold + 64 + 300, device=device)
    k_pool[hi] = torch.randn(300, heads, dim, device=device, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    v_pool[hi] = torch.randn(300, heads, dim, device=device, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    batch, topk, page = 1, 2051, 64
    stride = ((topk + page - 1) // page) * page
    seq_lens = torch.tensor([300], device=device, dtype=torch.int32)
    req_to_token = torch.zeros(batch, 512, device=device, dtype=torch.int32)
    req_to_token[0, :300] = hi.to(torch.int32)
    indices = torch.full((batch, topk), -1, device=device, dtype=torch.int32)
    indices[0, :300] = torch.arange(300, device=device, dtype=torch.int32)
    cu_strided = torch.arange(batch + 1, device=device, dtype=torch.int32) * stride
    packed_k = torch.full(
        (batch * stride, heads, dim), float("nan"), device=device, dtype=torch.bfloat16
    )
    packed_v = packed_k.clone()
    qwen_sparse_kv_extraction_compact_triton(
        k_pool,
        v_pool,
        req_to_token,
        torch.zeros(1, device=device, dtype=torch.int32),
        indices,
        seq_lens,
        cu_strided,
        packed_k,
        packed_v,
        batch,
        topk,
        zero_fill_cols=stride,
    )
    torch.testing.assert_close(packed_k[:300], k_pool[hi].to(torch.bfloat16))
    torch.testing.assert_close(packed_v[:300], v_pool[hi].to(torch.bfloat16))
    assert (packed_k[300:] == 0).all() and (packed_v[300:] == 0).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
