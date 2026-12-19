"""Tests for DSV4 fused Triton sparse MLA decode kernels."""

from __future__ import annotations

import math
import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.triton_sparse_decode.triton_mla_kernels_decode_fused import (
    BUFFER_OPS_DISABLE_THRESHOLD,
    DSV4_D_QK,
    DSV4_D_V,
    _should_disable_amd_buffer_ops,
    fused_gather_attn_decode_dsv4,
    fused_gather_attn_decode_dsv4_dual_scope,
    fused_gather_attn_decode_dsv4_dual_scope_low_overhead,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=300, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_BYTES_PER_TOKEN_DATA = 576
_BYTES_PER_TOKEN_SCALE = 8
_BYTES_PER_TOKEN = _BYTES_PER_TOKEN_DATA + _BYTES_PER_TOKEN_SCALE
_D_NOPE = 448
_TILE_SIZE = 64


def _make_dsv4_kv_cache(
    num_blocks: int, block_size: int, *, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a quantized DSV4 KV cache and its dequantized FP64 reference."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    total_tokens = num_blocks * block_size
    if total_tokens == 0:
        kv = torch.empty(
            (0, block_size * _BYTES_PER_TOKEN), dtype=torch.uint8, device="cuda"
        )
        ref = torch.empty((0, DSV4_D_QK), dtype=torch.float64, device="cuda")
        return kv, ref

    # Sample finite FP8 values for nope [total_tokens, 448] and BF16 for rope [total_tokens, 64]
    nope_f32 = torch.randn((total_tokens, _D_NOPE), generator=gen, device="cuda") * 0.5
    nope_fp8 = nope_f32.to(torch.float8_e4m3fn)
    nope_u8 = nope_fp8.view(torch.uint8)

    rope_bf16 = (
        torch.randn((total_tokens, DSV4_D_QK - _D_NOPE), generator=gen, device="cuda")
        * 0.5
    ).to(torch.bfloat16)
    rope_u8 = rope_bf16.view(torch.uint8)  # [total_tokens, 128]

    # E8M0 scale exponents near 127 (scale in [0.5, 2.0])
    scale_u8 = torch.randint(
        126, 129, (total_tokens, 7), generator=gen, device="cuda", dtype=torch.uint8
    )

    kv = torch.zeros(
        (num_blocks, block_size * _BYTES_PER_TOKEN), dtype=torch.uint8, device="cuda"
    )
    data_bytes = torch.cat([nope_u8, rope_u8], dim=-1).view(
        num_blocks, block_size * _BYTES_PER_TOKEN_DATA
    )
    kv[:, : block_size * _BYTES_PER_TOKEN_DATA] = data_bytes
    scale_padded = torch.zeros(
        (total_tokens, _BYTES_PER_TOKEN_SCALE), dtype=torch.uint8, device="cuda"
    )
    scale_padded[:, :7] = scale_u8
    kv[:, block_size * _BYTES_PER_TOKEN_DATA :] = scale_padded.view(
        num_blocks, block_size * _BYTES_PER_TOKEN_SCALE
    )

    # Exact FP64 dequantized KV matching the kernel's dequant math
    scales_f64 = torch.exp2(scale_u8.to(torch.float64) - 127.0)  # [total_tokens, 7]
    nope_deq = (
        nope_fp8.to(torch.float64).view(total_tokens, 7, _TILE_SIZE)
        * scales_f64[:, :, None]
    ).reshape(total_tokens, _D_NOPE)
    kv_ref = torch.cat([nope_deq, rope_bf16.to(torch.float64)], dim=-1)
    return kv, kv_ref


def _reference_sparse_attn_fp64(
    q: torch.Tensor,
    scopes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]],
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    s_q: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP64 reference for single-scope or dual-scope sparse MLA decode."""
    total_tokens, h_q, _ = q.shape
    q64 = q.to(torch.bfloat16).to(torch.float64)
    out = torch.zeros(
        (total_tokens, h_q, DSV4_D_V), dtype=torch.float64, device=q.device
    )
    lse = torch.full(
        (total_tokens, h_q), float("+inf"), dtype=torch.float64, device=q.device
    )

    for t in range(total_tokens):
        b = t // s_q
        kv_list = []
        for kv_ref, indices, topk_len in scopes:
            row_idx = indices[t].to(torch.int64)
            limit = int(topk_len[b].item()) if topk_len is not None else row_idx.numel()
            pos = torch.arange(row_idx.numel(), device=q.device)
            valid = (row_idx >= 0) & (row_idx < kv_ref.shape[0]) & (pos < limit)
            if valid.any():
                kv_list.append(kv_ref[row_idx[valid]])
        if not kv_list:
            continue
        kv_tok = torch.cat(kv_list, dim=0)  # [K_valid, 512]
        scores = (q64[t] @ kv_tok.T) * sm_scale  # [h_q, K_valid]
        m = scores.max(dim=-1).values
        exp_s = torch.exp(scores - m[:, None])
        denom = exp_s.sum(dim=-1)
        lse_t = m + torch.log(denom)
        lse[t] = lse_t
        if attn_sink is not None:
            sink = attn_sink.to(torch.float64)
            denom = denom + torch.exp(sink - m)
        out[t] = (exp_s @ kv_tok) / denom[:, None]
    return out, lse


@pytest.mark.parametrize(
    "topk,use_topk_length,use_attn_sink",
    [
        (64, False, False),
        (64, True, True),
        (8192, False, True),
        (8192, True, False),
    ],
)
def test_single_scope_accuracy_and_topk_length_none(
    topk, use_topk_length, use_attn_sink
):
    """Covers both non-splitk (topk=64) and split-K (topk=8192) with topk_length=None."""
    torch.manual_seed(0)
    total_tokens, h_q, block_size, num_blocks = 2, 16, 16, 8
    sm_scale = 1.0 / math.sqrt(DSV4_D_QK)
    q = torch.randn((total_tokens, h_q, DSV4_D_QK), dtype=torch.bfloat16, device="cuda")
    kv, kv_ref = _make_dsv4_kv_cache(num_blocks, block_size, seed=1)
    indices = torch.randint(
        0,
        num_blocks * block_size,
        (total_tokens, topk),
        dtype=torch.int32,
        device="cuda",
    )
    indices[0, -8:] = -1
    topk_length = (
        torch.tensor([topk - 16, topk], dtype=torch.int32, device="cuda")
        if use_topk_length
        else None
    )
    attn_sink = (
        torch.randn((h_q,), dtype=torch.float32, device="cuda") * 0.5
        if use_attn_sink
        else None
    )

    out, lse = fused_gather_attn_decode_dsv4(
        q,
        kv,
        indices,
        block_size,
        sm_scale,
        topk_length=topk_length,
        attn_sink=attn_sink,
    )
    ref_out, ref_lse = _reference_sparse_attn_fp64(
        q, [(kv_ref, indices, topk_length)], sm_scale, attn_sink=attn_sink
    )
    torch.testing.assert_close(out.double(), ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse.double(), ref_lse, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "use_low_overhead,use_topk_length,use_attn_sink,total_tokens,h_q,topk_main,topk_extra",
    [
        # Dual-scope non-splitk (with and without topk_length / attn_sink)
        (False, False, False, 2, 16, 64, 32),
        (False, True, True, 2, 16, 64, 32),
        # Dual-scope split-K low-overhead: split_k=8 (bs<=4, total_topk>=1024)
        (True, False, True, 2, 16, 1024, 64),
        (True, True, False, 2, 16, 1024, 64),
        # Dual-scope split-K low-overhead: split_k=2 (bs=16, h_q=128, total_topk=320)
        (True, False, False, 16, 128, 256, 64),
        # Dual-scope split-K low-overhead: split_k=4 (bs=16, h_q=128, total_topk=576)
        (True, True, True, 16, 128, 512, 64),
    ],
)
def test_dual_scope_accuracy_and_topk_length_none(
    use_low_overhead,
    use_topk_length,
    use_attn_sink,
    total_tokens,
    h_q,
    topk_main,
    topk_extra,
):
    """Covers dual-scope non-splitk and low-overhead split-K (split_k=2/4/8)."""
    torch.manual_seed(11)
    block_size_main, block_size_extra = 16, 16
    sm_scale = 1.0 / math.sqrt(DSV4_D_QK)
    q = torch.randn((total_tokens, h_q, DSV4_D_QK), dtype=torch.bfloat16, device="cuda")
    kv_main, ref_main = _make_dsv4_kv_cache(8, block_size_main, seed=2)
    kv_extra, ref_extra = _make_dsv4_kv_cache(4, block_size_extra, seed=3)
    idx_main = torch.randint(
        0,
        8 * block_size_main,
        (total_tokens, topk_main),
        dtype=torch.int32,
        device="cuda",
    )
    idx_extra = torch.randint(
        0,
        4 * block_size_extra,
        (total_tokens, topk_extra),
        dtype=torch.int32,
        device="cuda",
    )
    idx_main[0, -4:] = -1
    idx_extra[0, -4:] = -1

    tl_main = (
        torch.full((total_tokens,), topk_main - 8, dtype=torch.int32, device="cuda")
        if use_topk_length
        else None
    )
    tl_extra = (
        torch.full((total_tokens,), topk_extra - 4, dtype=torch.int32, device="cuda")
        if use_topk_length
        else None
    )
    attn_sink = (
        torch.randn((h_q,), dtype=torch.float32, device="cuda") * 0.5
        if use_attn_sink
        else None
    )

    fn = (
        fused_gather_attn_decode_dsv4_dual_scope_low_overhead
        if use_low_overhead
        else fused_gather_attn_decode_dsv4_dual_scope
    )
    out, lse = fn(
        q,
        kv_main,
        idx_main,
        block_size_main,
        kv_extra,
        idx_extra,
        block_size_extra,
        sm_scale,
        topk_length_main=tl_main,
        topk_length_extra=tl_extra,
        attn_sink=attn_sink,
    )
    ref_out, ref_lse = _reference_sparse_attn_fp64(
        q,
        [(ref_main, idx_main, tl_main), (ref_extra, idx_extra, tl_extra)],
        sm_scale,
        attn_sink=attn_sink,
    )
    torch.testing.assert_close(out.double(), ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse.double(), ref_lse, atol=2e-2, rtol=2e-2)


def test_negative_sentinels_and_oob_indices_masked_safely():
    """Negative indices (< -1), OOB indices (>= num_blocks * block_size), and empty cache must be masked."""
    torch.manual_seed(21)
    total_tokens, h_q, block_size, num_blocks = 2, 16, 16, 4
    total_kv = num_blocks * block_size
    sm_scale = 1.0 / math.sqrt(DSV4_D_QK)
    q = torch.randn((total_tokens, h_q, DSV4_D_QK), dtype=torch.bfloat16, device="cuda")
    kv, kv_ref = _make_dsv4_kv_cache(num_blocks, block_size, seed=4)

    base = torch.randint(
        0, total_kv, (total_tokens, 64), dtype=torch.int32, device="cuda"
    )
    idx_m1 = base.clone()
    idx_m1[:, 32:] = -1

    idx_mixed_bad = base.clone()
    idx_mixed_bad[:, 32:40] = -2
    idx_mixed_bad[:, 40:48] = -99999
    idx_mixed_bad[:, 48:56] = total_kv  # exact boundary OOB
    idx_mixed_bad[:, 56:64] = total_kv + 50000  # far OOB

    o1, l1 = fused_gather_attn_decode_dsv4(q, kv, idx_m1, block_size, sm_scale)
    o2, l2 = fused_gather_attn_decode_dsv4(q, kv, idx_mixed_bad, block_size, sm_scale)
    assert torch.equal(o1, o2)
    assert torch.equal(l1, l2)

    # Dual-scope non-splitk and split-K with bad indices in both scopes
    o_d1, l_d1 = fused_gather_attn_decode_dsv4_dual_scope(
        q, kv, idx_m1, block_size, kv, idx_m1, block_size, sm_scale
    )
    o_d2, l_d2 = fused_gather_attn_decode_dsv4_dual_scope(
        q, kv, idx_mixed_bad, block_size, kv, idx_mixed_bad, block_size, sm_scale
    )
    assert torch.equal(o_d1, o_d2)
    assert torch.equal(l_d1, l_d2)

    idx_split_m1 = idx_m1.repeat(
        1, 16
    ).contiguous()  # topk=1024 -> split-K in dual-scope
    idx_split_bad = idx_mixed_bad.repeat(1, 16).contiguous()
    o_ds1, l_ds1 = fused_gather_attn_decode_dsv4_dual_scope_low_overhead(
        q, kv, idx_split_m1, block_size, kv, idx_m1, block_size, sm_scale
    )
    o_ds2, l_ds2 = fused_gather_attn_decode_dsv4_dual_scope_low_overhead(
        q, kv, idx_split_bad, block_size, kv, idx_mixed_bad, block_size, sm_scale
    )
    assert torch.equal(o_ds1, o_ds2)
    assert torch.equal(l_ds1, l_ds2)

    # All-invalid / zero-block KV cache must produce zero output and +inf LSE without OOB reads
    kv_empty, _ = _make_dsv4_kv_cache(0, block_size)
    o_empty, l_empty = fused_gather_attn_decode_dsv4(
        q, kv_empty, base, block_size, sm_scale
    )
    assert torch.all(o_empty == 0)
    assert torch.all(torch.isposinf(l_empty))

    # Asymmetric dual-scope with empty extra cache (num_blocks_extra == 0) must match main-only
    o_asym, l_asym = fused_gather_attn_decode_dsv4_dual_scope(
        q, kv, idx_m1, block_size, kv_empty, base, block_size, sm_scale
    )
    assert torch.equal(o_asym, o1)
    assert torch.equal(l_asym, l1)


def test_empty_batch_and_zero_topk():
    """Empty batches (idle DP ranks, total_tokens=0) and topk=0 must not crash."""
    kv, _ = _make_dsv4_kv_cache(2, 16, seed=5)
    q0 = torch.empty((0, 16, DSV4_D_QK), dtype=torch.bfloat16, device="cuda")
    idx0 = torch.empty((0, 32), dtype=torch.int32, device="cuda")
    idx0_big = torch.empty((0, 8192), dtype=torch.int32, device="cuda")

    for out, lse in [
        fused_gather_attn_decode_dsv4(q0, kv, idx0, 16, 0.1),
        fused_gather_attn_decode_dsv4(q0, kv, idx0_big, 16, 0.1),
        fused_gather_attn_decode_dsv4_dual_scope(q0, kv, idx0, 16, kv, idx0, 16, 0.1),
        fused_gather_attn_decode_dsv4_dual_scope_low_overhead(
            q0, kv, idx0_big, 16, kv, idx0, 16, 0.1
        ),
    ]:
        assert out.shape == (0, 16, DSV4_D_V) and out.dtype == torch.bfloat16
        assert lse.shape == (0, 16) and lse.dtype == torch.float32

    q2 = torch.randn((2, 16, DSV4_D_QK), dtype=torch.bfloat16, device="cuda")
    idx_k0 = torch.empty((2, 0), dtype=torch.int32, device="cuda")
    for out, lse in [
        fused_gather_attn_decode_dsv4(q2, kv, idx_k0, 16, 0.1),
        fused_gather_attn_decode_dsv4_dual_scope(
            q2, kv, idx_k0, 16, kv, idx_k0, 16, 0.1
        ),
        fused_gather_attn_decode_dsv4_dual_scope_low_overhead(
            q2, kv, idx_k0, 16, kv, idx_k0, 16, 0.1
        ),
    ]:
        assert out.shape == (2, 16, DSV4_D_V) and torch.all(out == 0)
        assert lse.shape == (2, 16) and torch.all(torch.isposinf(lse))


def test_total_tokens_ge_65536_grid_axis_regression():
    """total_tokens >= 65536 must not fail with CUDA invalid argument on gridDim.y."""
    torch.manual_seed(31)
    total_tokens, h_q, block_size, num_blocks = 65536, 16, 16, 2
    sm_scale = 1.0 / math.sqrt(DSV4_D_QK)
    q = torch.randn((total_tokens, h_q, DSV4_D_QK), dtype=torch.bfloat16, device="cuda")
    kv, kv_ref = _make_dsv4_kv_cache(num_blocks, block_size, seed=6)
    indices = torch.randint(
        0, num_blocks * block_size, (total_tokens, 16), dtype=torch.int32, device="cuda"
    )

    out, lse = fused_gather_attn_decode_dsv4(q, kv, indices, block_size, sm_scale)
    out_dual, lse_dual = fused_gather_attn_decode_dsv4_dual_scope(
        q, kv, indices, block_size, kv, indices, block_size, sm_scale
    )
    torch.cuda.synchronize()

    # Spot-check boundary rows 0 and 65535 against FP64 reference.
    check_rows = [0, 65535]
    ref_out, ref_lse = _reference_sparse_attn_fp64(
        q[check_rows], [(kv_ref, indices[check_rows], None)], sm_scale
    )
    torch.testing.assert_close(out[check_rows].double(), ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse[check_rows].double(), ref_lse, atol=2e-2, rtol=2e-2)

    ref_out_d, ref_lse_d = _reference_sparse_attn_fp64(
        q[check_rows],
        [(kv_ref, indices[check_rows], None), (kv_ref, indices[check_rows], None)],
        sm_scale,
    )
    torch.testing.assert_close(
        out_dual[check_rows].double(), ref_out_d, atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        lse_dual[check_rows].double(), ref_lse_d, atol=2e-2, rtol=2e-2
    )


def test_large_kv_cache_gt_2gb_nvidia_cuda_guard():
    """On NVIDIA CUDA, KV caches > 2 GiB must not crash trying to access triton.knobs.amd."""
    if torch.version.hip is None:
        assert not _should_disable_amd_buffer_ops(BUFFER_OPS_DISABLE_THRESHOLD + 1)

    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 4 * 1024**3:
        pytest.skip("Insufficient free GPU memory for >2 GiB KV cache allocation")

    q = torch.randn((2, 16, DSV4_D_QK), dtype=torch.bfloat16, device="cuda")
    block_size = 256
    # 15000 * 256 * 584 = 2.24 GB > 2 GiB BUFFER_OPS_DISABLE_THRESHOLD
    kv_big = torch.zeros(
        (15000, block_size * _BYTES_PER_TOKEN), dtype=torch.uint8, device="cuda"
    )
    kv_big[:, block_size * _BYTES_PER_TOKEN_DATA :] = 127
    indices = torch.randint(
        0, 15000 * block_size, (2, 32), dtype=torch.int32, device="cuda"
    )
    out, lse = fused_gather_attn_decode_dsv4(q, kv_big, indices, block_size, 0.1)
    assert out.shape == (2, 16, DSV4_D_V)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
