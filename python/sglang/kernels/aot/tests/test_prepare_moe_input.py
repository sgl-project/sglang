# SPDX-License-Identifier: Apache-2.0

import sys

import pytest
import torch

_is_hip = torch.version.hip is not None


@pytest.mark.skipif(_is_hip, reason="CUDA-only prepare_moe_input kernels")
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float8_e4m3fn,
        torch.uint8,
    ],
)
@pytest.mark.parametrize(
    "m_src,m_dst,k,pad_k,offset_k",
    [(4, 6, 64, 96, 0), (5, 7, 71, 101, 3), (3, 0, 64, 80, 0)],
)
def test_shuffle_rows_strided_views(
    dtype: torch.dtype, m_src: int, m_dst: int, k: int, pad_k: int, offset_k: int
):
    from sgl_kernel import shuffle_rows

    torch.manual_seed(0)
    if dtype == torch.uint8:
        x_contig = torch.randint(0, 200, (m_src, k), device="cuda", dtype=torch.uint8)
        canary_val = 251
        in_base = torch.full(
            (m_src + 2, pad_k), canary_val, device="cuda", dtype=dtype
        )
        out_base = torch.full(
            (m_dst + 2, pad_k), canary_val, device="cuda", dtype=dtype
        )
    elif dtype == torch.float8_e4m3fn:
        x_contig = torch.randint(
            0, 120, (m_src, k), device="cuda", dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        canary_val = 64.0
        in_base = torch.full(
            (m_src + 2, pad_k), canary_val, device="cuda", dtype=dtype
        )
        out_base = torch.full(
            (m_dst + 2, pad_k), canary_val, device="cuda", dtype=dtype
        )
    else:
        x_contig = torch.randn((m_src, k), device="cuda", dtype=dtype)
        canary_val = 99.0
        in_base = torch.full(
            (m_src + 2, pad_k), canary_val, device="cuda", dtype=dtype
        )
        out_base = torch.full(
            (m_dst + 2, pad_k), canary_val, device="cuda", dtype=dtype
        )

    in_slice = in_base[1 : 1 + m_src, offset_k : offset_k + k]
    in_slice.copy_(x_contig)
    out_slice = out_base[1 : 1 + m_dst, offset_k : offset_k + k]

    idx_base = torch.randint(
        0, m_src, (m_dst * 2 + 1,), device="cuda", dtype=torch.int32
    )
    idx_strided = idx_base[: m_dst * 2 : 2]
    idx_contig = idx_strided.contiguous()

    expected = x_contig[idx_contig.long()]

    # High-level wrapper with strided input and strided map
    actual_ret = shuffle_rows(in_slice, idx_strided, (m_dst, k))
    assert torch.equal(actual_ret.view(torch.uint8), expected.view(torch.uint8))

    # Low-level op with both strided input and strided output view
    torch.ops.sgl_kernel.shuffle_rows.default(in_slice, idx_strided, out_slice)
    torch.cuda.synchronize()

    assert torch.equal(out_slice.view(torch.uint8), expected.view(torch.uint8))
    assert torch.all(out_base[:1].float() == float(canary_val))
    assert torch.all(out_base[1 + m_dst :].float() == float(canary_val))
    if offset_k > 0:
        assert torch.all(out_base[:, :offset_k].float() == float(canary_val))
    assert torch.all(out_base[:, offset_k + k :].float() == float(canary_val))


@pytest.mark.skipif(_is_hip, reason="CUDA-only prepare_moe_input kernels")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "m,topk,k,pad_k,offset_k",
    [
        (4, 2, 64, 96, 0),
        (5, 3, 70, 103, 3),
        (3, 2, 6, 32, 1),
        (0, 2, 64, 96, 0),
    ],
)
@pytest.mark.parametrize(
    "factors_layout", ["none", "contig_2d", "strided_2d", "strided_1d"]
)
def test_apply_shuffle_mul_sum_strided_views(
    dtype: torch.dtype,
    m: int,
    topk: int,
    k: int,
    pad_k: int,
    offset_k: int,
    factors_layout: str,
):
    from sgl_kernel import apply_shuffle_mul_sum

    torch.manual_seed(0)
    canary = 99.0
    x_contig = torch.randn((m * topk, k), device="cuda", dtype=dtype)
    in_base = torch.full((m * topk + 2, pad_k), canary, device="cuda", dtype=dtype)
    out_base = torch.full((m + 2, pad_k), canary, device="cuda", dtype=dtype)

    in_slice = in_base[1 : 1 + m * topk, offset_k : offset_k + k]
    in_slice.copy_(x_contig)
    out_slice = out_base[1 : 1 + m, offset_k : offset_k + k]

    perm_contig = torch.randperm(m * topk, device="cuda", dtype=torch.int32)
    perm_base = torch.zeros((m * topk * 2 + 1,), device="cuda", dtype=torch.int32)
    perm_strided = perm_base[: m * topk * 2 : 2]
    perm_strided.copy_(perm_contig)

    if factors_layout == "none":
        factors_contig = None
        factors_arg = None
    else:
        factors_contig = torch.randn((m, topk), device="cuda", dtype=dtype)
        if factors_layout == "contig_2d":
            factors_arg = factors_contig
        elif factors_layout == "strided_2d":
            f_base = torch.full((m + 2, topk + 3), canary, device="cuda", dtype=dtype)
            factors_arg = f_base[1 : 1 + m, 1 : 1 + topk]
            factors_arg.copy_(factors_contig)
        elif factors_layout == "strided_1d":
            f_base = torch.full((m * topk * 2 + 1,), canary, device="cuda", dtype=dtype)
            factors_arg = f_base[: m * topk * 2 : 2]
            factors_arg.copy_(factors_contig.reshape(-1))
        else:
            raise ValueError(f"Unknown factors_layout: {factors_layout}")

    expected = torch.empty((m, k), device="cuda", dtype=dtype)
    apply_shuffle_mul_sum(x_contig, expected, perm_contig, factors_contig)
    apply_shuffle_mul_sum(in_slice, out_slice, perm_strided, factors_arg)
    torch.cuda.synchronize()

    assert torch.equal(out_slice.view(torch.uint8), expected.view(torch.uint8))
    if m > 0:
        shuffled = x_contig[perm_contig.long()].view(m, topk, k).float()
        if factors_contig is not None:
            shuffled = shuffled * factors_contig.float().unsqueeze(-1)
        ref = shuffled.sum(dim=1).to(dtype)
        torch.testing.assert_close(out_slice, ref, atol=2e-2, rtol=2e-2)

    assert torch.all(out_base[:1] == canary)
    assert torch.all(out_base[1 + m :] == canary)
    if offset_k > 0:
        assert torch.all(out_base[:, :offset_k] == canary)
    assert torch.all(out_base[:, offset_k + k :] == canary)


@pytest.mark.skipif(_is_hip, reason="CUDA-only prepare_moe_input kernels")
def test_moe_prepare_kernels_reject_non_contiguous_inner_dim():
    from sgl_kernel import apply_shuffle_mul_sum, shuffle_rows

    x = torch.randn((4, 128), device="cuda", dtype=torch.bfloat16)[:, ::2]
    idx = torch.arange(4, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="contiguous in the last dimension"):
        shuffle_rows(x, idx, (4, 64))

    x2 = torch.randn((8, 128), device="cuda", dtype=torch.bfloat16)[:, ::2]
    out2 = torch.empty((4, 64), device="cuda", dtype=torch.bfloat16)
    perm2 = torch.arange(8, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="contiguous in the last dimension"):
        apply_shuffle_mul_sum(x2, out2, perm2, None)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
