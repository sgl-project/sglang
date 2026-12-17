import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_hip

_is_hip = is_hip()


@triton.jit
def fused_dual_residual_rmsnorm_kernel(
    output_ptr,
    mid_ptr,
    activ_ptr,
    residual_ptr,
    weight1_ptr,
    weight2_ptr,
    stride_out_row,
    stride_out_col,
    stride_mid_row,
    stride_mid_col,
    stride_x_row,
    stride_x_col,
    stride_res_row,
    stride_res_col,
    stride_w1,
    stride_w2,
    eps: tl.constexpr,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    UNIT_COL_STRIDE: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim

    x_row_ptr = activ_ptr + pid * stride_x_row
    r_row_ptr = residual_ptr + pid * stride_res_row
    mid_row_ptr = mid_ptr + pid * stride_mid_row
    out_row_ptr = output_ptr + pid * stride_out_row

    if UNIT_COL_STRIDE:
        a_ = tl.load(x_row_ptr + offsets, mask=mask, other=0.0)
        r = tl.load(r_row_ptr + offsets, mask=mask, other=0.0)
        w1_ = tl.load(weight1_ptr + offsets, mask=mask, other=0.0)
        w2_ = tl.load(weight2_ptr + offsets, mask=mask, other=0.0)
    else:
        offs_i64 = offsets.to(tl.int64)
        a_ = tl.load(x_row_ptr + offs_i64 * stride_x_col, mask=mask, other=0.0)
        r = tl.load(r_row_ptr + offs_i64 * stride_res_col, mask=mask, other=0.0)
        w1_ = tl.load(weight1_ptr + offs_i64 * stride_w1, mask=mask, other=0.0)
        w2_ = tl.load(weight2_ptr + offs_i64 * stride_w2, mask=mask, other=0.0)

    a = a_.to(tl.float32)
    rms = tl.sqrt(tl.sum(a * a, axis=0) / hidden_dim + eps)
    w1 = w1_.to(tl.float32)

    a2r = r + (a / rms * w1).to(r.dtype)
    if UNIT_COL_STRIDE:
        tl.store(mid_row_ptr + offsets, a2r, mask=mask)
    else:
        tl.store(mid_row_ptr + offs_i64 * stride_mid_col, a2r, mask=mask)

    a2r = a2r.to(tl.float32)
    rms2 = tl.sqrt(tl.sum(a2r * a2r, axis=0) / hidden_dim + eps)
    w2 = w2_.to(tl.float32)

    if UNIT_COL_STRIDE:
        tl.store(
            out_row_ptr + offsets,
            a2r / rms2 * w2,  # implicitly casts to output dtype here
            mask=mask,
        )
    else:
        tl.store(
            out_row_ptr + offs_i64 * stride_out_col,
            a2r / rms2 * w2,  # implicitly casts to output dtype here
            mask=mask,
        )


def fused_dual_residual_rmsnorm(x, residual, weight1, weight2, eps):
    assert x.ndim == 2, f"Expected 2D input, got {x.shape=}"
    assert x.shape == residual.shape and x.dtype == residual.dtype, (
        f"{x.shape=} {residual.shape=} {x.dtype=} {residual.dtype=}"
    )
    bs, hidden_dim = x.shape
    assert weight1.ndim == 1 and weight1.shape[0] == hidden_dim, (
        f"Expected weight1 of shape ({hidden_dim},), got {weight1.shape}"
    )
    assert weight2.ndim == 1 and weight2.shape[0] == hidden_dim, (
        f"Expected weight2 of shape ({hidden_dim},), got {weight2.shape}"
    )
    output = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    mid = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if bs == 0 or hidden_dim == 0:
        return output, mid
    max_warps = 16 if _is_hip else 32
    config = {
        "BLOCK_SIZE": triton.next_power_of_2(hidden_dim),
        "num_warps": max(
            min(triton.next_power_of_2(triton.cdiv(hidden_dim, 256)), max_warps), 4
        ),
    }
    so0, so1 = output.stride()
    sm0, sm1 = mid.stride()
    sx0, sx1 = x.stride()
    sr0, sr1 = residual.stride()
    (sw1,) = weight1.stride()
    (sw2,) = weight2.stride()
    unit_col_stride = (
        so1 == 1 and sm1 == 1 and sx1 == 1 and sr1 == 1 and sw1 == 1 and sw2 == 1
    )

    fused_dual_residual_rmsnorm_kernel[(bs,)](
        output,
        mid,
        x,
        residual,
        weight1,
        weight2,
        so0,
        so1,
        sm0,
        sm1,
        sx0,
        sx1,
        sr0,
        sr1,
        sw1,
        sw2,
        eps=eps,
        hidden_dim=hidden_dim,
        UNIT_COL_STRIDE=unit_col_stride,
        **config,
    )

    return output, mid


# Not layernorm.rmsnorm_fp32: dividing by sqrt(var + eps) rounds differently from rsqrt.
@triton.jit
def fused_rmsnorm_kernel(
    output_ptr,
    activ_ptr,
    weight_ptr,
    stride_out_row,
    stride_out_col,
    stride_x_row,
    stride_x_col,
    stride_w,
    eps: tl.constexpr,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    UNIT_COL_STRIDE: tl.constexpr,
    post_add_ptr=None,
):
    pid = tl.program_id(axis=0).to(tl.int64)

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim

    x_row_ptr = activ_ptr + pid * stride_x_row
    out_row_ptr = output_ptr + pid * stride_out_row

    if UNIT_COL_STRIDE:
        a_ = tl.load(x_row_ptr + offsets, mask=mask, other=0.0)
        w1_ = tl.load(weight_ptr + offsets, mask=mask, other=0.0)
    else:
        offs_i64 = offsets.to(tl.int64)
        a_ = tl.load(x_row_ptr + offs_i64 * stride_x_col, mask=mask, other=0.0)
        w1_ = tl.load(weight_ptr + offs_i64 * stride_w, mask=mask, other=0.0)

    a = a_.to(tl.float32)
    rms = tl.sqrt(tl.sum(a * a, axis=0) / hidden_dim + eps)
    w1 = w1_.to(tl.float32)

    a_rms = a / rms * w1
    if post_add_ptr is not None:
        r = tl.load(post_add_ptr + pid * hidden_dim + offsets, mask=mask, other=0.0)
        # Match a separate RMSNorm store followed by an FP32 sum.
        a_rms = r.to(tl.float32) + a_rms.to(a_.dtype).to(tl.float32)

    if UNIT_COL_STRIDE:
        tl.store(
            out_row_ptr + offsets,
            a_rms,  # implicitly casts to output dtype here
            mask=mask,
        )
    else:
        tl.store(
            out_row_ptr + offs_i64 * stride_out_col,
            a_rms,  # implicitly casts to output dtype here
            mask=mask,
        )


def fused_rmsnorm(x, weight, eps, inplace=False, *, post_add=None):
    assert x.ndim == 2, f"Expected 2D input, got {x.shape=}"
    bs, hidden_dim = x.shape
    assert weight.ndim == 1 and weight.shape[0] == hidden_dim, (
        f"Expected weight of shape ({hidden_dim},), got {weight.shape}"
    )
    if post_add is not None:
        assert post_add.shape == x.shape and post_add.dtype == x.dtype
        assert post_add.device == x.device and post_add.is_contiguous()
        assert x.is_contiguous()
    if inplace:
        if (bs > 1 and x.stride(0) == 0) or (hidden_dim > 1 and x.stride(1) == 0):
            raise ValueError(
                "fused_rmsnorm(inplace=True) does not support broadcast/zero-stride "
                f"views (got shape={x.shape}, stride={x.stride()})."
            )
        output = x
    else:
        output = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if bs == 0 or hidden_dim == 0:
        return output
    max_warps = 16 if _is_hip else 32
    config = {
        "BLOCK_SIZE": triton.next_power_of_2(hidden_dim),
        "num_warps": max(
            min(triton.next_power_of_2(triton.cdiv(hidden_dim, 256)), max_warps), 4
        ),
    }
    so0, so1 = output.stride()
    sx0, sx1 = x.stride()
    (sw0,) = weight.stride()
    unit_col_stride = so1 == 1 and sx1 == 1 and sw0 == 1

    fused_rmsnorm_kernel[(bs,)](
        output,
        x,
        weight,
        so0,
        so1,
        sx0,
        sx1,
        sw0,
        eps=eps,
        hidden_dim=hidden_dim,
        UNIT_COL_STRIDE=unit_col_stride,
        post_add_ptr=post_add,
        **config,
    )
    return output
