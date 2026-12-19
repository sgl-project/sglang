import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import mul_rn_f32

_is_hip = torch.version.hip is not None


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
    post_add_ptr,
    stride_out_row,
    stride_out_col,
    stride_x_row,
    stride_x_col,
    stride_w,
    eps: tl.constexpr,
    hidden_dim: tl.constexpr,
    post_add_stride_m: tl.constexpr,
    post_add_stride_h: tl.constexpr,
    HAS_POST_ADD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    UNIT_COL_STRIDE: tl.constexpr,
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
    if HAS_POST_ADD:
        r = tl.load(
            post_add_ptr + pid * post_add_stride_m + offsets * post_add_stride_h,
            mask=mask,
            other=0.0,
        )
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
        if post_add.shape != x.shape:
            raise ValueError("post_add and input must have the same shape")
        if post_add.device != x.device:
            raise ValueError("post_add and input must be on the same device")
        if x.dtype == torch.float32:
            output = fused_rmsnorm(x, weight, eps, inplace=inplace)
            if inplace:
                return output.add_(post_add.float())
            return output + post_add.float()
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
        post_add,
        so0,
        so1,
        sx0,
        sx1,
        sw0,
        eps=eps,
        hidden_dim=hidden_dim,
        UNIT_COL_STRIDE=unit_col_stride,
        post_add_stride_m=post_add.stride(0) if post_add is not None else 0,
        post_add_stride_h=post_add.stride(1) if post_add is not None else 0,
        HAS_POST_ADD=post_add is not None,
        **config,
    )
    return output


@triton.jit(
    do_not_specialize=[
        "qkv_row_stride",
        "k_column_offset",
        "num_q_rows",
        "num_q_heads",
        "num_k_heads",
    ]
)
def _fused_qk_rmsnorm_from_qkv_kernel(
    q_out_ptr,
    k_out_ptr,
    qkv_ptr,
    q_weight_ptr,
    k_weight_ptr,
    qkv_row_stride,
    k_column_offset,
    num_q_rows,
    num_q_heads,
    num_k_heads,
    eps: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    is_k = pid >= num_q_rows
    is_q = pid < num_q_rows
    row = tl.where(is_k, pid - num_q_rows, pid)
    num_heads = tl.where(is_k, num_k_heads, num_q_heads).to(tl.int64)
    token = row // num_heads
    head = row - token * num_heads
    column = head * head_dim + tl.where(is_k, k_column_offset, 0)

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < head_dim
    a_ = tl.load(
        qkv_ptr + token * qkv_row_stride + column + offsets, mask=mask, other=0.0
    )
    a = a_.to(tl.float32)
    rms = tl.sqrt(tl.sum(a * a, axis=0) / head_dim + eps)

    qw_ = tl.load(q_weight_ptr + offsets, mask=mask, other=0.0)
    kw_ = tl.load(k_weight_ptr + offsets, mask=mask, other=0.0)
    w1 = tl.where(is_k, kw_, qw_).to(tl.float32)

    a_rms = a / rms * w1

    out_offsets = row * head_dim + offsets
    tl.store(q_out_ptr + out_offsets, a_rms, mask=mask & is_q)
    tl.store(k_out_ptr + out_offsets, a_rms, mask=mask & is_k)


def fused_qk_rmsnorm_from_qkv(
    qkv, q_weight, k_weight, eps, *, q_size, k_size, head_dim
):
    if not (qkv.dim() == 2 and qkv.stride(1) == 1):
        raise ValueError(
            "Invalid tensor contract: qkv.dim() == 2 and qkv.stride(1) == 1"
        )
    if not (q_size % head_dim == 0 and k_size % head_dim == 0):
        raise ValueError(
            "Invalid tensor contract: q_size % head_dim == 0 and k_size % head_dim == 0"
        )
    if not (q_size + k_size <= qkv.shape[1]):
        raise ValueError("Invalid tensor contract: q_size + k_size <= qkv.shape[1]")
    if not (q_weight.shape == (head_dim,) and k_weight.shape == (head_dim,)):
        raise ValueError(
            "Invalid tensor contract: q_weight.shape == (head_dim,) and k_weight.shape == (head_dim,)"
        )
    if not (q_weight.is_contiguous() and k_weight.is_contiguous()):
        raise ValueError(
            "Invalid tensor contract: q_weight.is_contiguous() and k_weight.is_contiguous()"
        )
    if not (q_weight.dtype == k_weight.dtype):
        raise ValueError("Invalid tensor contract: q_weight.dtype == k_weight.dtype")
    num_tokens = qkv.shape[0]
    q_out = torch.empty((num_tokens, q_size), dtype=qkv.dtype, device=qkv.device)
    k_out = torch.empty((num_tokens, k_size), dtype=qkv.dtype, device=qkv.device)
    if num_tokens == 0:
        return q_out, k_out
    num_q_heads = q_size // head_dim
    num_k_heads = k_size // head_dim
    max_warps = 16 if _is_hip else 32
    config = {
        "BLOCK_SIZE": triton.next_power_of_2(head_dim),
        "num_warps": max(
            min(triton.next_power_of_2(triton.cdiv(head_dim, 256)), max_warps), 4
        ),
    }
    num_q_rows = num_tokens * num_q_heads
    _fused_qk_rmsnorm_from_qkv_kernel[(num_q_rows + num_tokens * num_k_heads,)](
        q_out,
        k_out,
        qkv,
        q_weight,
        k_weight,
        qkv.stride(0),
        q_size,
        num_q_rows,
        num_q_heads,
        num_k_heads,
        eps=eps,
        head_dim=head_dim,
        **config,
    )
    return q_out, k_out


@triton.jit
def _to_fp8_e4m3_satfinite(x):
    x = tl.where(x > 448.0, 448.0, x)
    x = tl.where(x < -448.0, -448.0, x)
    return x.to(tl.float8e4nv)


@triton.jit(
    do_not_specialize=[
        "qkv_row_stride",
        "k_column_offset",
        "num_q_rows",
        "num_q_heads",
        "num_k_heads",
        "num_kv_rows",
        "k_cache_row_stride",
        "v_cache_row_stride",
    ]
)
def _fused_qk_rmsnorm_rope_kv_kernel(
    q_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    qkv_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    cache_loc_ptr,
    k_scale_ptr,
    v_scale_ptr,
    qkv_row_stride,
    k_column_offset,
    num_q_rows,
    num_q_heads,
    num_k_heads,
    num_kv_rows,
    k_cache_row_stride,
    v_cache_row_stride,
    eps: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    QUANTIZE_Q: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < head_dim
    num_qk_rows = num_q_rows + num_kv_rows
    if pid >= num_qk_rows:
        v_row = pid - num_qk_rows
        v_token = v_row // num_k_heads
        v_head = v_row - v_token * num_k_heads
        v_column = k_column_offset + (num_k_heads + v_head) * head_dim
        v = tl.load(
            qkv_ptr + v_token * qkv_row_stride + v_column + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        inv_v = tl.div_rn(1.0, tl.load(v_scale_ptr))
        # Slot 0 is reserved for CUDA-graph padding; predicate K/V stores on slot > 0.
        v_loc = tl.load(cache_loc_ptr + v_token).to(tl.int64)
        valid_v = v_loc > 0
        safe_v_loc = tl.where(valid_v, v_loc, 0)
        tl.store(
            v_cache_ptr + safe_v_loc * v_cache_row_stride + v_head * head_dim + offsets,
            _to_fp8_e4m3_satfinite(v * inv_v),
            mask=mask & valid_v,
        )
        return

    is_k = pid >= num_q_rows
    is_q = pid < num_q_rows
    row = tl.where(is_k, pid - num_q_rows, pid)
    num_heads = tl.where(is_k, num_k_heads, num_q_heads).to(tl.int64)
    token = row // num_heads
    head = row - token * num_heads
    column = head * head_dim + tl.where(is_k, k_column_offset, 0)

    a_ = tl.load(
        qkv_ptr + token * qkv_row_stride + column + offsets, mask=mask, other=0.0
    )
    a = a_.to(tl.float32)
    rms = tl.sqrt(tl.sum(a * a, axis=0) / head_dim + eps)

    loc = tl.load(cache_loc_ptr + token, mask=is_k, other=0).to(tl.int64)
    valid_k = is_k & (loc > 0)
    safe_loc = tl.where(valid_k, loc, 0)
    k_head = tl.where(valid_k, head, 0)
    inv_k = tl.div_rn(1.0, tl.load(k_scale_ptr))
    q_dst = q_out_ptr + row * head_dim
    k_dst = k_cache_ptr + safe_loc * k_cache_row_stride + k_head * head_dim
    if APPLY_ROPE:
        HALF: tl.constexpr = BLOCK_SIZE // 2
        pair = tl.arange(0, HALF)
        src = qkv_ptr + token * qkv_row_stride + column
        x = tl.load(src + 2 * pair).to(tl.float32)
        y = tl.load(src + 2 * pair + 1).to(tl.float32)
        wx = tl.where(
            is_k, tl.load(k_weight_ptr + 2 * pair), tl.load(q_weight_ptr + 2 * pair)
        ).to(tl.float32)
        wy = tl.where(
            is_k,
            tl.load(k_weight_ptr + 2 * pair + 1),
            tl.load(q_weight_ptr + 2 * pair + 1),
        ).to(tl.float32)
        x = (x / rms * wx).to(qkv_ptr.dtype.element_ty).to(tl.float32)
        y = (y / rms * wy).to(qkv_ptr.dtype.element_ty).to(tl.float32)
        pos = tl.load(positions_ptr + token).to(tl.int64)
        cos = tl.load(cos_sin_ptr + pos * head_dim + pair)
        sin = tl.load(cos_sin_ptr + pos * head_dim + HALF + pair)
        rx = tl.fma(x, cos, -mul_rn_f32(y, sin)).to(qkv_ptr.dtype.element_ty)
        ry = tl.fma(y, cos, mul_rn_f32(x, sin)).to(qkv_ptr.dtype.element_ty)
        if QUANTIZE_Q:
            qx = _to_fp8_e4m3_satfinite(rx.to(tl.float32))
            qy = _to_fp8_e4m3_satfinite(ry.to(tl.float32))
        else:
            qx = rx
            qy = ry
        tl.store(q_dst + 2 * pair, qx, mask=is_q)
        tl.store(q_dst + 2 * pair + 1, qy, mask=is_q)
        kx = _to_fp8_e4m3_satfinite(rx.to(tl.float32) * inv_k)
        ky = _to_fp8_e4m3_satfinite(ry.to(tl.float32) * inv_k)
        tl.store(k_dst + 2 * pair, kx, mask=valid_k)
        tl.store(k_dst + 2 * pair + 1, ky, mask=valid_k)
    else:
        qw_ = tl.load(q_weight_ptr + offsets, mask=mask, other=0.0)
        kw_ = tl.load(k_weight_ptr + offsets, mask=mask, other=0.0)
        w1 = tl.where(is_k, kw_, qw_).to(tl.float32)
        normed = (a / rms * w1).to(qkv_ptr.dtype.element_ty)
        if QUANTIZE_Q:
            q_val = _to_fp8_e4m3_satfinite(normed.to(tl.float32))
        else:
            q_val = normed
        tl.store(q_dst + offsets, q_val, mask=mask & is_q)
        k_val = _to_fp8_e4m3_satfinite(normed.to(tl.float32) * inv_k)
        tl.store(k_dst + offsets, k_val, mask=mask & valid_k)


def fused_qk_rmsnorm_rope_kv_from_qkv(
    qkv,
    q_weight,
    k_weight,
    eps,
    *,
    q_size,
    k_size,
    head_dim,
    k_cache,
    v_cache,
    cache_loc,
    k_scale,
    v_scale,
    positions=None,
    cos_sin_cache=None,
    quantize_q=True,
):
    if not (qkv.dim() == 2 and qkv.stride(1) == 1):
        raise ValueError(
            "Invalid tensor contract: qkv.dim() == 2 and qkv.stride(1) == 1"
        )
    if not (qkv.dtype in (torch.bfloat16, torch.float16)):
        raise ValueError(
            "Invalid tensor contract: qkv.dtype in (torch.bfloat16, torch.float16)"
        )
    if not (q_size % head_dim == 0 and k_size % head_dim == 0):
        raise ValueError(
            "Invalid tensor contract: q_size % head_dim == 0 and k_size % head_dim == 0"
        )
    if not (q_size + 2 * k_size <= qkv.shape[1]):
        raise ValueError("Invalid tensor contract: q_size + 2 * k_size <= qkv.shape[1]")
    if not (q_weight.shape == (head_dim,) and k_weight.shape == (head_dim,)):
        raise ValueError(
            "Invalid tensor contract: q_weight.shape == (head_dim,) and k_weight.shape == (head_dim,)"
        )
    if not (q_weight.is_contiguous() and k_weight.is_contiguous()):
        raise ValueError(
            "Invalid tensor contract: q_weight.is_contiguous() and k_weight.is_contiguous()"
        )
    if not (q_weight.dtype == k_weight.dtype):
        raise ValueError("Invalid tensor contract: q_weight.dtype == k_weight.dtype")
    if not (k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn):
        raise ValueError(
            "Invalid tensor contract: k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn"
        )
    if not (k_cache.dim() == v_cache.dim() == 2):
        raise ValueError("Invalid tensor contract: k_cache.dim() == v_cache.dim() == 2")
    if not (k_cache.shape[1] == v_cache.shape[1] == k_size):
        raise ValueError(
            "Invalid tensor contract: k_cache.shape[1] == v_cache.shape[1] == k_size"
        )
    if not (k_cache.stride(1) == v_cache.stride(1) == 1):
        raise ValueError(
            "Invalid tensor contract: k_cache.stride(1) == v_cache.stride(1) == 1"
        )
    if not (k_scale.dtype == v_scale.dtype == torch.float32):
        raise ValueError(
            "Invalid tensor contract: k_scale.dtype == v_scale.dtype == torch.float32"
        )
    if not (k_scale.numel() == v_scale.numel() == 1):
        raise ValueError(
            "Invalid tensor contract: k_scale.numel() == v_scale.numel() == 1"
        )
    apply_rope = cos_sin_cache is not None
    if apply_rope:
        if not (head_dim == triton.next_power_of_2(head_dim)):
            raise ValueError(
                "Invalid tensor contract: head_dim == triton.next_power_of_2(head_dim)"
            )
        if not (cos_sin_cache.dtype == torch.float32 and cos_sin_cache.is_contiguous()):
            raise ValueError(
                "Invalid tensor contract: cos_sin_cache.dtype == torch.float32 and cos_sin_cache.is_contiguous()"
            )
        if not (cos_sin_cache.dim() == 2 and cos_sin_cache.shape[1] == head_dim):
            raise ValueError(
                "Invalid tensor contract: cos_sin_cache.dim() == 2 and cos_sin_cache.shape[1] == head_dim"
            )
        if not (positions is not None and positions.shape == (qkv.shape[0],)):
            raise ValueError(
                "Invalid tensor contract: positions is not None and positions.shape == (qkv.shape[0],)"
            )
        if not (positions.dtype in (torch.int32, torch.int64)):
            raise ValueError(
                "Invalid tensor contract: positions.dtype in (torch.int32, torch.int64)"
            )
        if not (positions.stride(0) == 1):
            raise ValueError("Invalid tensor contract: positions.stride(0) == 1")
    num_tokens = qkv.shape[0]
    if not (cache_loc.shape == (num_tokens,) and cache_loc.stride(0) == 1):
        raise ValueError(
            "Invalid tensor contract: cache_loc.shape == (num_tokens,) and cache_loc.stride(0) == 1"
        )
    q_out = torch.empty(
        (num_tokens, q_size),
        dtype=torch.float8_e4m3fn if quantize_q else qkv.dtype,
        device=qkv.device,
    )
    if num_tokens == 0:
        return q_out
    num_q_heads = q_size // head_dim
    num_k_heads = k_size // head_dim
    max_warps = 16 if _is_hip else 32
    config = {
        "BLOCK_SIZE": triton.next_power_of_2(head_dim),
        "num_warps": max(
            min(triton.next_power_of_2(triton.cdiv(head_dim, 256)), max_warps), 4
        ),
    }
    num_q_rows = num_tokens * num_q_heads
    num_kv_rows = num_tokens * num_k_heads
    _fused_qk_rmsnorm_rope_kv_kernel[(num_q_rows + 2 * num_kv_rows,)](
        q_out,
        k_cache,
        v_cache,
        qkv,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        cache_loc,
        k_scale,
        v_scale,
        qkv.stride(0),
        q_size,
        num_q_rows,
        num_q_heads,
        num_k_heads,
        num_kv_rows,
        k_cache.stride(0),
        v_cache.stride(0),
        eps=eps,
        head_dim=head_dim,
        APPLY_ROPE=apply_rope,
        QUANTIZE_Q=quantize_q,
        **config,
    )
    return q_out
