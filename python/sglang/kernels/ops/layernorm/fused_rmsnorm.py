import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import mul_rn_f32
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
    eps: tl.constexpr,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    input_start = pid * hidden_dim

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim

    a_ = tl.load(activ_ptr + input_start + offsets, mask=mask, other=0.0)
    a = a_.to(tl.float32)
    rms = tl.sqrt(tl.sum(a * a, axis=0) / hidden_dim + eps)

    r = tl.load(residual_ptr + input_start + offsets, mask=mask, other=0.0)
    w1_ = tl.load(weight1_ptr + offsets, mask=mask, other=0.0)
    w1 = w1_.to(tl.float32)

    a2r = r + (a / rms * w1).to(r.dtype)
    tl.store(
        mid_ptr + input_start + offsets,
        a2r,
        mask=mask,
    )

    a2r = a2r.to(tl.float32)
    rms2 = tl.sqrt(tl.sum(a2r * a2r, axis=0) / hidden_dim + eps)

    w2_ = tl.load(weight2_ptr + offsets, mask=mask, other=0.0)
    w2 = w2_.to(tl.float32)

    tl.store(
        output_ptr + input_start + offsets,
        a2r / rms2 * w2,  # implicitly casts to output dtype here
        mask=mask,
    )


def fused_dual_residual_rmsnorm(x, residual, weight1, weight2, eps):
    assert len(x.shape) == 2
    assert x.shape == residual.shape and x.dtype == residual.dtype, (
        f"{x.shape=} {residual.shape=} {x.dtype=} {residual.dtype=}"
    )
    output, mid = torch.empty_like(x), torch.empty_like(x)
    bs, hidden_dim = x.shape
    max_warps = 16 if _is_hip else 32
    config = {
        "BLOCK_SIZE": triton.next_power_of_2(hidden_dim),
        "num_warps": max(
            min(triton.next_power_of_2(triton.cdiv(hidden_dim, 256)), max_warps), 4
        ),
    }

    fused_dual_residual_rmsnorm_kernel[(bs,)](
        output,
        mid,
        x,
        residual,
        weight1,
        weight2,
        eps=eps,
        hidden_dim=hidden_dim,
        **config,
    )

    return output, mid


# Not layernorm.rmsnorm_fp32: dividing by sqrt(var + eps) rounds differently from rsqrt.
@triton.jit
def fused_rmsnorm_kernel(
    output_ptr,
    activ_ptr,
    weight_ptr,
    residual_ptr,
    eps: tl.constexpr,
    hidden_dim: tl.constexpr,
    stride_m: tl.constexpr,
    stride_h: tl.constexpr,
    residual_stride_m: tl.constexpr,
    residual_stride_h: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    input_start = pid * hidden_dim

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim

    a_ = tl.load(activ_ptr + pid * stride_m + offsets * stride_h, mask=mask, other=0.0)
    a = a_.to(tl.float32)
    rms = tl.sqrt(tl.sum(a * a, axis=0) / hidden_dim + eps)

    w1_ = tl.load(weight_ptr + offsets, mask=mask, other=0.0)
    w1 = w1_.to(tl.float32)

    a_rms = a / rms * w1
    if HAS_RESIDUAL:
        # Preserve the standalone norm's dtype rounding before fp32 addition.
        a_rms = a_rms.to(activ_ptr.dtype.element_ty).to(tl.float32)
        residual = tl.load(
            residual_ptr + pid * residual_stride_m + offsets * residual_stride_h,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        a_rms = residual + a_rms

    tl.store(
        output_ptr + input_start + offsets,
        a_rms,  # implicitly casts to output dtype here
        mask=mask,
    )


def fused_rmsnorm(x, weight, eps, inplace=False, residual=None):
    assert len(x.shape) == 2
    if residual is not None and residual.shape != x.shape:
        raise ValueError("residual and input must have the same shape")
    if residual is not None and x.dtype == torch.float32:
        # Without a dtype conversion, fusion contracts the weight multiply/add.
        return fused_rmsnorm(x, weight, eps, inplace=inplace) + residual.float()
    if inplace:
        if not x.is_contiguous():
            raise ValueError("in-place RMSNorm requires contiguous input")
        output = x
    else:
        output = torch.empty_like(x, memory_format=torch.contiguous_format)
    bs, hidden_dim = x.shape
    if bs == 0:
        return output
    max_warps = 16 if _is_hip else 32
    config = {
        "BLOCK_SIZE": triton.next_power_of_2(hidden_dim),
        "num_warps": max(
            min(triton.next_power_of_2(triton.cdiv(hidden_dim, 256)), max_warps), 4
        ),
    }

    fused_rmsnorm_kernel[(bs,)](
        output,
        x,
        weight,
        residual,
        eps=eps,
        hidden_dim=hidden_dim,
        stride_m=x.stride(0),
        stride_h=x.stride(1),
        residual_stride_m=residual.stride(0) if residual is not None else 0,
        residual_stride_h=residual.stride(1) if residual is not None else 0,
        HAS_RESIDUAL=residual is not None,
        **config,
    )
    return output


# Per-head RMS norm of q and k read straight from the strided QKV projection
# output, written to two fresh contiguous [num_tokens, heads * head_dim] tensors.
# Replaces `x.contiguous()` + `fused_rmsnorm(inplace=True)` for q and again for k
# (4 launches) with one launch. The arithmetic is `fused_rmsnorm_kernel`'s, op for
# op, with the same BLOCK_SIZE / num_warps, so the reduction tree and the result
# are bit-identical to the unfused path.
@triton.jit(
    # Counts of 1 (one kv head per TP rank, one token) must stay runtime values.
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
    # Programs [0, num_q_rows) normalize q heads, the rest k heads; `row` is the
    # head's row in the contiguous [tokens * heads, head_dim] output.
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

    # Select the head's weight; both are tiny, always-valid loads.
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
    """RMS-normalize every head of the q and k column blocks of `qkv`
    ([num_tokens, q_size + k_size + v_size], unit column stride, first `q_size`
    columns q then `k_size` columns k) with the per-head weights `q_weight` /
    `k_weight` ([head_dim] each).

    Returns contiguous `q` [num_tokens, q_size] and `k` [num_tokens, k_size] in
    `qkv`'s dtype, bit-identical to
    `fused_rmsnorm(qkv[:, :q_size].contiguous().view(-1, head_dim), q_weight,
    eps, inplace=True).view(num_tokens, q_size)` (and likewise for k)."""
    assert qkv.dim() == 2 and qkv.stride(1) == 1
    assert q_size % head_dim == 0 and k_size % head_dim == 0
    assert q_size + k_size <= qkv.shape[1]
    assert q_weight.shape == (head_dim,) and k_weight.shape == (head_dim,)
    assert q_weight.is_contiguous() and k_weight.is_contiguous()
    assert q_weight.dtype == k_weight.dtype
    num_tokens = qkv.shape[0]
    q_out = torch.empty((num_tokens, q_size), dtype=qkv.dtype, device=qkv.device)
    k_out = torch.empty((num_tokens, k_size), dtype=qkv.dtype, device=qkv.device)
    if num_tokens == 0:
        return q_out, k_out
    num_q_heads = q_size // head_dim
    num_k_heads = k_size // head_dim
    max_warps = 16 if _is_hip else 32
    # Same launch configuration as fused_rmsnorm for hidden_dim == head_dim.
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


# CUDA's `__nv_fp8_e4m3(float)` (cvt.rn.satfinite): round to nearest even, clamp
# finite and infinite values to +-448, keep NaN. Comparisons with NaN are false,
# so a NaN falls through both arms.
@triton.jit
def _to_fp8_e4m3_satfinite(x):
    x = tl.where(x > 448.0, 448.0, x)
    x = tl.where(x < -448.0, -448.0, x)
    return x.to(tl.float8e4nv)


# `_fused_qk_rmsnorm_from_qkv_kernel`, then (sliding-window layers) the interleaved
# RoPE of `elementwise/rope.cuh`, then the FP8 Q quant and K/V cache store of
# `fused_fp8_qkv_kv_cache`, in one launch. Programs [0, num_q_rows) are q heads,
# then num_kv_rows k heads, then num_kv_rows v heads.
#
# Bit-identical to the three-launch path by construction:
#   * the norm is `_fused_qk_rmsnorm_from_qkv_kernel`'s code, op for op, with the
#     same BLOCK_SIZE / num_warps (same reduction tree); with RoPE the even and odd
#     lanes are re-read and normalized with the same rms, so every element sees
#     the same `a / rms * w`;
#   * the normed head is rounded to bf16, as the unfused path stores it;
#   * RoPE: nvcc contracts `x * cos - y * sin` / `x * sin + y * cos` to one FMA
#     with the other product rounded (as `table_qk_norm_rope_(match_cuda=True)`),
#     then rounds to bf16;
#   * FP8: `fp8(float(x_bf16) * (1 / scale))` with an IEEE reciprocal, satfinite.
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
    k_out_ptr,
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
    ROPE_IN_BF16: tl.constexpr,
    QUANTIZE_Q: tl.constexpr,
    STORE_K: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < head_dim
    num_qk_rows = num_q_rows + num_kv_rows
    if pid >= num_qk_rows:
        # A V head: quantized and stored, nothing else.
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
        v_loc = tl.load(cache_loc_ptr + v_token).to(tl.int64)
        tl.store(
            v_cache_ptr + v_loc * v_cache_row_stride + v_head * head_dim + offsets,
            _to_fp8_e4m3_satfinite(v * inv_v),
            mask=mask,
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

    inv_k = tl.div_rn(1.0, tl.load(k_scale_ptr))
    loc = tl.load(cache_loc_ptr + token).to(tl.int64)
    q_dst = q_out_ptr + row * head_dim
    k_out_dst = k_out_ptr + row * head_dim
    k_dst = k_cache_ptr + loc * k_cache_row_stride + head * head_dim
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
        x = (x / rms * wx).to(tl.bfloat16).to(tl.float32)
        y = (y / rms * wy).to(tl.bfloat16).to(tl.float32)
        pos = tl.load(positions_ptr + token).to(tl.int64)
        cos = tl.load(cos_sin_ptr + pos * head_dim + pair)
        sin = tl.load(cos_sin_ptr + pos * head_dim + HALF + pair)
        if ROPE_IN_BF16:
            # sgl_kernel's rotary_embedding (ROCm): a bf16 table, and every product
            # and sum rounded to bf16.
            cos = cos.to(tl.bfloat16).to(tl.float32)
            sin = sin.to(tl.bfloat16).to(tl.float32)
            xc = (x * cos).to(tl.bfloat16).to(tl.float32)
            xs = (x * sin).to(tl.bfloat16).to(tl.float32)
            yc = (y * cos).to(tl.bfloat16).to(tl.float32)
            ys = (y * sin).to(tl.bfloat16).to(tl.float32)
            rx = (xc - ys).to(tl.bfloat16)
            ry = (yc + xs).to(tl.bfloat16)
        else:
            rx = tl.fma(x, cos, -mul_rn_f32(y, sin)).to(tl.bfloat16)
            ry = tl.fma(y, cos, mul_rn_f32(x, sin)).to(tl.bfloat16)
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
        tl.store(k_dst + 2 * pair, kx, mask=is_k)
        tl.store(k_dst + 2 * pair + 1, ky, mask=is_k)
        if STORE_K:
            tl.store(k_out_dst + 2 * pair, rx, mask=is_k)
            tl.store(k_out_dst + 2 * pair + 1, ry, mask=is_k)
    else:
        qw_ = tl.load(q_weight_ptr + offsets, mask=mask, other=0.0)
        kw_ = tl.load(k_weight_ptr + offsets, mask=mask, other=0.0)
        w1 = tl.where(is_k, kw_, qw_).to(tl.float32)
        normed = (a / rms * w1).to(tl.bfloat16)
        if QUANTIZE_Q:
            q_val = _to_fp8_e4m3_satfinite(normed.to(tl.float32))
        else:
            q_val = normed
        tl.store(q_dst + offsets, q_val, mask=mask & is_q)
        k_val = _to_fp8_e4m3_satfinite(normed.to(tl.float32) * inv_k)
        tl.store(k_dst + offsets, k_val, mask=mask & is_k)
        if STORE_K:
            tl.store(k_out_dst + offsets, normed, mask=mask & is_k)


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
    return_k=False,
):
    """`fused_qk_rmsnorm_from_qkv`, then (when `cos_sin_cache` is given) the
    interleaved (GPT-J) RoPE of `apply_rope_with_cos_sin_cache_inplace(...,
    is_neox=False)` (on ROCm, sgl_kernel's `rotary_embedding` over the table cast
    to bf16) with rotary_dim == head_dim, then `fused_fp8_qkv_kv_cache`,
    in one launch, with bit-identical results.

    `qkv` is [num_tokens, q_size + 2 * k_size] (q, then k, then v columns; unit
    column stride). K and V are stored as FP8 E4M3 at `k_cache[cache_loc[t]]` /
    `v_cache[cache_loc[t]]` ([num_slots, k_size] views, unit column stride),
    divided by the float32 [1] `k_scale` / `v_scale`. Returns q [num_tokens,
    q_size]: FP8 E4M3 (scale 1) when `quantize_q`, else in `qkv`'s dtype; with
    `return_k`, (q, k) where k [num_tokens, k_size] is the normed (and rotated) K
    in `qkv`'s dtype, as stored before the FP8 cast."""
    assert qkv.dim() == 2 and qkv.stride(1) == 1
    assert qkv.dtype in (torch.bfloat16, torch.float16)
    assert q_size % head_dim == 0 and k_size % head_dim == 0
    assert q_size + 2 * k_size <= qkv.shape[1]
    assert q_weight.shape == (head_dim,) and k_weight.shape == (head_dim,)
    assert q_weight.is_contiguous() and k_weight.is_contiguous()
    assert q_weight.dtype == k_weight.dtype
    assert k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
    assert k_cache.dim() == v_cache.dim() == 2
    assert k_cache.shape[1] == v_cache.shape[1] == k_size
    assert k_cache.stride(1) == v_cache.stride(1) == 1
    assert k_scale.dtype == v_scale.dtype == torch.float32
    assert k_scale.numel() == v_scale.numel() == 1
    apply_rope = cos_sin_cache is not None
    if apply_rope:
        assert head_dim == triton.next_power_of_2(head_dim)
        assert cos_sin_cache.dtype == torch.float32 and cos_sin_cache.is_contiguous()
        assert cos_sin_cache.dim() == 2 and cos_sin_cache.shape[1] == head_dim
        assert positions is not None and positions.shape == (qkv.shape[0],)
        assert positions.dtype in (torch.int32, torch.int64)
        assert positions.stride(0) == 1
    num_tokens = qkv.shape[0]
    assert cache_loc.shape == (num_tokens,) and cache_loc.stride(0) == 1
    q_out = torch.empty(
        (num_tokens, q_size),
        dtype=torch.float8_e4m3fn if quantize_q else qkv.dtype,
        device=qkv.device,
    )
    k_out = (
        torch.empty((num_tokens, k_size), dtype=qkv.dtype, device=qkv.device)
        if return_k
        else q_out
    )
    if num_tokens == 0:
        return (q_out, k_out) if return_k else q_out
    num_q_heads = q_size // head_dim
    num_k_heads = k_size // head_dim
    max_warps = 16 if _is_hip else 32
    # fused_rmsnorm's launch configuration for hidden_dim == head_dim.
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
        k_out,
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
        ROPE_IN_BF16=_is_hip,
        QUANTIZE_Q=quantize_q,
        STORE_K=return_k,
        **config,
    )
    return (q_out, k_out) if return_k else q_out
