"""Gate-fused BF16 short convolution used by LFM2 on CUDA.

LFM2 materializes ``B * x``, transposes it for the generic causal-conv kernel,
then materializes ``C * conv(B * x)``. These kernels preserve both BF16
materialization points while operating directly on the three projection views.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch


@triton.jit
def _lfm_short_conv_prefill_kernel(
    b_ptr,
    c_ptr,
    x_ptr,
    weight_ptr,
    state_ptr,
    query_start_loc_ptr,
    cache_indices_ptr,
    has_initial_state_ptr,
    out_ptr,
    b_stride_t: tl.constexpr,
    c_stride_t: tl.constexpr,
    x_stride_t: tl.constexpr,
    weight_stride_d: tl.constexpr,
    state_stride_slot: tl.constexpr,
    state_stride_d: tl.constexpr,
    state_stride_w: tl.constexpr,
    out_stride_t: tl.constexpr,
    blocks_per_seq,
    dim: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tile = tl.program_id(0)
    seq = tile // blocks_per_seq
    token_block = tile - seq * blocks_per_seq
    start = tl.load(query_start_loc_ptr + seq)
    end = tl.load(query_start_loc_ptr + seq + 1)
    t = start + token_block * BLOCK_T + tl.arange(0, BLOCK_T)
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    tt = t[:, None]
    dd = d[None, :]
    valid_d = dd < dim
    valid_t = tt < end

    slot = tl.load(cache_indices_ptr + seq)
    active = slot != PAD_SLOT_ID
    has_initial = tl.load(has_initial_state_ptr + seq).to(tl.int1)
    state_base = slot * state_stride_slot + dd * state_stride_d

    token0 = tt - 2
    in_sequence0 = (token0 >= start) & (token0 < end)
    in_mask0 = valid_d & in_sequence0 & active
    b0 = tl.load(b_ptr + token0 * b_stride_t + dd, mask=in_mask0, other=0.0).to(
        tl.float32
    )
    x0 = tl.load(x_ptr + token0 * x_stride_t + dd, mask=in_mask0, other=0.0).to(
        tl.float32
    )
    new_bx0 = (b0 * x0).to(tl.bfloat16)
    state_pos0 = token0 - start + 2
    old0 = tl.load(
        state_ptr + state_base + state_pos0 * state_stride_w,
        mask=(
            valid_d
            & active
            & has_initial
            & (state_pos0 >= 0)
            & (state_pos0 < 2)
            & ~in_sequence0
        ),
        other=0.0,
    )
    bx0 = tl.where(in_sequence0, new_bx0, old0).to(tl.bfloat16)

    token1 = tt - 1
    in_sequence1 = (token1 >= start) & (token1 < end)
    in_mask1 = valid_d & in_sequence1 & active
    b1 = tl.load(b_ptr + token1 * b_stride_t + dd, mask=in_mask1, other=0.0).to(
        tl.float32
    )
    x1 = tl.load(x_ptr + token1 * x_stride_t + dd, mask=in_mask1, other=0.0).to(
        tl.float32
    )
    new_bx1 = (b1 * x1).to(tl.bfloat16)
    state_pos1 = token1 - start + 2
    old1 = tl.load(
        state_ptr + state_base + state_pos1 * state_stride_w,
        mask=(
            valid_d
            & active
            & has_initial
            & (state_pos1 >= 0)
            & (state_pos1 < 2)
            & ~in_sequence1
        ),
        other=0.0,
    )
    bx1 = tl.where(in_sequence1, new_bx1, old1).to(tl.bfloat16)

    in_mask2 = valid_d & valid_t
    b2 = tl.load(b_ptr + tt * b_stride_t + dd, mask=in_mask2, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + tt * x_stride_t + dd, mask=in_mask2, other=0.0).to(tl.float32)
    bx2 = (b2 * x2).to(tl.bfloat16)

    w0 = tl.load(weight_ptr + dd * weight_stride_d, mask=valid_d, other=0.0).to(
        tl.float32
    )
    w1 = tl.load(weight_ptr + dd * weight_stride_d + 1, mask=valid_d, other=0.0).to(
        tl.float32
    )
    w2 = tl.load(weight_ptr + dd * weight_stride_d + 2, mask=valid_d, other=0.0).to(
        tl.float32
    )
    conv = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    conv += bx0.to(tl.float32) * w0
    conv += bx1.to(tl.float32) * w1
    conv += bx2.to(tl.float32) * w2
    conv = conv.to(tl.bfloat16)
    c = tl.load(
        c_ptr + tt * c_stride_t + dd,
        mask=valid_d & valid_t,
        other=0.0,
    ).to(tl.float32)
    active_y = (c * conv.to(tl.float32)).to(tl.bfloat16)
    pad_y = (c * bx2.to(tl.float32)).to(tl.bfloat16)
    y = tl.where(active, active_y, pad_y)
    tl.store(
        out_ptr + tt * out_stride_t + dd,
        y,
        mask=valid_d & valid_t,
    )

    # Only the first tile reads history; it must also own the in-place writeback.
    if token_block == 0:
        tail_prev = end - 2
        tail_mask = valid_d & active & (tail_prev >= start)
        tail_b = tl.load(
            b_ptr + tail_prev * b_stride_t + dd, mask=tail_mask, other=0.0
        ).to(tl.float32)
        tail_x = tl.load(
            x_ptr + tail_prev * x_stride_t + dd, mask=tail_mask, other=0.0
        ).to(tl.float32)
        tail_bx = (tail_b * tail_x).to(tl.bfloat16)
        history_prev = tl.load(
            state_ptr + state_base + state_stride_w,
            mask=valid_d & active & has_initial & (end - start == 1),
            other=0.0,
        )
        final_prev = tl.where(tail_prev >= start, tail_bx, history_prev)
        tail_cur = end - 1
        tail_mask = valid_d & active & (tail_cur >= start)
        tail_b = tl.load(
            b_ptr + tail_cur * b_stride_t + dd, mask=tail_mask, other=0.0
        ).to(tl.float32)
        tail_x = tl.load(
            x_ptr + tail_cur * x_stride_t + dd, mask=tail_mask, other=0.0
        ).to(tl.float32)
        final_cur = (tail_b * tail_x).to(tl.bfloat16)
        final_mask = valid_d & active & (end > start)
        tl.debug_barrier()
        tl.store(state_ptr + state_base, final_prev, mask=final_mask)
        tl.store(
            state_ptr + state_base + state_stride_w,
            final_cur,
            mask=final_mask,
        )


@triton.jit
def _lfm_short_conv_decode_kernel(
    b_ptr,
    c_ptr,
    x_ptr,
    weight_ptr,
    state_ptr,
    cache_indices_ptr,
    out_ptr,
    b_stride_t: tl.constexpr,
    c_stride_t: tl.constexpr,
    x_stride_t: tl.constexpr,
    weight_stride_d: tl.constexpr,
    state_stride_slot: tl.constexpr,
    state_stride_d: tl.constexpr,
    state_stride_w: tl.constexpr,
    out_stride_t: tl.constexpr,
    dim: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    token = tl.program_id(0)
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    valid_d = d < dim
    slot = tl.load(cache_indices_ptr + token)
    active = slot != PAD_SLOT_ID
    state_base = slot * state_stride_slot + d * state_stride_d
    state_mask = valid_d & active

    prev0 = tl.load(state_ptr + state_base, mask=state_mask, other=0.0).to(tl.float32)
    prev1 = tl.load(
        state_ptr + state_base + state_stride_w,
        mask=state_mask,
        other=0.0,
    ).to(tl.float32)
    w0 = tl.load(weight_ptr + d * weight_stride_d, mask=valid_d, other=0.0).to(
        tl.float32
    )
    w1 = tl.load(weight_ptr + d * weight_stride_d + 1, mask=valid_d, other=0.0).to(
        tl.float32
    )
    w2 = tl.load(weight_ptr + d * weight_stride_d + 2, mask=valid_d, other=0.0).to(
        tl.float32
    )
    b = tl.load(b_ptr + token * b_stride_t + d, mask=valid_d, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + token * x_stride_t + d, mask=valid_d, other=0.0).to(tl.float32)
    bx_bf16 = (b * x).to(tl.bfloat16)
    bx = bx_bf16.to(tl.float32)
    conv = tl.zeros((BLOCK_D,), dtype=tl.float32)
    conv += prev0 * w0
    conv += prev1 * w1
    conv += bx * w2
    conv_bf16 = conv.to(tl.bfloat16)
    c = tl.load(c_ptr + token * c_stride_t + d, mask=valid_d, other=0.0).to(tl.float32)
    active_y = (c * conv_bf16.to(tl.float32)).to(tl.bfloat16)
    pad_y = (c * bx_bf16.to(tl.float32)).to(tl.bfloat16)
    y = tl.where(active, active_y, pad_y)

    tl.store(out_ptr + token * out_stride_t + d, y, mask=valid_d)
    tl.store(state_ptr + state_base, prev1.to(tl.bfloat16), mask=state_mask)
    tl.store(state_ptr + state_base + state_stride_w, bx_bf16, mask=state_mask)


def can_use_fused_lfm_short_conv(
    b: torch.Tensor,
    c: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    state: torch.Tensor,
) -> bool:
    """Return whether the exact LFM2 BF16 width-3 contract is satisfied."""
    return (
        b.is_cuda
        and torch.version.hip is None
        and current_arch().is_sm(9, 0)
        and c.is_cuda
        and x.is_cuda
        and weight.is_cuda
        and state.is_cuda
        and b.device == c.device == x.device == weight.device == state.device
        and b.dtype == c.dtype == x.dtype == torch.bfloat16
        and b.shape == c.shape == x.shape
        and b.ndim == 2
        and b.stride(1) == c.stride(1) == x.stride(1) == 1
        and weight.dtype == b.dtype
        and weight.ndim == 2
        and weight.shape == (b.shape[1], 3)
        and weight.stride(1) == 1
        and bias is None
        and state.dtype == b.dtype
        and state.ndim == 3
        and state.shape[1:] == (b.shape[1], 2)
    )


def can_dispatch_fused_lfm_short_conv(
    b: torch.Tensor,
    c: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    state: torch.Tensor,
) -> bool:
    """Return whether this call is in the end-to-end-qualified serving domain."""
    return (
        b.ndim == 2
        and b.shape[1] == 2048
        and can_use_fused_lfm_short_conv(b, c, x, weight, bias, state)
    )


def fused_lfm_short_conv_prefill(
    b: torch.Tensor,
    c: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    max_seq_len: int,
) -> torch.Tensor:
    """Compute and cache ``C * conv(B * x)`` for packed prefill tokens."""
    tokens, dim = b.shape
    out = torch.empty((tokens, dim), dtype=b.dtype, device=b.device)
    block_t = 32
    block_d = 64
    blocks_per_seq = triton.cdiv(max_seq_len, block_t)
    num_sequences = query_start_loc.numel() - 1
    _lfm_short_conv_prefill_kernel[
        (num_sequences * blocks_per_seq, triton.cdiv(dim, block_d))
    ](
        b,
        c,
        x,
        weight,
        state,
        query_start_loc,
        cache_indices,
        has_initial_state,
        out,
        b.stride(0),
        c.stride(0),
        x.stride(0),
        weight.stride(0),
        state.stride(0),
        state.stride(1),
        state.stride(2),
        out.stride(0),
        blocks_per_seq,
        dim,
        -1,
        BLOCK_T=block_t,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


def fused_lfm_short_conv_decode(
    b: torch.Tensor,
    c: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    cache_indices: torch.Tensor,
) -> torch.Tensor:
    """Compute, cache, and gate one decode token per active request."""
    tokens, dim = b.shape
    out = torch.empty((tokens, dim), dtype=b.dtype, device=b.device)
    block_d = 256
    _lfm_short_conv_decode_kernel[(tokens, triton.cdiv(dim, block_d))](
        b,
        c,
        x,
        weight,
        state,
        cache_indices,
        out,
        b.stride(0),
        c.stride(0),
        x.stride(0),
        weight.stride(0),
        state.stride(0),
        state.stride(1),
        state.stride(2),
        out.stride(0),
        dim,
        -1,
        BLOCK_D=block_d,
        num_warps=8,
    )
    return out


@triton.jit
def _lfm_bidir_ragged_conv_kernel(
    proj_ptr,
    weight_ptr,
    bias_ptr,
    cu_seqlens_ptr,
    out_ptr,
    num_seqs,
    D: tl.constexpr,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_d = tl.program_id(1)
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    total_tokens = tl.load(cu_seqlens_ptr + num_seqs)
    t_mask = t_offs < total_tokens
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    # Fixed 16-step binary search supports up to 65536 sequences with zero host sync.
    lo = tl.zeros((BLOCK_T,), dtype=tl.int32)
    hi = tl.full((BLOCK_T,), num_seqs, dtype=tl.int32)
    for _ in range(16):
        active = (hi - lo) > 1
        mid = (lo + hi) >> 1
        val = tl.load(cu_seqlens_ptr + mid, mask=active & t_mask, other=0)
        go_right = val <= t_offs
        lo = tl.where(active & go_right, mid, lo)
        hi = tl.where(active & (~go_right), mid, hi)
    seq_start = tl.load(cu_seqlens_ptr + lo, mask=t_mask, other=0)
    seq_end = tl.load(cu_seqlens_ptr + lo + 1, mask=t_mask, other=0)

    pad: tl.constexpr = K // 2
    acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    if HAS_BIAS:
        b = tl.load(bias_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        acc = acc + b[None, :]

    stride_p: tl.constexpr = 3 * D
    t_offs64 = t_offs.to(tl.int64)
    for k in tl.static_range(K):
        src_t = t_offs + (k - pad)
        in_bounds = t_mask & (src_t >= seq_start) & (src_t < seq_end)
        m2d = in_bounds[:, None] & d_mask[None, :]
        src_row_base = src_t.to(tl.int64)[:, None] * stride_p + d_offs[None, :]
        b_val = tl.load(
            proj_ptr + src_row_base,
            mask=m2d,
            other=0.0,
        ).to(tl.float32)
        x_val = tl.load(
            proj_ptr + src_row_base + (2 * D),
            mask=m2d,
            other=0.0,
        ).to(tl.float32)
        w_val = tl.load(weight_ptr + d_offs * K + k, mask=d_mask, other=0.0).to(
            tl.float32
        )
        # Preserve the reference dtype rounding at the pre-gate boundary.
        bx = (b_val * x_val).to(proj_ptr.dtype.element_ty).to(tl.float32)
        acc += bx * w_val[None, :]

    c_gate = tl.load(
        proj_ptr + t_offs64[:, None] * stride_p + D + d_offs[None, :],
        mask=t_mask[:, None] & d_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    # Preserve the reference dtype rounding at the conv output boundary.
    conv_out = acc.to(out_ptr.dtype.element_ty).to(tl.float32)
    out = (c_gate * conv_out).to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + t_offs64[:, None] * D + d_offs[None, :],
        out,
        mask=t_mask[:, None] & d_mask[None, :],
    )


def can_use_fused_lfm_bidir_ragged_conv(
    proj: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
) -> bool:
    if (
        not proj.is_cuda
        or current_arch().cuda is None
        or proj.dim() != 2
        or weight.dim() != 2
        or cu_seqlens.dim() != 1
        or proj.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or weight.dtype != proj.dtype
        or cu_seqlens.dtype != torch.int32
        or not proj.is_contiguous()
        or not weight.is_contiguous()
        or not cu_seqlens.is_contiguous()
    ):
        return False
    tokens, width = proj.shape
    dim, kernel = weight.shape
    num_seqs = cu_seqlens.shape[0] - 1
    if (
        tokens <= 0
        or dim <= 0
        or width != 3 * dim
        or not (1 <= kernel <= 8)
        or not (1 <= num_seqs <= 65536)
    ):
        return False
    if bias is not None and (
        bias.dtype != proj.dtype or bias.shape != (dim,) or not bias.is_contiguous()
    ):
        return False
    return True


def fused_lfm_bidir_ragged_conv(
    proj: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Fused pre-gate, zero-padded ragged bidirectional short conv, and post-gate
    over packed ``[T, 3*D]`` projections ``(B_gate | C_gate | x)``."""
    tokens, _ = proj.shape
    dim, kernel = weight.shape
    num_seqs = cu_seqlens.shape[0] - 1
    out = torch.empty((tokens, dim), dtype=proj.dtype, device=proj.device)
    block_t, block_d = 32, 64
    grid = (triton.cdiv(tokens, block_t), triton.cdiv(dim, block_d))
    _lfm_bidir_ragged_conv_kernel[grid](
        proj,
        weight,
        bias if bias is not None else weight,
        cu_seqlens,
        out,
        num_seqs,
        D=dim,
        K=kernel,
        HAS_BIAS=(bias is not None),
        BLOCK_T=block_t,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


__all__ = [
    "can_dispatch_fused_lfm_short_conv",
    "can_use_fused_lfm_bidir_ragged_conv",
    "can_use_fused_lfm_short_conv",
    "fused_lfm_bidir_ragged_conv",
    "fused_lfm_short_conv_decode",
    "fused_lfm_short_conv_prefill",
]
