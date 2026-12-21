from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _ssmax_scale_q_kernel(
    Q,
    OUT,
    LOG1P,
    SSMAX_S,
    SSMAX_B,
    Q_STRIDE_T,
    Q_STRIDE_H,
    OUT_STRIDE_T,
    OUT_STRIDE_H,
    LOG1P_STRIDE,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    head_mask = head < HEADS
    dim = tl.arange(0, BLOCK_D)
    mask = head_mask[:, None] & (dim < HEAD_DIM)[None, :]

    lp = tl.load(LOG1P + tok * LOG1P_STRIDE).to(tl.float32)
    s = tl.load(SSMAX_S + head, mask=head_mask, other=0.0).to(tl.float32)
    b = tl.load(SSMAX_B + head, mask=head_mask, other=0.0).to(tl.float32)

    q_ptrs = (
        Q + tok * Q_STRIDE_T + head[:, None].to(tl.int64) * Q_STRIDE_H + dim[None, :]
    )
    q = tl.load(q_ptrs, mask=mask)
    factor = (lp * s + b).to(q.dtype)[:, None]
    scaled = (q.to(tl.float32) * factor.to(tl.float32)).to(q.dtype)
    out_ptrs = (
        OUT
        + tok * OUT_STRIDE_T
        + head[:, None].to(tl.int64) * OUT_STRIDE_H
        + dim[None, :]
    )
    tl.store(out_ptrs, scaled, mask=mask)


def ssmax_scale_q(
    q: torch.Tensor,
    log1p_pos: torch.Tensor,
    s: torch.Tensor,
    b: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Scale q [T, H, D] by (log1p_pos[t] * s[h] + b[h]).to(q.dtype) in one launch."""
    num_tokens, num_heads, head_dim = q.shape
    assert q.stride(-1) == 1
    assert log1p_pos.dtype == torch.float32 and log1p_pos.shape == (num_tokens,)
    assert s.shape == (num_heads,) and s.is_contiguous()
    assert b.shape == (num_heads,) and b.is_contiguous()
    if num_tokens == 0 or num_heads == 0 or head_dim == 0:
        return q if inplace else q.clone()
    out = q if inplace else torch.empty_like(q)
    block_h = min(16, triton.next_power_of_2(num_heads))
    block_d = triton.next_power_of_2(head_dim)
    grid = (num_tokens, triton.cdiv(num_heads, block_h))
    _ssmax_scale_q_kernel[grid](
        q,
        out,
        log1p_pos,
        s,
        b,
        q.stride(0),
        q.stride(1),
        out.stride(0),
        out.stride(1),
        log1p_pos.stride(0),
        HEADS=num_heads,
        HEAD_DIM=head_dim,
        BLOCK_H=block_h,
        BLOCK_D=block_d,
        num_warps=4 if block_h * block_d >= 1024 else 2,
    )
    return out


@triton.jit
def _ssmax_scale_head_gates_kernel(
    G,
    OUT,
    LOG1P,
    SSMAX_S,
    SSMAX_B,
    GATE_STRIDE,
    OUT_STRIDE,
    LOG1P_STRIDE,
    HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    lp = tl.load(LOG1P + tok * LOG1P_STRIDE).to(tl.float32)
    head = tl.arange(0, BLOCK_H)
    mask = head < HEADS
    s = tl.load(SSMAX_S + head, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(SSMAX_B + head, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(G + tok * GATE_STRIDE + head, mask=mask, other=0.0)
    scaled = (gate.to(tl.float32) * (lp * s + b)).to(gate.dtype)
    tl.store(OUT + tok * OUT_STRIDE + head, scaled, mask=mask)


def ssmax_scale_head_gates(
    weights: torch.Tensor,
    log1p_pos: torch.Tensor,
    s: torch.Tensor,
    b: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Scale indexer head gates [T, H] by (log1p_pos[t] * s[h] + b[h]) in one launch."""
    num_tokens, num_heads = weights.shape
    assert weights.stride(-1) == 1
    assert log1p_pos.dtype == torch.float32 and log1p_pos.shape == (num_tokens,)
    assert s.shape == (num_heads,) and s.is_contiguous()
    assert b.shape == (num_heads,) and b.is_contiguous()
    if num_tokens == 0 or num_heads == 0:
        return weights if inplace else weights.clone()
    out = weights if inplace else torch.empty_like(weights)
    _ssmax_scale_head_gates_kernel[(num_tokens,)](
        weights,
        out,
        log1p_pos,
        s,
        b,
        weights.stride(0),
        out.stride(0),
        log1p_pos.stride(0),
        HEADS=num_heads,
        BLOCK_H=triton.next_power_of_2(num_heads),
        num_warps=1 if num_heads <= 64 else 2,
    )
    return out
