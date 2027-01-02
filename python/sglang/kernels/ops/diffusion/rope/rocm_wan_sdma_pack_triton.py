# SPDX-License-Identifier: Apache-2.0
"""ROCm Triton kernels for Wan2.2 3-group split-post fused-MHA SDMA all-to-all.

Provides single-launch across-heads QK-RMSNorm (+ optional bias) + interleaved
RoPE + direct 3-group SDMA peer/local pack, grouped V (+ optional bias) pack,
and vectorized zero-copy SDMA output merge for AMD CDNA 4 (gfx950).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_interleaved_rope_pack_sdma_qk_3g_kernel(
    q_ptr,
    k_ptr,
    wq_ptr,
    wk_ptr,
    bq_ptr,
    bk_ptr,
    cos_ptr,
    sin_ptr,
    qs0_ptr,
    ks0_ptr,
    oq0_ptr,
    ok0_ptr,
    qs1_ptr,
    ks1_ptr,
    oq1_ptr,
    ok1_ptr,
    qs2_ptr,
    ks2_ptr,
    oq2_ptr,
    ok2_ptr,
    num_heads,
    cos_rows,
    stride_q_tok,
    stride_k_tok,
    stride_cs_tok,
    s0_p,
    s0_t,
    o0_t,
    s1_p,
    s1_t,
    o1_t,
    s2_p,
    s2_t,
    o2_t,
    eps,
    RANK: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    HL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    is_q = tl.program_id(1) == 0
    half: tl.constexpr = HEAD_DIM // 2
    heads = tl.arange(0, BLOCK_HEADS)
    d_offs = tl.arange(0, HEAD_DIM)
    offs = heads[:, None] * HEAD_DIM + d_offs[None, :]
    mask = (heads < num_heads)[:, None]

    src = tl.where(is_q, q_ptr + tok * stride_q_tok, k_ptr + tok * stride_k_tok)
    w_ptr = tl.where(is_q, wq_ptr, wk_ptr)
    x_raw = tl.load(src + offs, mask=mask, other=0.0)
    if HAS_BIAS:
        b_ptr = tl.where(is_q, bq_ptr, bk_ptr)
        b = tl.load(b_ptr + offs, mask=mask, other=0.0)
        x_raw = (x_raw.to(tl.float32) + b.to(tl.float32)).to(x_raw.dtype)
    x = x_raw.to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    sum_sq = tl.sum(tl.sum(x * x, axis=1), axis=0)
    rstd = tl.math.rsqrt(sum_sq / (num_heads * HEAD_DIM) + eps)
    y = (x * rstd * w).to(x_raw.dtype).to(tl.float32)

    y1, y2 = tl.split(tl.reshape(y, (BLOCK_HEADS, half, 2)))
    cs = (tok % cos_rows) * stride_cs_tok + tl.arange(0, half)
    cos = tl.load(cos_ptr + cs).to(tl.float32)[None, :]
    sin = tl.load(sin_ptr + cs).to(tl.float32)[None, :]
    o1 = tl.fma(-y2, sin, y1 * cos).to(x_raw.dtype)
    o2 = tl.fma(y1, sin, y2 * cos).to(x_raw.dtype)
    out_2d = tl.reshape(tl.join(o1, o2), (BLOCK_HEADS, HEAD_DIM))

    peer = heads // HL
    h_loc = heads % HL
    in_g0 = h_loc < G0
    in_g1 = (h_loc >= G0) & (h_loc < G0 + G1)
    is_own = peer == RANK
    p64 = peer.to(tl.int64)

    s0_b = tl.where(is_q, qs0_ptr, ks0_ptr)
    o0_b = tl.where(is_q, oq0_ptr, ok0_ptr)
    s1_b = tl.where(is_q, qs1_ptr, ks1_ptr)
    o1_b = tl.where(is_q, oq1_ptr, ok1_ptr)
    s2_b = tl.where(is_q, qs2_ptr, ks2_ptr)
    o2_b = tl.where(is_q, oq2_ptr, ok2_ptr)

    p0 = tl.where(
        is_own,
        o0_b + tok * o0_t + h_loc * HEAD_DIM,
        s0_b + p64 * s0_p + tok * s0_t + h_loc * HEAD_DIM,
    )
    p1 = tl.where(
        is_own,
        o1_b + tok * o1_t + (h_loc - G0) * HEAD_DIM,
        s1_b + p64 * s1_p + tok * s1_t + (h_loc - G0) * HEAD_DIM,
    )
    p2 = tl.where(
        is_own,
        o2_b + tok * o2_t + (h_loc - G0 - G1) * HEAD_DIM,
        s2_b + p64 * s2_p + tok * s2_t + (h_loc - G0 - G1) * HEAD_DIM,
    )
    row_ptr = tl.where(in_g0, p0, tl.where(in_g1, p1, p2))
    tl.store(row_ptr[:, None] + d_offs[None, :], out_2d, mask=mask)


def rmsnorm_interleaved_rope_pack_sdma_qk_3g(
    q: torch.Tensor,
    k: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    eps: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
    qs0: torch.Tensor,
    ks0: torch.Tensor,
    oq0: torch.Tensor,
    ok0: torch.Tensor,
    qs1: torch.Tensor,
    ks1: torch.Tensor,
    oq1: torch.Tensor,
    ok1: torch.Tensor,
    qs2: torch.Tensor,
    ks2: torch.Tensor,
    oq2: torch.Tensor,
    ok2: torch.Tensor,
    *,
    world: int,
    rank: int,
    g0: int,
    g1: int,
    hl: int,
    head_size: int = 128,
    bias_q: torch.Tensor | None = None,
    bias_k: torch.Tensor | None = None,
) -> None:
    """Single-launch across-heads QK-RMSNorm (+ optional bias) + interleaved RoPE +
    direct 3-group SDMA send/local pack for Wan2.2."""
    s_local = q.shape[0]
    num_heads = world * hl
    g2 = hl - g0 - g1
    w0, w1, w2 = g0 * head_size, g1 * head_size, g2 * head_size
    qs0_3 = qs0.view(world, s_local, w0)
    ks0_3 = ks0.view(world, s_local, w0)
    oq0_2 = oq0.view(s_local, w0)
    ok0_2 = ok0.view(s_local, w0)
    qs1_3 = qs1.view(world, s_local, w1)
    ks1_3 = ks1.view(world, s_local, w1)
    oq1_2 = oq1.view(s_local, w1)
    ok1_2 = ok1.view(s_local, w1)
    qs2_3 = qs2.view(world, s_local, w2)
    ks2_3 = ks2.view(world, s_local, w2)
    oq2_2 = oq2.view(s_local, w2)
    ok2_2 = ok2.view(s_local, w2)
    has_bias = bias_q is not None and bias_k is not None
    block_heads = triton.next_power_of_2(num_heads)
    _rmsnorm_interleaved_rope_pack_sdma_qk_3g_kernel[(s_local, 2)](
        q,
        k,
        weight_q,
        weight_k,
        bias_q if has_bias else q,
        bias_k if has_bias else k,
        cos,
        sin,
        qs0_3,
        ks0_3,
        oq0_2,
        ok0_2,
        qs1_3,
        ks1_3,
        oq1_2,
        ok1_2,
        qs2_3,
        ks2_3,
        oq2_2,
        ok2_2,
        num_heads,
        cos.shape[0],
        q.stride(0),
        k.stride(0),
        cos.stride(0),
        qs0_3.stride(0),
        qs0_3.stride(1),
        oq0_2.stride(0),
        qs1_3.stride(0),
        qs1_3.stride(1),
        oq1_2.stride(0),
        qs2_3.stride(0),
        qs2_3.stride(1),
        oq2_2.stride(0),
        eps,
        RANK=rank,
        G0=g0,
        G1=g1,
        HL=hl,
        HEAD_DIM=head_size,
        BLOCK_HEADS=block_heads,
        HAS_BIAS=has_bias,
        num_warps=4,
    )


@triton.jit
def _pack_sdma_v_bias_kernel(
    v_ptr,
    bias_ptr,
    vs_ptr,
    own_v_ptr,
    s_local,
    stride_vt,
    stride_sp,
    stride_st,
    stride_ot,
    RANK: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    t0 = tl.program_id(0).to(tl.int64) * BLOCK_T
    peer = tl.program_id(1)
    toks = t0 + tl.arange(0, BLOCK_T)
    cols = tl.arange(0, BLOCK)
    mask = (toks[:, None] < s_local) & (cols[None, :] < WIDTH)
    src_col = peer * WIDTH + cols
    val = tl.load(
        v_ptr + toks[:, None] * stride_vt + src_col[None, :], mask=mask, other=0.0
    )
    if HAS_BIAS:
        b = tl.load(bias_ptr + src_col, mask=cols < WIDTH, other=0.0)
        val = (val.to(tl.float32) + b.to(tl.float32)[None, :]).to(val.dtype)
    if peer == RANK:
        tl.store(own_v_ptr + toks[:, None] * stride_ot + cols[None, :], val, mask=mask)
    else:
        p64 = peer.to(tl.int64)
        tl.store(
            vs_ptr + p64 * stride_sp + toks[:, None] * stride_st + cols[None, :],
            val,
            mask=mask,
        )


def pack_sdma_v_with_bias(
    v_in: torch.Tensor,
    v_send: torch.Tensor,
    own_v: torch.Tensor,
    *,
    world: int,
    rank: int,
    gh: int,
    head_dim: int = 128,
    bias_v: torch.Tensor | None = None,
) -> None:
    """Pack grouped V projection ``[s_local, world * gh * head_dim]`` (+ optional bias)
    directly into SDMA peer send buffer and local rank slot."""
    s_local = v_in.shape[0]
    width = gh * head_dim
    vs3 = v_send.view(world, s_local, width)
    ov2 = own_v.view(s_local, width)
    block_w = triton.next_power_of_2(width)
    block_t = 8 if block_w <= 256 else (4 if block_w <= 512 else 2)
    has_bias = bias_v is not None
    _pack_sdma_v_bias_kernel[(triton.cdiv(s_local, block_t), world)](
        v_in,
        bias_v if has_bias else v_in,
        vs3,
        ov2,
        s_local,
        v_in.stride(0),
        vs3.stride(0),
        vs3.stride(1),
        ov2.stride(0),
        RANK=rank,
        WIDTH=width,
        BLOCK=block_w,
        BLOCK_T=block_t,
        HAS_BIAS=has_bias,
        num_warps=4,
    )


@triton.jit
def _pack_sdma_v_2g_bias_kernel(
    v_ptr,
    bias_ptr,
    vs1_ptr,
    ov1_ptr,
    vs2_ptr,
    ov2_ptr,
    s_local,
    stride_vt,
    s1_p,
    s1_t,
    o1_t,
    s2_p,
    s2_t,
    o2_t,
    RANK: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    t0 = tl.program_id(0).to(tl.int64) * BLOCK_T
    peer = tl.program_id(1)
    is_g2 = tl.program_id(2) == 1
    toks = t0 + tl.arange(0, BLOCK_T)
    cols = tl.arange(0, BLOCK)
    width = tl.where(is_g2, W2, W1)
    mask = (toks[:, None] < s_local) & (cols[None, :] < width)
    w_tot = W1 + W2
    src_col = peer * w_tot + tl.where(is_g2, W1, 0) + cols
    val = tl.load(
        v_ptr + toks[:, None] * stride_vt + src_col[None, :], mask=mask, other=0.0
    )
    if HAS_BIAS:
        b = tl.load(bias_ptr + src_col, mask=cols < width, other=0.0)
        val = (val.to(tl.float32) + b.to(tl.float32)[None, :]).to(val.dtype)
    p64 = peer.to(tl.int64)
    if peer == RANK:
        dst = tl.where(
            is_g2, ov2_ptr + toks[:, None] * o2_t, ov1_ptr + toks[:, None] * o1_t
        )
        tl.store(dst + cols[None, :], val, mask=mask)
    else:
        dst = tl.where(
            is_g2,
            vs2_ptr + p64 * s2_p + toks[:, None] * s2_t,
            vs1_ptr + p64 * s1_p + toks[:, None] * s1_t,
        )
        tl.store(dst + cols[None, :], val, mask=mask)


def pack_sdma_v_2g_with_bias(
    v_in: torch.Tensor,
    vs1: torch.Tensor,
    ov1: torch.Tensor,
    vs2: torch.Tensor,
    ov2: torch.Tensor,
    *,
    world: int,
    rank: int,
    g1: int,
    g2: int,
    head_dim: int = 128,
    bias_v: torch.Tensor | None = None,
) -> None:
    """Pack combined V_rest ``[s_local, world * (g1 + g2) * head_dim]`` (+ optional bias)
    directly into SDMA group-1 and group-2 send/local buffers in one launch."""
    s_local = v_in.shape[0]
    w1, w2 = g1 * head_dim, g2 * head_dim
    vs1_3 = vs1.view(world, s_local, w1)
    ov1_2 = ov1.view(s_local, w1)
    vs2_3 = vs2.view(world, s_local, w2)
    ov2_2 = ov2.view(s_local, w2)
    block_w = triton.next_power_of_2(max(w1, w2))
    block_t = 4 if block_w <= 512 else (2 if block_w <= 1024 else 1)
    has_bias = bias_v is not None
    _pack_sdma_v_2g_bias_kernel[(triton.cdiv(s_local, block_t), world, 2)](
        v_in,
        bias_v if has_bias else v_in,
        vs1_3,
        ov1_2,
        vs2_3,
        ov2_2,
        s_local,
        v_in.stride(0),
        vs1_3.stride(0),
        vs1_3.stride(1),
        ov1_2.stride(0),
        vs2_3.stride(0),
        vs2_3.stride(1),
        ov2_2.stride(0),
        RANK=rank,
        W1=w1,
        W2=w2,
        BLOCK=block_w,
        BLOCK_T=block_t,
        HAS_BIAS=has_bias,
        num_warps=4,
    )


@triton.jit
def _merge_wan3g_sdma_out_kernel(
    recv_ptr,
    own_ptr,
    dst_ptr,
    s_local,
    r_p,
    r_t,
    o_t,
    d_t,
    RANK: tl.constexpr,
    DST_H0: tl.constexpr,
    DST_HL: tl.constexpr,
    WIDTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    t0 = tl.program_id(0).to(tl.int64) * BLOCK_T
    peer = tl.program_id(1)
    toks = t0 + tl.arange(0, BLOCK_T)
    cols = tl.arange(0, BLOCK)
    mask = (toks[:, None] < s_local) & (cols[None, :] < WIDTH)
    if peer == RANK:
        val = tl.load(
            own_ptr + toks[:, None] * o_t + cols[None, :], mask=mask, other=0.0
        )
    else:
        p64 = peer.to(tl.int64)
        val = tl.load(
            recv_ptr + p64 * r_p + toks[:, None] * r_t + cols[None, :],
            mask=mask,
            other=0.0,
        )
    dst_col = (peer * DST_HL + DST_H0) * HEAD_DIM + cols
    tl.store(
        dst_ptr + toks[:, None] * d_t + dst_col[None, :],
        val,
        mask=mask,
    )


def merge_wan3g_sdma_out_into(
    recv: torch.Tensor,
    own: torch.Tensor,
    dst: torch.Tensor,
    *,
    world: int,
    rank: int,
    dst_h0: int,
    dst_hl: int,
    head_dim: int = 128,
) -> None:
    """Zero-copy merge of peer SDMA return slices and local ``own`` into ``dst``."""
    s_local = own.shape[0]
    gh = own.shape[1]
    width = gh * head_dim
    r3 = recv.view(world, s_local, width)
    o2 = own.view(s_local, width)
    d2 = dst.view(s_local, world * dst_hl * head_dim)
    block_w = triton.next_power_of_2(width)
    block_t = 8 if block_w <= 256 else (4 if block_w <= 512 else 2)
    _merge_wan3g_sdma_out_kernel[(triton.cdiv(s_local, block_t), world)](
        r3,
        o2,
        d2,
        s_local,
        r3.stride(0),
        r3.stride(1),
        o2.stride(0),
        d2.stride(0),
        RANK=rank,
        DST_H0=dst_h0,
        DST_HL=dst_hl,
        WIDTH=width,
        HEAD_DIM=head_dim,
        BLOCK=block_w,
        BLOCK_T=block_t,
        num_warps=4,
    )
