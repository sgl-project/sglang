# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernels for SANA-Video 2.0 DiT blocks.

Covers the six dominant memory-bound / layout-overhead hot paths in
``SanaVideo2Transformer3DModel``:

1. ``sana_video2_block_attn_residual``: 2-pass FP32 depth RMSNorm + softmax
   weighted reduction over grouped residual states without materializing a
   separate ``keys`` buffer.
2. ``sana_video2_linear_qkv_prep``: fused full-channel Q/K RMSNorm +
   interleaved RoPE + sigmoid beta gating + ``[B, H, T, HD]`` layout for
   ``GatedLinearAttention``.
3. ``sana_video2_linear_out_norm_gate``: fused double-precision-split
   ``Q @ (KV_hi + KV_lo)`` (BF16/FP16 Tensor Core matmul with FP32
   accumulation, eliminating the large ``[B, H, T, HD]`` FP32 intermediate) +
   ``ChannelRMSNorm`` + transpose + ``sigmoid(gate)`` multiplication.
4. ``sana_video2_softmax_qkv_prep``: fused full-channel Q/K RMSNorm +
   interleaved RoPE + ``[B, T, H, HD]`` or ``[B, H, T, HD]`` layout for
   ``GatedSoftmaxAttention``.
5. ``sana_video2_mul_sigmoid_gate`` / ``sana_video2_silu_mul``: fused
   elementwise gating activations.
6. ``sana_video2_gate_residual`` / ``sana_video2_add_gated`` /
   ``sana_video2_add3``: fused AdaLN gate and residual updates.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _block_attn_residual_kernel(
    vals_ptr,
    partial_ptr,
    proj_ptr,
    out_ptr,
    stride_v_n,
    M_total,
    N_STORED: tl.constexpr,
    HAS_PARTIAL: tl.constexpr,
    N_PAD: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    M_i64 = tl.full([], M_total, tl.int64)
    if row >= M_i64:
        return

    stride_n_i64 = tl.full([], stride_v_n, tl.int64)
    dim_i64 = tl.full([], DIM, tl.int64)
    inv_dim: tl.constexpr = 1.0 / DIM
    N_TOT: tl.constexpr = N_STORED + (1 if HAS_PARTIAL else 0)

    n_idx = tl.arange(0, N_PAD)
    n_mask = n_idx < N_TOT
    n_offs = n_idx[:, None].to(tl.int64) * stride_n_i64
    row_base = row * dim_i64

    sum_sq = tl.zeros([N_PAD], dtype=tl.float32)
    dot_wv = tl.zeros([N_PAD], dtype=tl.float32)

    for d0 in tl.static_range(0, DIM, BLOCK_D):
        cols = d0 + tl.arange(0, BLOCK_D)
        d_mask = cols < DIM
        w = tl.load(proj_ptr + cols, mask=d_mask, other=0.0).to(tl.float32)
        base_stored = vals_ptr + n_offs + row_base + cols[None, :]
        if HAS_PARTIAL:
            is_part = n_idx == N_STORED
            ptrs = tl.where(
                is_part[:, None],
                partial_ptr + row_base + cols[None, :],
                base_stored,
            )
        else:
            ptrs = base_stored
        v = tl.load(ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(
            tl.float32
        )
        sum_sq += tl.sum(v * v, axis=1)
        dot_wv += tl.sum(v * w[None, :], axis=1)

    rrms = tl.rsqrt(sum_sq * inv_dim + 1e-6)
    logits = tl.where(n_mask, dot_wv * rrms, -float("inf"))
    m_val = tl.max(logits, axis=0)
    exps = tl.where(n_mask, tl.exp(logits - m_val), 0.0)
    probs = exps / tl.sum(exps, axis=0)

    out_dtype = out_ptr.dtype.element_ty
    for d0 in tl.static_range(0, DIM, BLOCK_D):
        cols = d0 + tl.arange(0, BLOCK_D)
        d_mask = cols < DIM
        base_stored = vals_ptr + n_offs + row_base + cols[None, :]
        if HAS_PARTIAL:
            is_part = n_idx == N_STORED
            ptrs = tl.where(
                is_part[:, None],
                partial_ptr + row_base + cols[None, :],
                base_stored,
            )
        else:
            ptrs = base_stored
        v = tl.load(ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(
            tl.float32
        )
        acc = tl.sum(probs[:, None] * v, axis=0)
        tl.store(out_ptr + row_base + cols, acc.to(out_dtype), mask=d_mask)


def sana_video2_block_attn_residual(
    values: torch.Tensor,
    proj_weight: torch.Tensor,
    active_count: int,
    partial: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused grouped depth attention residual without a materialized ``keys`` buffer."""
    has_partial = partial is not None
    source_count = active_count + (1 if has_partial else 0)
    if source_count == 1:
        return values[0]
    if source_count > 16:
        raise ValueError(
            f"sana_video2_block_attn_residual supports source_count <= 16, got {source_count}"
        )

    batch, tokens, dim = values.shape[1], values.shape[2], values.shape[3]
    m_total = batch * tokens
    out = torch.empty((batch, tokens, dim), device=values.device, dtype=values.dtype)
    if m_total == 0:
        return out

    n_pad = (
        2
        if source_count <= 2
        else (4 if source_count <= 4 else (8 if source_count <= 8 else 16))
    )
    block_d = 1024 if dim >= 1024 else max(16, triton.next_power_of_2(dim))
    proj_c = proj_weight.reshape(-1).contiguous()
    partial_c = partial.contiguous() if has_partial else values
    stride_v_n = values.stride(0)

    _block_attn_residual_kernel[(m_total,)](
        values,
        partial_c,
        proj_c,
        out,
        stride_v_n,
        m_total,
        N_STORED=active_count,
        HAS_PARTIAL=has_partial,
        N_PAD=n_pad,
        DIM=dim,
        BLOCK_D=block_d,
        num_warps=2,
    )
    return out


@triton.jit
def _linear_qkv_prep_kernel(
    qkv_ptr,
    qw_ptr,
    kw_ptr,
    beta_ptr,
    cos_ptr,
    sin_ptr,
    qo_ptr,
    ko_ptr,
    vo_ptr,
    T,
    eps,
    DIM: tl.constexpr,
    HEADS: tl.constexpr,
    HD: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_QNORM: tl.constexpr,
    HAS_KNORM: tl.constexpr,
    HAS_ROPE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    T_i64 = tl.full([], T, tl.int64)
    b = row // T_i64
    t = row - b * T_i64
    dim_i64 = tl.full([], DIM, tl.int64)
    hd_i64 = tl.full([], HD, tl.int64)
    heads_i64 = tl.full([], HEADS, tl.int64)
    qkv_base = row * (3 * dim_i64)
    inv_dim: tl.constexpr = 1.0 / DIM
    act_dtype = qo_ptr.dtype.element_ty

    q_rrms = tl.full([], 1.0, tl.float32)
    k_rrms = tl.full([], 1.0, tl.float32)
    if HAS_QNORM or HAS_KNORM:
        q_ss = tl.zeros([], dtype=tl.float32)
        k_ss = tl.zeros([], dtype=tl.float32)
        for d0 in tl.static_range(0, DIM, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            d_mask = cols < DIM
            if HAS_QNORM:
                qv = tl.load(qkv_ptr + qkv_base + cols, mask=d_mask, other=0.0).to(
                    tl.float32
                )
                q_ss += tl.sum(qv * qv, axis=0)
            if HAS_KNORM:
                kv = tl.load(
                    qkv_ptr + qkv_base + dim_i64 + cols, mask=d_mask, other=0.0
                ).to(tl.float32)
                k_ss += tl.sum(kv * kv, axis=0)
        if HAS_QNORM:
            q_rrms = tl.rsqrt(q_ss * inv_dim + eps)
        if HAS_KNORM:
            k_rrms = tl.rsqrt(k_ss * inv_dim + eps)

    half_hd: tl.constexpr = HD // 2
    p_idx = tl.arange(0, half_hd)
    if HAS_ROPE:
        cos_v = tl.load(cos_ptr + t * half_hd + p_idx).to(tl.float32)
        sin_v = tl.load(sin_ptr + t * half_hd + p_idx).to(tl.float32)

    even_off = 2 * p_idx
    odd_off = 2 * p_idx + 1
    out_b_off = b * heads_i64 * T_i64 * hd_i64 + t * hd_i64
    out_h_stride = T_i64 * hd_i64

    for h in tl.static_range(0, HEADS):
        h_off = h * HD
        qe = tl.load(qkv_ptr + qkv_base + h_off + even_off).to(tl.float32)
        qo_ = tl.load(qkv_ptr + qkv_base + h_off + odd_off).to(tl.float32)
        if HAS_QNORM:
            qwe = tl.load(qw_ptr + h_off + even_off).to(tl.float32)
            qwo = tl.load(qw_ptr + h_off + odd_off).to(tl.float32)
            qe = (qe * q_rrms * qwe).to(act_dtype).to(tl.float32)
            qo_ = (qo_ * q_rrms * qwo).to(act_dtype).to(tl.float32)
        if HAS_ROPE:
            rqe = (qe * cos_v - qo_ * sin_v).to(act_dtype)
            rqo = (qe * sin_v + qo_ * cos_v).to(act_dtype)
        else:
            rqe = qe.to(act_dtype)
            rqo = qo_.to(act_dtype)

        ke = tl.load(qkv_ptr + qkv_base + dim_i64 + h_off + even_off).to(tl.float32)
        ko_ = tl.load(qkv_ptr + qkv_base + dim_i64 + h_off + odd_off).to(tl.float32)
        if HAS_KNORM:
            kwe = tl.load(kw_ptr + h_off + even_off).to(tl.float32)
            kwo = tl.load(kw_ptr + h_off + odd_off).to(tl.float32)
            ke = (ke * k_rrms * kwe).to(act_dtype).to(tl.float32)
            ko_ = (ko_ * k_rrms * kwo).to(act_dtype).to(tl.float32)
        if HAS_ROPE:
            rke_f = (ke * cos_v - ko_ * sin_v).to(act_dtype).to(tl.float32)
            rko_f = (ke * sin_v + ko_ * cos_v).to(act_dtype).to(tl.float32)
        else:
            rke_f = ke
            rko_f = ko_

        beta_v = (
            tl.sigmoid(tl.load(beta_ptr + row * heads_i64 + h).to(tl.float32))
            .to(act_dtype)
            .to(tl.float32)
        )
        rke = (rke_f * beta_v).to(act_dtype)
        rko = (rko_f * beta_v).to(act_dtype)

        ve = tl.load(qkv_ptr + qkv_base + 2 * dim_i64 + h_off + even_off)
        vo_ = tl.load(qkv_ptr + qkv_base + 2 * dim_i64 + h_off + odd_off)

        dst = out_b_off + h * out_h_stride
        tl.store(qo_ptr + dst + even_off, rqe)
        tl.store(qo_ptr + dst + odd_off, rqo)
        tl.store(ko_ptr + dst + even_off, rke)
        tl.store(ko_ptr + dst + odd_off, rko)
        tl.store(vo_ptr + dst + even_off, ve)
        tl.store(vo_ptr + dst + odd_off, vo_)


def sana_video2_linear_qkv_prep(
    qkv: torch.Tensor,
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor | None,
    beta: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    num_heads: int,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Q/K RMSNorm + RoPE + beta gating + ``[B, H, T, HD]`` layout."""
    batch, tokens, three_dim = qkv.shape
    dim = three_dim // 3
    head_dim = dim // num_heads
    qkv_c = qkv.contiguous()
    beta_c = beta.contiguous()
    qo = torch.empty(
        (batch, num_heads, tokens, head_dim), device=qkv.device, dtype=qkv.dtype
    )
    ko = torch.empty_like(qo)
    vo = torch.empty_like(qo)
    m_total = batch * tokens
    if m_total == 0:
        return qo, ko, vo

    has_qnorm = q_weight is not None
    has_knorm = k_weight is not None
    has_rope = cos is not None and sin is not None
    qw_c = q_weight.contiguous() if has_qnorm else qkv_c
    kw_c = k_weight.contiguous() if has_knorm else qkv_c
    cos_c = cos.contiguous() if has_rope else qkv_c
    sin_c = sin.contiguous() if has_rope else qkv_c
    block_d = 1024 if dim >= 1024 else max(16, triton.next_power_of_2(dim))

    _linear_qkv_prep_kernel[(m_total,)](
        qkv_c,
        qw_c,
        kw_c,
        beta_c,
        cos_c,
        sin_c,
        qo,
        ko,
        vo,
        tokens,
        eps,
        DIM=dim,
        HEADS=num_heads,
        HD=head_dim,
        BLOCK_D=block_d,
        HAS_QNORM=has_qnorm,
        HAS_KNORM=has_knorm,
        HAS_ROPE=has_rope,
        num_warps=2,
    )
    return qo, ko, vo


@triton.jit
def _linear_out_norm_gate_kernel(
    qo_ptr,
    kv_hi_ptr,
    kv_lo_ptr,
    ow_ptr,
    gate_ptr,
    res_ptr,
    T,
    eps,
    HEADS: tl.constexpr,
    HD: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    T_i64 = tl.full([], T, tl.int64)
    heads_i64 = tl.full([], HEADS, tl.int64)
    hd_i64 = tl.full([], HD, tl.int64)
    dim_i64 = heads_i64 * hd_i64
    act_dtype = res_ptr.dtype.element_ty

    b = pid_bh // heads_i64
    h = pid_bh - b * heads_i64
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T_i64
    d_offs = tl.arange(0, HD)

    q_ptrs = (
        qo_ptr + pid_bh * T_i64 * hd_i64 + t_offs[:, None] * hd_i64 + d_offs[None, :]
    )
    q_tile = tl.load(q_ptrs, mask=t_mask[:, None], other=0.0)

    kv_base = pid_bh * hd_i64 * hd_i64
    kv_ptrs = d_offs[:, None] * hd_i64 + d_offs[None, :]
    kv_hi = tl.load(kv_hi_ptr + kv_base + kv_ptrs)
    kv_lo = tl.load(kv_lo_ptr + kv_base + kv_ptrs)

    acc = tl.dot(q_tile, kv_hi, out_dtype=tl.float32)
    acc = tl.dot(q_tile, kv_lo, acc=acc, out_dtype=tl.float32)

    ov = acc.to(act_dtype).to(tl.float32)
    inv_hd: tl.constexpr = 1.0 / HD
    rrms = tl.rsqrt(tl.sum(ov * ov, axis=1)[:, None] * inv_hd + eps)
    ow = tl.load(ow_ptr + d_offs).to(tl.float32)[None, :]
    on = (ov * rrms * ow).to(act_dtype).to(tl.float32)

    out_ptrs = (b * T_i64 + t_offs[:, None]) * dim_i64 + h * hd_i64 + d_offs[None, :]
    gv = tl.load(gate_ptr + out_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
    g_sig = tl.sigmoid(gv)
    tl.store(res_ptr + out_ptrs, (on * g_sig).to(act_dtype), mask=t_mask[:, None])


def sana_video2_linear_out_norm_gate(
    qo: torch.Tensor,
    kv_t: torch.Tensor,
    o_weight: torch.Tensor,
    gate: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Fused ``Q @ (KV_hi + KV_lo)`` + ``ChannelRMSNorm`` + ``* sigmoid(gate)``."""
    batch, num_heads, tokens, head_dim = qo.shape
    dim = num_heads * head_dim
    res = torch.empty((batch, tokens, dim), device=qo.device, dtype=qo.dtype)
    if batch * tokens == 0:
        return res

    kv_hi = kv_t.to(qo.dtype).contiguous()
    kv_lo = (kv_t - kv_hi.float()).to(qo.dtype).contiguous()
    block_t = 128
    _linear_out_norm_gate_kernel[(triton.cdiv(tokens, block_t), batch * num_heads)](
        qo.contiguous(),
        kv_hi,
        kv_lo,
        o_weight.contiguous(),
        gate.contiguous(),
        res,
        tokens,
        eps,
        HEADS=num_heads,
        HD=head_dim,
        BLOCK_T=block_t,
        num_warps=8,
        num_stages=2,
    )
    return res


@triton.jit
def _softmax_qkv_prep_kernel(
    qkv_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    qo_ptr,
    ko_ptr,
    vo_ptr,
    T,
    eps,
    DIM: tl.constexpr,
    HEADS: tl.constexpr,
    HD: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_QNORM: tl.constexpr,
    HAS_KNORM: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    LAYOUT_BSHD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    T_i64 = tl.full([], T, tl.int64)
    b = row // T_i64
    t = row - b * T_i64
    dim_i64 = tl.full([], DIM, tl.int64)
    hd_i64 = tl.full([], HD, tl.int64)
    heads_i64 = tl.full([], HEADS, tl.int64)
    qkv_base = row * (3 * dim_i64)
    inv_dim: tl.constexpr = 1.0 / DIM
    act_dtype = qo_ptr.dtype.element_ty

    q_rrms = tl.full([], 1.0, tl.float32)
    k_rrms = tl.full([], 1.0, tl.float32)
    if HAS_QNORM or HAS_KNORM:
        q_ss = tl.zeros([], dtype=tl.float32)
        k_ss = tl.zeros([], dtype=tl.float32)
        for d0 in tl.static_range(0, DIM, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            d_mask = cols < DIM
            if HAS_QNORM:
                qv = tl.load(qkv_ptr + qkv_base + cols, mask=d_mask, other=0.0).to(
                    tl.float32
                )
                q_ss += tl.sum(qv * qv, axis=0)
            if HAS_KNORM:
                kv = tl.load(
                    qkv_ptr + qkv_base + dim_i64 + cols, mask=d_mask, other=0.0
                ).to(tl.float32)
                k_ss += tl.sum(kv * kv, axis=0)
        if HAS_QNORM:
            q_rrms = tl.rsqrt(q_ss * inv_dim + eps)
        if HAS_KNORM:
            k_rrms = tl.rsqrt(k_ss * inv_dim + eps)

    half_hd: tl.constexpr = HD // 2
    p_idx = tl.arange(0, half_hd)
    if HAS_ROPE:
        cos_v = tl.load(cos_ptr + t * half_hd + p_idx).to(tl.float32)
        sin_v = tl.load(sin_ptr + t * half_hd + p_idx).to(tl.float32)

    even_off = 2 * p_idx
    odd_off = 2 * p_idx + 1
    if LAYOUT_BSHD:
        out_b_off = row * dim_i64
        out_h_stride = hd_i64
    else:
        out_b_off = b * heads_i64 * T_i64 * hd_i64 + t * hd_i64
        out_h_stride = T_i64 * hd_i64

    for h in tl.static_range(0, HEADS):
        h_off = h * HD
        qe = tl.load(qkv_ptr + qkv_base + h_off + even_off).to(tl.float32)
        qo_ = tl.load(qkv_ptr + qkv_base + h_off + odd_off).to(tl.float32)
        if HAS_QNORM:
            qwe = tl.load(qw_ptr + h_off + even_off).to(tl.float32)
            qwo = tl.load(qw_ptr + h_off + odd_off).to(tl.float32)
            qe = (qe * q_rrms * qwe).to(act_dtype).to(tl.float32)
            qo_ = (qo_ * q_rrms * qwo).to(act_dtype).to(tl.float32)
        if HAS_ROPE:
            rqe = (qe * cos_v - qo_ * sin_v).to(act_dtype)
            rqo = (qe * sin_v + qo_ * cos_v).to(act_dtype)
        else:
            rqe = qe.to(act_dtype)
            rqo = qo_.to(act_dtype)

        ke = tl.load(qkv_ptr + qkv_base + dim_i64 + h_off + even_off).to(tl.float32)
        ko_ = tl.load(qkv_ptr + qkv_base + dim_i64 + h_off + odd_off).to(tl.float32)
        if HAS_KNORM:
            kwe = tl.load(kw_ptr + h_off + even_off).to(tl.float32)
            kwo = tl.load(kw_ptr + h_off + odd_off).to(tl.float32)
            ke = (ke * k_rrms * kwe).to(act_dtype).to(tl.float32)
            ko_ = (ko_ * k_rrms * kwo).to(act_dtype).to(tl.float32)
        if HAS_ROPE:
            rke = (ke * cos_v - ko_ * sin_v).to(act_dtype)
            rko = (ke * sin_v + ko_ * cos_v).to(act_dtype)
        else:
            rke = ke.to(act_dtype)
            rko = ko_.to(act_dtype)

        ve = tl.load(qkv_ptr + qkv_base + 2 * dim_i64 + h_off + even_off)
        vo_ = tl.load(qkv_ptr + qkv_base + 2 * dim_i64 + h_off + odd_off)

        dst = out_b_off + h * out_h_stride
        tl.store(qo_ptr + dst + even_off, rqe)
        tl.store(qo_ptr + dst + odd_off, rqo)
        tl.store(ko_ptr + dst + even_off, rke)
        tl.store(ko_ptr + dst + odd_off, rko)
        tl.store(vo_ptr + dst + even_off, ve)
        tl.store(vo_ptr + dst + odd_off, vo_)


def sana_video2_softmax_qkv_prep(
    qkv: torch.Tensor,
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    num_heads: int,
    eps: float = 1e-5,
    layout_bshd: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Q/K RMSNorm + RoPE + ``[B, T, H, HD]`` or ``[B, H, T, HD]`` layout."""
    batch, tokens, three_dim = qkv.shape
    dim = three_dim // 3
    head_dim = dim // num_heads
    qkv_c = qkv.contiguous()
    shape = (
        (batch, tokens, num_heads, head_dim)
        if layout_bshd
        else (batch, num_heads, tokens, head_dim)
    )
    qo = torch.empty(shape, device=qkv.device, dtype=qkv.dtype)
    ko = torch.empty_like(qo)
    vo = torch.empty_like(qo)
    m_total = batch * tokens
    if m_total == 0:
        return qo, ko, vo

    has_qnorm = q_weight is not None
    has_knorm = k_weight is not None
    has_rope = cos is not None and sin is not None
    qw_c = q_weight.contiguous() if has_qnorm else qkv_c
    kw_c = k_weight.contiguous() if has_knorm else qkv_c
    cos_c = cos.contiguous() if has_rope else qkv_c
    sin_c = sin.contiguous() if has_rope else qkv_c
    block_d = 1024 if dim >= 1024 else max(16, triton.next_power_of_2(dim))

    _softmax_qkv_prep_kernel[(m_total,)](
        qkv_c,
        qw_c,
        kw_c,
        cos_c,
        sin_c,
        qo,
        ko,
        vo,
        tokens,
        eps,
        DIM=dim,
        HEADS=num_heads,
        HD=head_dim,
        BLOCK_D=block_d,
        HAS_QNORM=has_qnorm,
        HAS_KNORM=has_knorm,
        HAS_ROPE=has_rope,
        LAYOUT_BSHD=layout_bshd,
        num_warps=2,
    )
    return qo, ko, vo


@triton.jit
def _mul_sigmoid_gate_kernel(x_ptr, g_ptr, o_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    n_i64 = tl.full([], n_elements, tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_i64
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    gv = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = xv * tl.sigmoid(gv)
    tl.store(o_ptr + offs, out.to(o_ptr.dtype.element_ty), mask=mask)


def sana_video2_mul_sigmoid_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Fused ``x * sigmoid(gate)``."""
    x_c = x.contiguous()
    g_c = gate.contiguous()
    out = torch.empty_like(x_c)
    n = x_c.numel()
    if n == 0:
        return out
    block = 2048
    _mul_sigmoid_gate_kernel[(triton.cdiv(n, block),)](
        x_c, g_c, out, n, BLOCK=block, num_warps=8
    )
    return out


@triton.jit
def _silu_mul_kernel(g_ptr, u_ptr, o_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    n_i64 = tl.full([], n_elements, tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_i64
    gv = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    uv = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = (gv * tl.sigmoid(gv)) * uv
    tl.store(o_ptr + offs, out.to(o_ptr.dtype.element_ty), mask=mask)


def sana_video2_silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused ``silu(gate) * up`` for two-projection SwiGLU."""
    g_c = gate.contiguous()
    u_c = up.contiguous()
    out = torch.empty_like(g_c)
    n = g_c.numel()
    if n == 0:
        return out
    block = 2048
    _silu_mul_kernel[(triton.cdiv(n, block),)](
        g_c, u_c, out, n, BLOCK=block, num_warps=8
    )
    return out


@triton.jit
def _gate_residual_kernel(
    x_ptr,
    a_ptr,
    g_ptr,
    d_ptr,
    xd_ptr,
    tokens_per_group,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tpg_i64 = tl.full([], tokens_per_group, tl.int64)
    dim_i64 = tl.full([], DIM, tl.int64)
    grp = row // tpg_i64
    base = row * dim_i64
    g_base = grp * dim_i64
    act_dtype = d_ptr.dtype.element_ty

    for d0 in tl.static_range(0, DIM, BLOCK_D):
        cols = d0 + tl.arange(0, BLOCK_D)
        d_mask = cols < DIM
        xv = tl.load(x_ptr + base + cols, mask=d_mask, other=0.0).to(tl.float32)
        av = tl.load(a_ptr + base + cols, mask=d_mask, other=0.0).to(tl.float32)
        gv = tl.load(g_ptr + g_base + cols, mask=d_mask, other=0.0).to(tl.float32)
        dv = (gv * av).to(act_dtype)
        xdv = (xv + dv.to(tl.float32)).to(act_dtype)
        tl.store(d_ptr + base + cols, dv, mask=d_mask)
        tl.store(xd_ptr + base + cols, xdv, mask=d_mask)


def sana_video2_gate_residual(
    x: torch.Tensor,
    attn_out: torch.Tensor,
    gate: torch.Tensor,
    tokens_per_group: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``delta = gate * attn_out`` and ``x + delta`` in one pass."""
    x_c = x.contiguous()
    a_c = attn_out.contiguous()
    g_c = gate.reshape(-1, x_c.shape[-1]).contiguous()
    delta = torch.empty_like(x_c)
    x_plus_delta = torch.empty_like(x_c)
    m_total = x_c.shape[0] * x_c.shape[1]
    if m_total == 0:
        return delta, x_plus_delta
    dim = x_c.shape[-1]
    block_d = 512 if dim >= 512 else max(16, triton.next_power_of_2(dim))
    _gate_residual_kernel[(m_total,)](
        x_c,
        a_c,
        g_c,
        delta,
        x_plus_delta,
        tokens_per_group,
        DIM=dim,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return delta, x_plus_delta


@triton.jit
def _add_gated_kernel(
    r_ptr,
    a_ptr,
    g_ptr,
    o_ptr,
    tokens_per_group,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tpg_i64 = tl.full([], tokens_per_group, tl.int64)
    dim_i64 = tl.full([], DIM, tl.int64)
    grp = row // tpg_i64
    base = row * dim_i64
    g_base = grp * dim_i64
    act_dtype = o_ptr.dtype.element_ty

    for d0 in tl.static_range(0, DIM, BLOCK_D):
        cols = d0 + tl.arange(0, BLOCK_D)
        d_mask = cols < DIM
        rv = tl.load(r_ptr + base + cols, mask=d_mask, other=0.0).to(tl.float32)
        av = tl.load(a_ptr + base + cols, mask=d_mask, other=0.0).to(tl.float32)
        gv = tl.load(g_ptr + g_base + cols, mask=d_mask, other=0.0).to(tl.float32)
        dv = (gv * av).to(act_dtype).to(tl.float32)
        tl.store(o_ptr + base + cols, (rv + dv).to(act_dtype), mask=d_mask)


def sana_video2_add_gated(
    residual: torch.Tensor,
    delta: torch.Tensor,
    gate: torch.Tensor,
    tokens_per_group: int,
) -> torch.Tensor:
    """Fused ``residual + (gate * delta)``."""
    r_c = residual.contiguous()
    d_c = delta.contiguous()
    g_c = gate.reshape(-1, r_c.shape[-1]).contiguous()
    out = torch.empty_like(r_c)
    m_total = r_c.shape[0] * r_c.shape[1]
    if m_total == 0:
        return out
    dim = r_c.shape[-1]
    block_d = 512 if dim >= 512 else max(16, triton.next_power_of_2(dim))
    _add_gated_kernel[(m_total,)](
        r_c,
        d_c,
        g_c,
        out,
        tokens_per_group,
        DIM=dim,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


@triton.jit
def _add3_kernel(a_ptr, b_ptr, c_ptr, o_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    n_i64 = tl.full([], n_elements, tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_i64
    act_dtype = o_ptr.dtype.element_ty
    av = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    bv = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    cv = tl.load(c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    bc = (bv + cv).to(act_dtype).to(tl.float32)
    tl.store(o_ptr + offs, (av + bc).to(act_dtype), mask=mask)


def sana_video2_add3(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Fused ``a + (b + c)``."""
    a_c = a.contiguous()
    b_c = b.contiguous()
    c_c = c.contiguous()
    out = torch.empty_like(a_c)
    n = a_c.numel()
    if n == 0:
        return out
    block = 2048
    _add3_kernel[(triton.cdiv(n, block),)](
        a_c, b_c, c_c, out, n, BLOCK=block, num_warps=8
    )
    return out
