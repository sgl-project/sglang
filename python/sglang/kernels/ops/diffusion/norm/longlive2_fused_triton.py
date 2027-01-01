# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernels for LongLive-2.0 causal Wan DiT blocks.

All kernels preserve FP32 LayerNorm, RMSNorm, per-frame modulation, and
interleaved 3D RoPE statistics while eliminating intermediate FP32 residual
allocations, table+modulation materialization, and KV-cache DtoD copies.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore


@triton.jit
def _longlive2_ln_modulate_kernel(
    x_ptr,
    table_ptr,
    temb_ptr,
    out_ptr,
    seq_len,
    frame_seqlen,
    num_frames,
    dim: tl.constexpr,
    eps,
    block_d: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // seq_len
    s = row % seq_len
    f = s // frame_seqlen
    col = tl.arange(0, block_d)
    mask = col < dim

    x = tl.load(x_ptr + row * dim + col, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / dim
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / dim
    normed = diff * tl.rsqrt(var + eps)

    temb_base = (b * num_frames + f) * (6 * dim)
    shift = tl.load(table_ptr + col, mask=mask, other=0.0).to(tl.float32) + tl.load(
        temb_ptr + temb_base + col, mask=mask, other=0.0
    ).to(tl.float32)
    scale = tl.load(table_ptr + dim + col, mask=mask, other=0.0).to(
        tl.float32
    ) + tl.load(temb_ptr + temb_base + dim + col, mask=mask, other=0.0).to(tl.float32)

    out = normed * (1.0 + scale) + shift
    tl.store(out_ptr + row * dim + col, out.to(out_ptr.dtype.element_ty), mask=mask)


def longlive2_ln_modulate(
    x: torch.Tensor,
    table: torch.Tensor,
    temb: torch.Tensor,
    *,
    num_frames: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute per-frame ``LN(x) * (1 + scale) + shift``."""
    batch, seq_len, dim = x.shape
    frame_seqlen = seq_len // num_frames
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    block_d = triton.next_power_of_2(dim)
    num_warps = 4 if block_d <= 1024 else 8
    _longlive2_ln_modulate_kernel[(batch * seq_len,)](
        x.contiguous(),
        table.contiguous(),
        temb.contiguous(),
        out,
        seq_len,
        frame_seqlen,
        num_frames,
        dim=dim,
        eps=float(eps),
        block_d=block_d,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _longlive2_qkv_rmsnorm_rope_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    wq_ptr,
    wk_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_dst_ptr,
    v_dst_ptr,
    seq_len,
    dst_seq_len,
    dst_offset,
    dim: tl.constexpr,
    half_dim: tl.constexpr,
    half_hd: tl.constexpr,
    eps,
    copy_v: tl.constexpr,
    block_d: tl.constexpr,
    block_half: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    kind = tl.program_id(1)
    b = row // seq_len
    s = row % seq_len

    col = tl.arange(0, block_d)
    mask = col < dim

    if kind == 2:
        if copy_v:
            v = tl.load(v_ptr + row * dim + col, mask=mask, other=0.0)
            dst_row = b * dst_seq_len + dst_offset + s
            tl.store(v_dst_ptr + dst_row * dim + col, v, mask=mask)
        return

    if kind == 0:
        x = tl.load(q_ptr + row * dim + col, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(wq_ptr + col, mask=mask, other=1.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / dim + eps)
        y = (x * inv_rms * w).to(q_ptr.dtype.element_ty).to(tl.float32)
        even, odd = tl.split(tl.reshape(y, (block_half, 2)))
        pair = tl.arange(0, block_half)
        pmask = pair < half_dim
        cs_off = s * half_hd + (pair % half_hd)
        c = tl.load(cos_ptr + cs_off, mask=pmask, other=1.0).to(tl.float32)
        sn = tl.load(sin_ptr + cs_off, mask=pmask, other=0.0).to(tl.float32)
        rot = tl.reshape(tl.join(even * c - odd * sn, even * sn + odd * c), (block_d,))
        tl.store(
            q_out_ptr + row * dim + col,
            rot.to(q_out_ptr.dtype.element_ty),
            mask=mask,
        )
        return

    # kind == 1: K RMSNorm + interleaved RoPE written directly into k_dst
    x = tl.load(k_ptr + row * dim + col, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(wk_ptr + col, mask=mask, other=1.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / dim + eps)
    y = (x * inv_rms * w).to(k_ptr.dtype.element_ty).to(tl.float32)
    even, odd = tl.split(tl.reshape(y, (block_half, 2)))
    pair = tl.arange(0, block_half)
    pmask = pair < half_dim
    cs_off = s * half_hd + (pair % half_hd)
    c = tl.load(cos_ptr + cs_off, mask=pmask, other=1.0).to(tl.float32)
    sn = tl.load(sin_ptr + cs_off, mask=pmask, other=0.0).to(tl.float32)
    rot = tl.reshape(tl.join(even * c - odd * sn, even * sn + odd * c), (block_d,))
    dst_row = b * dst_seq_len + dst_offset + s
    tl.store(
        k_dst_ptr + dst_row * dim + col,
        rot.to(k_dst_ptr.dtype.element_ty),
        mask=mask,
    )


def longlive2_qkv_rmsnorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    eps: float = 1e-6,
    k_dst: torch.Tensor | None = None,
    v_dst: torch.Tensor | None = None,
    dst_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch Q/K RMSNorm + interleaved 3D RoPE (+ optional direct KV-cache write)."""
    batch, seq_len, dim = q.shape
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    q_out = torch.empty(
        (batch, seq_len, num_heads, head_dim), dtype=q.dtype, device=q.device
    )
    copy_v = k_dst is not None and v_dst is not None
    if not copy_v:
        k_out = torch.empty(
            (batch, seq_len, num_heads, head_dim), dtype=k.dtype, device=k.device
        )
        v_out = v_c.view(batch, seq_len, num_heads, head_dim)
        dst_seq_len = seq_len
        off = 0
        grid_kinds = 2
    else:
        k_out = k_dst
        v_out = v_dst
        dst_seq_len = k_dst.shape[1]
        off = dst_offset
        grid_kinds = 3

    block_d = triton.next_power_of_2(dim)
    block_half = block_d // 2
    num_warps = 4 if block_d <= 1024 else 8

    _longlive2_qkv_rmsnorm_rope_kernel[(batch * seq_len, grid_kinds)](
        q_c,
        k_c,
        v_c,
        w_q.contiguous(),
        w_k.contiguous(),
        cos.contiguous(),
        sin.contiguous(),
        q_out,
        k_out,
        v_out,
        seq_len,
        dst_seq_len,
        off,
        dim=dim,
        half_dim=dim // 2,
        half_hd=head_dim // 2,
        eps=float(eps),
        copy_v=copy_v,
        block_d=block_d,
        block_half=block_half,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return q_out, k_out, v_out


@triton.jit
def _longlive2_sa_res_gate_affine_ln_kernel(
    x_ptr,
    sa_out_ptr,
    table_ptr,
    temb_ptr,
    norm_w_ptr,
    norm_b_ptr,
    norm_out_ptr,
    x_out_ptr,
    seq_len,
    frame_seqlen,
    num_frames,
    dim: tl.constexpr,
    eps,
    block_d: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // seq_len
    s = row % seq_len
    f = s // frame_seqlen
    col = tl.arange(0, block_d)
    mask = col < dim

    x = tl.load(x_ptr + row * dim + col, mask=mask, other=0.0).to(tl.float32)
    sa = tl.load(sa_out_ptr + row * dim + col, mask=mask, other=0.0).to(tl.float32)
    gate_off = 2 * dim + col
    temb_base = (b * num_frames + f) * (6 * dim)
    gate = tl.load(table_ptr + gate_off, mask=mask, other=0.0).to(tl.float32) + tl.load(
        temb_ptr + temb_base + gate_off, mask=mask, other=0.0
    ).to(tl.float32)

    res = x + gate * sa
    tl.store(x_out_ptr + row * dim + col, res.to(x_out_ptr.dtype.element_ty), mask=mask)

    mean = tl.sum(res, axis=0) / dim
    diff = tl.where(mask, res - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / dim
    normed = diff * tl.rsqrt(var + eps)
    w = tl.load(norm_w_ptr + col, mask=mask, other=1.0).to(tl.float32)
    bias = tl.load(norm_b_ptr + col, mask=mask, other=0.0).to(tl.float32)
    out = normed * w + bias
    tl.store(
        norm_out_ptr + row * dim + col,
        out.to(norm_out_ptr.dtype.element_ty),
        mask=mask,
    )


def longlive2_sa_res_gate_affine_ln(
    x: torch.Tensor,
    sa_out: torch.Tensor,
    table: torch.Tensor,
    temb: torch.Tensor,
    norm_w: torch.Tensor,
    norm_b: torch.Tensor,
    *,
    num_frames: int,
    eps: float = 1e-6,
    inplace_x: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse per-frame ``res = x + gate * sa_out`` and affine ``LayerNorm(res)``."""
    batch, seq_len, dim = x.shape
    frame_seqlen = seq_len // num_frames
    x_c = x.contiguous()
    norm_out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    x_out = (
        x_c
        if (inplace_x and x_c.data_ptr() == x.data_ptr())
        else torch.empty(x.shape, dtype=x.dtype, device=x.device)
    )
    block_d = triton.next_power_of_2(dim)
    num_warps = 4 if block_d <= 1024 else 8
    _longlive2_sa_res_gate_affine_ln_kernel[(batch * seq_len,)](
        x_c,
        sa_out.contiguous(),
        table.contiguous(),
        temb.contiguous(),
        norm_w.contiguous(),
        norm_b.contiguous(),
        norm_out,
        x_out,
        seq_len,
        frame_seqlen,
        num_frames,
        dim=dim,
        eps=float(eps),
        block_d=block_d,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return norm_out, x_out


@triton.jit
def _longlive2_ca_res_ln_modulate_kernel(
    x_ptr,
    ca_out_ptr,
    table_ptr,
    temb_ptr,
    norm_out_ptr,
    x_out_ptr,
    seq_len,
    frame_seqlen,
    num_frames,
    dim: tl.constexpr,
    eps,
    block_d: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // seq_len
    s = row % seq_len
    f = s // frame_seqlen
    col = tl.arange(0, block_d)
    mask = col < dim

    x = tl.load(x_ptr + row * dim + col, mask=mask, other=0.0).to(tl.float32)
    ca = tl.load(ca_out_ptr + row * dim + col, mask=mask, other=0.0).to(tl.float32)
    res = x + ca
    tl.store(x_out_ptr + row * dim + col, res.to(x_out_ptr.dtype.element_ty), mask=mask)

    mean = tl.sum(res, axis=0) / dim
    diff = tl.where(mask, res - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / dim
    normed = diff * tl.rsqrt(var + eps)

    temb_base = (b * num_frames + f) * (6 * dim)
    c_shift = tl.load(table_ptr + 3 * dim + col, mask=mask, other=0.0).to(
        tl.float32
    ) + tl.load(temb_ptr + temb_base + 3 * dim + col, mask=mask, other=0.0).to(
        tl.float32
    )
    c_scale = tl.load(table_ptr + 4 * dim + col, mask=mask, other=0.0).to(
        tl.float32
    ) + tl.load(temb_ptr + temb_base + 4 * dim + col, mask=mask, other=0.0).to(
        tl.float32
    )
    out = normed * (1.0 + c_scale) + c_shift
    tl.store(
        norm_out_ptr + row * dim + col,
        out.to(norm_out_ptr.dtype.element_ty),
        mask=mask,
    )


def longlive2_ca_res_ln_modulate(
    x: torch.Tensor,
    ca_out: torch.Tensor,
    table: torch.Tensor,
    temb: torch.Tensor,
    *,
    num_frames: int,
    eps: float = 1e-6,
    inplace_x: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse ``res = x + ca_out`` and per-frame FFN ``LN(res) * (1 + c_scale) + c_shift``."""
    batch, seq_len, dim = x.shape
    frame_seqlen = seq_len // num_frames
    x_c = x.contiguous()
    norm_out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    x_out = (
        x_c
        if (inplace_x and x_c.data_ptr() == x.data_ptr())
        else torch.empty(x.shape, dtype=x.dtype, device=x.device)
    )
    block_d = triton.next_power_of_2(dim)
    num_warps = 4 if block_d <= 1024 else 8
    _longlive2_ca_res_ln_modulate_kernel[(batch * seq_len,)](
        x_c,
        ca_out.contiguous(),
        table.contiguous(),
        temb.contiguous(),
        norm_out,
        x_out,
        seq_len,
        frame_seqlen,
        num_frames,
        dim=dim,
        eps=float(eps),
        block_d=block_d,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return norm_out, x_out


@triton.jit
def _longlive2_res_gate_ln_modulate_kernel(
    x_ptr,
    ffn_out_ptr,
    prev_table_ptr,
    temb_ptr,
    next_table_ptr,
    x_out_ptr,
    norm_out_ptr,
    seq_len,
    frame_seqlen,
    num_frames,
    dim: tl.constexpr,
    eps,
    block_d: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // seq_len
    s = row % seq_len
    f = s // frame_seqlen
    col = tl.arange(0, block_d)
    mask = col < dim
    temb_base = (b * num_frames + f) * (6 * dim)

    x = tl.load(x_ptr + row * dim + col, mask=mask, other=0.0).to(tl.float32)
    ffn = tl.load(ffn_out_ptr + row * dim + col, mask=mask, other=0.0).to(tl.float32)
    c_gate = tl.load(prev_table_ptr + 5 * dim + col, mask=mask, other=0.0).to(
        tl.float32
    ) + tl.load(temb_ptr + temb_base + 5 * dim + col, mask=mask, other=0.0).to(
        tl.float32
    )
    x_new_typed = (x + c_gate * ffn).to(x_out_ptr.dtype.element_ty)
    tl.store(x_out_ptr + row * dim + col, x_new_typed, mask=mask)

    xf = x_new_typed.to(tl.float32)
    mean = tl.sum(xf, axis=0) / dim
    diff = tl.where(mask, xf - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / dim
    normed = diff * tl.rsqrt(var + eps)

    shift = tl.load(next_table_ptr + col, mask=mask, other=0.0).to(
        tl.float32
    ) + tl.load(temb_ptr + temb_base + col, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(next_table_ptr + dim + col, mask=mask, other=0.0).to(
        tl.float32
    ) + tl.load(temb_ptr + temb_base + dim + col, mask=mask, other=0.0).to(tl.float32)
    out = normed * (1.0 + scale) + shift
    tl.store(
        norm_out_ptr + row * dim + col,
        out.to(norm_out_ptr.dtype.element_ty),
        mask=mask,
    )


def longlive2_res_gate_ln_modulate(
    x: torch.Tensor,
    ffn_out: torch.Tensor,
    prev_table: torch.Tensor,
    temb: torch.Tensor,
    next_table: torch.Tensor,
    *,
    num_frames: int,
    eps: float = 1e-6,
    inplace_x: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-block fusion: ``x = x + c_gate * ffn_out`` + next block ``norm1``."""
    batch, seq_len, dim = x.shape
    frame_seqlen = seq_len // num_frames
    x_c = x.contiguous()
    x_out = (
        x_c
        if (inplace_x and x_c.data_ptr() == x.data_ptr())
        else torch.empty(x.shape, dtype=x.dtype, device=x.device)
    )
    norm_out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    block_d = triton.next_power_of_2(dim)
    num_warps = 4 if block_d <= 1024 else 8
    _longlive2_res_gate_ln_modulate_kernel[(batch * seq_len,)](
        x_c,
        ffn_out.contiguous(),
        prev_table.contiguous(),
        temb.contiguous(),
        next_table.contiguous(),
        x_out,
        norm_out,
        seq_len,
        frame_seqlen,
        num_frames,
        dim=dim,
        eps=float(eps),
        block_d=block_d,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return x_out, norm_out


@triton.jit
def _longlive2_res_gate_ln_modulate_final_kernel(
    x_ptr,
    ffn_out_ptr,
    prev_table_ptr,
    temb_ptr,
    final_table_ptr,
    final_temb_ptr,
    out_ptr,
    seq_len,
    frame_seqlen,
    num_frames,
    dim: tl.constexpr,
    eps,
    block_d: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // seq_len
    s = row % seq_len
    f = s // frame_seqlen
    col = tl.arange(0, block_d)
    mask = col < dim
    temb_base = (b * num_frames + f) * (6 * dim)

    x = tl.load(x_ptr + row * dim + col, mask=mask, other=0.0).to(tl.float32)
    ffn = tl.load(ffn_out_ptr + row * dim + col, mask=mask, other=0.0).to(tl.float32)
    c_gate = tl.load(prev_table_ptr + 5 * dim + col, mask=mask, other=0.0).to(
        tl.float32
    ) + tl.load(temb_ptr + temb_base + 5 * dim + col, mask=mask, other=0.0).to(
        tl.float32
    )
    xf = (x + c_gate * ffn).to(out_ptr.dtype.element_ty).to(tl.float32)

    mean = tl.sum(xf, axis=0) / dim
    diff = tl.where(mask, xf - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / dim
    normed = diff * tl.rsqrt(var + eps)

    ft_base = (b * num_frames + f) * dim
    t_val = tl.load(final_temb_ptr + ft_base + col, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(final_table_ptr + col, mask=mask, other=0.0).to(tl.float32) + t_val
    scale = (
        tl.load(final_table_ptr + dim + col, mask=mask, other=0.0).to(tl.float32)
        + t_val
    )
    out = normed * (1.0 + scale) + shift
    tl.store(out_ptr + row * dim + col, out.to(out_ptr.dtype.element_ty), mask=mask)


def longlive2_res_gate_ln_modulate_final(
    x: torch.Tensor,
    ffn_out: torch.Tensor,
    prev_table: torch.Tensor,
    temb: torch.Tensor,
    final_table: torch.Tensor,
    final_temb: torch.Tensor,
    *,
    num_frames: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fuse last block FFN residual and per-frame final ``norm_out``."""
    batch, seq_len, dim = x.shape
    frame_seqlen = seq_len // num_frames
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    block_d = triton.next_power_of_2(dim)
    num_warps = 4 if block_d <= 1024 else 8
    _longlive2_res_gate_ln_modulate_final_kernel[(batch * seq_len,)](
        x.contiguous(),
        ffn_out.contiguous(),
        prev_table.contiguous(),
        temb.contiguous(),
        final_table.contiguous(),
        final_temb.contiguous(),
        out,
        seq_len,
        frame_seqlen,
        num_frames,
        dim=dim,
        eps=float(eps),
        block_d=block_d,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return out


__all__ = [
    "longlive2_ca_res_ln_modulate",
    "longlive2_ln_modulate",
    "longlive2_qkv_rmsnorm_rope",
    "longlive2_res_gate_ln_modulate",
    "longlive2_res_gate_ln_modulate_final",
    "longlive2_sa_res_gate_affine_ln",
]
