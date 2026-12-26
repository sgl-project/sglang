# SPDX-License-Identifier: Apache-2.0
"""Fused single-pass Triton kernels for LingBot-World DiT blocks.

All kernels perform reductions, per-frame AdaLN modulation, camera conditioning,
and rotary projections in FP32 and write back in BF16/FP16, removing intermediate
BF16 round-trips, strided QKV copies, and redundant HBM passes while matching or
improving FP64-oracle accuracy relative to the eager reference path.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_MAX_FUSED_DIM = 8192


@triton.jit
def _lingbot_qkv_rmsnorm_interleaved_rope_kernel(
    QKV_PTR,
    WQ_PTR,
    WK_PTR,
    CS_PTR,
    Q_OUT_PTR,
    K_OUT_PTR,
    V_OUT_PTR,
    S,
    D: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    eps,
    HEADS_PER_TILE: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)  # 0=Q, 1=K, 2=V
    s = row % S
    base_in = row * (3 * D) + part * D
    base_out = row * D

    if part == 2:
        TILE_V: tl.constexpr = 1024
        for start in tl.static_range(0, D, TILE_V):
            cols = start + tl.arange(0, TILE_V)
            mask = cols < D
            v = tl.load(QKV_PTR + base_in + cols, mask=mask)
            tl.store(V_OUT_PTR + base_out + cols, v, mask=mask)
        return

    W_PTR = WQ_PTR if part == 0 else WK_PTR
    OUT_PTR = Q_OUT_PTR if part == 0 else K_OUT_PTR

    TILE_D: tl.constexpr = HEADS_PER_TILE * HEAD_DIM
    sum_sq = tl.zeros([TILE_D], dtype=tl.float32)
    for start in tl.static_range(0, D, TILE_D):
        cols = start + tl.arange(0, TILE_D)
        x = tl.load(QKV_PTR + base_in + cols).to(tl.float32)
        sum_sq += x * x
    rstd = tl.rsqrt(tl.sum(sum_sq, axis=0) / D + eps)

    half_idx = tl.arange(0, HALF_DIM)
    cs_base = s * HEAD_DIM
    cos = tl.load(CS_PTR + cs_base + half_idx)
    sin = tl.load(CS_PTR + cs_base + HALF_DIM + half_idx)

    head_offs = tl.arange(0, HEADS_PER_TILE)[:, None] * HEAD_DIM
    even_offs = 2 * half_idx[None, :]
    odd_offs = even_offs + 1
    for start in tl.static_range(0, D, TILE_D):
        ce = start + head_offs + even_offs
        co = start + head_offs + odd_offs
        xe = tl.load(QKV_PTR + base_in + ce).to(tl.float32)
        xo = tl.load(QKV_PTR + base_in + co).to(tl.float32)
        we = tl.load(W_PTR + ce).to(tl.float32)
        wo = tl.load(W_PTR + co).to(tl.float32)
        ye = (xe * rstd) * we
        yo = (xo * rstd) * wo
        oute = ye * cos[None, :] - yo * sin[None, :]
        outo = ye * sin[None, :] + yo * cos[None, :]
        tl.store(OUT_PTR + base_out + ce, oute.to(OUT_PTR.dtype.element_ty))
        tl.store(OUT_PTR + base_out + co, outo.to(OUT_PTR.dtype.element_ty))


@triton.jit
def _lingbot_sa_cam_layernorm_kernel(
    H_PTR,
    ATTN_PTR,
    GATE_PTR,
    CAM_SCALE_PTR,
    CAM_SHIFT_PTR,
    W_PTR,
    B_PTR,
    H_OUT_PTR,
    NORM_OUT_PTR,
    S,
    F_FRAMES,
    TOKENS_PER_FRAME,
    D: tl.constexpr,
    eps,
    HAS_CAM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // S
    s = row % S
    f = s // TOKENS_PER_FRAME
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    off = row * D + cols
    g_off = (b * F_FRAMES + f) * D + cols

    h = tl.load(H_PTR + off, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(ATTN_PTR + off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(GATE_PTR + g_off, mask=mask, other=0.0).to(tl.float32)
    res_f = h + g * a

    res_bf = res_f.to(H_OUT_PTR.dtype.element_ty)
    if HAS_CAM:
        cs_bf = tl.load(CAM_SCALE_PTR + off, mask=mask, other=0.0)
        ch_bf = tl.load(CAM_SHIFT_PTR + off, mask=mask, other=0.0)
        one_p_cs = (1.0 + cs_bf.to(tl.float32)).to(H_OUT_PTR.dtype.element_ty)
        prod = (one_p_cs.to(tl.float32) * res_bf.to(tl.float32)).to(
            H_OUT_PTR.dtype.element_ty
        )
        res_bf = (prod.to(tl.float32) + ch_bf.to(tl.float32)).to(
            H_OUT_PTR.dtype.element_ty
        )

    tl.store(H_OUT_PTR + off, res_bf, mask=mask)
    res_f = res_bf.to(tl.float32)

    mean = tl.sum(res_f, axis=0) / D
    diff = tl.where(mask, res_f - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    rstd = tl.rsqrt(var + eps)
    w = tl.load(W_PTR + cols, mask=mask, other=1.0).to(tl.float32)
    bi = tl.load(B_PTR + cols, mask=mask, other=0.0).to(tl.float32)
    y = (res_f - mean) * rstd * w + bi
    tl.store(NORM_OUT_PTR + off, y.to(NORM_OUT_PTR.dtype.element_ty), mask=mask)


@triton.jit
def _lingbot_frame_res_ln_ss_kernel(
    RES_PTR,
    X_PTR,
    GATE_PTR,
    SCALE_PTR,
    SHIFT_PTR,
    RES_OUT_PTR,
    NORM_OUT_PTR,
    S,
    F_FRAMES,
    TOKENS_PER_FRAME,
    D: tl.constexpr,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    HAS_GATE: tl.constexpr,
    WRITE_RES_OUT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // S
    s = row % S
    f = s // TOKENS_PER_FRAME
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    off = row * D + cols
    f_off = (b * F_FRAMES + f) * D + cols

    if HAS_RESIDUAL:
        r = tl.load(RES_PTR + off, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X_PTR + off, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE:
            g = tl.load(GATE_PTR + f_off, mask=mask, other=0.0).to(tl.float32)
            res_f = r + g * x
        else:
            res_f = r + x
        if WRITE_RES_OUT:
            tl.store(
                RES_OUT_PTR + off, res_f.to(RES_OUT_PTR.dtype.element_ty), mask=mask
            )
    else:
        res_f = tl.load(RES_PTR + off, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(res_f, axis=0) / D
    diff = tl.where(mask, res_f - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    rstd = tl.rsqrt(var + eps)
    sc = tl.load(SCALE_PTR + f_off, mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(SHIFT_PTR + f_off, mask=mask, other=0.0).to(tl.float32)
    y = (res_f - mean) * rstd * (1.0 + sc) + sh
    tl.store(NORM_OUT_PTR + off, y.to(NORM_OUT_PTR.dtype.element_ty), mask=mask)


def _heads_per_tile(num_heads: int, head_dim: int) -> int:
    max_heads = max(1, 1024 // head_dim)
    hpt = 1
    while (hpt * 2) <= max_heads and (num_heads % (hpt * 2)) == 0:
        hpt *= 2
    return hpt


def can_use_lingbot_qkv_rmsnorm_rope(
    qkv: torch.Tensor,
    norm_q_weight: torch.Tensor,
    norm_k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    head_dim: int,
) -> bool:
    """Whether ``lingbot_qkv_rmsnorm_interleaved_rope`` supports ``qkv`` [B, S, 3*D]."""
    if cos_sin_cache is None or not qkv.is_cuda or qkv.ndim != 3 or qkv.numel() == 0:
        return False
    _, s, d3 = qkv.shape
    if d3 % 3 != 0:
        return False
    d = d3 // 3
    return (
        qkv.dtype in _SUPPORTED_DTYPES
        and qkv.is_contiguous()
        and norm_q_weight.is_cuda
        and norm_k_weight.is_cuda
        and norm_q_weight.shape == (d,)
        and norm_k_weight.shape == (d,)
        and head_dim >= 2
        and (head_dim & (head_dim - 1)) == 0
        and d % head_dim == 0
        and cos_sin_cache.is_cuda
        and cos_sin_cache.dtype == torch.float32
        and cos_sin_cache.ndim == 2
        and cos_sin_cache.shape == (s, head_dim)
        and cos_sin_cache.is_contiguous()
    )


def lingbot_qkv_rmsnorm_interleaved_rope(
    qkv: torch.Tensor,
    norm_q_weight: torch.Tensor,
    norm_k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV unpack + global RMSNorm(D) + interleaved RoPE for Q, K and contiguous V.

    Returns contiguous ``(q, k, v)`` each of shape ``[B, S, num_heads, head_dim]``.
    """
    b, s, d3 = qkv.shape
    d = d3 // 3
    num_heads = d // head_dim
    q_out = torch.empty((b, s, num_heads, head_dim), device=qkv.device, dtype=qkv.dtype)
    k_out = torch.empty((b, s, num_heads, head_dim), device=qkv.device, dtype=qkv.dtype)
    v_out = torch.empty((b, s, num_heads, head_dim), device=qkv.device, dtype=qkv.dtype)
    hpt = _heads_per_tile(num_heads, head_dim)
    _lingbot_qkv_rmsnorm_interleaved_rope_kernel[(b * s, 3)](
        qkv,
        norm_q_weight.contiguous(),
        norm_k_weight.contiguous(),
        cos_sin_cache,
        q_out,
        k_out,
        v_out,
        s,
        D=d,
        HEAD_DIM=head_dim,
        HALF_DIM=head_dim // 2,
        eps=float(eps),
        HEADS_PER_TILE=hpt,
        num_warps=4,
    )
    return q_out, k_out, v_out


def can_use_lingbot_frame_norm(
    hidden_states: torch.Tensor,
    num_frames: int,
) -> bool:
    """Whether LingBot frame-modulated Triton norm/residual kernels support ``hidden_states``."""
    return (
        hidden_states.is_cuda
        and hidden_states.ndim == 3
        and hidden_states.numel() > 0
        and hidden_states.dtype in _SUPPORTED_DTYPES
        and 0 < hidden_states.shape[-1] <= _MAX_FUSED_DIM
        and num_frames > 0
        and hidden_states.shape[1] % num_frames == 0
    )


def lingbot_self_attn_cam_layernorm(
    hidden_states: torch.Tensor,
    attn_output: torch.Tensor,
    gate_msa: torch.Tensor,
    cam_scale: torch.Tensor | None,
    cam_shift: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse ``h = (hidden_states + gate_msa * attn_output) * (1 + cam_scale) + cam_shift``
    and affine ``LayerNorm(h, weight, bias, eps)`` in one FP32-compute pass.

    Returns ``(norm_out, h_out)``.
    """
    h = hidden_states.contiguous()
    a = attn_output.contiguous()
    b, s, d = h.shape
    g = gate_msa.contiguous()
    num_frames = g.shape[1] if g.ndim == 4 else 1
    if g.ndim == 3 and g.shape == (1, 1, d) and b > 1:
        g = g.expand(b, 1, d).contiguous()
    elif g.ndim == 4 and g.shape[0] == 1 and b > 1:
        g = g.expand(b, num_frames, 1, d).contiguous()
    tokens_per_frame = s // num_frames

    has_cam = cam_scale is not None and cam_shift is not None
    cs = cam_scale.contiguous() if has_cam else h
    ch = cam_shift.contiguous() if has_cam else h

    h_out = torch.empty_like(h)
    norm_out = torch.empty_like(h)
    block_d = triton.next_power_of_2(d)
    num_warps = 8 if block_d >= 4096 else 4

    _lingbot_sa_cam_layernorm_kernel[(b * s,)](
        h,
        a,
        g,
        cs,
        ch,
        weight.contiguous(),
        bias.contiguous(),
        h_out,
        norm_out,
        s,
        num_frames,
        tokens_per_frame,
        D=d,
        eps=float(eps),
        HAS_CAM=has_cam,
        BLOCK_D=block_d,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return norm_out, h_out


def lingbot_frame_residual_layernorm_scale_shift(
    residual: torch.Tensor,
    x: torch.Tensor | None,
    gate: torch.Tensor | None,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
    *,
    return_residual: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fuse optional per-frame gated residual ``res = residual + gate * x`` with
    per-frame AdaLN ``LayerNorm(res) * (1 + scale) + shift`` in one FP32-compute pass.

    Returns ``(norm_out, res_out)`` (``res_out`` is ``None`` when ``not return_residual``
    or ``x is None``).
    """
    r = residual.contiguous()
    b, s, d = r.shape
    sc = scale.contiguous()
    sh = shift.contiguous()
    num_frames = sc.shape[1] if sc.ndim == 4 else 1
    if sc.ndim == 3 and sc.shape[0] == 1 and b > 1:
        sc = sc.expand(b, 1, d).contiguous()
        sh = sh.expand(b, 1, d).contiguous()
    elif sc.ndim == 4 and sc.shape[0] == 1 and b > 1:
        sc = sc.expand(b, num_frames, 1, d).contiguous()
        sh = sh.expand(b, num_frames, 1, d).contiguous()
    tokens_per_frame = s // num_frames

    has_residual = x is not None
    x_c = x.contiguous() if has_residual else r
    has_gate = has_residual and gate is not None
    if has_gate:
        g_c = gate.contiguous()
        if g_c.ndim == 3 and g_c.shape[0] == 1 and b > 1:
            g_c = g_c.expand(b, 1, d).contiguous()
        elif g_c.ndim == 4 and g_c.shape[0] == 1 and b > 1:
            g_c = g_c.expand(b, num_frames, 1, d).contiguous()
    else:
        g_c = r

    write_res = has_residual and return_residual
    res_out = torch.empty_like(r) if write_res else None
    norm_out = torch.empty_like(r)
    block_d = triton.next_power_of_2(d)
    num_warps = 8 if block_d >= 4096 else 4

    _lingbot_frame_res_ln_ss_kernel[(b * s,)](
        r,
        x_c,
        g_c,
        sc,
        sh,
        res_out if res_out is not None else r,
        norm_out,
        s,
        num_frames,
        tokens_per_frame,
        D=d,
        eps=float(eps),
        HAS_RESIDUAL=has_residual,
        HAS_GATE=has_gate,
        WRITE_RES_OUT=write_res,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return norm_out, res_out


__all__ = [
    "can_use_lingbot_frame_norm",
    "can_use_lingbot_qkv_rmsnorm_rope",
    "lingbot_frame_residual_layernorm_scale_shift",
    "lingbot_qkv_rmsnorm_interleaved_rope",
    "lingbot_self_attn_cam_layernorm",
]
