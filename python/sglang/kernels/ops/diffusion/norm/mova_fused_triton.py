# SPDX-License-Identifier: Apache-2.0
"""Fused single-pass Triton kernels for MOVA dual-tower DiT and bridge blocks.

All kernels compute reductions, modulation, and rotary projections in FP32 and
write back in the activation dtype (BF16/FP16), eliminating intermediate BF16
round-trips and redundant HBM passes while matching or improving FP64-oracle
accuracy relative to the eager PyTorch reference path.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_MAX_FUSED_DIM = 8192


@triton.jit
def _mova_gated_residual_layernorm_kernel(
    RES_PTR,
    X_PTR,
    GATE_PTR,
    W_PTR,
    B_PTR,
    SCALE_PTR,
    SHIFT_PTR,
    RES_OUT_PTR,
    Y_PTR,
    S,
    D: tl.constexpr,
    eps,
    gate_scalar,
    GATE_MODE: tl.constexpr,  # 0=scalar(gate_scalar), 1=tensor[1], 2=tensor[B,1,D], 3=tensor[B,S,D]
    HAS_AFFINE: tl.constexpr,
    HAS_SCALE_SHIFT: tl.constexpr,
    SS_BROADCAST_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // S
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    off = row * D + cols

    r = tl.load(RES_PTR + off, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X_PTR + off, mask=mask, other=0.0).to(tl.float32)

    if GATE_MODE == 0:
        res_f = r + gate_scalar * x
    elif GATE_MODE == 1:
        g = tl.load(GATE_PTR).to(tl.float32)
        res_f = r + g * x
    elif GATE_MODE == 2:
        g = tl.load(GATE_PTR + b * D + cols, mask=mask, other=0.0).to(tl.float32)
        res_f = r + g * x
    else:
        g = tl.load(GATE_PTR + off, mask=mask, other=0.0).to(tl.float32)
        res_f = r + g * x

    tl.store(RES_OUT_PTR + off, res_f.to(RES_OUT_PTR.dtype.element_ty), mask=mask)

    mean = tl.sum(res_f, axis=0) / D
    diff = tl.where(mask, res_f - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    rstd = tl.rsqrt(var + eps)
    y = (res_f - mean) * rstd

    if HAS_AFFINE:
        w = tl.load(W_PTR + cols, mask=mask, other=1.0).to(tl.float32)
        bi = tl.load(B_PTR + cols, mask=mask, other=0.0).to(tl.float32)
        y = y * w + bi

    if HAS_SCALE_SHIFT:
        ss_off = b * D + cols if SS_BROADCAST_S else off
        sc = tl.load(SCALE_PTR + ss_off, mask=mask, other=0.0).to(tl.float32)
        sh = tl.load(SHIFT_PTR + ss_off, mask=mask, other=0.0).to(tl.float32)
        y = y * (1.0 + sc) + sh

    tl.store(Y_PTR + off, y.to(Y_PTR.dtype.element_ty), mask=mask)


@triton.jit
def _mova_rmsnorm_neox_rope_inplace_kernel(
    X_PTR,
    W_PTR,
    CS_PTR,
    S,
    D: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    eps,
    HEADS_PER_TILE: tl.constexpr,
):
    row = tl.program_id(0)
    s = row % S
    row_off = row * D

    TILE_D: tl.constexpr = HEADS_PER_TILE * HEAD_DIM
    sum_sq = tl.zeros([TILE_D], dtype=tl.float32)
    for start in tl.static_range(0, D, TILE_D):
        cols = start + tl.arange(0, TILE_D)
        x = tl.load(X_PTR + row_off + cols).to(tl.float32)
        sum_sq += x * x
    rstd = tl.rsqrt(tl.sum(sum_sq, axis=0) / D + eps)

    half_idx = tl.arange(0, HALF_DIM)
    cs_base = s * HEAD_DIM
    cos = tl.load(CS_PTR + cs_base + half_idx)
    sin = tl.load(CS_PTR + cs_base + HALF_DIM + half_idx)

    head_offs = tl.arange(0, HEADS_PER_TILE)[:, None] * HEAD_DIM
    for start in tl.static_range(0, D, TILE_D):
        c0 = start + head_offs + half_idx[None, :]
        c1 = c0 + HALF_DIM
        x0 = tl.load(X_PTR + row_off + c0).to(tl.float32)
        x1 = tl.load(X_PTR + row_off + c1).to(tl.float32)
        w0 = tl.load(W_PTR + c0).to(tl.float32)
        w1 = tl.load(W_PTR + c1).to(tl.float32)
        y0 = (x0 * rstd) * w0
        y1 = (x1 * rstd) * w1
        out0 = y0 * cos[None, :] - y1 * sin[None, :]
        out1 = y1 * cos[None, :] + y0 * sin[None, :]
        tl.store(X_PTR + row_off + c0, out0.to(X_PTR.dtype.element_ty))
        tl.store(X_PTR + row_off + c1, out1.to(X_PTR.dtype.element_ty))


@triton.jit
def _mova_mul_add_kernel(
    RES_PTR,
    X_PTR,
    GATE_PTR,
    OUT_PTR,
    S,
    D: tl.constexpr,
    GATE_BROADCAST_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // S
    row_off = row * D
    for start in tl.static_range(0, D, BLOCK_D):
        cols = start + tl.arange(0, BLOCK_D)
        mask = cols < D
        off = row_off + cols
        r = tl.load(RES_PTR + off, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X_PTR + off, mask=mask, other=0.0).to(tl.float32)
        g_off = b * D + cols if GATE_BROADCAST_S else off
        g = tl.load(GATE_PTR + g_off, mask=mask, other=0.0).to(tl.float32)
        out = r + g * x
        tl.store(OUT_PTR + off, out.to(OUT_PTR.dtype.element_ty), mask=mask)


def can_use_mova_fused_norm(
    residual: torch.Tensor,
    x: torch.Tensor,
) -> bool:
    """Whether ``mova_gated_residual_layernorm`` supports ``residual`` and ``x``."""
    return (
        residual.is_cuda
        and x.is_cuda
        and residual.ndim == 3
        and x.shape == residual.shape
        and residual.dtype in _SUPPORTED_DTYPES
        and x.dtype == residual.dtype
        and residual.shape[-1] > 0
        and residual.shape[-1] <= _MAX_FUSED_DIM
        and residual.numel() > 0
    )


def mova_gated_residual_layernorm(
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor | float | int | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    scale: torch.Tensor | None,
    shift: torch.Tensor | None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``res_out = residual + gate * x`` and LayerNorm (affine and/or
    AdaLN scale/shift) of ``res_out`` in one FP32-compute pass.

    Returns ``(norm_out, res_out)``.
    """
    residual = residual.contiguous()
    x = x.contiguous()
    B, S, D = x.shape

    gate_scalar = 1.0
    if gate is None:
        gate_mode = 0
        gate_ptr = residual
    elif isinstance(gate, (int, float)):
        gate_mode = 0
        gate_scalar = float(gate)
        gate_ptr = residual
    else:
        gate_c = gate.contiguous()
        if gate_c.numel() == 1:
            gate_mode = 1
            gate_ptr = gate_c
        elif gate_c.ndim == 3 and gate_c.shape == (B, 1, D):
            gate_mode = 2
            gate_ptr = gate_c
        elif gate_c.ndim == 2 and gate_c.shape == (B, D):
            gate_mode = 2
            gate_ptr = gate_c
        elif gate_c.ndim == 3 and gate_c.shape == (B, S, D):
            gate_mode = 3
            gate_ptr = gate_c
        elif gate_c.ndim == 3 and gate_c.shape == (1, 1, D):
            gate_mode = 2
            gate_ptr = gate_c.expand(B, 1, D).contiguous()
        else:
            raise ValueError(
                f"Unsupported gate shape {tuple(gate_c.shape)} for x shape {(B, S, D)}"
            )

    has_affine = weight is not None and bias is not None
    w_ptr = weight.contiguous() if has_affine else residual
    b_ptr = bias.contiguous() if has_affine else residual

    has_scale_shift = scale is not None and shift is not None
    if has_scale_shift:
        sc_c = scale.contiguous()
        sh_c = shift.contiguous()
        if sc_c.ndim == 2 and sc_c.shape == (B, D):
            ss_broadcast_s = True
        elif sc_c.ndim == 3 and sc_c.shape == (B, 1, D):
            ss_broadcast_s = True
        elif sc_c.ndim == 3 and sc_c.shape == (B, S, D):
            ss_broadcast_s = False
        elif sc_c.ndim == 3 and sc_c.shape == (1, 1, D):
            ss_broadcast_s = True
            sc_c = sc_c.expand(B, 1, D).contiguous()
            sh_c = sh_c.expand(B, 1, D).contiguous()
        else:
            raise ValueError(
                f"Unsupported scale/shift shape {tuple(sc_c.shape)} for x shape {(B, S, D)}"
            )
    else:
        ss_broadcast_s = True
        sc_c = residual
        sh_c = residual

    res_out = torch.empty_like(x)
    y_out = torch.empty_like(x)
    block_d = triton.next_power_of_2(D)
    num_warps = 8 if block_d >= 4096 else 4

    _mova_gated_residual_layernorm_kernel[(B * S,)](
        residual,
        x,
        gate_ptr,
        w_ptr,
        b_ptr,
        sc_c,
        sh_c,
        res_out,
        y_out,
        S,
        D=D,
        eps=float(eps),
        gate_scalar=gate_scalar,
        GATE_MODE=gate_mode,
        HAS_AFFINE=has_affine,
        HAS_SCALE_SHIFT=has_scale_shift,
        SS_BROADCAST_S=ss_broadcast_s,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return y_out, res_out


def _neox_heads_per_tile(num_heads: int, head_dim: int) -> int:
    max_heads = max(1, 1024 // head_dim)
    hpt = 1
    while (hpt * 2) <= max_heads and (num_heads % (hpt * 2)) == 0:
        hpt *= 2
    return hpt


def can_use_mova_rmsnorm_neox_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    head_dim: int,
) -> bool:
    """Whether ``mova_rmsnorm_neox_rope_`` supports ``x`` [B, S, D]."""
    if cos_sin_cache is None or not x.is_cuda or x.ndim != 3 or x.numel() == 0:
        return False
    _, s, d = x.shape
    return (
        x.dtype in _SUPPORTED_DTYPES
        and x.is_contiguous()
        and weight.is_cuda
        and weight.shape == (d,)
        and head_dim >= 2
        and (head_dim & (head_dim - 1)) == 0
        and d % head_dim == 0
        and cos_sin_cache.is_cuda
        and cos_sin_cache.dtype == torch.float32
        and cos_sin_cache.ndim == 2
        and cos_sin_cache.shape == (s, head_dim)
        and cos_sin_cache.is_contiguous()
    )


def mova_rmsnorm_neox_rope_(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
    head_dim: int,
) -> torch.Tensor:
    """In-place global RMSNorm(D) + per-head NeoX (rotate-half) RoPE on [B, S, D]."""
    B, S, D = x.shape
    num_heads = D // head_dim
    hpt = _neox_heads_per_tile(num_heads, head_dim)
    _mova_rmsnorm_neox_rope_inplace_kernel[(B * S,)](
        x,
        weight.contiguous(),
        cos_sin_cache,
        S,
        D=D,
        HEAD_DIM=head_dim,
        HALF_DIM=head_dim // 2,
        eps=float(eps),
        HEADS_PER_TILE=hpt,
        num_warps=4,
    )
    return x


def mova_mul_add(
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Single-pass ``residual + gate * x`` in FP32 compute."""
    residual = residual.contiguous()
    x = x.contiguous()
    gate_c = gate.contiguous()
    B, S, D = x.shape
    if gate_c.ndim == 3 and gate_c.shape == (B, 1, D):
        gate_broadcast_s = True
    elif gate_c.ndim == 2 and gate_c.shape == (B, D):
        gate_broadcast_s = True
    elif gate_c.ndim == 3 and gate_c.shape == (B, S, D):
        gate_broadcast_s = False
    elif gate_c.ndim == 3 and gate_c.shape == (1, 1, D):
        gate_broadcast_s = True
        gate_c = gate_c.expand(B, 1, D).contiguous()
    else:
        return residual + gate * x

    out = torch.empty_like(x)
    block_d = min(1024, triton.next_power_of_2(D))
    _mova_mul_add_kernel[(B * S,)](
        residual,
        x,
        gate_c,
        out,
        S,
        D=D,
        GATE_BROADCAST_S=gate_broadcast_s,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


__all__ = [
    "can_use_mova_fused_norm",
    "can_use_mova_rmsnorm_neox_rope",
    "mova_gated_residual_layernorm",
    "mova_mul_add",
    "mova_rmsnorm_neox_rope_",
]
