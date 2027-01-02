# SPDX-License-Identifier: Apache-2.0
"""Single-pass Triton kernels for Kandinsky6 QK-norm+RoPE and residual+LayerNorm.

Kandinsky6 computes:
  1. Per-head FP32 RMSNorm + optional 2x2 interleaved RoPE on Q/K tensors
     ``[B, S, H, head_dim]`` (bf16/fp16 -> fp32 -> bf16/fp16).
  2. FP32 gated residual ``x = (x.float() + gate.float() * upd.float()).type_as(x)``
     immediately followed by FP32 LayerNorm + AdaLN scale/shift
     ``(LN(x.float()) * (scale.float() + 1.0) + shift.float()).type_as(x)``.

These kernels keep all intermediate FP32 state in registers, avoiding full-tensor
BF16<->FP32 HBM copies and fusing adjacent gated residual + LayerNorm transitions
(including cross-block FFN residual -> next block self-attention norm piping).
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore


def _choose_norm_num_warps(block_size: int) -> int:
    # Empirically measured on SM100 (B200): 8 warps reaches ~6.77 TB/s at
    # D=4096 (BLOCK=4096); 4 warps keeps register occupancy high for smaller/larger D.
    return 8 if block_size == 4096 else 4


@triton.jit
def _kandinsky6_head_rmsnorm_rope_kernel(
    x_ptr,
    w_ptr,
    cos_ptr,
    sin_ptr,
    S_TOTAL,
    H: tl.constexpr,
    HD: tl.constexpr,
    HALF_HD: tl.constexpr,
    H_TILE: tl.constexpr,
    EPS: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    ROPE_BATCH_STRIDE,
):
    pid = tl.program_id(0).to(tl.int64)
    tiles_per_tok = (H + H_TILE - 1) // H_TILE
    tok = pid // tiles_per_tok
    h_tile = pid - tok * tiles_per_tok
    b = tok // S_TOTAL
    s = tok - b * S_TOTAL

    h_offs = h_tile * H_TILE + tl.arange(0, H_TILE)
    h_mask = h_offs < H
    d_offs = tl.arange(0, HD)
    offs = (tok * H + h_offs[:, None]) * HD + d_offs[None, :]
    xf = tl.load(x_ptr + offs, mask=h_mask[:, None], other=0.0).to(tl.float32)
    w = tl.load(w_ptr + d_offs).to(tl.float32)

    mean_sq = tl.sum(xf * xf, axis=1) / HD
    rstd = tl.math.rsqrt(mean_sq + EPS)
    y = xf * rstd[:, None] * w[None, :]

    if HAS_ROPE:
        pair_offs = tl.arange(0, HALF_HD)
        r_off = b * ROPE_BATCH_STRIDE + s * HALF_HD + pair_offs
        c = tl.load(cos_ptr + r_off).to(tl.float32)
        sn = tl.load(sin_ptr + r_off).to(tl.float32)
        y2 = tl.reshape(y, (H_TILE, HALF_HD, 2))
        y_even, y_odd = tl.split(y2)
        o_even = y_even * c[None, :] - y_odd * sn[None, :]
        o_odd = y_even * sn[None, :] + y_odd * c[None, :]
        y = tl.reshape(tl.join(o_even, o_odd), (H_TILE, HD))

    tl.store(x_ptr + offs, y.to(x_ptr.dtype.element_ty), mask=h_mask[:, None])


@triton.jit
def _kandinsky6_ln_scale_shift_kernel(
    x_ptr,
    shift_ptr,
    scale_ptr,
    out_ptr,
    S_TOTAL,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // S_TOTAL
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    off = row * DIM + cols
    boff = b * DIM + cols

    xf = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(xf, axis=0) / DIM
    diff = tl.where(mask, xf - mean, 0.0)
    rstd = tl.math.rsqrt(tl.sum(diff * diff, axis=0) / DIM + EPS)
    sh = tl.load(shift_ptr + boff, mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(scale_ptr + boff, mask=mask, other=0.0).to(tl.float32)
    y = ((xf - mean) * rstd * (sc + 1.0) + sh).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + off, y, mask=mask)


@triton.jit
def _kandinsky6_gate_res_ln_scale_shift_kernel(
    x_ptr,
    upd_ptr,
    gate_ptr,
    shift_ptr,
    scale_ptr,
    out_ptr,
    S_TOTAL,
    GATE_SCALAR_MULT,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_GATE_SCALE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // S_TOTAL
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    off = row * DIM + cols
    boff = b * DIM + cols

    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(upd_ptr + off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + boff, mask=mask, other=0.0).to(tl.float32)
    if HAS_GATE_SCALE:
        g = g * GATE_SCALAR_MULT
    x_new = (x + g * u).to(x_ptr.dtype.element_ty)
    tl.store(x_ptr + off, x_new, mask=mask)

    xf = x_new.to(tl.float32)
    mean = tl.sum(xf, axis=0) / DIM
    diff = tl.where(mask, xf - mean, 0.0)
    rstd = tl.math.rsqrt(tl.sum(diff * diff, axis=0) / DIM + EPS)
    sh = tl.load(shift_ptr + boff, mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(scale_ptr + boff, mask=mask, other=0.0).to(tl.float32)
    y = ((xf - mean) * rstd * (sc + 1.0) + sh).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + off, y, mask=mask)


def can_use_kandinsky6_head_rmsnorm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> bool:
    """Return True if ``x`` ([B, S, H, HD]) can use the fused head RMSNorm+RoPE kernel."""
    if not (
        x.is_cuda
        and x.is_contiguous()
        and x.dim() == 4
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.numel() > 0
        and not torch.is_grad_enabled()
        and weight.is_cuda
        and weight.dim() == 1
        and weight.shape[0] == x.shape[3]
    ):
        return False
    hd = int(x.shape[3])
    # Head dim must be an even power of 2 <= 256 (Kandinsky6 uses 128).
    return hd >= 2 and hd <= 256 and (hd & (hd - 1)) == 0


def can_use_kandinsky6_block_triton(x: torch.Tensor) -> bool:
    """Return True if ``x`` ([B, S, D]) can use the fused LayerNorm/residual kernels."""
    return bool(
        x.is_cuda
        and x.is_contiguous()
        and x.dim() == 3
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.numel() > 0
        and x.shape[2] <= 8192
        and not torch.is_grad_enabled()
    )


def kandinsky6_head_rmsnorm_rope_(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """In-place per-head FP32 RMSNorm + optional interleaved RoPE on ``[B, S, H, HD]``."""
    B, S, H, HD = x.shape
    w_c = weight.contiguous()
    has_rope = cos is not None and sin is not None
    if has_rope:
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        rope_batch_stride = S * (HD // 2) if cos_c.shape[0] > 1 else 0
    else:
        cos_c = x
        sin_c = x
        rope_batch_stride = 0

    h_tile = min(32, triton.next_power_of_2(H))
    tiles_per_tok = triton.cdiv(H, h_tile)
    grid = (B * S * tiles_per_tok,)
    with torch.get_device_module().device(x.device):
        _kandinsky6_head_rmsnorm_rope_kernel[grid](
            x,
            w_c,
            cos_c,
            sin_c,
            S,
            H=H,
            HD=HD,
            HALF_HD=HD // 2,
            H_TILE=h_tile,
            EPS=eps,
            HAS_ROPE=has_rope,
            ROPE_BATCH_STRIDE=rope_batch_stride,
            num_warps=4,
        )
    return x


def kandinsky6_layernorm_scale_shift(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Single-pass FP32 LayerNorm + AdaLN scale/shift on ``[B, S, D]``."""
    B, S, D = x.shape
    out = torch.empty_like(x)
    sh_c = shift.contiguous()
    sc_c = scale.contiguous()
    block = triton.next_power_of_2(D)
    with torch.get_device_module().device(x.device):
        _kandinsky6_ln_scale_shift_kernel[(B * S,)](
            x,
            sh_c,
            sc_c,
            out,
            S,
            DIM=D,
            EPS=eps,
            BLOCK=block,
            num_warps=_choose_norm_num_warps(block),
        )
    return out


def kandinsky6_gate_residual_and_layernorm_scale_shift_(
    x: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    gate_scalar_mult: float = 1.0,
) -> torch.Tensor:
    """Update ``x`` in place with FP32 gated residual and return LayerNormScaleShift(x)."""
    B, S, D = x.shape
    out = torch.empty_like(x)
    upd_c = update.contiguous()
    gate_c = gate.contiguous()
    sh_c = shift.contiguous()
    sc_c = scale.contiguous()
    block = triton.next_power_of_2(D)
    has_gate_scale = gate_scalar_mult != 1.0
    with torch.get_device_module().device(x.device):
        _kandinsky6_gate_res_ln_scale_shift_kernel[(B * S,)](
            x,
            upd_c,
            gate_c,
            sh_c,
            sc_c,
            out,
            S,
            float(gate_scalar_mult),
            DIM=D,
            EPS=eps,
            BLOCK=block,
            HAS_GATE_SCALE=has_gate_scale,
            num_warps=_choose_norm_num_warps(block),
        )
    return out


__all__ = [
    "can_use_kandinsky6_block_triton",
    "can_use_kandinsky6_head_rmsnorm_rope",
    "kandinsky6_gate_residual_and_layernorm_scale_shift_",
    "kandinsky6_head_rmsnorm_rope_",
    "kandinsky6_layernorm_scale_shift",
]
