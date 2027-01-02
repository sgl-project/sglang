# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernels for Kandinsky 6 SR DiT (FP32 residual + LN/AdaLN + QK RMSNorm/RoPE)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _k6sr_ln_modulate_kernel(
    x_ptr,
    shift_ptr,
    scale_ptr,
    out_low_ptr,
    out_fp32_ptr,
    stride_x_b,
    stride_x_s,
    stride_sh_b,
    stride_sc_b,
    S,
    EPS,
    D: tl.constexpr,
    WRITE_FP32: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // S
    s = row - b * S

    cols = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = cols < D

    x = tl.load(
        x_ptr + b * stride_x_b + s * stride_x_s + cols, mask=mask, other=0.0
    ).to(tl.float32)
    if WRITE_FP32:
        tl.store(out_fp32_ptr + row * D + cols, x, mask=mask)

    mean = tl.sum(x, axis=0) / D
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    inv_std = tl.rsqrt(var + EPS)

    shift = tl.load(shift_ptr + b * stride_sh_b + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    scale = tl.load(scale_ptr + b * stride_sc_b + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    out = diff * inv_std * (scale + 1.0) + shift
    tl.store(
        out_low_ptr + row * D + cols,
        out.to(out_low_ptr.dtype.element_ty),
        mask=mask,
    )


def k6sr_ln_modulate_to_dtype(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    eps: float = 1e-5,
    return_fp32_copy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute FP32 LayerNorm + AdaLN modulation and emit ``out_dtype`` (plus optional FP32 copy)."""
    B, S, D = x.shape
    shift_2d = shift.reshape(B, D)
    scale_2d = scale.reshape(B, D)
    if shift_2d.stride(-1) != 1:
        shift_2d = shift_2d.contiguous()
    if scale_2d.stride(-1) != 1:
        scale_2d = scale_2d.contiguous()
    if x.stride(-1) != 1:
        x = x.contiguous()

    out_low = torch.empty((B, S, D), dtype=out_dtype, device=x.device)
    out_fp32 = (
        torch.empty((B, S, D), dtype=torch.float32, device=x.device)
        if return_fp32_copy
        else out_low
    )
    block_d = triton.next_power_of_2(D)
    num_warps = 8 if block_d >= 1024 else 4
    _k6sr_ln_modulate_kernel[(B * S,)](
        x,
        shift_2d,
        scale_2d,
        out_low,
        out_fp32,
        x.stride(0),
        x.stride(1),
        shift_2d.stride(0),
        scale_2d.stride(0),
        S,
        float(eps),
        D=D,
        WRITE_FP32=return_fp32_copy,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out_low, (out_fp32 if return_fp32_copy else None)


@triton.jit
def _k6sr_gated_residual_ln_modulate_kernel(
    x_fp32_ptr,
    delta_ptr,
    gate_ptr,
    shift_ptr,
    scale_ptr,
    out_ptr,
    stride_g_b,
    stride_sh_b,
    stride_sc_b,
    S,
    EPS,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // S
    cols = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = cols < D

    off = row * D + cols
    x = tl.load(x_fp32_ptr + off, mask=mask, other=0.0).to(tl.float32)
    delta = tl.load(delta_ptr + off, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + b * stride_g_b + cols, mask=mask, other=0.0).to(
        tl.float32
    )

    x_new = x + gate * delta
    tl.store(x_fp32_ptr + off, x_new, mask=mask)

    mean = tl.sum(x_new, axis=0) / D
    diff = tl.where(mask, x_new - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    inv_std = tl.rsqrt(var + EPS)

    shift = tl.load(shift_ptr + b * stride_sh_b + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    scale = tl.load(scale_ptr + b * stride_sc_b + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    out = diff * inv_std * (scale + 1.0) + shift
    tl.store(out_ptr + off, out.to(out_ptr.dtype.element_ty), mask=mask)


def k6sr_gated_residual_ln_modulate_to_dtype(
    x_fp32: torch.Tensor,
    delta: torch.Tensor,
    gate: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    eps: float = 1e-5,
) -> torch.Tensor:
    """In-place FP32 residual ``x_fp32 += gate * delta`` fused with FP32 LN + AdaLN -> ``out_dtype``."""
    B, S, D = x_fp32.shape
    if not delta.is_contiguous():
        delta = delta.contiguous()
    gate_2d = gate.reshape(B, D)
    shift_2d = shift.reshape(B, D)
    scale_2d = scale.reshape(B, D)
    if gate_2d.stride(-1) != 1:
        gate_2d = gate_2d.contiguous()
    if shift_2d.stride(-1) != 1:
        shift_2d = shift_2d.contiguous()
    if scale_2d.stride(-1) != 1:
        scale_2d = scale_2d.contiguous()

    out = torch.empty((B, S, D), dtype=out_dtype, device=x_fp32.device)
    block_d = triton.next_power_of_2(D)
    num_warps = 8 if block_d >= 1024 else 4
    _k6sr_gated_residual_ln_modulate_kernel[(B * S,)](
        x_fp32,
        delta,
        gate_2d,
        shift_2d,
        scale_2d,
        out,
        gate_2d.stride(0),
        shift_2d.stride(0),
        scale_2d.stride(0),
        S,
        float(eps),
        D=D,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out


@triton.jit
def _k6sr_qk_rmsnorm_matrix_rope_kernel(
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    rope_ptr,
    q_out_ptr,
    k_out_ptr,
    S,
    H,
    EPS,
    HALF_D: tl.constexpr,
    ROPE_BROADCAST_B: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    """Single-launch fused FP32 RMSNorm + 2x2 matrix RoPE for both Q and K."""
    s_block = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    s_offs = s_block * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    s_mask = s_offs < S
    p_offs = tl.arange(0, BLOCK_HALF).to(tl.int64)
    p_mask = p_offs < HALF_D
    mask = s_mask[:, None] & p_mask[None, :]

    D: tl.constexpr = HALF_D * 2
    rope_b = 0 if ROPE_BROADCAST_B else b
    r_base = ((rope_b * S + s_offs)[:, None] * HALF_D + p_offs[None, :]) * 4
    r00 = tl.load(rope_ptr + r_base + 0, mask=mask, other=1.0).to(tl.float32)
    r01 = tl.load(rope_ptr + r_base + 1, mask=mask, other=0.0).to(tl.float32)
    r10 = tl.load(rope_ptr + r_base + 2, mask=mask, other=0.0).to(tl.float32)
    r11 = tl.load(rope_ptr + r_base + 3, mask=mask, other=1.0).to(tl.float32)

    if head_idx < H:
        h = head_idx
        base = ((b * S + s_offs) * H + h) * D
        x0 = tl.load(
            q_ptr + base[:, None] + (2 * p_offs)[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        x1 = tl.load(
            q_ptr + base[:, None] + (2 * p_offs + 1)[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        sum_sq = tl.sum(x0 * x0 + x1 * x1, axis=1)
        inv_rms = tl.rsqrt(sum_sq / D + EPS)
        w0 = tl.load(qw_ptr + (2 * p_offs), mask=p_mask, other=0.0).to(tl.float32)
        w1 = tl.load(qw_ptr + (2 * p_offs + 1), mask=p_mask, other=0.0).to(tl.float32)
        n0 = x0 * inv_rms[:, None] * w0[None, :]
        n1 = x1 * inv_rms[:, None] * w1[None, :]
        o0 = n0 * r00 + n1 * r01
        o1 = n0 * r10 + n1 * r11
        tl.store(
            q_out_ptr + base[:, None] + (2 * p_offs)[None, :],
            o0.to(q_out_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            q_out_ptr + base[:, None] + (2 * p_offs + 1)[None, :],
            o1.to(q_out_ptr.dtype.element_ty),
            mask=mask,
        )
    else:
        h = head_idx - H
        base = ((b * S + s_offs) * H + h) * D
        x0 = tl.load(
            k_ptr + base[:, None] + (2 * p_offs)[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        x1 = tl.load(
            k_ptr + base[:, None] + (2 * p_offs + 1)[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        sum_sq = tl.sum(x0 * x0 + x1 * x1, axis=1)
        inv_rms = tl.rsqrt(sum_sq / D + EPS)
        w0 = tl.load(kw_ptr + (2 * p_offs), mask=p_mask, other=0.0).to(tl.float32)
        w1 = tl.load(kw_ptr + (2 * p_offs + 1), mask=p_mask, other=0.0).to(tl.float32)
        n0 = x0 * inv_rms[:, None] * w0[None, :]
        n1 = x1 * inv_rms[:, None] * w1[None, :]
        o0 = n0 * r00 + n1 * r01
        o1 = n0 * r10 + n1 * r11
        tl.store(
            k_out_ptr + base[:, None] + (2 * p_offs)[None, :],
            o0.to(k_out_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            k_out_ptr + base[:, None] + (2 * p_offs + 1)[None, :],
            o1.to(k_out_ptr.dtype.element_ty),
            mask=mask,
        )


def k6sr_qk_rmsnorm_matrix_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused FP32 RMSNorm + 2x2 matrix RoPE for Q and K."""
    B, S, H, D = q.shape
    half_d = D // 2
    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not rope.is_contiguous():
        rope = rope.contiguous()

    q_out = torch.empty((B, S, H, D), dtype=q.dtype, device=q.device)
    k_out = torch.empty((B, S, H, D), dtype=k.dtype, device=k.device)

    rope_broadcast_b = rope.shape[0] == 1 and B > 1
    block_half = max(16, triton.next_power_of_2(half_d))
    block_s = 16 if block_half <= 32 else 8
    grid = (triton.cdiv(S, block_s), 2 * H, B)
    _k6sr_qk_rmsnorm_matrix_rope_kernel[grid](
        q,
        k,
        q_weight,
        k_weight,
        rope,
        q_out,
        k_out,
        S,
        H,
        float(eps),
        HALF_D=half_d,
        ROPE_BROADCAST_B=rope_broadcast_b,
        BLOCK_S=block_s,
        BLOCK_HALF=block_half,
        num_warps=4,
    )
    return q_out, k_out
