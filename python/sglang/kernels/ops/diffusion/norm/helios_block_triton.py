# SPDX-License-Identifier: Apache-2.0
"""Fused two-span Triton kernels for HeliosTransformerBlock.

Helios concatenates optional history tokens (span 0, length ``split_idx``) with
current chunk tokens (span 1, length ``S - split_idx``). Eager execution splits
the tensor on dim=1, copies segments to contiguous buffers, runs norm / gated
residual per span, casts to FP32 for cross-attn LayerNorm, and concatenates
back on every sublayer.

These single-pass row-wise Triton kernels operate directly on the contiguous
``[B, S, D]`` hidden buffer in place, eliminating all intermediate ``split``,
``.contiguous()``, ``torch.cat``, and BF16<->FP32 cast traffic while keeping
each residual update rounded to ``x.dtype`` before the subsequent LayerNorm.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore


def _choose_num_warps(block_size: int) -> int:
    # Empirically optimal on SM100/SM90: 4 warps keeps register occupancy high
    # for D=5120 (BLOCK=8192) and smaller dims without register-spill stalls.
    return 4


@triton.jit
def _helios_two_span_ln_scale_shift_kernel(
    x_ptr,
    shift_ptr,
    scale_ptr,
    out_ptr,
    S_TOTAL,
    SPLIT_IDX,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // S_TOTAL
    s = row - b * S_TOTAL
    has_two = SPLIT_IDX > 0
    span = tl.where(has_two & (s >= SPLIT_IDX), 1, 0)
    num_spans = tl.where(has_two, 2, 1)
    mod_row = b * num_spans + span

    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    off = row * DIM + cols
    mod_off = mod_row * DIM + cols

    xf = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(xf, axis=0) / DIM
    diff = tl.where(mask, xf - mean, 0.0)
    rstd = tl.math.rsqrt(tl.sum(diff * diff, axis=0) / DIM + EPS)
    shift = tl.load(shift_ptr + mod_off, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + mod_off, mask=mask, other=0.0).to(tl.float32)
    y = ((xf - mean) * rstd * (1.0 + scale) + shift).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + off, y, mask=mask)


@triton.jit
def _helios_gate_res_cross_norm_kernel(
    x_ptr,
    upd_ptr,
    gate_ptr,
    out_ptr,
    w_ptr,
    b_ptr,
    S_TOTAL,
    SPLIT_IDX,
    CROSS_START,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_AFFINE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // S_TOTAL
    s = row - b * S_TOTAL
    has_two = SPLIT_IDX > 0
    span = tl.where(has_two & (s >= SPLIT_IDX), 1, 0)
    num_spans = tl.where(has_two, 2, 1)
    gate_row = b * num_spans + span

    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    off = row * DIM + cols

    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(upd_ptr + off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + gate_row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    x_new = (x + u * g).to(x_ptr.dtype.element_ty)
    tl.store(x_ptr + off, x_new, mask=mask)

    if s >= CROSS_START:
        xf = x_new.to(tl.float32)
        mean = tl.sum(xf, axis=0) / DIM
        diff = tl.where(mask, xf - mean, 0.0)
        rstd = tl.math.rsqrt(tl.sum(diff * diff, axis=0) / DIM + EPS)
        normed = (xf - mean) * rstd
        if HAS_AFFINE:
            w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
            bias = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            normed = normed * w + bias
        out_row = b * (S_TOTAL - CROSS_START) + (s - CROSS_START)
        tl.store(
            out_ptr + out_row * DIM + cols,
            normed.to(out_ptr.dtype.element_ty),
            mask=mask,
        )


@triton.jit
def _helios_cross_res_modulated_norm_kernel(
    x_ptr,
    attn2_ptr,
    shift_ptr,
    scale_ptr,
    out_ptr,
    S_TOTAL,
    SPLIT_IDX,
    CROSS_START,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // S_TOTAL
    s = row - b * S_TOTAL
    has_two = SPLIT_IDX > 0
    span = tl.where(has_two & (s >= SPLIT_IDX), 1, 0)
    num_spans = tl.where(has_two, 2, 1)
    mod_row = b * num_spans + span

    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    off = row * DIM + cols
    mod_off = mod_row * DIM + cols

    x_val = tl.load(x_ptr + off, mask=mask, other=0.0)
    if s >= CROSS_START:
        a_row = b * (S_TOTAL - CROSS_START) + (s - CROSS_START)
        a_val = tl.load(attn2_ptr + a_row * DIM + cols, mask=mask, other=0.0)
        x_val = (x_val.to(tl.float32) + a_val.to(tl.float32)).to(x_ptr.dtype.element_ty)
        tl.store(x_ptr + off, x_val, mask=mask)

    xf = x_val.to(tl.float32)
    mean = tl.sum(xf, axis=0) / DIM
    diff = tl.where(mask, xf - mean, 0.0)
    rstd = tl.math.rsqrt(tl.sum(diff * diff, axis=0) / DIM + EPS)
    shift = tl.load(shift_ptr + mod_off, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + mod_off, mask=mask, other=0.0).to(tl.float32)
    y = ((xf - mean) * rstd * (1.0 + scale) + shift).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + off, y, mask=mask)


@triton.jit
def _helios_gate_res_next_modulated_norm_kernel(
    x_ptr,
    upd_ptr,
    gate_ptr,
    next_shift_ptr,
    next_scale_ptr,
    out_ptr,
    S_TOTAL,
    SPLIT_IDX,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // S_TOTAL
    s = row - b * S_TOTAL
    has_two = SPLIT_IDX > 0
    span = tl.where(has_two & (s >= SPLIT_IDX), 1, 0)
    num_spans = tl.where(has_two, 2, 1)
    mod_row = b * num_spans + span

    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    off = row * DIM + cols
    mod_off = mod_row * DIM + cols

    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(upd_ptr + off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + mod_off, mask=mask, other=0.0).to(tl.float32)
    x_new = (x + u * g).to(x_ptr.dtype.element_ty)
    tl.store(x_ptr + off, x_new, mask=mask)

    xf = x_new.to(tl.float32)
    mean = tl.sum(xf, axis=0) / DIM
    diff = tl.where(mask, xf - mean, 0.0)
    rstd = tl.math.rsqrt(tl.sum(diff * diff, axis=0) / DIM + EPS)
    shift = tl.load(next_shift_ptr + mod_off, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(next_scale_ptr + mod_off, mask=mask, other=0.0).to(tl.float32)
    y = ((xf - mean) * rstd * (1.0 + scale) + shift).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + off, y, mask=mask)


@triton.jit
def _helios_two_span_gate_res_kernel(
    x_ptr,
    upd_ptr,
    gate_ptr,
    S_TOTAL,
    SPLIT_IDX,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // S_TOTAL
    s = row - b * S_TOTAL
    has_two = SPLIT_IDX > 0
    span = tl.where(has_two & (s >= SPLIT_IDX), 1, 0)
    num_spans = tl.where(has_two, 2, 1)
    gate_row = b * num_spans + span

    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    off = row * DIM + cols

    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(upd_ptr + off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + gate_row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(x_ptr + off, (x + u * g).to(x_ptr.dtype.element_ty), mask=mask)


def can_use_helios_block_triton(
    x: torch.Tensor,
    lengths: tuple[int, ...],
) -> bool:
    if not (
        x.is_cuda
        and x.is_contiguous()
        and x.dim() == 3
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.numel() > 0
        and x.shape[2] <= 8192
        and not torch.is_grad_enabled()
        and len(lengths) in (1, 2)
        and sum(lengths) == int(x.shape[1])
    ):
        return False
    if len(lengths) == 2 and (lengths[0] <= 0 or lengths[1] <= 0):
        return False
    return True


def helios_two_span_layernorm_scale_shift(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    split_idx: int,
    eps: float,
) -> torch.Tensor:
    B, S, D = x.shape
    out = torch.empty_like(x)
    shift_c = shift.contiguous()
    scale_c = scale.contiguous()
    block = triton.next_power_of_2(D)
    with torch.get_device_module().device(x.device):
        _helios_two_span_ln_scale_shift_kernel[(B * S,)](
            x,
            shift_c,
            scale_c,
            out,
            S,
            split_idx,
            DIM=D,
            EPS=eps,
            BLOCK=block,
            num_warps=_choose_num_warps(block),
        )
    return out


def helios_gate_residual_and_cross_norm_(
    x: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    split_idx: int,
    cross_start: int,
    ln_weight: torch.Tensor | None,
    ln_bias: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """Update ``x`` in place with two-span gated residual and return LayerNorm(x[:, cross_start:])."""
    B, S, D = x.shape
    upd_c = update.contiguous()
    gate_c = gate.contiguous()
    out = torch.empty((B, S - cross_start, D), dtype=x.dtype, device=x.device)
    has_affine = ln_weight is not None and ln_bias is not None
    w = ln_weight.contiguous() if has_affine else x
    b = ln_bias.contiguous() if has_affine else x
    block = triton.next_power_of_2(D)
    with torch.get_device_module().device(x.device):
        _helios_gate_res_cross_norm_kernel[(B * S,)](
            x,
            upd_c,
            gate_c,
            out,
            w,
            b,
            S,
            split_idx,
            cross_start,
            DIM=D,
            EPS=eps,
            BLOCK=block,
            HAS_AFFINE=has_affine,
            num_warps=_choose_num_warps(block),
        )
    return out


def helios_cross_residual_and_modulated_norm_(
    x: torch.Tensor,
    attn2_out: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    split_idx: int,
    cross_start: int,
    eps: float,
) -> torch.Tensor:
    """Add ``attn2_out`` in place to ``x[:, cross_start:]`` and return two-span LayerNormScaleShift(x)."""
    B, S, D = x.shape
    a_c = attn2_out.contiguous()
    shift_c = shift.contiguous()
    scale_c = scale.contiguous()
    out = torch.empty_like(x)
    block = triton.next_power_of_2(D)
    with torch.get_device_module().device(x.device):
        _helios_cross_res_modulated_norm_kernel[(B * S,)](
            x,
            a_c,
            shift_c,
            scale_c,
            out,
            S,
            split_idx,
            cross_start,
            DIM=D,
            EPS=eps,
            BLOCK=block,
            num_warps=_choose_num_warps(block),
        )
    return out


def helios_gate_residual_and_next_modulated_norm_(
    x: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    next_shift: torch.Tensor,
    next_scale: torch.Tensor,
    split_idx: int,
    eps: float,
) -> torch.Tensor:
    """Update ``x`` in place with two-span gated residual and return next block\x27s LayerNormScaleShift(x)."""
    B, S, D = x.shape
    upd_c = update.contiguous()
    gate_c = gate.contiguous()
    ns_c = next_shift.contiguous()
    nsc_c = next_scale.contiguous()
    out = torch.empty_like(x)
    block = triton.next_power_of_2(D)
    with torch.get_device_module().device(x.device):
        _helios_gate_res_next_modulated_norm_kernel[(B * S,)](
            x,
            upd_c,
            gate_c,
            ns_c,
            nsc_c,
            out,
            S,
            split_idx,
            DIM=D,
            EPS=eps,
            BLOCK=block,
            num_warps=_choose_num_warps(block),
        )
    return out


def helios_two_span_gate_residual_(
    x: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    split_idx: int,
) -> torch.Tensor:
    """Update ``x`` in place with two-span gated residual."""
    B, S, D = x.shape
    upd_c = update.contiguous()
    gate_c = gate.contiguous()
    block = triton.next_power_of_2(D)
    with torch.get_device_module().device(x.device):
        _helios_two_span_gate_res_kernel[(B * S,)](
            x,
            upd_c,
            gate_c,
            S,
            split_idx,
            DIM=D,
            BLOCK=block,
            num_warps=_choose_num_warps(block),
        )
    return x


__all__ = [
    "can_use_helios_block_triton",
    "helios_cross_residual_and_modulated_norm_",
    "helios_gate_residual_and_cross_norm_",
    "helios_gate_residual_and_next_modulated_norm_",
    "helios_two_span_gate_residual_",
    "helios_two_span_layernorm_scale_shift",
]
