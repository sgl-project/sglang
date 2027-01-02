# SPDX-License-Identifier: Apache-2.0
"""Fused RMSNorm + adaLN scale/shift with per-token modulation (Triton).

Computes, for each token row,

    y = rmsnorm(x) * (1 + scale) + shift

where ``x`` is ``[B, S, D]`` (bf16/fp16/fp32), the RMSNorm weight is ``[D]``, and
the ``scale``/``shift`` views are either per-sample ``[B, 1, D]`` (broadcast across
``S``) or per-token ``[B, S, D]`` (cast to fp32 in kernel). ``scale``/``shift`` are
typically non-contiguous ``chunk`` views of the ``[B, 1, 6D]`` or ``[B, S, 6D]``
modulation tensor, so the kernel takes their batch/seq strides and reads them
strided instead of materializing contiguous copies. The whole chain runs in
one kernel in fp32 with a single rounding to the output dtype, replacing the
eager LingBot chain ``(norm(x) * (1 + scale) + shift).to(dtype)``.

Unlike the bit-exact ``rmsnorm_scale_shift_bitexact`` (ERNIE), this kernel does
*not* reproduce PyTorch's parallel variance reduction order bit-for-bit, so it
is intended for the request-gated (``quality="lossless"``/``"high"``) fusion
path, matching the existing quality-gated LingBot RMSNorm fusion.

``rmsnorm_indexed_scale_shift`` is the same chain for MiniMax-H3, whose
``scale``/``shift`` rows come from small ``[M, D]`` AdaLN tables picked per
token by an index.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import round_bf16_to_fp32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.kernels.ops.diffusion.common.partial_sum import (
    PartialSum,
    load_partial_sum,
    split_partials,
)
from sglang.srt.utils.custom_op import register_custom_op


@triton.jit
def _rmsnorm_scale_shift_kernel(
    y_ptr,
    x_ptr,
    w_ptr,
    scale_ptr,
    shift_ptr,
    mod_batch_stride,
    mod_seq_stride,
    SEQ_PER_BATCH,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch_idx = row // SEQ_PER_BATCH
    seq_idx = row % SEQ_PER_BATCH
    cols = tl.arange(0, BLOCK_SIZE_DIM)
    mask = cols < DIM

    xy_offset = row * DIM + cols
    mod_offset = batch_idx * mod_batch_stride + seq_idx * mod_seq_stride + cols

    x = tl.load(x_ptr + xy_offset, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / DIM + EPS)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + mod_offset, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(shift_ptr + mod_offset, mask=mask, other=0.0).to(tl.float32)

    y = (x * rstd * w) * (1.0 + scale) + shift
    tl.store(y_ptr + xy_offset, y, mask=mask)


@register_custom_op(op_name="rmsnorm_scale_shift_per_token_cuda", out_shape="x")
@replay_launches
def _rmsnorm_scale_shift_per_token_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    B, S, D = x.shape
    out = torch.empty_like(x)
    total_rows = B * S

    # scale/shift share strides of their parent modulation tensor (either
    # per-sample [B, 1, D] broadcast or per-token [B, S, D] strided views).
    assert scale.stride(0) == shift.stride(0)
    mod_batch_stride = scale.stride(0)
    if scale.shape[1] == 1:
        mod_seq_stride = 0
    else:
        assert scale.stride(1) == shift.stride(1)
        mod_seq_stride = scale.stride(1)

    # One row per program: packing multiple wide fp32 row tiles per CTA spills
    # registers to local memory.
    with torch.get_device_module().device(x.device):
        _rmsnorm_scale_shift_kernel[(total_rows,)](
            out,
            x,
            weight,
            scale,
            shift,
            mod_batch_stride,
            mod_seq_stride,
            S,
            DIM=D,
            EPS=eps,
            BLOCK_SIZE_DIM=triton.next_power_of_2(D),
            num_warps=8,
        )
    return out


def can_use_rmsnorm_scale_shift_per_token(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> bool:
    if not (
        x.is_cuda
        and x.dim() == 3
        and x.is_contiguous()
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and weight.device == scale.device == shift.device == x.device
        and weight.dim() == 1
        and weight.is_contiguous()
        and weight.numel() == x.shape[-1]
        and scale.dim() == 3
        and scale.shape == shift.shape
        and scale.shape[0] == x.shape[0]
        and scale.shape[1] in (1, x.shape[1])
        and scale.shape[2] == x.shape[2]
        and scale.dtype == shift.dtype
        and scale.dtype in (torch.float16, torch.bfloat16, torch.float32)
        # rows must be contiguous (stride(2) == 1); batch/seq strides may be
        # non-contiguous chunk views of [B, 1, 6D] or [B, S, 6D] modulation.
        and scale.stride(0) == shift.stride(0)
        and scale.stride(2) == 1
        and shift.stride(2) == 1
        and x.numel() > 0
    ):
        return False
    if scale.shape[1] > 1 and scale.stride(1) != shift.stride(1):
        return False
    return True


def rmsnorm_scale_shift_per_token(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused ``rmsnorm(x) * (1 + scale) + shift`` for per-token or per-sample scale/shift."""
    return _rmsnorm_scale_shift_per_token_cuda(x, weight, scale, shift, eps)


@triton.jit
def _rmsnorm_indexed_scale_shift_kernel(
    y_ptr,
    x_ptr,
    w_ptr,
    scale_ptr,
    shift_ptr,
    idx_ptr,
    mod_row_stride,
    idx_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE_DIM)
    mask = cols < DIM
    mod_ptr = tl.load(idx_ptr + row * idx_stride) * mod_row_stride + cols

    x = tl.load(x_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / DIM + EPS)
    w = tl.load(w_ptr + cols, mask=mask).to(tl.float32)
    scale = tl.load(scale_ptr + mod_ptr, mask=mask).to(tl.float32)
    shift = tl.load(shift_ptr + mod_ptr, mask=mask).to(tl.float32)
    y = (x * rstd * w) * (1.0 + scale) + shift
    tl.store(y_ptr + row * DIM + cols, y, mask=mask)


@register_custom_op(op_name="rmsnorm_indexed_scale_shift_cuda", out_shape="x")
@replay_launches
def _rmsnorm_indexed_scale_shift_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    out = torch.empty_like(x)
    S, D = x.shape
    # one row per program: packing more rows spills the fp32 row tiles
    # (16 rows of 5376 ran 24x slower on H200)
    with torch.get_device_module().device(x.device):
        _rmsnorm_indexed_scale_shift_kernel[(S,)](
            out,
            x,
            weight,
            scale,
            shift,
            indices,
            scale.stride(0),
            indices.stride(0),
            DIM=D,
            EPS=eps,
            BLOCK_SIZE_DIM=triton.next_power_of_2(D),
            num_warps=8,
        )
    return out


@triton.jit
def _indexed_gate_rmsnorm_scale_shift_kernel(
    y_ptr,
    x_ptr,
    other_ptr,
    peer_ptr,
    gate_ptr,
    w_ptr,
    scale_ptr,
    shift_ptr,
    idx_ptr,
    gate_row_stride,
    mod_row_stride,
    idx_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE_DIM: tl.constexpr,
    HAS_PEER: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE_DIM)
    mask = cols < DIM
    index = tl.load(idx_ptr + row * idx_stride)

    # _indexed_gate_bf16_kernel's residual, stored in place at its rounding;
    # with HAS_PEER, other is the sum of two TP ranks' partials, rounded as
    # their all-reduce leaves it
    x = tl.load(x_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + index * gate_row_stride + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    other = load_partial_sum(
        other_ptr + row * DIM + cols, peer_ptr + row * DIM + cols, mask, HAS_PEER
    ).to(tl.float32)
    x = (x + round_bf16_to_fp32(gate * other)).to(x_ptr.dtype.element_ty)
    tl.store(x_ptr + row * DIM + cols, x, mask=mask)

    # then _rmsnorm_indexed_scale_shift_kernel on the stored row
    x = x.to(tl.float32)
    mod_ptr = index * mod_row_stride + cols
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / DIM + EPS)
    w = tl.load(w_ptr + cols, mask=mask).to(tl.float32)
    scale = tl.load(scale_ptr + mod_ptr, mask=mask).to(tl.float32)
    shift = tl.load(shift_ptr + mod_ptr, mask=mask).to(tl.float32)
    y = (x * rstd * w) * (1.0 + scale) + shift
    tl.store(y_ptr + row * DIM + cols, y, mask=mask)


@register_custom_op(
    op_name="indexed_gate_rmsnorm_scale_shift_cuda",
    mutates_args=["x"],
    out_shape="x",
)
def _indexed_gate_rmsnorm_scale_shift_cuda(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    peer: torch.Tensor | None,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    out = torch.empty_like(x)
    S, D = x.shape
    with torch.get_device_module().device(x.device):
        _indexed_gate_rmsnorm_scale_shift_kernel[(S,)](
            out,
            x,
            other,
            other if peer is None else peer,
            gate,
            weight,
            scale,
            shift,
            indices,
            gate.stride(0),
            scale.stride(0),
            indices.stride(0),
            DIM=D,
            EPS=eps,
            BLOCK_SIZE_DIM=triton.next_power_of_2(D),
            HAS_PEER=peer is not None,
            num_warps=8,
        )
    return out


def can_use_indexed_gate_rmsnorm_scale_shift(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor | PartialSum,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> bool:
    other, peer = split_partials(other)
    return (
        x.dtype == other.dtype == gate.dtype == torch.bfloat16
        and other.shape == x.shape
        and other.is_contiguous()
        and (
            peer is None
            or (
                peer.shape == x.shape
                and peer.dtype == other.dtype
                and peer.is_contiguous()
            )
        )
        and gate.dim() == 2
        and gate.shape[1] == x.shape[1]
        and gate.stride(1) == 1
        and can_use_rmsnorm_indexed_scale_shift(x, weight, shift, scale, indices)
    )


def indexed_gate_rmsnorm_scale_shift_(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor | PartialSum,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``indexed_gate_bf16_(x, gate, other, indices)`` then
    ``rmsnorm_indexed_scale_shift`` of the updated ``x``, in one pass with the
    same roundings; ``x`` is updated in place and the normed rows returned.
    ``other`` may be a two-rank row-parallel layer's ``PartialSum``, which the
    kernel adds as it reads."""
    other, peer = split_partials(other)
    return _indexed_gate_rmsnorm_scale_shift_cuda(
        x, gate, other, peer, weight, shift, scale, indices, eps
    )


def can_use_rmsnorm_indexed_scale_shift(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> bool:
    return (
        x.is_cuda
        and x.dim() == 2
        and x.is_contiguous()
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and x.numel() > 0
        and weight.device == shift.device == scale.device == indices.device == x.device
        and weight.dim() == 1
        and weight.numel() == x.shape[1]
        and shift.dim() == scale.dim() == 2
        and shift.shape == scale.shape
        and shift.shape[1] == x.shape[1]
        and shift.stride(0) == scale.stride(0)
        and shift.stride(1) == scale.stride(1) == 1
        and indices.dim() == 1
        and indices.numel() == x.shape[0]
        and not indices.dtype.is_floating_point
    )


def rmsnorm_indexed_scale_shift(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused ``rmsnorm(x) * (1 + scale[indices]) + shift[indices]`` over [T, D]
    rows, in fp32 with one rounding: the AdaLN modulation tables are indexed
    per row instead of materialized per token."""
    return _rmsnorm_indexed_scale_shift_cuda(x, weight, shift, scale, indices, eps)


__all__ = [
    "can_use_indexed_gate_rmsnorm_scale_shift",
    "can_use_rmsnorm_indexed_scale_shift",
    "indexed_gate_rmsnorm_scale_shift_",
    "can_use_rmsnorm_scale_shift_per_token",
    "rmsnorm_indexed_scale_shift",
    "rmsnorm_scale_shift_per_token",
]


_FP8_MAX_RMS = tl.constexpr(448.0)


@triton.jit
def _indexed_gate_rmsnorm_scale_shift_fp8_kernel(
    q_ptr,
    fp8_scale_ptr,
    x_ptr,
    other_ptr,
    gate_ptr,
    w_ptr,
    scale_ptr,
    shift_ptr,
    idx_ptr,
    gate_row_stride,
    mod_row_stride,
    idx_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE_DIM)
    mask = cols < DIM
    index = tl.load(idx_ptr + row * idx_stride)

    x = tl.load(x_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + index * gate_row_stride + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    other = tl.load(other_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    x = (x + round_bf16_to_fp32(gate * other)).to(x_ptr.dtype.element_ty)
    tl.store(x_ptr + row * DIM + cols, x, mask=mask)

    x = x.to(tl.float32)
    mod_ptr = index * mod_row_stride + cols
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / DIM + EPS)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + mod_ptr, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(shift_ptr + mod_ptr, mask=mask, other=0.0).to(tl.float32)
    y = (x * rstd * w) * (1.0 + scale) + shift
    amax = tl.max(tl.where(mask, tl.abs(y), 0.0), axis=0)
    fp8_s = tl.maximum(amax / _FP8_MAX_RMS, 1e-12)
    qval = tl.clamp(y / fp8_s, -_FP8_MAX_RMS, _FP8_MAX_RMS).to(tl.float8e4nv)
    tl.store(q_ptr + row * DIM + cols, qval, mask=mask)
    tl.store(fp8_scale_ptr + row, fp8_s)


def indexed_gate_rmsnorm_scale_shift_fp8_(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.dtype]:
    """In-place gated residual update on ``x`` + RMSNorm + scale/shift + dynamic per-token FP8 quant."""
    S, D = x.shape
    q_out = torch.empty((S, D), dtype=torch.float8_e4m3fn, device=x.device)
    fp8_scale = torch.empty((S, 1), dtype=torch.float32, device=x.device)
    with torch.get_device_module().device(x.device):
        _indexed_gate_rmsnorm_scale_shift_fp8_kernel[(S,)](
            q_out,
            fp8_scale,
            x,
            other,
            gate,
            weight,
            scale,
            shift,
            indices,
            gate.stride(0),
            scale.stride(0),
            indices.stride(0),
            DIM=D,
            EPS=eps,
            BLOCK_SIZE_DIM=triton.next_power_of_2(D),
            num_warps=8,
        )
    return q_out, fp8_scale, x.dtype
