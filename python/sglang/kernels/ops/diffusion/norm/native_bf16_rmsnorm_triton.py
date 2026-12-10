# SPDX-License-Identifier: Apache-2.0
"""RMSNorm modulate/gate fusions shared by diffusion transformer models.

By default every intermediate rounds to BF16 (Z-Image's native-BF16 reference).
With ``fp32_math`` the statistics, ``1 + scale``, ``tanh(gate)`` and the
products stay in FP32 and only the stored outputs round to BF16, which keeps
the precision of an ``F.rms_norm`` reference (Ideogram's ``quality="lossless"``).
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.kernels.ops.diffusion.common.partial_sum import (
    PartialSum,
    load_partial_sum,
    split_partials,
)

MAX_HIDDEN_SIZE = 8192


@triton.jit
def _tanh(x):
    return 2.0 / (1.0 + tl.exp(-2.0 * x)) - 1.0


@triton.jit
def _rms_normalize(
    x, weight, dim: tl.constexpr, eps: tl.constexpr, FP32_MATH: tl.constexpr
):
    """``RMSNorm(x) * weight``: FP32 throughout, or rounded as the BF16-native chain."""
    if FP32_MATH:
        xf = x.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) / dim + eps)
        norm = xf * rstd * weight.to(tl.float32)
    else:
        square = (x * x).to(tl.bfloat16)
        mean_square = (tl.sum(square, axis=0) / dim).to(tl.bfloat16)
        rstd = tl.rsqrt((mean_square + eps).to(tl.bfloat16).to(tl.float32)).to(
            tl.bfloat16
        )
        norm = ((x * rstd).to(tl.bfloat16) * weight).to(tl.bfloat16)
    return norm


@triton.jit
def _rmsnorm_scale_kernel(
    y_ptr,
    x_ptr,
    weight_ptr,
    scale_ptr,
    x_row_stride,
    scale_row_stride,
    seq_len,
    dim: tl.constexpr,
    eps: tl.constexpr,
    block_dim: tl.constexpr,
    FP32_MATH: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, block_dim)
    mask = offsets < dim

    x = tl.load(x_ptr + row * x_row_stride + offsets, mask=mask, other=0.0)
    batch = row // seq_len
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0)
    scale = tl.load(
        scale_ptr + batch * scale_row_stride + offsets, mask=mask, other=0.0
    )
    norm = _rms_normalize(x, weight, dim, eps, FP32_MATH)
    if FP32_MATH:
        # the FP32 contract takes the raw adaLN scale and applies 1 + scale here
        y = norm * (1.0 + scale.to(tl.float32))
    else:
        y = norm * scale
    tl.store(y_ptr + row * dim + offsets, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _rmsnorm_tanh_residual_kernel(
    y_ptr,
    z_ptr,
    x_ptr,
    peer_ptr,
    gate_ptr,
    residual_ptr,
    weight_ptr,
    scale_weight_ptr,
    scale_ptr,
    x_row_stride,
    gate_row_stride,
    residual_row_stride,
    scale_row_stride,
    seq_len,
    dim: tl.constexpr,
    eps: tl.constexpr,
    block_dim: tl.constexpr,
    HAS_PEER: tl.constexpr,
    WITH_SCALE: tl.constexpr,
    ROUND_SCALE_SQUARE: tl.constexpr,
    FP32_MATH: tl.constexpr,
):
    # With HAS_PEER, x is the sum of two TP ranks' partials, rounded as their
    # all-reduce leaves it. With WITH_SCALE, also _rmsnorm_scale_kernel on the
    # result: the same expressions, so the same bits as the separate kernels.
    row = tl.program_id(0)
    offsets = tl.arange(0, block_dim)
    mask = offsets < dim

    x_offsets = row * x_row_stride + offsets
    x = load_partial_sum(x_ptr + x_offsets, peer_ptr + x_offsets, mask, HAS_PEER)
    batch = row // seq_len
    gate = tl.load(gate_ptr + batch * gate_row_stride + offsets, mask=mask, other=0.0)
    residual = tl.load(
        residual_ptr + row * residual_row_stride + offsets, mask=mask, other=0.0
    )
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0)
    norm = _rms_normalize(x, weight, dim, eps, FP32_MATH)
    if FP32_MATH:
        y = (residual.to(tl.float32) + _tanh(gate.to(tl.float32)) * norm).to(
            tl.bfloat16
        )
    else:
        gated = (_tanh(gate.to(tl.float32)).to(tl.bfloat16) * norm).to(tl.bfloat16)
        y = (residual + gated).to(tl.bfloat16)
    tl.store(y_ptr + row * dim + offsets, y, mask=mask)

    if WITH_SCALE and FP32_MATH:
        # the stored BF16 residual stream is the next norm's input, as in the
        # reference; FP32 statistics and raw adaLN scale as _rmsnorm_scale_kernel
        y = tl.where(mask, y, 0.0)
        scale_weight = tl.load(scale_weight_ptr + offsets, mask=mask, other=0.0)
        scale = tl.load(
            scale_ptr + batch * scale_row_stride + offsets, mask=mask, other=0.0
        )
        z = _rms_normalize(y, scale_weight, dim, eps, True) * (
            1.0 + scale.to(tl.float32)
        )
        tl.store(z_ptr + row * dim + offsets, z.to(tl.bfloat16), mask=mask)
    elif WITH_SCALE:
        y = tl.where(mask, y, 0.0)
        if ROUND_SCALE_SQUARE:
            # Round y*y before reducing, as in the standalone scale kernel.
            # A BF16 cast alone does not prevent Triton from contracting it.
            square = tl.fma(y, y, tl.full((block_dim,), 0, tl.bfloat16)).to(tl.bfloat16)
        else:
            square = (y * y).to(tl.bfloat16)
        mean_square = (tl.sum(square, axis=0) / dim).to(tl.bfloat16)
        rstd = tl.rsqrt((mean_square + eps).to(tl.bfloat16).to(tl.float32)).to(
            tl.bfloat16
        )
        scale_weight = tl.load(scale_weight_ptr + offsets, mask=mask, other=0.0)
        scale = tl.load(
            scale_ptr + batch * scale_row_stride + offsets, mask=mask, other=0.0
        )
        z = (((y * rstd).to(tl.bfloat16) * scale_weight).to(tl.bfloat16) * scale).to(
            tl.bfloat16
        )
        tl.store(z_ptr + row * dim + offsets, z, mask=mask)


def _flat_row_stride(x: torch.Tensor) -> int | None:
    if x.dim() < 2 or x.stride(-1) != 1:
        return None
    row_stride = x.stride(-2)
    expected_stride = row_stride * x.shape[-2]
    for dim in range(x.dim() - 3, -1, -1):
        if x.stride(dim) != expected_stride:
            return None
        expected_stride *= x.shape[dim]
    return row_stride


def _can_use_operand(
    x: torch.Tensor, weight: torch.Tensor, other: torch.Tensor
) -> bool:
    return (
        x.is_cuda
        and weight.is_cuda
        and other.is_cuda
        and x.device == weight.device == other.device
        and x.dtype == weight.dtype == other.dtype == torch.bfloat16
        and x.dim() >= 2
        and 0 < x.shape[-1] <= MAX_HIDDEN_SIZE
        and x.numel() > 0
        and weight.shape == (x.shape[-1],)
        and weight.is_contiguous()
        and other.dim() >= 2
        and other.shape[-1] == x.shape[-1]
        and other.numel() > 0
        and _flat_row_stride(x) is not None
        and _flat_row_stride(other) is not None
    )


@replay_launches
def rmsnorm_scale(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    fp32_math: bool = False,
) -> torch.Tensor | None:
    """BF16-native ``RMSNorm(x) * scale``, or ``None``.

    With ``fp32_math``, ``RMSNorm(x) * (1 + scale)`` in FP32 from the raw scale.
    """
    if not _can_use_operand(x, weight, scale):
        return None

    dim = x.shape[-1]
    x_rows = x.numel() // dim
    scale_rows = scale.numel() // dim
    if x_rows % scale_rows != 0:
        return None

    x_row_stride = _flat_row_stride(x)
    scale_row_stride = _flat_row_stride(scale)
    if x_row_stride is None or scale_row_stride is None:
        return None

    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    with torch.get_device_module().device(x.device):
        _rmsnorm_scale_kernel[(x_rows,)](
            out.reshape(-1, dim),
            x,
            weight,
            scale,
            x_row_stride,
            scale_row_stride,
            x_rows // scale_rows,
            dim,
            eps,
            block_dim=triton.next_power_of_2(dim),
            FP32_MATH=fp32_math,
            num_warps=8,
        )
    return out


def rmsnorm_tanh_residual(
    x: torch.Tensor | PartialSum,
    gate: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    scale_weight: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    fp32_math: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """BF16-native ``residual + tanh(gate) * RMSNorm(x)``, or ``None``.

    ``x`` may be a two-rank row-parallel layer's ``PartialSum``, which the
    kernel adds as it reads. With ``scale``, also returns ``rmsnorm_scale`` of
    the result under ``scale_weight`` (same ``fp32_math`` contract).
    """
    x, peer = split_partials(x)
    return _rmsnorm_tanh_residual(
        x, peer, gate, residual, weight, eps, scale_weight, scale, fp32_math
    )


@replay_launches
def _rmsnorm_tanh_residual(
    x: torch.Tensor,
    peer: torch.Tensor | None,
    gate: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    scale_weight: torch.Tensor | None,
    scale: torch.Tensor | None,
    fp32_math: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    if not _can_use_operand(x, weight, gate):
        return None
    if (
        residual.device != x.device
        or residual.dtype != x.dtype
        or residual.shape != x.shape
        or _flat_row_stride(residual) is None
    ):
        return None
    if peer is not None and not (
        peer.shape == x.shape
        and peer.dtype == x.dtype
        and x.is_contiguous()
        and peer.is_contiguous()
    ):
        return None

    dim = x.shape[-1]
    x_rows = x.numel() // dim
    gate_rows = gate.numel() // dim
    if x_rows % gate_rows != 0:
        return None

    x_row_stride = _flat_row_stride(x)
    gate_row_stride = _flat_row_stride(gate)
    residual_row_stride = _flat_row_stride(residual)
    if x_row_stride is None or gate_row_stride is None or residual_row_stride is None:
        return None
    with_scale = scale is not None
    scale_row_stride = 0
    if with_scale:
        if (
            scale_weight is None
            or not _can_use_operand(x, scale_weight, scale)
            or scale.numel() // dim != gate_rows
        ):
            return None
        scale_row_stride = _flat_row_stride(scale)
        if scale_row_stride is None:
            return None

    scale_cc = (
        torch.cuda.get_device_capability(x.device)
        if with_scale and torch.version.cuda is not None
        else None
    )
    # SM100 only matches the standalone scale kernel at Z-Image's native width.
    fuse_scale = with_scale and (fp32_math or scale_cc != (10, 0) or dim == 3840)
    # The standalone reduction contracts differently across widths (e.g. 1000).
    round_scale_square = scale_cc in ((9, 0), (10, 0), (12, 0)) and dim in (1024, 3840)
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    scaled = (
        torch.empty_like(x, memory_format=torch.contiguous_format)
        if fuse_scale
        else out
    )
    with torch.get_device_module().device(x.device):
        _rmsnorm_tanh_residual_kernel[(x_rows,)](
            out.reshape(-1, dim),
            scaled.reshape(-1, dim),
            x,
            x if peer is None else peer,
            gate,
            residual,
            weight,
            scale_weight if with_scale else weight,
            scale if with_scale else gate,
            x_row_stride,
            gate_row_stride,
            residual_row_stride,
            scale_row_stride,
            x_rows // gate_rows,
            dim,
            eps,
            block_dim=triton.next_power_of_2(dim),
            HAS_PEER=peer is not None,
            WITH_SCALE=fuse_scale,
            ROUND_SCALE_SQUARE=fuse_scale and round_scale_square,
            FP32_MATH=fp32_math,
            num_warps=8,
        )
    if with_scale and not fuse_scale:
        scaled = rmsnorm_scale(out, scale_weight, scale, eps)
    return (out, scaled) if with_scale else out


__all__ = [
    "MAX_HIDDEN_SIZE",
    "rmsnorm_scale",
    "rmsnorm_tanh_residual",
]
