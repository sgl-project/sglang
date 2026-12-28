# SPDX-License-Identifier: Apache-2.0
"""Single-token BF16 GEMV for SM90 that streams its weights while the producer of its input still runs."""

from __future__ import annotations

import enum
from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# One warp-wide 16-byte access covers 256 BF16 columns.
_CHUNK = 256
# Ten 16-byte weight vectors take 40 registers of a thread.
_MAX_STEPS = 10
_MAX_K = 10240


class GemvPrologue(enum.Enum):
    """Mirrors GemvPrologue in csrc/gemm/bf16_stream_gemv.cuh."""

    BF16_X = enum.auto()
    SCALED_X = enum.auto()
    SCALED_HEADS = enum.auto()
    RESIDUAL_RMSNORM = enum.auto()


class GemvEpilogue(enum.Enum):
    """Mirrors GemvEpilogue in csrc/gemm/bf16_stream_gemv.cuh."""

    NONE = enum.auto()
    SWIGLU = enum.auto()
    CONV1D_SILU = enum.auto()
    RESIDUAL_NORM = enum.auto()


def bf16_stream_gemv_supported(k: int) -> bool:
    """Whether [N, k] weights fit the kernel: SM90 and rows made of whole 512-byte chunks."""
    if not current_arch().is_sm(9, 0) or not 0 < k <= _MAX_K or k % _CHUNK:
        return False
    # A row whose chunk count is a large prime needs one warp per chunk.
    return _tile(k, 1)[1] <= 32


def _tile(k: int, parts: int) -> tuple[int, int]:
    chunks = k // _CHUNK
    slices = 1
    while chunks % slices or chunks // slices * parts > _MAX_STEPS:
        slices += 1
    # RESIDUAL_NORM adds over the row groups with warp shuffles, which need a power of two.
    groups = max(1, 16 // slices // parts)
    return 1 << (groups.bit_length() - 1), slices


@cache_once
def _jit_bf16_stream_gemv_module(
    n: int,
    k: int,
    prologue: GemvPrologue,
    epilogue: GemvEpilogue,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Module:
    if not bf16_stream_gemv_supported(k):
        raise ValueError(f"bf16_stream_gemv needs SM90 and a supported K, got K={k}")
    parts = 2 if epilogue is GemvEpilogue.SWIGLU else 1
    args = make_cpp_args(
        n, k, *_tile(k, parts), prologue.name, epilogue.name, True, out_dtype
    )
    return load_jit(
        "bf16_stream_gemv",
        *args,
        cuda_files=["gemm/bf16_stream_gemv.cuh"],
        cuda_wrappers=[("run", f"Bf16StreamGemvKernel<{args}>::run")],
    )


def _empty_out(
    weight: torch.Tensor,
    epilogue: GemvEpilogue,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    n = weight.shape[0]
    out_dim = n // 2 if epilogue is GemvEpilogue.SWIGLU else n
    return torch.empty((1, out_dim), dtype=out_dtype, device=weight.device)


def _x_prologue(squares: torch.Tensor | None) -> GemvPrologue:
    if squares is None:
        return GemvPrologue.BF16_X
    return GemvPrologue.SCALED_X if squares.dim() == 1 else GemvPrologue.SCALED_HEADS


def bf16_stream_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    squares: torch.Tensor | None = None,
    eps: float = 0.0,
    epilogue: GemvEpilogue = GemvEpilogue.NONE,
    conv_tail: torch.Tensor | None = None,
    conv_weight: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """x[1, K] @ weight[N, K]^T with FP32 accumulation, then the epilogue. out_dtype is BF16 or FP32.

    squares holds FP32 partial sums whose total s scales x by rsqrt(s / dim + eps): [S] for all of x, or [K / 128, 16]
    for heads of 128. CONV1D_SILU takes conv_weight[C, 4] and updates conv_tail[C, 3] in place.
    """
    out = _empty_out(weight, epilogue, out_dtype)
    module = _jit_bf16_stream_gemv_module(
        *weight.shape, _x_prologue(squares), epilogue, out_dtype
    )
    module.run(
        x,
        squares,
        None,
        None,
        None,
        weight,
        out,
        None,
        conv_tail,
        conv_weight,
        eps,
    )
    return out


def bf16_stream_gemv_residual_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    squares: torch.Tensor | None = None,
    eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """residual[1, N] += x @ weight^T in place, then the RMSNorm of residual without its scale.

    Returns the BF16 row residual * (1 + norm_weight) and its partial sums of squares, which are the x and squares of
    the next bf16_stream_gemv. squares and eps scale this x as they do there.
    """
    epilogue = GemvEpilogue.RESIDUAL_NORM
    n, k = weight.shape
    out = _empty_out(weight, epilogue)
    squares_out = torch.empty(n // _tile(k, 1)[0], device=weight.device)
    module = _jit_bf16_stream_gemv_module(n, k, _x_prologue(squares), epilogue)
    module.run(
        x,
        squares,
        None,
        norm_weight,
        residual,
        weight,
        out,
        squares_out,
        None,
        None,
        eps,
    )
    return out, squares_out


def residual_rmsnorm_stream_gemv(
    residual: torch.Tensor,
    delta: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    weight: torch.Tensor,
    *,
    epilogue: GemvEpilogue = GemvEpilogue.NONE,
    conv_tail: torch.Tensor | None = None,
    conv_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """h = residual + delta in FP32, y = rmsnorm(h) * (1 + norm_weight) @ weight^T. Returns (h, epilogue(y)).

    CONV1D_SILU takes conv_weight[C, 4] and updates conv_tail[C, 3] in place.
    """
    out = _empty_out(weight, epilogue)
    updated = residual if delta is None else torch.empty_like(residual)
    module = _jit_bf16_stream_gemv_module(
        *weight.shape, GemvPrologue.RESIDUAL_RMSNORM, epilogue
    )
    module.run(
        delta,
        None,
        residual,
        norm_weight,
        None if delta is None else updated,
        weight,
        out,
        None,
        conv_tail,
        conv_weight,
        eps,
    )
    return updated, out
