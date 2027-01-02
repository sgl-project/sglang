# SPDX-License-Identifier: Apache-2.0
"""Bit-exact fused ``clamp(x / 2 + 0.5, 0, 1)`` for decoded pixel tensors.

Replaces the three-kernel aten chain ``DivCompute`` -> ``AddCompute`` ->
``Clamp`` used by the decoding stage to normalize VAE output to ``[0, 1]``
(``decoding.py::_to_unit_range``). The eager chain rounds to the tensor dtype
after each op (fp32 opmath, one RNE round per kernel boundary), so the kernel
reproduces both roundings: fp32 ``mul.rn.f32`` by 0.5, cast to the dtype, fp32
add of 0.5, cast to the dtype, then the clamp on the cast value. fp32 inputs
have no intermediate cast; ``mul_rn_f32`` keeps the multiply opaque so the
compiler cannot contract it with the add into an FMA.

Three full-tensor passes (each read+write) collapse into one read+write:
~3.0x on the chain for video outputs (bandwidth-bound), 3 launches -> 1.
Callers verify the first sight per (dtype, shape) with a
``BitExactFusionGate``.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import mul_rn_f32, round_bf16_to_fp32

# 0 = fp32, 1 = bf16, 2 = fp16 (matches the aten opmath rounding boundary).
_DTYPE_CODE = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
_BLOCK = 2048


@triton.jit
def _round_dtype(value, DTYPE_CODE: tl.constexpr):
    if DTYPE_CODE == 1:
        return round_bf16_to_fp32(value)
    if DTYPE_CODE == 2:
        return value.to(tl.float16).to(tl.float32)
    return value


@triton.jit
def _unit_range_norm_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    DTYPE_CODE: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    # div_(2): fp32 product, rounded to the tensor dtype (bf16/fp16).
    t = _round_dtype(mul_rn_f32(x, 0.5), DTYPE_CODE)
    # add_(0.5): fp32 sum of the rounded value and 0.5, rounded again.
    t = _round_dtype(t + 0.5, DTYPE_CODE)
    t = tl.minimum(tl.maximum(t, 0.0), 1.0)
    tl.store(out_ptr + offs, t.to(out_ptr.dtype.element_ty), mask=mask)


def can_use_unit_range_norm(x: torch.Tensor) -> bool:
    """Fast path predicate: CUDA, contiguous, fp32/bf16/fp16, 32-bit offsets."""
    return (
        x.is_cuda
        and not (torch.is_grad_enabled() and x.requires_grad)
        and x.is_contiguous()
        and x.dtype in _DTYPE_CODE
        and x.numel() * x.element_size() < 2**31
    )


def unit_range_norm(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Return ``clamp(x / 2 + 0.5, 0, 1)`` bit-identical to the aten chain.

    ``out`` may alias ``x`` for an in-place normalize (each element is read
    and written by the same program only).
    """
    if out is None:
        out = torch.empty_like(x)
    n_elements = x.numel()
    grid = (triton.cdiv(n_elements, _BLOCK),)
    _unit_range_norm_kernel[grid](
        x,
        out,
        n_elements,
        BLOCK=_BLOCK,
        DTYPE_CODE=_DTYPE_CODE[x.dtype],
    )
    return out
