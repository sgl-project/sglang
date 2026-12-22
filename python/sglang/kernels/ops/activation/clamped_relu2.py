"""Soft-clamped squared ReLU, ``relu(c * tanh(x / c))^2``, optionally scaling each
row by its routing weight (non-gated MoE experts that weight the routes before
the down projection)."""

from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _clamped_relu2_kernel(
    x,
    weights,
    output,
    x_stride,
    out_stride,
    N: tl.constexpr,
    CLAMP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # int64: rows * stride can pass 2**31 for large batches.
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    value = tl.load(x + row * x_stride + cols, mask, other=0).to(tl.float32)
    dtype = x.dtype.element_ty
    # Round to the input dtype after each step, as the unfused torch reference does.
    if CLAMP is not None:
        value = (CLAMP * libdevice.tanh(value / CLAMP)).to(dtype).to(tl.float32)
    # Keep NaN as torch.relu does.
    value = tl.maximum(value, 0.0, propagate_nan=tl.PropagateNan.ALL)
    value = (value * value).to(dtype).to(tl.float32)
    if weights is not None:
        value *= tl.load(weights + row)
    tl.store(output + row * out_stride + cols, value, mask)


def clamped_relu2(
    x: torch.Tensor,
    clamp: Optional[float],
    output: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``output[r] = relu(clamp * tanh(x[r] / clamp))^2 * weights[r]`` for 2-D
    ``x``; no clamp when ``clamp`` is None, no scaling when ``weights`` is None
    (FP32 ``[rows]``). Rows of ``x`` and ``output`` must be dense."""
    rows, n = x.shape
    assert x.stride(-1) == 1 and output.stride(-1) == 1
    if rows:
        block = min(1024, triton.next_power_of_2(n))
        _clamped_relu2_kernel[(rows, triton.cdiv(n, block))](
            x,
            weights,
            output,
            x.stride(0),
            output.stride(0),
            n,
            None if clamp is None else float(clamp),
            block,
        )
    return output
