"""Soft-clamped squared ReLU, ``relu(c * tanh(x / c))^2``, in one launch.

The soft clamp is taken in FP32 and rounded to the input dtype before the ReLU,
as in the eager spelling in ``clamped_relu2_reference``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

_BLOCK = 2048


@triton.jit
def _clamped_relu2_kernel(X, Y, n, clamp, inv_clamp, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    soft = (clamp * libdevice.tanh(x * inv_clamp)).to(tl.bfloat16)
    relu = tl.maximum(soft, 0.0).to(tl.float32)
    tl.store(Y + offs, (relu * relu).to(tl.bfloat16), mask=mask)


def clamped_relu2_reference(x: torch.Tensor, clamp_value: float) -> torch.Tensor:
    x = (clamp_value * torch.tanh(x.float() / clamp_value)).to(x.dtype)
    return torch.square(F.relu(x))


def clamped_relu2(x: torch.Tensor, clamp_value: float) -> torch.Tensor:
    """One launch for contiguous CUDA BF16 input, the eager ops otherwise."""
    if x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous():
        return clamped_relu2_reference(x, clamp_value)
    y = torch.empty_like(x)
    n = x.numel()
    if n:
        # Eager divides by a CPU scalar as a multiply by its FP32 reciprocal.
        inv_clamp = (
            torch.tensor(1.0, dtype=torch.float32)
            / torch.tensor(clamp_value, dtype=torch.float32)
        ).item()
        _clamped_relu2_kernel[(triton.cdiv(n, _BLOCK),)](
            x, y, n, float(clamp_value), inv_clamp, BLOCK=_BLOCK
        )
    return y
