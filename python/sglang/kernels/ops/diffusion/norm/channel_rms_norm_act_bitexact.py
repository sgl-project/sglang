# SPDX-License-Identifier: Apache-2.0
"""Bit-exact affine-free channel RMSNorm + activation (SiLU / ReLU / none).

The reference is ``rms_norm_channels``::

    variance = x.float().pow(2).mean(dim=1, keepdim=True)
    h = (x * torch.rsqrt(variance + eps)).to(x.dtype)
    # optional F.silu(h) / F.relu(h)

The fp32 channel reduction stays with aten (``torch.mean`` on the fp32
squares tensor), so its order is the reference's; the fused path replaces the
cast / square / broadcast multiply / round / SiLU passes with two Triton
launches: one writes ``fp32(x) * fp32(x)`` in ``x``'s own layout (aten's
``pow(x, 2)`` is one multiply), then a finish kernel reads that mean back,
replays ``x.dtype(x * rsqrt(mean + eps))`` (``cuda_rsqrtf``) at the eager
rounding boundary and applies the activation (aten's SiLU ``q / (1 + expf(-q))``
on the rounded value) before one store.

Contiguous channel-first bf16 activations (NCDHW or NCHW). CUDA only; callers
verify once per signature through a ``BitExactFusionGate`` and keep the eager
chain as the fallback.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import (
    cuda_rsqrtf,
    mul_rn_f32,
    round_bf16_to_fp32,
    silu_f32,
)

_MAX_CHANNELS = 4096
_SQUARE_BLOCK = 4096

# act codes shared with the module-side selector.
_ACT_CODES = {"none": 0, "silu": 1, "relu": 2}


@triton.jit
def _square_kernel(x_ptr, out_ptr, total, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, mul_rn_f32(x, x), mask=mask)


@triton.jit
def _finish_kernel(
    x_ptr,
    mean_ptr,
    out_ptr,
    n_rows,
    eps,
    C: tl.constexpr,
    ACT: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    col = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    row_mask = row < n_rows
    mask = row_mask[:, None] & (col < C)[None, :]
    # Channel-first store: channel stride is n_rows.
    offs = col[None, :].to(tl.int64) * n_rows + row[:, None]
    mean_sq = tl.load(mean_ptr + row, mask=row_mask, other=1.0)
    rstd = cuda_rsqrtf(mean_sq + eps)
    x = tl.load(x_ptr + offs, mask, 0).to(tl.float32)
    q = round_bf16_to_fp32(mul_rn_f32(x, tl.broadcast_to(rstd[:, None], ROWS, BLOCK_C)))
    if ACT == 1:
        y = silu_f32(q)
    elif ACT == 2:
        y = tl.maximum(q, 0.0)
    else:
        y = q
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask)


def can_use_channel_rms_norm_act(x: torch.Tensor, act: str) -> bool:
    """True when :func:`channel_rms_norm_act` supports ``x``. Never raises."""
    return (
        isinstance(x, torch.Tensor)
        and act in _ACT_CODES
        and x.is_cuda
        and torch.version.hip is None
        and not torch.compiler.is_compiling()
        and not (torch.is_grad_enabled() and x.requires_grad)
        and x.dtype == torch.bfloat16
        and x.dim() in (4, 5)
        and x.numel() > 0
        and 1 < x.shape[1] <= _MAX_CHANNELS
        and x.is_contiguous()
    )


def channel_rms_norm_act(
    x: torch.Tensor, eps: float, act: str = "silu"
) -> torch.Tensor:
    """``act(x.dtype(x * rsqrt(mean(x**2, dim=1, keepdim=True) + eps)))`` bit for bit.

    Guard with :func:`can_use_channel_rms_norm_act`.
    """
    if not (can_use_channel_rms_norm_act(x, act) and isinstance(eps, float)):
        raise ValueError(
            "unsupported input for channel_rms_norm_act: got x "
            f"{tuple(x.shape)}/{x.dtype} strides {tuple(x.stride())} act={act!r}"
        )
    batch, channels = x.shape[:2]
    n_rows = x.numel() // (batch * channels)
    squares = torch.empty_like(x, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _square_kernel[(triton.cdiv(x.numel(), _SQUARE_BLOCK),)](
            x, squares, x.numel(), BLOCK=_SQUARE_BLOCK
        )
        # aten's own reduction, so the mean order is the reference's.
        mean_sq = torch.mean(squares, dim=1, keepdim=True)
        del squares
        out = torch.empty_like(x)
        block_c = min(64, triton.next_power_of_2(channels))
        rows = 64
        grid = (triton.cdiv(n_rows, rows), triton.cdiv(channels, block_c))
        for n in range(batch):
            _finish_kernel[grid](
                x[n],
                mean_sq[n],
                out[n],
                n_rows,
                eps,
                C=channels,
                ACT=_ACT_CODES[act],
                ROWS=rows,
                BLOCK_C=block_c,
                num_warps=4,
            )
    return out


__all__ = ["can_use_channel_rms_norm_act", "channel_rms_norm_act"]
