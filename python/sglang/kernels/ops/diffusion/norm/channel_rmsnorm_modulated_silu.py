# SPDX-License-Identifier: Apache-2.0
"""Bit-exact channel-first RMSNorm finish + modulation + SiLU (Kandinsky 6 SR upscaler).

Replaces the eager chain

    ``F.silu(norm(x) * y + b)``,  ``norm(x) = F.normalize(x.float(), dim=1).to(dtype) * scale * gamma``

with one Triton kernel per site. The fp32 L2 norm over channels stays with aten
(``x.float().norm(p=2, dim=1, keepdim=True)``) so the reduction order is the reference's;
the kernel replays the pointwise tail with the eager bf16 rounding points: after the
divide, the scale multiply, the gamma multiply, the ``* y`` multiply and the ``+ b`` add,
then aten's SiLU formula ``v / (1 + expf(-v))`` on the bf16 value. Contiguous
channel-first (NCHW/NCDHW) bf16 activations with bf16 modulation fields. Callers verify
once per signature through a ``BitExactFusionGate`` and keep the eager chain as fallback.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.srt.utils.custom_op import register_custom_op

_BLOCK = 512


@triton.jit
def _channel_rmsnorm_modulated_silu_kernel(
    x_ptr,
    norm_ptr,
    gamma_ptr,
    y_ptr,
    b_ptr,
    out_ptr,
    N,
    CHANNELS: tl.constexpr,
    SPATIAL: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = index < N
    dtype = x_ptr.dtype.element_ty
    channel = index // SPATIAL % CHANNELS
    norm_index = index // (CHANNELS * SPATIAL) * SPATIAL + index % SPATIAL
    value = tl.load(x_ptr + index, mask, 0).to(tl.float32)
    norm = tl.load(norm_ptr + norm_index, mask, 1)
    # F.normalize propagates a NaN column norm through the divide.
    norm = tl.maximum(norm, 1.0e-12, propagate_nan=tl.PropagateNan.ALL)
    weight = tl.load(gamma_ptr + channel, mask, 0).to(tl.float32)
    # F.normalize divides in FP32, then each eager op rounds its bf16 result.
    value = tl.div_rn(value, norm).to(dtype).to(tl.float32)
    value = (value * SCALE).to(dtype).to(tl.float32)
    value = (value * weight).to(dtype).to(tl.float32)
    y = tl.load(y_ptr + index, mask, 0).to(tl.float32)
    value = (value * y).to(dtype).to(tl.float32)
    b = tl.load(b_ptr + index, mask, 0).to(tl.float32)
    value = (value + b).to(dtype).to(tl.float32)
    out = value / (1.0 + tl.exp(-value))
    tl.store(out_ptr + index, out.to(dtype), mask)


def can_use_channel_rmsnorm_modulated_silu(x, gamma, y, b):
    return (
        x.is_cuda
        and torch.version.hip is None
        and not torch.compiler.is_compiling()
        and x.dtype is torch.bfloat16
        and x.ndim in (4, 5)
        and x.numel() > 0
        and x.is_contiguous()
        and y.shape == x.shape
        and y.dtype == x.dtype
        and y.device == x.device
        and y.is_contiguous()
        and b.shape == x.shape
        and b.dtype == x.dtype
        and b.device == x.device
        and b.is_contiguous()
        and gamma.device == x.device
        and gamma.dtype == x.dtype
        and gamma.shape == (x.shape[1],) + (1,) * (x.ndim - 2)
        and gamma.is_contiguous()
    )


def _fake_channel_rmsnorm_modulated_silu(x, gamma, scale, y, b):
    return torch.empty_like(x)


@register_custom_op(
    op_name="channel_rmsnorm_modulated_silu",
    mutates_args=[],
    fake_impl=_fake_channel_rmsnorm_modulated_silu,
)
def channel_rmsnorm_modulated_silu(
    x: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    y: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    """``silu(norm(x) * y + b)`` with ``norm(x) = F.normalize(x.float(), 2, dim=1) * scale * gamma``."""
    out = torch.empty_like(x)
    numel = x.numel()
    spatial = numel // (x.shape[0] * x.shape[1])
    with torch.cuda.device(x.device):
        _channel_rmsnorm_modulated_silu_kernel[(triton.cdiv(numel, _BLOCK),)](
            x,
            x.float().norm(p=2, dim=1, keepdim=True),
            gamma,
            y,
            b,
            out,
            numel,
            x.shape[1],
            spatial,
            float(scale),
            _BLOCK,
            enable_fp_fusion=False,
        )
    return out


__all__ = [
    "can_use_channel_rmsnorm_modulated_silu",
    "channel_rmsnorm_modulated_silu",
]
