# SPDX-License-Identifier: Apache-2.0
"""Fused single-pass Triton kernels for 2x alias-free 12-tap sinc resampling.

BigVGAN vocoders apply ``UpSample1d(ratio=2, kernel_size=12)`` and
``DownSample1d(ratio=2, kernel_size=12)`` across ~127 activation layers per
decode. On CUDA with ``cudnn.deterministic=True``, ``F.conv_transpose1d(...,
groups=C)`` dispatches to cuDNN dgrad implicit GEMM with NCHW<->NHWC transpose
pairs on every call (~86 ms for a 5 s 32 kHz stereo clip on H200).

These kernels fuse replicate padding, the shared 12-tap Kaiser-sinc filter
(register-resident across all channels), stride-2 up/down resampling, ratio
scaling, and output cropping into one launch per op while accumulating in FP64
for strictly tighter FP64-oracle accuracy than eager FP32 convolutions.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

_BLOCK_T = 256


@triton.jit
def _alias_free_upsample1d_r2_k12_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    t_in,
    t_out,
    BLOCK_T: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    live = t < t_in
    x_row = x_ptr + row * t_in
    out_row = out_ptr + row * t_out
    t_max = t_in - 1

    even = tl.zeros((BLOCK_T,), dtype=tl.float64)
    odd = tl.zeros((BLOCK_T,), dtype=tl.float64)
    for m in tl.static_range(6):
        xe = tl.load(
            x_row + tl.minimum(tl.maximum(t + 2 - m, 0), t_max),
            mask=live,
            other=0.0,
        ).to(tl.float64)
        we = tl.load(w_ptr + (2 * m + 1)).to(tl.float64)
        even = even + xe * we

        xo = tl.load(
            x_row + tl.minimum(tl.maximum(t + 3 - m, 0), t_max),
            mask=live,
            other=0.0,
        ).to(tl.float64)
        wo = tl.load(w_ptr + (2 * m)).to(tl.float64)
        odd = odd + xo * wo

    even_f = (even * 2.0).to(tl.float32)
    odd_f = (odd * 2.0).to(tl.float32)
    interleaved = tl.reshape(tl.join(even_f, odd_f), (2 * BLOCK_T,))
    o_idx = pid_t * (2 * BLOCK_T) + tl.arange(0, 2 * BLOCK_T)
    tl.store(out_row + o_idx, interleaved, mask=o_idx < t_out)


@triton.jit
def _alias_free_downsample1d_s2_k12_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    t_in,
    t_out,
    BLOCK_T: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    q = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    live = q < t_out
    x_row = x_ptr + row * t_in
    out_row = out_ptr + row * t_out
    t_max = t_in - 1

    base = q * 2 - 5
    acc = tl.zeros((BLOCK_T,), dtype=tl.float64)
    for k in tl.static_range(12):
        idx = tl.minimum(tl.maximum(base + k, 0), t_max)
        xv = tl.load(x_row + idx, mask=live, other=0.0).to(tl.float64)
        wv = tl.load(w_ptr + k).to(tl.float64)
        acc = acc + xv * wv
    tl.store(out_row + q, acc.to(tl.float32), mask=live)


def alias_free_upsample1d_r2_k12(x: torch.Tensor, filt: torch.Tensor) -> torch.Tensor:
    """Fused ``UpSample1d(ratio=2, kernel_size=12)`` for ``[B, C, T]`` FP32 CUDA."""
    if x.ndim != 3 or x.dtype != torch.float32 or filt.dtype != torch.float32:
        raise ValueError(
            f"expected 3-D FP32 input and FP32 filter, got {x.shape}/{x.dtype} and {filt.dtype}"
        )
    if filt.numel() != 12:
        raise ValueError(f"expected 12 filter taps, got {filt.numel()}")
    batch, channels, t_in = x.shape
    t_out = t_in * 2
    out = torch.empty((batch, channels, t_out), device=x.device, dtype=torch.float32)
    if batch * channels == 0 or t_in == 0:
        return out
    grid = (batch * channels, triton.cdiv(t_in, _BLOCK_T))
    _alias_free_upsample1d_r2_k12_kernel[grid](
        x.contiguous(),
        filt.reshape(-1).contiguous(),
        out,
        t_in,
        t_out,
        BLOCK_T=_BLOCK_T,
    )
    return out


def alias_free_downsample1d_s2_k12(x: torch.Tensor, filt: torch.Tensor) -> torch.Tensor:
    """Fused ``LowPassFilter1d(stride=2, kernel_size=12, replicate pad)`` for ``[B, C, T]`` FP32 CUDA."""
    if x.ndim != 3 or x.dtype != torch.float32 or filt.dtype != torch.float32:
        raise ValueError(
            f"expected 3-D FP32 input and FP32 filter, got {x.shape}/{x.dtype} and {filt.dtype}"
        )
    if filt.numel() != 12:
        raise ValueError(f"expected 12 filter taps, got {filt.numel()}")
    batch, channels, t_in = x.shape
    t_out = (t_in + 5 + 6 - 12) // 2 + 1
    out = torch.empty((batch, channels, t_out), device=x.device, dtype=torch.float32)
    if batch * channels == 0 or t_out == 0:
        return out
    grid = (batch * channels, triton.cdiv(t_out, _BLOCK_T))
    _alias_free_downsample1d_s2_k12_kernel[grid](
        x.contiguous(),
        filt.reshape(-1).contiguous(),
        out,
        t_in,
        t_out,
        BLOCK_T=_BLOCK_T,
    )
    return out
