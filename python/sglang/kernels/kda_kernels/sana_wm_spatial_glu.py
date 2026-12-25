# SPDX-License-Identifier: Apache-2.0
"""NCHW biased depthwise convolution and GLU for SANA-WM."""

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import round_bf16_to_fp32


@triton.jit
def _sana_wm_spatial_glu_kernel(
    X,
    W,
    B,
    Y,
    C: tl.constexpr,
    H: tl.constexpr,
    WIDTH: tl.constexpr,
    BC: tl.constexpr,
    BS: tl.constexpr,
):
    batch = tl.program_id(2)
    channels = tl.program_id(1) * BC + tl.arange(0, BC)
    spatial = tl.program_id(0) * BS + tl.arange(0, BS)
    y = spatial // WIDTH
    x = spatial % WIDTH
    c_mask = channels < C
    valid_output = c_mask[:, None] & (spatial[None, :] < H * WIDTH)
    src = ((batch * 2 * C + channels[:, None]) * H * WIDTH) + spatial[None, :]
    sibling = C * H * WIDTH

    # CUDA's NCHW depthwise3x3 initializes the accumulator from bias. In
    # particular, moving it after the convolution's BF16 cast changes pixels.
    a = tl.load(B + channels, c_mask, other=0).to(tl.float32)[:, None]
    g = tl.load(B + channels + C, c_mask, other=0).to(tl.float32)[:, None]
    a = tl.broadcast_to(a, (BC, BS))
    g = tl.broadcast_to(g, (BC, BS))
    for kh in tl.static_range(3):
        for kw in tl.static_range(3):
            offset = (kh - 1) * WIDTH + kw - 1
            valid = (y + kh >= 1) & (y + kh <= H) & (x + kw >= 1) & (x + kw <= WIDTH)
            take = valid_output & valid[None, :]
            v1 = tl.load(X + src + offset, mask=take, other=0.0).to(tl.float32)
            v2 = tl.load(X + src + sibling + offset, mask=take, other=0.0).to(
                tl.float32
            )
            k = channels * 9 + kh * 3 + kw
            w1 = tl.load(W + k, c_mask, other=0.0).to(tl.float32)
            w2 = tl.load(W + k + C * 9, c_mask, other=0.0).to(tl.float32)
            a = tl.where(take, tl.fma(v1, w1[:, None], a), a)
            g = tl.where(take, tl.fma(v2, w2[:, None], g), g)
    a = round_bf16_to_fp32(a)
    g = round_bf16_to_fp32(g)
    silu = round_bf16_to_fp32(g * tl.sigmoid(g))
    target = (batch * C + channels[:, None]) * H * WIDTH + spatial[None, :]
    tl.store(Y + target, a * silu, mask=valid_output)


def sana_wm_spatial_glu(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Apply stride-one, zero-padded 3x3 and the checkpoint's two channel halves."""
    if not (
        x.ndim == 4
        and x.is_cuda
        and torch.version.hip is None
        and x.dtype is torch.bfloat16
        and weight.dtype == bias.dtype == x.dtype
        and x.device == bias.device == weight.device
        and x.is_contiguous()
        and weight.is_contiguous()
        and bias.is_contiguous()
        and x.shape[1] % 2 == 0
        and weight.shape == (x.shape[1], 1, 3, 3)
        and bias.shape == (x.shape[1],)
        and 0 < x.numel() < 2**31
    ):
        raise ValueError(
            "Expected a dense NCHW BF16 input, depthwise 3x3 weight and matching bias"
        )
    batch, channels, height, width = x.shape
    half = channels // 2
    out = x.new_empty((batch, half, height, width))
    bc, bs = 8, 128
    with torch.cuda.device(x.device):
        _sana_wm_spatial_glu_kernel[
            (triton.cdiv(height * width, bs), triton.cdiv(half, bc), batch)
        ](x, weight, bias, out, half, height, width, bc, bs, num_warps=4)
    return out
