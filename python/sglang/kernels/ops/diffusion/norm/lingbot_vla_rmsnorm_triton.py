# SPDX-License-Identifier: Apache-2.0
"""LingBot-VLA-2.0 Base RMSNorm with the Torch 2.8 CUDA reduction order.

The released model uses widths 128, 768 and 2560 in BF16 and FP32.
The Torch 2.8 reduction uses 32 lanes for these inputs with at least 16 rows.
The text path casts before applying the weight. The time-conditioned action
path keeps normalization and modulation in FP32 until the output store.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import device_guard
from sglang.kernels.numerics import cuda_rsqrtf, mul_rn_f32


@triton.jit
def _norm(
    X,
    W,
    G,
    B,
    Y,
    N: tl.constexpr,
    SEQ: tl.constexpr,
    EPS: tl.constexpr,
    MODULATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lanes = tl.arange(0, 32)
    # ATen 2.8 vectorizes dimensions strictly larger than 128.
    if N == 128:
        s = tl.full((32,), 0, tl.float32)
        for group in tl.static_range(4):
            x = tl.load(X + row * N + group * 32 + lanes).to(tl.float32)
            s += mul_rn_f32(x, x)
    else:
        acc = tl.full((32, 4), 0, tl.float32)
        for group in tl.static_range(N // 128):
            x = tl.load(
                X
                + row * N
                + group * 128
                + lanes[:, None] * 4
                + tl.arange(0, 4)[None, :]
            ).to(tl.float32)
            acc += mul_rn_f32(x, x)
        even, odd = tl.split(tl.reshape(acc, (32, 2, 2)))
        a, c = tl.split(even)
        b, d = tl.split(odd)
        s = ((a + b) + c) + d
    # Reduce the warp with offsets 1, 2, 4, 8, 16 (Torch 2.8 Reduce.cuh).
    for i in tl.static_range(5):
        s = s + tl.gather(s, lanes ^ (1 << i), 0)
    mean = tl.sum(tl.where(lanes == 0, s, 0), 0) * (1.0 / N)
    inv = cuda_rsqrtf(mean + EPS)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + col, col < N, 0).to(tl.float32)
    w = tl.load(W + col, col < N, 0).to(tl.float32)
    value = x * inv
    if MODULATE:
        gamma = tl.load(G + (row // SEQ) * N + col, col < N, 0).to(tl.float32)
        beta = tl.load(B + (row // SEQ) * N + col, col < N, 0).to(tl.float32)
        value = (1.0 + gamma) * (w * value) + beta
    else:
        value = w * value.to(X.dtype.element_ty).to(tl.float32)
    tl.store(Y + row * N + col, value, col < N)


def lingbot_vla_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    gamma: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
) -> torch.Tensor:
    if x.ndim < 2 or x.dtype not in (torch.float32, torch.bfloat16) or not x.is_cuda:
        raise ValueError("Expected CUDA BF16/FP32 rows for LingBot-VLA-2.0 RMSNorm")
    width = x.shape[-1]
    if width not in (128, 768, 2560):
        raise ValueError(f"Unsupported LingBot-VLA-2.0 Base norm width {width}")
    if weight.shape != (width,) or weight.device != x.device or weight.dtype != x.dtype:
        raise ValueError("RMSNorm weight must match the input width, dtype and device")
    if gamma is not None or beta is not None:
        if x.ndim != 3 or any(
            t is None
            or t.shape != (x.shape[0], width)
            or t.device != x.device
            or t.dtype != x.dtype
            for t in (gamma, beta)
        ):
            raise ValueError(
                "RMSNorm modulation requires matching [batch, width] gamma and beta"
            )
        gamma, beta = gamma.contiguous(), beta.contiguous()
    if x.numel() == 0:
        return torch.empty_like(x)
    if x.numel() // width < 16:
        raise ValueError("LingBot-VLA-2.0 RMSNorm requires at least 16 rows")
    x = x.contiguous()
    y = torch.empty_like(x)
    with device_guard(x):
        _norm[(x.numel() // width,)](
            x,
            weight.contiguous(),
            gamma,
            beta,
            y,
            width,
            x.shape[-2],
            eps,
            gamma is not None,
            triton.next_power_of_2(width),
            num_warps=1,
            enable_fp_fusion=False,
        )
    return y
