# SPDX-License-Identifier: Apache-2.0
"""Packed tanh GELU and multiply, then per-token symmetric INT8.

Match GeluAndMul's tanh approximation and BF16 store before reducing in FP32.
Checked for equal INT8 values and scales on SM80 at (50, 8192) and (918, 32768).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _pi05_gelu_quant(X, Q, S, N: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, N)
    ptr = X + row * (2 * N) + col
    x = tl.load(ptr).to(tl.float32)
    up = tl.load(ptr + N).to(tl.float32)
    inner = 0.79788456080286536 * (x + 0.044715 * x * x * x)
    t = tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;",
        constraints="=f,f",
        args=[inner],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    # Preserve the BF16 boundary of the separate GELU kernel.
    y = (x * (0.5 * (1.0 + t)) * up).to(tl.bfloat16).to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(y), 0), 1e-10)
    q = tl.extra.cuda.libdevice.round(y * (127 / peak)).to(tl.int8)
    tl.store(Q + row * N + col, q)
    tl.store(S + row, peak / 127)


def pi05_gelu_quant(x):
    """Consume packed BF16 gate/up and preserve the intermediate BF16 rounding."""
    if (
        x.ndim != 2
        or x.shape[1] not in (8192, 32768)
        or not x.is_contiguous()
        or x.is_neg()
        or not x.is_cuda
        or torch.version.cuda is None
        or torch.cuda.get_device_capability(x.device) != (8, 0)
        or x.dtype != torch.bfloat16
        or not 0 < x.numel() < 2**31
    ):
        raise ValueError("Invalid Pi0.5 gate/up layout")
    m, d = x.shape
    q = x.new_empty((m, d // 2), dtype=torch.int8)
    scales = x.new_empty((m, 1), dtype=torch.float32)
    with torch.cuda.device(x.device):
        _pi05_gelu_quant[(m,)](x, q, scales, d // 2, num_warps=16, num_stages=1)
    return q, scales
