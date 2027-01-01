# SPDX-License-Identifier: Apache-2.0
"""Pi0.5 SM80 action AdaRMSNorm followed by per-token INT8 quantization.

For [1, 50, 1024] BF16 inputs and FP32 modulation, preserve the ATen
reduction order, separate multiply and add, and round to BF16 before
quantization. Verified equal INT8 values, FP32 scales and BF16 gates.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import mul_rn_f32
from sglang.kernels.ops.diffusion.norm.rmsnorm_cast_before_weight_bitexact import (
    _ordered_rstd,
)


@triton.jit
def _pi05_adapt(X, Mod, Q, S, G, EPS: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, 1024)
    x = tl.load(X + row * 1024 + c).to(tl.float32)
    scale = tl.load(Mod + c)
    shift = tl.load(Mod + 1024 + c)
    r = tl.sum(_ordered_rstd(X, 50, 1024, 1, 1, 0, EPS), 0)
    y = mul_rn_f32(mul_rn_f32(x, r), 1.0 + scale) + shift
    y = y.to(tl.bfloat16).to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(y), 0), 1e-10)
    q = tl.extra.cuda.libdevice.round(y * (127 / peak)).to(tl.int8)
    tl.store(Q + row * 1024 + c, q)
    tl.store(S + row, peak / 127)
    if row == 0:
        tl.store(G + c, tl.load(Mod + 2048 + c))


def pi05_adarms_quant(x, modulation, eps):
    if not (
        x.shape == (1, 50, 1024)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.is_cuda
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(x.device) == (8, 0)
        and modulation.shape == (1, 3072)
        and modulation.dtype == torch.float32
        and modulation.is_contiguous()
        and modulation.device == x.device
        and not x.is_neg()
        and not modulation.is_neg()
    ):
        raise ValueError("Invalid Pi0.5 AdaRMSNorm quantization inputs")
    q = x.new_empty((50, 1024), dtype=torch.int8)
    scales = x.new_empty((50, 1), dtype=torch.float32)
    gate = x.new_empty((1, 1, 1024))
    with torch.cuda.device(x.device):
        _pi05_adapt[(50,)](
            x, modulation, q, scales, gate, eps, num_warps=4, enable_fp_fusion=False
        )
    return q, scales, gate
