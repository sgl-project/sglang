# SPDX-License-Identifier: Apache-2.0
"""Packed BF16 SwiGLU to NVFP4 with swizzled block scales and per-token alpha."""

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.quantization.mxfp8_swizzled_triton import _mx_scale_offsets


@triton.jit
def _rcp(gate):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0,$1;",
        constraints="=f,f",
        args=[gate],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _silu_mul_nvfp4_kernel(
    x_ptr,
    payload_ptr,
    scales_ptr,
    alpha_ptr,
    global_scale_inv_ptr,
    weight_scale_ptr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    base = row.to(tl.int64) * (2 * HIDDEN)
    gate = tl.load(x_ptr + base + col, col < HIDDEN, 0.0).to(tl.float32)
    up = tl.load(x_ptr + base + HIDDEN + col, col < HIDDEN, 0.0).to(tl.float32)
    # Match the two BF16 rounding points in H3 before reducing each row.
    act = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    product = (act * up).to(tl.bfloat16).to(tl.float32)
    block = tl.reshape(product, (BLOCK // 16, 16))
    block_max = tl.max(tl.abs(block), 1)
    row_max = tl.max(block_max, 0)
    scale = row_max * tl.load(global_scale_inv_ptr)
    tl.store(alpha_ptr + row, scale * tl.load(weight_scale_ptr))
    # FlashInfer fast math rounds the reciprocal twice before encoding E2M1.
    encode = tl.where(row_max == 0.0, 3.4028234e38, _rcp(scale))
    block_scale = (encode * (block_max * _rcp(tl.full((), 6.0, tl.float32)))).to(
        tl.float8e4nv
    )
    groups = tl.arange(0, BLOCK // 16)
    tl.store(
        scales_ptr + _mx_scale_offsets(row, groups, HIDDEN // 64),
        block_scale.to(tl.uint8, bitcast=True),
        groups < HIDDEN // 16,
    )
    sf32 = block_scale.to(tl.float32)
    inv = tl.where(sf32 == 0.0, 0.0, _rcp(sf32 * _rcp(encode)))
    pairs = tl.reshape(block * inv[:, None], (BLOCK // 2, 2))
    left, right = tl.split(pairs)
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp,$2,$1; mov.b32 $0,{tmp,tmp,tmp,tmp}; }",
        constraints="=r,f,f",
        args=[left, right],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    offsets = tl.arange(0, BLOCK // 2)
    tl.store(
        payload_ptr + row.to(tl.int64) * (HIDDEN // 2) + offsets,
        packed.to(tl.uint8),
        offsets < HIDDEN // 2,
    )


def can_use_silu_mul_nvfp4(x: torch.Tensor) -> bool:
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[0] > 0
        and x.shape[0] % 128 == 0
        and x.shape[1] in (14336, 28672)
        and x.is_contiguous()
        and not torch.compiler.is_compiling()
    ):
        return False
    arch = current_arch()
    return arch.cuda is not None and arch.cuda.sm_version in (100, 103)


def silu_mul_nvfp4(
    x: torch.Tensor, global_scale_inv: torch.Tensor, weight_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize whole 128-row tiles using standard NVFP4 fast math."""
    result = try_silu_mul_nvfp4(x, global_scale_inv, weight_scale)
    if result is None:
        raise ValueError("Unsupported SwiGLU NVFP4 shape, dtype or device")
    return result


def try_silu_mul_nvfp4(
    x: torch.Tensor, global_scale_inv: torch.Tensor, weight_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if not can_use_silu_mul_nvfp4(x):
        return None
    for scale in (global_scale_inv, weight_scale):
        if (
            scale.numel() != 1
            or scale.dtype != torch.float32
            or scale.device != x.device
        ):
            raise ValueError("Expected a single FP32 scale on the input device")
    n, twice = x.shape
    d = twice // 2
    q = torch.empty((n, d // 2), device=x.device, dtype=torch.uint8)
    s = torch.empty((n, d // 16), device=x.device, dtype=torch.uint8)
    t = torch.empty((n,), device=x.device, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _silu_mul_nvfp4_kernel[(n,)](
            x,
            q,
            s,
            t,
            global_scale_inv,
            weight_scale,
            d,
            triton.next_power_of_2(d),
            num_warps=8,
        )
    return q, s, t
