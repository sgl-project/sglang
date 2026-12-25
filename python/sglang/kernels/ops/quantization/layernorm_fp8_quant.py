"""Fused LayerNorm + 1x128 UE8M0 FP8 block quantization for SM100 DeepGEMM."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_kernel import (
    create_per_token_group_quant_fp8_output_scale,
)


@triton.jit
def _layernorm_fp8_quant_ue8m0_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    q_out_ptr,
    s_out_ptr,
    stride_x_m,
    stride_q_m,
    aligned_m,
    eps,
    NUM_GROUPS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    PACKED_GROUPS: tl.constexpr,
    BLOCK_PG: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    K = NUM_GROUPS * 128
    row = tl.program_id(0).to(tl.int64)
    x_row_ptr = x_ptr + row * stride_x_m
    q_row_ptr = q_out_ptr + row * stride_q_m

    g = tl.arange(0, BLOCK_G)[:, None]
    c = tl.arange(0, 128)[None, :]
    g_mask = g < NUM_GROUPS
    cols = g * 128 + c

    # Single vectorized HBM load of the entire row [BLOCK_G, 128].
    vals = tl.load(x_row_ptr + cols, mask=g_mask, other=0.0).to(tl.float32)

    mean = tl.sum(vals) / K
    diff = tl.where(g_mask, vals - mean, 0.0)
    var = tl.sum(diff * diff) / K
    rstd = tl.rsqrt(var + eps)

    y = diff * rstd
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=g_mask, other=0.0).to(tl.float32)
        y = y * w
    if HAS_BIAS:
        b = tl.load(b_ptr + cols, mask=g_mask, other=0.0).to(tl.float32)
        y = y + b

    # Per-128-element UE8M0 block scale across all groups simultaneously.
    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-4)
    sf = amax / 448.0
    sf_bits = sf.to(tl.int32, bitcast=True)
    exp_u8 = tl.minimum(tl.maximum(((sf_bits + 0x7FFFFF) >> 23) & 0xFF, 1), 254)
    scale_f32 = (exp_u8 << 23).to(tl.float32, bitcast=True)

    q_vals = tl.clamp(y / scale_f32[:, None], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(q_row_ptr + cols, q_vals, mask=g_mask)

    # Pack 4 consecutive UE8M0 exponents per int32 in TMA column-major order.
    exp_masked = tl.where(tl.arange(0, BLOCK_G) < NUM_GROUPS, exp_u8, 0)
    exp_4 = tl.reshape(exp_masked, [BLOCK_PG, 4])
    shifts = (tl.arange(0, 4) * 8)[None, :]
    packed = tl.sum(exp_4 << shifts, axis=1)
    p = tl.arange(0, BLOCK_PG)
    tl.store(
        s_out_ptr + p.to(tl.int64) * aligned_m + row, packed, mask=p < PACKED_GROUPS
    )


def fused_layernorm_fp8_quant_ue8m0(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute LayerNorm(x, weight, bias, eps) and quantize to 1x128 UE8M0 FP8.

    Returns ``(q_fp8 [M, K] float8_e4m3fn, packed_scales [M, ceil(K/512)] int32)``
    with TMA-aligned column-major scale stride ``(1, ceil_align(M, 4))`` for SM100
    DeepGEMM block-FP8 GEMM. One program holds a whole row in registers, and
    ``tl.float8e4nv`` makes the kernel NVIDIA-only.
    """
    m, k = x.shape
    assert k % 128 == 0, f"K must be divisible by 128, got {k}"
    num_groups = k // 128
    block_g = max(4, triton.next_power_of_2(num_groups))
    packed_groups = (num_groups + 3) // 4
    block_pg = block_g // 4

    q_out = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    s_out = create_per_token_group_quant_fp8_output_scale(
        x.shape,
        x.device,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    if m > 0:
        num_warps = 8 if block_g >= 32 else 4
        _layernorm_fp8_quant_ue8m0_kernel[(m,)](
            x,
            weight if weight is not None else x,
            bias if bias is not None else x,
            q_out,
            s_out,
            x.stride(0),
            q_out.stride(0),
            s_out.stride(1),
            eps,
            NUM_GROUPS=num_groups,
            BLOCK_G=block_g,
            PACKED_GROUPS=packed_groups,
            BLOCK_PG=block_pg,
            HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None,
            num_warps=num_warps,
        )
    return q_out, s_out
