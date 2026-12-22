# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Fused FP8 dequantization for Ascend Engram offload."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE

# E8M0 exponent zero represents 2**-127.
_E8M0_ZERO = 2.0**-127

@triton.jit
def _engram_offload_dequant_kernel(
    staging_ptr,
    scale_ptr,
    ids_ptr,
    out_ptr,
    num_embed,
    ids_c,
    ids_s0,
    ids_s1,
    DIM: tl.constexpr,
    BLK: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
):
    """Dequantize one gathered row per program: e4m3 codes times the row's
    e8m0 block scales, written bf16. ``staging`` holds ``entry_bytes == DIM``
    packed codes at ``row * DIM`` (A5 gathers codes only; scales are
    device-resident)."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, DIM)
    vals = tl.load(
        staging_ptr.to(tl.pointer_type(tl.float8e4nv)) + row * DIM + offs
    ).to(tl.float32)
    idx = tl.load(ids_ptr + (row // ids_c) * ids_s0 + (row % ids_c) * ids_s1).to(
        tl.int64
    )
    safe = (idx >= 0) & (idx < num_embed)
    exps = tl.load(
        scale_ptr.to(tl.pointer_type(tl.uint8))
        + tl.where(safe, idx, 0) * (DIM // BLK)
        + offs // BLK
    ).to(tl.int32)
    scale = (exps << 23).to(tl.float32, bitcast=True)
    scale = tl.where(exps == 0, E8M0_ZERO, scale)
    out = tl.where(safe, vals * scale, 0.0).to(tl.bfloat16)
    tl.store(out_ptr + row * DIM + offs, out)


def engram_offload_dequant(
    staging: torch.Tensor,
    scale: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
    *,
    num_embed: int,
) -> None:
    """Dequantize ``staging`` (uint8 [num_ids * DIM], one gathered 256B code row
    per id) with ``scale`` (uint8 [num_embed, DIM // BLK] e8m0 rows) into ``out``
    (bf16 [T, C, DIM]). One program per row."""
    num_rows = ids.numel()
    if num_rows == 0:
        return
    dim = out.shape[-1]
    assert dim & (dim - 1) == 0 and out.stride(-1) == 1, (dim, out.stride(-1))
    assert scale.shape[-1] == dim // FP8_BLOCK_SIZE, scale.shape
    assert staging.dtype == torch.uint8 and scale.dtype == torch.uint8
    _engram_offload_dequant_kernel[(num_rows,)](
        staging,
        scale,
        ids,
        out,
        num_embed,
        ids.shape[-1],
        ids.stride(0),
        ids.stride(-1),
        DIM=dim,
        BLK=FP8_BLOCK_SIZE,
        E8M0_ZERO=_E8M0_ZERO,
        num_warps=4,
    )
