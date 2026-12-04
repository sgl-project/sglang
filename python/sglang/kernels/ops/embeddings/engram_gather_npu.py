# SPDX-License-Identifier: Apache-2.0
"""Gather ModelSlim INT8 rows from a mapped Engram shard on Ascend A2/A3."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_int8_e8m0(
    weight_bases,
    scale_bases,
    ids,
    output,
    row_start,
    row_end,
    WIDTH: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    index = tl.load(ids + row).to(tl.int64)
    col = tl.arange(0, WIDTH)
    if (index >= row_start) & (index < row_end):
        local = index - row_start
        chunk = local // CHUNK
        offset = (local % CHUNK).to(tl.int32)
        weight = tl.load(weight_bases + chunk).to(tl.pointer_type(tl.int8))
        scale = tl.load(scale_bases + chunk).to(tl.pointer_type(tl.uint8))
        values = tl.load(weight + offset * WIDTH + col).to(tl.float32)
        group = tl.arange(0, WIDTH // 32)
        exponent = tl.load(scale + offset * (WIDTH // 32) + group).to(tl.int32) & 255
        # All INT8 values are exactly representable in BF16. Multiplying by
        # 2**(exponent - 127) shifts the biased exponent without rounding.
        # Construct BF16 bits so Ascend casts cannot flush a subnormal scale.
        bits = tl.reshape(values.to(tl.int32, bitcast=True) >> 16, (WIDTH // 32, 32))
        magnitude = bits & 0x7FFF
        scaled = magnitude + ((exponent[:, None] - 127) << 7)
        # The only nonzero subnormal result is +/-1 * 2^-127.
        scaled = tl.where(scaled == 0, 0x0040, tl.minimum(scaled, 0x7F80))
        scaled = tl.where(magnitude == 0, 0, scaled) | (bits & 0x8000)
        # The device-local torch path interprets exponent byte 255 as +inf.
        scaled = tl.where((exponent[:, None] == 255) & (magnitude == 0), 0x7FC0, scaled)
        result = (
            tl.reshape(scaled, (WIDTH,)).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        )
        tl.store(output + row * WIDTH + col, result)
    else:
        tl.store(output + row * WIDTH + col, 0)


def engram_gather_host_int8(
    weight_bases: torch.Tensor,
    scale_bases: torch.Tensor,
    ids: torch.Tensor,
    row_start: int,
    rows: int,
    width: int,
    chunk_rows: int,
) -> torch.Tensor:
    """Gather BF16 rows on Ascend, returning zero for IDs outside this TP shard.

    The two NPU vectors contain mapped base addresses for chunks of INT8
    weights and their per-32-column E8M0 scales. Chunking keeps offsets into
    each mapping within signed 32 bits even for multi-GiB shards.
    """
    assert ids.device.type == "npu" and ids.dtype in (torch.int32, torch.int64)
    assert weight_bases.device == scale_bases.device == ids.device
    assert weight_bases.dtype == scale_bases.dtype == torch.int64
    assert weight_bases.is_contiguous() and scale_bases.is_contiguous()
    assert width >= 32 and width & (width - 1) == 0
    assert chunk_rows > 0 and chunk_rows * width <= 2**30
    assert weight_bases.numel() == scale_bases.numel() == triton.cdiv(rows, chunk_rows)
    flat = ids.contiguous().view(-1)
    out = torch.empty((*ids.shape, width), device=ids.device, dtype=torch.bfloat16)
    if flat.numel():
        _gather_int8_e8m0[(flat.numel(),)](
            weight_bases,
            scale_bases,
            flat,
            out,
            row_start,
            row_start + rows,
            WIDTH=width,
            CHUNK=chunk_rows,
            num_warps=4,
        )
    return out
