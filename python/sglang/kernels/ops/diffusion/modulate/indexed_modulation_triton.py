# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import mul_rn_f32, round_bf16_to_fp32
from sglang.kernels.ops.diffusion.common.partial_sum import (
    PartialSum,
    PipelinedPartialSum,
    load_partial_sum,
    split_partials,
    wait_partials,
)

# Column tiles per row. One program per whole row padded to a power of two
# masked off 37.5% of MiniMax-H3's 5376-wide rows; 2048-wide tiles run both
# kernels ~10% faster on H200 (elementwise, so the bytes are unchanged).
_MAX_BLOCK_N = 2048


def _row_tiles(hidden_size: int) -> tuple[int, int]:
    block_n = min(_MAX_BLOCK_N, triton.next_power_of_2(hidden_size))
    return block_n, triton.cdiv(hidden_size, block_n)


@triton.jit
def _indexed_scale_shift_bf16_kernel(
    output_ptr,
    x_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    hidden_size,
    stride_x_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(
        tl.float32
    )
    shift = tl.load(
        shift_ptr + index * stride_shift_row + columns, mask=mask, other=0.0
    ).to(tl.float32)
    scale = tl.load(
        scale_ptr + index * stride_scale_row + columns, mask=mask, other=0.0
    ).to(tl.float32)

    one_plus_scale = round_bf16_to_fp32(1.0 + scale)
    scaled = round_bf16_to_fp32(x * one_plus_scale)
    tl.store(
        output_ptr + row * stride_x_row + columns,
        scaled + shift,
        mask=mask,
    )


@triton.jit
def _indexed_gate_bf16_kernel(
    output_ptr,
    x_ptr,
    gate_ptr,
    other_ptr,
    peer_ptr,
    indices_ptr,
    hidden_size,
    stride_output_row,
    stride_x_row,
    stride_gate_row,
    stride_other_row,
    stride_indices,
    BLOCK_N: tl.constexpr,
    HAS_PEER: tl.constexpr,
):
    # with HAS_PEER, other is the sum of two TP ranks' partials (other_ptr and
    # peer_ptr), rounded as their all-reduce leaves it
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(
        tl.float32
    )
    gate = tl.load(
        gate_ptr + index * stride_gate_row + columns, mask=mask, other=0.0
    ).to(tl.float32)
    other_offsets = row * stride_other_row + columns
    other = load_partial_sum(
        other_ptr + other_offsets, peer_ptr + other_offsets, mask, HAS_PEER
    ).to(tl.float32)

    gated = round_bf16_to_fp32(gate * other)
    tl.store(
        output_ptr + row * stride_output_row + columns,
        x + gated,
        mask=mask,
    )


def indexed_scale_shift_bf16_(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    rows, hidden_size = x.shape
    if rows == 0:
        return x
    block_n, tiles = _row_tiles(hidden_size)
    _indexed_scale_shift_bf16_kernel[(rows, tiles)](
        x,
        x,
        shift,
        scale,
        indices,
        hidden_size,
        x.stride(0),
        shift.stride(0),
        scale.stride(0),
        indices.stride(0),
        BLOCK_N=block_n,
        num_warps=4,
    )
    return x


def _launch_indexed_gate_bf16(
    output: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    peer: torch.Tensor | None,
    indices: torch.Tensor,
) -> None:
    rows, hidden_size = x.shape
    if rows == 0:
        return
    block_n, tiles = _row_tiles(hidden_size)
    _indexed_gate_bf16_kernel[(rows, tiles)](
        output,
        x,
        gate,
        other,
        other if peer is None else peer,
        indices,
        hidden_size,
        output.stride(0),
        x.stride(0),
        gate.stride(0),
        other.stride(0),
        indices.stride(0),
        BLOCK_N=block_n,
        HAS_PEER=peer is not None,
        num_warps=4,
    )


def _indexed_gate_bf16(
    output: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor | PartialSum,
    indices: torch.Tensor,
) -> torch.Tensor:
    rows = x.shape[0]
    if rows == 0:
        wait_partials(other)
        return output
    if isinstance(other, PipelinedPartialSum) and 0 < other.split_row < rows:
        split = other.split_row
        mine, peer = other.mine, other.theirs
        other.wait_first()
        _launch_indexed_gate_bf16(
            output[:split], x[:split], gate, mine[:split], peer[:split], indices[:split]
        )
        other.wait_rest()
        _launch_indexed_gate_bf16(
            output[split:], x[split:], gate, mine[split:], peer[split:], indices[split:]
        )
        return output
    wait_partials(other)
    other_t, peer = split_partials(other)
    _launch_indexed_gate_bf16(output, x, gate, other_t, peer, indices)
    return output


def indexed_gate_bf16_(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor | PartialSum,
    indices: torch.Tensor,
) -> torch.Tensor:
    """In place: ``x += bf16(gate[indices] * other)``. ``other`` may be a
    two-rank row-parallel layer's ``PartialSum``, which the kernel adds as it
    reads; both partials then need ``other``'s row stride."""
    return _indexed_gate_bf16(x, x, gate, other, indices)


def indexed_gate_bf16(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor | PartialSum,
    indices: torch.Tensor,
) -> torch.Tensor:
    """``indexed_gate_bf16_`` into a new tensor."""
    return _indexed_gate_bf16(torch.empty_like(x), x, gate, other, indices)


# FP32 modulation (serialized INT8 H3 keeps its AdaLN tables in FP32). Eager torch
# computes these in FP32 and rounds to BF16 once at the end; mul_rn_f32 keeps the
# product a separate rounding step so the following add cannot contract into an FMA.


@triton.jit
def _indexed_scale_shift_fp32_kernel(
    output_ptr,
    x_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    hidden_size,
    stride_x_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(
        tl.float32
    )
    shift = tl.load(
        shift_ptr + index * stride_shift_row + columns, mask=mask, other=0.0
    )
    scale = tl.load(
        scale_ptr + index * stride_scale_row + columns, mask=mask, other=0.0
    )

    scaled = mul_rn_f32(x, 1.0 + scale)
    tl.store(output_ptr + row * stride_x_row + columns, scaled + shift, mask=mask)


@triton.jit
def _indexed_gate_fp32_kernel(
    output_ptr,
    x_ptr,
    gate_ptr,
    other_ptr,
    indices_ptr,
    hidden_size,
    stride_output_row,
    stride_x_row,
    stride_gate_row,
    stride_other_row,
    stride_indices,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(
        tl.float32
    )
    gate = tl.load(gate_ptr + index * stride_gate_row + columns, mask=mask, other=0.0)
    other = tl.load(
        other_ptr + row * stride_other_row + columns, mask=mask, other=0.0
    ).to(tl.float32)

    tl.store(
        output_ptr + row * stride_output_row + columns,
        x + mul_rn_f32(gate, other),
        mask=mask,
    )


def indexed_scale_shift_fp32_(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """In place: x = bf16(x * (1 + scale[idx]) + shift[idx]) with FP32 shift/scale."""
    rows, hidden_size = x.shape
    if rows == 0:
        return x
    block_n, tiles = _row_tiles(hidden_size)
    _indexed_scale_shift_fp32_kernel[(rows, tiles)](
        x,
        x,
        shift,
        scale,
        indices,
        hidden_size,
        x.stride(0),
        shift.stride(0),
        scale.stride(0),
        indices.stride(0),
        BLOCK_N=block_n,
        num_warps=4,
    )
    return x


def _indexed_gate_fp32(
    output: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    rows, hidden_size = x.shape
    if rows == 0:
        return output
    block_n, tiles = _row_tiles(hidden_size)
    _indexed_gate_fp32_kernel[(rows, tiles)](
        output,
        x,
        gate,
        other,
        indices,
        hidden_size,
        output.stride(0),
        x.stride(0),
        gate.stride(0),
        other.stride(0),
        indices.stride(0),
        BLOCK_N=block_n,
        num_warps=4,
    )
    return output


def indexed_gate_fp32_(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    return _indexed_gate_fp32(x, x, gate, other, indices)


def indexed_gate_fp32(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    return _indexed_gate_fp32(torch.empty_like(x), x, gate, other, indices)
