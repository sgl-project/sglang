from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

_WORKSPACE_BYTES = 128 * 1024 * 1024


@triton.jit
def _pack_kernel(
    scores,
    lengths,
    starts,
    packed,
    stride,
    packed_width: tl.constexpr,
    topk: tl.constexpr,
    TILES: tl.constexpr,
    TASKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for task in range(tl.program_id(0), TASKS, tl.num_programs(0)):
        row = (task // TILES).to(tl.int64)
        cols = (task % TILES) * BLOCK + tl.arange(0, BLOCK)
        length = tl.load(lengths + row)
        start = tl.load(starts + row) if starts is not None else 0
        values = tl.load(
            scores + row * stride + start + cols,
            cols < length,
            other=0.0,
        )
        # torch.topk does not define which tied entries it returns. Keep every
        # valid -inf entry ahead of the fixed-width padding so a long row can
        # never return a padding index.
        values = tl.where(values == -float("inf"), -3.402823466e38, values)
        values = tl.where(
            (cols < length) & (length > topk),
            values,
            -float("inf"),
        )
        tl.store(
            packed + row * packed_width + cols,
            values,
            cols < packed_width,
        )


@triton.jit
def _finish_kernel(
    lengths,
    indices,
    output,
    topk: tl.constexpr,
    ROWS: tl.constexpr,
):
    for row_index in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        row = row_index.to(tl.int64)
        length = tl.load(lengths + row)
        ranks = tl.arange(0, topk)
        if length <= topk:
            ids = tl.where(ranks < length, ranks, -1)
        else:
            ids = tl.load(indices + row * topk + ranks).to(tl.int32)
        tl.store(output + row * topk + ranks, ids)


def fast_topk_triton(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """MUSA implementation of the SGLang fast-top-k operator."""
    if topk not in (512, 2048):
        raise ValueError("fast_topk supports topk=512 or 2048")
    if (
        score.device.type != "musa"
        or score.dtype != torch.float32
        or score.ndim != 2
        or score.stride(1) != 1
    ):
        raise ValueError("score must be a MUSA FP32 2D tensor contiguous in columns")

    rows, columns = score.shape
    for tensor, name in ((lengths, "lengths"), (row_starts, "row_starts")):
        if tensor is None:
            continue
        if (
            tensor.device != score.device
            or tensor.dtype != torch.int32
            or tensor.shape != (rows,)
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name} must be contiguous int32 [{rows}]")

    if columns <= topk:
        ranks = torch.arange(topk, dtype=torch.int32, device=score.device)
        return torch.where(ranks < lengths[:, None], ranks, -1)

    output = score.new_empty((rows, topk), dtype=torch.int32)
    cores = torch.musa.get_device_properties(score.device).multi_processor_count
    packed_width = triton.cdiv(columns, 32) * 32
    row_bytes = packed_width * score.element_size()
    chunk = max(1, min(65535, _WORKSPACE_BYTES // row_bytes))
    block = min(8192, triton.next_power_of_2(packed_width))
    tiles = triton.cdiv(packed_width, block)
    for begin in range(0, rows, chunk):
        end = min(rows, begin + chunk)
        lens = lengths[begin:end]
        starts = None if row_starts is None else row_starts[begin:end]
        packed = score.new_empty((end - begin, packed_width))
        tasks = (end - begin) * tiles
        _pack_kernel[(min(cores, tasks),)](
            score[begin:end],
            lens,
            starts,
            packed,
            score.stride(0),
            packed_width=packed_width,
            topk=topk,
            TILES=tiles,
            TASKS=tasks,
            BLOCK=block,
            num_warps=16,
        )
        _, indices = torch.topk(packed, topk, dim=1, sorted=False)
        _finish_kernel[(min(cores, end - begin),)](
            lens, indices, output[begin:end], topk=topk, ROWS=end - begin, num_warps=8
        )
    return output
