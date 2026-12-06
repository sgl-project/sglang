from __future__ import annotations

from functools import lru_cache
from typing import Optional

import torch
import triton
import triton.language as tl

_WORKSPACE_BYTES = 128 * 1024 * 1024


@lru_cache(None)
def _sm_count(device_index: Optional[int]) -> int:
    if device_index is None:
        device_index = torch.musa.current_device()
    return max(
        1, int(torch.musa.get_device_properties(device_index).multi_processor_count)
    )


@triton.jit
def _pack_kernel(
    scores,
    lengths,
    starts,
    packed,
    stride,
    packed_width: tl.constexpr,
    topk: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    TILES: tl.constexpr,
    TASKS: tl.constexpr,
    CORES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for task in range(tl.program_id(0), TASKS, CORES):
        row = (task // TILES).to(tl.int64)
        cols = (task % TILES) * BLOCK + tl.arange(0, BLOCK)
        length = tl.load(lengths + row)
        start = 0
        if HAS_STARTS:
            start = tl.load(starts + row)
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
    CORES: tl.constexpr,
):
    for row_index in range(tl.program_id(0), ROWS, CORES):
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

    output = torch.empty((rows, topk), dtype=torch.int32, device=score.device)
    if rows == 0:
        return output
    if columns == 0:
        output.fill_(-1)
        return output
    if columns <= topk:
        ranks = torch.arange(topk, dtype=torch.int32, device=score.device)
        return torch.where(
            ranks.unsqueeze(0) < lengths.unsqueeze(1),
            ranks.unsqueeze(0),
            -1,
        ).to(torch.int32)

    cores = _sm_count(score.device.index)
    packed_width = triton.cdiv(columns, 32) * 32
    chunk = max(
        1,
        min(
            65535,
            _WORKSPACE_BYTES // (packed_width * score.element_size()),
        ),
    )
    block = min(8192, triton.next_power_of_2(packed_width))
    tiles = triton.cdiv(packed_width, block)
    for begin in range(0, rows, chunk):
        end = min(rows, begin + chunk)
        x = score[begin:end]
        lens = lengths[begin:end]
        out = output[begin:end]
        starts = lens if row_starts is None else row_starts[begin:end]
        packed = torch.empty(
            (end - begin, packed_width),
            dtype=score.dtype,
            device=score.device,
        )
        tasks = (end - begin) * tiles
        grid = min(cores, tasks)
        _pack_kernel[(grid,)](
            x,
            lens,
            starts,
            packed,
            x.stride(0),
            packed_width=packed_width,
            topk=topk,
            HAS_STARTS=row_starts is not None,
            TILES=tiles,
            TASKS=tasks,
            CORES=grid,
            BLOCK=block,
            num_warps=16,
        )
        _, indices = torch.topk(packed, topk, dim=1, sorted=False)
        grid = min(cores, end - begin)
        _finish_kernel[(grid,)](
            lens,
            indices,
            out,
            topk=topk,
            ROWS=end - begin,
            CORES=grid,
            num_warps=8,
        )
    return output
