"""Batch-invariant operations for MLU."""

import torch
import triton
import triton.language as tl
from torch_mlu.utils.batch_invariant import set_batch_invariant_mode


def softmax(
    input: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute batch-invariant softmax along the last dimension.

    Accepts a floating-point tensor and returns probabilities with the same
    shape, dtype and device. If provided, out must match these properties;
    the result is written to and returned from that buffer. Passing input
    itself as out computes the result in place.
    """
    with set_batch_invariant_mode():
        return torch.softmax(input, dim=-1, out=out)


def log_softmax(input: torch.Tensor) -> torch.Tensor:
    """Compute batch-invariant log-softmax along the last dimension."""
    with set_batch_invariant_mode():
        return torch.nn.functional.log_softmax(input, dim=-1)


@triton.jit
def _row_sums_kernel(
    input_ptr,
    output_ptr,
    input_row_stride,
    input_col_stride,
    num_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    acc = 0.0
    for col_offset in range(0, num_cols, BLOCK_SIZE):
        col_offsets = col_offset + tl.arange(0, BLOCK_SIZE)
        values = tl.load(
            input_ptr + row_idx * input_row_stride + col_offsets * input_col_stride,
            mask=col_offsets < num_cols,
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(values, axis=0)
    tl.store(output_ptr + row_idx, acc)


def row_sums(input: torch.Tensor) -> torch.Tensor:
    """Compute batch-invariant row sums along dim=1.

    Accepts a 2D floating-point tensor [batch_size, num_cols] and returns an FP32
    tensor [batch_size, 1] on the same device. Each row is reduced in fixed-size
    chunks to keep the reduction order independent of the batch size.
    """
    num_rows, num_cols = input.shape
    sums = torch.empty((num_rows, 1), dtype=torch.float32, device=input.device)
    _row_sums_kernel[(num_rows,)](
        input,
        sums,
        input.stride(0),
        input.stride(1),
        num_cols,
        BLOCK_SIZE=8192,
        num_warps=1,
        num_stages=2,
    )
    return sums


def cumsum(input: torch.Tensor) -> torch.Tensor:
    """Compute batch-invariant cumulative sums along dim=1.

    Accepts a 2D floating-point tensor [batch_size, num_cols] and returns an FP32
    tensor of the same shape. Each row is scanned separately to keep the scan
    shape fixed, avoiding MLU's rounding differences when the batch size changes.
    """
    if input.shape[0] > 1:
        return torch.cat(
            [row.cumsum(dim=1, dtype=torch.float32) for row in input.split(1)]
        )
    return input.cumsum(dim=1, dtype=torch.float32)
