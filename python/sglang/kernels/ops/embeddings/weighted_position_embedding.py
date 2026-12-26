"""Interpolate and reorder a vision position table without a four-corner buffer."""

import torch
import triton
import triton.language as tl


@triton.jit
def _weighted_position_embedding(
    table, indices, weights, rows, output, n, dim: tl.constexpr, BLOCK: tl.constexpr
):
    dst = tl.program_id(0)
    src = tl.load(rows + dst)
    cols = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for i in tl.static_range(4):
        index = tl.load(indices + i * n + src)
        scale = tl.load(weights + i * n + src)
        values = tl.load(table + index * dim + cols, mask=cols < dim, other=0)
        # Match torch's rounded BF16 product before the FP32 reduction.
        acc += (values * scale).to(tl.bfloat16).to(tl.float32)
    tl.store(output + dst.to(tl.int64) * dim + cols, acc, mask=cols < dim)


def weighted_position_embedding(
    table: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    rows: torch.Tensor,
) -> torch.Tensor:
    """Gather four BF16 corners per patch and emit rows in final token order.

    Contiguous CUDA inputs. indices and weights hold four planes of N patches.
    rows maps each output token to its spatial patch, including repeated frames.
    """
    dim = table.shape[1]
    output = table.new_empty((rows.numel(), dim))
    _weighted_position_embedding[(rows.numel(),)](
        table,
        indices,
        weights,
        rows,
        output,
        indices.shape[1],
        dim,
        BLOCK=triton.next_power_of_2(dim),
        num_warps=4,
    )
    return output
