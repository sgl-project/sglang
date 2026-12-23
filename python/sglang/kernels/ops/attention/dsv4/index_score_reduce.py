"""Fused BF16 score epilogue with the CUDA Torch 32-head accumulation order.

Context-dependent strides stay runtime scalars to reuse kernels across lengths.
``fused_head_scores`` also computes the per-head dot products itself, so the
[rows, 32, width] BF16 scores are never written.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _head_product(
    scores,
    weights,
    row,
    columns,
    head: tl.constexpr,
    width,
    score_row,
    score_head,
    score_col: tl.constexpr,
    weight_row: tl.constexpr,
    weight_head: tl.constexpr,
):
    value = tl.load(
        scores + row * score_row + head * score_head + columns * score_col,
        columns < width,
        0,
    ).to(tl.float32)
    weight = tl.load(weights + row * weight_row + head * weight_head).to(tl.float32)
    return (tl.maximum(value, 0.0) * weight).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _reduce_32_heads(
    scores,
    weights,
    output,
    width,
    score_row,
    score_head,
    score_col: tl.constexpr,
    weight_row: tl.constexpr,
    weight_head: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * block + tl.arange(0, block)
    acc0 = tl.full((block,), 0.0, tl.float32)
    acc1 = tl.full((block,), 0.0, tl.float32)
    acc2 = tl.full((block,), 0.0, tl.float32)
    acc3 = tl.full((block,), 0.0, tl.float32)
    # Four interleaved accumulators match Torch Reduce.cuh (vt0=4) exactly.
    for group in tl.static_range(8):
        acc0 = acc0 + _head_product(
            scores,
            weights,
            row,
            columns,
            group * 4,
            width,
            score_row,
            score_head,
            score_col,
            weight_row,
            weight_head,
        )
        acc1 = acc1 + _head_product(
            scores,
            weights,
            row,
            columns,
            group * 4 + 1,
            width,
            score_row,
            score_head,
            score_col,
            weight_row,
            weight_head,
        )
        acc2 = acc2 + _head_product(
            scores,
            weights,
            row,
            columns,
            group * 4 + 2,
            width,
            score_row,
            score_head,
            score_col,
            weight_row,
            weight_head,
        )
        acc3 = acc3 + _head_product(
            scores,
            weights,
            row,
            columns,
            group * 4 + 3,
            width,
            score_row,
            score_head,
            score_col,
            weight_row,
            weight_head,
        )
    result = ((acc0 + acc1) + acc2) + acc3
    result = result.to(tl.bfloat16).to(tl.float32)
    tl.store(output + row * width + columns, result, columns < width)


def reduce_head_scores(
    scores: torch.Tensor, weights: torch.Tensor, *, overwrite_scores: bool = False
) -> torch.Tensor:
    """Reduce head scores, optionally reusing disposable score storage."""
    assert scores.ndim == 3 and weights.shape == scores.shape[:2]
    rows, heads, width = scores.shape
    # Width 1 uses a different Torch reduction order; width 0 has no columns.
    if (
        not scores.is_cuda
        or torch.version.hip is not None
        or scores.dtype != torch.bfloat16
        or weights.dtype != torch.bfloat16
        or heads != 32
        or width <= 1
        # Head-contiguous layouts also use Torch's parallel reduction order.
        or scores.stride(1) <= scores.stride(2)
    ):
        # Keep Torch's reduction layout and dtype promotion for other inputs.
        if (
            overwrite_scores
            and scores.is_contiguous()
            and scores.dtype == weights.dtype
            and not (scores.requires_grad or weights.requires_grad)
        ):
            scores.relu_().mul_(weights.unsqueeze(-1))
            return scores.sum(dim=1).float()
        return (scores.relu() * weights.unsqueeze(-1)).sum(dim=1).float()
    out = torch.empty((rows, width), device=scores.device, dtype=torch.float32)
    if rows:
        _reduce_32_heads[(rows, triton.cdiv(width, 256))](
            scores,
            weights,
            out,
            width,
            *scores.stride(),
            *weights.stride(),
            256,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


@triton.jit
def _fused_32_heads(
    q,
    k,
    weights,
    output,
    rows,
    width,
    q_row,
    q_head,
    k_row,
    weight_row: tl.constexpr,
    weight_head: tl.constexpr,
    dim: tl.constexpr,
    block_rows: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
    row_ok = row < rows
    row = row.to(tl.int64)
    columns = tl.program_id(1) * block + tl.arange(0, block)
    dims = tl.arange(0, dim)
    k_t = tl.load(
        k + columns[None, :].to(tl.int64) * k_row + dims[:, None],
        columns[None, :] < width,
        0,
    )
    acc0 = tl.full((block_rows, block), 0.0, tl.float32)
    acc1 = tl.full((block_rows, block), 0.0, tl.float32)
    acc2 = tl.full((block_rows, block), 0.0, tl.float32)
    acc3 = tl.full((block_rows, block), 0.0, tl.float32)
    for head in tl.static_range(32):
        q_h = tl.load(
            q + row[:, None] * q_row + head * q_head + dims[None, :],
            row_ok[:, None],
            0,
        )
        # The einsum's BF16 output, then _head_product's rounding.
        value = tl.dot(q_h, k_t).to(tl.bfloat16).to(tl.float32)
        weight = tl.load(weights + row * weight_row + head * weight_head, row_ok, 0)
        product = tl.maximum(value, 0.0) * weight.to(tl.float32)[:, None]
        product = product.to(tl.bfloat16).to(tl.float32)
        # Head h goes to accumulator h % 4, as in _reduce_32_heads.
        if head % 4 == 0:
            acc0 += product
        elif head % 4 == 1:
            acc1 += product
        elif head % 4 == 2:
            acc2 += product
        else:
            acc3 += product
    result = ((acc0 + acc1) + acc2) + acc3
    result = result.to(tl.bfloat16).to(tl.float32)
    tl.store(
        output + row[:, None] * width + columns[None, :],
        result,
        row_ok[:, None] & (columns[None, :] < width),
    )


def fused_head_scores(
    q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """``reduce_head_scores(einsum("bhd,nd->bhn", q, k), weights)`` without the
    [rows, heads, width] intermediate. q [rows, heads, dim], k [width, dim]."""
    rows, heads, dim = q.shape
    width = k.shape[0]
    if (
        not q.is_cuda
        or torch.version.hip is not None
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or weights.dtype != torch.bfloat16
        or heads != 32
        or dim not in (64, 128)
        or width <= 1
        or q.stride(2) != 1
        or k.stride(1) != 1
    ):
        scores = torch.einsum("bhd,nd->bhn", q, k)
        return reduce_head_scores(scores, weights, overwrite_scores=True)
    out = torch.empty((rows, width), device=q.device, dtype=torch.float32)
    if rows:
        # Tuned on A100: 1.2-1.4x faster than einsum + reduce at 4096-row chunks.
        block_rows, block = 64, 32
        _fused_32_heads[(triton.cdiv(rows, block_rows), triton.cdiv(width, block))](
            q,
            k,
            weights,
            out,
            rows,
            width,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            *weights.stride(),
            dim,
            block_rows,
            block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
