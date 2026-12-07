"""Deterministic split-vocab softmax stats and fused top-p rescaling kernels.

Leaf Triton module with no ``sglang.srt`` imports so both ``dspark`` kernels
and ``dflash_utils`` can import it at module top level without import cycles.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Sized for SM90/SM100 occupancy; <=32 splits/row fits one warp.
SOFTMAX_STATS_BLOCK_V = 2048
SOFTMAX_STATS_TARGET_CTAS = 512
SOFTMAX_STATS_MAX_SPLITS = 32
_TOP_P_BLOCK_K = 128


@triton.jit
def combine_split_stats(stats_ptr, row, num_splits, BLOCK_S: tl.constexpr):
    """Combine per-split ``(max, sum_exp)`` pairs into ``(row_max, safe_max, sum_exp)``."""
    s = tl.arange(0, BLOCK_S)
    sbase = stats_ptr + (row.to(tl.int64) * num_splits + s) * 2
    p_max = tl.load(sbase, mask=s < num_splits, other=-float("inf"))
    p_sum = tl.load(sbase + 1, mask=s < num_splits, other=0.0)
    row_max = tl.max(p_max, axis=0)
    safe_max = tl.where(row_max > -float("inf"), row_max, 0.0)
    sum_exp = tl.sum(
        tl.where(p_max > -float("inf"), p_sum * tl.exp(p_max - safe_max), 0.0), axis=0
    )
    return row_max, safe_max, sum_exp


@triton.jit(do_not_specialize=["vocab", "chunk", "rows_per_request", "num_splits"])
def softmax_temp_stats_kernel(
    logits_ptr,
    temp_ptr,
    stats_ptr,
    vocab,
    chunk,
    rows_per_request,
    logits_row_stride,
    num_splits,
    BLOCK_V: tl.constexpr,
    EXACT_DIV: tl.constexpr = False,
):
    # Online max / sum-exp over one vocab chunk; lanes seeing only -inf keep sum 0.
    row, split = tl.program_id(0), tl.program_id(1)
    temp = tl.load(temp_ptr + row // rows_per_request).to(tl.float32)
    base = logits_ptr + row.to(tl.int64) * logits_row_stride
    start = split * chunk
    end = tl.minimum(start + chunk, vocab)
    m = tl.full([BLOCK_V], -float("inf"), tl.float32)
    acc = tl.zeros([BLOCK_V], tl.float32)
    for v0 in range(start, end, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        vals = tl.load(base + offs, mask=offs < end, other=-float("inf")).to(tl.float32)
        x = tl.div_rn(vals, temp) if EXACT_DIV else vals / temp
        m_new = tl.maximum(m, x)
        acc = tl.where(
            m_new > -float("inf"), acc * tl.exp(m - m_new) + tl.exp(x - m_new), 0.0
        )
        m = m_new
    row_max = tl.max(m, axis=0)
    sum_exp = tl.sum(
        tl.where(m > -float("inf"), acc * tl.exp(m - row_max), 0.0), axis=0
    )
    out = stats_ptr + (row.to(tl.int64) * num_splits + split) * 2
    tl.store(out, row_max)
    tl.store(out + 1, sum_exp)


@triton.jit(do_not_specialize=["topk_row_stride", "k_width", "num_splits"])
def _adjust_top_p_from_stats_kernel(
    topk_logits_ptr,
    topk_row_stride,
    stats_ptr,
    top_ps_ptr,
    out_ptr,
    k_width,
    num_splits,
    BLOCK_K: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Reduce per-split ``(max, sum_exp)`` stats and top-k logits into rescaled top-p."""
    row = tl.program_id(0).to(tl.int64)
    full_max, full_safe_max, full_sum_raw = combine_split_stats(
        stats_ptr, row, num_splits, BLOCK_S
    )
    row_max = full_max
    k_base = topk_logits_ptr + row * topk_row_stride
    for k0 in range(0, k_width, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_val = tl.load(k_base + k_offs, mask=k_offs < k_width, other=-float("inf")).to(
            tl.float32
        )
        row_max = tl.maximum(row_max, tl.max(k_val, axis=0))

    safe_max = tl.where(
        (row_max > -float("inf")) & (row_max < float("inf")), row_max, 0.0
    )
    full_sum = tl.where(
        (full_max > -float("inf")) & (full_max < float("inf")),
        full_sum_raw * tl.exp(full_safe_max - safe_max),
        0.0,
    )
    topk_sum = tl.full((), 0.0, tl.float32)
    for k0 in range(0, k_width, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_val = tl.load(k_base + k_offs, mask=k_offs < k_width, other=-float("inf")).to(
            tl.float32
        )
        topk_sum += tl.sum(
            tl.where(k_val > -float("inf"), tl.exp(k_val - safe_max), 0.0), axis=0
        )

    top_p = tl.load(top_ps_ptr + row).to(tl.float32)
    # Mathematically full_sum >= topk_sum; clamp ratio >= 1.0 so div.full.f32 vs
    # IEEE div.rn rounding cannot truncate a top_p=1.0 row.
    ratio = tl.maximum(full_sum / tl.where(topk_sum > 0.0, topk_sum, 1.0), 1.0)
    tl.store(
        out_ptr + row, tl.where(topk_sum > 0.0, tl.minimum(top_p * ratio, 1.0), 1.0)
    )


def row_softmax_temp_stats(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    rows_per_request: int = 1,
    *,
    exact_div: bool = False,
) -> tuple[torch.Tensor, int]:
    """Compute deterministic per-row ``(max, sum_exp)`` split stats for ``logits / temperatures``."""
    num_rows, vocab = int(logits.shape[0]), int(logits.shape[-1])
    if logits.stride(-1) != 1:
        logits = logits.contiguous()
    temps = temperatures.reshape(-1).to(torch.float32).contiguous()
    target_splits = min(
        SOFTMAX_STATS_MAX_SPLITS,
        triton.cdiv(SOFTMAX_STATS_TARGET_CTAS, max(num_rows, 1)),
    )
    chunk = (
        triton.cdiv(triton.cdiv(vocab, target_splits), SOFTMAX_STATS_BLOCK_V)
        * SOFTMAX_STATS_BLOCK_V
    )
    num_splits = triton.cdiv(vocab, chunk)
    stats = torch.empty(
        (num_rows, num_splits, 2), dtype=torch.float32, device=logits.device
    )
    if num_rows > 0:
        softmax_temp_stats_kernel[(num_rows, num_splits)](
            logits,
            temps,
            stats,
            vocab,
            chunk,
            rows_per_request,
            logits.stride(0),
            num_splits,
            BLOCK_V=SOFTMAX_STATS_BLOCK_V,
            EXACT_DIV=exact_div,
        )
    return stats, num_splits


def adjust_top_p_for_top_k_fused(
    scaled_topk_logits: torch.Tensor,
    full_logits: torch.Tensor,
    top_ps: torch.Tensor,
    temperatures: torch.Tensor,
) -> torch.Tensor:
    """Deterministic fused top-p rescaling over ``full_logits / temperatures``."""
    dev = full_logits.device
    num_rows = int(full_logits.shape[0]) if full_logits.ndim == 2 else -1
    if not (
        num_rows >= 0
        and full_logits.shape[1] > 0
        and full_logits.is_cuda
        and full_logits.is_floating_point()
        and scaled_topk_logits.ndim == 2
        and scaled_topk_logits.shape[0] == num_rows
        and scaled_topk_logits.shape[1] > 0
        and scaled_topk_logits.is_floating_point()
        and scaled_topk_logits.device == dev
        and top_ps.numel() == num_rows
        and top_ps.is_floating_point()
        and top_ps.device == dev
        and temperatures.numel() == num_rows
        and temperatures.is_floating_point()
        and temperatures.device == dev
    ):
        raise ValueError(f"invalid fused top-p inputs for {tuple(full_logits.shape)}")

    out = torch.empty((num_rows,), dtype=torch.float32, device=dev)
    if num_rows == 0:
        return out
    if scaled_topk_logits.stride(-1) != 1:
        scaled_topk_logits = scaled_topk_logits.contiguous()
    # Use IEEE div.rn so full-vocab stats match PyTorch's scaled_topk_logits division.
    stats, num_splits = row_softmax_temp_stats(
        full_logits, temperatures, rows_per_request=1, exact_div=True
    )
    _adjust_top_p_from_stats_kernel[(num_rows,)](
        scaled_topk_logits,
        scaled_topk_logits.stride(0),
        stats,
        top_ps.reshape(-1).to(torch.float32).contiguous(),
        out,
        int(scaled_topk_logits.shape[-1]),
        num_splits,
        BLOCK_K=_TOP_P_BLOCK_K,
        BLOCK_S=SOFTMAX_STATS_MAX_SPLITS,
    )
    return out


__all__ = [
    "SOFTMAX_STATS_BLOCK_V",
    "SOFTMAX_STATS_MAX_SPLITS",
    "SOFTMAX_STATS_TARGET_CTAS",
    "adjust_top_p_for_top_k_fused",
    "combine_split_stats",
    "softmax_temp_stats_kernel",
]
