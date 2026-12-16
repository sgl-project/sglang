"""Exclude idle DP ranks and intra-rank MAX_LEN padding rows after global routing."""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl


@triton.jit
def _mask_idle_routes(
    Weights,
    Ids,
    Counts,
    N: tl.constexpr,
    RANK_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = tl.load(Counts + i // RANK_STRIDE, i < N, other=0) > 0
    # Do not even rewrite active rows: preserve weights and expert IDs exactly.
    tl.store(Weights + i, 0.0, (i < N) & ~live)
    tl.store(Ids + i, -1, (i < N) & ~live)


@triton.jit
def _mask_pad_routes(
    Weights,
    Ids,
    LiveRows,
    N: tl.constexpr,
    TOPK: tl.constexpr,
    ROWS_PER_RANK: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // TOPK
    rank = row // ROWS_PER_RANK
    pos = row % ROWS_PER_RANK
    live = pos < tl.load(LiveRows + rank, i < N, other=0)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    drop = (i < N) & ~live
    tl.store(Weights + i, 0.0, drop)
    tl.store(Ids + i, -1, drop)


def mask_dp_idle_routes_(weights, ids, request_counts):
    """Mask only wholly idle rank blocks in a MAX_LEN rank-major gather.

    Request counts are real runtime counts, never CUDA graph bucket sizes.
    Active ranks retain all their rows, including intra-rank padding. No gate
    GEMM shape, top-k selection, host synchronization or collective changes.
    """
    assert weights.ndim == ids.ndim == 2 and weights.shape == ids.shape
    assert weights.is_contiguous() and ids.is_contiguous()
    assert request_counts.ndim == 1 and request_counts.is_contiguous()
    assert request_counts.numel() > 0 and ids.shape[0] % request_counts.numel() == 0
    if ids.numel() == 0:
        return
    rank_stride = ids.numel() // request_counts.numel()
    if weights.is_cuda:
        _mask_idle_routes[(triton.cdiv(ids.numel(), 256),)](
            weights, ids, request_counts, ids.numel(), rank_stride, 256
        )
    else:
        inactive = (
            request_counts.repeat_interleave(ids.shape[0] // request_counts.numel())
            == 0
        )
        weights[inactive] = 0
        ids[inactive] = -1


def mask_dp_pad_routes_(weights, ids, live_row_counts):
    """Mask both wholly idle DP ranks and intra-rank MAX_LEN padding rows.

    ``live_row_counts`` holds each DP rank's actual live token rows in
    ``[0, rows_per_rank]``; rows ``[0, live_row_counts[r])`` of rank ``r`` are
    left untouched (bitwise identical), while rows ``[live_row_counts[r], rows_per_rank)``
    receive ``topk_ids = -1`` and ``topk_weights = 0.0`` so Humming indexed MoE
    skips them completely.
    """
    assert weights.ndim == ids.ndim == 2 and weights.shape == ids.shape
    assert weights.is_contiguous() and ids.is_contiguous()
    assert live_row_counts.ndim == 1 and live_row_counts.is_contiguous()
    num_ranks = live_row_counts.numel()
    assert num_ranks > 0 and ids.shape[0] % num_ranks == 0
    if ids.numel() == 0:
        return
    rows_per_rank = ids.shape[0] // num_ranks
    topk = ids.shape[1]
    if weights.is_cuda:
        use_pdl = is_arch_support_pdl()
        _mask_pad_routes[(triton.cdiv(ids.numel(), 256),)](
            weights,
            ids,
            live_row_counts,
            ids.numel(),
            topk,
            rows_per_rank,
            256,
            USE_PDL=use_pdl,
            launch_pdl=use_pdl,
        )
    else:
        pos = torch.arange(rows_per_rank, device=weights.device).repeat(num_ranks)
        limit = live_row_counts.repeat_interleave(rows_per_rank)
        inactive = pos >= limit
        weights[inactive] = 0
        ids[inactive] = -1
