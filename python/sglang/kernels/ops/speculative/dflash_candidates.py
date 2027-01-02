"""DFlash candidate top-k across a vocab-sharded head: two launches before the all-gather, one after.

``topk_packed`` takes each rank's local top-k (per-chunk top-k, then the row's top-k of those) and writes the
values and global ids as one FP32 row ``[k values | k ids]`` (ids are exact below 2**24), so the ranks exchange
them in a single all-gather; ``merge_candidates`` picks the global top-k from the gathered rows and applies the
draft's unary-logit transform (``tanh(v * multiplier / softcap) * softcap``). Ties go to the lower id.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.jit.utils import is_arch_support_pdl

MAX_PACKED_ID = 1 << 24


@triton.jit
def _merge_kernel(
    G,
    IDS,
    VALS,
    row_stride,
    rank_stride,
    multiplier,
    softcap,
    K: tl.constexpr,
    TP: tl.constexpr,
    KP: tl.constexpr,
    SOFTCAP: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, TP * KP)
    j = c % KP
    valid = j < K
    src = G + row * row_stride + (c // KP).to(tl.int64) * rank_stride + j
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    v = tl.load(src, mask=valid, other=float("-inf"))
    ids = tl.load(src + K, mask=valid, other=0.0)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    v = tl.where(valid, v, float("-inf"))
    for t in tl.static_range(K):
        m = tl.max(v, axis=0)
        # Ties go to the lowest rank, then the earlier local rank.
        pos = tl.min(tl.where(valid & (v == m), c, TP * KP), axis=0)
        sel = c == pos
        cid = tl.sum(tl.where(sel, ids, 0.0), axis=0)
        x = m * multiplier
        if SOFTCAP:
            x = libdevice.tanh(x / softcap) * softcap
        tl.store(IDS + row * K + t, cid.to(tl.int64))
        tl.store(VALS + row * K + t, x)
        valid = valid & ~sel
        v = tl.where(sel, float("-inf"), v)


@triton.jit
def _pack_candidates_kernel(
    VALS,
    IDS,
    OUT,
    start,
    val_row_stride,
    id_row_stride,
    K: tl.constexpr,
    KP: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, KP)
    valid = j < K
    val_ptr = VALS + row * val_row_stride + j
    id_ptr = IDS + row * id_row_stride + j
    out_base = OUT + row * (2 * K) + j
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    v = tl.load(val_ptr, mask=valid, other=0.0).to(tl.float32)
    i = tl.load(id_ptr, mask=valid, other=0).to(tl.int64)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out_base, v, mask=valid)
    tl.store(out_base + K, (i + start).to(tl.float32), mask=valid)


@triton.jit
def _chunk_topk_kernel(
    L, CV, CI, n_cols, row_stride, K: tl.constexpr, CH: tl.constexpr, KP: tl.constexpr
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    c = chunk * CH + tl.arange(0, CH)
    v = tl.load(
        L + row.to(tl.int64) * row_stride + c, mask=c < n_cols, other=float("-inf")
    ).to(tl.float32)
    out = (row * tl.num_programs(1) + chunk) * KP
    for t in tl.static_range(K):
        m = tl.max(v, axis=0)
        pos = tl.min(tl.where(v == m, c, n_cols), axis=0)
        tl.store(CV + out + t, m)
        tl.store(CI + out + t, pos)
        v = tl.where(c == pos, float("-inf"), v)


@triton.jit
def _row_topk_pack_kernel(
    CV, CI, P, start, n_cand, K: tl.constexpr, CP: tl.constexpr, KP: tl.constexpr
):
    row = tl.program_id(0)
    c = tl.arange(0, CP)
    # Chunks wrote KP slots each; only the first K of every chunk hold candidates.
    valid = (c < n_cand) & (c % KP < K)
    v = tl.load(CV + row * n_cand + c, mask=valid, other=float("-inf"))
    ids = tl.load(CI + row * n_cand + c, mask=valid, other=0)
    big = tl.full((CP,), 2147483647, tl.int32)
    for t in tl.static_range(K):
        m = tl.max(v, axis=0)
        # The lowest id among equal values: chunks hold disjoint, increasing id ranges.
        hit = valid & (v == m)
        cid = tl.min(tl.where(hit, ids, big), axis=0)
        tl.store(P + row * 2 * K + t, m)
        tl.store(P + row * 2 * K + K + t, (cid.to(tl.int64) + start).to(tl.float32))
        v = tl.where(hit & (ids == cid), float("-inf"), v)


def topk_packed(logits: torch.Tensor, k: int, start: int) -> torch.Tensor:
    """``[N, 2k]`` FP32: the top-k values of ``logits [N, V]`` in descending order, then their ids plus ``start``
    (the shard's first id)."""
    n, n_cols = logits.shape
    kp = triton.next_power_of_2(k)
    # One-warp programs over 1024 columns, then two warps per row: measured on MI355X at the TP4 Muse Spark
    # shard (50512 columns, k 16; 23 vs 51 us for torch.topk at 64 rows).
    ch = 1024
    n_chunks = triton.cdiv(n_cols, ch)
    cand_v = torch.empty((n, n_chunks * kp), device=logits.device, dtype=torch.float32)
    cand_i = torch.empty((n, n_chunks * kp), device=logits.device, dtype=torch.int32)
    _chunk_topk_kernel[(n, n_chunks)](
        logits, cand_v, cand_i, n_cols, logits.stride(0), k, ch, kp, num_warps=1
    )
    packed = torch.empty((n, 2 * k), device=logits.device, dtype=torch.float32)
    _row_topk_pack_kernel[(n,)](
        cand_v,
        cand_i,
        packed,
        start,
        n_chunks * kp,
        k,
        triton.next_power_of_2(n_chunks * kp),
        kp,
        num_warps=2,
    )
    return packed


def _launch_merge_candidates(
    gathered: torch.Tensor,
    n: int,
    k: int,
    *,
    tp: int,
    row_stride: int,
    rank_stride: int,
    multiplier: float,
    softcap,
):
    ids = torch.empty((n, k), device=gathered.device, dtype=torch.int64)
    vals = torch.empty((n, k), device=gathered.device, dtype=torch.float32)
    if n == 0:
        return ids, vals
    pdl_kwargs = {"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}
    _merge_kernel[(n,)](
        gathered,
        ids,
        vals,
        row_stride,
        rank_stride,
        float(multiplier),
        1.0 if softcap is None else float(softcap),
        K=k,
        TP=tp,
        KP=triton.next_power_of_2(k),
        SOFTCAP=softcap is not None,
        num_warps=1,
        **pdl_kwargs,
    )
    return ids, vals


def merge_candidates(
    gathered: torch.Tensor,
    k: int,
    *,
    multiplier: float,
    softcap,
):
    """Global top-k of the all-gathered packed rows ``[N, tp * 2k]``: int64 ids and FP32 transformed values, both
    ``[N, k]`` in descending value order."""
    n = gathered.shape[0]
    tp = gathered.shape[1] // (2 * k)
    return _launch_merge_candidates(
        gathered,
        n,
        k,
        tp=tp,
        row_stride=gathered.stride(0),
        rank_stride=2 * k,
        multiplier=multiplier,
        softcap=softcap,
    )


def pack_candidates(
    vals: torch.Tensor,
    ids: torch.Tensor,
    start: int,
) -> torch.Tensor:
    """Pack local top-k ``vals [N, K]`` and ``ids [N, K]`` into contiguous FP32 ``[N, 2K]``
    holding ``[vals_f32 | float32(ids + start)]`` for a single 16B-aligned all-gather."""
    n, k = vals.shape
    packed = torch.empty((n, 2 * k), device=vals.device, dtype=torch.float32)
    if n == 0:
        return packed
    if vals.stride(1) != 1:
        vals = vals.contiguous()
    if ids.stride(1) != 1:
        ids = ids.contiguous()
    pdl_kwargs = {"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}
    _pack_candidates_kernel[(n,)](
        vals,
        ids,
        packed,
        int(start),
        vals.stride(0),
        ids.stride(0),
        K=k,
        KP=triton.next_power_of_2(k),
        num_warps=1,
        **pdl_kwargs,
    )
    return packed


def merge_stacked_candidates(
    gathered: torch.Tensor,
    k: int,
    *,
    tp: int,
):
    """Global top-k from rank-major ``gathered [tp * N, 2K]`` FP32 without transposing.

    Returns ``(ids [N, K] int64, vals [N, K] fp32)`` in descending value order, with ties
    resolved to the lowest rank then earliest slot.
    """
    n = gathered.shape[0] // tp
    row_stride = gathered.stride(0)
    return _launch_merge_candidates(
        gathered,
        n,
        k,
        tp=tp,
        row_stride=row_stride,
        rank_stride=n * row_stride,
        multiplier=1.0,
        softcap=None,
    )
