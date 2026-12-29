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

MAX_PACKED_ID = 1 << 24


@triton.jit
def _merge_kernel(
    G,
    IDS,
    VALS,
    g_row_stride,
    g_col_stride,
    multiplier,
    softcap,
    K: tl.constexpr,
    TP: tl.constexpr,
    TP_P: tl.constexpr,
    KP: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, TP_P * KP)
    rank = c // KP
    j = c % KP
    alive = (rank < TP) & (j < K)
    col = rank.to(tl.int64) * (2 * K) + j.to(tl.int64)
    row_base = G + row * g_row_stride
    v = tl.load(row_base + col * g_col_stride, mask=alive, other=float("-inf"))
    ids = tl.load(row_base + (col + K) * g_col_stride, mask=alive, other=0.0)
    for t in tl.static_range(K):
        v_alive = tl.where(alive, v, float("-inf"))
        m = tl.max(v_alive, axis=0)
        # Ties go to the lowest rank, then the earlier local rank.
        hit = alive & (v == m)
        has_hit = tl.max(hit.to(tl.int32), axis=0) != 0
        hit = tl.where(has_hit, hit, alive)
        pos = tl.min(tl.where(hit, c, TP_P * KP), axis=0)
        sel = c == pos
        cid = tl.sum(tl.where(sel, ids, 0.0), axis=0)
        x = m * multiplier
        if SOFTCAP:
            x = libdevice.tanh(x / softcap) * softcap
        tl.store(IDS + row * K + t, cid.to(tl.int64))
        tl.store(VALS + row * K + t, x)
        alive = alive & (~sel)


@triton.jit
def _chunk_topk_kernel(
    L,
    CV,
    CI,
    n_cols,
    n_chunks,
    row_stride,
    col_stride,
    K: tl.constexpr,
    CH: tl.constexpr,
    KP: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // n_chunks
    chunk = pid % n_chunks
    c = (chunk * CH).to(tl.int32) + tl.arange(0, CH)
    alive = c < n_cols
    v = tl.load(
        L + row * row_stride + c.to(tl.int64) * col_stride,
        mask=alive,
        other=float("-inf"),
    ).to(tl.float32)
    out = pid * KP
    for t in tl.static_range(K):
        v_alive = tl.where(alive, v, float("-inf"))
        m = tl.max(v_alive, axis=0)
        hit = alive & (v == m)
        has_hit = tl.max(hit.to(tl.int32), axis=0) != 0
        hit = tl.where(has_hit, hit, alive)
        pos = tl.min(tl.where(hit, c, n_cols), axis=0)
        tl.store(CV + out + t, m)
        tl.store(CI + out + t, pos)
        alive = alive & (c != pos)


@triton.jit
def _row_topk_pack_kernel(
    CV,
    CI,
    P,
    start,
    n_cols,
    n_cand,
    K: tl.constexpr,
    CP: tl.constexpr,
    KP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, CP)
    # Chunks wrote KP slots each; only the first K of every chunk hold candidates.
    valid = (c < n_cand) & (c % KP < K)
    base = row * n_cand + c.to(tl.int64)
    v = tl.load(CV + base, mask=valid, other=float("-inf"))
    ids = tl.load(CI + base, mask=valid, other=n_cols)
    alive = valid & (ids < n_cols)
    big = tl.full((CP,), 2147483647, tl.int32)
    for t in tl.static_range(K):
        v_alive = tl.where(alive, v, float("-inf"))
        m = tl.max(v_alive, axis=0)
        # The lowest id among equal values: chunks hold disjoint, increasing id ranges.
        hit = alive & (v == m)
        has_hit = tl.max(hit.to(tl.int32), axis=0) != 0
        hit = tl.where(has_hit, hit, alive)
        cid = tl.min(tl.where(hit, ids, big), axis=0)
        tl.store(P + row * (2 * K) + t, m)
        tl.store(P + row * (2 * K) + K + t, (cid.to(tl.int64) + start).to(tl.float32))
        alive = alive & (ids != cid)


def topk_packed(logits: torch.Tensor, k: int, start: int) -> torch.Tensor:
    """``[N, 2k]`` FP32: the top-k values of ``logits [N, V]`` in descending order, then their ids plus ``start``
    (the shard's first id)."""
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D, got shape={tuple(logits.shape)}")
    n, n_cols = logits.shape
    if k < 0 or k > n_cols:
        raise ValueError(f"k must satisfy 0 <= k <= {n_cols}, got k={k}")
    if n == 0 or k == 0:
        return torch.empty((n, 2 * k), device=logits.device, dtype=torch.float32)

    kp = triton.next_power_of_2(k)
    # One-warp programs over 1024 columns, then two warps per row: measured on MI355X at the TP4 Muse Spark
    # shard (50512 columns, k 16; 23 vs 51 us for torch.topk at 64 rows).
    ch = 1024
    n_chunks = triton.cdiv(n_cols, ch)
    cand_v = torch.empty((n, n_chunks * kp), device=logits.device, dtype=torch.float32)
    cand_i = torch.empty((n, n_chunks * kp), device=logits.device, dtype=torch.int32)
    _chunk_topk_kernel[(n * n_chunks,)](
        logits,
        cand_v,
        cand_i,
        n_cols,
        n_chunks,
        logits.stride(0),
        logits.stride(1),
        k,
        ch,
        kp,
        num_warps=1,
    )
    packed = torch.empty((n, 2 * k), device=logits.device, dtype=torch.float32)
    _row_topk_pack_kernel[(n,)](
        cand_v,
        cand_i,
        packed,
        start,
        n_cols,
        n_chunks * kp,
        k,
        triton.next_power_of_2(n_chunks * kp),
        kp,
        num_warps=2,
    )
    return packed


def merge_candidates(
    gathered: torch.Tensor,
    k: int,
    *,
    multiplier: float,
    softcap,
):
    """Global top-k of the all-gathered packed rows ``[N, tp * 2k]``: int64 ids and FP32 transformed values, both
    ``[N, k]`` in descending value order."""
    if gathered.ndim != 2:
        raise ValueError(f"gathered must be 2D, got shape={tuple(gathered.shape)}")
    n, width = gathered.shape
    if k < 0:
        raise ValueError(f"k must be non-negative, got k={k}")
    if n == 0 or k == 0:
        return (
            torch.empty((n, k), device=gathered.device, dtype=torch.int64),
            torch.empty((n, k), device=gathered.device, dtype=torch.float32),
        )
    if width == 0 or width % (2 * k) != 0:
        raise ValueError(
            f"gathered.shape[1] ({width}) must be a positive multiple of 2 * k ({2 * k})"
        )

    tp = width // (2 * k)
    ids = torch.empty((n, k), device=gathered.device, dtype=torch.int64)
    vals = torch.empty((n, k), device=gathered.device, dtype=torch.float32)
    _merge_kernel[(n,)](
        gathered,
        ids,
        vals,
        gathered.stride(0),
        gathered.stride(1),
        float(multiplier),
        1.0 if softcap is None else float(softcap),
        k,
        tp,
        triton.next_power_of_2(tp),
        triton.next_power_of_2(k),
        softcap is not None,
        num_warps=1,
    )
    return ids, vals
