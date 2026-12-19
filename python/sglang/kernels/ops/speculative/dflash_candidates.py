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
    g_stride_0,
    g_stride_1,
    multiplier,
    softcap,
    K: tl.constexpr,
    TP: tl.constexpr,
    KP: tl.constexpr,
    TOTAL_PAD: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, TOTAL_PAD)
    rank = c // KP
    j = c % KP
    alive = (rank < TP) & (j < K)
    col_off = (rank * (2 * K) + j).to(tl.int64)
    src = G + row * g_stride_0 + col_off * g_stride_1
    v = tl.load(src, mask=alive, other=float("-inf"))
    ids = tl.load(src + K * g_stride_1, mask=alive, other=0.0)
    for t in tl.static_range(K):
        v_cur = tl.where(alive, v, float("-inf"))
        m = tl.max(v_cur, axis=0)
        # Ties go to the lowest rank, then the earlier local rank.
        pos = tl.min(tl.where(alive & (v_cur == m), c, TOTAL_PAD), axis=0)
        sel = c == pos
        cid = tl.sum(tl.where(sel, ids, 0.0), axis=0)
        x = m * multiplier
        if SOFTCAP:
            x = libdevice.tanh(x / softcap) * softcap
        tl.store(IDS + row * K + t, cid.to(tl.int64))
        tl.store(VALS + row * K + t, x)
        alive = alive & ~sel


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
    GRID_STRIDE_Y: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chunk0 = tl.program_id(1)
    grid_y = tl.num_programs(1)
    n_chunks_i64 = tl.full((), n_chunks, dtype=tl.int64)
    iters = tl.cdiv(n_chunks - chunk0, grid_y) if GRID_STRIDE_Y else 1
    for step in range(iters):
        chunk = chunk0 + step * grid_y if GRID_STRIDE_Y else chunk0
        c = chunk * CH + tl.arange(0, CH)
        alive = c < n_cols
        v = tl.load(
            L + row * row_stride + c.to(tl.int64) * col_stride,
            mask=alive,
            other=float("-inf"),
        ).to(tl.float32)
        out = (row * n_chunks_i64 + chunk.to(tl.int64)) * KP
        for t in tl.static_range(K):
            v_cur = tl.where(alive, v, float("-inf"))
            m = tl.max(v_cur, axis=0)
            pos = tl.min(tl.where(alive & (v_cur == m), c, n_cols), axis=0)
            tl.store(CV + out + t, m)
            tl.store(CI + out + t, pos)
            alive = alive & (c != pos)


@triton.jit
def _reduce_candidates_kernel(
    CV_IN,
    CI_IN,
    CV_OUT,
    CI_OUT,
    n_cand_in,
    n_groups,
    n_cols,
    K: tl.constexpr,
    R_CH: tl.constexpr,
    KP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1)
    grid_y = tl.num_programs(1)
    n_cand_in_i64 = tl.full((), n_cand_in, dtype=tl.int64)
    n_groups_i64 = tl.full((), n_groups, dtype=tl.int64)
    big = tl.full((R_CH,), 2147483647, tl.int32)
    while grp < n_groups:
        grp_i64 = grp.to(tl.int64)
        c = grp_i64 * R_CH + tl.arange(0, R_CH).to(tl.int64)
        valid_slot = (c < n_cand_in_i64) & ((c % KP) < K)
        v = tl.load(
            CV_IN + row * n_cand_in_i64 + c, mask=valid_slot, other=float("-inf")
        )
        ids = tl.load(CI_IN + row * n_cand_in_i64 + c, mask=valid_slot, other=n_cols)
        alive = valid_slot & (ids < n_cols)
        out = (row * n_groups_i64 + grp_i64) * KP
        for t in tl.static_range(K):
            has_alive = tl.max(alive.to(tl.int32), axis=0) > 0
            v_cur = tl.where(alive, v, float("-inf"))
            m = tl.max(v_cur, axis=0)
            hit = alive & (v_cur == m)
            cid = tl.min(tl.where(hit, ids, big), axis=0)
            out_v = tl.where(has_alive, m, float("-inf"))
            out_i = tl.where(has_alive, cid, n_cols)
            tl.store(CV_OUT + out + t, out_v)
            tl.store(CI_OUT + out + t, out_i)
            alive = alive & ~(hit & (ids == cid))
        grp += grid_y


@triton.jit
def _row_topk_pack_kernel(
    CV,
    CI,
    P,
    start,
    n_cand,
    n_cols,
    K: tl.constexpr,
    CP: tl.constexpr,
    KP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    n_cand_i64 = tl.full((), n_cand, dtype=tl.int64)
    c = tl.arange(0, CP)
    # Chunks wrote KP slots each; only the first K of every chunk hold candidates.
    valid_slot = (c < n_cand) & ((c % KP) < K)
    v = tl.load(
        CV + row * n_cand_i64 + c.to(tl.int64), mask=valid_slot, other=float("-inf")
    )
    ids = tl.load(CI + row * n_cand_i64 + c.to(tl.int64), mask=valid_slot, other=n_cols)
    alive = valid_slot & (ids < n_cols)
    big = tl.full((CP,), 2147483647, tl.int32)
    for t in tl.static_range(K):
        v_cur = tl.where(alive, v, float("-inf"))
        m = tl.max(v_cur, axis=0)
        # The lowest id among equal values: chunks hold disjoint, increasing id ranges.
        hit = alive & (v_cur == m)
        cid = tl.min(tl.where(hit, ids, big), axis=0)
        tl.store(P + row * (2 * K) + t, m)
        tl.store(P + row * (2 * K) + K + t, (cid.to(tl.int64) + start).to(tl.float32))
        alive = alive & ~(hit & (ids == cid))


def topk_packed(logits: torch.Tensor, k: int, start: int) -> torch.Tensor:
    """``[N, 2k]`` FP32: the top-k values of ``logits [N, V]`` in descending order, then their ids plus ``start``
    (the shard's first id)."""
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    n, n_cols = logits.shape
    if n == 0 or k == 0:
        return torch.empty((n, 2 * k), device=logits.device, dtype=torch.float32)
    if n_cols < k:
        raise ValueError(f"logits width ({n_cols}) must be >= k ({k})")
    kp = triton.next_power_of_2(k)
    # One-warp programs over 1024 columns, then two warps per row: measured on MI355X at the TP4 Muse Spark
    # shard (50512 columns, k 16; 23 vs 51 us for torch.topk at 64 rows).
    ch = 1024
    n_chunks = triton.cdiv(n_cols, ch)
    cand_v = torch.empty((n, n_chunks * kp), device=logits.device, dtype=torch.float32)
    cand_i = torch.empty((n, n_chunks * kp), device=logits.device, dtype=torch.int32)
    _chunk_topk_kernel[(n, min(n_chunks, 65535))](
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
        GRID_STRIDE_Y=n_chunks > 65535,
        num_warps=1,
    )
    n_cand = n_chunks * kp
    # Iteratively reduce candidate table when very wide vocabularies exceed single-CTA register budget.
    while n_cand > 4096:
        r_ch = 1024
        n_groups = triton.cdiv(n_cand, r_ch)
        next_v = torch.empty(
            (n, n_groups * kp), device=logits.device, dtype=torch.float32
        )
        next_i = torch.empty(
            (n, n_groups * kp), device=logits.device, dtype=torch.int32
        )
        _reduce_candidates_kernel[(n, min(n_groups, 65535))](
            cand_v,
            cand_i,
            next_v,
            next_i,
            n_cand,
            n_groups,
            n_cols,
            k,
            r_ch,
            kp,
            num_warps=2,
        )
        cand_v, cand_i, n_cand = next_v, next_i, n_groups * kp

    packed = torch.empty((n, 2 * k), device=logits.device, dtype=torch.float32)
    _row_topk_pack_kernel[(n,)](
        cand_v,
        cand_i,
        packed,
        start,
        n_cand,
        n_cols,
        k,
        triton.next_power_of_2(n_cand),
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
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    n, width = gathered.shape
    ids = torch.empty((n, k), device=gathered.device, dtype=torch.int64)
    vals = torch.empty((n, k), device=gathered.device, dtype=torch.float32)
    if k == 0:
        return ids, vals
    if width == 0 or width % (2 * k) != 0:
        raise ValueError(
            f"gathered width ({width}) must be a positive multiple of 2*k ({2 * k})"
        )
    if n == 0:
        return ids, vals
    tp = width // (2 * k)
    kp = triton.next_power_of_2(k)
    total_pad = triton.next_power_of_2(tp * kp)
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
        kp,
        total_pad,
        softcap is not None,
        num_warps=1,
    )
    return ids, vals
