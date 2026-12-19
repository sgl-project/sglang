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
_MAX_GRID_Y = 65535
_MAX_SINGLE_PASS_CAND = 4096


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
    col_val = (rank * (2 * K) + j).to(tl.int64)
    col_id = col_val + K
    row_base = row * g_stride_0
    v = tl.load(G + row_base + col_val * g_stride_1, mask=alive, other=float("-inf"))
    ids = tl.load(G + row_base + col_id * g_stride_1, mask=alive, other=0.0)
    out_base = row * K
    for t in tl.static_range(K):
        v_masked = tl.where(alive, v, float("-inf"))
        m = tl.max(v_masked, axis=0)
        # Ties go to the lowest rank, then the earlier local rank.
        pos = tl.min(tl.where(alive & (v == m), c, TOTAL_PAD), axis=0)
        sel = c == pos
        cid = tl.sum(tl.where(sel, ids, 0.0), axis=0)
        x = m * multiplier
        if SOFTCAP:
            x = libdevice.tanh(x / softcap) * softcap
        tl.store(IDS + out_base + t, cid.to(tl.int64))
        tl.store(VALS + out_base + t, x)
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
    row = tl.program_id(0).to(tl.int64)
    chunk_start = tl.program_id(1)
    chunk_step = tl.num_programs(1)
    n_cols_i64 = tl.cast(n_cols, tl.int64)
    n_chunks_i64 = tl.cast(n_chunks, tl.int64)
    row_base = row * row_stride
    lane = tl.arange(0, CH).to(tl.int64)

    for chunk in range(chunk_start, n_chunks, chunk_step):
        chunk_i64 = tl.cast(chunk, tl.int64)
        c = chunk_i64 * CH + lane
        alive = c < n_cols_i64
        v = tl.load(L + row_base + c * col_stride, mask=alive, other=float("-inf")).to(
            tl.float32
        )
        out = (row * n_chunks_i64 + chunk_i64) * KP
        for t in tl.static_range(K):
            v_masked = tl.where(alive, v, float("-inf"))
            m = tl.max(v_masked, axis=0)
            has_alive = tl.max(alive.to(tl.int32), axis=0) > 0
            hit = alive & (v == m)
            pos = tl.min(tl.where(hit, c, n_cols_i64), axis=0)
            tl.store(CV + out + t, tl.where(has_alive, m, float("-inf")))
            tl.store(CI + out + t, tl.where(has_alive, pos, n_cols_i64))
            alive = alive & (c != pos)


@triton.jit
def _reduce_candidates_kernel(
    IV,
    II,
    OV,
    OI,
    n_cand,
    n_cols,
    n_blocks,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    KP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk_start = tl.program_id(1)
    blk_step = tl.num_programs(1)
    n_cand_i64 = tl.cast(n_cand, tl.int64)
    n_cols_i64 = tl.cast(n_cols, tl.int64)
    n_blocks_i64 = tl.cast(n_blocks, tl.int64)
    in_row_base = row * n_cand_i64
    out_row_base = row * n_blocks_i64 * KP
    lane = tl.arange(0, BLOCK)
    lane_i64 = lane.to(tl.int64)
    slot_valid = (lane % KP) < K

    for blk in range(blk_start, n_blocks, blk_step):
        blk_i64 = tl.cast(blk, tl.int64)
        c = blk_i64 * BLOCK + lane_i64
        in_bounds = (c < n_cand_i64) & slot_valid
        v = tl.load(IV + in_row_base + c, mask=in_bounds, other=float("-inf"))
        ids = tl.load(II + in_row_base + c, mask=in_bounds, other=n_cols_i64)
        alive = in_bounds & (ids < n_cols_i64)
        out = out_row_base + blk_i64 * KP
        for t in tl.static_range(K):
            v_masked = tl.where(alive, v, float("-inf"))
            m = tl.max(v_masked, axis=0)
            has_alive = tl.max(alive.to(tl.int32), axis=0) > 0
            hit = alive & (v == m)
            cid = tl.min(tl.where(hit, ids, n_cols_i64), axis=0)
            tl.store(OV + out + t, tl.where(has_alive, m, float("-inf")))
            tl.store(OI + out + t, tl.where(has_alive, cid, n_cols_i64))
            alive = alive & (ids != cid)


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
    n_cand_i64 = tl.cast(n_cand, tl.int64)
    n_cols_i64 = tl.cast(n_cols, tl.int64)
    c = tl.arange(0, CP)
    c_i64 = c.to(tl.int64)
    # Chunks wrote KP slots each; only the first K of every chunk hold candidates.
    in_bounds = (c_i64 < n_cand_i64) & ((c % KP) < K)
    row_base = row * n_cand_i64
    v = tl.load(CV + row_base + c_i64, mask=in_bounds, other=float("-inf"))
    ids = tl.load(CI + row_base + c_i64, mask=in_bounds, other=n_cols_i64)
    alive = in_bounds & (ids < n_cols_i64)
    out_base = row * (2 * K)
    for t in tl.static_range(K):
        v_masked = tl.where(alive, v, float("-inf"))
        m = tl.max(v_masked, axis=0)
        # The lowest id among equal values: chunks hold disjoint, increasing id ranges.
        hit = alive & (v == m)
        cid = tl.min(tl.where(hit, ids, n_cols_i64), axis=0)
        tl.store(P + out_base + t, m)
        tl.store(P + out_base + K + t, (cid + start).to(tl.float32))
        alive = alive & (ids != cid)


def topk_packed(logits: torch.Tensor, k: int, start: int) -> torch.Tensor:
    """``[N, 2k]`` FP32: the top-k values of ``logits [N, V]`` in descending order, then their ids plus ``start``
    (the shard's first id)."""
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D, got shape {tuple(logits.shape)}")
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    n, n_cols = logits.shape
    if n_cols < k:
        raise ValueError(f"k ({k}) exceeds logits.shape[1] ({n_cols})")
    if n == 0 or k == 0:
        return torch.empty((n, 2 * k), device=logits.device, dtype=torch.float32)

    kp = triton.next_power_of_2(k)
    # One-warp programs over 1024 columns, then two warps per row: measured on MI355X at the TP4 Muse Spark
    # shard (50512 columns, k 16; 23 vs 51 us for torch.topk at 64 rows).
    ch = max(1024, kp)
    n_chunks = triton.cdiv(n_cols, ch)
    n_cand = n_chunks * kp
    cand_v = torch.empty((n, n_cand), device=logits.device, dtype=torch.float32)
    cand_i = torch.empty((n, n_cand), device=logits.device, dtype=torch.int64)
    _chunk_topk_kernel[(n, min(n_chunks, _MAX_GRID_Y))](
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

    max_single_pass = max(_MAX_SINGLE_PASS_CAND, kp)
    reduce_block = max(1024, kp * 2)
    while n_cand > max_single_pass:
        n_blocks = triton.cdiv(n_cand, reduce_block)
        next_cand = n_blocks * kp
        next_v = torch.empty((n, next_cand), device=logits.device, dtype=torch.float32)
        next_i = torch.empty((n, next_cand), device=logits.device, dtype=torch.int64)
        _reduce_candidates_kernel[(n, min(n_blocks, _MAX_GRID_Y))](
            cand_v,
            cand_i,
            next_v,
            next_i,
            n_cand,
            n_cols,
            n_blocks,
            k,
            reduce_block,
            kp,
            num_warps=2,
        )
        cand_v, cand_i, n_cand = next_v, next_i, next_cand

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
    if gathered.ndim != 2:
        raise ValueError(f"gathered must be 2D, got shape {tuple(gathered.shape)}")
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    n, width = gathered.shape
    if k == 0:
        if width != 0:
            raise ValueError(f"gathered.shape[1] must be 0 when k=0, got {width}")
        return (
            torch.empty((n, 0), device=gathered.device, dtype=torch.int64),
            torch.empty((n, 0), device=gathered.device, dtype=torch.float32),
        )
    if width == 0 or width % (2 * k) != 0:
        raise ValueError(
            f"gathered.shape[1] ({width}) must be a positive multiple of 2 * k ({2 * k})"
        )
    if n == 0:
        return (
            torch.empty((0, k), device=gathered.device, dtype=torch.int64),
            torch.empty((0, k), device=gathered.device, dtype=torch.float32),
        )

    tp = width // (2 * k)
    kp = triton.next_power_of_2(k)
    total_pad = triton.next_power_of_2(tp * kp)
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
        kp,
        total_pad,
        softcap is not None,
        num_warps=1,
    )
    return ids, vals
