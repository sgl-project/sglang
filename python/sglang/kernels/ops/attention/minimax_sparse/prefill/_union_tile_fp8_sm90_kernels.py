"""Triton kernels of ``union_tile_fp8_sm90`` (FP8-cache MiniMax-M3.1 sparse prefill, SM90).

The contract, dispatch and launch chain are documented in ``union_tile_fp8_sm90``;
these are launched only from there. Scalars that vary per batch (request count,
query-group counts, cache size) are not specialized, nor is the
alignment of the per-request metadata, so a kernel's compiled variants follow from
its constexprs and per-server constants alone (``union_tile_fp8_precompile``).

Attention tiles are ragged: request b owns tile ids [off_b, off_b + cdiv(extend_b, G)),
off_b = sum of cdiv(extend_i, G) over i < b, so tile buffers and tile grids scale with
the batch's total extend tokens (one tile id per program, ``_locate`` finds its
request) instead of requests x tiles of the longest extend.
"""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait


@triton.jit
def _wrap_slot(x, max_slots):
    # the generic kernels' (x + max_slots) % max_slots for x in [-max_slots, max_slots)
    return tl.where(x < 0, x + max_slots, x)


@triton.jit
def _locate(cu_seqlens, n_req, x, G_: tl.constexpr, BY_TILE: tl.constexpr):
    # (b, off_b) of ragged tile id x (BY_TILE) or token x: b = requests whose tiles / tokens all lie before x (b ==
    # n_req past the batch), off_b = their tile count = the first tile id of request b. One request: (0, 0) without
    # a load (its grids cover exactly its tiles / tokens).
    CH: tl.constexpr = 128
    b = n_req * 0
    off = n_req * 0
    carry = n_req * 0
    for c0 in range(0, tl.where(n_req > 1, n_req, 0), CH):
        i = c0 + tl.arange(0, CH)
        m = i < n_req
        s = tl.load(cu_seqlens + i, mask=m, other=0)
        e = tl.load(cu_seqlens + i + 1, mask=m, other=0)
        nt = tl.where(m, (e - s + G_ - 1) // G_, 0)
        if BY_TILE:
            before = m & (carry + tl.cumsum(nt, axis=0) <= x)
        else:
            before = m & (e <= x)
        b += tl.sum(before.to(tl.int32), axis=0)
        off += tl.sum(tl.where(before, nt, 0), axis=0)
        carry += tl.sum(nt, axis=0)
    return b, off


@triton.jit(
    do_not_specialize=["NQG", "max_slots"],
    do_not_specialize_on_alignment=[
        "cu_seqlens",
        "seq_lens",
        "prefix_lens",
        "slot_ids",
    ],
)
def _score_kernel(
    idx_q_ptr,
    idx_k_ptr,
    score_ptr,
    r2t_ptr,
    cu_seqlens,
    seq_lens,
    prefix_lens,
    slot_ids,
    stride_qn,
    stride_ks,
    stride_sn,
    stride_r2t,
    NQG,
    q_desc,
    max_slots,
    BQ: tl.constexpr,
    KS: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    TOPK_: tl.constexpr,
    QTMA: tl.constexpr = 0,
):
    # K-stationary: one program owns KS consecutive key blocks of one request, widens their fp8 index K to bf16
    # ONCE (it stays resident in shared memory as the MMA B operand) and streams the bf16 query tiles that can read
    # those scores (every NQG-th tile from the first one that needs them). The query-group index is the fastest grid
    # dimension, so programs are issued in decreasing-work order (low key blocks are read by the most rows):
    # longest-first scheduling shortens the tail.
    gdc_launch_dependents()  # PDL: the select grid may start (it waits before reading scores)
    j = tl.program_id(1) * KS
    pid_g = tl.program_id(0)
    pid_b = tl.program_id(2)
    q_start = tl.load(cu_seqlens + pid_b)
    q_len = tl.load(cu_seqlens + pid_b + 1) - q_start
    prefix = tl.load(prefix_lens + pid_b)
    seq_len = tl.load(seq_lens + pid_b)
    if j * BLK >= seq_len:
        return
    # first position whose selection reads block j's score: block j is not its local block (p // BLK > j) and the
    # selection is non-trivial (p // BLK + 1 > TOPK_); rows before it are skipped (their entries are never read)
    p_first = tl.maximum((j + 1) * BLK, TOPK_ * BLK)
    r_first = tl.maximum(p_first - prefix, 0)
    if r_first >= q_len:
        return
    n_t = tl.cdiv(q_len, BQ)
    NK: tl.constexpr = KS * BLK
    offs_k = tl.arange(0, NK)
    offs_d = tl.arange(0, D)
    sid = tl.load(slot_ids + pid_b).to(tl.int64)
    pos = j * BLK + offs_k
    pm = pos < seq_len
    slots = _wrap_slot(
        tl.load(r2t_ptr + sid * stride_r2t + pos, mask=pm, other=0).to(tl.int64),
        max_slots,
    )
    k = tl.load(
        idx_k_ptr + slots[None, :] * stride_ks + offs_d[:, None],
        mask=pm[None, :],
        other=0.0,
    )
    k = k.to(tl.bfloat16)  # e4m3 -> bf16 is exact
    offs_rb = tl.arange(0, BQ)
    jj = j + tl.arange(0, KS)
    j_ok = jj * BLK < seq_len
    for t in tl.range(r_first // BQ + pid_g, n_t, NQG, num_stages=NUM_STAGES):
        offs_r = t * BQ + offs_rb
        r_mask = offs_r < q_len
        if QTMA:  # rows past the request (next request / past T: zeros) are computed but never stored
            q = q_desc.load([q_start + t * BQ, 0])
        else:
            q = tl.load(
                idx_q_ptr
                + (q_start + offs_r).to(tl.int64)[:, None] * stride_qn
                + offs_d[None, :],
                mask=r_mask[:, None],
                other=0.0,
            )
        pos_r = prefix + offs_r
        s = tl.dot(
            q, k
        )  # fp32 accumulation of exact bf16 products: exact scores, no scale (order invariant)
        if j * BLK + NK - 1 > prefix + t * BQ:
            s = tl.where(
                (pos[None, :] <= pos_r[:, None]) & pm[None, :], s, float("-inf")
            )
        mx = tl.max(tl.reshape(s, (BQ, KS, BLK)), axis=2)
        ok = (
            r_mask[:, None]
            & (pos_r[:, None] >= (jj[None, :] + 1) * BLK)
            & j_ok[None, :]
        )
        tl.store(
            score_ptr
            + (q_start + offs_r).to(tl.int64)[:, None] * stride_sn
            + jj[None, :],
            mx,
            mask=ok,
        )


@triton.jit
def _row_keys(srow, offs, n_ok):
    ok = offs < n_ok
    sc = tl.load(srow + offs, mask=ok, other=0.0) + 0.0  # -0.0 -> +0.0
    sc = tl.where(sc != sc, -1.0e30, sc)  # NaN ranks like the bitonic top-k (NAN_SCORE)
    bits = sc.to(tl.int32, bitcast=True)
    key = tl.where(
        bits >= 0, bits, bits ^ 0x7FFFFFFF
    )  # signed-int order == float order
    return tl.where(ok, key, -2147483648)


@triton.jit(
    do_not_specialize=["n_req"],
    do_not_specialize_on_alignment=["cu_seqlens", "prefix_lens"],
)
def _select_row_kernel(
    score_ptr,
    topk_ptr,
    ws_ptr,
    cnt_off,
    uid_ptr,
    umem_ptr,
    ucnt_ptr,
    cu_seqlens,
    prefix_lens,
    stride_sn,
    n_req,
    NA: tl.constexpr,
    NT: tl.constexpr,
    NBM: tl.constexpr,
    K_NONLOCAL: tl.constexpr,
    TOPK_: tl.constexpr,
    BLK: tl.constexpr,
    G_TILE: tl.constexpr,
    UCAP_: tl.constexpr,
    FUSE_UNION: tl.constexpr,
    PREFIX: tl.constexpr = 0,
):
    # one program per extend token (row); the row's blocks are held as a power-of-two head [0, NA) plus a short
    # power-of-two tail [NA, NA + NT), so a 1087-block row costs 1088 lanes instead of 2048. Exact top-15 by an
    # early-exit bitwise threshold search, plus the local block. The row's bit is OR-ed into its ragged attention tile's
    # membership bitmap (ws_ptr, row width NBM); the tile's last row to arrive (per-tile counter at ws_ptr + cnt_off)
    # compacts the bitmap into the tile's ascending union list + masks, then restores the bitmap row and the counter
    # to zero (the workspace is kept all-zero between calls: no memset and no union launch). Without FUSE_UNION (very
    # long rows, where that compaction would serialise at the end of each tile) _union_kernel does it as a separate
    # pass.
    # PDL: launched as a dependent of the score kernel; everything before gdc_wait() reads only inputs and writes
    # only buffers the score kernel does not touch.
    gdc_launch_dependents()
    g = tl.program_id(0)
    pid_b, tile0 = _locate(cu_seqlens, n_req, g, G_TILE, False)
    if pid_b >= n_req:
        return
    q_start = tl.load(cu_seqlens + pid_b)
    q_len = tl.load(cu_seqlens + pid_b + 1) - q_start
    r = g - q_start
    if r >= q_len:
        return
    gdc_wait()  # scores complete and visible
    prefix = tl.load(prefix_lens + pid_b)
    nb = (prefix + r) // BLK + 1
    t_row = topk_ptr + (q_start + r).to(tl.int64) * TOPK_
    tile = tile0 + r // G_TILE
    bm = ws_ptr + tile.to(tl.int64) * NBM
    bitv = 1 << (r % G_TILE)
    if nb <= TOPK_:
        offs_t = tl.arange(0, TOPK_)
        tl.store(t_row + offs_t, tl.where(offs_t < nb, offs_t, -1))
        tl.atomic_or(
            bm + offs_t,
            tl.zeros((TOPK_,), dtype=tl.int32) + bitv,
            mask=offs_t < nb,
            sem="relaxed",
        )
    else:
        _select_row_hard(
            score_ptr,
            t_row,
            bm,
            bitv,
            q_start + r,
            nb,
            stride_sn,
            NA,
            NT,
            K_NONLOCAL,
            PREFIX,
        )
    if not FUSE_UNION:
        return
    # arrival: CTA barrier, then one gpu-scope acq_rel atomic (cumulative over the CTA's bitmap updates)
    tl.debug_barrier()
    arrived = tl.atomic_add(ws_ptr + cnt_off + tile, 1, sem="acq_rel", scope="gpu")
    t0 = (r // G_TILE) * G_TILE
    if arrived == tl.minimum(G_TILE, q_len - t0) - 1:
        # compact over the same head [0, NA) + tail [NA, NA + NT) lanes as the rows (blocks >= NA + NT are never set)
        base = tile.to(tl.int64) * UCAP_
        offs_a = tl.arange(0, NA)
        mem_a = tl.load(bm + offs_a, cache_modifier=".cg")
        u_a = mem_a != 0
        tl.store(
            uid_ptr + base + tl.cumsum(u_a.to(tl.int32), axis=0) - 1, offs_a, mask=u_a
        )
        tl.store(
            umem_ptr + base + tl.cumsum(u_a.to(tl.int32), axis=0) - 1, mem_a, mask=u_a
        )
        n_ua = tl.sum(u_a.to(tl.int32), axis=0)
        tl.store(bm + offs_a, tl.zeros((NA,), dtype=tl.int32), mask=u_a)
        offs_b = NA + tl.arange(0, NT)
        mem_b = tl.load(bm + offs_b, mask=offs_b < NBM, other=0, cache_modifier=".cg")
        u_b = mem_b != 0
        pos_b = n_ua + tl.cumsum(u_b.to(tl.int32), axis=0) - 1
        tl.store(uid_ptr + base + pos_b, offs_b, mask=u_b)
        tl.store(umem_ptr + base + pos_b, mem_b, mask=u_b)
        tl.store(bm + offs_b, tl.zeros((NT,), dtype=tl.int32), mask=u_b)
        tl.store(ucnt_ptr + tile, n_ua + tl.sum(u_b.to(tl.int32), axis=0))
        tl.atomic_xchg(ws_ptr + cnt_off + tile, 0, sem="relaxed", scope="gpu")


@triton.jit
def _count_ge(ka, kb, c, SAME: tl.constexpr):
    # number of keys >= c over head + tail; one cross-thread reduction when they have the same shape
    if SAME:
        return tl.sum((ka >= c).to(tl.int32) + (kb >= c).to(tl.int32), axis=0)
    else:
        return tl.sum((ka >= c).to(tl.int32), axis=0) + tl.sum(
            (kb >= c).to(tl.int32), axis=0
        )


@triton.jit
def _select_row_hard(
    score_ptr,
    t_row,
    bm,
    bitv,
    row,
    nb,
    stride_sn,
    NA: tl.constexpr,
    NT: tl.constexpr,
    K_NONLOCAL: tl.constexpr,
    PREFIX: tl.constexpr,
):
    srow = score_ptr + row.to(tl.int64) * stride_sn
    offs_a = tl.arange(0, NA)
    offs_b = NA + tl.arange(0, NT)
    ka = _row_keys(srow, offs_a, nb - 1)  # non-local blocks only
    kb = _row_keys(srow, offs_b, nb - 1)
    if PREFIX:
        # bracket the K_NONLOCAL-th largest key: M = the max >= it, L = the second smallest of 16 group maxima of the
        # head (15 groups hold a key >= L) <= it, so it shares the bits of L and M above their highest differing bit:
        # the greedy search starts below that bit (same result, fewer count reductions)
        if NA == NT:
            m_all = tl.max(tl.maximum(ka, kb), axis=0)
        else:
            m_all = tl.maximum(tl.max(ka, axis=0), tl.max(kb, axis=0))
        gm = tl.max(tl.reshape(ka, (16, NA // 16)), axis=1)
        g1 = tl.min(gm, axis=0)
        n1 = tl.sum((gm == g1).to(tl.int32), axis=0)
        lo = tl.where(n1 >= 2, g1, tl.min(tl.where(gm == g1, 2147483647, gm), axis=0))
        x = lo ^ m_all
        h = 31 - libdevice.clz(x)  # highest differing bit (-1 when lo == m_all)
        keep = ~(
            (1 << (h + 1)) - 1
        )  # bits above h (h = 30: the sign bit only; h = -1: all)
        use = lo >= 0
        ans = tl.where(use, lo & keep, -2147483648)
        bit = tl.where(use, h, 30)
    else:
        ans = -2147483648
        bit = 30
    cnt_ans = _count_ge(ka, kb, ans, NA == NT)
    if bit == 30:
        cnt = _count_ge(ka, kb, 0, NA == NT)
        if cnt >= K_NONLOCAL:
            ans = 0
            cnt_ans = cnt
    while (bit >= 0) & (cnt_ans > K_NONLOCAL):
        cand = ans | (1 << bit)
        cnt = _count_ge(ka, kb, cand, NA == NT)
        if cnt >= K_NONLOCAL:
            ans = cand
            cnt_ans = cnt
        bit -= 1
    sel_a = ka >= ans
    sel_b = kb >= ans
    if cnt_ans > K_NONLOCAL:
        # Ties at the boundary: keep every key above `ans`, then fill the remaining
        # slots with the lowest-index keys equal to it.
        tie_a = ka == ans
        tie_b = kb == ans
        free = K_NONLOCAL - _count_ge(ka, kb, ans + 1, NA == NT)
        keep_a = tie_a & (tl.cumsum(tie_a.to(tl.int32), axis=0) <= free)
        free -= tl.sum(keep_a.to(tl.int32), axis=0)
        keep_b = tie_b & (tl.cumsum(tie_b.to(tl.int32), axis=0) <= free)
        sel_a = (ka > ans) | keep_a
        sel_b = (kb > ans) | keep_b
    sel_a = sel_a | (offs_a == nb - 1)  # forced local block
    sel_b = sel_b | (offs_b == nb - 1)
    n_a = tl.sum(sel_a.to(tl.int32), axis=0)
    tl.store(t_row + tl.cumsum(sel_a.to(tl.int32), axis=0) - 1, offs_a, mask=sel_a)
    tl.store(
        t_row + n_a + tl.cumsum(sel_b.to(tl.int32), axis=0) - 1, offs_b, mask=sel_b
    )
    tl.atomic_or(
        bm + offs_a, tl.zeros((NA,), dtype=tl.int32) + bitv, mask=sel_a, sem="relaxed"
    )
    tl.atomic_or(
        bm + offs_b, tl.zeros((NT,), dtype=tl.int32) + bitv, mask=sel_b, sem="relaxed"
    )


@triton.jit(
    do_not_specialize=["n_req"],
    do_not_specialize_on_alignment=["cu_seqlens"],
)
def _union_kernel(
    bitmap_ptr,
    uid_ptr,
    umem_ptr,
    ucnt_ptr,
    cu_seqlens,
    n_req,
    G_: tl.constexpr,
    NB: tl.constexpr,
    NA: tl.constexpr,
    NT: tl.constexpr,
    UCAP_: tl.constexpr,
):
    # per attention tile (G_ consecutive tokens of one request): compact the tile's membership bitmap (bit r of
    # entry j set by the per-row select when token r selected block j) into the ascending union list + masks, and
    # restore the bitmap row to zero (persistent all-zero workspace). Same head [0, NA) + tail [NA, NA + NT) lanes as
    # the rows (blocks >= NA + NT are never set).
    tile = tl.program_id(0)
    pid_b, tile0 = _locate(cu_seqlens, n_req, tile, G_, True)
    if pid_b >= n_req:
        return
    q_start = tl.load(cu_seqlens + pid_b)
    q_len = tl.load(cu_seqlens + pid_b + 1) - q_start
    if (tile - tile0) * G_ >= q_len:
        return
    gdc_wait()  # PDL: the per-row select's bitmap complete and visible
    bm = bitmap_ptr + tile.to(tl.int64) * NB
    base = tile.to(tl.int64) * UCAP_
    offs_a = tl.arange(0, NA)
    mem_a = tl.load(bm + offs_a)
    u_a = mem_a != 0
    pos_a = tl.cumsum(u_a.to(tl.int32), axis=0) - 1
    tl.store(uid_ptr + base + pos_a, offs_a, mask=u_a)
    tl.store(umem_ptr + base + pos_a, mem_a, mask=u_a)
    tl.store(bm + offs_a, tl.zeros((NA,), dtype=tl.int32), mask=u_a)
    n_ua = tl.sum(u_a.to(tl.int32), axis=0)
    offs_b = NA + tl.arange(0, NT)
    mem_b = tl.load(bm + offs_b, mask=offs_b < NB, other=0)
    u_b = mem_b != 0
    pos_b = n_ua + tl.cumsum(u_b.to(tl.int32), axis=0) - 1
    tl.store(uid_ptr + base + pos_b, offs_b, mask=u_b)
    tl.store(umem_ptr + base + pos_b, mem_b, mask=u_b)
    tl.store(bm + offs_b, tl.zeros((NT,), dtype=tl.int32), mask=u_b)
    tl.store(ucnt_ptr + tile, n_ua + tl.sum(u_b.to(tl.int32), axis=0))
