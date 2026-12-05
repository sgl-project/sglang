"""Triton kernels of ``union_tile_fp8_sm90`` (FP8-cache MiniMax-M3.1 sparse prefill, SM90).

The contract, dispatch and launch chain are documented in ``union_tile_fp8_sm90``;
these are launched only from there. Scalars that vary per batch (request count, split
and query-group counts, widening rows, cache size) are not specialized, nor is the
alignment of the per-request metadata, so a kernel's compiled variants follow from
its constexprs and per-server constants alone (``union_tile_fp8_precompile``).

Attention tiles are ragged: request b owns tile ids [off_b, off_b + cdiv(extend_b, G)),
off_b = sum of cdiv(extend_i, G) over i < b, so tile buffers and tile grids scale with
the batch's total extend tokens (one tile id per program, ``_locate`` finds its
request) instead of requests x tiles of the longest extend. The TMA attention reads
its tile's (request, tile in request) from a map its predecessor wrote instead:
values reduced across threads put the TMA pipeline's control and shared-memory
addressing off ptxas' uniform datapath (R2UR before every wgmma: dense calls measured
30-40% slower on H200), loaded scalars keep it there.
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


@triton.jit
def _write_tile_map(
    tile_map, tile, b, t, q_start, q_len, cu_seqlens, n_req, n_tiles, G_: tl.constexpr
):
    # tile_map[tile] = (b, t) for tile t of request b; the batch's last tile also writes (n_req, 0) to the ids after
    # it up to n_tiles (a grid's tile ids past the batch: the map persists across calls)
    tl.store(tile_map + 2 * tile, b)
    tl.store(tile_map + 2 * tile + 1, t)
    if ((t + 1) * G_ >= q_len) & (tile + 1 < n_tiles):
        if q_start + q_len == tl.load(cu_seqlens + n_req):
            offs = tl.arange(0, 32)
            for t0 in range(tile + 1, n_tiles, 32):
                tl.store(tile_map + 2 * (t0 + offs), n_req, mask=t0 + offs < n_tiles)


@triton.jit
def _e4m3_to_f16_scaled(x):
    """e4m3fn -> fp16 holding value * 2^-8, by bit moves only (2 elements per prmt + 3 logic ops, full-rate integer
    pipe instead of the quarter-rate cvt): the e4m3 sign goes to bit 15, exponent+mantissa to bits 7..13. e4m3
    subnormals land on fp16 subnormals, so the map is exact for every finite e4m3 value (no NaN: the store saturates).
    The caller multiplies the 2^8 back (folded into the softmax scale / final normalisation, exact powers of two)."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 t0, t1, u0, u1;
        prmt.b32 t0, $2, 0, 0x1404;
        prmt.b32 t1, $2, 0, 0x3424;
        shr.b32 u0, t0, 1;
        shr.b32 u1, t1, 1;
        and.b32 u0, u0, 0x3F803F80;
        and.b32 u1, u1, 0x3F803F80;
        and.b32 t0, t0, 0x80008000;
        and.b32 t1, t1, 0x80008000;
        or.b32 $0, t0, u0;
        or.b32 $1, t1, u1;
        }
        """,
        constraints="=r,=r,r",
        args=[x.to(tl.uint8, bitcast=True)],
        dtype=tl.float16,
        is_pure=True,
        pack=4,
    )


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
    gdc_launch_dependents()  # PDL: the select grid may start (its K / V widening needs no score)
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
    do_not_specialize=["n_req", "w_rows", "max_slots", "n_tiles"],
    do_not_specialize_on_alignment=[
        "cu_seqlens",
        "seq_lens",
        "prefix_lens",
        "slot_ids",
    ],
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
    k_ptr,
    v_ptr,
    kw_ptr,
    vw_ptr,
    r2t_ptr,
    seq_lens,
    slot_ids,
    stride_ks,
    stride_vs,
    stride_r2t,
    kstride,
    w_rows,
    max_slots,
    tile_map,
    n_tiles,
    NA: tl.constexpr,
    NT: tl.constexpr,
    NBM: tl.constexpr,
    K_NONLOCAL: tl.constexpr,
    TOPK_: tl.constexpr,
    BLK: tl.constexpr,
    G_TILE: tl.constexpr,
    UCAP_: tl.constexpr,
    FUSE_UNION: tl.constexpr,
    WIDEN: tl.constexpr,
    WB: tl.constexpr,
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
    # WIDEN (dense attention path): program g also widens the request-major dense rows [g * w_rows, (g + 1) * w_rows)
    # ([n_req, kstride] fp16 K / V; w_rows is a multiple of WB and kstride of BLK, so a WB chunk lies in one request):
    # memory traffic riding in this latency-bound kernel instead of a separate pass; and the first row of each tile
    # writes the tile's (request, tile in request) for _attn_tma_kernel, the batch's last tile marks the ids after
    # it up to n_tiles as past the batch (request n_req).
    # PDL: launched as a dependent of the score kernel; everything before gdc_wait() reads only inputs and writes
    # only buffers the score kernel does not touch.
    gdc_launch_dependents()
    g = tl.program_id(0)
    if WIDEN:
        offs_w = tl.arange(0, WB)
        offs_dw = tl.arange(0, 128)
        for w0 in range(g * w_rows, (g + 1) * w_rows, WB):
            bw = w0 // kstride
            p0 = w0 - bw * kstride
            if bw < n_req:
                seq_len = tl.load(seq_lens + bw)
                if p0 < tl.cdiv(seq_len, BLK) * BLK:
                    sid = tl.load(slot_ids + bw).to(tl.int64)
                    pw = p0 + offs_w
                    pm = pw < seq_len
                    sl = _wrap_slot(
                        tl.load(r2t_ptr + sid * stride_r2t + pw, mask=pm, other=0).to(
                            tl.int64
                        ),
                        max_slots,
                    )
                    row = (w0.to(tl.int64) + offs_w)[:, None] * 128 + offs_dw[None, :]
                    kx = tl.load(
                        k_ptr + sl[:, None] * stride_ks + offs_dw[None, :],
                        mask=pm[:, None],
                        other=0.0,
                    )
                    tl.store(kw_ptr + row, kx.to(tl.float16))
                    vx = tl.load(
                        v_ptr + sl[:, None] * stride_vs + offs_dw[None, :],
                        mask=pm[:, None],
                        other=0.0,
                    )
                    tl.store(vw_ptr + row, vx.to(tl.float16))
    pid_b, tile0 = _locate(cu_seqlens, n_req, g, G_TILE, False)
    if pid_b >= n_req:
        return
    q_start = tl.load(cu_seqlens + pid_b)
    q_len = tl.load(cu_seqlens + pid_b + 1) - q_start
    r = g - q_start
    if r >= q_len:
        return
    if WIDEN:
        if r % G_TILE == 0:
            _write_tile_map(
                tile_map,
                tile0 + r // G_TILE,
                pid_b,
                r // G_TILE,
                q_start,
                q_len,
                cu_seqlens,
                n_req,
                n_tiles,
                G_TILE,
            )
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


@triton.jit(
    do_not_specialize=["max_slots", "n_req", "nsplit"],
    do_not_specialize_on_alignment=[
        "cu_seqlens",
        "seq_lens",
        "prefix_lens",
        "slot_ids",
    ],
)
def _attn_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    r2t_ptr,
    uid_ptr,
    umem_ptr,
    ucnt_ptr,
    topk_ptr,
    cu_seqlens,
    seq_lens,
    prefix_lens,
    slot_ids,
    stride_qn,
    stride_qh,
    stride_ks,
    stride_vs,
    stride_on,
    stride_oh,
    stride_r2t,
    max_slots,
    n_req,
    qk_scale,
    part_ptr,
    nsplit,
    G_: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    UCAP_: tl.constexpr,
    SUBK: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    TRIVIAL: tl.constexpr,
    TOPK_: tl.constexpr,
    SPLIT: tl.constexpr,
    GROUPS: tl.constexpr,
):
    # SPLIT (fewer tiles than SMs, e.g. a short extend after a long prefix): program_id(1) takes an even share of the
    # tile's union walk and writes its unnormalised (acc, m, l) to part_ptr; _merge_kernel combines the splits.
    # TRIVIAL (every row of the batch has <= TOPK_ visible blocks): no score / select pass ran; each token selects
    # all its blocks, so the tile's union is blocks 0 .. last with every token a member (blocks after a token's own
    # block are causally masked anyway). This kernel then also writes topk_idx (0 .. nb - 1, -1 tail).
    # requests in batch order, each request's latest tiles first: they have the most union blocks (longest-job-first
    # evens out the tail)
    gdc_launch_dependents()  # PDL: the merge grid may start (it waits for this grid's partials)
    pid_s = tl.program_id(1)
    if GROUPS > 1:
        # axis 2: group of H heads (attention TP4 runs two groups over the same unions); one
        # group (attention TP8) compiles without any of this
        hg = tl.program_id(2)
        q_ptr += hg * H * stride_qh
        o_ptr += hg * H * stride_oh
        part_ptr += hg * (tl.num_programs(0) * nsplit * (G_ * H) * (D + 2))
    pid_b, tile0 = _locate(cu_seqlens, n_req, tl.program_id(0), G_, True)
    if pid_b >= n_req:
        return
    q_start = tl.load(cu_seqlens + pid_b)
    q_len = tl.load(cu_seqlens + pid_b + 1) - q_start
    pid_t = tl.cdiv(q_len, G_) - 1 - (tl.program_id(0) - tile0)
    if pid_t < 0:
        return
    tile = tile0 + pid_t
    prefix = tl.load(prefix_lens + pid_b)
    seq_len = tl.load(seq_lens + pid_b)
    sid = tl.load(slot_ids + pid_b).to(tl.int64)
    ubase = tile.to(tl.int64) * UCAP_
    p_last = prefix + tl.minimum(q_len, (pid_t + 1) * G_) - 1
    if TRIVIAL:
        ucnt = p_last // BLK + 1
        offs_g = pid_t * G_ + tl.arange(0, G_)
        offs_tk = tl.arange(0, TOPK_)
        nb_g = (prefix + offs_g) // BLK + 1
        ids = tl.where(offs_tk[None, :] < nb_g[:, None], offs_tk[None, :], -1)
        tmask = (offs_g < q_len)[:, None] & (pid_s == 0)
        if GROUPS > 1:
            tmask = tmask & (tl.program_id(2) == 0)
        tl.store(
            topk_ptr
            + (q_start + offs_g).to(tl.int64)[:, None] * TOPK_
            + offs_tk[None, :],
            ids,
            mask=tmask,
        )
    else:
        gdc_wait()  # PDL (non-trivial selection): the select's unions complete and visible
        ucnt = tl.load(ucnt_ptr + tile)
    M: tl.constexpr = G_ * H
    offs_m = tl.arange(0, M)
    tok = pid_t * G_ + offs_m // H  # request-relative token of each row
    head = offs_m % H
    tok_ok = tok < q_len
    offs_d = tl.arange(0, D)
    row_q = (q_start + tok).to(tl.int64) * stride_qn + head * stride_qh
    # bf16 -> fp16 is exact for |q| in [2^-14, 65504] (fp16 has 3 more mantissa bits); below 2^-14 it keeps
    # 2^-24 absolute resolution, far under the bf16 rounding of the products production makes
    q = tl.load(
        q_ptr + row_q[:, None] + offs_d[None, :], mask=tok_ok[:, None], other=0.0
    ).to(tl.float16)
    pos_r = prefix + tok
    tbit = offs_m // H
    offs_k = tl.arange(0, SUBK)
    NSUB: tl.constexpr = BLK // SUBK
    m_i = tl.full((M,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((M,), dtype=tl.float32)
    acc = tl.zeros((M, D), dtype=tl.float32)
    # trailing sub-blocks of the last (= highest, the tiles' local) union block that lie entirely after the
    # tile's last position are masked for every row: skip them
    if TRIVIAL:
        blk_last = ucnt - 1
    else:
        blk_last = tl.load(uid_ptr + ubase + ucnt - 1)
    n_skip = tl.maximum(NSUB - 1 - (p_last - blk_last * BLK) // SUBK, 0)
    n_it = ucnt * NSUB - n_skip
    if SPLIT:
        it0 = n_it * pid_s // nsplit
        it1 = n_it * (pid_s + 1) // nsplit
    else:
        it0 = 0
        it1 = n_it
    # index chain (union entry -> block id -> positions -> paged slots) is software-pipelined by hand one
    # iteration ahead; the K / V gathers of the next step are pipelined by Triton (NUM_STAGES).
    i0 = tl.minimum(it0 // NSUB, ucnt - 1)
    if TRIVIAL:
        blk_n = i0
        mem_n = 255
    else:
        blk_n = tl.load(uid_ptr + ubase + i0)
        mem_n = tl.load(umem_ptr + ubase + i0)
    p0_n = blk_n * BLK + (it0 % NSUB) * SUBK
    pos_n = p0_n + offs_k
    slots_n = tl.load(r2t_ptr + sid * stride_r2t + pos_n, mask=pos_n < seq_len, other=0)
    for it in tl.range(it0, it1, num_stages=NUM_STAGES):
        mem = mem_n
        pos = pos_n
        p0 = p0_n
        slots = _wrap_slot(slots_n.to(tl.int64), max_slots)
        itn = tl.minimum(it + 1, it1 - 1)
        i_n = itn // NSUB
        if TRIVIAL:
            blk_n = i_n
            mem_n = 255
        else:
            blk_n = tl.load(uid_ptr + ubase + i_n)
            mem_n = tl.load(umem_ptr + ubase + i_n)
        p0_n = blk_n * BLK + (itn % NSUB) * SUBK
        pos_n = p0_n + offs_k
        slots_n = tl.load(
            r2t_ptr + sid * stride_r2t + pos_n, mask=pos_n < seq_len, other=0
        )
        pmask = pos < seq_len
        k = tl.load(
            k_ptr + slots[None, :] * stride_ks + offs_d[:, None],
            mask=pmask[None, :],
            other=0.0,
        )
        qk = tl.dot(
            q, _e4m3_to_f16_scaled(k)
        )  # fp16 MMA, fp32 acc; raw scores, qk_scale (with the 2^8) in exp2
        lim = tl.where(
            ((mem >> tbit) & 1) != 0, pos_r - p0, -1
        )  # one compare per element (as _attn_tma_kernel)
        qk = tl.where(offs_k[None, :] <= lim[:, None], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        m_s = m_new * qk_scale
        p = tl.exp2(qk * qk_scale - m_s[:, None])
        alpha = tl.exp2(m_i * qk_scale - m_s)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(
            v_ptr + slots[:, None] * stride_vs + offs_d[None, :],
            mask=pmask[:, None],
            other=0.0,
        )
        acc = tl.dot(
            p.to(tl.float16), _e4m3_to_f16_scaled(v), acc
        )  # acc = 2^-8 * P.V (fp16 P, fp32 acc)
        m_i = m_new
    if SPLIT:  # unnormalised partial (acc, m, l) of this split; _merge_kernel combines the splits
        pbase = part_ptr + (tile * nsplit + pid_s).to(tl.int64) * (M * (D + 2))
        tl.store(pbase + offs_m[:, None] * D + offs_d[None, :], acc)
        tl.store(
            pbase + M * D + offs_m, m_i * qk_scale
        )  # running max in the exp2 domain of the merge
        tl.store(pbase + M * D + M + offs_m, l_i)
    else:
        l_safe = tl.where(l_i > 0, l_i, 1.0) * (1.0 / 256.0)  # undo the 2^-8 of V
        out = acc / l_safe[:, None]
        row_o = (q_start + tok).to(tl.int64) * stride_on + head * stride_oh
        tl.store(
            o_ptr + row_o[:, None] + offs_d[None, :],
            out.to(o_ptr.dtype.element_ty),
            mask=tok_ok[:, None],
        )


@triton.jit(
    do_not_specialize=["n_req", "nsplit"],
    do_not_specialize_on_alignment=["cu_seqlens"],
)
def _merge_kernel(
    part_ptr,
    o_ptr,
    cu_seqlens,
    stride_on,
    stride_oh,
    n_req,
    nsplit,
    G_: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    MR: tl.constexpr,
    V_SCALE: tl.constexpr,
    MAX_SPLIT: tl.constexpr,
    GROUPS: tl.constexpr,
):
    # V_SCALE: the partial accumulators hold V_SCALE * P.V (the attention kernel's exact 2^-8 widening of V)
    # grid (ragged tiles, M // MR): each program merges MR of the tile's M = G_ * H rows. The split loops are
    # unrolled to MAX_SPLIT with masks so all partial loads are in flight at once (latency-bound otherwise).
    tile = tl.program_id(0)
    if GROUPS > 1:
        hg = tl.program_id(2)  # group of H heads, as in _attn_kernel
        o_ptr += hg * H * stride_oh
        part_ptr += hg * (tl.num_programs(0) * nsplit * (G_ * H) * (D + 2))
    pid_b, tile0 = _locate(cu_seqlens, n_req, tile, G_, True)
    if pid_b >= n_req:
        return
    pid_t = tile - tile0
    q_start = tl.load(cu_seqlens + pid_b)
    q_len = tl.load(cu_seqlens + pid_b + 1) - q_start
    if pid_t * G_ >= q_len:
        return
    gdc_wait()  # PDL: the attention partials complete and visible
    M: tl.constexpr = G_ * H
    offs_m = tl.program_id(1) * MR + tl.arange(0, MR)
    offs_d = tl.arange(0, D)
    base = part_ptr + (tile * nsplit).to(tl.int64) * (M * (D + 2))
    m_all = tl.full((MR,), -1.0e30, dtype=tl.float32)
    for sp in tl.static_range(MAX_SPLIT):
        m_all = tl.maximum(
            m_all,
            tl.load(
                base + sp * (M * (D + 2)) + M * D + offs_m,
                mask=(offs_m < M) & (sp < nsplit),
                other=-1.0e30,
            ),
        )
    l_all = tl.zeros((MR,), dtype=tl.float32)
    acc = tl.zeros((MR, D), dtype=tl.float32)
    for sp in tl.static_range(MAX_SPLIT):
        pb = base + sp * (M * (D + 2))
        ok = sp < nsplit
        w = tl.where(
            ok,
            tl.exp2(
                tl.load(pb + M * D + offs_m, mask=(offs_m < M) & ok, other=0.0) - m_all
            ),
            0.0,
        )
        l_all += w * tl.load(pb + M * D + M + offs_m, mask=(offs_m < M) & ok, other=0.0)
        acc += w[:, None] * tl.load(
            pb + offs_m[:, None] * D + offs_d[None, :], mask=ok, other=0.0
        )
    tok = pid_t * G_ + offs_m // H
    head = offs_m % H
    l_safe = tl.where(l_all > 0, l_all, 1.0) * V_SCALE
    out = acc / l_safe[:, None]
    row_o = (q_start + tok).to(tl.int64) * stride_on + head * stride_oh
    tl.store(
        o_ptr + row_o[:, None] + offs_d[None, :],
        out.to(o_ptr.dtype.element_ty),
        mask=(tok < q_len)[:, None],
    )


@triton.jit(
    do_not_specialize=["max_slots", "n_req", "n_tiles"],
    do_not_specialize_on_alignment=[
        "cu_seqlens",
        "seq_lens",
        "prefix_lens",
        "slot_ids",
    ],
)
def _widen_kernel(
    k_ptr,
    v_ptr,
    kw_ptr,
    vw_ptr,
    r2t_ptr,
    seq_lens,
    slot_ids,
    stride_ks,
    stride_vs,
    stride_r2t,
    max_k,
    max_slots,
    topk_ptr,
    uid_ptr,
    umem_ptr,
    ucnt_ptr,
    cu_seqlens,
    prefix_lens,
    n_req,
    tile_map,
    n_tiles,
    BT: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    TRIVIAL: tl.constexpr,
    G_: tl.constexpr,
    TOPK_: tl.constexpr,
    UCAP_: tl.constexpr,
):
    # e4m3 K / V of every position of a request -> dense position-indexed fp16 [B, max_k, D] (exact)
    # positions seq_len .. round_up(seq_len, BLK) - 1 are written as zeros (the TMA tiles read whole sub-blocks)
    pid = tl.program_id(0)
    pid_b = tl.program_id(1)
    if TRIVIAL:
        # every row has <= TOPK_ visible blocks, so no score / select pass ran: write topk_idx (0 .. nb - 1, -1 tail),
        # each attention tile's union (blocks 0 .. the tile's last, every token a member; causality masks the
        # blocks after a token's own) and its tile_map entry here, program pid taking tiles pid, pid + grid, ...
        q_start = tl.load(cu_seqlens + pid_b)
        q_len = tl.load(cu_seqlens + pid_b + 1) - q_start
        if pid * G_ < q_len:
            prefix = tl.load(prefix_lens + pid_b)
            _, tile0 = _locate(cu_seqlens, n_req, q_start, G_, False)
            offs_tk = tl.arange(0, TOPK_)
            offs_g = tl.arange(0, G_)
            for t in range(pid, tl.cdiv(q_len, G_), tl.num_programs(0)):
                rows = t * G_ + offs_g
                nb_g = (prefix + rows) // BLK + 1
                ids = tl.where(offs_tk[None, :] < nb_g[:, None], offs_tk[None, :], -1)
                tl.store(
                    topk_ptr
                    + (q_start + rows).to(tl.int64)[:, None] * TOPK_
                    + offs_tk[None, :],
                    ids,
                    mask=(rows < q_len)[:, None],
                )
                uc = (prefix + tl.minimum(q_len, (t + 1) * G_) - 1) // BLK + 1
                tile = tile0 + t
                ub = tile.to(tl.int64) * UCAP_
                tl.store(uid_ptr + ub + offs_tk, offs_tk, mask=offs_tk < uc)
                tl.store(
                    umem_ptr + ub + offs_tk,
                    tl.full((TOPK_,), 255, tl.int32),
                    mask=offs_tk < uc,
                )
                tl.store(ucnt_ptr + tile, uc)
                _write_tile_map(
                    tile_map,
                    tile,
                    pid_b,
                    t,
                    q_start,
                    q_len,
                    cu_seqlens,
                    n_req,
                    n_tiles,
                    G_,
                )
    seq_len = tl.load(seq_lens + pid_b)
    seq_pad = tl.cdiv(seq_len, BLK) * BLK
    if pid * BT >= seq_pad:
        return
    sid = tl.load(slot_ids + pid_b).to(tl.int64)
    pos = pid * BT + tl.arange(0, BT)
    pm = pos < seq_len
    wm = pos < seq_pad
    offs_d = tl.arange(0, D)
    slots = _wrap_slot(
        tl.load(r2t_ptr + sid * stride_r2t + pos, mask=pm, other=0).to(tl.int64),
        max_slots,
    )
    row = (pid_b.to(tl.int64) * max_k + pos)[:, None] * D + offs_d[None, :]
    k = tl.load(
        k_ptr + slots[:, None] * stride_ks + offs_d[None, :],
        mask=pm[:, None],
        other=0.0,
    )
    tl.store(kw_ptr + row, k.to(tl.float16), mask=wm[:, None])
    v = tl.load(
        v_ptr + slots[:, None] * stride_vs + offs_d[None, :],
        mask=pm[:, None],
        other=0.0,
    )
    tl.store(vw_ptr + row, v.to(tl.float16), mask=wm[:, None])


@triton.jit(
    do_not_specialize=["n_req"],
    do_not_specialize_on_alignment=["cu_seqlens", "seq_lens", "prefix_lens"],
)
def _attn_tma_kernel(
    q_ptr,
    kw_desc,
    vw_desc,
    o_ptr,
    uid_ptr,
    umem_ptr,
    ucnt_ptr,
    cu_seqlens,
    seq_lens,
    prefix_lens,
    stride_qn,
    stride_qh,
    stride_on,
    stride_oh,
    max_k,
    n_req,
    qk_scale,
    tile_map,
    G_: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    UCAP_: tl.constexpr,
    SUBK: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    GROUPS: tl.constexpr,
):
    # As _attn_kernel, over the dense position-indexed fp16 K / V written by the widening pass: each 64-key step
    # is one TMA tile load per K and V straight into the wgmma shared-memory operands (3-stage pipeline). Rows
    # past seq_len inside the last block are zeros written by the widening and masked here. The tile's request comes
    # from tile_map (written by the select / widening launch before this one; see the module docstring).
    # order as _attn_kernel: requests in batch order, each request's latest tiles first
    t_asc = tl.program_id(0)
    if GROUPS > 1:
        # axis 1: group of H heads (attention TP4 runs two groups over the same unions)
        hg = tl.program_id(1)
        q_ptr += hg * H * stride_qh
        o_ptr += hg * H * stride_oh
    pid_b = n_req * 0
    if n_req > 1:
        pid_b = tl.load(tile_map + 2 * t_asc)
        t_asc = tl.load(tile_map + 2 * t_asc + 1)
    if pid_b >= n_req:
        return
    q_start = tl.load(cu_seqlens + pid_b)
    q_len = tl.load(cu_seqlens + pid_b + 1) - q_start
    pid_t = tl.cdiv(q_len, G_) - 1 - t_asc
    if pid_t < 0:
        return
    tile = tl.program_id(0) - t_asc + pid_t
    prefix = tl.load(prefix_lens + pid_b)
    ucnt = tl.load(ucnt_ptr + tile)
    ubase = tile.to(tl.int64) * UCAP_
    rbase = pid_b * max_k
    M: tl.constexpr = G_ * H
    offs_m = tl.arange(0, M)
    tok = pid_t * G_ + offs_m // H
    head = offs_m % H
    tok_ok = tok < q_len
    offs_d = tl.arange(0, D)
    row_q = (q_start + tok).to(tl.int64) * stride_qn + head * stride_qh
    q = tl.load(
        q_ptr + row_q[:, None] + offs_d[None, :], mask=tok_ok[:, None], other=0.0
    ).to(tl.float16)
    pos_r = prefix + tok
    tbit = offs_m // H
    offs_k = tl.arange(0, SUBK)
    NSUB: tl.constexpr = BLK // SUBK
    m_i = tl.full((M,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((M,), dtype=tl.float32)
    acc = tl.zeros((M, D), dtype=tl.float32)
    p_last = prefix + tl.minimum(q_len, (pid_t + 1) * G_) - 1
    blk_last = tl.load(uid_ptr + ubase + ucnt - 1)
    n_skip = tl.maximum(NSUB - 1 - (p_last - blk_last * BLK) // SUBK, 0)
    n_it = ucnt * NSUB - n_skip
    for it in tl.range(0, n_it, num_stages=NUM_STAGES):
        i_c = it // NSUB
        blk = tl.load(uid_ptr + ubase + i_c)
        mem = tl.load(umem_ptr + ubase + i_c)
        p0 = blk * BLK + (it % NSUB) * SUBK
        k = kw_desc.load([rbase + p0, 0])  # [SUBK, D]
        qk = tl.dot(
            q, tl.trans(k)
        )  # raw scores; the softmax scale is applied inside the exponent (one FFMA)
        # row r keeps key column c iff its token selects the block and p0 + c <= pos_r (one compare per element)
        lim = tl.where(((mem >> tbit) & 1) != 0, pos_r - p0, -1)
        qk = tl.where(offs_k[None, :] <= lim[:, None], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        m_s = m_new * qk_scale
        p = tl.exp2(qk * qk_scale - m_s[:, None])
        alpha = tl.exp2(m_i * qk_scale - m_s)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = vw_desc.load([rbase + p0, 0])  # [SUBK, D]
        acc = tl.dot(p.to(tl.float16), v, acc)
        m_i = m_new
    l_safe = tl.where(l_i > 0, l_i, 1.0)
    out = acc / l_safe[:, None]
    row_o = (q_start + tok).to(tl.int64) * stride_on + head * stride_oh
    tl.store(
        o_ptr + row_o[:, None] + offs_d[None, :],
        out.to(o_ptr.dtype.element_ty),
        mask=tok_ok[:, None],
    )
