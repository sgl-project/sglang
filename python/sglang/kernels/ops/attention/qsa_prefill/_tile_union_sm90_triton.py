"""Triton kernels of the SM90 QSA tile-union sparse prefill (see tile_union_sm90.py).

Every runtime integer is excluded from Triton's value specialisation, so a kernel's
variants are exactly its constexprs (precompiled by ``tile_union_sm90_precompile``).
"""

import triton
import triton.language as tl


@triton.jit
def _locate(cu_q, n_req, x, G_: tl.constexpr, BY_TILE: tl.constexpr):
    # (request b, first tile id of b) of ragged tile id x (BY_TILE) or of row x
    CH: tl.constexpr = 16
    b = n_req * 0
    off = n_req * 0
    carry = n_req * 0
    for c0 in range(0, tl.where(n_req > 1, n_req, 0), CH):
        i = c0 + tl.arange(0, CH)
        m = i < n_req
        s = tl.load(cu_q + i, mask=m, other=0).to(tl.int32)
        e = tl.load(cu_q + i + 1, mask=m, other=0).to(tl.int32)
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
def _or(a, b):
    return a | b


@triton.jit(do_not_specialize=["n_req"])
def _wide_kernel(
    idx_ptr,
    cu_q,
    cnt_ptr,
    n_req,
    TOPK: tl.constexpr,
    G_: tl.constexpr,
    S: tl.constexpr,
    CH: tl.constexpr,
    MIN_OVERLAP_INV: tl.constexpr,
):
    # Counts tiles whose adjacent sampled rows (j0 / j0 + 1, j0 + 4 / j0 + 5) share
    # < 1 / MIN_OVERLAP_INV of their blocks. With at least half the tiles like that
    # the call takes the per-row kernel. Speed only: both paths are exact.
    tile = tl.program_id(0)
    b, toff = _locate(cu_q, n_req, tile, G_, True)
    q0 = tl.load(cu_q + b).to(tl.int32)
    q_len = tl.load(cu_q + b + 1).to(tl.int32) - q0
    j0 = (tile - toff) * G_
    last = tl.minimum(q_len - j0, G_) - 1
    offs_s = tl.arange(0, S) * (TOPK // S)
    offs_c = tl.arange(0, CH)
    hit = 0
    nval = 0
    for pr in tl.static_range(2):
        ra = q0 + j0 + tl.minimum(4 * pr, last)
        rb = q0 + j0 + tl.minimum(4 * pr + 1, last)
        sa = tl.load(
            idx_ptr + ra.to(tl.int64) * TOPK + offs_s, mask=offs_s < TOPK, other=-1
        )
        sva = sa >= 0
        ba = tl.where(sva, sa >> 2, -7)
        eq = tl.zeros([S, CH], dtype=tl.int32)
        for c0 in range(0, TOPK, 4 * CH):
            # every 4th entry: one per block when a row lists blocks as 4 consecutive entries
            e_off = c0 + 4 * offs_c
            eb = tl.load(
                idx_ptr + rb.to(tl.int64) * TOPK + e_off, mask=e_off < TOPK, other=-1
            )
            bb = tl.where(eb >= 0, eb >> 2, -9)
            eq = eq | (ba[:, None] == bb[None, :]).to(tl.int32)
        found = tl.max(eq, axis=1) != 0
        hit += tl.sum((found & sva).to(tl.int32), axis=0)
        nval += tl.sum(sva.to(tl.int32), axis=0)
    if hit * MIN_OVERLAP_INV < nval:
        tl.atomic_add(cnt_ptr, 1, sem="relaxed")


@triton.jit(do_not_specialize=["n_req", "n_tiles", "NB"])
def _scatter_kernel(
    idx_ptr,
    cu_q,
    kv_lens,
    bm_ptr,
    cnt_ptr,
    n_req,
    n_tiles,
    NB,
    TOPK: tl.constexpr,
    CH: tl.constexpr,
    NCH: tl.constexpr,
    G_: tl.constexpr,
):
    # Program (row, i) ORs entries [i * NCH * CH, (i + 1) * NCH * CH) of one row into
    # its tile's bitmap row: bit (row_in_tile * 4 + pos % 4) of word pos // 4.
    if tl.load(cnt_ptr) * 2 >= n_tiles:
        return
    row = tl.program_id(0)
    b, toff = _locate(cu_q, n_req, row, G_, False)
    q0 = tl.load(cu_q + b).to(tl.int32)
    q_len = tl.load(cu_q + b + 1).to(tl.int32) - q0
    j = row - q0
    # Entries past the row's position are dropped: _compact_kernel clears only the
    # tile's causal range, so such a bit would survive into the next call.
    pos = tl.load(kv_lens + b) - q_len + j
    tile = toff + j // G_
    rbit = (j % G_) * 4
    bm_row = bm_ptr + tile.to(tl.int64) * NB
    for c in tl.static_range(NCH):
        offs = (tl.program_id(1) * NCH + c) * CH + tl.arange(0, CH)
        e = tl.load(
            idx_ptr + row.to(tl.int64) * TOPK + offs, mask=offs < TOPK, other=-1
        )
        ok = (e >= 0) & (e <= pos)
        e = tl.where(ok, e, 0)
        bits = (1 << (rbit + (e & 3))).to(tl.int32)
        # 4 consecutive valid entries of one block: one atomic with their bits ORed
        blk4 = tl.reshape(tl.where(ok, e >> 2, -1), (CH // 4, 4))
        lo = tl.min(blk4, axis=1)
        same = (lo == tl.max(blk4, axis=1)) & (lo >= 0)
        gbits = tl.reduce(tl.reshape(bits, (CH // 4, 4)), 1, _or)
        tl.atomic_or(bm_row + tl.maximum(lo, 0), gbits, mask=same, sem="relaxed")
        rest = tl.reshape(tl.reshape(ok, (CH // 4, 4)) & ~same[:, None], (CH,))
        tl.atomic_or(bm_row + (e >> 2), bits, mask=rest, sem="relaxed")


@triton.jit(do_not_specialize=["n_req", "n_tiles", "NB", "UCAP"])
def _compact_kernel(
    bm_ptr,
    uid_ptr,
    umask_ptr,
    ucnt_ptr,
    tinfo_ptr,
    cnt_ptr,
    o_ptr,
    cu_q,
    kv_lens,
    n_req,
    n_tiles,
    NB,
    UCAP,
    G_: tl.constexpr,
    ROW_ELEMS: tl.constexpr,
    CH: tl.constexpr,
    WIDE: tl.constexpr,
):
    # Per tile: ascending union of blocks (first token) + 32-bit (row, token) membership
    # words; re-zeroes the bitmap row and records the tile's (request, first row).
    tile = tl.program_id(0)
    b, toff = _locate(cu_q, n_req, tile, G_, True)
    q0 = tl.load(cu_q + b).to(tl.int32)
    q_len = tl.load(cu_q + b + 1).to(tl.int32) - q0
    kv_len = tl.load(kv_lens + b)
    j0 = (tile - toff) * G_
    tl.store(tinfo_ptr + 2 * tile, b)
    tl.store(tinfo_ptr + 2 * tile + 1, j0)
    if tl.load(cnt_ptr) * 2 >= n_tiles:
        tl.store(ucnt_ptr + tile, WIDE)  # per-row call
        return
    p_last = kv_len - q_len + tl.minimum(q_len, j0 + G_) - 1
    nb = p_last // 4 + 1
    bm = bm_ptr + tile.to(tl.int64) * NB
    ub = tile.to(tl.int64) * UCAP
    cnt = 0
    kv_last = kv_len - 1
    for c0 in range(0, nb, CH):
        offs = c0 + tl.arange(0, CH)
        w = tl.load(bm + offs, mask=offs < nb, other=0)
        nz = w != 0
        pos = cnt + tl.cumsum(nz.to(tl.int32), axis=0) - 1
        tl.store(bm + offs, tl.zeros_like(w), mask=nz)
        # The request's last block may extend past its last token: shift that window
        # back by d tokens (the tokens it then also covers in the previous block get no
        # membership bit), so every K / V row the attention reads lies inside the
        # request. The top d tokens of the old window are past the request, so no
        # membership bit is shifted out.
        base = offs * 4
        d = tl.minimum(tl.maximum(base + 3 - kv_last, 0), base)
        tl.store(uid_ptr + ub + pos, base - d, mask=nz)
        tl.store(umask_ptr + ub + pos, w << d, mask=nz)
        cnt += tl.sum(nz.to(tl.int32), axis=0)
    tl.store(ucnt_ptr + tile, cnt)
    if cnt == 0:
        # No row of the tile has a key: the attention kernels skip it, its rows are 0.
        offs_e = tl.arange(0, CH)
        rows = tl.minimum(q_len - j0, G_)
        o_tile = o_ptr + (q0 + j0).to(tl.int64) * ROW_ELEMS
        for e0 in range(0, rows * ROW_ELEMS, CH):
            m = e0 + offs_e < rows * ROW_ELEMS
            tl.store(
                o_tile + e0 + offs_e,
                tl.zeros([CH], dtype=o_ptr.dtype.element_ty),
                mask=m,
            )


@triton.jit(do_not_specialize=["n_tiles"])
def _order_kernel(ucnt_ptr, order_ptr, n_tiles, CH: tl.constexpr):
    # Longest-processing-time order for the CuTe kernel: tile i goes to slot
    # #tiles with a larger union (ties: later tile first).
    i = tl.program_id(0)
    u = tl.load(ucnt_ptr + i)
    rank = 0
    for c0 in range(0, n_tiles, CH):
        j = c0 + tl.arange(0, CH)
        uj = tl.load(ucnt_ptr + j, mask=j < n_tiles, other=-1)
        before = (uj > u) | ((uj == u) & (j > i))
        rank += tl.sum(before.to(tl.int32), axis=0)
    tl.store(order_ptr + rank, i)


@triton.jit
def _kv_rows(
    pos,
    b,
    k_base_row,
    r2t_ptr,
    r2t_stride,
    req_idx,
    SLOTS: tl.constexpr,
    OFF32: tl.constexpr,
):
    # K / V row of request-relative positions: packed row, or KV-pool slot via req_to_token
    if SLOTS:
        rid = tl.load(req_idx + b)
        r = tl.load(r2t_ptr + rid * r2t_stride + pos)
        if OFF32:
            return r
        else:
            return r.to(tl.int64)
    else:
        if OFF32:
            return k_base_row.to(tl.int32) + pos
        else:
            return k_base_row + pos.to(tl.int64)


@triton.jit
def _union_step(
    uid_ptr,
    umask_ptr,
    ub,
    e,
    n_tok,
    kv_last,
    b,
    k_base_row,
    r2t_ptr,
    r2t_stride,
    req_idx,
    g,
    kv_stride,
    HD,
    SLOTS: tl.constexpr,
    OFF32: tl.constexpr,
    CLAMP: tl.constexpr,
):
    # K / V element offsets and membership words of union tokens e (past the union:
    # position 0, no member). Masked keys still enter P.V with p = 0, so every row read
    # must be finite data inside the request: _compact_kernel guarantees it for
    # requests of >= 4 tokens, CLAMP for shorter ones.
    e_ok = e < n_tok
    base = tl.load(uid_ptr + ub + (e >> 2), mask=e_ok, other=0)
    mem = tl.load(umask_ptr + ub + (e >> 2), mask=e_ok, other=0)
    pos = base + (e & 3)
    if CLAMP:
        pos = tl.minimum(pos, kv_last)
    rows = _kv_rows(pos, b, k_base_row, r2t_ptr, r2t_stride, req_idx, SLOTS, OFF32)
    return rows * kv_stride + g * HD, mem


@triton.jit
def _store_tile(o_ptr, flag_ptr, out, row_q, q0, j0, q_len, g, G_: tl.constexpr, H: tl.constexpr, HD: tl.constexpr, NKV: tl.constexpr):  # fmt: skip
    # Stores the tile's [G_ * H, HD] output of KV head g and sets flag[row * NKV + g] of each
    # row with a non-finite value for _row_kernel (masked keys enter P.V with p = 0, 0 * NaN = NaN).
    out = out.to(o_ptr.dtype.element_ty)
    r = j0 + tl.arange(0, G_)
    tok_ok = j0 + tl.arange(0, G_ * H) // H < q_len
    offs_d = tl.arange(0, HD)
    tl.store(o_ptr + row_q[:, None] + offs_d[None, :], out, mask=tok_ok[:, None])
    bad = tl.max(tl.where(tl.abs(out.to(tl.float32)) < float("inf"), 0, 1), 1)
    bad = tl.max(tl.reshape(bad, (G_, H)), 1)
    tl.store(flag_ptr + (q0 + r) * NKV + g, bad, mask=(bad != 0) & (r < q_len))


@triton.jit(do_not_specialize=["r2t_stride", "n_tiles", "UCAP", "wide_blocks"])
def _attn_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    uid_ptr,
    umask_ptr,
    ucnt_ptr,
    tinfo_ptr,
    cu_q,
    cu_k,
    kv_lens,
    r2t_ptr,
    r2t_stride,
    req_idx,
    part_ptr,
    flag_ptr,
    n_tiles,
    UCAP,
    qk_scale,
    wide_blocks,
    G_: tl.constexpr,
    H: tl.constexpr,
    HD: tl.constexpr,
    NKV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SLOTS: tl.constexpr,
    OFF32: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    LAZY: tl.constexpr,
    NSPLIT: tl.constexpr,
    CLAMP: tl.constexpr,
):
    # Per (tile, KV head): streams the union BLOCK_N tokens at a time, membership-masked
    # fp32 online softmax (the running max starts finite, so a row without keys in a step
    # never computes -inf - -inf). NSPLIT > 1: program_id(2) walks an even share of the
    # union and writes unnormalised (acc, m, l) for _merge_kernel.
    tile = n_tiles - 1 - tl.program_id(0)  # latest tiles (widest unions) first
    g = tl.program_id(1)
    ucnt = tl.load(ucnt_ptr + tile)
    if ucnt > wide_blocks:
        return
    if ucnt == 0:
        return  # zeroed by _compact_kernel
    b = tl.load(tinfo_ptr + 2 * tile)
    j0 = tl.load(tinfo_ptr + 2 * tile + 1)
    q0 = tl.load(cu_q + b)
    q_len = (tl.load(cu_q + b + 1) - q0).to(tl.int32)
    k_base_row = tl.load(cu_k + b)
    kv_last = 0
    if CLAMP:
        kv_last = tl.load(kv_lens + b) - 1
    M: tl.constexpr = G_ * H
    offs_m = tl.arange(0, M)
    tok = j0 + offs_m // H
    tok_ok = tok < q_len
    head = g * H + offs_m % H
    offs_d = tl.arange(0, HD)
    row_q = (q0 + tok).to(tl.int64) * (H * NKV * HD) + head * HD
    q = tl.load(
        q_ptr + row_q[:, None] + offs_d[None, :], mask=tok_ok[:, None], other=0.0
    )
    tsh = (offs_m // H) * 4
    offs_n = tl.arange(0, BLOCK_N)
    m_i = tl.full((M,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((M,), dtype=tl.float32)
    acc = tl.zeros((M, HD), dtype=tl.float32)
    ub = tile.to(tl.int64) * UCAP
    n_tok = ucnt * 4
    t0 = 0
    if NSPLIT > 1:
        per = tl.cdiv(tl.cdiv(n_tok, BLOCK_N), NSPLIT) * BLOCK_N
        t0 = tl.program_id(2) * per
        n_tok = tl.minimum(n_tok, t0 + per)
    # the index chain (union entry -> block -> position -> K / V row) runs one step
    # ahead by hand; Triton pipelines the K / V gathers (NUM_STAGES)
    kv_off_n, mem_n = _union_step(
        uid_ptr, umask_ptr, ub, t0 + offs_n, n_tok, kv_last, b, k_base_row, r2t_ptr,
        r2t_stride, req_idx, g, NKV * HD, HD, SLOTS, OFF32, CLAMP,
    )  # fmt: skip
    for start in tl.range(t0, n_tok, BLOCK_N, num_stages=NUM_STAGES):
        kv_off = kv_off_n
        mem = mem_n
        kv_off_n, mem_n = _union_step(
            uid_ptr, umask_ptr, ub, start + BLOCK_N + offs_n, n_tok, kv_last, b,
            k_base_row, r2t_ptr, r2t_stride, req_idx, g, NKV * HD, HD, SLOTS, OFF32, CLAMP,
        )  # fmt: skip
        k = tl.load(k_ptr + kv_off[:, None] + offs_d[None, :])
        s = tl.dot(q, tl.trans(k))
        memc = mem >> (offs_n & 3)
        sel = ((memc[None, :] >> tsh[:, None]) & 1) != 0
        s = tl.where(sel, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        # lazy rescale: the running max moves only when some row grew by > LAZY (log2
        # units), so p <= 2^LAZY (raw q.k scores; the softmax scale enters as one FFMA)
        if tl.max(m_new - m_i, axis=0) * qk_scale > LAZY:
            alpha = tl.exp2((m_i - m_new) * qk_scale)
            l_i = l_i * alpha
            acc = acc * alpha[:, None]
            m_i = m_new
        p = tl.exp2(s * qk_scale - (m_i * qk_scale)[:, None])
        l_i = l_i + tl.sum(p, axis=1)
        v = tl.load(v_ptr + kv_off[:, None] + offs_d[None, :])
        acc = tl.dot(p.to(v.dtype), v, acc)
    if NSPLIT > 1:
        pb = ((tile * NKV + g) * NSPLIT + tl.program_id(2)).to(tl.int64) * (
            M * (HD + 2)
        )
        tl.store(part_ptr + pb + offs_m[:, None] * HD + offs_d[None, :], acc)
        tl.store(part_ptr + pb + M * HD + offs_m, m_i)
        tl.store(part_ptr + pb + M * HD + M + offs_m, l_i)
    else:
        out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
        _store_tile(o_ptr, flag_ptr, out, row_q, q0, j0, q_len, g, G_, H, HD, NKV)


@triton.jit(do_not_specialize=["n_tiles", "wide_blocks"])
def _merge_kernel(
    o_ptr,
    part_ptr,
    flag_ptr,
    ucnt_ptr,
    tinfo_ptr,
    cu_q,
    n_tiles,
    qk_scale,
    wide_blocks,
    G_: tl.constexpr,
    H: tl.constexpr,
    HD: tl.constexpr,
    NKV: tl.constexpr,
    NSPLIT: tl.constexpr,
):
    # o = sum_s w_s acc_s / sum_s w_s l_s, w_s = 2^((m_s - m) * qk_scale)
    tile = tl.program_id(0)
    g = tl.program_id(1)
    ucnt = tl.load(ucnt_ptr + tile)
    if ucnt > wide_blocks:
        return
    if ucnt == 0:
        return
    b = tl.load(tinfo_ptr + 2 * tile)
    j0 = tl.load(tinfo_ptr + 2 * tile + 1)
    q0 = tl.load(cu_q + b)
    q_len = (tl.load(cu_q + b + 1) - q0).to(tl.int32)
    M: tl.constexpr = G_ * H
    offs_m = tl.arange(0, M)
    offs_d = tl.arange(0, HD)
    tok = j0 + offs_m // H
    tok_ok = tok < q_len
    base = ((tile * NKV + g) * NSPLIT).to(tl.int64) * (M * (HD + 2))
    m = tl.full((M,), -1.0e30, dtype=tl.float32)
    for sp in tl.static_range(NSPLIT):
        m = tl.maximum(
            m, tl.load(part_ptr + base + sp * (M * (HD + 2)) + M * HD + offs_m)
        )
    l = tl.zeros((M,), dtype=tl.float32)
    acc = tl.zeros((M, HD), dtype=tl.float32)
    for sp in tl.static_range(NSPLIT):
        pb = base + sp * (M * (HD + 2))
        w = tl.exp2((tl.load(part_ptr + pb + M * HD + offs_m) - m) * qk_scale)
        l += w * tl.load(part_ptr + pb + M * HD + M + offs_m)
        acc += w[:, None] * tl.load(
            part_ptr + pb + offs_m[:, None] * HD + offs_d[None, :]
        )
    out = acc / tl.where(l > 0, l, 1.0)[:, None]
    row_o = (q0 + tok).to(tl.int64) * (H * NKV * HD) + (g * H + offs_m % H) * HD
    _store_tile(o_ptr, flag_ptr, out, row_o, q0, j0, q_len, g, G_, H, HD, NKV)


@triton.jit(do_not_specialize=["r2t_stride", "n_req", "n_tiles"])
def _row_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    idx_ptr,
    cnt_ptr,
    flag_ptr,
    cu_q,
    cu_k,
    kv_lens,
    r2t_ptr,
    r2t_stride,
    req_idx,
    n_req,
    n_tiles,
    scale,
    G_: tl.constexpr,
    H: tl.constexpr,
    HD: tl.constexpr,
    NKV: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SLOTS: tl.constexpr,
    MODE: tl.constexpr,
):
    # The per-row body of sparse_attn._sparse_gqa_chunk_prefill (BLOCK_M = 16 holds the
    # 8 heads of one KV head, q pre-scaled in bf16), for every row of a tiny call (MODE 0)
    # or of a per-row call (MODE 1, 2). MODE 2 / 3 also redo, after a union call, a row the
    # union flagged non-finite, and clear its flag.
    row = tl.program_id(0)
    g = tl.program_id(1)
    BM: tl.constexpr = 16
    SQ: tl.constexpr = NKV * H * HD
    SK: tl.constexpr = NKV * HD
    offs_h = tl.arange(0, BM)
    h_ok = offs_h < H
    offs_d = tl.arange(0, HD)
    q_off = row.to(tl.int64) * SQ + (g * H + offs_h[:, None]) * HD + offs_d[None, :]
    if MODE != 0:
        redo = (tl.load(cnt_ptr) * 2 >= n_tiles).to(tl.int32)  # per-row call
        if MODE != 1:
            if redo == 0:
                f_ptr = flag_ptr + row * NKV + g
                redo = tl.load(f_ptr)
                if redo != 0:
                    tl.store(f_ptr, 0)
            elif MODE == 3:
                redo = redo * 0  # computed on the side stream
        if redo == 0:
            return
    b, toff = _locate(cu_q, n_req, row, G_, False)
    q0 = tl.load(cu_q + b)
    j = (row - q0).to(tl.int32)
    q_len = (tl.load(cu_q + b + 1) - q0).to(tl.int32)
    visible = tl.load(kv_lens + b) - q_len + j + 1
    row_topk = tl.minimum(TOPK, visible)
    row_limit = tl.minimum(TOPK, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    q = tl.load(q_ptr + q_off, mask=h_ok[:, None], other=0.0)
    q = (q * scale * 1.4426950408).to(q.dtype)
    if SLOTS:
        k_base = k_ptr + g * HD
        v_base = v_ptr + g * HD
        r2t_row = r2t_ptr + tl.load(req_idx + b) * r2t_stride
    else:
        k_start = tl.load(cu_k + b).to(tl.int64)
        k_base = k_ptr + k_start * SK + g * HD
        v_base = v_ptr + k_start * SK + g * HD
    irow = idx_ptr + row.to(tl.int64) * TOPK
    m_i = tl.full([BM], -float("inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, HD], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        cur = start + offs_n
        token = tl.load(irow + cur, mask=cur < TOPK, other=-1)
        valid = token >= 0
        if SLOTS:
            token = tl.load(r2t_row + token, mask=valid, other=0).to(tl.int64)
        keys = tl.load(
            k_base + token[None, :] * SK + offs_d[:, None],
            mask=valid[None, :],
            other=0.0,
        )
        values = tl.load(
            v_base + token[:, None] * SK + offs_d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        s = tl.where(valid[None, :], tl.dot(q, keys), -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        acc = tl.dot(p.to(values.dtype), values, acc * alpha[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(o_ptr + q_off, out.to(o_ptr.dtype.element_ty), mask=h_ok[:, None])
