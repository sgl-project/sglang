"""Muse Spark full-attention extend (prefill) on gfx950 in TLX: FP8 Q (per-tensor descale) over the paged FP8 KV cache
``[pages, 16, kv_heads, 64]``, causal, BF16 output. Same API as ``muse_extend_gluon.muse_extend_attention`` and the
FlyDSL ``muse_extend_attention_fly``; a port of the Gluon kernel's algorithm.

One program per (16-token query block, KV head) = 128 query columns (16 tokens x GQA 8), 4 warps splitting the
columns. Transposed form S^T = K Q^T and O^T = V^T P^T on 32x32x64 FP8 MFMAs (``tl.dot_scaled`` without scales on
pinned layouts, the f8f6f4 instruction): the softmax statistics reduce over keys inside a warp, and P^T's accumulator
registers are the B operand of the PV MFMA once its key rows are relabelled, so V rows are copied into LDS in that
relabelled key order and P never round-trips through LDS. The softmax denominator is summed on the matrix core
(ones @ P), as the FlyDSL kernel does: no VALU adds over keys, and the output agrees with FlyDSL to ~2e-5 rel-L2. K / V tiles of 128 keys are async-copied into two LDS
buffers (one barrier per tile) with page ids fetched two tiles ahead. P = 448 * exp2(.) keeps probabilities in the FP8
E4M3 range; the factor cancels in the final normalization.

As in FlyDSL: the running max is rescaled lazily (only when a score of the wave's columns exceeds it, through a
wave-local ``tlx.warp_any`` branch), the longest causal blocks launch first, MFMA operands stay out of AGPRs, and with
a wave-local warp_any (fbtriton, or a uTLX with tlx.wave_vote) the kernel runs at 3 waves / SIMD; older uTLX builds
vote across the program and run at 2 waves.
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

BLOCK_Q = 16
TILE = 128
NUM_WARPS = 4
LOG2_448 = 8.807354922057604


@triton.jit
def _find_seq(cu_q, q_block, num_seqs, BLOCK_Q: tl.constexpr):
    # Request owning q-block q_block in the grid's upper-bound numbering (cu_q[s] // BLOCK_Q + s).
    lo = 0
    hi = num_seqs
    while lo < hi:
        mid = (lo + hi) // 2
        if tl.load(cu_q + mid) // BLOCK_Q + mid <= q_block:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


@triton.jit
def _relabel(x, TILE: tl.constexpr, N: tl.constexpr):
    # Key rows 64 c + 32 t + 8 i + 4 h + j of the 32x32 accumulator -> 64 c + 32 h + 16 t + 4 i + j, the order the
    # k_width-32 B operand holds them in.
    y = tl.permute(tl.reshape(x, [TILE // 64, 2, 4, 2, 4, N]), [0, 3, 1, 2, 4, 5])
    return tl.reshape(y, [TILE, N])


@triton.jit
def _first(a, b):
    return a


@triton.jit
def _relabelled_keys(TILE: tl.constexpr):
    # vr[p]: the key held at B-operand position p (the inverse view of _relabel on an index vector).
    p = tl.arange(0, TILE)
    return (
        64 * (p // 64)
        + 32 * ((p // 16) % 2)
        + 8 * ((p // 4) % 4)
        + 4 * ((p // 32) % 2)
        + p % 4
    )


@triton.jit
def _pages(bt, j, kr, vr, seq_len, n_tiles, lo, PAGE: tl.constexpr, TILE: tl.constexpr):
    # Page ids of tile j's K rows (key order) and V rows (relabelled order); 0 past the end and below lo.
    key = j * TILE + kr
    key_v = j * TILE + vr
    live = j < n_tiles
    page = tl.load(bt + key // PAGE, mask=live & (key < seq_len) & (key >= lo), other=0)
    page_v = tl.load(
        bt + key_v // PAGE, mask=live & (key_v < seq_len) & (key_v >= lo), other=0
    )
    return page, page_v


@triton.jit
def _issue(
    K,
    V,
    j,
    page,
    page_v,
    kr,
    vr,
    kd,
    seq_len,
    kvh,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    k_dst,
    v_dst,
    n_tiles,
    lo,
    PAGE: tl.constexpr,
    TILE: tl.constexpr,
    MASKED: tl.constexpr,
):
    key = j * TILE + kr
    key_v = j * TILE + vr
    k_ptr = (
        K
        + page.to(tl.int64)[:, None] * k_s0
        + (key % PAGE)[:, None] * k_s1
        + kvh * k_s2
        + kd[None, :]
    )
    v_ptr = (
        V
        + page_v.to(tl.int64)[:, None] * v_s0
        + (key_v % PAGE)[:, None] * v_s1
        + kvh * v_s2
        + kd[None, :]
    )
    if MASKED:
        live = j < n_tiles
        tk = tlx.async_load(
            k_ptr,
            k_dst,
            mask=(live & (key < seq_len) & (key >= lo))[:, None],
            other=0.0,
        )
        tv = tlx.async_load(
            v_ptr,
            v_dst,
            mask=(live & (key_v < seq_len) & (key_v >= lo))[:, None],
            other=0.0,
        )
    else:
        tk = tlx.async_load(k_ptr, k_dst)
        tv = tlx.async_load(v_ptr, v_dst)
    tlx.async_load_commit_group([tk, tv])


@triton.jit
def _step(
    j,
    pg,
    pg_v,
    k_bufs,
    v_bufs,
    qt,
    m_i,
    l_i,
    acc,
    c,
    q_pos,
    seq_len,
    K,
    V,
    bt,
    kr,
    vr,
    kd,
    kvh,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    n_tiles,
    lo,
    PAGE: tl.constexpr,
    TILE: tl.constexpr,
    BM: tl.constexpr,
    NW: tl.constexpr,
    MASKED: tl.constexpr,
    NEXT_MASKED: tl.constexpr,
    WINDOW: tl.constexpr,
    SUM_MFMA: tl.constexpr,
    LAZY: tl.constexpr,
):
    # pg / pg_v: page ids of tile j + 1, loaded one iteration earlier. One barrier: tile j's copies (the only group in
    # flight) are visible to every warp, and every warp is done with tile j - 1's buffer, which takes tile j + 1 while
    # tile j computes.
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4, instr_shape=[32, 32, 64], transposed=False, warps_per_cta=[1, NW]
    )
    a_op: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=32)
    b_op: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=32)
    tlx.async_load_wait_group(0)
    tl.debug_barrier()
    nb = (j + 1) % 2
    _issue(
        K,
        V,
        j + 1,
        pg,
        pg_v,
        kr,
        vr,
        kd,
        seq_len,
        kvh,
        k_s0,
        k_s1,
        k_s2,
        v_s0,
        v_s1,
        v_s2,
        tlx.local_view(k_bufs, nb),
        tlx.local_view(v_bufs, nb),
        n_tiles,
        lo,
        PAGE,
        TILE,
        NEXT_MASKED,
    )
    pg, pg_v = _pages(bt, j + 2, kr, vr, seq_len, n_tiles, lo, PAGE, TILE)
    cb = j % 2
    ka = tlx.require_layout(
        tlx.local_load(tlx.local_view(k_bufs, cb), relaxed=True), a_op
    )
    s = tl.dot_scaled(
        ka,
        None,
        "e4m3",
        qt,
        None,
        "e4m3",
        tlx.zeros((TILE, BM), tl.float32, layout=mma),
    )
    if MASKED:
        kpos = j * TILE + tl.arange(0, TILE)
        ok = (kpos[:, None] <= q_pos[None, :]) & (kpos < seq_len)[:, None]
        if WINDOW > 0:
            ok = ok & (kpos[:, None] > q_pos[None, :] - WINDOW)
        s = tl.where(ok, s, float("-inf"))
    m_tile = tl.max(s, axis=0) * c
    if LAZY:
        # FlyDSL's lazy rescale: rescale only when a score of this wave's columns exceeds the running max. warp_any is
        # a wave-local ballot, so each wave takes or skips the branch on its own (no cross-wave sync in it); most
        # tiles skip it.
        if tlx.warp_any(m_tile > m_i):
            m_new = tl.maximum(m_i, m_tile)
            alpha = tl.math.exp2(m_i - m_new)
            acc = acc * alpha[None, :]
            l_i = l_i * alpha
            m_i = m_new
    else:
        m_new = tl.maximum(m_i, m_tile)
        alpha = tl.math.exp2(m_i - m_new)
        acc = acc * alpha[None, :]
        l_i = l_i * alpha
        m_i = m_new
    p = tl.math.exp2(s * c - (m_i - 8.807354922057604)[None, :])
    pb = tlx.require_layout(_relabel(p.to(tl.float8e4nv), TILE, BM), b_op, pin=False)
    if SUM_MFMA:
        # Row sums of the FP8 P on the matrix core (every row of ones @ P is the column sum): no VALU adds over keys,
        # and the denominator sums exactly the P the PV MFMA uses. As in FlyDSL, the sums land in a fresh
        # accumulator and one value per column is carried, not the 32-row accumulator.
        ones = tlx.require_layout(
            tl.full((32, TILE), 1.0, tl.float8e4nv), a_op, pin=False
        )
        lt = tl.dot_scaled(
            ones,
            None,
            "e4m3",
            pb,
            None,
            "e4m3",
            tlx.zeros((32, BM), tl.float32, layout=mma),
        )
        # The rows are bitwise equal (same MFMA inputs), so any row is the sum: a max over them costs ~13 VALU per tile.
        l_i = l_i + tl.reduce(lt, 0, _first)
    else:
        l_i = l_i + tl.sum(p, axis=0)
    vt = tlx.require_layout(
        tlx.local_load(tlx.local_trans(tlx.local_view(v_bufs, cb)), relaxed=True), a_op
    )
    acc = tl.dot_scaled(vt, None, "e4m3", pb, None, "e4m3", acc)
    return pg, pg_v, m_i, l_i, acc


@triton.jit
def _muse_extend_tlx_kernel(
    OUT,
    Q,
    K,
    V,
    BT,
    SEQ_LENS,
    CU_Q,
    QD,
    KD,
    VD,
    scale,
    num_seqs,
    bt_stride,
    q_stride0,
    o_stride0,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    GQA: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    TILE: tl.constexpr,
    NW: tl.constexpr,
    WINDOW: tl.constexpr,
    SUM_MFMA: tl.constexpr,
    LAZY: tl.constexpr,
):
    BM: tl.constexpr = BLOCK_Q * GQA
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4, instr_shape=[32, 32, 64], transposed=False, warps_per_cta=[1, NW]
    )
    b_op: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=32)

    kvh = tl.program_id(0)
    # Longest causal blocks first (as FlyDSL), so they do not form the tail of the grid.
    qb = tl.num_programs(1) - 1 - tl.program_id(1)
    seq = _find_seq(CU_Q, qb, num_seqs, BLOCK_Q)
    q_start = tl.load(CU_Q + seq)
    q_len = tl.load(CU_Q + seq + 1) - q_start
    local = qb - (q_start // BLOCK_Q + seq)
    if local * BLOCK_Q < q_len:
        # int32 loop bounds: the LDS buffer index must be int32 (seq_lens may be int64).
        seq_len = tl.load(SEQ_LENS + seq).to(tl.int32)
        ctx = seq_len - q_len
        c = scale * 1.4426950408889634 * tl.load(QD) * tl.load(KD)

        # Q^T [D, BM]: column r = (token local * BLOCK_Q + r // GQA, head kvh * GQA + r % GQA)
        qr = tl.arange(0, BM)
        qdim = tl.arange(0, D)
        q_tok = local * BLOCK_Q + qr // GQA
        qt = tl.load(
            Q
            + (q_start + q_tok)[None, :].to(tl.int64) * q_stride0
            + (kvh * GQA + qr % GQA)[None, :] * D
            + qdim[:, None],
            mask=(q_tok < q_len)[None, :],
            other=0.0,
        )
        qt = tlx.require_layout(qt, b_op, pin=False)

        k_bufs = tlx.local_alloc((TILE, D), K.dtype.element_ty, 2)
        v_bufs = tlx.local_alloc((TILE, D), V.dtype.element_ty, 2)
        kr = tl.arange(0, TILE)
        kd = tl.arange(0, D)
        vr = _relabelled_keys(TILE)
        bt = BT + seq * bt_stride

        q_pos = ctx + local * BLOCK_Q + tl.arange(0, BM) // GQA
        # sliding: a query can see none of the window's first tile, so the running max starts finite.
        m_i = tl.full([BM], -1.0e30 if WINDOW > 0 else float("-inf"), tl.float32)
        l_i = tl.zeros([BM], tl.float32)
        acc = tlx.zeros((D, BM), tl.float32, layout=mma)
        # Tiles below `interior` are seen in full by every query of the block.
        interior = (ctx + local * BLOCK_Q + 1) // TILE
        n_tiles = tl.cdiv(ctx + tl.minimum(local * BLOCK_Q + BLOCK_Q, q_len), TILE)
        if WINDOW > 0:
            lo = tl.maximum(ctx + local * BLOCK_Q - WINDOW + 1, 0)
            j0 = lo // TILE
            q_hi = ctx + tl.minimum(local * BLOCK_Q + BLOCK_Q, q_len) - 1
            full_lo = tl.minimum(
                tl.cdiv(tl.maximum(q_hi - WINDOW + 1, 0), TILE), interior
            )
            full_lo = tl.maximum(full_lo, j0)
        else:
            lo = 0
            j0 = 0
            full_lo = 0
        pg, pg_v = _pages(bt, j0, kr, vr, seq_len, n_tiles, lo, PAGE, TILE)
        _issue(
            K,
            V,
            j0,
            pg,
            pg_v,
            kr,
            vr,
            kd,
            seq_len,
            kvh,
            k_s0,
            k_s1,
            k_s2,
            v_s0,
            v_s1,
            v_s2,
            tlx.local_view(k_bufs, j0 % 2),
            tlx.local_view(v_bufs, j0 % 2),
            n_tiles,
            lo,
            PAGE,
            TILE,
            True,
        )
        pg, pg_v = _pages(bt, j0 + 1, kr, vr, seq_len, n_tiles, lo, PAGE, TILE)
        if WINDOW > 0:
            for j in range(j0, full_lo):
                pg, pg_v, m_i, l_i, acc = _step(
                    j,
                    pg,
                    pg_v,
                    k_bufs,
                    v_bufs,
                    qt,
                    m_i,
                    l_i,
                    acc,
                    c,
                    q_pos,
                    seq_len,
                    K,
                    V,
                    bt,
                    kr,
                    vr,
                    kd,
                    kvh,
                    k_s0,
                    k_s1,
                    k_s2,
                    v_s0,
                    v_s1,
                    v_s2,
                    n_tiles,
                    lo,
                    PAGE,
                    TILE,
                    BM,
                    NW,
                    True,
                    True,
                    WINDOW,
                    SUM_MFMA,
                    LAZY,
                )
        for j in range(full_lo, interior - 1):
            pg, pg_v, m_i, l_i, acc = _step(
                j,
                pg,
                pg_v,
                k_bufs,
                v_bufs,
                qt,
                m_i,
                l_i,
                acc,
                c,
                q_pos,
                seq_len,
                K,
                V,
                bt,
                kr,
                vr,
                kd,
                kvh,
                k_s0,
                k_s1,
                k_s2,
                v_s0,
                v_s1,
                v_s2,
                n_tiles,
                lo,
                PAGE,
                TILE,
                BM,
                NW,
                False,
                False,
                WINDOW,
                SUM_MFMA,
                LAZY,
            )
        for j in range(tl.maximum(interior - 1, full_lo), interior):
            pg, pg_v, m_i, l_i, acc = _step(
                j,
                pg,
                pg_v,
                k_bufs,
                v_bufs,
                qt,
                m_i,
                l_i,
                acc,
                c,
                q_pos,
                seq_len,
                K,
                V,
                bt,
                kr,
                vr,
                kd,
                kvh,
                k_s0,
                k_s1,
                k_s2,
                v_s0,
                v_s1,
                v_s2,
                n_tiles,
                lo,
                PAGE,
                TILE,
                BM,
                NW,
                False,
                True,
                WINDOW,
                SUM_MFMA,
                LAZY,
            )
        for j in range(interior, n_tiles):
            pg, pg_v, m_i, l_i, acc = _step(
                j,
                pg,
                pg_v,
                k_bufs,
                v_bufs,
                qt,
                m_i,
                l_i,
                acc,
                c,
                q_pos,
                seq_len,
                K,
                V,
                bt,
                kr,
                vr,
                kd,
                kvh,
                k_s0,
                k_s1,
                k_s2,
                v_s0,
                v_s1,
                v_s2,
                n_tiles,
                lo,
                PAGE,
                TILE,
                BM,
                NW,
                True,
                True,
                WINDOW,
                SUM_MFMA,
                LAZY,
            )
        tlx.async_load_wait_group(0)
        o = acc * (tl.load(VD) / l_i)[None, :]
        od = tl.arange(0, D)
        orr = tl.arange(0, BM)
        o_tok = local * BLOCK_Q + orr // GQA
        tl.store(
            OUT
            + (q_start + o_tok)[None, :].to(tl.int64) * o_stride0
            + (kvh * GQA + orr % GQA)[None, :] * D
            + od[:, None],
            tlx.release_layout(o.to(OUT.dtype.element_ty)),
            mask=(o_tok < q_len)[None, :],
        )


# A wave-local warp_any (fbtriton TLX, or a uTLX with tlx.wave_vote; both also define warp_all) makes the lazy rescale
# a branch each wave takes or skips on its own, and frees enough registers for 3 waves / SIMD. Older uTLX builds vote
# across the whole program (an LDS reduction and a barrier per tile); the lazy rescale still beats the eager one there
# (MI355X: 3-5% at 80K-160K prefixes), but only at 2 waves.
WAVE_LOCAL_VOTE = getattr(tlx, "warp_all", None) is not None
# MFMA operands and accumulators in VGPRs: with the AGPR file in play the allocator caps VGPRs at 128 and shuttles
# values through AGPRs (~100 v_accvgpr moves per tile).
NO_AGPRS = (("amdgpu-agpr-alloc", "0,0"),)


def muse_extend_tlx_applies(q: torch.Tensor, k_cache: torch.Tensor) -> bool:
    """FP8 Q [tokens, 8 * KV heads, 64] over an FP8 KV cache [pages, 16 | 32 | 64 | 128, KV heads, 64]."""
    return (
        q.dim() == 3
        and k_cache.dim() == 4
        and q.shape[2] == k_cache.shape[3] == 64
        and k_cache.shape[1] in (16, 32, 64, 128)
        and q.shape[1] == 8 * k_cache.shape[2]
        and q.dtype == k_cache.dtype == torch.float8_e4m3fn
    )


def muse_extend_attention_tlx(
    q,
    k_cache,
    v_cache,
    out,
    cu_seqlens_q,
    seq_lens,
    block_table,
    q_descale,
    k_descale,
    v_descale,
    scale,
    window=0,
    tile=TILE,
    waves_per_eu=None,
    num_warps=NUM_WARPS,
    sum_mfma=True,
    lazy=None,
):
    """Causal extend: ``out [tokens, heads, 64]`` (BF16) from FP8 ``q`` and the paged FP8 cache; ``seq_lens`` are the
    KV lengths including the new tokens, ``cu_seqlens_q`` the query offsets, the descales per-tensor ``[1]`` FP32."""
    n = q.shape[0]
    hk = k_cache.shape[2]
    bs = seq_lens.numel()
    if lazy is None:
        lazy = True
    if waves_per_eu is None:
        waves_per_eu = 3 if lazy and WAVE_LOCAL_VOTE else 2
    _muse_extend_tlx_kernel[(hk, n // BLOCK_Q + bs)](
        out,
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        cu_seqlens_q,
        q_descale,
        k_descale,
        v_descale,
        scale,
        bs,
        block_table.stride(0),
        q.stride(0),
        out.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        GQA=q.shape[1] // hk,
        D=q.shape[2],
        PAGE=k_cache.shape[1],
        BLOCK_Q=BLOCK_Q,
        TILE=tile,
        NW=num_warps,
        WINDOW=window,
        SUM_MFMA=sum_mfma,
        LAZY=lazy,
        num_warps=num_warps,
        waves_per_eu=waves_per_eu,
        llvm_fn_attrs=NO_AGPRS,
    )
    return out
