"""Inkling2 prefill on the UA-Gluon fork: the window KV staging and the launchers of
inkling2_ua_gluon_hip's kernel for local (sliding-window) and global layers. The kernel
computes the bias itself from r and the transposed projection (FOLD); a precomputed sheared bias
(sglang.test.kernels.inkling2_ua_reference.rel_bias_sheared) is the reference path tests use.

Tested at Inkling2-Small's TP8 geometry only: one KV head and 6 query heads per rank, head dim
128, d_rel 16, bf16 q and KV, a local window of at most 1023 keys, global pages of PAGE_GLOBAL
tokens. triton_backend_hip.ua_supports gates the callers to it.

Sheared bias: row (t, h) holds the bias of key key0(t) + c at column c, with
key0(t) = floor8(pos(t)) - (E_PAD - 8), pos the token's absolute position. Distance d = pos - key
sits at column pos % 8 + E_PAD - 8 - d, so a row is the 1024 projected logits, reversed and shifted;
key0 being a multiple of 8 keeps each row's key run 16-byte aligned for the kernel's async copy.
Columns outside a row's written run are never initialised: the kernel reads them only for keys
its window or causal mask drops.

KV staging: per request, the window rail's prefix slots and the extend's K/V are copied into one
buffer as a 64-token-page sequence, behind 0-7 zero rows that start the request at an absolute
position that is a multiple of 8 (the kernel derives key0 from local positions). The zero rows sit
before the rail, so beyond every query's window. Rows past a request's end up to its page end are
zero: masked keys still meet V in the PV dot.
"""

import torch
import triton
import triton.language as tl

# the sheared reference layout's row width: E_PAD - 8 = 1032 >= window 1023, a column per key
E_PAD = 1040
_PAGE = (
    64  # the kernel's TILE_SIZE == BLOCK_SIZE fast path: one staging page per key tile
)
PAGE_GLOBAL = 128  # SGLang's KV page size for Inkling2 (--page-size 128); global layers read pages
# AITER 581579ab5's attn_2d gluon config for Inkling2-Small TP8 (6 q heads, 1 KV head, hd 128,
# bf16) at every prefill shape we measured, 17 to 16384 tokens.
_BLOCK_M = 128
_NUM_WARPS = 4
_MFMA_DIM = 32
_NUM_BUFFERS = 2
# local layers: 8 waves of 16 rows (MFMA 16x16) put two waves on each SIMD (241 VGPRs); every
# tile is a near tile there, whose bias work the second wave hides. Global layers keep 4 waves:
# their far tiles are LDS-bound, and 8 waves read each K/V tile from LDS twice as often.
_NUM_WARPS_LOCAL = 8
_MFMA_DIM_LOCAL = 16
# Inkling2 head groups: a program takes this many of the KV head's 6 query heads over
# _BLOCK_M // this tokens (2 -> 64 tokens: 128 of 128 rows hold a query, and a local block's
# 1087-key band is exactly 17 tiles); grid axis 0 runs the head groups
_HPB_LOCAL = 2
_HPB_GLOBAL = 2


@triton.jit
def _request_extent(QoIndptr, KvIndptr, SeqLens, i, WINDOW, PAGE: tl.constexpr):
    """(extend start, extend len, rail start, rail len, pad, staged len, staged pages) of request i.
    Only the rail's last WINDOW keys are staged: an older one no query attends to, and the window
    sub-pool may have released it (its id then reads back as the -1 tombstone)."""
    q0 = tl.load(QoIndptr + i)
    qn = tl.load(QoIndptr + i + 1) - q0
    p0 = tl.load(KvIndptr + i)
    pn_rail = tl.load(KvIndptr + i + 1) - p0
    pn = tl.minimum(pn_rail, WINDOW)
    p0 += pn_rail - pn
    pad = (tl.load(SeqLens + i) - qn - pn) % 8
    n = pad + pn + qn
    return q0, qn, p0, pn, pad, n, (n + PAGE - 1) // PAGE


@triton.jit
def _stage_window_kv_kernel(
    K,
    V,
    KPool,
    VPool,
    KS,
    VS,
    BlockTable,
    StagedLens,
    QoIndptr,
    KvIndptr,
    KvIndices,
    SeqLens,
    stride_k,
    stride_v,
    stride_kp,
    stride_vp,
    bs,
    max_pages,
    WINDOW,
    Y,
    O,
    Lse,
    T_rows,
    stride_y,
    stride_o0,
    stride_o1,
    stride_lse,
    BS_P2: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    H: tl.constexpr,
    WRITE_O: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    # one program per staging page g; the requests' page counts, prefix-summed in one vector,
    # say which request owns it (a slot-padded graph batch costs one cheap program per page)
    g = tl.program_id(0)
    # Inkling2: _zero_padded_rows_kernel's job, here instead of a launch of its own: rows of the
    # output past the batch's last query (the attention kernel never stores them) are zeroed
    last_q = tl.load(QoIndptr + bs)
    if (g * PAGE < T_rows) & ((g + 1) * PAGE > last_q):
        zc = tl.arange(0, BLOCK_COLS)
        for zi in range(0, PAGE, 8):
            zr = g * PAGE + zi + tl.arange(0, 8)
            zpad = (zr >= last_q) & (zr < T_rows)
            zr64 = zr.to(tl.int64)[:, None]
            z_in_row = zpad[:, None] & (zc < H * D)[None, :]
            tl.store(
                Y + zr64 * stride_y + zc[None, :],
                tl.zeros([8, BLOCK_COLS], Y.dtype.element_ty),
                mask=z_in_row,
            )
            if WRITE_O:
                tl.store(
                    O
                    + zr64 * stride_o0
                    + (zc // D)[None, :] * stride_o1
                    + (zc % D)[None, :],
                    tl.zeros([8, BLOCK_COLS], O.dtype.element_ty),
                    mask=z_in_row,
                )
                tl.store(
                    Lse + zr64 * stride_lse + zc[None, :],
                    tl.zeros([8, BLOCK_COLS], Lse.dtype.element_ty),
                    mask=zpad[:, None] & (zc < H)[None, :],
                )
    r = tl.arange(0, BS_P2)
    valid = r < bs
    qn_r = tl.load(QoIndptr + r + 1, valid, other=0) - tl.load(
        QoIndptr + r, valid, other=0
    )
    pn_r = tl.minimum(
        tl.load(KvIndptr + r + 1, valid, other=0)
        - tl.load(KvIndptr + r, valid, other=0),
        WINDOW,
    )
    n_r = (tl.load(SeqLens + r, valid, other=0) - qn_r - pn_r) % 8 + pn_r + qn_r
    pages_r = tl.where(valid, (n_r + PAGE - 1) // PAGE, 0)
    end_r = tl.cumsum(pages_r, axis=0)
    total_pages = tl.sum(pages_r, axis=0)
    if g < bs:
        tl.store(StagedLens + g, tl.sum(tl.where(r == g, n_r, 0), axis=0).to(tl.int32))
    if g == total_pages:
        # Inkling2: the attention kernel's key tiles start at a request's first window key, not
        # a page edge, so the last request's last tile reads up to a page past its staged rows
        zdst = (g.to(tl.int64) * PAGE + tl.arange(0, PAGE))[:, None] * D + tl.arange(
            0, D
        )[None, :]
        tl.store(KS + zdst, tl.zeros([PAGE, D], KS.dtype.element_ty))
        tl.store(VS + zdst, tl.zeros([PAGE, D], VS.dtype.element_ty))
    if g < total_pages:
        i = tl.sum(
            (end_r <= g).to(tl.int32), axis=0
        )  # first request whose pages end past g
        q0, qn, p0, pn, pad, n, pages = _request_extent(
            QoIndptr, KvIndptr, SeqLens, i, WINDOW, PAGE
        )
        base = tl.sum(tl.where(r < i, pages_r, 0), axis=0)
        blk = g - base
        tl.store(BlockTable + i * max_pages + blk, g.to(tl.int32))
        if blk == pages - 1:
            # the attention kernel prefetches block ids up to two tiles past its last one
            tl.store(BlockTable + i * max_pages + blk + 1, (g + 1).to(tl.int32))
            tl.store(BlockTable + i * max_pages + blk + 2, (g + 2).to(tl.int32))
        rows = blk * PAGE + tl.arange(0, PAGE)
        d = tl.arange(0, D)
        in_pre = (rows >= pad) & (rows < pad + pn)
        in_ext = (rows >= pad + pn) & (rows < n)
        slot = tl.load(KvIndices + p0 + rows - pad, mask=in_pre, other=0).to(tl.int64)
        tok = (q0 + rows - pad - pn).to(tl.int64)
        dst = (g.to(tl.int64) * PAGE + tl.arange(0, PAGE))[:, None] * D + d[None, :]
        kp = tl.load(
            KPool + slot[:, None] * stride_kp + d[None, :],
            mask=in_pre[:, None],
            other=0.0,
        )
        ke = tl.load(
            K + tok[:, None] * stride_k + d[None, :], mask=in_ext[:, None], other=0.0
        )
        tl.store(KS + dst, tl.where(in_pre[:, None], kp, ke))
        vp = tl.load(
            VPool + slot[:, None] * stride_vp + d[None, :],
            mask=in_pre[:, None],
            other=0.0,
        )
        ve = tl.load(
            V + tok[:, None] * stride_v + d[None, :], mask=in_ext[:, None], other=0.0
        )
        tl.store(VS + dst, tl.where(in_pre[:, None], vp, ve))


def _stage_window_kv(
    k, v, k_pool, v_pool, qo_indptr, kv_indptr, kv_indices, seq_lens, window, y, o, lse
):
    """Pages (R / 64, 64, 1, D) of K and V, the block table, and each request's staged length,
    in one launch; device-only, so it captures in a prefill graph (sizes from shapes).
    Block-table entries past a request's pages + 2 are never written: the attention kernel
    reads at most two past its last tile. The same launch zeroes the rows of y (and of o, lse)
    past the batch's last query."""
    T, HKV, D = k.shape
    assert HKV == 1, "one KV head per rank (staging rows are one head wide)"
    bs = qo_indptr.shape[0] - 1
    write_o = o is not None
    T_y, HD = y.shape
    H = HD // D
    assert y.is_contiguous() and T_y <= T
    # at most window rail keys staged per request; +2 pages: the kernel prefetches one key tile past the last
    max_pages = triton.cdiv(T + 7 + window + 1, _PAGE) + 2
    rows = triton.cdiv(T + bs * (7 + window + 1 + _PAGE) + 2 * _PAGE, _PAGE) * _PAGE
    ks = k.new_empty((rows, 1, D))
    vs = v.new_empty((rows, 1, D))
    block_table = torch.empty((bs, max_pages), dtype=torch.int32, device=k.device)
    staged_lens = torch.empty(bs, dtype=torch.int32, device=k.device)
    # rows // _PAGE - 1 programs: one past the last page any request can stage (the zero page)
    _stage_window_kv_kernel[(max(rows // _PAGE - 1, bs),)](
        k,
        v,
        k_pool,
        v_pool,
        ks,
        vs,
        block_table,
        staged_lens,
        qo_indptr,
        kv_indptr,
        kv_indices,
        seq_lens,
        k.stride(0),
        v.stride(0),
        k_pool.stride(0),
        v_pool.stride(0),
        bs,
        max_pages,
        window,
        y,
        o if write_o else y,
        lse if write_o else y,
        T_y,
        y.stride(0),
        o.stride(0) if write_o else 0,
        o.stride(1) if write_o else 0,
        lse.stride(0) if write_o else 0,
        BS_P2=triton.next_power_of_2(max(bs, 2)),
        D=D,
        PAGE=_PAGE,
        H=H,
        WRITE_O=write_o,
        BLOCK_COLS=triton.next_power_of_2(H * D),
        num_warps=4,
    )
    return (
        ks.view(rows // _PAGE, _PAGE, 1, D),
        vs.view(rows // _PAGE, _PAGE, 1, D),
        block_table,
        staged_lens,
    )


def _launch(
    *,
    q,
    kc,
    vc,
    block_table,
    seq_lens_k,
    qo_indptr,
    window,
    rel_bias,
    r,
    proj_t,
    gate,
    sinks,
    scale,
    o,
    lse,
    y=None,
    contig=False,
    zeroed=False,
    rail=None,
):
    """One launch of the UA kernel over paged K/V (pages, page, 1, D) and a block table;
    window < 0 is causal over every key. Returns the gated output (T, H * D), written into
    y when given (the caller's buffer, so it needs no copy afterwards)."""
    # imported here: it needs aiter and Triton's Gluon, which the constants above do not
    from sglang.kernels.ops.attention.inkling2_ua_gluon_hip import (
        _unified_attention_gluon_kernel,
    )

    T, H, D = q.shape
    HKV = kc.shape[2]
    bs = qo_indptr.shape[0] - 1
    fold = r is not None
    if fold:
        # the kernel reads r (T, H, d_rel) with unit stride over d_rel, proj_t row-major (E, d_rel)
        assert r.shape[:2] == (T, H) and r.stride(-1) == 1
        assert proj_t.is_contiguous() and proj_t.shape[1] == r.shape[2]
    if y is None:
        y = q.new_empty((T, H * D))
    assert y.shape == (T, H * D) and y.dtype == q.dtype and y.is_contiguous()
    write_o = o is not None
    max_int32 = 2**31 - 1
    local = window >= 0
    qpk = H // HKV
    hpp = _HPB_LOCAL if local else _HPB_GLOBAL
    if qpk % hpp:
        hpp = qpk
    block_q = _BLOCK_M // hpp
    num_warps = _NUM_WARPS_LOCAL if local else _NUM_WARPS
    mfma_dim = _MFMA_DIM_LOCAL if local else _MFMA_DIM
    # Axis 1: T // block_q + bs rows, AITER's bound on a batch's query blocks, which holds them for
    # any request lengths and empty request slots, and covers every row of y.
    # Axis 0: KV head x head group (the groups of one token block are issued together)
    n_ax0 = HKV * (qpk // hpp)
    n_ranks = T // block_q + 1
    grid = (n_ax0, T // block_q + bs)
    # Inkling2 persistent launch for a global layer whose requests (if of equal length) split
    # into about 3 blocks per compute unit: one program per unit, each with three blocks of
    # balanced total cost, instead of the dispatcher's heavy-first order, whose last round
    # leaves units idle (and whose units waited on it between blocks)
    persist = False
    n_cu = _num_cus(q.device) // 2 * 2
    # Under graph capture bs counts request slots, which a replay can leave empty: rank-major
    # positions over empty slots would leave most programs without work.
    capture_slots = bs > 1 and torch.cuda.is_current_stream_capturing()
    if not local and n_cu >= 2 and T % bs == 0 and not capture_slots:
        p_guess = n_ax0 * bs * triton.cdiv(T // bs, block_q)
        if 3 * n_cu <= p_guess <= 3 * n_cu + n_cu // 4:
            persist = True
            grid = (1, n_cu)
    # Inkling2 split launch for one request whose blocks are fewer than the units (a long
    # cached prefix): each block's tail on a unit of its own, the far heads on the rest
    split = False
    split_ntail = 0
    ws = None
    if not local and fold and not write_o and bs == 1 and n_cu >= 2 and not persist:
        p_guess = n_ax0 * triton.cdiv(T, block_q)
        if n_cu // 2 <= p_guess <= n_cu - 16:
            split = True
            split_ntail = p_guess
            grid = (1, n_cu)
            ws = torch.empty(
                p_guess * 2 * (_BLOCK_M * D + 2 * _BLOCK_M),
                dtype=torch.float32,
                device=q.device,
            )
    _unified_attention_gluon_kernel[grid](
        query_ptr=q,
        key_cache_ptr=kc,
        value_cache_ptr=vc,
        sink_ptr=None,
        output_ptr=o if write_o else q,
        block_tables_ptr=block_table,
        seq_lens_ptr=seq_lens_k,
        query_start_len_ptr=qo_indptr,
        query_stride_0=q.stride(0),
        query_stride_1=q.stride(1),
        output_stride_0=o.stride(0) if write_o else q.stride(0),
        output_stride_1=o.stride(1) if write_o else q.stride(1),
        k_descale_ptr=None,
        v_descale_ptr=None,
        q_descale_ptr=None,
        out_scale_ptr=None,
        USE_SINKS=False,
        SLIDING_WINDOW=window + 1 if window >= 0 else 0,
        num_blocks=kc.shape[0],
        # RAIL: k / v as one page of T rows; the page stride is never used (0, so no
        # specialization per T)
        stride_k_cache_0=0 if rail is not None else kc.stride(0),
        stride_k_cache_1=kc.stride(1),
        stride_k_cache_2=kc.stride(2),
        stride_k_cache_3=kc.stride(3),
        stride_v_cache_0=0 if rail is not None else vc.stride(0),
        stride_v_cache_1=vc.stride(1),
        stride_v_cache_2=vc.stride(2),
        stride_v_cache_3=vc.stride(3),
        block_table_stride=block_table.stride(0),
        num_seqs=bs,
        SCALE=scale,
        SOFTCAP=0.0,
        USE_SOFTCAP=False,
        NUM_QUERY_HEADS=H,
        NUM_KV_HEADS=HKV,
        BLOCK_SIZE=_PAGE if rail is not None else kc.shape[1],
        TILE_SIZE=_PAGE,
        HEAD_SIZE=D,
        BLOCK_Q=block_q,
        BLOCK_M=_BLOCK_M,
        MFMA_DIM=mfma_dim,
        ARCH_NAME="gfx950",
        waves_per_eu=2 if local else 0,
        # (RAIL: the local launcher checked k, v and both pools)
        USE_LOAD_BUFFER_OP=rail is not None
        or max(kc.numel(), vc.numel()) * kc.element_size() <= max_int32,
        USE_STORE_BUFFER_OP=max(
            (o if write_o else q).numel() * 4, y.numel() * y.element_size()
        )
        <= max_int32,
        num_warps=num_warps,
        ALL_DECODE=False,
        CAUSAL=True,
        REMOVE_INDIRECT_ACCESS=False,
        NUM_BUFFERS=_NUM_BUFFERS,
        SHUFFLED_KV_CACHE=False,
        KV_SHUFFLE_WIDTH=8,
        NUM_SPLITS=1,
        rel_bias_ptr=rel_bias,
        stride_rb_t=0 if fold else rel_bias.stride(0),
        stride_rb_h=0 if fold else rel_bias.stride(1),
        E_PAD=E_PAD,
        gate_ptr=gate,
        stride_gate=gate.stride(0),
        tsink_ptr=sinks,
        stride_tsink=sinks.stride(0),
        y_ptr=y,
        stride_y=y.stride(0),
        lse_ptr=lse if write_o else y,
        stride_lse=lse.stride(0) if write_o else 0,
        WRITE_O=write_o,
        FOLD=fold,
        r_ptr=r,
        stride_r_t=r.stride(0) if fold else 0,
        stride_r_h=r.stride(1) if fold else 0,
        wt_ptr=proj_t if fold else None,
        D_REL=r.shape[2] if fold else 16,
        REL_E=proj_t.shape[0] if fold else 1024,
        enable_fp_fusion=True,
        # Rows past the batch's last query (a prefill graph's bucket padding) are zeroed by the
        # attention programs themselves (no second launch). Device-side, graph-safe.
        num_tokens=T,
        ZERO_ROWS=triton.next_power_of_2(block_q),
        ZERO_COLS=triton.next_power_of_2(H * D),
        CONTIG_KV=contig and fold and window >= 0,
        # (zeroed: the local launcher's staging launch already zeroed the padded rows)
        ZERO_PAD=not zeroed,
        RAIL_KV=rail is not None,
        kpool_ptr=rail[0] if rail is not None else None,
        vpool_ptr=rail[1] if rail is not None else None,
        kv_indptr_ptr=rail[2] if rail is not None else None,
        kv_indices_ptr=rail[3] if rail is not None else None,
        HEADS_PER_PROG=hpp,
        PERSIST=persist,
        n_ranks=n_ranks,
        SPLIT=split,
        split_ntail=split_ntail,
        ws_ptr=ws,
    )
    if split:
        _split_merge_kernel[(split_ntail,)](
            ws,
            y,
            gate,
            sinks,
            qo_indptr,
            y.stride(0),
            gate.stride(0),
            sinks.stride(0),
            N_AX0=n_ax0,
            HPP=hpp,
            BQ=block_q,
            BM=_BLOCK_M,
            D=D,
            num_warps=8,
        )
    return y


_CU_COUNT = {}


def _num_cus(device):
    """The device's compute units (cached; host only, no sync)."""
    idx = device.index if device.index is not None else 0
    if idx not in _CU_COUNT:
        try:
            _CU_COUNT[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
        except Exception:  # no device to ask (an offline compile): gfx950's 256
            _CU_COUNT[idx] = 256
    return _CU_COUNT[idx]


@triton.jit
def _split_merge_kernel(
    WS,
    Y,
    Gate,
    Sink,
    QoIndptr,
    stride_y,
    stride_gate,
    stride_tsink,
    N_AX0: tl.constexpr,
    HPP: tl.constexpr,
    BQ: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
):
    """Inkling2 split launch: block position i (rank-major, one request) merges its tail and
    head partials (fixed order, so deterministic) and applies the attention kernel's epilogue:
    y = o * sigmoid(gate) * sigmoid(lse - sink)."""
    i = tl.program_id(0)
    hgrp = i % N_AX0
    rank = i // N_AX0
    q0 = tl.load(QoIndptr)
    qn = tl.load(QoIndptr + 1) - q0
    nb = (qn + BQ - 1) // BQ
    b = nb - 1 - rank
    if b >= 0:
        m = tl.arange(0, BM)
        d = tl.arange(0, D)
        SLOT: tl.constexpr = BM * D + 2 * BM
        base_t = WS + (i * 2).to(tl.int64) * SLOT
        base_h = base_t + SLOT
        acc_t = tl.load(base_t + m[:, None] * D + d[None, :])
        acc_h = tl.load(base_h + m[:, None] * D + d[None, :])
        m_t = tl.load(base_t + BM * D + m)
        m_h = tl.load(base_h + BM * D + m)
        l_t = tl.load(base_t + BM * D + BM + m)
        l_h = tl.load(base_h + BM * D + BM + m)
        mx = tl.maximum(m_t, m_h)
        mx_s = tl.where(mx > float("-inf"), mx, 0.0)
        a_t = tl.exp2(m_t - mx_s)
        a_h = tl.exp2(m_h - mx_s)
        lsum = l_t * a_t + l_h * a_h
        acc = acc_t * a_t[:, None] + acc_h * a_h[:, None]
        tok = b * BQ + m // HPP
        head = hgrp * HPP + m % HPP
        ok = tok < qn
        has = lsum > 0.0
        l_safe = tl.where(has, lsum, 1.0)
        lse = tl.where(has, (mx + tl.log2(l_safe)) * 0.6931471805599453, float("-inf"))
        row = (q0 + tok).to(tl.int64)
        sink = tl.load(Sink + row * stride_tsink + head, mask=ok, other=0.0).to(
            tl.float32
        )
        row_f = (1.0 / l_safe) / (tl.exp2(-(lse - sink) * 1.4426950408889634) + 1.0)
        cols = head[:, None] * D + d[None, :]
        gate = tl.load(
            Gate + row[:, None] * stride_gate + cols, mask=ok[:, None], other=0.0
        ).to(tl.float32)
        sig = 1.0 / (tl.exp2(gate * -1.4426950408889634) + 1.0)
        y = acc * row_f[:, None] * sig
        tl.store(
            Y + row[:, None] * stride_y + cols,
            y.to(Y.dtype.element_ty),
            mask=ok[:, None],
        )


# rows of the output that one program of _zero_padded_rows_kernel covers
_PAD_ROWS = 64


@triton.jit
def _zero_padded_rows_kernel(
    Y,
    O,
    Lse,
    QoIndptr,
    bs,
    rows,
    stride_y,
    stride_o0,
    stride_o1,
    stride_lse,
    H: tl.constexpr,
    D: tl.constexpr,
    WRITE_O: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    """Zero the rows of y (T, H * D), and of o (T, H, D) and lse (T, H) with WRITE_O, from the
    batch's last query, QoIndptr[bs], to T; it writes no other row."""
    r = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    pad = (r >= tl.load(QoIndptr + bs)) & (r < rows)
    c = tl.arange(0, BLOCK_COLS)
    r64 = r.to(tl.int64)[:, None]
    in_row = pad[:, None] & (c < H * D)[None, :]
    tl.store(
        Y + r64 * stride_y + c[None, :],
        tl.zeros([BLOCK_ROWS, BLOCK_COLS], Y.dtype.element_ty),
        mask=in_row,
    )
    if WRITE_O:
        tl.store(
            O + r64 * stride_o0 + (c // D)[None, :] * stride_o1 + (c % D)[None, :],
            tl.zeros([BLOCK_ROWS, BLOCK_COLS], O.dtype.element_ty),
            mask=in_row,
        )
        tl.store(
            Lse + r64 * stride_lse + c[None, :],
            tl.zeros([BLOCK_ROWS, BLOCK_COLS], Lse.dtype.element_ty),
            mask=pad[:, None] & (c < H)[None, :],
        )


def ua_local_extend(
    *,
    q,
    k,
    v,
    k_pool,
    v_pool,
    qo_indptr,
    kv_indptr,
    kv_indices,
    seq_lens,
    rel_bias=None,
    r=None,
    proj_t=None,
    gate,
    sinks,
    scale,
    window,
    o=None,
    lse=None,
    y=None,
):
    """Local (sliding-window) relative-bias prefill with the gate and sink applied:
    o * sigmoid(gate) * sigmoid(lse - sink), (T, H * D) in q's dtype. q (T, H, D); k, v the
    extend's (T, 1, D); k_pool, v_pool the layer's KV buffers that kv_indices (the window rail
    of each request's prefix) index; seq_lens absolute; rel_bias from rel_bias_sheared; gate
    (T, H * D); sinks (T, H) per token. With o and lse, also the FP32 output and natural-log LSE.
    With r and proj_t (the (d_rel, E) projection transposed, contiguous) instead of rel_bias,
    the kernel computes the bias itself (no producer); pass exactly one bias source. y: the
    output buffer to write (T, H * D), else a new one."""
    T, H, D = q.shape
    if r is not None:
        assert rel_bias is None, "pass exactly one bias source"
    else:
        assert rel_bias.shape[1:] == (H, E_PAD) and rel_bias.stride(-1) == 1
        # the bias copy is a buffer op with 32-bit offsets; +2 rows of margin, as the copy is
        # unmasked and reads past the last row's end
        assert (rel_bias.shape[0] + 2) * rel_bias.stride(
            0
        ) * rel_bias.element_size() < 2**31
    if y is None:
        y = q.new_empty((T, H * D))
    assert y.shape == (T, H * D) and y.dtype == q.dtype and y.is_contiguous()
    # Inkling2: no staging launch when the kernel can read the rail and the new keys in place:
    # one KV head, rows of k and of the pool with one stride (and so for v), unit stride over
    # the head dim, every buffer within the 32-bit offsets of a buffer load, and a window
    # wider than a key tile plus a block's queries (the kernel's causal-edge tiles skip it)
    max_bytes = (
        max(k.numel(), v.numel(), k_pool.numel(), v_pool.numel()) * k.element_size()
    )
    if (
        r is not None
        and k.dim() == 3 and k_pool.dim() == 3
        and k.shape[1] == 1 and k_pool.shape[1] == 1 and v_pool.shape[1] == 1
        and k.stride(2) == 1 and v.stride(2) == 1
        and k_pool.stride(2) == 1 and v_pool.stride(2) == 1
        and k.stride(0) == k_pool.stride(0) and v.stride(0) == v_pool.stride(0)
        and k.stride(0) % 8 == 0 and v.stride(0) % 8 == 0
        and k.dtype == k_pool.dtype and v.dtype == v_pool.dtype
        and max_bytes < 2**31 - 2**20
        and window + 1 > _PAGE + _BLOCK_M  # (a block's queries: at most _BLOCK_M tokens)
    ):  # fmt: skip
        # k and v as one "page" (1, T, 1, D) whose rows the kernel indexes itself
        kc = k.unsqueeze(0)
        vc = v.unsqueeze(0)
        return _launch(q=q, kc=kc, vc=vc, block_table=qo_indptr.view(1, -1),
                       seq_lens_k=seq_lens, qo_indptr=qo_indptr, window=window,
                       rel_bias=None, r=r, proj_t=proj_t, gate=gate, sinks=sinks,
                       scale=scale, o=o, lse=lse, y=y,
                       rail=(k_pool, v_pool, kv_indptr, kv_indices))  # fmt: skip
    ks, vs, block_table, staged_lens = _stage_window_kv(
        k,
        v,
        k_pool,
        v_pool,
        qo_indptr,
        kv_indptr,
        kv_indices,
        seq_lens,
        window,
        y,
        o,
        lse,
    )
    return _launch(q=q, kc=ks, vc=vs, block_table=block_table, seq_lens_k=staged_lens,
                   qo_indptr=qo_indptr, window=window, rel_bias=rel_bias, r=r, proj_t=proj_t,
                   gate=gate, sinks=sinks, scale=scale, o=o, lse=lse, y=y,
                   contig=True, zeroed=True)  # fmt: skip


def ua_global_extend(
    *,
    q,
    k_pool,
    v_pool,
    block_table,
    qo_indptr,
    seq_lens,
    r,
    proj_t,
    gate,
    sinks,
    scale,
    o=None,
    lse=None,
    y=None,
):
    """Full-attention (global) relative-bias prefill with the gate and sink applied, on the UA
    kernel: causal over every key, the bias (computed in the kernel from r and proj) only on
    key tiles within its extent (proj_t as in ua_local_extend). k_pool, v_pool the layer's paged KV buffers (slots, 1, D) with
    the extend's K/V already stored; block_table (requests, pages) of page ids over the
    request's whole sequence, pages of PAGE_GLOBAL tokens; seq_lens absolute. Returns
    (T, H * D) in q's dtype; o, lse and y as ua_local_extend."""
    page = PAGE_GLOBAL
    n_pages = k_pool.shape[0] // page
    kc = k_pool[: n_pages * page].view(n_pages, page, k_pool.shape[1], k_pool.shape[2])
    vc = v_pool[: n_pages * page].view(n_pages, page, v_pool.shape[1], v_pool.shape[2])
    return _launch(q=q, kc=kc, vc=vc, block_table=block_table, seq_lens_k=seq_lens,
                   qo_indptr=qo_indptr, window=-1, rel_bias=None, r=r, proj_t=proj_t,
                   gate=gate, sinks=sinks, scale=scale, o=o, lse=lse, y=y)  # fmt: skip
