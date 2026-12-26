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
    BS_P2: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
):
    # one program per staging page g; the requests' page counts, prefix-summed in one vector,
    # say which request owns it (a slot-padded graph batch costs one cheap program per page)
    g = tl.program_id(0)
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
    if g < bs:
        tl.store(StagedLens + g, tl.sum(tl.where(r == g, n_r, 0), axis=0).to(tl.int32))
    if g < tl.sum(pages_r, axis=0):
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
    k, v, k_pool, v_pool, qo_indptr, kv_indptr, kv_indices, seq_lens, window
):
    """Pages (R / 64, 64, 1, D) of K and V, the block table, and each request's staged length,
    in one launch; device-only, so it captures in a prefill graph (sizes from shapes).
    Block-table entries past a request's pages + 2 are never written: the attention kernel
    reads at most two past its last tile."""
    T, HKV, D = k.shape
    assert HKV == 1, "one KV head per rank (staging rows are one head wide)"
    bs = qo_indptr.shape[0] - 1
    # at most window rail keys staged per request; +2 pages: the kernel prefetches one key tile past the last
    max_pages = triton.cdiv(T + 7 + window + 1, _PAGE) + 2
    rows = triton.cdiv(T + bs * (7 + window + 1 + _PAGE) + 2 * _PAGE, _PAGE) * _PAGE
    ks = k.new_empty((rows, 1, D))
    vs = v.new_empty((rows, 1, D))
    block_table = torch.empty((bs, max_pages), dtype=torch.int32, device=k.device)
    staged_lens = torch.empty(bs, dtype=torch.int32, device=k.device)
    _stage_window_kv_kernel[(max(rows // _PAGE - 2, bs),)](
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
        BS_P2=triton.next_power_of_2(max(bs, 2)),
        D=D,
        PAGE=_PAGE,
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
    block_q = _BLOCK_M // (H // HKV)
    max_int32 = 2**31 - 1
    _unified_attention_gluon_kernel[(HKV, T // block_q + bs)](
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
        stride_k_cache_0=kc.stride(0),
        stride_k_cache_1=kc.stride(1),
        stride_k_cache_2=kc.stride(2),
        stride_k_cache_3=kc.stride(3),
        stride_v_cache_0=vc.stride(0),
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
        BLOCK_SIZE=kc.shape[1],
        TILE_SIZE=_PAGE,
        HEAD_SIZE=D,
        BLOCK_Q=block_q,
        BLOCK_M=_BLOCK_M,
        MFMA_DIM=_MFMA_DIM,
        ARCH_NAME="gfx950",
        waves_per_eu=0,
        USE_LOAD_BUFFER_OP=max(kc.numel(), vc.numel()) * kc.element_size() <= max_int32,
        USE_STORE_BUFFER_OP=max(
            (o if write_o else q).numel() * 4, y.numel() * y.element_size()
        )
        <= max_int32,
        num_warps=_NUM_WARPS,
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
    )
    # Rows past the batch's last query (a prefill graph's bucket padding) are never stored by the
    # kernel; zero them so stale buffer contents do not flow downstream. Device-side, graph-safe.
    pad = torch.arange(T, device=y.device) >= qo_indptr[-1]
    y.masked_fill_(pad[:, None], 0)
    if write_o:
        o.masked_fill_(pad[:, None, None], 0)
        lse.masked_fill_(pad[:, None], 0)
    return y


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
    ks, vs, block_table, staged_lens = _stage_window_kv(
        k, v, k_pool, v_pool, qo_indptr, kv_indptr, kv_indices, seq_lens, window
    )
    return _launch(q=q, kc=ks, vc=vs, block_table=block_table, seq_lens_k=staged_lens,
                   qo_indptr=qo_indptr, window=window, rel_bias=rel_bias, r=r, proj_t=proj_t,
                   gate=gate, sinks=sinks, scale=scale, o=o, lse=lse, y=y)  # fmt: skip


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


def compile_probe():
    """Compile and run both UA variants (local window, global) once on a one-request problem,
    so a Gluon that imports but cannot compile the fork raises here, at load, instead of in the
    first long prefill."""
    dev, bf16 = "cuda", torch.bfloat16
    T, H, D = 8, 6, 128
    q = torch.zeros(T, H, D, device=dev, dtype=bf16)
    kv = torch.zeros(PAGE_GLOBAL, 1, D, device=dev, dtype=bf16)
    r = torch.zeros(T, H, 16, device=dev, dtype=bf16)
    common = dict(
        q=q,
        k_pool=kv,
        v_pool=kv,
        qo_indptr=torch.tensor([0, T], device=dev, dtype=torch.int32),
        seq_lens=torch.tensor([T], device=dev, dtype=torch.int64),
        r=r,
        proj_t=torch.zeros(1024, 16, device=dev, dtype=bf16),
        gate=torch.zeros(T, H * D, device=dev, dtype=bf16),
        sinks=torch.zeros(T, H, device=dev, dtype=bf16),
        scale=D**-0.5,
    )
    ua_global_extend(
        block_table=torch.zeros(1, 3, device=dev, dtype=torch.int32), **common
    )
    ua_local_extend(
        k=kv[:T],
        v=kv[:T],
        kv_indptr=torch.zeros(2, device=dev, dtype=torch.int32),
        kv_indices=torch.zeros(0, device=dev, dtype=torch.int64),
        window=1023,
        **common,
    )
    torch.cuda.synchronize()
