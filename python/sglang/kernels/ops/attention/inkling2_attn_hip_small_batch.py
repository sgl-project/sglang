"""Inkling2 verify attention for small target-verify batches on gfx950 (ROCm).

Split-KV verify attention for MTP target verify, one kernel family per layer kind:
global layers (_k1_*) and sliding-window layers (_la_*). Same arguments and results as
inkling2_attn_hip.rel_verify_attention (fp32 rounding differs: the split order and the
bf16 P @ V differ). Both are selected there by opt-in environment variables."""

import torch
import triton
import triton.language as tl

_K1_LOG2E = 1.4426950408889634
_K1_LOG2E_C = tl.constexpr(_K1_LOG2E)


@triton.jit
def _k1_sigmoid(x):
    exponent = -x * 1.4426950408889634
    return 1.0 / (tl.exp2(exponent) + 1.0)


@triton.jit
def _k1_max_nan(a, b):
    # NaN-propagating max (llvm.maximum): on gfx950 it lowers to v_maximum3_f32 with no v_max x,x quieting of
    # each input that IEEE-mode maxnum needs; scores and running maxima are finite here, so the result is the same.
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _k1_tile_update_l2(qk, v, acc, m_i, l2):
    # masked tile, row sum kept as per-lane (BM, BN) partials
    m_new = _k1_max_nan(m_i, tl.reduce(qk, 1, _k1_max_nan))
    m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m_i - m_ref)
    p = tl.exp2(qk - m_ref[:, None])
    l2 = l2 * alpha[:, None] + p
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return acc, m_new, l2


@triton.jit
def _k1_tile_update(qk, v, acc, m_i, l_i):
    m_new = _k1_max_nan(m_i, tl.reduce(qk, 1, _k1_max_nan))
    m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m_i - m_ref)
    p = tl.exp2(qk - m_ref[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return acc, m_new, l_i


@triton.jit
def _k1_tile_update_far(qk, scale, v, acc, m_i, l_i):
    # row max on the raw scores, scaled once per row (scale > 0, so max(s*x) == s*max(x) bit for bit);
    # the scale then folds into the exp2 argument as one fma per score.
    m_new = _k1_max_nan(m_i, tl.reduce(qk, 1, _k1_max_nan) * scale)
    # unmasked tile: every row's max is finite (no -inf guard); the first tile's alpha is exp2(-inf) = 0
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(qk * scale - m_new[:, None])
    # l kept as per-lane partials (BM, BN): one fma per score, the cross-lane sum once after the far loop
    l_i = l_i * alpha[:, None] + p
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return acc, m_new, l_i


@triton.jit
def _k1_prefix_tile(
    q,
    K_Buf,
    V_Buf,
    kv_indices,
    kv_start,
    start_n,
    kvh,
    d,
    stride_kp,
    stride_kt,
    stride_kh,
    stride_vp,
    stride_vt,
    stride_vh,
    n_mask,
    PAGE: tl.constexpr,
    BN: tl.constexpr,
):
    offs_n = start_n + tl.arange(0, BN)
    loc = tl.load(kv_indices + kv_start + offs_n, n_mask, other=0)
    page, slot = loc // PAGE, loc % PAGE
    k = tl.load(
        K_Buf
        + page[None, :] * stride_kp
        + slot[None, :] * stride_kt
        + kvh * stride_kh
        + d[:, None],
        n_mask[None, :],
        other=0.0,
        cache_modifier=".cg",
    )
    v = tl.load(
        V_Buf
        + page[:, None] * stride_vp
        + slot[:, None] * stride_vt
        + kvh * stride_vh
        + d[None, :],
        n_mask[:, None],
        other=0.0,
        cache_modifier=".cg",
    )
    return tl.dot(q, k), v


@triton.jit
def _k1_rel_verify_split(
    Q,
    K_Ext,
    V_Ext,
    K_Buf,
    V_Buf,
    Bias,
    Mid_O,
    Mid_L,
    qo_indptr,
    kv_indptr,
    kv_indices,
    scale_log2,
    stride_qt,
    stride_qh,
    stride_kt_ext,
    stride_kh_ext,
    stride_vt_ext,
    stride_vh_ext,
    stride_kp: tl.constexpr,
    stride_kt,
    stride_kh,
    stride_vp: tl.constexpr,
    stride_vt,
    stride_vh,
    stride_bt,
    stride_bh,
    GROUP: tl.constexpr,
    LP: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    EXTENT: tl.constexpr,
    WINDOW: tl.constexpr,
    SPLITS: tl.constexpr,
    MIN_CHUNK: tl.constexpr,
    CAUSAL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    T2: tl.constexpr = False,
    S_BASE: tl.constexpr = 32,
    TARGET: tl.constexpr = 8192,
    SKEW: tl.constexpr = False,
    REV: tl.constexpr = False,
    LSTAGES: tl.constexpr = 0,
    LMIN: tl.constexpr = 16,
    RELX: tl.constexpr = 0,
    UNI: tl.constexpr = 0,
    NBP: tl.constexpr = 1,
    FLAT: tl.constexpr = False,
    NSTAGES: tl.constexpr = 2,
):
    """One split of the prefix keys (split 0 also takes the extend's own keys) for all
    query heads of one KV head: rows are (head, query) pairs, row = g * LP + i."""
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    if SKEW:
        # attn-t2: workgroups are dealt to the 8 XCDs round-robin in launch order (batch
        # fastest): XCD = (request + batch * split) % 8. With an even batch the splits of a request
        # then share an XCD (batch % 8 == 0: all of them), so one long request cannot use the other
        # seven. Rotating the request index forward by the split index keeps the batch-fastest order
        # (t1sc's locality) and makes the XCD advance by (batch - 1) per split, odd for an even batch,
        # so the splits cycle through all 8. A bijection for any batch size; the launch turns it on
        # for even batches only (an odd batch already spreads, and the rotation would pin it).
        b = (b + split) % tl.num_programs(0)
    if FLAT:
        # live programs take the first launch indices (batch fastest), so the round-robin XCD deal
        # (index % 8) spreads the equal-length programs evenly over the 8 XCDs.
        nb = tl.num_programs(0)
        lin = b + nb * split
        rb = tl.arange(0, NBP)
        rmask = rb < nb
        kvp0 = tl.load(kv_indptr + rb, rmask, other=0).to(tl.int32)
        pv = tl.load(kv_indptr + rb + 1, rmask, other=0).to(tl.int32) - kvp0
        # the request's own bounds come from these vectors (selected below), not from a second dependent
        # load round of kv_indptr[b] / qo_indptr[b] after b is known.
        qp0 = tl.load(qo_indptr + rb, rmask, other=0).to(tl.int32)
        qlen = tl.load(qo_indptr + rb + 1, rmask, other=0).to(tl.int32) - qp0
        nsp_all, _ = _k1_t2_geometry(pv, SPLITS, S_BASE, TARGET, MIN_CHUNK, UNI)
        nsp = tl.where(rmask, nsp_all, 0)
        cum = tl.cumsum(nsp, 0)
        b = tl.sum((cum <= lin).to(tl.int32), 0)
        if b >= nb:
            return
        split = lin - tl.sum(tl.where(rb == b, cum - nsp, 0), 0)
        sel = rb == b
        kv_start = tl.sum(tl.where(sel, kvp0, 0), 0)
        prefix = tl.sum(tl.where(sel, pv, 0), 0)
        q_start = tl.sum(tl.where(sel, qp0, 0), 0)
        ext_len = tl.sum(tl.where(sel, qlen, 0), 0)
    if REV:
        # g0/A1: launch the highest logical split first (long requests' extra splits start in the first
        # waves, the splits every request has fill the tail); the rotation above stays on the launch index.
        split = tl.num_programs(2) - 1 - split
    if not FLAT:
        kv_start = tl.load(kv_indptr + b).to(tl.int32)
        prefix = tl.load(kv_indptr + b + 1).to(tl.int32) - kv_start
    if T2:
        nsplit, chunk = _k1_t2_geometry(prefix, SPLITS, S_BASE, TARGET, MIN_CHUNK, UNI)
        if (split > 0) & (split * chunk >= prefix):
            return  # no key in this split: nothing written, the combine does not read it
    else:
        chunk = tl.maximum(
            tl.cdiv(tl.cdiv(prefix, SPLITS), MIN_CHUNK) * MIN_CHUNK, MIN_CHUNK
        )
    if not FLAT:
        q_start = tl.load(qo_indptr + b).to(tl.int32)
        ext_len = tl.load(qo_indptr + b + 1).to(tl.int32) - q_start
    s0 = split * chunk
    s1 = tl.minimum(s0 + chunk, prefix)

    r = tl.arange(0, BM)
    g = r // LP
    i = r % LP
    m_mask = (g < GROUP) & (i < ext_len)
    h = kvh * GROUP + g
    q_rows = (q_start + i).to(tl.int64)
    d = tl.arange(0, D)
    q = tl.load(
        Q + q_rows[:, None] * stride_qt + h[:, None] * stride_qh + d[None, :],
        m_mask[:, None],
        other=0.0,
    )
    q_pos = prefix + i
    acc = tl.zeros((BM, D), tl.float32)
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)

    l2 = tl.zeros((BM, BN), tl.float32)
    # Prefix tiles farther than the extent from every query: no bias, no masks.
    far_end = 0
    if WINDOW < 0:
        far_end = tl.maximum(prefix - EXTENT + 1, 0) // BN * BN
        far_end = tl.minimum(far_end, prefix // BN * BN)
    far_hi = tl.minimum(s1, far_end)
    if LSTAGES > 0:
        # g0c: long programs (>= LMIN far tiles) stream their far keys with a deeper pipeline (more K/V tiles in flight per wave);
        # short programs take the default loop, so their code path is the attn-t2 one.
        deep = far_hi - s0 >= LMIN * BN
        if RELX > 0:
            # g0d: and only requests longer than RELX/10 x the batch mean (the long tail a ragged batch waits for)
            total = tl.load(kv_indptr + tl.num_programs(0)).to(tl.int64) - tl.load(
                kv_indptr
            ).to(tl.int64)
            deep = deep & (
                prefix.to(tl.int64) * tl.num_programs(0) * 10 >= total * RELX
            )
        if deep:
            for start_n in tl.range(s0, far_hi, BN, num_stages=LSTAGES):
                qk, v = _k1_prefix_tile(
                    q, K_Buf, V_Buf, kv_indices, kv_start, start_n, kvh, d,
                    stride_kp, stride_kt, stride_kh, stride_vp, stride_vt, stride_vh,
                    tl.full((BN,), True, tl.int1), PAGE, BN,
                )  # fmt: skip
                acc, m_i, l2 = _k1_tile_update_far(qk, scale_log2, v, acc, m_i, l2)
        else:
            for start_n in range(s0, far_hi, BN):
                qk, v = _k1_prefix_tile(
                    q, K_Buf, V_Buf, kv_indices, kv_start, start_n, kvh, d,
                    stride_kp, stride_kt, stride_kh, stride_vp, stride_vt, stride_vh,
                    tl.full((BN,), True, tl.int1), PAGE, BN,
                )  # fmt: skip
                acc, m_i, l2 = _k1_tile_update_far(qk, scale_log2, v, acc, m_i, l2)
    else:
        for start_n in tl.range(s0, far_hi, BN, num_stages=NSTAGES):
            qk, v = _k1_prefix_tile(
                q, K_Buf, V_Buf, kv_indices, kv_start, start_n, kvh, d,
                stride_kp, stride_kt, stride_kh, stride_vp, stride_vt, stride_vh,
                tl.full((BN,), True, tl.int1), PAGE, BN,
            )  # fmt: skip
            acc, m_i, l2 = _k1_tile_update_far(qk, scale_log2, v, acc, m_i, l2)

    near_start = tl.maximum(s0, far_end)
    if WINDOW >= 0:
        near_start = tl.maximum(near_start, tl.maximum(prefix - WINDOW, 0) // BN * BN)
    for start_n in tl.range(near_start, s1, BN, num_stages=NSTAGES):
        offs_n = start_n + tl.arange(0, BN)
        n_mask = offs_n < s1
        qk, v = _k1_prefix_tile(
            q, K_Buf, V_Buf, kv_indices, kv_start, start_n, kvh, d,
            stride_kp, stride_kt, stride_kh, stride_vp, stride_vt, stride_vh,
            n_mask, PAGE, BN,
        )  # fmt: skip
        dist = q_pos[:, None] - offs_n[None, :]
        mask = m_mask[:, None] & n_mask[None, :]
        if WINDOW >= 0:
            mask &= dist <= WINDOW
        bias = tl.load(
            Bias + q_rows[:, None] * stride_bt + h[:, None] * stride_bh + dist,
            mask & (dist < EXTENT),
            other=0.0,
        ).to(tl.float32)
        qk = qk * scale_log2 + bias * _K1_LOG2E_C
        acc, m_i, l2 = _k1_tile_update_l2(
            tl.where(mask, qk, float("-inf")), v, acc, m_i, l2
        )

    if split == 0:
        for start_e in range(0, ext_len, BN):
            offs_n = start_e + tl.arange(0, BN)
            n_mask = offs_n < ext_len
            rows = (q_start + offs_n).to(tl.int64)
            k = tl.load(
                K_Ext
                + rows[None, :] * stride_kt_ext
                + kvh * stride_kh_ext
                + d[:, None],
                n_mask[None, :],
                other=0.0,
            )
            v = tl.load(
                V_Ext
                + rows[:, None] * stride_vt_ext
                + kvh * stride_vh_ext
                + d[None, :],
                n_mask[:, None],
                other=0.0,
            )
            dist = i[:, None] - offs_n[None, :]
            mask = m_mask[:, None] & n_mask[None, :]
            if CAUSAL:
                mask &= dist >= 0
            if WINDOW >= 0:
                mask &= dist <= WINDOW
            bias = tl.load(
                Bias + q_rows[:, None] * stride_bt + h[:, None] * stride_bh + dist,
                mask & (dist >= 0) & (dist < EXTENT),
                other=0.0,
            ).to(tl.float32)
            qk = tl.dot(q, k) * scale_log2 + bias * _K1_LOG2E_C
            acc, m_i, l2 = _k1_tile_update_l2(
                tl.where(mask, qk, float("-inf")), v, acc, m_i, l2
            )
    l_i = tl.sum(l2, 1)

    if T2:
        base = (
            _k1_t2_part(
                b, kvh, split, tl.num_programs(0), tl.num_programs(1), SPLITS, S_BASE
            )
            * BM
        )
    else:
        base = ((b * tl.num_programs(1) + kvh) * SPLITS + split).to(tl.int64) * BM
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    # one reciprocal per row and a multiply per element instead of a precise divide per element
    # (32 v_div_scale/rcp/fma/fixup sequences per lane); <= 1.5 ulp fp32 on a partial the combine rounds to bf16.
    inv_l = 1.0 / l_safe
    tl.store(
        Mid_O + (base + r)[:, None] * D + d[None, :],
        acc * inv_l[:, None],
        cache_modifier=".wt",
    )
    tl.store(
        Mid_L + base + r,
        tl.where(l_i == 0.0, float("-inf"), m_i + tl.log2(l_safe)),
        cache_modifier=".wt",
    )


@triton.jit
def _k1_rel_verify_combine(
    Mid_O,
    Mid_L,
    O,
    LSE,
    qo_indptr,
    stride_ot,
    stride_oh,
    stride_lt,
    GROUP: tl.constexpr,
    LP: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    BM: tl.constexpr,
    Gate=None,
    Sink=None,
    Y=None,
    stride_gt=0,
    stride_st=0,
    stride_yt=0,
    GATE_SINK: tl.constexpr = False,
    kv_indptr=None,
    T2: tl.constexpr = False,
    S_BASE: tl.constexpr = 32,
    TARGET: tl.constexpr = 8192,
    MIN_CHUNK: tl.constexpr = 64,
    CB: tl.constexpr = 32,
    DS: tl.constexpr = 1,
    UNI: tl.constexpr = 0,
):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    # DS programs per row, each combining D // DS output columns (more combine programs in flight)
    r = tl.program_id(2) // DS
    dpart = tl.program_id(2) % DS
    g = r // LP
    i = r % LP
    q_start = tl.load(qo_indptr + b).to(tl.int32)
    ext_len = tl.load(qo_indptr + b + 1).to(tl.int32) - q_start
    # no early exit on the qo_indptr load: the partial loads issue at once and a padding row's
    # (finite or NaN) result is dropped by the masked stores, so the qo_indptr round trip is off the load chain.
    valid = (g < GROUP) & (i < ext_len)
    s = tl.arange(0, SPLITS)
    d = dpart * (D // DS) + tl.arange(0, D // DS)
    base = ((b * tl.num_programs(1) + kvh) * SPLITS + s).to(tl.int64) * BM + r
    if T2:
        # The live splits (those holding keys) in tiles of CB splits. First tile: loaded before
        # the live splits are known (the same loads as t1sc, no dependent hop through kv_indptr;
        # dead splits hold stale data and are selected away). A request with <= CB live splits is
        # that one tile, the same reduction as t1sc; a long one loops over the rest.
        sc = tl.arange(0, CB)
        rows0 = (
            _k1_t2_part(
                b, kvh, sc, tl.num_programs(0), tl.num_programs(1), SPLITS, S_BASE
            )
            * BM
            + r
        )
        lse0 = tl.load(Mid_L + rows0)
        part0 = tl.load(Mid_O + rows0[:, None] * D + d[None, :])
        prefix = (tl.load(kv_indptr + b + 1) - tl.load(kv_indptr + b)).to(tl.int32)
        nsplit, chunk = _k1_t2_geometry(prefix, SPLITS, S_BASE, TARGET, MIN_CHUNK, UNI)
        lv0 = (sc == 0) | (sc * chunk < prefix)
        lse0 = tl.where(lv0, lse0, float("-inf"))
        part0 = tl.where(lv0[:, None], part0, 0.0)
        # one pass over the split tiles with a running max per split slot (online rescale per slot):
        # each tile's Mid_L and Mid_O are loaded once and the loop has no cross-wave reduction; the slots are
        # reduced once after it. Split 0 always holds the row's own diagonal key, so the final max is finite.
        m2 = lse0
        w2 = tl.exp2(lse0 - tl.where(m2 == float("-inf"), 0.0, m2))
        o2 = part0 * w2[:, None]
        for t0 in range(CB, nsplit, CB):
            lv = (t0 + sc) * chunk < prefix
            bs_ = (
                _k1_t2_part(
                    b,
                    kvh,
                    t0 + sc,
                    tl.num_programs(0),
                    tl.num_programs(1),
                    SPLITS,
                    S_BASE,
                )
                * BM
                + r
            )
            lse = tl.load(Mid_L + bs_, lv, other=float("-inf"))
            part = tl.load(
                Mid_O + bs_[:, None] * D + d[None, :], lv[:, None], other=0.0
            )
            mn = tl.maximum(m2, lse)
            mr = tl.where(mn == float("-inf"), 0.0, mn)
            a = tl.exp2(m2 - mr)
            p = tl.exp2(lse - mr)
            o2 = o2 * a[:, None] + part * p[:, None]
            w2 = w2 * a + p
            m2 = mn
        m = tl.max(m2, 0)
        sw = tl.exp2(m2 - m)
        o = tl.sum(o2 * sw[:, None], 0)
        wsum = tl.sum(w2 * sw, 0)
        o = o * (1.0 / wsum)
    else:
        lse = tl.load(Mid_L + base)
        m = tl.max(lse, 0)
        w = tl.exp2(lse - m)
        wsum = tl.sum(w, 0)
        o = tl.sum(
            tl.load(Mid_O + base[:, None] * D + d[None, :]) * w[:, None], 0
        ) / tl.sum(w, 0)
    row = (q_start + i).to(tl.int64)
    h = kvh * GROUP + g
    lse_out = (m + tl.log2(wsum)) / _K1_LOG2E_C
    tl.store(
        O + row * stride_ot + h * stride_oh + d, o.to(O.dtype.element_ty), mask=valid
    )
    tl.store(LSE + row * stride_lt + h, lse_out, mask=valid & (dpart == 0))
    if GATE_SINK:
        # gate_sink's _gate_sink_kernel on the stored output: o * sigmoid(gate) *
        # sigmoid(lse - sink), from o rounded to O's dtype.
        x = o.to(O.dtype.element_ty).to(tl.float32)
        gate = tl.load(Gate + row * stride_gt + h * D + d, mask=valid, other=0.0).to(
            tl.float32
        )
        sink = tl.load(Sink + row * stride_st + h, mask=valid, other=0.0).to(tl.float32)
        result = x * _k1_sigmoid(gate)
        result = result * _k1_sigmoid(lse_out - sink)
        tl.store(
            Y + row * stride_yt + h * D + d, result.to(Y.dtype.element_ty), mask=valid
        )


_K1_VERIFY_MIN_CHUNK = 64


@triton.jit
def _k1_t2_geometry(
    prefix,
    SPLITS: tl.constexpr,
    S_BASE: tl.constexpr,
    TARGET: tl.constexpr,
    MIN_CHUNK: tl.constexpr,
    UNI: tl.constexpr = 0,
):
    """(splits, keys per split) of a request. t1sc: S_BASE splits for every request. attn-t2: S_BASE up
    to prefix = S_BASE * TARGET keys, then the split count doubles each time the prefix passes
    another doubling, up to SPLITS (the count the partial buffers are sized for). Short requests
    keep the t1sc partition exactly. Powers of two, so the chunk is shifts and no division."""
    if UNI > 0:
        # about TARGET keys per split for long requests (equal-length programs), at least UNI splits
        # (short requests keep the base partition), up to SPLITS splits.
        nsplit = tl.minimum(tl.maximum((prefix + TARGET - 1) // TARGET, UNI), SPLITS)
        per = (prefix + nsplit - 1) // nsplit
    else:
        nsplit = S_BASE
        shift = S_BASE.bit_length() - 1
        for k in tl.static_range(8):
            if (S_BASE << (k + 1)) <= SPLITS:
                big = prefix > (S_BASE << k) * TARGET
                nsplit = tl.where(big, nsplit * 2, nsplit)
                shift = tl.where(big, shift + 1, shift)
        per = (prefix + nsplit - 1) >> shift
    chunk = tl.maximum((per + MIN_CHUNK - 1) // MIN_CHUNK * MIN_CHUNK, MIN_CHUNK)
    return nsplit, chunk


@triton.jit
def _k1_t2_part(b, kvh, split, nb, nkv, SPLITS: tl.constexpr, S_BASE: tl.constexpr):
    """Index (in BM rows) of a request's partial. The first S_BASE splits of all requests are one
    dense request-major block, exactly t1sc's layout (short requests touch nothing else); the extra
    splits of a long request follow in a second block, request-major again."""
    req = (b * nkv + kvh).to(tl.int64)
    lo = req * S_BASE + split
    hi = (nb * nkv).to(tl.int64) * S_BASE + req * (SPLITS - S_BASE) + (split - S_BASE)
    return tl.where(split < S_BASE, lo, hi)


_K1_T2_TARGET = 8192
_K1_T2_SKEW = True
_K1_T2_REV = False
_K1_T2_LSTAGES = 4
_K1_T2_RELX = 0


def _k1_rel_verify_attention(
    q,
    k_ext,
    v_ext,
    k_buf,
    v_buf,
    rel_bias,
    o,
    lse,
    qo_indptr,
    kv_indptr,
    kv_indices,
    max_extend_len,
    sm_scale,
    *,
    window=-1,
    page_size=1,
    causal=True,
    gate_sink=None,
):
    """Split-KV verify attention over the prefix, all query heads of a KV head in one tile. The grid is fixed by the
    batch and max_extend_len (graph-safe); splits beyond a request's prefix exit or write an empty partial.
    gate_sink=(gate, sinks, y) also writes gate_sink(o, gate, lse, sinks) into y (tokens, heads * d) from the same
    reduction. Global layers only (window=-1), causal."""
    assert window < 0 and causal, "K1 covers global-layer causal verify only"
    tokens, heads, d = q.shape
    kv_heads = k_ext.shape[1]
    group = heads // kv_heads
    lp = triton.next_power_of_2(max_extend_len)
    bm = max(16, triton.next_power_of_2(group * lp))
    batch = qo_indptr.shape[0] - 1
    # Every batch takes the long-KV launch (16x16 MFMA, 32-key tiles, 2-wave combine); small batches
    # (<= 4 requests per KV head) pick their own split counts below.
    small = batch * kv_heads <= 4
    t1 = True
    # fill the 512 workgroup slots (256 CUs x 2) with balanced programs. batch 1 keeps 512 splits;
    # other batches get more splits for longer requests (doubling per TARGET), so the longest program shrinks.
    uni = 0
    if small and batch == 1:
        s_base, splits, target = 512, 512, _K1_T2_TARGET
    elif small:
        # batch 2-4: power-of-two splits per request (64 up to 64K keys, doubling per 1024 keys/split, up to 512);
        # a long request gets more and shorter programs, staggered over two rounds of the 512 workgroup slots.
        s_base, splits, target = 64, 512, 1024
    else:
        # batch >= 5: about 3584 keys per split for every request past 32 splits (equal-length programs, one round).
        s_base, splits, target, uni = 256, 256, 3584, 32
    split_kw = {"matrix_instr_nonkdim": 16}
    comb_kw = {"num_warps": 2}
    block_n = 32
    t2_kw, t2_comb = {}, {}
    if t1:
        t2_kw = dict(
            T2=True,
            S_BASE=s_base,
            TARGET=target,
            SKEW=_K1_T2_SKEW and batch % 2 == 0 and small and batch == 1,
            REV=_K1_T2_REV,
            LSTAGES=0 if (small and batch == 1) else _K1_T2_LSTAGES,
            LMIN=4,
            RELX=_K1_T2_RELX,
            UNI=uni,
            NBP=triton.next_power_of_2(batch),
            FLAT=not (small and batch == 1),
            NSTAGES=3,
        )
        t2_comb = dict(
            kv_indptr=kv_indptr,
            T2=True,
            S_BASE=s_base,
            TARGET=target,
            MIN_CHUNK=_K1_VERIFY_MIN_CHUNK,
            CB=256 if (small and batch == 1) else 128,
            UNI=uni,
        )
    kb = k_buf.view(-1, page_size, kv_heads, d)
    vb = v_buf.view(-1, page_size, kv_heads, d)
    page_arg = page_size
    if (
        page_size > 1
        and kb.stride(0) == page_size * kb.stride(1)
        and vb.stride(0) == page_size * vb.stride(1)
    ):
        # pages that tile the slot axis densely address a slot as loc * stride_slot, the same byte
        # offset as page * stride_page + slot * stride_slot: no div/mod and one multiply per gathered row.
        kb = kb.view(-1, 1, kv_heads, d)
        vb = vb.view(-1, 1, kv_heads, d)
        page_arg = 1
    mid_o = torch.empty(
        (batch, kv_heads, splits, bm, d), dtype=torch.float32, device=q.device
    )
    mid_l = torch.empty(
        (batch, kv_heads, splits, bm), dtype=torch.float32, device=q.device
    )
    _k1_rel_verify_split[(batch, kv_heads, splits)](
        q, k_ext, v_ext, kb, vb, rel_bias, mid_o, mid_l,
        qo_indptr, kv_indptr, kv_indices,
        sm_scale * _K1_LOG2E,
        q.stride(0), q.stride(1),
        k_ext.stride(0), k_ext.stride(1), v_ext.stride(0), v_ext.stride(1),
        kb.stride(0), kb.stride(1), kb.stride(2), vb.stride(0), vb.stride(1), vb.stride(2),
        rel_bias.stride(0), rel_bias.stride(1),
        group, lp, d, page_arg, rel_bias.shape[-1], window,
        splits, _K1_VERIFY_MIN_CHUNK, causal, bm, block_n,
        num_warps=4, **split_kw, **t2_kw,
    )  # fmt: skip
    epilogue = {}
    if gate_sink is not None:
        gate, sinks, y = gate_sink
        assert gate.stride(-1) == 1 and sinks.stride(-1) == 1 and y.stride(-1) == 1
        epilogue = dict(
            Gate=gate, Sink=sinks, Y=y, stride_gt=gate.stride(0),
            stride_st=sinks.stride(0), stride_yt=y.stride(0), GATE_SINK=True,
        )  # fmt: skip
    ds = 4 if d % 64 == 0 else (2 if d % 32 == 0 else 1)
    _k1_rel_verify_combine[(batch, kv_heads, group * lp * ds)](
        mid_o, mid_l, o, lse, qo_indptr,
        o.stride(0), o.stride(1), lse.stride(0),
        group, lp, d, splits, bm, **epilogue, **t2_comb, **comb_kw, DS=ds,
    )  # fmt: skip
    return o, lse


# Local-layer (sliding-window) verify attention (names prefixed _la_ / _LA_).


_LA_LOG2E = 1.4426950408889634
_LA_LOG2E_C = tl.constexpr(_LA_LOG2E)


@triton.jit
def _la_sigmoid(x):
    exponent = -x * 1.4426950408889634
    return 1.0 / (tl.exp2(exponent) + 1.0)


@triton.jit
def _la_tile_update(qk, v, acc, m_i, l_i):
    m_new = tl.maximum(m_i, tl.max(qk, 1))
    m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m_i - m_ref)
    p = tl.exp2(qk - m_ref[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return acc, m_new, l_i


@triton.jit
def _la_prefix_tile(
    q,
    K_Buf,
    V_Buf,
    kv_indices,
    kv_start,
    start_n,
    kvh,
    d,
    stride_kp,
    stride_kt,
    stride_kh,
    stride_vp,
    stride_vt,
    stride_vh,
    n_mask,
    PAGE: tl.constexpr,
    BN: tl.constexpr,
):
    offs_n = start_n + tl.arange(0, BN)
    loc = tl.load(kv_indices + kv_start + offs_n, n_mask, other=0)
    page, slot = loc // PAGE, loc % PAGE
    k = tl.load(
        K_Buf
        + page[None, :] * stride_kp
        + slot[None, :] * stride_kt
        + kvh * stride_kh
        + d[:, None],
        n_mask[None, :],
        other=0.0,
    )
    v = tl.load(
        V_Buf
        + page[:, None] * stride_vp
        + slot[:, None] * stride_vt
        + kvh * stride_vh
        + d[None, :],
        n_mask[:, None],
        other=0.0,
    )
    return tl.dot(q, k), v


@triton.jit
def _la_rel_verify_split(
    Q,
    K_Ext,
    V_Ext,
    K_Buf,
    V_Buf,
    Bias,
    Mid_O,
    Mid_L,
    qo_indptr,
    kv_indptr,
    kv_indices,
    scale_log2,
    stride_qt,
    stride_qh,
    stride_kt_ext,
    stride_kh_ext,
    stride_vt_ext,
    stride_vh_ext,
    stride_kp,
    stride_kt,
    stride_kh,
    stride_vp,
    stride_vt,
    stride_vh,
    stride_bt,
    stride_bh,
    GROUP: tl.constexpr,
    LP: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    EXTENT: tl.constexpr,
    WINDOW: tl.constexpr,
    SPLITS: tl.constexpr,
    MIN_CHUNK: tl.constexpr,
    CAUSAL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    T2: tl.constexpr = False,
    S_BASE: tl.constexpr = 32,
    TARGET: tl.constexpr = 8192,
    SKEW: tl.constexpr = False,
    REV: tl.constexpr = False,
    LSTAGES: tl.constexpr = 0,
    LMIN: tl.constexpr = 16,
    RELX: tl.constexpr = 0,
):
    """One split of the prefix keys (split 0 also takes the extend's own keys) for all
    query heads of one KV head: rows are (head, query) pairs, row = g * LP + i."""
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    if SKEW:
        # attn-t2: workgroups are dealt to the 8 XCDs round-robin in launch order (batch
        # fastest): XCD = (request + batch * split) % 8. With an even batch the splits of a request
        # then share an XCD (batch % 8 == 0: all of them), so one long request cannot use the other
        # seven. Rotating the request index forward by the split index keeps the batch-fastest order
        # (t1sc's locality) and makes the XCD advance by (batch - 1) per split, odd for an even batch,
        # so the splits cycle through all 8. A bijection for any batch size; the launch turns it on
        # for even batches only (an odd batch already spreads, and the rotation would pin it).
        b = (b + split) % tl.num_programs(0)
    if REV:
        # g0/A1: launch the highest logical split first (long requests' extra splits start in the first
        # waves, the splits every request has fill the tail); the rotation above stays on the launch index.
        split = tl.num_programs(2) - 1 - split
    kv_start = tl.load(kv_indptr + b).to(tl.int32)
    prefix = tl.load(kv_indptr + b + 1).to(tl.int32) - kv_start
    if T2:
        nsplit, chunk = _la_t2_geometry(prefix, SPLITS, S_BASE, TARGET, MIN_CHUNK)
        if (split > 0) & (split * chunk >= prefix):
            return  # no key in this split: nothing written, the combine does not read it
    else:
        # Program 0 takes only the extend own keys (dispatched first); programs 1.. split the prefix.
        # window-aware: the prefix programs (1..num_programs-1) split only [ws, prefix), the keys some query sees.
        ws = tl.maximum(prefix - WINDOW, 0) // BN * BN
        chunk = tl.maximum(
            tl.cdiv(tl.cdiv(prefix - ws, tl.num_programs(2) - 1), MIN_CHUNK)
            * MIN_CHUNK,
            MIN_CHUNK,
        )
        if (split > 0) & (ws + (split - 1) * chunk >= prefix):
            return  # no key in this split: nothing written, the combine masks it
    q_start = tl.load(qo_indptr + b).to(tl.int32)
    ext_len = tl.load(qo_indptr + b + 1).to(tl.int32) - q_start
    s0 = tl.where(split == 0, prefix, ws + (split - 1) * chunk)
    s1 = tl.minimum(s0 + chunk, prefix)

    r = tl.arange(0, BM)
    g = r // LP
    i = r % LP
    m_mask = (g < GROUP) & (i < ext_len)
    h = kvh * GROUP + g
    q_rows = (q_start + i).to(tl.int64)
    d = tl.arange(0, D)
    q = tl.load(
        Q + q_rows[:, None] * stride_qt + h[:, None] * stride_qh + d[None, :],
        m_mask[:, None],
        other=0.0,
    )
    q_pos = prefix + i
    acc = tl.zeros((BM, D), tl.float32)
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)

    # Prefix tiles farther than the extent from every query: no bias, no masks.
    far_end = 0
    if WINDOW < 0:
        far_end = tl.maximum(prefix - EXTENT + 1, 0) // BN * BN
        far_end = tl.minimum(far_end, prefix // BN * BN)
    far_hi = tl.minimum(s1, far_end)
    if LSTAGES > 0:
        # g0c: long programs (>= LMIN far tiles) stream their far keys with a deeper pipeline (more K/V tiles in flight per wave);
        # short programs take the default loop, so their code path is the attn-t2 one.
        deep = far_hi - s0 >= LMIN * BN
        if RELX > 0:
            # g0d: and only requests longer than RELX/10 x the batch mean (the long tail a ragged batch waits for)
            total = tl.load(kv_indptr + tl.num_programs(0)).to(tl.int64) - tl.load(
                kv_indptr
            ).to(tl.int64)
            deep = deep & (
                prefix.to(tl.int64) * tl.num_programs(0) * 10 >= total * RELX
            )
        if deep:
            for start_n in tl.range(s0, far_hi, BN, num_stages=LSTAGES):
                qk, v = _la_prefix_tile(
                    q, K_Buf, V_Buf, kv_indices, kv_start, start_n, kvh, d,
                    stride_kp, stride_kt, stride_kh, stride_vp, stride_vt, stride_vh,
                    tl.full((BN,), True, tl.int1), PAGE, BN,
                )  # fmt: skip
                acc, m_i, l_i = _la_tile_update(qk * scale_log2, v, acc, m_i, l_i)
        else:
            for start_n in range(s0, far_hi, BN):
                qk, v = _la_prefix_tile(
                    q, K_Buf, V_Buf, kv_indices, kv_start, start_n, kvh, d,
                    stride_kp, stride_kt, stride_kh, stride_vp, stride_vt, stride_vh,
                    tl.full((BN,), True, tl.int1), PAGE, BN,
                )  # fmt: skip
                acc, m_i, l_i = _la_tile_update(qk * scale_log2, v, acc, m_i, l_i)
    else:
        for start_n in range(s0, far_hi, BN):
            qk, v = _la_prefix_tile(
                q, K_Buf, V_Buf, kv_indices, kv_start, start_n, kvh, d,
                stride_kp, stride_kt, stride_kh, stride_vp, stride_vt, stride_vh,
                tl.full((BN,), True, tl.int1), PAGE, BN,
            )  # fmt: skip
            acc, m_i, l_i = _la_tile_update(qk * scale_log2, v, acc, m_i, l_i)

    near_start = tl.maximum(s0, far_end)
    if WINDOW >= 0:
        near_start = tl.maximum(near_start, tl.maximum(prefix - WINDOW, 0) // BN * BN)
    # Software-pipelined near loop: tile t+1's K/V gathers and rel-bias gather and tile t+2's kv_indices are
    # issued before tile t's math, so a tile's HBM hops overlap the previous tile's softmax.
    bias_base = Bias + q_rows[:, None] * stride_bt + h[:, None] * stride_bh
    offs_c = near_start + tl.arange(0, BN)
    nm_c = offs_c < s1
    loc_0 = tl.load(kv_indices + kv_start + offs_c, nm_c, other=0)
    offs_1 = offs_c + BN
    loc_n = tl.load(kv_indices + kv_start + offs_1, offs_1 < s1, other=0)
    dist_c = q_pos[:, None] - offs_c[None, :]
    mask_c = m_mask[:, None] & nm_c[None, :]
    if WINDOW >= 0:
        mask_c &= dist_c <= WINDOW
    bias_c = tl.load(bias_base + dist_c, mask_c & (dist_c < EXTENT), other=0.0)
    page0, slot0 = loc_0 // PAGE, loc_0 % PAGE
    k_c = tl.load(
        K_Buf
        + page0[None, :] * stride_kp
        + slot0[None, :] * stride_kt
        + kvh * stride_kh
        + d[:, None],
        nm_c[None, :],
        other=0.0,
    )
    v_c = tl.load(
        V_Buf
        + page0[:, None] * stride_vp
        + slot0[:, None] * stride_vt
        + kvh * stride_vh
        + d[None, :],
        nm_c[:, None],
        other=0.0,
    )
    # Split 0's first extend tile (its own verify keys) is prefetched here, under the near loop; other splits
    # predicate these loads off.
    e_offs = tl.arange(0, BN)
    e_nm = (e_offs < ext_len) & (split == 0)
    e_rows = (q_start + e_offs).to(tl.int64)
    ke_c = tl.load(
        K_Ext + e_rows[None, :] * stride_kt_ext + kvh * stride_kh_ext + d[:, None],
        e_nm[None, :],
        other=0.0,
    )
    ve_c = tl.load(
        V_Ext + e_rows[:, None] * stride_vt_ext + kvh * stride_vh_ext + d[None, :],
        e_nm[:, None],
        other=0.0,
    )
    e_dist = i[:, None] - e_offs[None, :]
    e_mask = m_mask[:, None] & e_nm[None, :]
    if CAUSAL:
        e_mask &= e_dist >= 0
    if WINDOW >= 0:
        e_mask &= e_dist <= WINDOW
    be_c = tl.load(
        bias_base + e_dist, e_mask & (e_dist >= 0) & (e_dist < EXTENT), other=0.0
    )
    for start_n in range(near_start, s1, BN):
        offs_n = start_n + tl.arange(0, BN)
        n_mask = offs_n < s1
        offs_x = offs_n + BN
        nm_x = offs_x < s1
        page, slot = loc_n // PAGE, loc_n % PAGE
        k_x = tl.load(
            K_Buf
            + page[None, :] * stride_kp
            + slot[None, :] * stride_kt
            + kvh * stride_kh
            + d[:, None],
            nm_x[None, :],
            other=0.0,
        )
        v_x = tl.load(
            V_Buf
            + page[:, None] * stride_vp
            + slot[:, None] * stride_vt
            + kvh * stride_vh
            + d[None, :],
            nm_x[:, None],
            other=0.0,
        )
        offs_2 = offs_x + BN
        loc_n = tl.load(kv_indices + kv_start + offs_2, offs_2 < s1, other=0)
        dist_x = q_pos[:, None] - offs_x[None, :]
        mask_x = m_mask[:, None] & nm_x[None, :]
        if WINDOW >= 0:
            mask_x &= dist_x <= WINDOW
        bias_x = tl.load(bias_base + dist_x, mask_x & (dist_x < EXTENT), other=0.0)
        dist = q_pos[:, None] - offs_n[None, :]
        mask = m_mask[:, None] & n_mask[None, :]
        if WINDOW >= 0:
            mask &= dist <= WINDOW
        qk = tl.dot(q, k_c) * scale_log2 + bias_c.to(tl.float32) * _LA_LOG2E_C
        acc, m_i, l_i = _la_tile_update(
            tl.where(mask, qk, float("-inf")), v_c, acc, m_i, l_i
        )
        k_c = k_x
        v_c = v_x
        bias_c = bias_x

    if split == 0:
        for start_e in range(0, ext_len, BN):
            offs_n = start_e + tl.arange(0, BN)
            n_mask = offs_n < ext_len
            # next extend tile, issued before this tile's math (masked off past ext_len)
            offs_x = offs_n + BN
            nm_x = offs_x < ext_len
            rows_x = (q_start + offs_x).to(tl.int64)
            k_x = tl.load(
                K_Ext
                + rows_x[None, :] * stride_kt_ext
                + kvh * stride_kh_ext
                + d[:, None],
                nm_x[None, :],
                other=0.0,
            )
            v_x = tl.load(
                V_Ext
                + rows_x[:, None] * stride_vt_ext
                + kvh * stride_vh_ext
                + d[None, :],
                nm_x[:, None],
                other=0.0,
            )
            dist_x = i[:, None] - offs_x[None, :]
            mask_x = m_mask[:, None] & nm_x[None, :]
            if CAUSAL:
                mask_x &= dist_x >= 0
            if WINDOW >= 0:
                mask_x &= dist_x <= WINDOW
            bias_x = tl.load(
                bias_base + dist_x,
                mask_x & (dist_x >= 0) & (dist_x < EXTENT),
                other=0.0,
            )
            dist = i[:, None] - offs_n[None, :]
            mask = m_mask[:, None] & n_mask[None, :]
            if CAUSAL:
                mask &= dist >= 0
            if WINDOW >= 0:
                mask &= dist <= WINDOW
            qk = tl.dot(q, ke_c) * scale_log2 + be_c.to(tl.float32) * _LA_LOG2E_C
            acc, m_i, l_i = _la_tile_update(
                tl.where(mask, qk, float("-inf")), ve_c, acc, m_i, l_i
            )
            ke_c = k_x
            ve_c = v_x
            be_c = bias_x

    if T2:
        base = (
            _la_t2_part(
                b, kvh, split, tl.num_programs(0), tl.num_programs(1), SPLITS, S_BASE
            )
            * BM
        )
    else:
        base = ((b * tl.num_programs(1) + kvh) * SPLITS + split).to(tl.int64) * BM
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    tl.store(Mid_O + (base + r)[:, None] * D + d[None, :], acc / l_safe[:, None])
    tl.store(
        Mid_L + base + r, tl.where(l_i == 0.0, float("-inf"), m_i + tl.log2(l_safe))
    )


@triton.jit
def _la_rel_verify_combine(
    kv_indptr,
    qo_indptr,
    Mid_L,
    Mid_O,
    O,
    LSE,
    stride_ot,
    stride_oh,
    stride_lt,
    GROUP: tl.constexpr,
    LP: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    BM: tl.constexpr,
    Gate=None,
    Sink=None,
    Y=None,
    stride_gt=0,
    stride_st=0,
    stride_yt=0,
    GATE_SINK: tl.constexpr = False,
    T2: tl.constexpr = False,
    S_BASE: tl.constexpr = 32,
    TARGET: tl.constexpr = 8192,
    MIN_CHUNK: tl.constexpr = 64,
    CB: tl.constexpr = 32,
    WINDOW: tl.constexpr = 0,
    BN: tl.constexpr = 32,
    NSPLIT: tl.constexpr = 2,
    KVH: tl.constexpr = 0,
):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    r = tl.program_id(2)
    g = r // LP
    i = r % LP
    q_start = tl.load(qo_indptr + b).to(tl.int32)
    ext_len = tl.load(qo_indptr + b + 1).to(tl.int32) - q_start
    if T2:
        if (g >= GROUP) | (i >= ext_len):
            return
    s = tl.arange(0, SPLITS)
    d = tl.arange(0, D)
    # KVH (constexpr) instead of num_programs(1): the partial addresses need no kernarg load
    base = ((b * KVH + kvh) * SPLITS + s).to(tl.int64) * BM + r
    if T2:
        # The live splits (those holding keys) in tiles of CB splits. First tile: loaded before
        # the live splits are known (the same loads as t1sc, no dependent hop through kv_indptr;
        # dead splits hold stale data and are selected away). A request with <= CB live splits is
        # that one tile, the same reduction as t1sc; a long one loops over the rest.
        sc = tl.arange(0, CB)
        rows0 = (
            _la_t2_part(
                b, kvh, sc, tl.num_programs(0), tl.num_programs(1), SPLITS, S_BASE
            )
            * BM
            + r
        )
        lse0 = tl.load(Mid_L + rows0)
        part0 = tl.load(Mid_O + rows0[:, None] * D + d[None, :])
        prefix = (tl.load(kv_indptr + b + 1) - tl.load(kv_indptr + b)).to(tl.int32)
        nsplit, chunk = _la_t2_geometry(prefix, SPLITS, S_BASE, TARGET, MIN_CHUNK)
        lv0 = (sc == 0) | (sc * chunk < prefix)
        lse0 = tl.where(lv0, lse0, float("-inf"))
        part0 = tl.where(lv0[:, None], part0, 0.0)
        m = tl.max(lse0, 0)
        for t0 in range(CB, nsplit, CB):
            lv = (t0 + sc) * chunk < prefix
            m = tl.maximum(
                m,
                tl.max(
                    tl.load(
                        Mid_L
                        + _la_t2_part(
                            b,
                            kvh,
                            t0 + sc,
                            tl.num_programs(0),
                            tl.num_programs(1),
                            SPLITS,
                            S_BASE,
                        )
                        * BM
                        + r,
                        lv,
                        other=float("-inf"),
                    ),
                    0,
                ),
            )
        w0 = tl.exp2(lse0 - m)
        o = tl.sum(part0 * w0[:, None], 0)
        wsum = tl.sum(w0, 0)
        for t0 in range(CB, nsplit, CB):
            lv = (t0 + sc) * chunk < prefix
            bs_ = (
                _la_t2_part(
                    b,
                    kvh,
                    t0 + sc,
                    tl.num_programs(0),
                    tl.num_programs(1),
                    SPLITS,
                    S_BASE,
                )
                * BM
                + r
            )
            w = tl.exp2(tl.load(Mid_L + bs_, lv, other=float("-inf")) - m)
            part = tl.load(
                Mid_O + bs_[:, None] * D + d[None, :], lv[:, None], other=0.0
            )
            o += tl.sum(part * w[:, None], 0)
            wsum += tl.sum(w, 0)
        o = o / wsum
    else:
        # The partials are loaded bounded only by the launch's split count (constexpr), so they issue together
        # with the indptr loads (one hop, not indptr -> partials); dead splits' stale data is selected away.
        sl = s < NSPLIT
        lse_raw = tl.load(Mid_L + base, sl, other=float("-inf"))
        part_raw = tl.load(
            Mid_O + base[:, None] * D + d[None, :], sl[:, None], other=0.0
        )
        prefix = (tl.load(kv_indptr + b + 1) - tl.load(kv_indptr + b)).to(tl.int32)
        ws = tl.maximum(prefix - WINDOW, 0) // BN * BN
        chunk = tl.maximum(
            tl.cdiv(tl.cdiv(prefix - ws, NSPLIT - 1), MIN_CHUNK) * MIN_CHUNK, MIN_CHUNK
        )
        lv = (s == 0) | (sl & (ws + (s - 1) * chunk < prefix))
        lse = tl.where(lv, lse_raw, float("-inf"))
        m = tl.max(lse, 0)
        w = tl.exp2(lse - m)
        wsum = tl.sum(w, 0)
        o = tl.sum(tl.where(lv[:, None], part_raw, 0.0) * w[:, None], 0) * (1.0 / wsum)
    valid = (g < GROUP) & (i < ext_len)
    row = (q_start + i).to(tl.int64)
    h = kvh * GROUP + g
    lse_out = (
        m + tl.log2(wsum)
    ) * 0.6931471805599453  # * ln 2 (= / log2 e) without a division
    tl.store(
        O + row * stride_ot + h * stride_oh + d, o.to(O.dtype.element_ty), mask=valid
    )
    tl.store(LSE + row * stride_lt + h, lse_out, mask=valid)
    if GATE_SINK:
        # gate_sink's _gate_sink_kernel on the stored output: o * sigmoid(gate) *
        # sigmoid(lse - sink), from o rounded to O's dtype.
        x = o.to(O.dtype.element_ty).to(tl.float32)
        gate = tl.load(Gate + row * stride_gt + h * D + d, mask=valid, other=0.0).to(
            tl.float32
        )
        sink = tl.load(Sink + row * stride_st + h, mask=valid, other=0.0).to(tl.float32)
        result = x * _la_sigmoid(gate)
        result = result * _la_sigmoid(lse_out - sink)
        tl.store(
            Y + row * stride_yt + h * D + d, result.to(Y.dtype.element_ty), mask=valid
        )


@triton.jit
def _la_rel_verify_one(
    # first: what the first hops need, so it lands in the preloaded kernarg SGPRs (no kernarg s_load hop before the
    # indptr loads)
    qo_indptr,
    kv_indptr,
    kv_indices,
    Bias,
    Q,
    K_Buf,
    V_Buf,
    stride_bt,
    stride_bh,
    K_Ext,
    V_Ext,
    Mid_O,
    Mid_L,
    scale_log2,
    stride_qt,
    stride_qh,
    stride_kt_ext,
    stride_kh_ext,
    stride_vt_ext,
    stride_vh_ext,
    stride_kp,
    stride_kt,
    stride_kh,
    stride_vp,
    stride_vt,
    stride_vh,
    GROUP: tl.constexpr,
    LP: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    EXTENT: tl.constexpr,
    WINDOW: tl.constexpr,
    SPLITS: tl.constexpr,
    MIN_CHUNK: tl.constexpr,
    CAUSAL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    KVH: tl.constexpr = 0,
):
    """_la_rel_verify_split when every program holds exactly one BN-key tile (the launch guarantees chunk == BN and
    LP <= BN): program 0 = the extend's own keys, program s > 0 = prefix tile ws + (s - 1) * BN. Straight-line:
    the tile's kv_indices, rel-bias gather and Q are issued in one hop, then the K/V gathers, one softmax."""
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    # Both indptr pairs in one scalar hop: the qo_indptr loads are issued before the dead-split exit (which tests
    # them too, so they are not sunk below it) instead of in a second serialized hop after it.
    q_start = tl.load(qo_indptr + b).to(tl.int32)
    q_end = tl.load(qo_indptr + b + 1).to(tl.int32)
    kv_start = tl.load(kv_indptr + b).to(tl.int32)
    prefix = tl.load(kv_indptr + b + 1).to(tl.int32) - kv_start
    ext_len = q_end - q_start
    ws = tl.maximum(prefix - WINDOW, 0) // BN * BN
    s0 = ws + (split - 1) * BN
    # (the stride terms are never true (strides are non-negative); testing them here keeps their kernarg s_loads in the indptr hop instead of
    # a serialized kernarg hop after the exit)
    if (
        ((split > 0) & (s0 >= prefix))
        | (ext_len < 0)
        | ((stride_bt | stride_bh | stride_qt) < 0)
    ):
        return  # no key in this split: nothing written, the combine masks it

    r = tl.arange(0, BM)
    g = r // LP
    i = r % LP
    m_mask = (g < GROUP) & (i < ext_len)
    h = kvh * GROUP + g
    q_rows = (q_start + i).to(tl.int64)
    d = tl.arange(0, D)
    bias_base = Bias + q_rows[:, None] * stride_bt + h[:, None] * stride_bh
    if split == 0:
        offs = tl.arange(0, BN)
        nm = offs < ext_len
        dist = i[:, None] - offs[None, :]
        mask = m_mask[:, None] & nm[None, :]
        if CAUSAL:
            mask &= dist >= 0
        if WINDOW >= 0:
            mask &= dist <= WINDOW
        bias = tl.load(
            bias_base + dist, mask & (dist >= 0) & (dist < EXTENT), other=0.0
        )
        q = tl.load(
            Q + q_rows[:, None] * stride_qt + h[:, None] * stride_qh + d[None, :],
            m_mask[:, None],
            other=0.0,
        )
        rows = (q_start + offs).to(tl.int64)
        k = tl.load(
            K_Ext + rows[None, :] * stride_kt_ext + kvh * stride_kh_ext + d[:, None],
            nm[None, :],
            other=0.0,
        )
        v = tl.load(
            V_Ext + rows[:, None] * stride_vt_ext + kvh * stride_vh_ext + d[None, :],
            nm[:, None],
            other=0.0,
        )
    else:
        offs = s0 + tl.arange(0, BN)
        nm = offs < prefix
        loc = tl.load(kv_indices + kv_start + offs, nm, other=0)
        dist = (prefix + i)[:, None] - offs[None, :]
        mask = m_mask[:, None] & nm[None, :]
        if WINDOW >= 0:
            mask &= dist <= WINDOW
        bias = tl.load(bias_base + dist, mask & (dist < EXTENT), other=0.0)
        q = tl.load(
            Q + q_rows[:, None] * stride_qt + h[:, None] * stride_qh + d[None, :],
            m_mask[:, None],
            other=0.0,
        )
        page, slot = loc // PAGE, loc % PAGE
        k = tl.load(
            K_Buf
            + page[None, :] * stride_kp
            + slot[None, :] * stride_kt
            + kvh * stride_kh
            + d[:, None],
            nm[None, :],
            other=0.0,
        )
        v = tl.load(
            V_Buf
            + page[:, None] * stride_vp
            + slot[:, None] * stride_vt
            + kvh * stride_vh
            + d[None, :],
            nm[:, None],
            other=0.0,
        )
    # the bias is the dot's accumulator init: its layout conversion must complete before the first QK MFMA, so it
    # is done while K is still in flight instead of after the QK MFMAs (on the K-arrival critical path)
    qk = tl.dot(q, k, bias.to(tl.float32) * (_LA_LOG2E_C / scale_log2)) * scale_log2
    qk = tl.where(mask, qk, float("-inf"))
    m_i = tl.max(qk, 1)
    m_ref = tl.where(m_i == float("-inf"), 0.0, m_i)
    p = tl.exp2(qk - m_ref[:, None])
    l_i = tl.sum(p, 1)
    acc = tl.dot(p.to(v.dtype), v)
    base = ((b * KVH + kvh) * SPLITS + split).to(tl.int64) * BM
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    # rows >= GROUP * LP (BM padding) are never read by the combine (its grid is GROUP * LP rows): not stored
    live = r < GROUP * LP
    # one reciprocal per row, then a multiply per element (instead of a full division per element)
    inv_l = 1.0 / l_safe
    # write-through (sc0 sc1): the partials stream out during the kernel instead of in the end-of-kernel L2 writeback
    # the combine waits on (launch r4; nt stores did not do it)
    tl.store(
        Mid_O + (base + r)[:, None] * D + d[None, :],
        acc * inv_l[:, None],
        mask=live[:, None],
        cache_modifier=".wt",
    )
    tl.store(
        Mid_L + base + r,
        tl.where(l_i == 0.0, float("-inf"), m_i + tl.log2(l_safe)),
        mask=live,
        cache_modifier=".wt",
    )


_LA_VERIFY_MIN_CHUNK = 32


@triton.jit
def _la_t2_geometry(
    prefix,
    SPLITS: tl.constexpr,
    S_BASE: tl.constexpr,
    TARGET: tl.constexpr,
    MIN_CHUNK: tl.constexpr,
):
    """(splits, keys per split) of a request. t1sc: S_BASE splits for every request. attn-t2: S_BASE up
    to prefix = S_BASE * TARGET keys, then the split count doubles each time the prefix passes
    another doubling, up to SPLITS (the count the partial buffers are sized for). Short requests
    keep the t1sc partition exactly. Powers of two, so the chunk is shifts and no division."""
    nsplit = S_BASE
    shift = S_BASE.bit_length() - 1
    for k in tl.static_range(8):
        if (S_BASE << (k + 1)) <= SPLITS:
            big = prefix > (S_BASE << k) * TARGET
            nsplit = tl.where(big, nsplit * 2, nsplit)
            shift = tl.where(big, shift + 1, shift)
    per = (prefix + nsplit - 1) >> shift
    chunk = tl.maximum((per + MIN_CHUNK - 1) // MIN_CHUNK * MIN_CHUNK, MIN_CHUNK)
    return nsplit, chunk


@triton.jit
def _la_t2_part(b, kvh, split, nb, nkv, SPLITS: tl.constexpr, S_BASE: tl.constexpr):
    """Index (in BM rows) of a request's partial. The first S_BASE splits of all requests are one
    dense request-major block, exactly t1sc's layout (short requests touch nothing else); the extra
    splits of a long request follow in a second block, request-major again."""
    req = (b * nkv + kvh).to(tl.int64)
    lo = req * S_BASE + split
    hi = (nb * nkv).to(tl.int64) * S_BASE + req * (SPLITS - S_BASE) + (split - S_BASE)
    return tl.where(split < S_BASE, lo, hi)


_LA_CU_COUNT = {}


def _la_rel_verify_attention(
    q,
    k_ext,
    v_ext,
    k_buf,
    v_buf,
    rel_bias,
    o,
    lse,
    qo_indptr,
    kv_indptr,
    kv_indices,
    max_extend_len,
    sm_scale,
    *,
    window=-1,
    page_size=1,
    causal=True,
    gate_sink=None,
):
    """Split-KV verify attention over the window, all query heads of a KV head in one tile. The grid is fixed by the
    batch and max_extend_len (graph-safe); splits beyond a request's keys exit or write an empty partial.
    gate_sink=(gate, sinks, y) also writes gate_sink(o, gate, lse, sinks) into y (tokens, heads * d) from the same
    reduction. Local layers only (window >= 0), causal."""
    assert window >= 0 and causal, (
        "LA covers local-layer (sliding-window) causal verify only"
    )
    tokens, heads, d = q.shape
    kv_heads = k_ext.shape[1]
    group = heads // kv_heads
    lp = triton.next_power_of_2(max_extend_len)
    bm = max(16, triton.next_power_of_2(group * lp))
    batch = qo_indptr.shape[0] - 1
    # The served t1sc launch for local layers: 16 splits per request (the same key partition as 32 for windows of
    # <= 1024 keys), 32-key tiles, 16x16 MFMA, 2-wave combine.
    # one extend program + enough block_n-key prefix programs to cover the window (<= window + block_n - 1 keys).
    # 16-key programs (shorter per-program walk) while the grid fits well inside one round of workgroup slots;
    # 32-key programs (half the programs) for larger batches.
    cus = _LA_CU_COUNT.get(q.device)
    if cus is None:
        try:
            cus = torch.cuda.get_device_properties(q.device).multi_processor_count
        except Exception:  # no device (compile-only)
            cus = 256
        _LA_CU_COUNT[q.device] = cus
    # 32-key programs for every batch: measured faster than 16-key programs at b1/b2 too (66 programs, a 128-split
    # combine at 113 VGPR / 4 waves) once each program is one straight-line tile
    block_n = 32
    nsplit = min(triton.cdiv(window + block_n - 1, block_n), 2048 // block_n - 1) + 1
    splits = triton.next_power_of_2(nsplit)
    split_kw = {"matrix_instr_nonkdim": 16}
    comb_kw = {"num_warps": 2}
    t2_kw, t2_comb = {}, {}
    kb = k_buf.view(-1, page_size, kv_heads, d)
    vb = v_buf.view(-1, page_size, kv_heads, d)
    mid_o = torch.empty(
        (batch, kv_heads, splits, bm, d), dtype=torch.float32, device=q.device
    )
    mid_l = torch.empty(
        (batch, kv_heads, splits, bm), dtype=torch.float32, device=q.device
    )
    # Every prefix program holds exactly one block_n-key tile when the split count is not capped (chunk == block_n,
    # see the chunk formula), and the extend's own keys are one tile when lp <= block_n: take the straight-line kernel.
    one = (
        triton.cdiv(window + block_n - 1, block_n) <= 2048 // block_n - 1
        and lp <= block_n
    )
    if one:
        _la_rel_verify_one[(batch, kv_heads, nsplit)](
            qo_indptr, kv_indptr, kv_indices, rel_bias, q, kb, vb, rel_bias.stride(0), rel_bias.stride(1),
            k_ext, v_ext, mid_o, mid_l,
            sm_scale * _LA_LOG2E,
            q.stride(0), q.stride(1),
            k_ext.stride(0), k_ext.stride(1), v_ext.stride(0), v_ext.stride(1),
            kb.stride(0), kb.stride(1), kb.stride(2), vb.stride(0), vb.stride(1), vb.stride(2),
            group, lp, d, page_size, rel_bias.shape[-1], window,
            splits, block_n, causal, bm, block_n,
            KVH=kv_heads, num_warps=4, **split_kw,
        )  # fmt: skip
    else:
        _la_rel_verify_split[(batch, kv_heads, nsplit)](
        q, k_ext, v_ext, kb, vb, rel_bias, mid_o, mid_l,
        qo_indptr, kv_indptr, kv_indices,
        sm_scale * _LA_LOG2E,
        q.stride(0), q.stride(1),
        k_ext.stride(0), k_ext.stride(1), v_ext.stride(0), v_ext.stride(1),
        kb.stride(0), kb.stride(1), kb.stride(2), vb.stride(0), vb.stride(1), vb.stride(2),
        rel_bias.stride(0), rel_bias.stride(1),
        group, lp, d, page_size, rel_bias.shape[-1], window,
        splits, block_n, causal, bm, block_n,
        num_warps=4, **split_kw, **t2_kw,
    )  # fmt: skip
    epilogue = {}
    if gate_sink is not None:
        gate, sinks, y = gate_sink
        assert gate.stride(-1) == 1 and sinks.stride(-1) == 1 and y.stride(-1) == 1
        epilogue = dict(
            Gate=gate, Sink=sinks, Y=y, stride_gt=gate.stride(0),
            stride_st=sinks.stride(0), stride_yt=y.stride(0), GATE_SINK=True,
        )  # fmt: skip
    _la_rel_verify_combine[(batch, kv_heads, group * lp)](
        kv_indptr, qo_indptr, mid_l, mid_o, o, lse,
        o.stride(0), o.stride(1), lse.stride(0),
        group, lp, d, splits, bm, **epilogue, **t2_comb, **comb_kw,
        MIN_CHUNK=block_n, KVH=kv_heads, WINDOW=window, BN=block_n, NSPLIT=nsplit,
    )  # fmt: skip
    return o, lse
