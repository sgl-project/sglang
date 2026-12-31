"""Exact paged attention of the int_exact recipe (quantization="int_exact").

Keys (12-bit codes in two int8 planes) and values (int8) live in a cache with fp32 scales
per token and KV head (kvcache.int_exact_store). Each query row is quantized to int8 inside
the kernel; QK^T and P.V are int8 dot products per plane with exact integer sums; the softmax
uses a portable exp and 14-bit weights in two int8 planes, with the value scales folded in; two passes over the keys (row
statistics, then the integer sums), no online rescaling. The keys may be split across
programs: max and integer sums do not depend on the order. A query's output therefore
depends only on its own prefix: not on the batch, the chunking of its prefill, the split or
the device.

Coverage: causal decoder attention over a paged cache (GQA / MHA, head_dim a power of two),
sliding windows and attention sinks; ROCm (CUDA not yet verified).
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import div_rn, exp_portable

# Measured on MI350X: prefill is fastest with 128-row tiles (128 / G tokens x G heads),
# 32-key blocks, 4 warps and up to ~8 programs per CU; decode with 128-key blocks, 2 warps
# and ~4 programs per CU.
_TARGET_PROGRAMS = 2048
_DECODE_TARGET_PROGRAMS, _DECODE_BLOCK_KEYS, _DECODE_WARPS = 1024, 128, 2

# Softmax weights are round(_WEIGHT_QMAX * p) = 128 * hi + lo, both planes in [0, 127].
_WEIGHT_QMAX = tl.constexpr(16383.0)
# exp(-11) * 16383 < 0.28: a score this far below its row's maximum has weight 0.
_ZERO_WEIGHT_SCORE = tl.constexpr(-11.0)


@triton.jit
def _q8(x):
    """Per-row int8 quantization of an [R, D] fp32 tile: (int8 codes, fp32 scales)."""
    x = tl.where(tl.abs(x) < 1.1754943508222875e-38, 0.0, x)
    amax = tl.max(tl.abs(x), 1)
    s = tl.maximum(
        tl.where(amax > 0, div_rn(amax, 127.0 + tl.zeros_like(amax)), 1.0),
        1.1754943508222875e-38,
    )
    q = tl.minimum(
        tl.maximum((div_rn(x, s[:, None]) + 12582912.0) - 12582912.0, -127.0), 127.0
    )
    return q.to(tl.int8), s


@triton.jit
def _int_exact_attn_kernel(
    Q,
    KB,
    VB,
    KS,
    VS,
    M_,
    SM_,
    NUM,
    DEN,
    REQ_TO_TOKEN,
    REQ_IDX,
    SEQ_LENS,
    Q_START,
    Q_LENS,
    scale,
    stride_q,
    stride_kb,
    stride_vb,
    stride_kh,
    stride_vh,
    stride_r2t,
    KV,
    TH,
    SINK,
    WIN,
    NS,
    G: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    PASS: tl.constexpr,
    GP: tl.constexpr,
    NSC: tl.constexpr,
    HAS_SINK: tl.constexpr,
    O=None,
    ZERO_SUMS: tl.constexpr = False,
    FUSE: tl.constexpr = False,
):
    """One split of the keys of one (query block, request, KV head).

    Pass 0 writes the split's row maxima (logit, value scale) to M_ / SM_ [NS, T * H].
    Pass 1 takes the maxima over all splits and adds the split's int64 numerator and
    denominator to NUM [T * H, D] / DEN [T * H] atomically. NS is a run-time argument (it
    follows the batch shape); NSC = NS unrolls the loop over splits for decode, 0 for
    prefill. WIN > 0: a key is visible only if qpos - kpos < WIN. HAS_SINK: the head's sink
    logit joins the row maximum, and its weight round(16383 * exp(max(sink - m, -30))) the
    denominator once (split 0). FUSE (decode with one split): pass 1 also writes O."""
    qb, bkv, sp = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b, kvh = bkv // KV, bkv % KV
    qlen = tl.load(Q_LENS + b)
    if qb * BT >= qlen:
        return
    seq_len = tl.load(SEQ_LENS + b)
    qstart = tl.load(Q_START + b)
    ridx = tl.load(REQ_IDX + b)
    prefix = seq_len - qlen
    H = KV * G
    r = tl.arange(0, BT * GP)  # GP: the head group padded to a power of two
    t = qb * BT + r // GP
    gi = r % GP
    valid = gi < G
    h = kvh * G + gi
    rd = tl.arange(0, D)
    tmask = (t < qlen) & valid
    qrow = (qstart + t).to(tl.int64)  # offsets of long prefills can pass 2^31
    q = tl.load(
        Q + qrow[:, None] * stride_q + h[:, None] * D + rd[None, :],
        mask=tmask[:, None],
        other=0.0,
    ).to(tl.float32)
    q8, sq = _q8(q)
    qpos = prefix + t
    qpos_t = prefix + qb * BT + tl.arange(0, BT)  # a token's G heads share visibility
    srow = qrow * H + h
    hi = tl.minimum(seq_len, prefix + qb * BT + BT)
    k_lo = tl.where(WIN > 0, tl.maximum(prefix + qb * BT - (WIN - 1), 0), 0)
    chunk = tl.cdiv(tl.cdiv(hi - k_lo, NS), BS) * BS
    lo = k_lo + sp * chunk
    hi = tl.minimum(hi, lo + chunk)
    if PASS == 0:
        m = tl.full([BT * GP], -1e30, tl.float32)
        smax_t = tl.zeros([BT], tl.float32)
    else:
        m = tl.load(M_ + srow, mask=tmask, other=0.0)
        smax = tl.load(SM_ + srow, mask=tmask, other=1.0)
        if NSC > 0:
            for j in tl.static_range(1, NSC):
                m = tl.maximum(m, tl.load(M_ + j * TH + srow, mask=tmask, other=0.0))
                smax = tl.maximum(
                    smax, tl.load(SM_ + j * TH + srow, mask=tmask, other=1.0)
                )
        else:
            for j in range(1, NS):
                m = tl.maximum(m, tl.load(M_ + j * TH + srow, mask=tmask, other=0.0))
                smax = tl.maximum(
                    smax, tl.load(SM_ + j * TH + srow, mask=tmask, other=1.0)
                )
        smax = tl.where(valid, smax, 0.0)  # padding rows must not raise the maximum
        if HAS_SINK:
            snk = tl.load(SINK + h, mask=valid, other=0.0).to(tl.float32)
            m = tl.maximum(m, snk)
        num = tl.zeros([BT * GP, D], tl.int64)
        den = tl.zeros([BT * GP], tl.int64)
    for s0 in range(lo, hi, BS):
        rs = s0 + tl.arange(0, BS)
        kmask = rs < hi
        slot = tl.load(REQ_TO_TOKEN + ridx * stride_r2t + rs, mask=kmask, other=0).to(
            tl.int64
        )
        key_row = KB + slot[:, None] * stride_kb + kvh * stride_kh + rd[None, :]
        k_hi = tl.load(key_row, mask=kmask[:, None], other=0)
        k_lo8 = tl.load(key_row + D, mask=kmask[:, None], other=0)
        sk = tl.load(KS + slot * KV + kvh, mask=kmask, other=1.0)
        s = tl.dot(q8, tl.trans(k_hi), out_dtype=tl.int32) * 32
        s += tl.dot(q8, tl.trans(k_lo8), out_dtype=tl.int32)
        l = ((s.to(tl.float32) * sq[:, None]) * sk[None, :]) * scale
        vis = (
            (rs[None, :] <= qpos[:, None])
            & kmask[None, :]
            & ((WIN == 0) | (qpos[:, None] - rs[None, :] < WIN))
        )
        l = tl.where(vis, l, -1e30)
        sv = tl.load(VS + slot * KV + kvh, mask=kmask, other=0.0)
        if PASS == 0:
            m = tl.maximum(m, tl.max(l, 1))
            vis_t = (
                (rs[None, :] <= qpos_t[:, None])
                & kmask[None, :]
                & ((WIN == 0) | (qpos_t[:, None] - rs[None, :] < WIN))
            )
            smax_t = tl.maximum(smax_t, tl.max(tl.where(vis_t, sv[None, :], 0.0), 1))
        else:
            # A block in which every weight rounds to 0 adds nothing.
            top = tl.max(tl.where(tmask, tl.max(l, 1) - m, -1e30), 0)
            if top >= _ZERO_WEIGHT_SCORE:
                p = tl.where(vis, exp_portable(tl.maximum(l - m[:, None], -30.0)), 0.0)
                P = ((p * _WEIGHT_QMAX + 12582912.0) - 12582912.0).to(tl.int32)
                den += tl.sum(P, 1).to(tl.int64)
                ratio = div_rn(sv[None, :], tl.where(valid, smax, 1.0)[:, None])
                w = ((p * ratio) * _WEIGHT_QMAX + 12582912.0) - 12582912.0
                w_hi = tl.floor(w / 128.0)
                w_lo = w - w_hi * 128.0
                v8 = tl.load(
                    VB + slot[:, None] * stride_vb + kvh * stride_vh + rd[None, :],
                    mask=kmask[:, None],
                    other=0,
                )
                # One product over both planes: twice the rows, the hi plane first.
                planes = tl.join(w_hi.to(tl.int8), w_lo.to(tl.int8))
                planes = tl.reshape(tl.permute(planes, [2, 0, 1]), [2 * BT * GP, BS])
                block = tl.reshape(
                    tl.dot(planes, v8, out_dtype=tl.int32), [2, BT * GP, D]
                )
                unit = tl.where(tl.arange(0, 2) == 0, 128, 1)
                num += tl.sum(block * unit[:, None, None], 0).to(tl.int64)
    if PASS == 0:
        if ZERO_SUMS:  # pass 1 is a later launch: this call's sums start at zero
            if sp == 0:
                tl.store(
                    NUM + srow[:, None] * D + rd[None, :],
                    tl.zeros([BT * GP, D], tl.int64),
                    mask=tmask[:, None],
                )
                tl.store(DEN + srow, tl.zeros([BT * GP], tl.int64), mask=tmask)
        tl.store(M_ + sp * TH + srow, m, mask=tmask)
        tl.store(
            SM_ + sp * TH + srow,
            tl.reshape(tl.broadcast_to(smax_t[:, None], [BT, GP]), [BT * GP]),
            mask=tmask,
        )
    else:
        if HAS_SINK:
            ps = (
                ((exp_portable(tl.maximum(snk - m, -30.0)) * _WEIGHT_QMAX) + 12582912.0)
                - 12582912.0
            ).to(tl.int64)
            den += tl.where(sp == 0, ps, 0)
        if FUSE:
            smax_o = tl.where(valid, smax, 1.0)
            o = div_rn(
                num.to(tl.float32) * smax_o[:, None], den.to(tl.float32)[:, None]
            )
            tl.store(
                O + srow[:, None] * D + rd[None, :],
                o.to(O.dtype.element_ty),
                mask=tmask[:, None],
            )
        else:
            tl.atomic_add(
                NUM + srow[:, None] * D + rd[None, :],
                num,
                mask=tmask[:, None],
                sem="relaxed",
            )
            tl.atomic_add(DEN + srow, den, mask=tmask, sem="relaxed")


@triton.jit
def _int_exact_attn_out(NUM, DEN, SM_, O, TH, NS, D: tl.constexpr, NSC: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)  # token * H + head
    rd = tl.arange(0, D)
    num = tl.load(NUM + row * D + rd)
    smax = tl.load(SM_ + row)
    if NSC > 0:
        for j in tl.static_range(1, NSC):
            smax = tl.maximum(smax, tl.load(SM_ + j * TH + row))
    else:
        for j in range(1, NS):
            smax = tl.maximum(smax, tl.load(SM_ + j * TH + row))
    o = div_rn(num.to(tl.float32) * smax, tl.load(DEN + row).to(tl.float32))
    tl.store(O + row * D + rd, o.to(O.dtype.element_ty))


def int_exact_paged_attention(
    q: torch.Tensor,
    k8: torch.Tensor,
    v8: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    o: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    q_start: torch.Tensor,
    q_lens: torch.Tensor,
    max_qlen: int,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    sinks: Optional[torch.Tensor] = None,
    window: int = 0,
) -> torch.Tensor:
    """Exact attention of the query rows q [tokens, H * D] into o [tokens, H * D].

    k8 [slots, KV, 2 D] (hi plane, then lo) and v8 [slots, KV, D] int8 (any slot and head
    stride) with k_scale / v_scale [slots, KV] fp32; the per-request
    tensors (seq_lens, q_start, q_lens) are int32; seq_lens counts keys including the
    queries. sinks [H] or None; window > 0: keys with qpos - kpos < window are visible.
    The split count follows only the batch shape (fixed under CUDA graphs) and does not
    change the result."""
    H, KV, D = num_heads, num_kv_heads, head_dim
    G = H // KV
    GP = triton.next_power_of_2(G)
    decode = max_qlen == 1
    BT = max(1, 16 // GP) if decode else (128 // GP if GP <= 128 else 1)
    T = q.shape[0]
    B = seq_lens.shape[0]
    nqb = triton.cdiv(max_qlen, BT)
    BS = _DECODE_BLOCK_KEYS if decode else 32
    nw = _DECODE_WARPS if decode else 4
    target = _DECODE_TARGET_PROGRAMS if decode else _TARGET_PROGRAMS
    NS = max(1, min(32, target // (nqb * B * KV)))
    if decode and window > 0:  # a window has at most cdiv(window, BS) key blocks
        NS = min(NS, triton.cdiv(window, BS))
    mm = torch.empty(NS, T * H, dtype=torch.float32, device=q.device)
    sm = torch.empty(NS, T * H, dtype=torch.float32, device=q.device)
    # One split: the sums stay in the program; more: summed atomically into zeroed buffers.
    fuse = decode and NS == 1
    if fuse:
        num = den = mm
    else:
        num = torch.empty(T * H, D, dtype=torch.int64, device=q.device)
        den = torch.empty(T * H, dtype=torch.int64, device=q.device)
    assert k8.stride(2) == 1 and v8.stride(2) == 1
    args = (q, k8, v8, k_scale, v_scale, mm, sm, num, den, req_to_token)
    rest = (
        req_pool_indices,
        seq_lens,
        q_start,
        q_lens,
        scale,
        q.stride(0),
        k8.stride(0),
        v8.stride(0),
        k8.stride(1),
        v8.stride(1),
        req_to_token.stride(0),
        KV,
        T * H,
        sinks if sinks is not None else q,
        window,
        NS,
    )
    NSC = NS if decode else 0
    kw = dict(
        G=G,
        D=D,
        GP=GP,
        NSC=NSC,
        HAS_SINK=sinks is not None,
        enable_fp_fusion=False,
        num_warps=nw,
        num_stages=1,
    )
    _int_exact_attn_kernel[(nqb, B * KV, NS)](
        *args, *rest, BT=BT, BS=BS, PASS=0, ZERO_SUMS=not fuse, **kw
    )
    if fuse:
        _int_exact_attn_kernel[(nqb, B * KV, NS)](
            *args, *rest, BT=BT, BS=BS, PASS=1, O=o, FUSE=True, **kw
        )
        return o
    # Prefill pass 1 (exp, roundings, a second product) is fastest with 64-row tiles and
    # 64-key blocks; the passes meet only through per-row maxima, so each takes its tile.
    # Any tile must give the same bits, but some compiled ones do not on gfx950 (e.g. 64 x 64
    # with one product per plane): check a new tile with test_long_prefill_equals_decode.
    BT1, BS1 = (BT, BS) if decode else (max(1, 64 // GP), 64)
    _int_exact_attn_kernel[(triton.cdiv(max_qlen, BT1), B * KV, NS)](
        *args, *rest, BT=BT1, BS=BS1, PASS=1, **kw
    )
    _int_exact_attn_out[(T * H,)](
        num, den, sm, o, T * H, NS, D=D, NSC=NSC, enable_fp_fusion=False
    )
    return o
