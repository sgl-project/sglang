"""Exact paged attention of the int_exact recipe (quantization="int_exact").

Keys and values live in an int8 cache with fp32 scales per token and KV head
(kvcache.int_exact_store). Each query row is quantized the same way inside the kernel; QK^T
and P.V are int8 dot products with int32 sums; the softmax uses a portable exp and int8
weights (scale 127) with the value scales folded in; two passes over the keys (row
statistics, then the integer sums), no online rescaling. The keys may be split across
programs: max and integer sums do not depend on the order. A query's output therefore
depends only on its own prefix: not on the batch, the chunking of its prefill, the split or
the device.

Coverage: causal decoder attention over a paged cache (GQA / MHA, head_dim a power of two),
sliding windows and attention sinks; CUDA and ROCm. The fused decode epilogue with more
than one split orders its atomics with an AMD instruction and runs on ROCm only; elsewhere
decode takes the two-kernel epilogue, which gives the same bits.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import div_rn, exp_portable
from sglang.kernels.ops.gemm.int_exact_gemm import _after

# Measured on MI350X: prefill is fastest with 128-row tiles (128 / G tokens x G heads),
# 32-key blocks, 4 warps and up to ~8 programs per CU; decode with 128-key blocks, 2 warps
# and ~4 programs per CU.
_TARGET_PROGRAMS = 2048
_DECODE_TARGET_PROGRAMS, _DECODE_BLOCK_KEYS, _DECODE_WARPS = 1024, 128, 2
# The fused decode epilogue pays off with one split, and with up to 8 splits of tiles up
# to 2,048 sums; beyond that the last split's serial atomics cost more than they save.
_FUSE_MAX_SPLITS, _FUSE_MAX_TILE = 8, 2048


def decode_workspace_sizes(
    rows: int, head_dim: int, cells: int
) -> Tuple[int, int, int]:
    """int32 elements of the decode workspace (NUM, DEN, CNT) for rows = tokens * heads and
    cells = requests * KV heads."""
    return rows * head_dim, rows, cells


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
    CNT=None,
    FUSE: tl.constexpr = False,
):
    """One split of the keys of one (query block, request, KV head).

    Pass 0 writes the split's row maxima (logit, value scale) to M_ / SM_ [NS, T * H].
    Pass 1 takes the maxima over all splits and adds the split's int32 numerator and
    denominator to NUM [T * H, D] / DEN [T * H] atomically. NS is a run-time argument (it
    follows the batch shape); NSC = NS unrolls the loop over splits for decode, 0 for
    prefill. WIN > 0: a key is visible only if qpos - kpos < WIN. HAS_SINK: the head's sink
    logit joins the row maximum, and round(127 * exp(max(sink - m, -30))) joins the
    denominator once (split 0). FUSE (decode): pass 1 also writes O, directly with one
    split, else through the zeroed workspace NUM / DEN / CNT, which the split finishing
    last takes back out (leaving it zero)."""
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
        num = tl.zeros([BT * GP, D], tl.int32)
        den = tl.zeros([BT * GP], tl.int32)
    for s0 in range(lo, hi, BS):
        rs = s0 + tl.arange(0, BS)
        kmask = rs < hi
        slot = tl.load(REQ_TO_TOKEN + ridx * stride_r2t + rs, mask=kmask, other=0).to(
            tl.int64
        )
        k8 = tl.load(
            KB + slot[:, None] * stride_kb + kvh * D + rd[None, :],
            mask=kmask[:, None],
            other=0,
        )
        sk = tl.load(KS + slot * KV + kvh, mask=kmask, other=1.0)
        s = tl.dot(q8, tl.trans(k8), out_dtype=tl.int32)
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
            # A block whose every score is below its row's maximum by more than 6 adds
            # nothing: exp(-6) * 127 < 0.32 rounds every weight there to 0.
            if tl.max(tl.where(tmask, tl.max(l, 1) - m, -1e30), 0) >= -6.0:
                p = tl.where(vis, exp_portable(tl.maximum(l - m[:, None], -30.0)), 0.0)
                P = ((p * 127.0 + 12582912.0) - 12582912.0).to(tl.int32)
                den += tl.sum(P, 1)
                ratio = div_rn(sv[None, :], tl.where(valid, smax, 1.0)[:, None])
                w = (((p * ratio) * 127.0 + 12582912.0) - 12582912.0).to(tl.int8)
                v8 = tl.load(
                    VB + slot[:, None] * stride_vb + kvh * D + rd[None, :],
                    mask=kmask[:, None],
                    other=0,
                )
                num += tl.dot(w, v8, out_dtype=tl.int32)
    if PASS == 0:
        tl.store(M_ + sp * TH + srow, m, mask=tmask)
        tl.store(
            SM_ + sp * TH + srow,
            tl.reshape(tl.broadcast_to(smax_t[:, None], [BT, GP]), [BT * GP]),
            mask=tmask,
        )
    else:
        if HAS_SINK:
            ps = (
                ((exp_portable(tl.maximum(snk - m, -30.0)) * 127.0) + 12582912.0)
                - 12582912.0
            ).to(tl.int32)
            den += tl.where(sp == 0, ps, 0)
        if FUSE:
            smax_o = tl.where(valid, smax, 1.0)
            if NSC == 1:
                omask = tmask
            else:
                nptr = NUM + srow[:, None] * D + rd[None, :]
                old = tl.atomic_add(nptr, num, mask=tmask[:, None], sem="relaxed")
                oldd = tl.atomic_add(DEN + srow, den, mask=tmask, sem="relaxed")
                # depends on every returned value
                dep = tl.zeros([1], tl.int32) + tl.sum(tl.sum(old, 1) + oldd, 0)
                cptr = CNT + bkv + tl.arange(0, 1)
                cnt = tl.atomic_add(cptr, _after(dep), sem="relaxed")
                last = tl.max(cnt, 0) == NSC - 1
                omask = tmask & last
                num = tl.atomic_add(
                    nptr, tl.zeros_like(num), mask=omask[:, None], sem="relaxed"
                )
                den = tl.atomic_add(
                    DEN + srow, tl.zeros_like(den), mask=omask, sem="relaxed"
                )
                tl.atomic_add(nptr, -num, mask=omask[:, None], sem="relaxed")
                tl.atomic_add(DEN + srow, -den, mask=omask, sem="relaxed")
                tl.atomic_add(
                    cptr,
                    tl.full([1], -NSC, tl.int32),
                    mask=cnt == NSC - 1,
                    sem="relaxed",
                )
            o = div_rn(
                num.to(tl.float32) * smax_o[:, None], den.to(tl.float32)[:, None]
            )
            tl.store(
                O + srow[:, None] * D + rd[None, :],
                o.to(O.dtype.element_ty),
                mask=omask[:, None],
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
def _int_exact_attn_out(
    NUM, DEN, SM_, O, TH, NS, D: tl.constexpr, NSC: tl.constexpr, CLEAR: tl.constexpr
):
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
    if CLEAR:  # a persistent workspace: left zero for the next call
        tl.store(NUM + row * D + rd, tl.zeros([D], tl.int32))
        tl.store(DEN + row, 0)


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
    decode_workspace: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Exact attention of the query rows q [tokens, H * D] into o [tokens, H * D].

    k8 / v8 [slots, KV, D] int8 with k_scale / v_scale [slots, KV] fp32; the per-request
    tensors (seq_lens, q_start, q_lens) are int32; seq_lens counts keys including the
    queries. sinks [H] or None; window > 0: keys with qpos - kpos < window are visible.
    decode_workspace (decode only): zeroed int32 (NUM, DEN, CNT) of at least
    decode_workspace_sizes(...) elements, left zero; without it decode zero-fills its sums
    each call. The split count follows only the batch shape (fixed under CUDA graphs) and
    does not change the result."""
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
    ws = decode_workspace if decode else None
    fuse = decode and (
        NS == 1
        or (
            torch.version.hip is not None
            and ws is not None
            and NS <= _FUSE_MAX_SPLITS
            and BT * GP * D <= _FUSE_MAX_TILE
        )
    )
    clear = False
    if fuse and NS > 1:
        num, den, cnt = ws
    elif fuse:  # one split: the sums stay in the program
        num = den = cnt = mm
    elif ws is not None:  # cleared again by _int_exact_attn_out
        num, den, cnt = ws[0], ws[1], mm
        clear = True
    else:
        num = torch.zeros(T * H, D, dtype=torch.int32, device=q.device)
        den = torch.zeros(T * H, dtype=torch.int32, device=q.device)
        cnt = mm
    for buf in (k8, v8):
        assert buf.stride(2) == 1 and (KV == 1 or buf.stride(1) == D), (
            "int_exact: each slot's heads must be contiguous"
        )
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
    _int_exact_attn_kernel[(nqb, B * KV, NS)](*args, *rest, BT=BT, BS=BS, PASS=0, **kw)
    if fuse:
        _int_exact_attn_kernel[(nqb, B * KV, NS)](
            *args, *rest, BT=BT, BS=BS, PASS=1, O=o, CNT=cnt, FUSE=True, **kw
        )
        return o
    # Prefill pass 1 (exp, roundings, a second product) is fastest with 64-row tiles and
    # 16-key blocks; the passes meet only through per-row maxima, so each takes its tile.
    BT1, BS1 = (BT, BS) if decode else (max(1, 64 // GP), 16)
    _int_exact_attn_kernel[(triton.cdiv(max_qlen, BT1), B * KV, NS)](
        *args, *rest, BT=BT1, BS=BS1, PASS=1, **kw
    )
    _int_exact_attn_out[(T * H,)](
        num, den, sm, o, T * H, NS, D=D, NSC=NSC, CLEAR=clear, enable_fp_fusion=False
    )
    return o
