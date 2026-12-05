"""Unified HiDraft draft attention kernel for MHA/GQA drafters.

Supports all combinations via compile-time specialization:
  - ``RING_MODE=True``: reads picked far pages from the flat pooled GPU staging
    cache ``stage_k/v[far_slot, 64, KVH, D]`` and the recent run from the
    bounded GPU draft KV ring ``ring_k/v``.
  - ``RING_MODE=False``: reads both picked far pages and the recent run directly
    from the resident draft KV pool via ``req_to_token[r, pos]`` (zero staging
    or offloading required when ``offload=False``).
  - ``CAUSAL=False`` (parallel block drafters: DFlash2, DSpark, DFly) or
    ``CAUSAL=True`` (autoregressive/chain drafters: EAGLE-3, MTP, Standalone).
  - ``COMPACT_ROPE=True`` (re-rotates far pages in-register to compact
    positions right before the recent run for short-window / short-trained
    drafters) or ``COMPACT_ROPE=False`` (keeps absolute RoPE positions for
    full-context-trained drafters).

CUDA-graph capturable: fixed grid ``(bs, KVH, splits)``, zero host syncs.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

PAGE_SIZE = 64
LOG2E = 1.4426950408889634
_FP8_KV_DTYPE = (
    getattr(torch, "float8_e4m3fnuz", torch.float8_e4m3fn)
    if torch.version.hip is not None
    else torch.float8_e4m3fn
)


@triton.jit
def _online2(sc, v, m_i, l_i, acc):
    m_new = tl.maximum(m_i, tl.max(sc, 1))
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m_i - m_safe)
    p = tl.exp2(sc - m_safe[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, l_i, acc


@triton.jit
def _pick(vec, jj, k):
    return tl.sum(tl.where(jj == k, vec, 0), 0)


@triton.jit(
    do_not_specialize=[
        "window",
        "recent",
        "rpr",
        "sink",
        "maxpos",
        "fcap",
        "nslot",
        "ctx_lim",
        "branch_page_size",
        "branch_max_steps",
    ]
)
def _hidraft_attn_split_kernel(
    Q,
    KB,
    VB,
    RK,
    RV,
    SK,
    SV,
    R2T,
    POOL,
    N,
    BPOS,
    MINP,
    FN,
    FT,
    FP,
    FS,
    FSZ,
    FST,
    COS,
    SIN,
    MP,
    LP,
    AP,
    O,
    qk_scale,
    window,
    recent,
    rpr,
    sink,
    maxpos,
    fcap,
    nslot,
    ctx_lim,
    branch_page_size,
    branch_max_steps,
    sq_r,
    skb_r,
    svb_r,
    srk_r,
    srk_h,
    srv_r,
    srv_h,
    ssk_s,
    ssk_t,
    ssk_h,
    ssv_s,
    ssv_t,
    ssv_h,
    sr2t,
    sf_r,
    so_r,
    BLK: tl.constexpr,
    BLK_PAD: tl.constexpr,
    REP: tl.constexpr,
    QR_PAD: tl.constexpr,
    HD: tl.constexpr,
    BLOCK: tl.constexpr,
    FARP: tl.constexpr,
    RING_MODE: tl.constexpr,
    CAUSAL: tl.constexpr,
    COMPACT_ROPE: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
    BRANCH_MODE: tl.constexpr,
):
    b = tl.program_id(0)
    g = tl.program_id(1)
    sp = tl.program_id(2)
    KVH = tl.num_programs(1)
    SPLITS = tl.num_programs(2)
    HALF: tl.constexpr = HD // 2
    d = tl.arange(0, HD)
    dh = tl.arange(0, HALF)
    qi = tl.arange(0, QR_PAD)
    qmask = qi < BLK * REP
    t = qi // REP
    qrow = (b * BLK + t).to(tl.int64)
    qp = Q + qrow[:, None] * sq_r + (g * REP + qi % REP)[:, None] * HD
    q1 = tl.load(qp + dh[None, :], mask=qmask[:, None], other=0.0)
    q2 = tl.load(qp + HALF + dh[None, :], mask=qmask[:, None], other=0.0)
    m_i = tl.full([QR_PAD], float("-inf"), tl.float32)
    l_i = tl.zeros([QR_PAD], tl.float32)
    acc = tl.zeros([QR_PAD, HD], tl.float32)

    r = tl.load(POOL + b).to(tl.int64)
    n = tl.load(N + b).to(tl.int32)
    rkb = RK + g * srk_h
    rvb = RV + g * srv_h
    bstep = tl.maximum(tl.load(BPOS + b).to(tl.int32) - n, 0) if BRANCH_MODE else 0

    if sp == SPLITS - 1:
        tt = tl.arange(0, BLK_PAD)
        bm = tt < BLK
        if BRANCH_MODE:
            bvis = bm[None, :] & (tt[None, :] == t[:, None])
        elif CAUSAL:
            bvis = bm[None, :] & (tt[None, :] <= t[:, None])
        else:
            bvis = bm[None, :]
        brow = (b * BLK + tt).to(tl.int64)
        kbp = KB + brow[:, None] * skb_r + g * HD
        k1 = tl.load(kbp + dh[None, :], mask=bm[:, None], other=0.0).to(q1.dtype)
        k2 = tl.load(kbp + HALF + dh[None, :], mask=bm[:, None], other=0.0).to(q1.dtype)
        v = tl.load(VB + brow[:, None] * svb_r + g * HD + d[None, :], mask=bm[:, None], other=0.0).to(
            q1.dtype
        )
        sc = tl.dot(q1, tl.trans(k1)) + tl.dot(q2, tl.trans(k2))
        sc = tl.where(bvis, sc * qk_scale, float("-inf"))
        m_i, l_i, acc = _online2(sc, v, m_i, l_i, acc)
        if BRANCH_MODE:
            last_page = n % branch_page_size
            prefix_base = n - last_page
            num_new_pages = (
                last_page + branch_max_steps + branch_page_size - 1
            ) // branch_page_size
            bcol0 = prefix_base + tt * (num_new_pages * branch_page_size) + last_page
            for bj in range(0, bstep):
                bcol = bcol0 + bj
                bld = bm & (bcol >= 0) & (bcol < ctx_lim)
                btok = tl.load(R2T + r * sr2t + bcol, mask=bld, other=0).to(tl.int64)
                bkp = rkb + btok[:, None] * srk_r
                bk1 = tl.load(bkp + dh[None, :], mask=bld[:, None], other=0.0).to(q1.dtype)
                bk2 = tl.load(bkp + HALF + dh[None, :], mask=bld[:, None], other=0.0).to(q1.dtype)
                bv = tl.load(
                    rvb + btok[:, None] * srv_r + d[None, :], mask=bld[:, None], other=0.0
                ).to(q1.dtype)
                bsc = tl.dot(q1, tl.trans(bk1)) + tl.dot(q2, tl.trans(bk2))
                bsc = tl.where(bvis & bld[None, :], bsc * qk_scale, float("-inf"))
                m_i, l_i, acc = _online2(bsc, bv, m_i, l_i, acc)

    mpos = tl.load(MINP + r)
    fn = tl.minimum(tl.load(FN + r), fcap)
    fbase = r * sf_r
    jj = tl.arange(0, FARP)
    fm = jj < fn
    f_page = tl.load(FP + fbase + jj, mask=fm, other=0)
    f_size = tl.load(FSZ + fbase + jj, mask=fm, other=0)
    f_start = tl.load(FST + fbase + jj, mask=fm, other=0)
    if RING_MODE:
        f_slot = tl.minimum(tl.maximum(tl.load(FS + fbase + jj, mask=fm, other=0), 0), nslot - 1)
    nf = tl.maximum(fn, 0)
    ftok = tl.where(fn > 0, tl.load(FT + r), 0)
    run = tl.maximum(tl.where(fn > 0, recent, tl.minimum(n - mpos, window)), 0)
    c0 = n - run - ftok
    c_run = n - run
    if BRANCH_MODE:
        lim = tl.full([QR_PAD], n + bstep - window, tl.int32)
    else:
        lim = n + t - window
    units = nf + tl.cdiv(run, BLOCK)
    bps = tl.cdiv(units, SPLITS)
    lo = sp * bps
    hi = tl.minimum(lo + bps, units)
    i64 = tl.arange(0, 64)

    for k in range(lo, tl.minimum(hi, nf)):
        pg = _pick(f_page, jj, k)
        st = _pick(f_start, jj, k)
        sz = _pick(f_size, jj, k)
        ok = i64 < sz
        cpos = c0 + st + i64
        if RING_MODE:
            slot = _pick(f_slot, jj, k).to(tl.int64)
            rows = i64.to(tl.int64)
            kp = SK + slot * ssk_s + rows[:, None] * ssk_t + g * ssk_h
            f1 = tl.load(kp + dh[None, :], mask=ok[:, None], other=0.0)
            f2 = tl.load(kp + HALF + dh[None, :], mask=ok[:, None], other=0.0)
            v = tl.load(
                SV + slot * ssv_s + rows[:, None] * ssv_t + g * ssv_h + d[None, :],
                mask=ok[:, None],
                other=0.0,
            ).to(q1.dtype)
        else:
            opos = pg * 64 + i64
            ok = ok & (opos >= 0) & (opos < ctx_lim) & (opos < c_run)
            tok = tl.load(R2T + r * sr2t + opos, mask=ok, other=0).to(tl.int64)
            kp = rkb + tok[:, None] * srk_r
            f1 = tl.load(kp + dh[None, :], mask=ok[:, None], other=0.0)
            f2 = tl.load(kp + HALF + dh[None, :], mask=ok[:, None], other=0.0)
            v = tl.load(rvb + tok[:, None] * srv_r + d[None, :], mask=ok[:, None], other=0.0).to(
                q1.dtype
            )

        if COMPACT_ROPE:
            delta = c0 + st - pg * 64
            ad = tl.maximum(tl.minimum(tl.abs(delta), maxpos - 1), 0).to(tl.int64)
            c = tl.load(COS + ad * HALF + dh)[None, :]
            s = tl.load(SIN + ad * HALF + dh)[None, :]
            s = tl.where(delta < 0, -s, s)
            f1f = f1.to(tl.float32)
            f2f = f2.to(tl.float32)
            kr1 = (f1f * c - f2f * s).to(q1.dtype)
            kr2 = (f2f * c + f1f * s).to(q1.dtype)
            vis = ok[None, :] & (cpos[None, :] >= lim[:, None])
        else:
            kr1 = f1.to(q1.dtype)
            kr2 = f2.to(q1.dtype)
            vis = ok[None, :]

        sc = tl.dot(q1, tl.trans(kr1)) + tl.dot(q2, tl.trans(kr2))
        sc = tl.where(vis, sc * qk_scale, float("-inf"))
        m_i, l_i, acc = _online2(sc, v, m_i, l_i, acc)

    for j in range(tl.maximum(lo, nf) - nf, hi - nf):
        e = j * BLOCK + tl.arange(0, BLOCK)
        cpos = c_run + e
        ld = (e < run) & (cpos >= mpos)
        if RING_MODE:
            rr = (c_run + j * BLOCK - mpos) % rpr + tl.arange(0, BLOCK)
            rr = tl.where(rr >= rpr, rr - rpr, rr)
            tok = (sink + r * rpr + rr).to(tl.int64)
        else:
            ld = ld & (cpos < ctx_lim)
            tok = tl.load(R2T + r * sr2t + cpos, mask=ld, other=0).to(tl.int64)
        kp = rkb + tok[:, None] * srk_r
        k1 = tl.load(kp + dh[None, :], mask=ld[:, None], other=0.0).to(q1.dtype)
        k2 = tl.load(kp + HALF + dh[None, :], mask=ld[:, None], other=0.0).to(q1.dtype)
        v = tl.load(rvb + tok[:, None] * srv_r + d[None, :], mask=ld[:, None], other=0.0).to(
            q1.dtype
        )
        sc = tl.dot(q1, tl.trans(k1)) + tl.dot(q2, tl.trans(k2))
        sc = tl.where(ld[None, :] & (cpos[None, :] >= lim[:, None]), sc * qk_scale, float("-inf"))
        m_i, l_i, acc = _online2(sc, v, m_i, l_i, acc)

    if DIRECT_OUT:
        out_val = (acc / tl.where(qmask, l_i, 1.0)[:, None]).to(O.dtype.element_ty)
        tl.store(
            O + qrow[:, None] * so_r + (g * REP + qi % REP)[:, None] * HD + d[None, :],
            out_val,
            mask=qmask[:, None],
        )
    else:
        base = ((b * KVH + g) * SPLITS + sp).to(tl.int64) * QR_PAD + qi
        tl.store(MP + base, m_i)
        tl.store(LP + base, l_i)
        tl.store(AP + base[:, None] * HD + d[None, :], acc)


@triton.jit
def _hidraft_attn_combine_kernel(
    MP,
    LP,
    AP,
    O,
    so_r,
    nsplit,
    BLK: tl.constexpr,
    REP: tl.constexpr,
    REP_PAD: tl.constexpr,
    QR_PAD: tl.constexpr,
    HD: tl.constexpr,
    SP_PAD: tl.constexpr,
):
    row = tl.program_id(0)
    g = tl.program_id(1)
    KVH = tl.num_programs(1)
    b = row // BLK
    t = row % BLK
    hh = tl.arange(0, REP_PAD)
    ss = tl.arange(0, SP_PAD)
    d = tl.arange(0, HD)
    msk = (ss[:, None] < nsplit) & (hh[None, :] < REP)
    off = (b * KVH + g).to(tl.int64) * nsplit * QR_PAD + ss[:, None] * QR_PAD + t * REP + hh[None, :]
    m = tl.load(MP + off, mask=msk, other=float("-inf"))
    lsp = tl.load(LP + off, mask=msk, other=0.0)
    a = tl.load(AP + off[:, :, None] * HD + d[None, None, :], mask=msk[:, :, None], other=0.0)
    mx = tl.max(m, 0)
    w = tl.exp2(m - tl.where(mx == float("-inf"), 0.0, mx)[None, :])
    lsum = tl.sum(w * lsp, 0)
    out = tl.sum(w[:, :, None] * a, 0) / tl.where(hh < REP, lsum, 1.0)[:, None]
    tl.store(
        O + row.to(tl.int64) * so_r + (g * REP + hh)[:, None] * HD + d[None, :],
        out.to(O.dtype.element_ty),
        mask=(hh < REP)[:, None],
    )


_TABLES: dict = {}


def rope_tables(theta: float, head_dim: int, max_pos: int, device):
    """Build/cache fp32 cos/sin tables [max_pos, head_dim/2] from fp64 angles."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    key = ("theta", float(theta), int(head_dim), str(dev))
    t = _TABLES.get(key)
    if t is None or t[0].shape[0] < max_pos:
        inv = 1.0 / (
            float(theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=dev) / head_dim)
        )
        ang = torch.arange(max_pos, dtype=torch.float64, device=dev)[:, None] * inv.double()[None]
        t = _TABLES[key] = (ang.cos().float().contiguous(), ang.sin().float().contiguous())
    return t[0][:max_pos], t[1][:max_pos]


def rope_tables_from_module(rotary_emb, max_pos: int, device):
    """Build fp64-angle cos/sin tables matching an SGLang RotaryEmbedding module."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    if hasattr(rotary_emb, "cos_sin_cache") and rotary_emb.cos_sin_cache.shape[0] >= max_pos:
        half = int(rotary_emb.rotary_dim) // 2
        cache = rotary_emb.cos_sin_cache[:max_pos].to(device=dev, dtype=torch.float32)
        return cache[:, :half].contiguous(), cache[:, half : 2 * half].contiguous()
    if hasattr(rotary_emb, "_compute_inv_freq"):
        try:
            inv = rotary_emb._compute_inv_freq(rotary_emb.base)
        except TypeError:
            inv = rotary_emb._compute_inv_freq(getattr(rotary_emb, "scaling_factor", 1.0))
        inv = inv.to(device=dev, dtype=torch.float64)
        ang = torch.arange(max_pos, dtype=torch.float64, device=dev)[:, None] * inv[None]
        return ang.cos().float().contiguous(), ang.sin().float().contiguous()
    return rope_tables(float(rotary_emb.base), int(rotary_emb.rotary_dim), max_pos, dev)


def rope_shift(
    k: torch.Tensor, delta: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Reference NeoX RoPE shift by signed integer ``delta``."""
    D = k.shape[-1]
    ad = delta.abs().long()
    c = cos[ad].view(-1, *([1] * (k.dim() - 2)), D // 2)
    s = sin[ad].view(-1, *([1] * (k.dim() - 2)), D // 2) * torch.where(
        delta < 0, -1.0, 1.0
    ).view(-1, *([1] * (k.dim() - 1)))
    kf = k.float()
    k1, k2 = kf[..., : D // 2], kf[..., D // 2 :]
    return torch.cat([k1 * c - k2 * s, k2 * c + k1 * s], -1)


@functools.lru_cache(maxsize=None)
def _device_hw_info(device_index: int) -> tuple[int, int]:
    props = torch.cuda.get_device_properties(device_index)
    return int(props.multi_processor_count), int(props.major)


def _pow2_floor(x: int) -> int:
    return 1 << (max(1, int(x)).bit_length() - 1)


def default_config(bs: int, kvh: int, qr: int, device, head_dim: int = 128) -> dict:
    progs = bs * kvh
    dev = torch.device(device)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms, major = _device_hw_info(idx)
    splits = max(1, min(8, _pow2_floor(sms // max(1, progs))))
    if torch.version.hip is not None:
        stages = 1
    elif major >= 9:
        stages = 3 if head_dim <= 256 else 1
    else:
        stages = 2 if head_dim <= 128 else 1
    return dict(
        block=64,
        splits=splits,
        num_warps=4 if qr <= 64 else 8,
        num_stages=stages,
    )


def hidraft_attend(
    q: torch.Tensor,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    kv_k: torch.Tensor,
    kv_v: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    min_pos: torch.Tensor,
    far_n: torch.Tensor,
    far_tok: torch.Tensor,
    far_page: torch.Tensor,
    far_size: torch.Tensor,
    far_start: torch.Tensor,
    cos: Optional[torch.Tensor],
    sin: Optional[torch.Tensor],
    *,
    scale: float,
    window: int,
    recent: int,
    causal: bool = False,
    compact_rope: bool = True,
    # Ring + pooled stage mode (RING_MODE=True):
    stage_k: Optional[torch.Tensor] = None,
    stage_v: Optional[torch.Tensor] = None,
    far_slot: Optional[torch.Tensor] = None,
    rpr: int = 0,
    sink: int = 0,
    # Resident GPU pool mode (RING_MODE=False):
    req_to_token: Optional[torch.Tensor] = None,
    # EAGLE tree decode mode (BRANCH_MODE=True, topk > 1):
    branch_positions: Optional[torch.Tensor] = None,
    branch_page_size: int = 1,
    branch_max_steps: int = 1,
    out: Optional[torch.Tensor] = None,
    block: Optional[int] = None,
    splits: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
) -> torch.Tensor:
    """Unified HiDraft attention over ``[far pages][recent run][block]``."""
    bs = int(req_pool_indices.shape[0])
    if bs == 0:
        return q.new_empty(q.shape)
    ring_mode = stage_k is not None
    branch_mode = branch_positions is not None
    if ring_mode:
        assert not branch_mode, "branch_mode is only supported with resident req_to_token"
        assert stage_v is not None and far_slot is not None and rpr > 0
        nslot = stage_k.shape[0]
        ssk_s, ssk_t, ssk_h = stage_k.stride(0), stage_k.stride(1), stage_k.stride(2)
        ssv_s, ssv_t, ssv_h = stage_v.stride(0), stage_v.stride(1), stage_v.stride(2)
        r2t = req_pool_indices
        sr2t, ctx_lim = 0, 0
    else:
        assert req_to_token is not None and req_to_token.stride(1) == 1
        stage_k = stage_v = kv_k
        far_slot = far_page
        nslot = 1
        ssk_s = ssk_t = ssk_h = ssv_s = ssv_t = ssv_h = 0
        r2t = req_to_token
        sr2t, ctx_lim = req_to_token.stride(0), req_to_token.shape[1]

    if kv_k.dtype == torch.uint8:
        kv_k = kv_k.view(_FP8_KV_DTYPE)
    if kv_v.dtype == torch.uint8:
        kv_v = kv_v.view(_FP8_KV_DTYPE)

    _, KVH, D = kv_k.shape
    rows = int(q.shape[0])
    assert rows % bs == 0, f"{rows} query rows for {bs} requests"
    B = rows // bs
    q2 = q.reshape(rows, -1)
    kb2 = k_blk.reshape(rows, KVH * D)
    vb2 = v_blk.reshape(rows, KVH * D)
    HQ = q2.shape[1] // D
    assert HQ % KVH == 0
    rep = HQ // KVH
    assert q2.stride(1) == 1 and kb2.stride(1) == 1 and vb2.stride(1) == 1
    assert kv_k.stride(2) == 1 and kv_v.stride(2) == 1

    if compact_rope:
        assert cos is not None and sin is not None
        assert cos.dtype == torch.float32 and cos.is_contiguous() and sin.is_contiguous()
        maxpos = cos.shape[0]
    else:
        cos = sin = q2
        maxpos = 1

    bpos = branch_positions if branch_mode else seq_lens
    farp = triton.next_power_of_2(far_page.shape[1])
    qr = max(16, triton.next_power_of_2(B * rep))
    cfg = default_config(bs, KVH, qr, q.device, head_dim=D)
    for k_, v_ in (("block", block), ("splits", splits), ("num_warps", num_warps), ("num_stages", num_stages)):
        if v_ is not None:
            cfg[k_] = v_
    sp = cfg["splits"]
    direct_out = sp == 1
    dev = q.device

    if out is None:
        out2 = torch.empty((rows, HQ * D), device=dev, dtype=q.dtype)
    else:
        out2 = out.reshape(rows, HQ * D)
        assert out2.stride(1) == 1

    if direct_out:
        mp = lp = ap = out2
    else:
        mp = torch.empty((bs, KVH, sp, qr), device=dev, dtype=torch.float32)
        lp = torch.empty_like(mp)
        ap = torch.empty((bs, KVH, sp, qr, D), device=dev, dtype=torch.float32)

    _hidraft_attn_split_kernel[(bs, KVH, sp)](
        q2,
        kb2,
        vb2,
        kv_k,
        kv_v,
        stage_k,
        stage_v,
        r2t,
        req_pool_indices,
        seq_lens,
        bpos,
        min_pos,
        far_n,
        far_tok,
        far_page,
        far_slot,
        far_size,
        far_start,
        cos,
        sin,
        mp,
        lp,
        ap,
        out2,
        float(scale) * LOG2E,
        window,
        recent,
        rpr,
        sink,
        maxpos,
        far_page.shape[1],
        nslot,
        ctx_lim,
        int(branch_page_size),
        int(branch_max_steps),
        q2.stride(0),
        kb2.stride(0),
        vb2.stride(0),
        kv_k.stride(0),
        kv_k.stride(1),
        kv_v.stride(0),
        kv_v.stride(1),
        ssk_s,
        ssk_t,
        ssk_h,
        ssv_s,
        ssv_t,
        ssv_h,
        sr2t,
        far_page.stride(0),
        out2.stride(0),
        BLK=B,
        BLK_PAD=max(16, triton.next_power_of_2(B)),
        REP=rep,
        QR_PAD=qr,
        HD=D,
        BLOCK=cfg["block"],
        FARP=farp,
        RING_MODE=ring_mode,
        CAUSAL=causal,
        COMPACT_ROPE=compact_rope,
        DIRECT_OUT=direct_out,
        BRANCH_MODE=branch_mode,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )

    if not direct_out:
        _hidraft_attn_combine_kernel[(rows, KVH)](
            mp,
            lp,
            ap,
            out2,
            out2.stride(0),
            sp,
            BLK=B,
            REP=rep,
            REP_PAD=triton.next_power_of_2(rep),
            QR_PAD=qr,
            HD=D,
            SP_PAD=triton.next_power_of_2(sp),
            num_warps=4,
        )
    return out2.view(q.shape) if out is None else out
