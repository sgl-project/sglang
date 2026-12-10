"""Target page-mass scan and greedy page selection kernels for HiDraft.

Both kernels are CUDA-graph capturable (fixed grids, zero host syncs) and
short-circuit immediately when ``cut <= 0`` (inactive / short-context requests).
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import triton
import triton.language as tl

# Tokens per page: the unit of target scoring, page selection and the host tier.
PAGE_SIZE = 64
_SCAN_WAVES = 4
_FP8_KV_DTYPE = (
    getattr(torch, "float8_e4m3fnuz", torch.float8_e4m3fn)
    if torch.version.hip is not None
    else torch.float8_e4m3fn
)


@triton.jit
def _scan_stats_kernel(
    TQ,
    QPOS,
    RPI,
    NK,
    CUT,
    R2T,
    KC,
    KS,
    M,
    L,
    CM,
    CL,
    scale,
    stq_r,
    stq_q,
    stq_h,
    sqp_r,
    sr2t,
    skc_s,
    skc_h,
    PAGES,
    NQ: tl.constexpr,
    GROUP: tl.constexpr,
    RG: tl.constexpr,
    D: tl.constexpr,
    D_TILE: tl.constexpr,
    HAS_KS: tl.constexpr,
    STAGES: tl.constexpr,
):
    h, c, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    kvh, np_ = tl.num_programs(0), tl.num_programs(1)
    n = tl.load(NK + b).to(tl.int32)
    cut = tl.minimum(tl.load(CUT + b).to(tl.int32), n)
    nblk = (n + 63) // 64
    if (c >= nblk) | (cut <= 0):
        return
    nb_cut = tl.minimum((cut + 63) // 64, PAGES)
    slot = tl.load(RPI + b).to(tl.int64)
    ri = tl.arange(0, RG)
    r = ri // GROUP
    rmask = r < NQ
    q_base = (
        TQ
        + slot * stq_r
        + r[:, None] * stq_q
        + (h * GROUP + ri % GROUP)[:, None] * stq_h
    )
    qpos = tl.load(QPOS + slot * sqp_r + r, mask=rmask, other=-1).to(tl.int32)
    if HAS_KS:
        scale = scale * tl.load(KS).to(tl.float32)
    m_run = tl.full([RG], float("-inf"), tl.float32)
    l_run = tl.zeros([RG], tl.float32)
    base = (b.to(tl.int64) * PAGES * kvh + h) * RG
    if D <= D_TILE:
        d = tl.arange(0, D_TILE)
        dmask = d < D
        q = tl.load(
            q_base + d[None, :], mask=rmask[:, None] & dmask[None, :], other=0.0
        ).to(tl.bfloat16)
        for blk in tl.range(c, nblk, np_, num_stages=STAGES):
            pos = blk * 64 + tl.arange(0, 64)
            valid = pos < n
            tok = tl.load(R2T + slot * sr2t + pos, mask=valid, other=0).to(tl.int64)
            k = tl.load(
                KC + tok[:, None] * skc_s + h * skc_h + d[None, :],
                mask=valid[:, None] & dmask[None, :],
                other=0.0,
            )
            s = tl.dot(q, tl.trans(k.to(tl.bfloat16)), out_dtype=tl.float32) * scale
            seen = valid[None, :] & (pos[None, :] <= qpos[:, None])
            m_new = tl.maximum(m_run, tl.max(tl.where(seen, s, float("-inf")), 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.where(seen, tl.exp(s - m_safe[:, None]), 0.0)
            l_run = l_run * tl.exp(m_run - m_safe) + tl.sum(p, 1)
            m_run = m_new
            far = tl.sum(tl.where(pos[None, :] < cut, p, 0.0), 1)
            tl.store(M + base + blk * kvh * RG + ri, m_new, mask=blk < nb_cut)
            tl.store(L + base + blk * kvh * RG + ri, far, mask=blk < nb_cut)
    else:
        for blk in tl.range(c, nblk, np_, num_stages=1):
            pos = blk * 64 + tl.arange(0, 64)
            valid = pos < n
            tok = tl.load(R2T + slot * sr2t + pos, mask=valid, other=0).to(tl.int64)
            k_base = KC + tok[:, None] * skc_s + h * skc_h
            s = tl.zeros([RG, 64], dtype=tl.float32)
            for d0 in tl.static_range(0, D, D_TILE):
                d = d0 + tl.arange(0, D_TILE)
                dmask = d < D
                qc = tl.load(
                    q_base + d[None, :], mask=rmask[:, None] & dmask[None, :], other=0.0
                ).to(tl.bfloat16)
                kc = tl.load(
                    k_base + d[None, :], mask=valid[:, None] & dmask[None, :], other=0.0
                ).to(tl.bfloat16)
                s += tl.dot(qc, tl.trans(kc), out_dtype=tl.float32)
            s = s * scale
            seen = valid[None, :] & (pos[None, :] <= qpos[:, None])
            m_new = tl.maximum(m_run, tl.max(tl.where(seen, s, float("-inf")), 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.where(seen, tl.exp(s - m_safe[:, None]), 0.0)
            l_run = l_run * tl.exp(m_run - m_safe) + tl.sum(p, 1)
            m_run = m_new
            far = tl.sum(tl.where(pos[None, :] < cut, p, 0.0), 1)
            tl.store(M + base + blk * kvh * RG + ri, m_new, mask=blk < nb_cut)
            tl.store(L + base + blk * kvh * RG + ri, far, mask=blk < nb_cut)
    cb = ((b * kvh + h).to(tl.int64) * np_ + c) * RG
    tl.store(CM + cb + ri, m_run)
    tl.store(CL + cb + ri, l_run)


@triton.jit
def _scan_lse_kernel(
    NK,
    CUT,
    CM,
    CL,
    LSE,
    NP,
    KVH: tl.constexpr,
    RG: tl.constexpr,
    CB: tl.constexpr,
):
    b, h = tl.program_id(0), tl.program_id(1)
    n = tl.load(NK + b).to(tl.int32)
    cut = tl.minimum(tl.load(CUT + b).to(tl.int32), n)
    if cut <= 0:
        return
    npart = tl.minimum((n + 63) // 64, NP)
    ri = tl.arange(0, RG)
    ci = tl.arange(0, CB)
    base = (b * KVH + h).to(tl.int64) * NP * RG
    m = tl.full([RG], float("-inf"), tl.float32)
    l = tl.zeros([RG], tl.float32)
    for c0 in range(0, npart, CB):
        cmask = (c0 + ci) < npart
        off = base + (c0 + ci)[:, None] * RG + ri[None, :]
        cm = tl.load(CM + off, mask=cmask[:, None], other=float("-inf"))
        cl = tl.load(CL + off, mask=cmask[:, None], other=0.0)
        m_new = tl.maximum(m, tl.max(cm, 0))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        l = l * tl.exp(m - m_safe) + tl.sum(cl * tl.exp(cm - m_safe[None, :]), 0)
        m = m_new
    tl.store(
        LSE + (b * KVH + h) * RG + ri, tl.where(l > 0, m + tl.log(l), float("-inf"))
    )


@triton.jit
def _scan_mass_kernel(
    NK,
    CUT,
    M,
    L,
    LSE,
    OUT,
    so_b,
    PAGES,
    KVH: tl.constexpr,
    KP: tl.constexpr,
    RG: tl.constexpr,
    PB: tl.constexpr,
):
    b, t = tl.program_id(0), tl.program_id(1)
    n = tl.load(NK + b).to(tl.int32)
    cut = tl.minimum(tl.load(CUT + b).to(tl.int32), n)
    nb = tl.minimum(tl.where(cut > 0, (cut + 63) // 64, 0), PAGES)
    pg = t * PB + tl.arange(0, PB)
    acc = tl.zeros([PB], tl.float32)
    if t * PB < nb:
        j = tl.arange(0, KP * RG)
        jm = j < KVH * RG
        lse = tl.load(LSE + b * KVH * RG + j, mask=jm, other=0.0)
        off = (b.to(tl.int64) * PAGES + pg[:, None]) * (KVH * RG) + j[None, :]
        live = (pg < nb)[:, None] & jm[None, :]
        mm = tl.load(M + off, mask=live, other=float("-inf"))
        ll = tl.load(L + off, mask=live, other=0.0)
        acc = tl.sum(tl.where(ll > 0, ll * tl.exp(mm - lse[None, :]), 0.0), 1)
    tl.store(OUT + b * so_b + pg, acc, mask=pg < PAGES)


_SMS: dict = {}


def _waves(rg: int) -> int:
    return 1 if rg >= 128 else _SCAN_WAVES


def scan_programs(bs: int, kvh: int, pages: int, rg: int, device) -> int:
    dev = torch.device(device)
    if dev not in _SMS:
        _SMS[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    return max(1, min(pages, triton.cdiv(_waves(rg) * _SMS[dev], kvh * bs)))


def scan_rows(nq: int, hq: int, kvh: int) -> int:
    return max(16, triton.next_power_of_2(nq * (hq // kvh)))


class ScanWorkspace:
    """Reusable fp32 scratch for ``page_mass`` (allocated once before graph capture)."""

    def __init__(self, bs: int, kvh: int, rg: int, pages: int, parts: int, device):
        self.bs, self.kvh, self.rg, self.pages, self.parts = bs, kvh, rg, pages, parts
        self.captured = False
        f = dict(dtype=torch.float32, device=device)
        self.m = torch.empty((bs, pages, kvh, rg), **f)
        self.l = torch.empty((bs, pages, kvh, rg), **f)
        self.cm = torch.empty((parts, rg), **f)
        self.cl = torch.empty((parts, rg), **f)
        self.lse = torch.empty((bs, kvh, rg), **f)

    def fits(self, bs: int, kvh: int, rg: int, pages: int, parts: int) -> bool:
        return (
            bs <= self.bs
            and parts <= self.parts
            and (kvh, rg, pages)
            == (
                self.kvh,
                self.rg,
                self.pages,
            )
        )


_WS: dict = {}
_KEEP: list = []


def _get_workspace(
    device, bs: int, kvh: int, rg: int, pages: int, parts: int
) -> ScanWorkspace:
    key = (str(device), kvh, rg, pages)
    ws = _WS.get(key)
    if ws is None or not ws.fits(bs, kvh, rg, pages, parts):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"HiDraft page_mass: no pre-allocated workspace for bs={bs} {key}; "
                "pass ws= or warm up eagerly before CUDA graph capture."
            )
        if ws is not None and ws.captured:
            _KEEP.append(ws)
        bs = max(bs, ws.bs if ws else 0)
        parts = max(
            parts,
            ws.parts if ws else 0,
            _waves(rg) * _SMS.get(torch.device(device), 132) + kvh * bs,
        )
        ws = _WS[key] = ScanWorkspace(bs, kvh, rg, pages, parts, device)
    if torch.cuda.is_current_stream_capturing():
        ws.captured = True
    return ws


def page_mass(
    tq: torch.Tensor,
    qpos: torch.Tensor,
    req_pool_indices: torch.Tensor,
    n_keys: torch.Tensor,
    cut: torch.Tensor,
    req_to_token: torch.Tensor,
    k_cache: torch.Tensor,
    scaling: float,
    k_scale: Union[float, torch.Tensor, None] = None,
    *,
    pages_max: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    ws: Optional[ScanWorkspace] = None,
    programs: Optional[int] = None,
    stages: int = 3,
    warps: Optional[int] = None,
) -> torch.Tensor:
    """Compute exact per-64-token-page target softmax attention mass below ``cut``."""
    bs = req_pool_indices.shape[0]
    _, nq, hq, d = tq.shape
    kvh = k_cache.shape[1]
    assert (
        hq % kvh == 0
        and k_cache.shape[2] == d
        and tq.stride(-1) == 1
        and k_cache.stride(-1) == 1
    )
    assert qpos.shape[1] == nq and qpos.stride(1) == 1 and req_to_token.stride(1) == 1
    if k_cache.dtype == torch.uint8:
        k_cache = k_cache.view(_FP8_KV_DTYPE)
    pages = pages_max or triton.cdiv(req_to_token.shape[1], PAGE_SIZE)
    rg = scan_rows(nq, hq, kvh)
    np_ = programs or scan_programs(bs, kvh, pages, rg, tq.device)
    if ws is None:
        ws = _get_workspace(tq.device, bs, kvh, rg, pages, bs * kvh * np_)
    assert ws.fits(bs, kvh, rg, pages, bs * kvh * np_), "ScanWorkspace shape mismatch"
    if out is None:
        out = torch.empty((bs, pages), dtype=torch.float32, device=tq.device)
    assert out.shape == (bs, pages) and out.stride(1) == 1
    has_ks = isinstance(k_scale, torch.Tensor)
    assert not has_ks or (k_scale.is_cuda and k_scale.numel() == 1)
    scale = float(scaling) * (1.0 if has_ks or k_scale is None else float(k_scale))
    if bs == 0:
        return out
    d_tile = triton.next_power_of_2(d) if d <= 256 else 128
    _scan_stats_kernel[(kvh, np_, bs)](
        tq,
        qpos,
        req_pool_indices,
        n_keys,
        cut,
        req_to_token,
        k_cache,
        k_scale if has_ks else tq,
        ws.m,
        ws.l,
        ws.cm,
        ws.cl,
        scale,
        tq.stride(0),
        tq.stride(1),
        tq.stride(2),
        qpos.stride(0),
        req_to_token.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        pages,
        NQ=nq,
        GROUP=hq // kvh,
        RG=rg,
        D=d,
        D_TILE=d_tile,
        HAS_KS=has_ks,
        STAGES=stages,
        num_warps=warps or (8 if rg >= 128 else 4),
    )
    _scan_lse_kernel[(bs, kvh)](
        n_keys,
        cut,
        ws.cm,
        ws.cl,
        ws.lse,
        np_,
        KVH=kvh,
        RG=rg,
        CB=max(1, 8192 // rg),
        num_warps=8,
    )
    kp = triton.next_power_of_2(kvh)
    pb = max(1, 4096 // (kp * rg))
    _scan_mass_kernel[(bs, triton.cdiv(pages, pb))](
        n_keys,
        cut,
        ws.m,
        ws.l,
        ws.lse,
        out,
        out.stride(0),
        pages,
        KVH=kvh,
        KP=kp,
        RG=rg,
        PB=pb,
        num_warps=4,
    )
    return out


@triton.jit
def _select_pages_kernel(
    MASS,
    CUT,
    MINPOS,
    RPI,
    ACT,
    FN,
    FT,
    FP,
    FS,
    FST,
    smass,
    sfp,
    sfs,
    sfst,
    PAGES,
    FAR,
    NPICK: tl.constexpr,
    PP: tl.constexpr,
    KP: tl.constexpr,
):
    b = tl.program_id(0)
    if tl.load(ACT + b).to(tl.int32) == 0:
        return
    slot = tl.load(RPI + b).to(tl.int64)
    cut = tl.load(CUT + b).to(tl.int32)
    lo = tl.load(MINPOS + slot).to(tl.int32)
    p = tl.arange(0, PP)
    avail = (p < PAGES) & (p * 64 < cut) & (p * 64 >= lo)
    mass = tl.load(MASS + b * smass + p, mask=avail, other=0.0)
    mass = tl.where(mass > 0, mass, 0.0)
    bits = mass.to(tl.int32, bitcast=True)
    key = tl.where(avail, (bits + 1).to(tl.int64) * PP + (PP - 1 - p), 0)
    idx = tl.arange(0, KP)
    top = tl.zeros([KP], tl.int64)
    for k in range(NPICK):
        mx = tl.max(key, 0)
        top = tl.where(idx == k, mx, top)
        key = tl.where(key == mx, 0, key)
    valid = top > 0
    page = tl.where(valid, PP - 1 - (top % PP), -1).to(tl.int32)
    size = tl.where(valid, tl.minimum(64, cut - 64 * page), 0)
    fits = valid & (tl.cumsum(size, 0) <= FAR) & (idx < NPICK)
    cnt = tl.min(tl.where(fits, KP, idx), 0)
    sel = idx < cnt
    less = sel[None, :] & (page[None, :] < page[:, None])
    rank = tl.sum(less.to(tl.int32), 1)
    start = tl.sum(tl.where(less, size[None, :], 0), 1)
    tok = tl.sum(tl.where(sel, size, 0), 0)
    tail = (idx >= cnt) & (idx < NPICK)
    tl.store(FP + slot * sfp + rank, page, mask=sel)
    tl.store(FS + slot * sfs + rank, size, mask=sel)
    tl.store(FST + slot * sfst + rank, start, mask=sel)
    tl.store(FP + slot * sfp + idx, tl.full([KP], -1, tl.int32), mask=tail)
    tl.store(FS + slot * sfs + idx, tl.zeros([KP], tl.int32), mask=tail)
    tl.store(FST + slot * sfst + idx, tl.zeros([KP], tl.int32) + tok, mask=tail)
    tl.store(FN + slot, cnt)
    tl.store(FT + slot, tok)


def select_pages(
    mass: torch.Tensor,
    cut: torch.Tensor,
    min_pos: torch.Tensor,
    req_pool_indices: torch.Tensor,
    active: torch.Tensor,
    far_n: torch.Tensor,
    far_tok: torch.Tensor,
    far_page: torch.Tensor,
    far_size: torch.Tensor,
    far_start: torch.Tensor,
    far: int,
) -> None:
    """Select the heaviest available 64-token pages fitting ``far`` tokens, sorted ascending."""
    bs, pages = mass.shape
    npick = far_page.shape[1]
    assert (
        mass.stride(1) == 1
        and far_page.stride(1) == far_size.stride(1) == far_start.stride(1) == 1
    )
    assert far <= 64 * npick
    if bs == 0:
        return
    pp = triton.next_power_of_2(pages)
    kp = triton.next_power_of_2(npick)
    _select_pages_kernel[(bs,)](
        mass,
        cut,
        min_pos,
        req_pool_indices,
        active,
        far_n,
        far_tok,
        far_page,
        far_size,
        far_start,
        mass.stride(0),
        far_page.stride(0),
        far_size.stride(0),
        far_start.stride(0),
        pages,
        far,
        NPICK=npick,
        PP=pp,
        KP=kp,
        num_warps=4 if pp <= 2048 else 8,
    )


@triton.jit
def _symm_reduce_mass_kernel(
    LOCAL,
    PEER_PTRS,
    CUT,
    OUT,
    sm_r,
    so_r,
    pages,
    NPEERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    cut = tl.load(CUT + b).to(tl.int32)
    if cut <= 0:
        return
    nb = tl.minimum((cut + 63) // 64, pages)
    row_in = b.to(tl.int64) * sm_r
    row_out = b.to(tl.int64) * so_r
    for p0 in range(0, nb, BLOCK):
        p = p0 + tl.arange(0, BLOCK)
        m = p < nb
        acc = tl.load(LOCAL + row_in + p, mask=m, other=0.0)
        for i in tl.static_range(0, NPEERS):
            peer = tl.load(PEER_PTRS + i).to(tl.pointer_type(tl.float32))
            acc += tl.load(peer + row_in + p, mask=m, other=0.0)
        tl.store(OUT + row_out + p, acc, mask=m)


def symm_reduce_mass(
    local_mass: torch.Tensor,
    peer_ptrs: torch.Tensor,
    cut: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Cut-aware fused TP mass reduction (zero memory traffic when cut <= 0)."""
    bs, pages = local_mass.shape
    if bs == 0:
        return out
    _symm_reduce_mass_kernel[(bs,)](
        local_mass,
        peer_ptrs,
        cut,
        out,
        local_mass.stride(0),
        out.stride(0),
        pages,
        NPEERS=int(peer_ptrs.numel()),
        BLOCK=256,
        num_warps=4,
    )
    return out
