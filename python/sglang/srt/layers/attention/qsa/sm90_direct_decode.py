"""Experimental device-side empty tile elimination for the existing Bx3/D256 decode."""

import torch
import triton
import triton.language as tl


@triton.jit
def _skip(
    Q,
    K,
    V,
    MAP,
    REQ,
    IDX,
    LENS,
    P,
    ST,
    MS: tl.constexpr,
    IS: tl.constexpr,
    TOP: tl.constexpr,
    NS: tl.constexpr,
):
    row = tl.program_id(0)
    sp = tl.program_id(1)
    h = tl.arange(0, 16)
    d = tl.arange(0, 256)
    c = sp * 64 + tl.arange(0, 64)
    ln = tl.load(LENS + row)
    base = (row * 3 + h) * NS + sp
    if sp * 64 < ln:
        pos = tl.load(IDX + row * IS + c, c < TOP, -1)
        ok = (pos >= 0) & (pos < ln)
        req = tl.load(REQ + row)
        q = tl.load(Q + (row * 3 + h[:, None]) * 256 + d[None, :], h[:, None] < 3, 0)
        slot = tl.load(MAP + req * MS + pos, ok, 0).to(tl.int64)
        addr = slot[:, None] * 256 + d[None, :]
        k = tl.load(K + addr, ok[:, None], 0.0)
        v = tl.load(V + addr, ok[:, None], 0.0)
        sc = tl.dot(q, tl.trans(k)) * 0.0625
        sc = tl.where(ok[None, :], sc, -1.0e30)
        m = tl.max(sc, 1)
        w = tl.where(ok[None, :], tl.exp(sc - m[:, None]), 0.0)
        z = tl.sum(w, 1)
        p = tl.dot(w.to(tl.bfloat16), v)
        tl.store(P + base[:, None] * 256 + d[None, :], p, h[:, None] < 3)
        tl.store(ST + base * 2, m, h < 3)
        tl.store(ST + base * 2 + 1, z, h < 3)
    else:
        tl.store(ST + base * 2, -1.0e30, h < 3)
        tl.store(ST + base * 2 + 1, 0.0, h < 3)


@triton.jit
def _gather_merge(P, ST, O, NS: tl.constexpr, S: tl.constexpr):
    bh = tl.program_id(0)
    s = tl.arange(0, S)
    d = tl.arange(0, 256)
    base = bh * NS + s
    m = tl.load(ST + 2 * base, s < NS, -1.0e30)
    z = tl.load(ST + 2 * base + 1, s < NS, 0.0)
    ok = (s < NS) & (z > 0)
    mx = tl.max(tl.where(ok, m, -1.0e30), 0)
    w = tl.where(ok, tl.exp(m - mx), 0.0)
    p = tl.load(P + base[:, None] * 256 + d[None, :], ok[:, None], 0.0)
    den = tl.sum(w * z, 0)
    out = tl.sum(p * w[:, None], 0) / tl.maximum(den, 1.0e-20)
    tl.store(O + bh * 256 + d, out)


def skip(q, k, v, mt, req, idx, lens, buf):
    p, s, o = buf
    ns = p.shape[2]
    _skip[(len(q), ns)](
        q,
        k,
        v,
        mt,
        req,
        idx,
        lens,
        p,
        s,
        mt.stride(0),
        idx.stride(0),
        idx.shape[1],
        ns,
        num_warps=2,
    )
    _gather_merge[(len(q) * 3,)](p, s, o, ns, triton.next_power_of_2(ns), num_warps=4)
    return o


def scratch(q, top, cfg):
    n, t, w = cfg
    ns = triton.cdiv(top, n * t)
    p = torch.empty((q.shape[0], 3, ns, 256), device=q.device, dtype=torch.float32)
    s = torch.empty((*p.shape[:-1], 2), device=q.device, dtype=torch.float32)
    return p, s, torch.empty_like(q, memory_format=torch.contiguous_format)
