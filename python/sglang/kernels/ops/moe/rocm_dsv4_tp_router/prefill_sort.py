# SPDX-License-Identifier: Apache-2.0
"""Prefill sort of the DeepSeek-V4 TP router's route lane (292 < M <= 16384, no padded rows):
aiter's opus sort (4 kernels) + mxfp4_moe_sort of the K1 exponents in four launches.

  S1 grid (C)      : histogram of the routed ids of token chunk c -> counts[c, :]
  S2 grid (E/EC)   : exclusive scan of counts over chunks -> offs[c, e], totals tot[e]
                     (C <= _FUSE2_MAX_C: no S2 launch, every S3 program reduces counts itself)
  S3 grid (C+E/EC) : dest = block base + offs[c, e] + stable rank in chunk (shared expert:
                     base + token) -> sorted ids / weights / expert ids; block-tail padding
  T  grid (tiles)  : one 32-row swizzle tile of a1_scale per program (pad rows 0, tiles past
                     num_valid untouched, as aiter)
Every launch carries trailing programs that zero a slice of moe_buf, so the zero stores overlap
the latency-bound S2/S3 instead of serializing in S1.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

N_COLS = 7168
SCALEN_PAD = (N_COLS // 32 + 7) // 8 * 8
# MI355X, sum of S1..T kernel time: tokens per chunk 16 up to 2048 rows, 32 above
EC = 32  # experts per S3 pad program
ZB = 16384  # moe_buf elements zeroed per zero program
# S2 folded into S3 while the chunk count is small (one launch less; loses from ~50 chunks)
_FUSE2_MAX_C = 32


@triton.jit
def _zero_blk(moe_buf_ptr, blk, buf_numel, ZB: tl.constexpr):
    z = blk.to(tl.int64) * ZB
    oz = tl.arange(0, 4096)
    for k in tl.static_range(0, ZB, 4096):
        tl.store(
            moe_buf_ptr + z + k + oz,
            tl.zeros((4096,), moe_buf_ptr.dtype.element_ty),
            mask=(z + k + oz) < buf_numel,
        )


@triton.jit
def _s1(
    ids_ptr,
    counts_ptr,
    moe_buf_ptr,
    M,
    C,
    buf_numel,
    Z0,
    TB: tl.constexpr,
    WIDTH: tl.constexpr,
    TOPK: tl.constexpr,
    W2: tl.constexpr,
    E_POW2: tl.constexpr,
    ZB: tl.constexpr,
):
    c = tl.program_id(0)
    if c < C:
        SENT: tl.constexpr = E_POW2 - 1
        tt = tl.arange(0, TB)
        ss = tl.arange(0, W2)
        tok = c * TB + tt
        m = (tok < M)[:, None] & (ss < TOPK)[None, :]
        e = tl.load(ids_ptr + tok[:, None] * WIDTH + ss[None, :], mask=m, other=SENT)
        e = tl.reshape(e, (TB * W2,))
        offs_e = tl.arange(0, E_POW2)
        # NOTE triton 3.7 AMD: raw tl.histogram results mis-compare; float round-trip
        h = tl.where(
            offs_e < SENT, tl.histogram(e, E_POW2).to(tl.float32).to(tl.int32), 0
        )
        tl.store(counts_ptr + c * E_POW2 + offs_e, h)
    else:
        _zero_blk(moe_buf_ptr, c - C + Z0, buf_numel, ZB)


@triton.jit
def _s2(
    counts_ptr,
    offs_ptr,
    tot_ptr,
    C,
    moe_buf_ptr,
    buf_numel,
    NJ,
    Z0,
    C_POW2: tl.constexpr,
    EC: tl.constexpr,
    E_POW2: tl.constexpr,
    ZB: tl.constexpr,
):
    j = tl.program_id(0)
    if j >= NJ:
        _zero_blk(moe_buf_ptr, j - NJ + Z0, buf_numel, ZB)
        return
    oc = tl.arange(0, C_POW2)
    ee = j * EC + tl.arange(0, EC)
    cm = oc < C
    cc = tl.load(
        counts_ptr + oc[:, None] * E_POW2 + ee[None, :], mask=cm[:, None], other=0
    )
    inc = tl.cumsum(cc, 0)
    tl.store(offs_ptr + oc[:, None] * E_POW2 + ee[None, :], inc - cc, mask=cm[:, None])
    tl.store(tot_ptr + ee, tl.sum(cc, axis=0))


@triton.jit
def _s3(
    ids_ptr,
    w_ptr,
    offs_ptr,
    tot_ptr,
    sorted_ids_ptr,
    sorted_w_ptr,
    sorted_eid_ptr,
    nvalid_ptr,
    M,
    C,
    moe_buf_ptr,
    buf_numel,
    NP,
    Z0,
    EC: tl.constexpr,
    ZB: tl.constexpr,
    TB: tl.constexpr,
    WIDTH: tl.constexpr,
    TOPK: tl.constexpr,
    W2: tl.constexpr,
    E_POW2: tl.constexpr,
    BM: tl.constexpr,
    NE: tl.constexpr,
    FUSE2: tl.constexpr = False,
    CBLK: tl.constexpr = 32,
):
    c = tl.program_id(0)
    if c >= NP:
        _zero_blk(moe_buf_ptr, c - NP + Z0, buf_numel, ZB)
        return
    SENT: tl.constexpr = E_POW2 - 1
    oe = tl.arange(0, E_POW2)
    if FUSE2:
        # S2 folded in (small C): every program reduces the chunk counts itself -> totals + own prefix
        # (offs_ptr = counts here)
        tot = tl.zeros((E_POW2,), tl.int32)
        pre = tl.zeros((E_POW2,), tl.int32)
        ob = tl.arange(0, CBLK)
        for c0 in range(0, C, CBLK):
            cr = c0 + ob
            cc = tl.load(
                offs_ptr + cr[:, None] * E_POW2 + oe[None, :],
                mask=(cr < C)[:, None],
                other=0,
            )
            tot += tl.sum(cc, axis=0)
            pre += tl.sum(tl.where((cr < c)[:, None], cc, 0), axis=0)
    else:
        tot = tl.load(tot_ptr + oe)
    tot = tl.where(
        oe == NE - 1, M, tl.where(oe < NE, tot, 0)
    )  # shared expert: one pair per token
    blocks = (tot + BM - 1) // BM
    bbv = tl.cumsum(blocks, 0) - blocks
    if c >= C:
        # pad program: block-tail padding of experts [EC*(c-C), EC*(c-C+1))
        ee = (c - C) * EC + tl.arange(0, EC)
        sel = oe[None, :] == ee[:, None]
        my_tot = tl.sum(tl.where(sel, tot[None, :], 0), axis=1)
        my_bb = tl.sum(tl.where(sel, bbv[None, :], 0), axis=1)
        my_bl = (my_tot + BM - 1) // BM
        jj = tl.arange(0, BM)
        pos = (my_bb * BM + my_tot)[:, None] + jj[None, :]
        pm = (jj[None, :] < (my_bl * BM - my_tot)[:, None]) & (ee < NE)[:, None]
        pad_val = (WIDTH << 24) | M
        tl.store(
            sorted_ids_ptr + pos, tl.full((EC, BM), 0, tl.int32) + pad_val, mask=pm
        )
        tl.store(sorted_w_ptr + pos, tl.zeros((EC, BM), tl.float32), mask=pm)
        if c == C:
            nv = tl.sum(blocks, 0) * BM
            two = tl.arange(0, 2)
            tl.store(nvalid_ptr + two, tl.where(two == 0, nv, M))
        return
    PB: tl.constexpr = TB * W2
    q = tl.arange(0, PB)
    tok = c * TB + q // W2
    sl = q % W2
    valid = (tok < M) & (sl < WIDTH)
    e = tl.load(ids_ptr + tok * WIDTH + sl, mask=valid, other=SENT)
    wv = tl.load(w_ptr + tok * WIDTH + sl, mask=valid, other=0.0)
    routed = valid & (sl < TOPK)
    er = tl.where(routed, e, SENT)
    same = (er[:, None] == er[None, :]) & (q[:, None] < q[None, :])
    rank_c = tl.sum(same.to(tl.int32), axis=0)
    ed = tl.where(valid, e, 0)
    if FUSE2:
        base = tl.where(routed, tl.gather(pre, ed, 0), 0)
    else:
        base = tl.load(offs_ptr + c * E_POW2 + ed, mask=routed, other=0)
    bb = tl.gather(bbv, ed, 0)
    rank = tl.where(routed, base + rank_c, tok)
    dest = bb * BM + rank
    tl.store(sorted_ids_ptr + dest, (sl << 24) | tok, mask=valid)
    tl.store(sorted_w_ptr + dest, wv, mask=valid)
    tl.store(sorted_eid_ptr + dest // BM, ed, mask=valid)


@triton.jit
def _tile(
    sorted_ids_ptr,
    nvalid_ptr,
    comp_ptr,
    scale_ptr,
    M,
    moe_buf_ptr,
    buf_numel,
    NT,
    Z0,
    SCALEN_PAD: tl.constexpr,
    ZB: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile >= NT:
        _zero_blk(moe_buf_ptr, tile - NT + Z0, buf_numel, ZB)
        return
    nv = tl.load(nvalid_ptr)
    if tile * 32 >= nv:
        return
    r = tl.arange(0, 32)
    sid = tl.load(sorted_ids_ptr + tile * 32 + r)
    tok = sid & 0xFFFFFF
    ok = (tok < M) & (tile * 32 + r < nv)
    y = tl.arange(0, 256)
    v = tl.load(
        comp_ptr + tok[:, None] * SCALEN_PAD + y[None, :],
        mask=ok[:, None] & (y < 224)[None, :],
        other=0,
    )
    # v[r, y], r = r_hi*16 + xl, y = y_blk*8 + y_hi*4 + c4 -> aiter swizzle order [y_blk, c4, xl, y_hi, r_hi]
    v5 = tl.reshape(v, (2, 16, 32, 2, 4))
    o5 = tl.permute(v5, (2, 4, 1, 3, 0))
    o = tl.reshape(o5, (8192,))
    k = tl.arange(0, 8192)
    tl.store(
        scale_ptr + tile.to(tl.int64) * (32 * SCALEN_PAD) + k,
        o,
        mask=k < 32 * SCALEN_PAD,
    )


def _zero_split(M: int) -> Tuple[float, float, float, float]:
    # share of the moe_buf zero programs per launch (S1, S2, S3, T): only the latency-bound
    # S2 / S3 hide them (MI355X, M 16384: S1..T 56.2 -> 48.4 us)
    return (0.0, 0.5, 0.5, 0.0)


def prefill_sort(
    ids: torch.Tensor,
    w: torch.Tensor,
    comp: torch.Tensor,
    sorted_ids: torch.Tensor,
    sorted_w: torch.Tensor,
    sorted_eid: torch.Tensor,
    nvalid: torch.Tensor,
    a1_scale: torch.Tensor,
    moe_buf: Optional[torch.Tensor],
    block_size: int,
    num_experts: int,
    topk: int,
) -> None:
    """S1..T into the caller's buffers; moe_buf None: no zeroing."""
    M, width = ids.shape
    dev = ids.device
    E_POW2 = triton.next_power_of_2(num_experts + 1)
    tb = 16 if M <= 2048 else 32
    C = triton.cdiv(M, tb)
    counts = torch.empty((C, E_POW2), dtype=torch.int32, device=dev)
    offs = torch.empty((C, E_POW2), dtype=torch.int32, device=dev)
    tot = torch.empty((E_POW2,), dtype=torch.int32, device=dev)
    W2 = triton.next_power_of_2(width)
    nzb = triton.cdiv(moe_buf.numel(), ZB) if moe_buf is not None else 0
    cuts = [0]
    acc = 0.0
    for f in _zero_split(M)[:-1]:
        acc += f
        cuts.append(min(nzb, int(round(nzb * acc))))
    cuts.append(nzb)
    nz = [cuts[i + 1] - cuts[i] for i in range(4)]
    buf = moe_buf if moe_buf is not None else counts
    numel = moe_buf.numel() if moe_buf is not None else 0
    ec2 = 8  # experts per S2 program
    NJ = E_POW2 // ec2
    fuse2 = C <= _FUSE2_MAX_C
    if fuse2:  # no S2 launch: its zero share goes to S3
        nz = [nz[0], 0, nz[1] + nz[2], nz[3]]
        cuts = [cuts[0], cuts[1], cuts[1], cuts[3]]
    NP = C + triton.cdiv(num_experts, EC)
    NT = a1_scale.shape[0] // 32
    _s1[(C + nz[0],)](ids, counts, buf, M, C, numel, cuts[0], TB=tb, WIDTH=width,
                      TOPK=topk, W2=W2, E_POW2=E_POW2, ZB=ZB, num_warps=4)  # fmt: skip
    if not fuse2:
        _s2[(NJ + nz[1],)](counts, offs, tot, C, buf, numel, NJ, cuts[1], C_POW2=triton.next_power_of_2(C),
                           EC=ec2, E_POW2=E_POW2, ZB=ZB, num_warps=2)  # fmt: skip
    _s3[(NP + nz[2],)](ids, w, counts if fuse2 else offs, tot, sorted_ids, sorted_w, sorted_eid, nvalid, M, C,
                       buf, numel, NP, cuts[2], EC=EC, ZB=ZB, TB=tb, WIDTH=width, TOPK=topk,
                       W2=W2, E_POW2=E_POW2, BM=block_size, NE=num_experts, FUSE2=fuse2, CBLK=32,
                       num_warps=4)  # fmt: skip
    _tile[(NT + nz[3],)](sorted_ids, nvalid, comp, a1_scale, M, buf, numel, NT, cuts[3],
                         SCALEN_PAD=SCALEN_PAD, ZB=ZB, num_warps=4)  # fmt: skip
