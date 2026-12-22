# SPDX-License-Identifier: Apache-2.0
"""The MoE front's tail inside the layer launch: what the routed experts and the
next layer's MoE tail need from the front GEMM.

A rank's front GEMM rows (``chain``'s front, merged in f32 here) are its 112
router experts | 448 latent-down rows | 768 shared gate + 768 shared up. Its
finished tiles go three ways:

router  f32 logits -> every rank's gather region [m, 896] (expert e of rank r at
        112 r + e)
latent  bf16 -> every rank's gather region [m, 3584]
shared  bf16 gate / up -> local scratch

then, a row a task: ``route_row`` copies the gathered latent into the experts'
input and picks the top 16 (SGLang's noaux_tc: rank by sigmoid(logit) + bias,
weights sigmoid(logit) renormalized); ``situ_row`` applies SiTU to the shared
gate / up (bf16, as the shared MLP rounds), and the shared down GEMM follows.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.mx import clamp_fp8, code_ceil, rcp_pow2
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_SYS,
    ballot,
    bf2_f32,
    bf16_pair,
    block_excl_scan,
    div_rn,
    fp8_pack4,
    hw_exp2,
    hw_rcp,
    ld_i32,
    popcount,
    read_lane_i32,
    rsrc,
    wave_umax,
    write_lane_i32,
    xshfl,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS
from sgl_amd_mono.common.sync import _spin
from sgl_amd_mono.kimi_k3.gfx950.attention.kda import ld_f32
from sgl_amd_mono.kimi_k31.gfx950.stages import coll

TP = 8
E, E_R = 896, 112  # experts, a rank's
LAT, L_R = 3584, 448
SI = 768  # shared intermediate a rank (2 shared experts x 3072 / TP)
R0, L0, S0 = 0, E_R, E_R + L_R  # column starts in a rank's front rows
NF = E_R + L_R + 2 * SI  # 2096
TOPK = 16
# a timeline build's finer tail points (``c["tl_fine"]``: the CTA's LDS record past the launch's own marks).
# A route row / group: its tiles' flags in, copies issued, picks made, ids out; a group's top-k: keys made
# ("k keys"), lists sorted ("k lists"). The sort: every row routed, pairs counted, blocks scanned. A situ row:
# its tiles' marks in. A shared down task: its rows' marks in.
FINE_MARKS = (
    "r flags",
    "r copy",
    "r topk",
    "r drain",
    "s spin",
    "s count",
    "s scan",
    "u flags",
    "d marks",
    "k keys",
    "k lists",
)


def _fine(c, name):
    if c.get("tl_fine") is not None:
        from sgl_amd_mono.kimi_k3.gfx950.stamps import stamp

        stamp(True, c["tl_fine"], c["tid"], FINE_MARKS.index(name))


LOG2E = 1.4426950408889634


def gathered_tiles(bn):
    """Front tiles holding router / latent columns (0 .. S0)."""
    return (S0 + bn - 1) // bn


# OPT_ROUTER_TILES (kimi_k31.opt): front row tile -> the router tiles' (columns, wave rows, wave columns)
ROUTER_TILE = {64: (32, 4, 2), 96: (64, 2, 4), 128: (32, 4, 2)}


def front_tiles(bn, rbn=None):
    """The front's column tiles: ``tnf`` in all, the first ``ntg`` hold router / latent columns (the flags'
    stride), the first ``ntr`` router columns, ``t0`` the first with shared columns. ``rbn`` (OPT_ROUTER_TILES):
    tiles 0 .. ntr - 1 are the router columns alone, ``rbn`` wide, and tile ntr + j starts at column L0 + j bn."""
    if rbn is None:
        return dict(
            tnf=(NF + bn - 1) // bn,
            ntg=gathered_tiles(bn),
            ntr=(L0 + bn - 1) // bn,
            t0=S0 // bn,
        )
    ntr = (L0 + rbn - 1) // rbn
    return dict(
        tnf=ntr + (NF - L0 + bn - 1) // bn,
        ntg=ntr + (S0 - L0 + bn - 1) // bn,
        ntr=ntr,
        t0=ntr + (S0 - L0) // bn,
    )


# ---- the routed experts' sort made in the launch (``sort`` builds), two kinds:
# "sgl"   bit for bit what SGLang's small-sort Triton kernel (sglang/kernels/ops/moe/moe_sorting_small.py,
#         _moe_sorting_small_kernel_sorted with EMIT_MX) hands aiter's 2-stage MoE: BM = 32 blocks, experts
#         ascending, a token's pair once per expert, plus the mxfp8 quant of the latent (pad id (TOPK << 24) | m).
# "aux16" aiter's BM = 16 aux sort (aiter.presorted_moe.register_presorted_moe, upstream mxmoe rows): the same
#         order in BM = 16 blocks, pad id m, plus m_indices (sorted row -> token, pad m) and reverse_sorted
#         ((token, slot) -> sorted row, = ``dest``); no quant (aiter's stage 1 quantizes the bf16 latent inline).
SORT_KINDS = ("sgl", "aux16")
SORT_BM = 32  # "sgl"
SORT_MAX_ROWS = 64  # a 64-bit token mask an expert (SGLang's patch covers M x 16 <= 1024 pairs: M <= 64)
SORT_MAX_ROWS_AUX16 = 480  # max(REQ_BUCKETS) * max(SUPPORTED_L) = 60 * 8


def sort_max_rows(kind):
    return SORT_MAX_ROWS_AUX16 if kind == "aux16" else SORT_MAX_ROWS


SCALE_COLS = (
    (LAT // 32 + 7) // 8
) * 8  # 112 e8m0 bytes a sorted row (SGLang's SCALEN_PAD)


def sort_bm(kind):
    assert kind in SORT_KINDS, kind
    return 16 if kind == "aux16" else SORT_BM


def sort_pad(kind, m):
    """The sorted-id word of a pad row."""
    return m if kind == "aux16" else (TOPK << 24) | m


def sort_layout(m, kind="sgl"):
    """Byte offsets in the sort buffer of bucket m, and its size. "sgl": SGLang's buffer sizes for M = m;
    "aux16": aiter's (``aux_sort_capacity``: every pair + BM - 1 pad rows an active expert)."""
    if kind == "aux16":
        p = m * TOPK
        bm = sort_bm(kind)
        maxp = (p + min(E, p) * (bm - 1) + bm - 1) // bm * bm
        sizes = dict(
            ids=4 * maxp,  # int32 (slot << 24) | token, pad m
            w=4 * maxp,  # f32, pad 0
            eids=4 * (maxp // bm),  # int32 expert a block
            nv=8,  # int32 [blocks x 16, m]
            mi=4 * maxp,  # int32 m_indices: token, pad m
            dest=4
            * p,  # int32 reverse_sorted: sorted row of pair p (the next launch resets those rows)
        )
        offs, at = {}, 0
        for k, n in sizes.items():
            offs[k] = at
            at += (n + 255) // 256 * 256
        return dict(offs=offs, maxp=maxp, nblk=maxp // bm, nbytes=at, kind=kind)
    p = m * TOPK
    maxp = p + E * SORT_BM - TOPK  # max_num_tokens_padded
    nblk = (maxp + SORT_BM - 1) // SORT_BM
    srows = ((maxp + 31) // 32) * 32
    sizes = dict(
        ids=4 * maxp,  # int32 (slot << 24) | token, pad (TOPK << 24) | m
        w=4 * maxp,  # f32, pad 0
        eids=4 * nblk,  # int32 expert a block
        nv=8,  # int32 [blocks x 32, m]
        q=m * LAT,  # fp8 e4m3fn [m, 3584], token-major
        qs=srows
        * SCALE_COLS,  # e8m0 [srows, 112], aiter's shuffle_scale layout, by sorted row
        ts=m * SCALE_COLS,  # e8m0 [m, 112] by token (the launch's own staging)
        dest=4
        * p,  # int32 sorted row of pair p (this launch's; the next one resets those rows to pad)
    )
    offs, at = {}, 0
    for k, n in sizes.items():
        offs[k] = at
        at += (n + 255) // 256 * 256
    return dict(offs=offs, maxp=maxp, nblk=nblk, srows=srows, nbytes=at, kind=kind)


SORT_HELPERS = 32  # CTAs that place the e8m0 codes (21.5 K byte stores at m = 12: too many for one CTA)


def sort_init(buf, m, kind="sgl"):
    """The sort buffer's resting state (host, once): every sorted row a pad row (``sort_pad``), weight 0
    (aux16: m_indices m). Each launch then turns its pairs' rows real and the next one turns them back
    (``sort_rows``), so the rows below num_valid are always this launch's pairs or pads, with no pad pass."""
    import torch

    ly = sort_layout(m, kind)
    o = ly["offs"]
    buf.zero_()
    buf[o["ids"] : o["ids"] + 4 * ly["maxp"]].view(torch.int32).fill_(sort_pad(kind, m))
    if kind == "aux16":
        buf[o["mi"] : o["mi"] + 4 * ly["maxp"]].view(torch.int32).fill_(m)


def _quant8(v):
    """Eight bf16 (an i32 x4 vector) of a 32-column group whose 4 quarters sit in 4 consecutive lanes ->
    (two dwords of E4M3FN bytes, the group's e8m0 code), as SGLang's _sorted_mx_quant: amax >= 1e-10, sf = amax
    x (1 / 448), code rounded up to a power of two, q = clamp(x / 2^(code - 127), +-448), RNE."""
    xs = [x for w in (v[0], v[1], v[2], v[3]) for x in bf2_f32(w)]
    amax = fx.Float32(0.0)
    for x in xs:
        amax = fx.max(
            amax, (x.bitcast(fx.Int32) & fx.Int32(0x7FFFFFFF)).bitcast(fx.Float32)
        )
    amax = fx.max(amax, xshfl(amax, 1))
    amax = fx.max(amax, xshfl(amax, 2))
    amax = fx.max(amax, fx.Float32(1e-10))
    code = code_ceil(amax * fx.Float32(1.0 / 448.0))
    r = rcp_pow2(code)  # x / 2^k == x x 2^-k exactly
    q = [clamp_fp8(x * r) for x in xs]
    return fp8_pack4(q[0], q[1], q[2], q[3]), fp8_pack4(q[4], q[5], q[6], q[7]), code


@flyc.jit
def finish_front(
    c, fbuf, sgu, m, r0, rb, n0, bn, band, t, nbf, smark, tnf, ntg=None, nlim=NF
):
    """Rows r0 .. r0 + rb of finished front tile t (columns n0 ..): router / latent
    columns to every rank, shared columns to local scratch; zero the tile; flag
    (this rank, band, t) on every rank and / or mark (band, t) locally. ``ntg``: the
    flags' stride (``front_tiles``; None: ``gathered_tiles(bn)``); ``nlim``: the tile's
    columns end there (a router tile of OPT_ROUTER_TILES: at L0)."""
    tid = c["tid"]
    rank = c["rank"]
    q4 = bn // 4
    ntg = gathered_tiles(bn) if ntg is None else ntg
    rgs = [c["rgat_of"](p) for p in range(TP)]
    lgs = [c["lgat_of"](p) for p in range(TP)]
    for it in range(tid, rb * q4, THREADS):
        row = r0 + it // q4
        col = n0 + 4 * (it % q4)
        if (row < m) & (col < nlim):
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(fbuf),
                    row * NF + col,
                    vec_width=4,
                    dtype=T.f32,
                    cache_modifier=CM_DEV,
                )
            )
            bo.buffer_store(
                fx.Vector.filled(4, 0.0, fx.Float32),
                rsrc(fbuf),
                row * NF + col,
                cache_modifier=CM_DEV,
            )
            words = fx.Vector.from_elements(
                [
                    bf16_pair(v[0], v[1]).bitcast(fx.Int32),
                    bf16_pair(v[2], v[3]).bitcast(fx.Int32),
                ],
                fx.Int32,
            )
            if col < L0:
                for p in range_constexpr(TP):
                    bo.buffer_store(
                        v,
                        rsrc(rgs[p].value),
                        row * E + rank * E_R + col,
                        cache_modifier=CM_SYS,
                    )
            if (col >= L0) & (col < S0):
                for p in range_constexpr(TP):
                    bo.buffer_store(
                        words,
                        rsrc(lgs[p].value),
                        (row * LAT + rank * L_R + col - L0) // 2,
                        cache_modifier=CM_SYS,
                    )
            if col >= S0:
                bo.buffer_store(
                    words,
                    rsrc(sgu),
                    (row * 2 * SI + col - S0) // 2,
                    cache_modifier=CM_DEV,
                )
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    # a partial tile's pieces past row m hold no rows: their band (>= nbf) would flag another rank's
    if (n0 < S0) & (r0 < m):
        coll.put_each_peer(c, [("fgf", (rank * nbf + band) * ntg + t, fx.Int32(1))])
    if (n0 + bn > S0) & (tid == 0) & (r0 < m):
        c["put"](smark, band * tnf + t, fx.Int32(1))


def _ld_sys(r, i):
    """One f32 of a peer region other ranks wrote (system scope: no stale cached line)."""
    return fx.Float32(
        bo.buffer_load(r, i, vec_width=1, dtype=T.f32, cache_modifier=CM_SYS)
    )


def _sigmoid(x):
    return hw_rcp(1.0 + hw_exp2(x * (-LOG2E)))


def _sigmoid_aiter(x):
    """aiter topk_reg_kernel's sigmoid bit for bit: ``rcpf(1.0f + exp2f(-C_LOG2E * x))`` with C_LOG2E a double
    literal, so the exponent is an fp64 product rounded once to f32 (an f32 product of the rounded constant
    differs by an ulp now and then: a weight off by ~1e-7 and, at a near tie, another expert)."""
    a = fx.Float32(fx.Float64(x) * fx.Float64(-1.44269504088896340736))
    return hw_rcp(1.0 + hw_exp2(a))


def _batcher(n):
    """Batcher's odd-even merge sort network on n (a power of two) slots: (a, b) pairs."""
    pairs = []
    p = 1
    while p < n:
        k = p
        while k >= 1:
            for j in range(k % p, n - k, 2 * k):
                for i in range(min(k, n - j - k)):
                    if (i + j) // (2 * p) == (i + j + k) // (2 * p):
                        pairs.append((i + j, i + j + k))
            k //= 2
        p *= 2
    return pairs


SLOTS = 16  # a lane's 14 candidates (896 / 64) padded to the network's width
NET = _batcher(SLOTS)


def _okey(v):
    """An order-preserving uint32 key of an f32 (larger float, larger key)."""
    b = v.bitcast(fx.Int32)
    return fx.Uint32((b < fx.Int32(0)).select(~b, b ^ fx.Int32(-2147483648)))


def _tie_rank(e):
    """aiter's ``legacy_topk_tie_rank`` (csrc/kernels/topk_softmax_kernels_group.cu): the order SGLang's top-k
    (``topk_reg_kernel``) breaks an exact score tie in, lower first; a bijection on 0 .. 895 into 0 .. 2047."""
    v4 = e >> 2
    ln = v4 & 63
    low2 = (ln & 3) ^ ((ln & 4) != 0).select(fx.Int32(3), fx.Int32(0))
    bit2 = (((ln >> 2) ^ (ln >> 3)) & 1) << 2
    lrank = ((~ln) & 0x38) | bit2 | low2
    return (lrank << 5) | (((v4 >> 6) << 2) | (e & 3))


@flyc.jit
def route_row(
    c,
    row,
    m,
    rbf,
    nbf,
    bn,
    bias,
    lat_out,
    topk_ids,
    topk_w,
    logits_out=None,
    qout=None,
    tscale=None,
    moe_out=None,
    cnt=None,
    cnt_word=0,
    slim=False,
):
    """The row's gathered latent -> the experts' input; top-16 of the gathered logits
    (and the logits themselves -> ``logits_out`` f32 [m, 896], for SGLang's own top-k).
    ``moe_out`` (sort builds): also the row of ``moe_out`` bf16 [m, 3584] zeroed (stage 2 accumulates), ids /
    weights at device scope, then one count in ``cnt`` word ``cnt_word`` (``sort_rows`` waits for m).
    ``qout`` ("sgl" sort builds): also the row's mxfp8 quant -> ``qout`` fp8 [m, 3584] and its e8m0 codes ->
    ``tscale`` [m, 112] by token. ``slim``: the same picks and weights from a lighter top-k: the tie rank and
    the expert in one word (what the pops compare anyway), the lane sort on its 14 real wires (the two pad
    wires of the 16-wire network never move)."""
    tid = c["tid"]
    lane, wave = tid % 64, tid // 64
    nt = gathered_tiles(bn)
    band = row // rbf
    if tid < TP * nt:
        c["poll"]([(c["fgf_own"], ((tid // nt) * nbf + band) * nt + tid % nt, 1)])
    gpu.barrier()
    _fine(c, "r flags")
    lg = rsrc(c["lgat_own"].value)
    rg = rsrc(c["rgat_own"].value)
    sorted_build = moe_out is not None
    cm_rt = CM_DEV if const_expr(sorted_build) else 0
    for u in range(tid, LAT // 8, THREADS):
        v = fx.Vector(
            bo.buffer_load(
                lg,
                (row * LAT + 8 * u) // 2,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_SYS,
            )
        )
        bo.buffer_store(v, rsrc(lat_out), (row * LAT + 8 * u) // 2)
        if const_expr(qout is not None):
            # LAT // 8 = 448 lanes, one round: a 32-column group is 4 consecutive lanes of one wave
            w0, w1, code = _quant8(v)
            bo.buffer_store(
                fx.Vector.from_elements([w0, w1], fx.Int32),
                rsrc(qout),
                (row * LAT + 8 * u) // 4,  # an i32 element index: 1 byte an fp8
            )
            if u % 4 == 0:
                bo.buffer_store(
                    fx.Int8(code),
                    rsrc(tscale),
                    row * SCALE_COLS + u // 4,
                    cache_modifier=CM_DEV,
                )
        if const_expr(sorted_build):
            z = fx.Int32(0)
            bo.buffer_store(
                fx.Vector.from_elements([z, z, z, z], fx.Int32),
                rsrc(moe_out),
                (row * LAT + 8 * u) // 2,
            )
    if const_expr(logits_out is not None):
        for e in range(tid, E, THREADS):
            bo.buffer_store(_ld_sys(rg, row * E + e), rsrc(logits_out), row * E + e)
    _fine(c, "r copy")
    if const_expr(slim):
        if wave == 0:
            _topk_slim(rg, row, lane, bias, topk_ids, topk_w, cm_rt)
    else:
        if wave == 0:
            # max-extraction (as the K3 K2 launch, mono/kimi-k31 05dfa48): each lane sorts its 14 candidates (expert
            # lane + 64 i; key descending, an exact tie by aiter's legacy tie rank, as SGLang's topk_reg_kernel), then
            # 16 rounds of a wave max pop the heads; pick k lands in lane k, ranked. Weights: sigmoid / sum in pick
            # order with an IEEE 1 / sum, as aiter's emit_legacy_ordered_topk.
            per = E // 64
            ks, ids, sg, rk = [], [], [], []
            for i in range_constexpr(per):
                e = lane + 64 * i
                s = _sigmoid_aiter(_ld_sys(rg, row * E + e))
                ks.append(_okey(s + ld_f32(bias, e)))
                ids.append(fx.Int32(e))
                sg.append(s.bitcast(fx.Int32))
                rk.append(_tie_rank(fx.Int32(e)))
            ks += [fx.Uint32(0)] * (SLOTS - per)
            ids += [fx.Int32(1023)] * (SLOTS - per)
            sg += [fx.Int32(0)] * (SLOTS - per)
            rk += [fx.Int32(4095)] * (SLOTS - per)
            for x, y in NET:
                first = (ks[x] > ks[y]) | ((ks[x] == ks[y]) & (rk[x] < rk[y]))
                kx, ky, ix, iy, sx, sy = ks[x], ks[y], ids[x], ids[y], sg[x], sg[y]
                rx, ry = rk[x], rk[y]
                ks[x], ks[y] = first.select(kx, ky), first.select(ky, kx)
                ids[x], ids[y] = first.select(ix, iy), first.select(iy, ix)
                sg[x], sg[y] = first.select(sx, sy), first.select(sy, sx)
                rk[x], rk[y] = first.select(rx, ry), first.select(ry, rx)
            ks = [fx.Int32(k) for k in ks] + [fx.Int32(0)]
            ids = ids + [fx.Int32(1023)]
            sg = sg + [fx.Int32(0)]
            rk = rk + [fx.Int32(4095)]
            tot, sel_i, sel_s = fx.Float32(0.0), fx.Int32(0), fx.Int32(0)
            for k in range_constexpr(TOPK):
                mx = wave_umax(ks[0])
                # among the heads at the max key, the lowest tie rank; rank and expert packed in one word
                best = wave_umax(
                    (ks[0] == mx).select(
                        ((fx.Int32(4095) - rk[0]) << 10) | ids[0], fx.Int32(0)
                    )
                )
                expert = best & 1023
                sig = read_lane_i32(
                    sg[0], expert % 64
                )  # the winner's sigmoid, before its lane pops its head
                hit = (ks[0] == mx) & (ids[0] == expert)
                ks = [hit.select(ks[i + 1], ks[i]) for i in range(SLOTS)] + [ks[-1]]
                ids = [hit.select(ids[i + 1], ids[i]) for i in range(SLOTS)] + [ids[-1]]
                sg = [hit.select(sg[i + 1], sg[i]) for i in range(SLOTS)] + [sg[-1]]
                rk = [hit.select(rk[i + 1], rk[i]) for i in range(SLOTS)] + [rk[-1]]
                tot = tot + sig.bitcast(fx.Float32)
                sel_i = write_lane_i32(expert, k, sel_i)
                sel_s = write_lane_i32(sig, k, sel_s)
            inv = div_rn(
                fx.Float32(1.0), tot, hw_rcp(tot)
            )  # IEEE 1 / sum (aiter: routed_scaling_factor / total)
            if lane < TOPK:
                bo.buffer_store(
                    sel_i, rsrc(topk_ids), row * TOPK + lane, cache_modifier=cm_rt
                )
                bo.buffer_store(
                    sel_s.bitcast(fx.Float32) * inv,
                    rsrc(topk_w),
                    row * TOPK + lane,
                    cache_modifier=cm_rt,
                )
    _fine(c, "r topk")
    if const_expr(sorted_build):
        # the row's ids / weights / codes out of this CTA before it counts (sort_rows reads them on one CTA)
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        _fine(c, "r drain")
        if tid == 0:
            ptr = fx.inttoptr(
                fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
                cnt + fx.Int64(cnt_word * 4),
            )
            fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent")
    gpu.barrier()


@flyc.jit
def _topk_slim(rg, row, lane, bias, topk_ids, topk_w, cm_rt):
    """``route_row``'s top-16 (same picks, same order, same weights): a candidate is (key, tie word, sigmoid),
    the tie word ((4095 - tie rank) << 10) | expert, larger first on equal keys; a spent lane's head is
    (0, 1023, 0), as the 16-wire lists' pad slots."""
    per = E // 64
    ks, pk, sg = [], [], []
    for i in range_constexpr(per):
        e = lane + 64 * i
        s = _sigmoid_aiter(_ld_sys(rg, row * E + e))
        ks.append(_okey(s + ld_f32(bias, e)))
        pk.append(((fx.Int32(4095) - _tie_rank(fx.Int32(e))) << 10) | fx.Int32(e))
        sg.append(s.bitcast(fx.Int32))
    for x, y in NET:
        if const_expr(y < per):
            first = (ks[x] > ks[y]) | ((ks[x] == ks[y]) & (pk[x] > pk[y]))
            kx, ky, px, py, sx, sy = ks[x], ks[y], pk[x], pk[y], sg[x], sg[y]
            ks[x], ks[y] = first.select(kx, ky), first.select(ky, kx)
            pk[x], pk[y] = first.select(px, py), first.select(py, px)
            sg[x], sg[y] = first.select(sx, sy), first.select(sy, sx)
    ks = [fx.Int32(k) for k in ks] + [fx.Int32(0)]
    pk = pk + [fx.Int32(1023)]
    sg = sg + [fx.Int32(0)]
    tot, sel_i, sel_s = fx.Float32(0.0), fx.Int32(0), fx.Int32(0)
    for k in range_constexpr(TOPK):
        mx = wave_umax(ks[0])
        best = wave_umax((ks[0] == mx).select(pk[0], fx.Int32(0)))
        expert = best & 1023
        sig = read_lane_i32(sg[0], expert % 64)
        hit = (ks[0] == mx) & (pk[0] == best)
        ks = [hit.select(ks[i + 1], ks[i]) for i in range(per)] + [ks[-1]]
        pk = [hit.select(pk[i + 1], pk[i]) for i in range(per)] + [pk[-1]]
        sg = [hit.select(sg[i + 1], sg[i]) for i in range(per)] + [sg[-1]]
        tot = tot + sig.bitcast(fx.Float32)
        sel_i = write_lane_i32(expert, k, sel_i)
        sel_s = write_lane_i32(sig, k, sel_s)
    inv = div_rn(fx.Float32(1.0), tot, hw_rcp(tot))
    if lane < TOPK:
        bo.buffer_store(sel_i, rsrc(topk_ids), row * TOPK + lane, cache_modifier=cm_rt)
        bo.buffer_store(
            sel_s.bitcast(fx.Float32) * inv,
            rsrc(topk_w),
            row * TOPK + lane,
            cache_modifier=cm_rt,
        )


# ---- OPT_TAIL_GROUPS (kimi_k31.opt): the aux16 tail past SORT_MAX_ROWS rows on a few "group" CTAs. A group takes
# GROUP_ROWS rows: wave w < GROUP_ROWS makes row w's top-k as soon as the router tiles are in (not the latent
# tiles), wave GROUP_ROWS + w copies row w's latent and logits meanwhile. The sort is made by the groups together
# instead of one CTA: an expert's pair count is a device atomic (its return value the pair's rank in the expert,
# in the order the atomics land: ``sort_rows``' order-free scatter), every group scans the 896 counts itself and
# scatters its own pairs. The route rows' CTAs are then free: the shared down tasks start behind nothing.
GROUP_ROWS = 4
HEAD_SLOTS = (
    E // 64 + 1
)  # a lane's sorted candidates and the spent lane's pad, (key, tie word) each
GROUP_MAX_ROWS = 128


def route_groups(m):
    return (m + GROUP_ROWS - 1) // GROUP_ROWS


def groups_bit(m):
    """The option bit that puts a bucket of m rows on group CTAs (kimi_k31.opt)."""
    from sgl_amd_mono.kimi_k31.opt import OPT_TAIL_GROUPS, OPT_TAIL_GROUPS_SMALL

    return OPT_TAIL_GROUPS_SMALL if m <= SORT_MAX_ROWS else OPT_TAIL_GROUPS


def tail_mode(opt, m, sort, gf, nf, n_s):
    """The tail of a build of m rows with ``sort``, front config ``gf`` (``nf`` columns) and n_s shared down
    tasks under option word ``opt``: 0 as ever, 1 on group CTAs (``groups_apply``), 3 on group CTAs with the
    router columns on their own tiles (OPT_ROUTER_TILES: one front row tile, and the groups still clear of the
    front's tasks)."""
    from sgl_amd_mono.kimi_k31.opt import OPT_ROUTER_TILES

    assert nf == NF
    tm = (m + gf.bm - 1) // gf.bm
    on = opt & groups_bit(m)
    if not groups_apply(on, m, sort, tm * front_tiles(gf.bn)["tnf"] * gf.ks, n_s):
        return 0
    if opt & OPT_ROUTER_TILES and tm == 1 and gf.bm in ROUTER_TILE:
        n_f = front_tiles(gf.bn, ROUTER_TILE[gf.bm][0])["tnf"] * gf.ks
        if groups_apply(on, m, sort, n_f, n_s):
            return 3
    return 1


def groups_apply(on, m, sort, n_f, n_s):
    """Whether the bucket's group bit (``on``: opt & ``groups_bit(m)``) applies to a build of m rows with
    ``sort``, n_f front tasks (on the last CTAs) and n_s shared down tasks: the groups on CTAs 0 ..
    route_groups(m) - 1 clear of the front's tasks and of the situ rows' CTAs, the shared down tasks after them
    in one round."""
    n_g = route_groups(m)
    return bool(
        on
        and sort == "aux16"
        and m <= GROUP_MAX_ROWS
        and n_g + n_s <= BLOCKS
        and n_g <= BLOCKS - max(n_f, m)
    )


def _topk_pre(lane, bias):
    """What a lane's candidates need besides their logits (issued before the wait for the router tiles): the
    biases and the tie words ((4095 - tie rank) << 10) | expert of experts lane + 64 i."""
    per = E // 64
    bs = [ld_f32(bias, lane + 64 * i) for i in range(per)]
    pk = [
        ((fx.Int32(4095) - _tie_rank(lane + 64 * i)) << 10) | (lane + 64 * i)
        for i in range(per)
    ]
    return bs, pk


@flyc.jit
def _topk_wave(c, xs, lane, bs, pk0, hd, sg):
    """``_topk_slim``'s picks and weights for one wave's row (``xs``: the lane's logits, experts lane + 64 i) ->
    (expert of pick k in lane k, its weight). A lane sorts its candidates by key alone; only when some lane
    holds two equal keys are they sorted again with the tie words (the same lists then as ``_topk_slim``'s).
    The sorted (key, tie word) lists sit in LDS (``hd``: 64 x HEAD_SLOTS pairs, the spent lane's pad last) and a
    pop moves the popped lane's read position; a pop takes the second wave maximum (the tie words) only when
    two lanes' heads hold the maximum key. An expert's sigmoid waits in LDS (``sg``: E words) for the 16 picks."""
    per = E // 64
    ks = []
    for i in range_constexpr(per):
        e = lane + 64 * i
        s = _sigmoid_aiter(xs[i])
        ks.append(_okey(s + bs[i]))
        fx.ptr_store(s.bitcast(fx.Int32), sg + e)
    pk = list(pk0)
    _fine(c, "k keys")
    for x, y in NET:
        if const_expr(y < per):
            first = ks[x] >= ks[y]
            kx, ky, px, py = ks[x], ks[y], pk[x], pk[y]
            ks[x], ks[y] = first.select(kx, ky), first.select(ky, kx)
            pk[x], pk[y] = first.select(px, py), first.select(py, px)
    h = lane * (HEAD_SLOTS * 2)
    tie = ks[0] == ks[1]
    for i in range_constexpr(per):
        fx.ptr_store(fx.Int32(ks[i]), hd + h + 2 * i)
        fx.ptr_store(pk[i], hd + h + 2 * i + 1)
        if const_expr(1 <= i < per - 1):
            tie = tie | (ks[i] == ks[i + 1])
    fx.ptr_store(fx.Int32(0), hd + h + 2 * per)
    fx.ptr_store(fx.Int32(1023), hd + h + 2 * per + 1)
    if ballot(tie) != fx.Int64(0):
        k2, p2 = list(ks), list(pk)
        for x, y in NET:
            if const_expr(y < per):
                first = (k2[x] > k2[y]) | ((k2[x] == k2[y]) & (p2[x] > p2[y]))
                kx, ky, px, py = k2[x], k2[y], p2[x], p2[y]
                k2[x], k2[y] = first.select(kx, ky), first.select(ky, kx)
                p2[x], p2[y] = first.select(px, py), first.select(py, px)
        for i in range_constexpr(per):
            fx.ptr_store(fx.Int32(k2[i]), hd + h + 2 * i)
            fx.ptr_store(p2[i], hd + h + 2 * i + 1)
    hk = fx.ptr_load(hd + h)
    hp = fx.ptr_load(hd + h + 1)
    sel_i = fx.Int32(0)
    _fine(c, "k lists")
    for k in range_constexpr(TOPK):
        mx = wave_umax(hk)
        at = hk == mx
        bal = ballot(at)
        best = read_lane_i32(hp, fx.Int32(fx.cttz(bal)))
        if (bal & (bal - fx.Int64(1))) != fx.Int64(0):
            best = wave_umax(at.select(hp, fx.Int32(0)))
        hit = at & (hp == best)
        h = h + hit.select(fx.Int32(2), fx.Int32(0))
        hk = fx.ptr_load(hd + h)
        hp = fx.ptr_load(hd + h + 1)
        sel_i = write_lane_i32(best & 1023, k, sel_i)
    sig = fx.ptr_load(sg + sel_i)
    tot = fx.Float32(0.0)
    for k in range_constexpr(TOPK):
        tot = tot + read_lane_i32(sig, k).bitcast(fx.Float32)
    inv = div_rn(fx.Float32(1.0), tot, hw_rcp(tot))
    return sel_i, sig.bitcast(fx.Float32) * inv


@flyc.jit
def route_group(
    c,
    g,
    m,
    rbf,
    nbf,
    bn,
    bias,
    lat_out,
    topk_ids,
    topk_w,
    logits_out,
    moe_out,
    sbuf,
    lay,
    ecnt,
    emark,
    rmark,
    hd,
    sg,
    bbl,
    scan_a,
    nt=None,
    ntr=None,
):
    """Group CTA g of ``route_groups(m)`` (OPT_TAIL_GROUPS): ``route_row`` for rows GROUP_ROWS g .. and the
    group's share of the aux16 sort (``sort_rows``' order-free variant: same blocks, an expert's pairs in the
    order their atomics land). Scratch: ``ecnt`` int32 [E] (group 0 zeroes it, then puts ``emark``), ``rmark``
    [m] (a row's ids / weights / expert counts are in). LDS: ``hd`` GROUP_ROWS x 64 x HEAD_SLOTS x 2 words,
    ``sg`` GROUP_ROWS x E, ``bbl`` E, ``scan_a`` WAVES. Up to SORT_MAX_ROWS rows (OPT_TAIL_GROUPS_SMALL) the
    sort is ``sort_rows``' ordered one, bit for bit: ``ecnt`` int32 [E, 2] holds an expert's rows as a mask
    (atomic ORs), its popcount the pair count, the bits below a pair's row its rank. ``nt`` / ``ntr``: the
    gathered tiles and the router tiles among them (``front_tiles``; None: those of uniform ``bn`` tiles)."""
    tid = c["tid"]
    lane, wave = tid % 64, tid // 64
    ng = route_groups(m)
    if const_expr(nt is None):
        nt = gathered_tiles(bn)
        ntr = (L0 + bn - 1) // bn  # the tiles holding router columns
    nth = (
        nt if TP * nt <= 64 else (nt + 1) // 2
    )  # a copy lane polls one tile's flag, or two
    per = E // 64
    kw = wave % GROUP_ROWS
    row = g * GROUP_ROWS + kw
    live = row < m
    is_k = live & (wave < GROUP_ROWS)
    is_c = live & (wave >= GROUP_ROWS)
    pair = is_k & (lane < TOPK)
    band = fx.min(row, m - 1) // rbf
    assert lay["kind"] == "aux16" and TP * nth <= 64 and TP * ntr <= 64
    bm = sort_bm(lay["kind"])
    o = lay["offs"]
    a_ids = sbuf + fx.Int64(o["ids"])
    a_w = sbuf + fx.Int64(o["w"])
    a_eids = sbuf + fx.Int64(o["eids"])
    a_nv = sbuf + fx.Int64(o["nv"])
    a_dest = sbuf + fx.Int64(o["dest"])
    a_mi = sbuf + fx.Int64(o["mi"])
    ordered = m <= SORT_MAX_ROWS
    ew = 2 if ordered else 1
    p = fx.min(row * TOPK + lane, m * TOPK - 1)
    # 0. the previous launch's pair rows back to pad, the expert counts to 0: long before the front is in
    # (device scope: a plain store may sit in this CTA's cache past another group's store to the same row)
    old = ld_i32(a_dest, p, CM_DEV)
    if pair:
        bo.buffer_store(fx.Int32(m), rsrc(a_ids), old, cache_modifier=CM_DEV)
        bo.buffer_store(fx.Float32(0.0), rsrc(a_w), old, cache_modifier=CM_DEV)
        bo.buffer_store(fx.Int32(m), rsrc(a_mi), old, cache_modifier=CM_DEV)
    if g == 0:
        for i in range(tid, ew * E, THREADS):
            bo.buffer_store(fx.Int32(0), rsrc(ecnt), i, cache_modifier=CM_DEV)
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if (g == 0) & (tid == 0):
        c["put"](emark, 0, fx.Int32(1))
    bs, pk0 = _topk_pre(lane, bias)
    # 1. a top-k wave: the counts zeroed, its row's router tiles in from every rank; a copy wave: every gathered tile
    if is_k & (lane == 0):
        c["poll"]([(emark, 0, 1)])
    if is_k & (lane < TP * ntr):
        c["poll"]([(c["fgf_own"], ((lane // ntr) * nbf + band) * nt + lane % ntr, 1)])
    if const_expr(nth == nt):
        if is_c & (lane < TP * nt):
            c["poll"]([(c["fgf_own"], ((lane // nt) * nbf + band) * nt + lane % nt, 1)])
    else:
        if is_c & (lane < TP * nth):
            fb = ((lane // nth) * nbf + band) * nt
            c["poll"](
                [
                    (c["fgf_own"], fb + fx.min(2 * (lane % nth) + k, nt - 1), 1)
                    for k in range(2)
                ]
            )
    # 2. copy waves: the row's latent -> the experts' input, its MoE output row zeroed, its logits out
    if is_c:
        lg = rsrc(c["lgat_own"].value)
        nr = LAT // 8 // 64
        vs = [
            fx.Vector(
                bo.buffer_load(
                    lg,
                    (row * LAT + 8 * (lane + 64 * k)) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_SYS,
                )
            )
            for k in range_constexpr(nr)
        ]
        z = fx.Int32(0)
        for k in range_constexpr(nr):
            bo.buffer_store(
                vs[k], rsrc(lat_out), (row * LAT + 8 * (lane + 64 * k)) // 2
            )
            bo.buffer_store(
                fx.Vector.from_elements([z, z, z, z], fx.Int32),
                rsrc(moe_out),
                (row * LAT + 8 * (lane + 64 * k)) // 2,
            )
        if const_expr(logits_out is not None):
            rgc = rsrc(c["rgat_own"].value)
            q4 = E // 4
            lr = (q4 + 63) // 64
            lv = [
                fx.Vector(
                    bo.buffer_load(
                        rgc,
                        row * E + 4 * fx.min(lane + 64 * k, q4 - 1),
                        vec_width=4,
                        dtype=T.f32,
                        cache_modifier=CM_SYS,
                    )
                )
                for k in range_constexpr(lr)
            ]
            for k in range_constexpr(lr):
                if lane + 64 * k < q4:
                    bo.buffer_store(
                        lv[k], rsrc(logits_out), row * E + 4 * (lane + 64 * k)
                    )
    # 3. top-k waves: the picks; ids / weights out, an atomic an expert count (its old value: the pair's rank)
    sel = fx.Int32(0)
    wgt = fx.Float32(0.0)
    rk = fx.Int32(0)
    if is_k:
        _fine(c, "r flags")
        rgk = rsrc(c["rgat_own"].value)
        sel, wgt = _topk_wave(
            c,
            [_ld_sys(rgk, row * E + lane + 64 * i) for i in range_constexpr(per)],
            lane,
            bs,
            pk0,
            hd + kw * (64 * HEAD_SLOTS * 2),
            sg + kw * E,
        )
        _fine(c, "r topk")
        if lane < TOPK:
            bo.buffer_store(
                sel, rsrc(topk_ids), row * TOPK + lane, cache_modifier=CM_DEV
            )
            bo.buffer_store(wgt, rsrc(topk_w), row * TOPK + lane, cache_modifier=CM_DEV)
            if const_expr(ordered):
                eptr = fx.inttoptr(
                    fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
                    ecnt + fx.Int64(sel * 2 + row // 32) * 4,
                )
                fx.llvm.atomic_or(eptr, fx.Int32(1) << (row % 32), syncscope="agent")
            else:
                eptr = fx.inttoptr(
                    fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
                    ecnt + fx.Int64(sel) * 4,
                )
                rk = fx.llvm.atomic_add(eptr, fx.Int32(1), syncscope="agent")
        rocdl.s_waitcnt(vmcnt=0)
        if lane == 0:
            c["put"](rmark, row, fx.Int32(1))
        _fine(c, "r drain")
    # 4. every row's counts in
    if tid < m:
        c["poll"]([(rmark, tid, 1)])
    gpu.barrier()
    _fine(c, "s spin")
    # 5. pairs -> blocks an expert -> blocks before it (every group makes the scan: experts tid and THREADS + tid,
    # their block counts packed in one word, fewer than 2^15 blocks in all)
    e1 = tid + THREADS
    has1 = e1 < E
    if const_expr(ordered):
        # the masks of the scan's two experts and of the lane's pick (a pair lane), issued together
        e1c = fx.min(e1, E - 1)
        mk = [
            ld_i32(ecnt, 2 * e + h, CM_DEV) for e in (tid, e1c, sel) for h in range(2)
        ]
        c0 = popcount(fx.Uint32(mk[0])) + popcount(fx.Uint32(mk[1]))
        c1 = has1.select(
            popcount(fx.Uint32(mk[2])) + popcount(fx.Uint32(mk[3])), fx.Int32(0)
        )
        low = row < 32
        ml = low.select((fx.Int32(1) << fx.min(row, 31)) - fx.Int32(1), fx.Int32(-1))
        mh = low.select(fx.Int32(0), (fx.Int32(1) << fx.max(row - 32, 0)) - fx.Int32(1))
        rk = popcount(fx.Uint32(mk[4] & ml)) + popcount(fx.Uint32(mk[5] & mh))
    else:
        c0 = ld_i32(ecnt, tid, CM_DEV)
        c1 = has1.select(ld_i32(ecnt, fx.min(e1, E - 1), CM_DEV), fx.Int32(0))
    b0 = (c0 + bm - 1) // bm
    b1 = (c1 + bm - 1) // bm
    xs, ns = block_excl_scan(b0 | (b1 << 16), lane, wave, scan_a)
    bb0 = xs & 0xFFFF
    bb1 = (ns & 0xFFFF) + (xs >> 16)
    fx.ptr_store(bb0, bbl + tid)
    if has1:
        fx.ptr_store(bb1, bbl + e1)
    gpu.barrier()
    _fine(c, "s scan")
    # 6. the group's pairs; then expert e's blocks (group e % groups) and num_valid
    if pair:
        dest = fx.ptr_load(bbl + sel) * bm + rk
        bo.buffer_store((lane << 24) | row, rsrc(a_ids), dest)
        bo.buffer_store(wgt, rsrc(a_w), dest)
        bo.buffer_store(row, rsrc(a_mi), dest)
        bo.buffer_store(dest, rsrc(a_dest), row * TOPK + lane, cache_modifier=CM_DEV)
    if tid % ng == g:
        for k in range(b0):
            bo.buffer_store(fx.Int32(tid), rsrc(a_eids), bb0 + k)
    if has1 & (e1 % ng == g):
        for k in range(b1):
            bo.buffer_store(fx.Int32(e1), rsrc(a_eids), bb1 + k)
    if (g == 0) & (tid == 0):
        bo.buffer_store(((ns & 0xFFFF) + (ns >> 16)) * bm, rsrc(a_nv), 0)
        bo.buffer_store(fx.Int32(m), rsrc(a_nv), 1)


def _situ(g, u):
    # SiTU(g, u) = 2 tanh(g / 4) (1 + tanh(g / 2)) x 25 tanh(u / 25)  (beta 4, linear beta 25)
    def tanh(x):
        e2 = hw_exp2(x * (2.0 * LOG2E))
        return (e2 - 1.0) * hw_rcp(e2 + 1.0)

    return (2.0 * tanh(g * 0.25)) * (1.0 + tanh(g * 0.5)) * (25.0 * tanh(u * 0.04))


@flyc.jit
def situ_row(c, row, m, rbf, tnf, bn, sgu, smark, hbuf, hmark, t0=None):
    """SiTU of the row's shared gate / up (bf16 in, bf16 out) -> hbuf; mark the row. ``t0``: the first
    tile with shared columns (``front_tiles``; None: of uniform ``bn`` tiles)."""
    tid = c["tid"]
    t0 = S0 // bn if t0 is None else t0
    band = row // rbf
    if tid < tnf - t0:
        c["poll"]([(smark, band * tnf + t0 + tid, 1)])
    gpu.barrier()
    _fine(c, "u flags")
    for u in range(tid, SI // 4, THREADS):
        gv = fx.Vector(
            bo.buffer_load(
                rsrc(sgu),
                (row * 2 * SI + 4 * u) // 2,
                vec_width=2,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        uv = fx.Vector(
            bo.buffer_load(
                rsrc(sgu),
                (row * 2 * SI + SI + 4 * u) // 2,
                vec_width=2,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        gs = [x for w in (gv[0], gv[1]) for x in bf2_f32(w)]
        us = [x for w in (uv[0], uv[1]) for x in bf2_f32(w)]
        h = [_situ(gs[e], us[e]) for e in range(4)]
        words = fx.Vector.from_elements(
            [
                bf16_pair(h[0], h[1]).bitcast(fx.Int32),
                bf16_pair(h[2], h[3]).bitcast(fx.Int32),
            ],
            fx.Int32,
        )
        bo.buffer_store(
            words, rsrc(hbuf), (row * SI + 4 * u) // 2, cache_modifier=CM_DEV
        )
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if tid == 0:
        c["put"](hmark, row, fx.Int32(1))


@flyc.jit
def sort_rows(
    c,
    tid,
    m,
    cnt,
    cnt_word,
    lc_word,
    topk_ids,
    topk_w,
    sbuf,
    lay,
    srtmk,
    masks,
    bbl,
    scan_a,
    scan_b,
):
    """One CTA (sort builds): once the m rows of this launch are routed (``route_row`` counts each in ``cnt``
    word ``cnt_word``; this CTA counts its launches in word ``lc_word``, so the target is launches x m), the
    routed experts' sort in ``sbuf`` (``sort_layout(m)``) exactly as SGLang's small-sort kernel: experts
    ascending, a block of SORT_BM rows one expert, an expert's pairs by token (a token picks an expert at most
    once, so pair order = token order) then pad rows (TOPK << 24) | m / weight 0; num_valid = [blocks x
    SORT_BM, m]. Pads are never written in bulk: the buffer rests all pad (``sort_init``), this launch first
    turns the previous launch's pair rows (``dest``) back to pad, then writes its own and their rows -> ``dest``,
    then puts ``srtmk`` for ``place_codes``. Every global word it reads is loaded up front (m is static).
    ``lay["kind"]`` "aux16": aiter's BM16 aux sort instead (``sort_layout``): blocks of 16, pad id m, and
    m_indices (``mi``) real / reset alongside the ids; ``dest`` is its reverse_sorted; no ``srtmk``.
    For ``aux16`` with ``m > SORT_MAX_ROWS``, uses order-free LDS atomic count/scatter in ``masks[0..E-1]``.
    LDS: ``masks`` 2 x E words, ``bbl`` E words, ``scan_a`` / ``scan_b`` WAVES words each."""
    lane, wave = tid % 64, tid // 64
    p_n = m * TOPK
    o = lay["offs"]
    aux16 = lay["kind"] == "aux16"
    bm = sort_bm(lay["kind"])
    a_ids = sbuf + fx.Int64(o["ids"])
    a_w = sbuf + fx.Int64(o["w"])
    a_eids = sbuf + fx.Int64(o["eids"])
    a_nv = sbuf + fx.Int64(o["nv"])
    a_dest = sbuf + fx.Int64(o["dest"])
    a_mi = sbuf + fx.Int64(o.get("mi", 0))  # aux16 only
    pad = fx.Int32(sort_pad(lay["kind"], m))
    pr = (p_n + THREADS - 1) // THREADS  # pair rounds (static)
    # the previous launch's pair rows: loaded (and reset) while this launch's rows are still being routed
    old_d = [
        ld_i32(a_dest, fx.min(tid + k * THREADS, p_n - 1), CM_DEV)
        for k in range_constexpr(pr)
    ]
    for k in range_constexpr(pr):
        if tid + k * THREADS < p_n:
            bo.buffer_store(pad, rsrc(a_ids), old_d[k])
            bo.buffer_store(fx.Float32(0.0), rsrc(a_w), old_d[k])
            if const_expr(aux16):
                bo.buffer_store(fx.Int32(m), rsrc(a_mi), old_d[k])
    for i in range(tid, 2 * E, THREADS):
        fx.ptr_store(fx.Int32(0), masks + i)
    # 1. every row of this launch routed
    if tid == 0:
        lptr = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
            cnt + fx.Int64(lc_word * 4),
        )
        old = fx.llvm.atomic_add(lptr, fx.Int32(1), syncscope="agent")
        target = (old + 1) * m
        _spin(lambda: ld_i32(cnt, cnt_word, CM_DEV), lambda v: (v - target) < 0)
    gpu.barrier()
    _fine(c, "s spin")
    # 2. this launch's ids / weights, all at once
    es, ws = [], []
    for k in range_constexpr(pr):
        p = fx.min(tid + k * THREADS, p_n - 1)
        es.append(ld_i32(topk_ids, p, CM_DEV))
        ws.append(
            fx.Float32(
                bo.buffer_load(
                    rsrc(topk_w), p, vec_width=1, dtype=T.f32, cache_modifier=CM_DEV
                )
            )
        )
    atomic_aux16 = aux16 and m > SORT_MAX_ROWS
    if const_expr(atomic_aux16):
        # 3. pair count per expert in masks[0..E-1] (order-free aux16 supports any m <= SORT_MAX_ROWS_AUX16)
        for k in range_constexpr(pr):
            p = tid + k * THREADS
            if p < p_n:
                fx.llvm.atomic_add(
                    masks + es[k],
                    fx.Int32(1),
                    syncscope="workgroup",
                )
        gpu.barrier()
        _fine(c, "s count")
        # 4. pairs -> blocks an expert -> blocks before it, resetting masks[0..E-1] to 0 for step 5
        e1 = tid + THREADS
        has1 = e1 < E
        c0 = fx.ptr_load(masks + tid)
        c1 = has1.select(fx.ptr_load(masks + fx.min(e1, E - 1)), fx.Int32(0))
        fx.ptr_store(fx.Int32(0), masks + tid)
        if has1:
            fx.ptr_store(fx.Int32(0), masks + e1)
        b0 = (c0 + bm - 1) // bm
        b1 = (c1 + bm - 1) // bm
        x0, n0 = block_excl_scan(b0, lane, wave, scan_a)
        x1, n1 = block_excl_scan(b1, lane, wave, scan_b)
        bb0, bb1 = x0, n0 + x1
        fx.ptr_store(bb0, bbl + tid)
        if has1:
            fx.ptr_store(bb1, bbl + e1)
        for k in range(b0):
            bo.buffer_store(fx.Int32(tid), rsrc(a_eids), bb0 + k)
        if has1:
            for k in range(b1):
                bo.buffer_store(fx.Int32(e1), rsrc(a_eids), bb1 + k)
        if tid == 0:
            bo.buffer_store((n0 + n1) * bm, rsrc(a_nv), 0)
            bo.buffer_store(fx.Int32(m), rsrc(a_nv), 1)
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        _fine(c, "s scan")
        # 5. scatter pairs with per-expert atomic rank in masks[0..E-1]
        for k in range_constexpr(pr):
            p = tid + k * THREADS
            if p < p_n:
                e = es[k]
                t = p // TOPK
                s = p % TOPK
                rank = fx.llvm.atomic_add(
                    masks + e,
                    fx.Int32(1),
                    syncscope="workgroup",
                )
                dest = fx.ptr_load(bbl + e) * bm + rank
                bo.buffer_store((s << 24) | t, rsrc(a_ids), dest)
                bo.buffer_store(ws[k], rsrc(a_w), dest)
                bo.buffer_store(t, rsrc(a_mi), dest)
                bo.buffer_store(dest, rsrc(a_dest), p, cache_modifier=CM_DEV)
    else:
        # 3. an expert's tokens, as a 64-bit mask (order free: the bits are the same whoever sets them first)
        for k in range_constexpr(pr):
            p = tid + k * THREADS
            if p < p_n:
                t = p // TOPK
                fx.llvm.atomic_or(
                    masks + es[k] * 2 + t // 32,
                    fx.Int32(1) << (t % 32),
                    syncscope="workgroup",
                )
        gpu.barrier()

        # 4. pairs -> blocks an expert -> blocks before it (experts tid and THREADS + tid)
        def count(e):
            return popcount(fx.Uint32(fx.ptr_load(masks + 2 * e))) + popcount(
                fx.Uint32(fx.ptr_load(masks + 2 * e + 1))
            )

        e1 = tid + THREADS
        has1 = e1 < E
        c0 = count(tid)
        c1 = has1.select(count(fx.min(e1, E - 1)), fx.Int32(0))
        b0 = (c0 + bm - 1) // bm
        b1 = (c1 + bm - 1) // bm
        x0, n0 = block_excl_scan(b0, lane, wave, scan_a)
        x1, n1 = block_excl_scan(b1, lane, wave, scan_b)
        bb0, bb1 = x0, n0 + x1
        fx.ptr_store(bb0, bbl + tid)
        if has1:
            fx.ptr_store(bb1, bbl + e1)
        for k in range(b0):
            bo.buffer_store(fx.Int32(tid), rsrc(a_eids), bb0 + k)
        if has1:
            for k in range(b1):
                bo.buffer_store(fx.Int32(e1), rsrc(a_eids), bb1 + k)
        if tid == 0:
            bo.buffer_store((n0 + n1) * bm, rsrc(a_nv), 0)
            bo.buffer_store(fx.Int32(m), rsrc(a_nv), 1)
        # the resets above land before any of this launch's rows (one CTA: drained, then a barrier)
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        # 5. the real pairs: rank in the expert = its tokens below t
        for k in range_constexpr(pr):
            p = tid + k * THREADS
            if p < p_n:
                e = es[k]
                t = p // TOPK
                s = p % TOPK
                lo = fx.ptr_load(masks + 2 * e)
                hi = fx.ptr_load(masks + 2 * e + 1)
                low = t < 32
                ml = low.select(
                    (fx.Int32(1) << fx.min(t, 31)) - fx.Int32(1), fx.Int32(-1)
                )
                mh = low.select(
                    fx.Int32(0), (fx.Int32(1) << fx.max(t - 32, 0)) - fx.Int32(1)
                )
                rank = popcount(fx.Uint32(lo & ml)) + popcount(fx.Uint32(hi & mh))
                dest = fx.ptr_load(bbl + e) * bm + rank
                bo.buffer_store((s << 24) | t, rsrc(a_ids), dest)
                bo.buffer_store(ws[k], rsrc(a_w), dest)
                if const_expr(aux16):
                    bo.buffer_store(t, rsrc(a_mi), dest)
                bo.buffer_store(dest, rsrc(a_dest), p, cache_modifier=CM_DEV)
    # 6. the rows out (device scope), then place_codes may read them ("sgl"; aux16 has no codes to place)
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if const_expr(not aux16):
        if tid == 0:
            c["put"](srtmk, 0, fx.Int32(1))


@flyc.jit
def place_codes(c, tid, h, m, sbuf, lay, srtmk):
    """Helper CTA h of SORT_HELPERS (sort builds): once ``sort_rows`` put ``srtmk``, its share of (pair, code
    word) items: pair p's sorted row d <- its token's e8m0 codes, at aiter's shuffle_scale address (SGLang's
    base_sw + (y // 8) * 256 + (y % 4) * 64 + ((y % 8) // 4) * 2, y = 4 q + j a code of word q)."""
    p_n = m * TOPK
    qw = SCALE_COLS // 4
    n = p_n * qw
    o = lay["offs"]
    a_qs = sbuf + fx.Int64(o["qs"])
    a_ts = sbuf + fx.Int64(o["ts"])
    a_dest = sbuf + fx.Int64(o["dest"])
    span = SORT_HELPERS * THREADS
    rounds = (n + span - 1) // span  # static
    if tid == 0:
        c["poll"]([(srtmk, 0, 1)])
    gpu.barrier()
    items, ds, words = [], [], []
    for k in range_constexpr(rounds):
        i = fx.min(h * THREADS + tid + k * span, n - 1)
        p = i // qw
        items.append(i)
        ds.append(ld_i32(a_dest, p, CM_DEV))
        words.append(ld_i32(a_ts, (p // TOPK) * qw + i % qw, CM_DEV))
    for k in range_constexpr(rounds):
        if h * THREADS + tid + k * span < n:
            q = items[k] % qw
            d = ds[k]
            base = (
                (d // 32) * (SCALE_COLS * 32)
                + (d % 16) * 4
                + (d % 32) // 16
                + (q // 2) * 256
                + (q % 2) * 2
            )
            for j in range_constexpr(4):
                bo.buffer_store(
                    fx.Int8((words[k] >> (8 * j)) & 0xFF), rsrc(a_qs), base + j * 64
                )
