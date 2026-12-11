"""A MoE layer's routed experts on gfx950 (FlyDSL) as one launch for wide target-verify batches (more than
``WIDE_TOKENS`` tokens), TP4 EP4: the MXFP4 up and down projections, each route's RMS norm and the tokens' weighted
sums, and the row-sharded fp32 sum of the four ranks' packed [shared | routed] partials into ErgoBoundary's sums
(its summed launch then runs the norms and the gather). Bit for bit the stack's path: ``ergo_decode_experts``,
``expert_rmsnorm_route_sum`` and ErgoBoundary's sharded MoE sum.

Projections: every work item is the wide configuration's item of ``ergo_decode_experts`` (16 routes of one sorted
block x 64 output columns, a wave over all of K in the same chunk rotation, the four waves of a workgroup on adjacent
tiles sharing the block's activation chunks in LDS). Every live block's up items come first, then the down items, in
block order; the workers (waves) take items in turn. (Interleaving a block's down items a few blocks behind its up
items measured slower on one GPU, even with the waits removed.) A wave stores its up item's intermediate rows
write-through and adds one to the block's up count (agent scope) at its next item's first wait, so the store latency
hides behind loads it waits for anyway; a down item reads its block's count before its weights' first loads, waits
after issuing them until the count reaches every up tile, then loads the intermediate rows coherently (sc0 sc1). The
last down item of a block resets both of its counts and counts the block's routes toward their tokens.

Route sums: a token's count is armed with its local routes; the last finished route stores the launch's tag (from
ErgoBoundary's step epoch and the layer's slot) into the token's ready word. Past their items, waves write the
tokens' weighted sums in column parts (each route's reciprocal RMS in ``_route_rstd_kernel``'s order, the routes
weighted and summed in ``_expert_rmsnorm_route_sum_kernel``'s), as bf16 routed rows in the boundary's peer buffer
(exact: the route sum rounds them to bf16); a token's last part stores the tag into the row owner's arrival word.

Row-sharded sum: rank k owns rows [k q, (k + 1) q), q = ceil(T / 4). Past their items, waves first sum the owned
rows' shared halves (once every rank's start word holds the tag: its shared rows were written before the launch),
then the routed halves (once a row's four arrivals hold the tag), in the all-reduce's order into the boundary's sums.

Every workgroup is resident (one a CU); an item waits only on items earlier in the order, and the work past the items
waits only on items (this launch's and the peers'), so the launch cannot deadlock. Counts return to zero by the end of
each launch; ready, start and arrival words hold tags, never reset.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, _to_raw
from flydsl._mlir.dialects import llvm
from flydsl.expr import arith, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from sglang.kernels.mono.common.tag import EPOCH_PERIOD, TAG_SLOTS
from sglang.kernels.ops.moe.ergo_decode_experts_gfx950 import (
    BLOCK_M,
    CHUNK,
    CM_NT,
    SCHED_ALL_BUT_LDS,
    SROW,
    THREADS,
    WAVE_ITEMS_TOKENS,
    WAVES,
    _bf16x8,
    _i32,
    _num_cus,
    _rsrc,
    _uniform,
    sort_capacity,
)

WIDE_TOKENS = 56  # this launch serves batches of more tokens than this
NJ = 4  # column groups of 16 an item
CM_COHERENT = 0x11  # sc0 sc1: write-through stores, loads that do not hit a stale line of another XCD's writes
ARMED = 1 << 16  # a token count's offset once armed with its local routes
WORLD = 4  # ranks of the row-sharded sum
SUM_CHUNKS = 8  # column chunks of a row's half, each a sum unit
PARTS = 8  # column parts of a token's weighted sum, each a queue entry
NLOC_MAX = 256  # local experts the scales' buffer resource covers
MAX_POLLS = 1 << 27  # a wait this long (seconds) reports in the error word and goes on


def _pick4(i, v0, v1, v2, v3):
    """v_i of four values, i in 0..3."""
    return (i == 0).select(v0, (i == 1).select(v1, (i == 2).select(v2, v3)))


def _rsq(v):
    """v_rsq_f32, the instruction Triton's tl.rsqrt compiles to on gfx950."""
    return fx.Float32(
        llvm.InlineAsmOp(
            T.f32, [_to_raw(fx.Float32(v))], "v_rsq_f32 $0, $1", "=v,v"
        ).res
    )


class _Proj:
    """Static shape of one projection's items (``ergo_decode_experts_gfx950._build``'s wide configuration)."""

    def __init__(self, n, k, up):
        self.n, self.k, self.up = n, k, up
        self.bn = 16 * NJ
        self.span = next(s for s in (4, 2, 1) if (k // CHUNK) % s == 0)
        assert self.span == 4, (
            "the shared activation chunks need chunks four MFMA-step quads deep"
        )
        self.ck = CHUNK * self.span
        self.tiles = n // self.bn
        assert self.tiles % WAVES == 0
        self.per_wave = k // self.ck
        self.w_row, self.s_row = k // 2, k // 32
        self.roww = 16 * self.span + 4
        self.lpr, self.rpi = 4 * self.span, 16 // self.span
        self.w_bytes, self.s_bytes = n * self.w_row, n * self.s_row
        self.arow = self.ck // 2 + 4


@functools.cache
def _build(hidden: int, inter: int, top_k: int, grid: int, e_regs: int, rank: int):
    UP, DN = _Proj(inter, hidden, True), _Proj(hidden, inter, False)
    assert UP.roww == DN.roww and UP.arow == DN.arow
    span, roww, arow = UP.span, UP.roww, UP.arow
    name = f"ergo_wide_experts_h{hidden}_i{inter}_tk{top_k}_g{grid}_e{e_regs}_r{rank}"

    @fx.struct
    class Lds:
        stage: fx.Array[fx.Int32, WAVES * NJ * 16 * roww, 16]
        act: fx.Array[fx.Int32, 2 * BLOCK_M * arow, 16]
        scl: fx.Array[fx.Int32, WAVES * NJ * 16 * SROW, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        x: fx.Int64,
        w1: fx.Int64,
        w1s: fx.Int64,
        w2: fx.Int64,
        w2s: fx.Int64,
        mid: fx.Int64,
        out: fx.Int64,
        sids: fx.Int64,
        eids: fx.Int64,
        npost: fx.Int64,
        topk_ids: fx.Int64,
        sumsq: fx.Int64,
        counts: fx.Int64,
        cnt_stride: fx.Int32,
        route_w: fx.Int64,
        scales: fx.Int64,
        ready: fx.Int64,
        epoch: fx.Int64,
        slot: fx.Int32,
        p0: fx.Int64,
        p1: fx.Int64,
        p2: fx.Int64,
        p3: fx.Int64,
        q0: fx.Int64,
        q1: fx.Int64,
        q2: fx.Int64,
        q3: fx.Int64,
        a0: fx.Int64,
        a1: fx.Int64,
        a2: fx.Int64,
        a3: fx.Int64,
        s0: fx.Int64,
        s1: fx.Int64,
        s2: fx.Int64,
        s3: fx.Int64,
        sums: fx.Int64,
        eps: fx.Float32,
        num_routes: fx.Int32,
        x_rows: fx.Int32,
        n_blocks: fx.Int32,
        n_sorted: fx.Int32,
    ):
        tid = _i32(fx.thread_idx.x)
        wg = _i32(fx.block_idx.x)
        lane = tid % 64
        wave = _uniform(tid // 64)
        grp = lane // 16
        r16 = lane % 16
        smem = fx.SharedAllocator().allocate(Lds).peek()
        stage = smem.stage.ptr

        r_x = _rsrc(x, x_rows * (hidden * 2))
        r_mid = _rsrc(mid, num_routes * (inter * 2))
        r_out = _rsrc(out, num_routes * (hidden * 2))
        r_sq = _rsrc(sumsq, num_routes * (hidden // 16) * 4)
        r_sid = _rsrc(sids, n_sorted * 4)
        r_eid = _rsrc(eids, n_blocks * 4)
        r_np = _rsrc(npost, 4)
        r_cnt = _rsrc(counts, (2 * cnt_stride + 1) * 4)
        num_tokens = num_routes // top_k
        r_tk = _rsrc(topk_ids, num_routes * 4)
        r_rw = _rsrc(route_w, num_routes * 4)
        r_sc = _rsrc(scales, NLOC_MAX * hidden * 4)
        parts = [p0, p1, p2, p3]
        # every rank's packed partial (its shared rows [0, T): the shared expert's GEMMs, before the launch)
        routed16 = [q0, q1, q2, q3]
        r_part = _rsrc(
            routed16[rank], num_tokens * hidden * 2
        )  # this launch's routed rows, bf16
        tcount = (
            counts + fx.Int64(2 * cnt_stride + 1) * 4
        )  # per token: its local routes normalized so far
        pcount = (
            tcount + fx.Int64(num_tokens) * 4
        )  # per token: its routed row's column parts written
        wlds = stage + wave * (
            NJ * 16 * roww
        )  # this wave's staging rows, free between items

        nblk = (
            _i32(
                bo.buffer_load(r_np, _i32(0), vec_width=1, dtype=T.i32, is_scalar=True)
            )
            // BLOCK_M
        )
        e_reg = [
            _i32(bo.buffer_load(r_eid, lane + 64 * r, vec_width=1, dtype=T.i32))
            for r in range(e_regs)
        ]
        neg = _i32(0)
        for r in range_constexpr(e_regs):
            neg_r = fx.Int64(
                rocdl.ballot(T.i64, _to_raw((lane + 64 * r < nblk) & (e_reg[r] < 0)))
            )
            neg = neg + _i32(fx.ctpop(neg_r))
        live = nblk - neg
        n_up = (
            live * UP.tiles
        )  # the up items of every live block come first, then their down items
        n_items = live * (UP.tiles + DN.tiles)
        worker = wg * WAVES + wave
        workers = grid * WAVES
        n_iter = ((n_items - worker + (workers - 1)) // workers) * (
            worker < n_items
        ).select(_i32(1), _i32(0))

        def expert_of(blk):
            bl = blk % 64
            e_sel = e_reg[0]
            for r in range_constexpr(1, e_regs):
                e_sel = (blk >= 64 * r).select(e_reg[r], e_sel)
            return fx.Int64(_i32(rocdl.readlane(T.i32, _to_raw(e_sel), _to_raw(bl))))

        def prep(P, r_a, w, ws, act_cm, blk, tile):
            """The start of one work item of projection P (block ``blk`` of the sort, output column tile ``tile``):
            its first chunk's loads issued; ``finish`` runs the rest. Together the body of
            ``ergo_decode_experts_gfx950._build``'s kernel with its wide configuration."""
            k, n, per_wave = P.k, P.n, P.per_wave
            expert = expert_of(blk)
            r_w = _rsrc(w + expert * P.w_bytes, P.w_bytes)
            r_s = _rsrc(ws + expert * P.s_bytes, P.s_bytes)
            col0 = tile * P.bn
            rot = (tile // WAVES) % per_wave

            def w_loads(i):
                kc = (i + rot) % per_wave
                got = []
                for j in range_constexpr(NJ):
                    wv = [
                        fx.Vector(
                            bo.buffer_load(
                                r_w, (col0 + j * 16 + t * P.rpi + lane // P.lpr) * (P.w_row // 4) + kc * (16 * span) + (lane % P.lpr) * 4,
                                vec_width=4, dtype=T.i32, cache_modifier=CM_NT,
                            )
                        )
                        for t in range(span)
                    ]  # fmt: skip
                    got.append(wv)
                return got

            def s_loads(m):
                i = 4 * m + grp
                live_s = i < per_wave if per_wave % 4 != 0 else None
                return [
                    fx.Vector(
                        bo.buffer_load(
                            r_s, (col0 + j * 16 + r16) * (P.s_row // 4) + ((i + rot) % per_wave) * 4, vec_width=4,
                            dtype=T.i32, mask=live_s,
                        )
                    )
                    for j in range(NJ)
                ]  # fmt: skip

            def s_store(got):
                for j in range_constexpr(NJ):
                    fx.ptr_store(
                        got[j],
                        smem.scl.ptr + ((wave * NJ + j) * 16 + r16) * SROW + grp * 4,
                    )
                rocdl.sched_barrier(SCHED_ALL_BUT_LDS)

            def s_read(j, i):
                v = fx.Vector(
                    fx.ptr_load(
                        smem.scl.ptr
                        + ((wave * NJ + j) * 16 + r16) * SROW
                        + (i % 4) * 4,
                        result_type=fx.Vector.make_type(4, fx.Int32),
                    )
                )
                return [_i32(v[h]) for h in range(4)]

            c_row = tid // 16
            c_piece = tid % 16

            def c_loads(c_arow, c_valid, i):
                base = (
                    c_arow * (k // 2)
                    + ((i + rot) % per_wave) * (64 * span)
                    + c_piece * 4
                )
                return [
                    fx.Vector(bo.buffer_load(r_a, base + u * 64, vec_width=4, dtype=T.i32, mask=c_valid,
                                             cache_modifier=act_cm))
                    for u in range(span)
                ]  # fmt: skip

            def c_store(got, buf):
                for u in range_constexpr(span):
                    fx.ptr_store(
                        got[u],
                        smem.act.ptr
                        + (buf * BLOCK_M + c_row) * arow
                        + (c_piece + 16 * u) * 4,
                    )

            def c_reads(buf):
                return [
                    fx.Vector(
                        fx.ptr_load(
                            smem.act.ptr
                            + (buf * BLOCK_M + r16) * arow
                            + (4 * q + grp) * 4,
                            result_type=fx.Vector.make_type(4, fx.Int32),
                        )
                    ).bitcast(fx.BFloat16)
                    for q in range(4 * span)
                ]

            w_next = w_loads(0)
            route = _i32(
                bo.buffer_load(r_sid, blk * BLOCK_M + r16, vec_width=1, dtype=T.i32)
            )
            valid = route < num_routes
            c_route = _i32(
                bo.buffer_load(r_sid, blk * BLOCK_M + c_row, vec_width=1, dtype=T.i32)
            )
            c_valid = c_route < num_routes
            c_arow = c_route // top_k if P.up else c_route
            s_next = s_loads(0)
            return dict(
                w_loads=w_loads,
                c_loads=c_loads,
                s_loads=s_loads,
                s_store=s_store,
                s_read=s_read,
                c_store=c_store,
                c_reads=c_reads,
                w_next=w_next,
                s_next=s_next,
                route=route,
                valid=valid,
                c_arow=c_arow,
                c_valid=c_valid,
                col0=col0,
            )

        def prep_act(c):
            """The work item's first activation chunk's loads (after its weights': a down item waits between)."""
            c["c_next"] = c["c_loads"](c["c_arow"], c["c_valid"], 0)

        def finish(P, c, r_dst):
            """The rest of the work item ``prep`` started: its chunks' MFMAs and its output rows."""
            n, per_wave = P.n, P.per_wave
            w_loads, c_loads, s_loads, s_store, s_read = (
                c["w_loads"],
                c["c_loads"],
                c["s_loads"],
                c["s_store"],
                c["s_read"],
            )
            c_store, c_reads = c["c_store"], c["c_reads"]
            w_next, c_next, s_next = c["w_next"], c["c_next"], c["s_next"]
            route, valid, c_arow, c_valid, col0 = (
                c["route"],
                c["valid"],
                c["c_arow"],
                c["c_valid"],
                c["col0"],
            )
            gpu.barrier()  # every wave has read the previous item's last chunk
            c_store(c_next, 0)
            s_store(s_next)
            gpu.barrier()
            zero4 = fx.full(4, 0.0, fx.Float32)
            acc = [zero4 for _ in range(NJ)]
            for i in range_constexpr(per_wave):
                wl = w_next
                if fx.const_expr(i + 1 < per_wave):
                    # the activation chunk first: the wait before its LDS store at the chunk's end then leaves the
                    # next chunk's weight loads in flight
                    c_next = c_loads(c_arow, c_valid, i + 1)
                    w_next = w_loads(i + 1)
                if fx.const_expr(i % 4 == 0 and i + 4 < per_wave):
                    s_next = s_loads(i // 4 + 1)
                al = c_reads(i % 2)
                for j in range_constexpr(NJ):
                    wv = wl[j]
                    sv = s_read(j, i)
                    base = (wave * NJ + j) * 16
                    for t in range_constexpr(span):
                        for g in range_constexpr(4):
                            fx.ptr_store(
                                wv[t][g],
                                stage
                                + (
                                    (base + t * P.rpi + lane // P.lpr) * roww
                                    + g * (4 * span)
                                    + lane % P.lpr
                                ),
                            )
                    rocdl.sched_barrier(SCHED_ALL_BUT_LDS)
                    wv = [
                        fx.Vector(
                            fx.ptr_load(
                                stage
                                + ((base + r16) * roww + grp * (4 * span) + h * 4),
                                result_type=fx.Vector.make_type(4, fx.Int32),
                            )
                        )
                        for h in range(span)
                    ]
                    for h in range_constexpr(span):
                        for s in range_constexpr(4):
                            scale = (((sv[h] >> (s * 8)) & 0xFF) << 23).bitcast(
                                fx.Float32
                            )
                            acc[j] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(
                                    T.f32x4,
                                    [
                                        _to_raw(_bf16x8(wv[h][s], scale)),
                                        _to_raw(al[h * 4 + s]),
                                        _to_raw(acc[j]),
                                        0,
                                        0,
                                        0,
                                    ],
                                )
                            )
                if fx.const_expr(i % 4 == 3 and i + 1 < per_wave):
                    s_store(s_next)
                if fx.const_expr(i + 1 < per_wave):
                    c_store(c_next, (i + 1) % 2)
                    gpu.barrier()

            for j in range_constexpr(NJ):
                vals = []
                for c in range_constexpr(4):
                    v = fx.Float32(fx.Float32(acc[j][c]).to(fx.BFloat16))
                    if fx.const_expr(P.up):
                        r = fx.max(v, fx.Float32(0.0))
                        v = r * r
                    vals.append(v)
                packed = (
                    fx.Vector.from_elements(vals, fx.Float32)
                    .to(fx.BFloat16)
                    .bitcast(fx.Int32)
                )
                col = col0 + j * 16 + grp * 4
                if fx.const_expr(P.up):
                    bo.buffer_store(packed, r_dst, (route * (n * 2) + col * 2) // 4, mask=valid,
                                    cache_modifier=CM_COHERENT)  # fmt: skip
                else:
                    bo.buffer_store(packed, r_dst, (route * (n * 2) + col * 2) // 4, mask=valid,
                                    cache_modifier=CM_COHERENT)  # fmt: skip
                    sq = (vals[0] * vals[0] + vals[1] * vals[1]) + (
                        vals[2] * vals[2] + vals[3] * vals[3]
                    )
                    sq = sq + sq.shuffle_xor(_i32(16), _i32(64))
                    sq = sq + sq.shuffle_xor(_i32(32), _i32(64))
                    bo.buffer_store(sq, r_sq, route * (n // 16) + (col0 + j * 16) // 16, mask=valid & (grp == _i32(0)),
                                    cache_modifier=CM_COHERENT)  # fmt: skip

        # A wave counts an item once its stores are done: at the first wait of its next item (on that item's first
        # loads), or after its last item, so the store latency hides behind loads the wave waits for anyway. A down
        # item reads its block's up count before its weights' first loads and checks it after issuing them.
        def n_local(tok):
            nl = _i32(0)
            for k in range_constexpr(top_k):
                lid = _i32(
                    bo.buffer_load(
                        r_tk, tok * top_k + k, vec_width=1, dtype=T.i32, is_scalar=True
                    )
                )
                nl = nl + (lid >= 0).select(_i32(1), _i32(0))
            return nl

        # Token counts: armed once with + the token's local routes + ARMED (a wave a token, before its items); each
        # finished route adds -1 (its block's last down item, a lane a route). The add that leaves ARMED is the token's
        # last: it zeroes the count and stores the launch's tag into the token's ready word.
        tag = (
            (
                _i32(
                    bo.buffer_load(
                        _rsrc(epoch, 4),
                        _i32(0),
                        vec_width=1,
                        dtype=T.i32,
                        is_scalar=True,
                    )
                )
                % EPOCH_PERIOD
            )
            * TAG_SLOTS
            + slot
            + 1
        )
        r_ready = _rsrc(ready, num_tokens * 4)
        q_rows = (
            num_tokens + WORLD - 1
        ) // WORLD  # rows a rank owns in the row-sharded sum
        # This rank's shared rows were written before the launch: say so in word `rank` of every rank's start words.
        for j in range_constexpr(WORLD):
            bo.buffer_store(tag, _rsrc([s0, s1, s2, s3][j], WORLD * 4), _i32(rank), mask=(wg == 0) & (tid == 0),
                            cache_modifier=CM_COHERENT)  # fmt: skip
        n_atok = ((num_tokens - worker + (workers - 1)) // workers) * (
            worker < num_tokens
        ).select(_i32(1), _i32(0))
        for a_idx in range(0, n_atok, 1):
            atok = worker + _i32(arith.index_cast(T.i32, _to_raw(a_idx))) * workers
            anl = n_local(atok)
            if anl > 0:
                if lane == 0:
                    if (
                        comm.atomic_add_agent(tcount + fx.Int64(atok) * 4, anl + ARMED)
                        == 0 - anl
                    ):
                        comm.atomic_add_agent(
                            tcount + fx.Int64(atok) * 4, _i32(0) - ARMED
                        )
                        bo.buffer_store(tag, r_ready, atok, cache_modifier=CM_COHERENT)

        pend_up = _i32(-1)
        pend_dn = _i32(-1)
        for it_idx in range(0, n_iter + 1, 1):
            it = worker + _i32(arith.index_cast(T.i32, _to_raw(it_idx))) * workers
            has = it_idx < n_iter
            is_up = has & (it < n_up)
            lb = is_up.select(it // UP.tiles, (it - n_up) // DN.tiles)
            tl = is_up.select(it % UP.tiles, (it - n_up) % DN.tiles)
            blk = neg + lb
            if is_up:
                c = prep(UP, r_x, w1, w1s, 0, blk, tl)
                prep_act(c)
                rocdl.s_waitcnt(0)
                if lane == 0:
                    if pend_up >= 0:
                        comm.atomic_add_agent(counts + fx.Int64(pend_up) * 4, _i32(1))
                finish(UP, c, r_mid)
                pend_up = lb
            elif has:
                if pend_up >= 0:  # count it now: a down item may wait on it
                    rocdl.s_waitcnt(0)
                    if lane == 0:
                        comm.atomic_add_agent(counts + fx.Int64(pend_up) * 4, _i32(1))
                seen = comm.load_i32_global_agent(counts + fx.Int64(lb) * 4)
                c = prep(DN, r_mid, w2, w2s, CM_COHERENT, blk, tl)
                polls = _i32(0)
                while (seen < UP.tiles) & (polls < MAX_POLLS):
                    rocdl.s_sleep(1)
                    seen = comm.load_i32_global_agent(counts + fx.Int64(lb) * 4)
                    polls = polls + 1
                if polls >= MAX_POLLS:
                    bo.buffer_store(
                        _i32(1), r_cnt, 2 * cnt_stride, cache_modifier=CM_COHERENT
                    )
                prep_act(c)
                rocdl.s_waitcnt(0)
                done = _i32(-1)
                if lane == 0:
                    if pend_dn >= 0:
                        done = comm.atomic_add_agent(
                            counts + fx.Int64(cnt_stride + pend_dn) * 4, _i32(1)
                        )
                        if (
                            done == DN.tiles - 1
                        ):  # the block's last down item: its counts back to zero
                            comm.atomic_add_agent(
                                counts + fx.Int64(pend_dn) * 4, _i32(-UP.tiles)
                            )
                            comm.atomic_add_agent(
                                counts + fx.Int64(cnt_stride + pend_dn) * 4,
                                _i32(-DN.tiles),
                            )
                work = (_uniform(done) == DN.tiles - 1).select(pend_dn, _i32(-1))
                if work >= 0:
                    wblk = neg + work
                    # lane l < 16: route l of the block
                    route = _i32(
                        bo.buffer_load(
                            r_sid,
                            wblk * BLOCK_M + lane % BLOCK_M,
                            vec_width=1,
                            dtype=T.i32,
                        )
                    )
                    if (lane < BLOCK_M) & (route < num_routes):
                        tok = route // top_k
                        if (
                            comm.atomic_add_agent(tcount + fx.Int64(tok) * 4, _i32(-1))
                            == ARMED + 1
                        ):
                            comm.atomic_add_agent(
                                tcount + fx.Int64(tok) * 4, _i32(0) - ARMED
                            )
                            bo.buffer_store(
                                tag, r_ready, tok, cache_modifier=CM_COHERENT
                            )
                finish(DN, c, r_out)
                pend_up = _i32(-1)
                pend_dn = lb
            else:  # past the wave's last item: count it
                rocdl.s_waitcnt(0)
                done = _i32(-1)
                if lane == 0:
                    if pend_up >= 0:
                        comm.atomic_add_agent(counts + fx.Int64(pend_up) * 4, _i32(1))
                    if pend_dn >= 0:
                        done = comm.atomic_add_agent(
                            counts + fx.Int64(cnt_stride + pend_dn) * 4, _i32(1)
                        )
                        if done == DN.tiles - 1:
                            comm.atomic_add_agent(
                                counts + fx.Int64(pend_dn) * 4, _i32(-UP.tiles)
                            )
                            comm.atomic_add_agent(
                                counts + fx.Int64(cnt_stride + pend_dn) * 4,
                                _i32(-DN.tiles),
                            )
                work = (_uniform(done) == DN.tiles - 1).select(pend_dn, _i32(-1))
                if work >= 0:
                    wblk = neg + work
                    # lane l < 16: route l of the block
                    route = _i32(
                        bo.buffer_load(
                            r_sid,
                            wblk * BLOCK_M + lane % BLOCK_M,
                            vec_width=1,
                            dtype=T.i32,
                        )
                    )
                    if (lane < BLOCK_M) & (route < num_routes):
                        tok = route // top_k
                        if (
                            comm.atomic_add_agent(tcount + fx.Int64(tok) * 4, _i32(-1))
                            == ARMED + 1
                        ):
                            comm.atomic_add_agent(
                                tcount + fx.Int64(tok) * 4, _i32(0) - ARMED
                            )
                            bo.buffer_store(
                                tag, r_ready, tok, cache_modifier=CM_COHERENT
                            )
                pend_up = _i32(-1)
                pend_dn = _i32(-1)

        # Past the last item, units a wave in turn, starting at the workers with one item fewer (they finish first):
        # first the owned rows' shared halves summed (once every rank's start word holds the tag), then the tokens'
        # weighted sums (token, column part; a token with a local route waits for its ready word to hold the tag,
        # one with none writes zeros), then the owned rows' routed halves summed (once the row's arrival words hold
        # the tag). A row-half sum unit (row, column chunk) sums the four ranks' partials in fp32 in the all-reduce's
        # order (ErgoBoundary's: from the rank whose quarter of the flat [2T, H] buffer holds the element) into the
        # boundary's sums.
        first_early = n_items % workers
        me = (worker - first_early + workers) % workers
        own_start = [s0, s1, s2, s3][rank]
        own_arrive = [a0, a1, a2, a3][rank]
        first_row = rank * q_rows
        n_own = num_tokens - first_row
        n_own = (n_own < q_rows).select(n_own, q_rows)
        n_own = (n_own < 0).select(_i32(0), n_own)
        n_half = n_own * SUM_CHUNKS
        n_units = num_tokens * PARTS
        r_sums = _rsrc(sums, 2 * num_tokens * hidden * 4)
        r_src = [_rsrc(pp_, 2 * num_tokens * hidden * 4) for pp_ in parts]
        r_r16 = [_rsrc(qq_, num_tokens * hidden * 2) for qq_ in routed16]
        quarter = num_tokens * (2 * hidden // WORLD)
        loc_sh = (me - (0) % workers + workers) % workers
        n_sh = (((n_half) - loc_sh + (workers - 1)) // workers) * (
            loc_sh < (n_half)
        ).select(_i32(1), _i32(0))
        for sh_idx in range(0, n_sh, 1):
            su = loc_sh + _i32(arith.index_cast(T.i32, _to_raw(sh_idx))) * workers
            row = first_row + su // SUM_CHUNKS
            chunk = su % SUM_CHUNKS
            polls = _i32(0)
            pend = _i32(1)
            while (pend != 0) & (polls < MAX_POLLS):
                w_s = comm.load_i32_global_agent(own_start + fx.Int64(lane % WORLD) * 4)
                bad = (lane < WORLD) & (w_s != tag)
                pend = _i32(fx.ctpop(fx.Int64(rocdl.ballot(T.i64, _to_raw(bad)))))
                if pend != 0:
                    rocdl.s_sleep(1)
                polls = polls + 1
            if polls >= MAX_POLLS:
                bo.buffer_store(
                    _i32(3), r_cnt, 2 * cnt_stride, cache_modifier=CM_COHERENT
                )
            for v4 in range_constexpr(hidden // (64 * 4 * SUM_CHUNKS)):
                flat = (
                    0 * num_tokens * hidden
                    + row * hidden
                    + chunk * (hidden // SUM_CHUNKS)
                    + v4 * 256
                    + lane * 4
                )
                vals = [
                    fx.Vector(
                        bo.buffer_load(
                            r_src[q],
                            flat,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_COHERENT,
                        )
                    ).bitcast(fx.Float32)
                    for q in range(WORLD)
                ]
                owner = flat // quarter
                owner = (owner < WORLD - 1).select(owner, _i32(WORLD - 1))
                outv = []
                for e4 in range_constexpr(4):
                    v = [fx.Float32(vals[q][e4]) for q in range(WORLD)]
                    acc = _pick4(owner, v[0], v[1], v[2], v[3])
                    for k in range_constexpr(1, WORLD):
                        acc = acc + _pick4((owner + k) % WORLD, v[0], v[1], v[2], v[3])
                    outv.append(acc)
                bo.buffer_store(fx.Vector.from_elements(outv, fx.Float32).bitcast(fx.Int32), r_sums, flat,
                                cache_modifier=CM_COHERENT)  # fmt: skip
        loc_tu = (me - n_half % workers + workers) % workers
        n_mine = ((n_units - loc_tu + (workers - 1)) // workers) * (
            loc_tu < n_units
        ).select(_i32(1), _i32(0))
        for u_idx in range(0, n_mine, 1):
            unit = loc_tu + _i32(arith.index_cast(T.i32, _to_raw(u_idx))) * workers
            tok = unit // PARTS
            c_base = (unit % PARTS) * (hidden // PARTS)
            if n_local(tok) == 0:
                for cc in range_constexpr(hidden // (256 * PARTS)):
                    bo.buffer_store(fx.full(2, 0, fx.Int32), r_part, (tok * hidden + c_base + cc * 256 + lane * 4) // 2,
                                    cache_modifier=CM_COHERENT)  # fmt: skip
            else:
                polls = _i32(0)
                rv = comm.load_i32_global_agent(ready + fx.Int64(tok) * 4)
                while (rv != tag) & (polls < MAX_POLLS):
                    rocdl.s_sleep(1)
                    rv = comm.load_i32_global_agent(ready + fx.Int64(tok) * 4)
                    polls = polls + 1
                if polls >= MAX_POLLS:
                    bo.buffer_store(
                        _i32(2), r_cnt, 2 * cnt_stride, cache_modifier=CM_COHERENT
                    )
                # each local route's reciprocal RMS in _route_rstd_kernel's order: thread t (of 256) adds its two
                # sums of squares; each 16-lane row sums with DPP row_shr 8, 4, 2, 1 (zero fill); a wave is
                # (row 0 + row 1) + (row 2 + row 3) of the rows' lane 15, the block (w0 + w2) + (w1 + w3)
                rks = []
                lids = []
                wks = []
                for k in range_constexpr(top_k):
                    rt = tok * top_k + k
                    lid = _i32(
                        bo.buffer_load(
                            r_tk, rt, vec_width=1, dtype=T.i32, is_scalar=True
                        )
                    )
                    r_k = fx.Float32(0.0)
                    if lid >= 0:
                        sv = []
                        for w4 in range_constexpr(4):
                            pr = fx.Vector(
                                bo.buffer_load(
                                    r_sq,
                                    rt * (hidden // 16) + (64 * w4 + lane) * 2,
                                    vec_width=2,
                                    dtype=T.i32,
                                    cache_modifier=CM_COHERENT,
                                )
                            ).bitcast(fx.Float32)
                            sv.append(fx.Float32(pr[0]) + fx.Float32(pr[1]))
                        for d in range_constexpr(4):
                            sh = 8 >> d
                            fx.ptr_store(
                                fx.Vector.from_elements(sv, fx.Float32).bitcast(
                                    fx.Int32
                                ),
                                wlds + lane * 4,
                            )
                            rocdl.sched_barrier(SCHED_ALL_BUT_LDS)
                            src = (lane % 16 >= sh).select(lane - sh, lane)
                            got = fx.Vector(
                                fx.ptr_load(
                                    wlds + src * 4,
                                    result_type=fx.Vector.make_type(4, fx.Int32),
                                )
                            ).bitcast(fx.Float32)
                            rocdl.sched_barrier(SCHED_ALL_BUT_LDS)
                            for w4 in range_constexpr(4):
                                sv[w4] = (lane % 16 >= sh).select(
                                    fx.Float32(got[w4]), fx.Float32(0.0)
                                ) + sv[w4]
                        wsum = []
                        for w4 in range_constexpr(4):
                            rows = [
                                _i32(rocdl.readlane(T.i32, _to_raw(sv[w4].bitcast(fx.Int32)), _to_raw(_i32(16 * q + 15)))).bitcast(fx.Float32)
                                for q in range(4)
                            ]  # fmt: skip
                            wsum.append((rows[0] + rows[1]) + (rows[2] + rows[3]))
                        total_sq = (wsum[0] + wsum[2]) + (wsum[1] + wsum[3])
                        r_k = _rsq(total_sq * fx.Float32(1.0 / hidden) + eps)
                    rks.append(r_k)
                    lids.append(lid)
                    wks.append(
                        _i32(
                            bo.buffer_load(
                                r_rw, rt, vec_width=1, dtype=T.i32, is_scalar=True
                            )
                        ).bitcast(fx.Float32)
                    )
                # the weighted sum in _expert_rmsnorm_route_sum_kernel's order: per column, slots 0..7 of
                # bf16((x * rstd) * scale) * weight added to an fp32 sum from zero, rounded once to bf16
                for cc in range_constexpr(hidden // (256 * PARTS)):
                    col = c_base + cc * 256 + lane * 4
                    xvs = []
                    scs = []
                    for k in range_constexpr(top_k):
                        is_local = lids[k] >= 0
                        xvs.append(fx.Vector(bo.buffer_load(r_out, ((tok * top_k + k) * hidden + col) // 2, vec_width=2,
                                                            dtype=T.i32, mask=is_local,
                                                            cache_modifier=CM_COHERENT)).bitcast(fx.BFloat16))  # fmt: skip
                        scs.append(fx.Vector(bo.buffer_load(r_sc, lids[k] * hidden + col, vec_width=4, dtype=T.i32,
                                                            mask=is_local)).bitcast(fx.Float32))  # fmt: skip
                    acc4 = [fx.Float32(0.0) for _ in range(4)]
                    for k in range_constexpr(top_k):
                        is_local = lids[k] >= 0
                        for e4 in range_constexpr(4):
                            nv = (fx.Float32(xvs[k][e4]) * rks[k]) * fx.Float32(
                                scs[k][e4]
                            )
                            nv = fx.Float32(
                                is_local.select(nv, fx.Float32(0.0)).to(fx.BFloat16)
                            )
                            acc4[e4] = acc4[e4] + nv * wks[k]
                    outv = (
                        fx.Vector.from_elements(acc4, fx.Float32)
                        .to(fx.BFloat16)
                        .bitcast(fx.Int32)
                    )
                    bo.buffer_store(
                        outv,
                        r_part,
                        (tok * hidden + col) // 2,
                        cache_modifier=CM_COHERENT,
                    )
            # the routed row's last part: its arrival in word `rank` of the row owner's arrival words
            rocdl.s_waitcnt(0)
            if lane == 0:
                if (
                    comm.atomic_add_agent(pcount + fx.Int64(tok) * 4, _i32(1))
                    == PARTS - 1
                ):
                    comm.atomic_add_agent(pcount + fx.Int64(tok) * 4, _i32(0) - PARTS)
                    for j in range_constexpr(WORLD):
                        bo.buffer_store(tag, _rsrc([a0, a1, a2, a3][j], num_tokens * WORLD * 4), tok * WORLD + rank,
                                        mask=tok // q_rows == j, cache_modifier=CM_COHERENT)  # fmt: skip
        loc_rt = (me - (n_half + n_units) % workers + workers) % workers
        n_rt = (((n_half) - loc_rt + (workers - 1)) // workers) * (
            loc_rt < (n_half)
        ).select(_i32(1), _i32(0))
        for rt_idx in range(0, n_rt, 1):
            su = loc_rt + _i32(arith.index_cast(T.i32, _to_raw(rt_idx))) * workers
            row = first_row + su // SUM_CHUNKS
            chunk = su % SUM_CHUNKS
            polls = _i32(0)
            pend = _i32(1)
            while (pend != 0) & (polls < MAX_POLLS):
                w_a = comm.load_i32_global_agent(
                    own_arrive + fx.Int64(row * WORLD + lane % WORLD) * 4
                )
                bad = (lane < WORLD) & (w_a != tag)
                pend = _i32(fx.ctpop(fx.Int64(rocdl.ballot(T.i64, _to_raw(bad)))))
                if pend != 0:
                    rocdl.s_sleep(1)
                polls = polls + 1
            if polls >= MAX_POLLS:
                bo.buffer_store(
                    _i32(3), r_cnt, 2 * cnt_stride, cache_modifier=CM_COHERENT
                )
            for v4 in range_constexpr(hidden // (64 * 4 * SUM_CHUNKS)):
                flat = (
                    1 * num_tokens * hidden
                    + row * hidden
                    + chunk * (hidden // SUM_CHUNKS)
                    + v4 * 256
                    + lane * 4
                )
                vals = [
                    fx.Vector(
                        bo.buffer_load(
                            r_r16[q],
                            (flat - num_tokens * hidden) // 2,
                            vec_width=2,
                            dtype=T.i32,
                            cache_modifier=CM_COHERENT,
                        )
                    ).bitcast(fx.BFloat16)
                    for q in range(WORLD)
                ]
                owner = flat // quarter
                owner = (owner < WORLD - 1).select(owner, _i32(WORLD - 1))
                outv = []
                for e4 in range_constexpr(4):
                    v = [fx.Float32(vals[q][e4]) for q in range(WORLD)]
                    acc = _pick4(owner, v[0], v[1], v[2], v[3])
                    for k in range_constexpr(1, WORLD):
                        acc = acc + _pick4((owner + k) % WORLD, v[0], v[1], v[2], v[3])
                    outv.append(acc)
                bo.buffer_store(fx.Vector.from_elements(outv, fx.Float32).bitcast(fx.Int32), r_sums, flat,
                                cache_modifier=CM_COHERENT)  # fmt: skip

    @flyc.jit
    def launch(
        x: fx.Int64,
        w1: fx.Int64,
        w1s: fx.Int64,
        w2: fx.Int64,
        w2s: fx.Int64,
        mid: fx.Int64,
        out: fx.Int64,
        sids: fx.Int64,
        eids: fx.Int64,
        npost: fx.Int64,
        topk_ids: fx.Int64,
        sumsq: fx.Int64,
        counts: fx.Int64,
        cnt_stride: fx.Int32,
        route_w: fx.Int64,
        scales: fx.Int64,
        ready: fx.Int64,
        epoch: fx.Int64,
        slot: fx.Int32,
        p0: fx.Int64,
        p1: fx.Int64,
        p2: fx.Int64,
        p3: fx.Int64,
        q0: fx.Int64,
        q1: fx.Int64,
        q2: fx.Int64,
        q3: fx.Int64,
        a0: fx.Int64,
        a1: fx.Int64,
        a2: fx.Int64,
        a3: fx.Int64,
        s0: fx.Int64,
        s1: fx.Int64,
        s2: fx.Int64,
        s3: fx.Int64,
        sums: fx.Int64,
        eps: fx.Float32,
        num_routes: fx.Int32,
        x_rows: fx.Int32,
        n_blocks: fx.Int32,
        n_sorted: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(x, w1, w1s, w2, w2s, mid, out, sids, eids, npost, topk_ids, sumsq, counts, cnt_stride, route_w, scales,
               ready, epoch, slot, p0, p1, p2, p3, q0, q1, q2, q3, a0, a1, a2, a3, s0, s1, s2, s3, sums, eps, num_routes, x_rows,
               n_blocks, n_sorted).launch(grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream)  # fmt: skip

    return launch


class WideExperts:
    """The launch's per-layer state, sized for batches of up to ``max_tokens`` tokens: its block counts and token counts
    (zero between launches), error word and the routes' reciprocal RMS."""

    def __init__(self, num_local: int, top_k: int, max_tokens: int, device):
        self.max_blocks = -(-sort_capacity(max_tokens * top_k, num_local) // BLOCK_M)
        self.counts = torch.zeros(
            (2 * self.max_blocks + 1 + 2 * max_tokens,),
            dtype=torch.int32,
            device=device,
        )
        self.ready = torch.zeros(
            (max_tokens,), dtype=torch.int32, device=device
        )  # never reset: launch tags
        self.max_tokens = max_tokens

    def error(self) -> int:
        return int(self.counts[2 * self.max_blocks].item())


def ergo_wide_experts(
    state: WideExperts,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    route_weights: torch.Tensor,
    norm_scales: torch.Tensor,
    eps: float,
    buffers: dict,
    rank: int,
    slot: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``expert_rmsnorm_route_sum(*ergo_decode_experts(...), ...)`` of a batch of more than ``WIDE_TOKENS`` tokens in
    one launch, into ``out`` ([tokens, hidden] fp32, unit row stride hidden): the same bits. Also returns the route
    rows and sums of squares (rows of other ranks' routes unwritten)."""
    num_tokens, top_k = topk_ids.shape
    assert num_tokens > WIDE_TOKENS and num_tokens >= WAVE_ITEMS_TOKENS
    n_blocks = expert_ids.numel()
    assert n_blocks <= state.max_blocks and n_blocks == -(
        -sorted_ids.numel() // BLOCK_M
    )
    assert num_tokens <= state.max_tokens
    assert (
        norm_scales.dtype == torch.float32
        and norm_scales.is_contiguous()
        and norm_scales.shape[0] <= NLOC_MAX
    )
    assert route_weights.dtype == torch.float32 and route_weights.is_contiguous()
    num_routes = num_tokens * top_k
    inter, hidden = w1.shape[1], w2.shape[1]
    dev = hidden_states.device
    mid = torch.empty((num_routes, inter), dtype=hidden_states.dtype, device=dev)
    down = torch.empty((num_routes, hidden), dtype=hidden_states.dtype, device=dev)
    sumsq = torch.empty((num_routes, hidden // 16), dtype=torch.float32, device=dev)
    grid = _num_cus(dev.index)
    _run_compiled(
        _build(hidden, inter, top_k, grid, -(-n_blocks // 64), rank),
        hidden_states.data_ptr(), w1.data_ptr(), w1_scale.data_ptr(), w2.data_ptr(), w2_scale.data_ptr(),
        mid.data_ptr(), down.data_ptr(), sorted_ids.data_ptr(), expert_ids.data_ptr(),
        num_tokens_post_padded.data_ptr(), topk_ids.data_ptr(), sumsq.data_ptr(), state.counts.data_ptr(),
        state.max_blocks, route_weights.data_ptr(), norm_scales.data_ptr(), state.ready.data_ptr(), buffers["epoch"].data_ptr(), slot,
        *buffers["parts"], *buffers["routed16"], *buffers["arrive"], *buffers["start"], buffers["sums"],
        eps, num_routes, hidden_states.shape[0], n_blocks, sorted_ids.numel(),
        fx.Stream(torch.cuda.current_stream(dev).cuda_stream),
    )  # fmt: skip
    return down, sumsq
