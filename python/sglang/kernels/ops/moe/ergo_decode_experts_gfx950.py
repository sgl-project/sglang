"""MXFP4-weight x BF16-activation expert GEMMs for non-gated experts on gfx950 (FlyDSL), for batches of 1 to
``mxfp4_w4a16_moe_rocm.M_SPLIT`` rows of any forward mode (decode, target verify and extends alike).

Same contract as the grouped Triton kernels of ``mxfp4_w4a16_moe_rocm`` (routes sorted by expert in blocks of 16 by
``moe_align_block_size``; weights in the checkpoint layout, packed E2M1 ``[E, N, K / 2]`` with element 2j in the low
nibble of byte j and UE8M0 scales ``[E, N, K / 32]``, read as they are):

  * up: route r's row ``x[r // top_k]`` times its expert's w1, fp32 accumulate, rounded to bf16, ReLU² in fp32 on
    the rounded value, rounded to bf16: one ``[routes, I]`` row a route;
  * down: the intermediate row times w2, fp32 accumulate, rounded to bf16: one ``[routes, H]`` row a route; rows of
    routes to other ranks' experts (expert id -1) are zero. With each row, the sums of squares of its bf16 values over
    each 16 columns, ``[routes, H / 16]`` fp32, in a fixed order (a lane's 4 columns ((c0^2 + c1^2) + (c2^2 + c3^2)),
    then the 4 lanes of the 16 by xor 16 and xor 32), for the route's RMS norm; not written for other ranks' routes.

Each launch runs a fixed grid of ``wg_per_cu`` workgroups a CU (256 threads, 4 waves) that walk the work items in
turn: item = (sorted block of 16 routes, ``16 * NJ`` output columns), items of one block adjacent. Small batches
give an item to a workgroup, whose waves split its K; larger ones give each wave its own items over all of K. The
blocks of other ranks' routes (expert -1, the sort's first blocks) and blocks past ``num_tokens_post_padded`` make
no items. Each lane holds the expert ids of blocks lane, lane + 64, ... (one register per 64 blocks of the sort). In
a workgroup's item, wave w takes the K chunks (128 * SPAN deep, SPAN the largest of 4, 2, 1 dividing K / 128) w, w +
4, ..., and a wave's own item takes them all in turn, starting at a rotation set by the item's column tile, so a
route's summation order does not depend on the other routes of the batch. Per chunk and group of 16 columns the wave
reads the 16 weight rows' 64 * SPAN B row-contiguously (nontemporal 1 KB loads), passes them through its LDS rows
into the MFMA layout, loads each row's SPAN scale dwords and, per MFMA step q (K 32 q .. 32 q + 31 of the chunk), 16 B
of its route's activation row (the four lanes of a row read 64 contiguous bytes), and dequantizes
the weights with ``v_cvt_scalef32_pk_bf16_fp4`` into 16x16x32 BF16 MFMAs (weights as the A operand, the 16 routes as
B), with the next chunk's loads in flight. In a workgroup's item the waves' fp32 partials meet in LDS and are summed
in wave order. When a projection's column tiles come in fours and K is a multiple of 512, the four waves of a
workgroup with wave items take adjacent column tiles of one block in one chunk order (rotated by the workgroup's
tiles): the workgroup loads each chunk of the block's activation rows once into LDS, and each wave loads a row's
scales four chunks at a time into LDS. Products are exact; only the fp32 summation order differs from the Triton
kernels.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, _to_raw
from flydsl.expr import arith, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

THREADS = 256
WAVES = 4
BLOCK_M = 16  # routes a sorted block (moe_align_block_size's block size)
CHUNK = 128  # K of one chunk: four 16x16x32 MFMA steps
CM_NT = 2  # nontemporal: weights are read once a launch
WAVE_ITEMS_TOKENS = 24  # batches of this many tokens or more run one item a wave
# sched_barrier mask: every instruction class but LDS (non-memory, VALU, SALU, MFMA, VMEM) may be moved across.
SCHED_ALL_BUT_LDS = 0x7F
SROW = 20  # dwords of a row's staged scales: four chunks of 4 dwords, padded


def sort_capacity(num_routes: int, num_experts: int) -> int:
    """Sorted-id capacity of ``num_routes`` routes over ``num_experts + 1`` groups in blocks of ``BLOCK_M``
    (``moe_align_block_size``'s): the sort's expert ids take ``ceil(capacity / BLOCK_M)`` blocks."""
    groups = num_experts + 1
    cap = (
        num_routes * BLOCK_M
        if num_routes < groups
        else num_routes + groups * (BLOCK_M - 1)
    )
    return (cap + 3) // 4 * 4


def _rsrc(addr, nbytes):
    return bo.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)


def _i32(v):
    return fx.Int32(v)


def _uniform(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, _to_raw(fx.Int32(v))))


def _bf16x8(word, scale):
    """Eight scaled E2M1 (one dword, element 2j in the low nibble of byte j) as v8bf16."""
    parts = []
    for sel in range_constexpr(4):
        p = rocdl.cvt_scalef32_pk_bf16_fp4(
            T.vec(2, T.bf16), _to_raw(word), _to_raw(scale), sel
        )
        parts.append(_to_raw(fx.Vector(p).bitcast(fx.Int32)[0]))
    return fx.Vector.from_elements(parts, fx.Int32).bitcast(fx.BFloat16)


@functools.cache
def _build(
    n: int, k: int, up: bool, top_k: int, nj: int, grid: int, e_regs: int, by_wave: bool
):
    """The launch for one projection: output width ``n``, depth ``k``, a sort of at most ``64 * e_regs`` blocks. Up:
    activation row = route // ``top_k`` and the ReLU² epilogue; down: activation row = route, and the rows of routes
    with expert id -1 are written as zeros. ``by_wave``: each wave takes whole items over all of K (no LDS partials
    and no workgroup barriers); else a workgroup's four waves split an item's K. With ``by_wave``, when the column
    tiles come in fours and K is a multiple of 512 (``act_lds``, from the shape alone): the four waves of a workgroup
    take four adjacent column tiles of one block in the same chunk order, and the workgroup loads each chunk of the
    block's activation rows once into LDS (double buffered, one barrier a chunk), from which the waves read it; and each
    wave loads a weight row's scales of four chunks at a time (the row's four lanes one chunk each, 64 contiguous bytes)
    into LDS, read a chunk at a time."""
    bn = 16 * nj
    span = next(s for s in (4, 2, 1) if (k // CHUNK) % s == 0)
    ck = CHUNK * span  # K of a chunk: 4 * span MFMA steps of 32
    tiles = n // bn
    chunks = k // ck
    k_waves = 1 if by_wave else WAVES  # waves that split an item's K
    per_wave = -(-chunks // k_waves)
    ragged = chunks % k_waves != 0
    w_row = k // 2  # bytes of a weight row
    s_row = k // 32  # bytes of a scale row
    roww = 16 * span + 4  # dwords of a staged weight row (a chunk's bytes, padded)
    lpr = 4 * span  # lanes on one row in a weight load
    rpi = 16 // span  # rows of a weight load
    w_bytes = n * w_row  # an expert's weights
    s_bytes = n * s_row
    proj = f"up_tk{top_k}" if up else "down"
    # wave items share the workgroup's activation chunks when its four waves take one block (column tiles in fours)
    # and stage scales four chunks at a time when a chunk is four MFMA-step quads deep
    act_lds = by_wave and tiles % WAVES == 0 and span == 4
    arow = ck // 2 + 4  # dwords of a staged activation row (a chunk's bf16, padded)
    kind = "_wa" if act_lds else ("_w" if by_wave else "")
    name = f"ergo_experts_{proj}_n{n}_k{k}_nj{nj}_g{grid}_e{e_regs}{kind}"

    if act_lds:

        @fx.struct
        class Lds:
            stage: fx.Array[fx.Int32, WAVES * nj * 16 * roww, 16]
            act: fx.Array[
                fx.Int32, 2 * BLOCK_M * arow, 16
            ]  # two chunks of the block's activation rows
            scl: fx.Array[
                fx.Int32, WAVES * nj * 16 * SROW, 16
            ]  # the waves' weight rows' scales of four chunks

    elif by_wave:

        @fx.struct
        class Lds:
            stage: fx.Array[fx.Int32, WAVES * nj * 16 * roww, 16]

    else:

        @fx.struct
        class Lds:
            part: fx.Array[
                fx.Int32, WAVES * nj * 64 * 4, 16
            ]  # the waves' partials of an item
            stage: fx.Array[fx.Int32, WAVES * nj * 16 * roww, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        a: fx.Int64,
        w: fx.Int64,
        ws: fx.Int64,
        out: fx.Int64,
        sids: fx.Int64,
        eids: fx.Int64,
        npost: fx.Int64,
        topk_ids: fx.Int64,
        sumsq: fx.Int64,
        num_routes: fx.Int32,
        a_rows: fx.Int32,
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

        r_a = _rsrc(a, a_rows * (k * 2))
        r_out = _rsrc(out, num_routes * (n * 2))
        r_sq = None if up else _rsrc(sumsq, num_routes * (n // 16) * 4)
        r_sid = _rsrc(sids, n_sorted * 4)
        r_eid = _rsrc(eids, n_blocks * 4)
        r_np = _rsrc(npost, 4)

        # Live blocks: the sort's blocks below num_tokens_post_padded less the leading blocks of expert -1. Block
        # b's expert id sits in lane b % 64 of register b // 64.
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
        n_items = (nblk - neg) * tiles
        # Workers: workgroups, or with by_wave the waves (wave w of workgroup g is worker 4 g + w).
        worker = wg * WAVES + wave if by_wave else wg
        workers = grid * WAVES if by_wave else grid
        n_iter = ((n_items - worker + (workers - 1)) // workers) * (
            worker < n_items
        ).select(_i32(1), _i32(0))

        def chunk_of(i, rot):
            """K chunk of the wave's i-th step (the waves of a workgroup's item interleave), each column tile starting
            at its own rotation (so the concurrent items of a block read different parts of their rows)."""
            return (
                (i + rot) % per_wave
                if by_wave
                else ((i + rot) % per_wave) * WAVES + wave
            )

        def w_loads(r_w, r_s, col0, rot, i):
            """Chunk i of the wave: per column group, span row-contiguous 1 KB weight loads (rows of 64 * span B,
            this lane's 16 B of row t * rpi + lane // lpr in load t), and the chunk's span scale dwords of this lane's
            row."""
            kc = chunk_of(i, rot)
            live = kc < chunks if ragged else None
            got = []
            for j in range_constexpr(nj):
                row = col0 + j * 16 + r16
                wv = [
                    fx.Vector(
                        bo.buffer_load(
                            r_w, (col0 + j * 16 + t * rpi + lane // lpr) * (w_row // 4) + kc * (16 * span) + (lane % lpr) * 4,
                            vec_width=4, dtype=T.i32, cache_modifier=CM_NT, mask=live,
                        )
                    )
                    for t in range(span)
                ]  # fmt: skip
                if fx.const_expr(act_lds):
                    got.append((wv, None))  # scales staged four chunks at a time
                else:
                    sv = bo.buffer_load(
                        r_s,
                        row * (s_row // 4) + kc * span,
                        vec_width=span,
                        dtype=T.i32,
                        mask=live,
                    )
                    sv = (
                        [_i32(sv)]
                        if span == 1
                        else [_i32(fx.Vector(sv)[h]) for h in range(span)]
                    )
                    got.append((wv, sv))
            return got

        def s_loads(r_s, col0, rot, m):
            """act_lds: per column group, this lane's row's 4 scale dwords of chunk 4 m + grp of the wave."""
            i = 4 * m + grp
            live = i < per_wave if per_wave % 4 != 0 else None
            return [
                fx.Vector(
                    bo.buffer_load(
                        r_s, (col0 + j * 16 + r16) * (s_row // 4) + chunk_of(i, rot) * 4, vec_width=4, dtype=T.i32,
                        mask=live,
                    )
                )
                for j in range(nj)
            ]  # fmt: skip

        def s_store(got):
            for j in range_constexpr(nj):
                fx.ptr_store(
                    got[j], smem.scl.ptr + ((wave * nj + j) * 16 + r16) * SROW + grp * 4
                )
            # the reads take dwords other lanes of this wave wrote: keep them after the writes
            rocdl.sched_barrier(SCHED_ALL_BUT_LDS)

        def s_read(j, i):
            """act_lds: the 4 scale dwords of chunk i of the wave of this lane's row in column group j."""
            v = fx.Vector(
                fx.ptr_load(
                    smem.scl.ptr + ((wave * nj + j) * 16 + r16) * SROW + (i % 4) * 4,
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            )
            return [_i32(v[h]) for h in range(4)]

        def a_loads(a_row, valid, rot, i):
            """This lane's 8 activations of each MFMA step q of chunk i of the wave: K 32 q + 8 grp .. + 7 of its
            route's row (v8bf16), so the four lanes of a row read 64 contiguous bytes a load."""
            kc = chunk_of(i, rot)
            live = valid & (kc < chunks) if ragged else valid
            base = a_row * (k // 2) + kc * (64 * span) + grp * 4
            return [
                fx.Vector(
                    bo.buffer_load(
                        r_a, base + q * 16, vec_width=4, dtype=T.i32, mask=live
                    )
                ).bitcast(fx.BFloat16)
                for q in range(4 * span)
            ]

        # act_lds: thread t loads pieces t % 16 + 16 u (16 B each, u < span) of row t // 16 of the block's chunk.
        c_row = tid // 16
        c_piece = tid % 16

        def c_loads(c_arow, c_valid, rot, i):
            """This thread's span 16 B pieces of its row of the block's activation chunk i."""
            base = c_arow * (k // 2) + chunk_of(i, rot) * (64 * span) + c_piece * 4
            return [
                fx.Vector(
                    bo.buffer_load(
                        r_a, base + u * 64, vec_width=4, dtype=T.i32, mask=c_valid
                    )
                )
                for u in range(span)
            ]

        def c_store(got, buf):
            for u in range_constexpr(span):
                fx.ptr_store(
                    got[u],
                    smem.act.ptr
                    + (buf * BLOCK_M + c_row) * arow
                    + (c_piece + 16 * u) * 4,
                )

        def c_reads(buf):
            """Of the staged chunk: this lane's 8 activations of each MFMA step q (piece 4 q + grp of its row)."""
            return [
                fx.Vector(
                    fx.ptr_load(
                        smem.act.ptr + (buf * BLOCK_M + r16) * arow + (4 * q + grp) * 4,
                        result_type=fx.Vector.make_type(4, fx.Int32),
                    )
                ).bitcast(fx.BFloat16)
                for q in range(4 * span)
            ]

        zero4 = fx.full(4, 0.0, fx.Float32)
        for it_idx in range(0, n_iter, 1):
            item = worker + _i32(arith.index_cast(T.i32, _to_raw(it_idx))) * workers
            blk = neg + item // tiles
            tile = item % tiles
            bl = blk % 64
            e_sel = e_reg[0]
            for r in range_constexpr(1, e_regs):
                e_sel = (blk >= 64 * r).select(e_reg[r], e_sel)
            expert = fx.Int64(_i32(rocdl.readlane(T.i32, _to_raw(e_sel), _to_raw(bl))))
            r_w = _rsrc(w + expert * w_bytes, w_bytes)
            r_s = _rsrc(ws + expert * s_bytes, s_bytes)
            col0 = tile * bn

            # the four waves of a workgroup (adjacent tiles of one block) share a rotation when they share chunks
            rot = (tile // WAVES if act_lds else tile) % per_wave
            w_next = w_loads(r_w, r_s, col0, rot, 0)
            route = _i32(
                bo.buffer_load(r_sid, blk * BLOCK_M + r16, vec_width=1, dtype=T.i32)
            )
            valid = route < num_routes

            if fx.const_expr(act_lds):
                c_route = _i32(
                    bo.buffer_load(
                        r_sid, blk * BLOCK_M + c_row, vec_width=1, dtype=T.i32
                    )
                )
                c_valid = c_route < num_routes
                c_arow = c_route // top_k if up else c_route
                c_next = c_loads(c_arow, c_valid, rot, 0)
                s_next = s_loads(r_s, col0, rot, 0)
                gpu.barrier()  # every wave has read the previous item's last chunk
                c_store(c_next, 0)
                s_store(s_next)
                gpu.barrier()
            else:
                a_row = route // top_k if up else route
                a_next = a_loads(a_row, valid, rot, 0)
            acc = [zero4 for _ in range(nj)]
            for i in range_constexpr(per_wave):
                # Chunk i's loads were issued one step ahead; issue chunk i + 1's before using them.
                wl = w_next
                if fx.const_expr(act_lds):
                    if fx.const_expr(i + 1 < per_wave):
                        w_next = w_loads(r_w, r_s, col0, rot, i + 1)
                        c_next = c_loads(c_arow, c_valid, rot, i + 1)
                    if fx.const_expr(i % 4 == 0 and i + 4 < per_wave):
                        s_next = s_loads(r_s, col0, rot, i // 4 + 1)
                    al = c_reads(i % 2)
                else:
                    al = a_next
                    if fx.const_expr(i + 1 < per_wave):
                        w_next = w_loads(r_w, r_s, col0, rot, i + 1)
                        a_next = a_loads(a_row, valid, rot, i + 1)
                for j in range_constexpr(nj):
                    wv, sv = wl[j]
                    if fx.const_expr(act_lds):
                        sv = s_read(j, i)
                    # Through this wave's LDS rows into the MFMA layout: a row's dword 4 q + g (K 32 q + 8 g .. + 7,
                    # MFMA step q) is staged at 4 span g + q, so lane (r16, grp) reads its steps h * 4 .. h * 4 + 3 as
                    # 16 B piece h.
                    base = (wave * nj + j) * 16
                    for t in range_constexpr(span):
                        for g in range_constexpr(4):
                            fx.ptr_store(
                                wv[t][g],
                                stage
                                + (
                                    (base + t * rpi + lane // lpr) * roww
                                    + g * (4 * span)
                                    + lane % lpr
                                ),
                            )
                    # The reads below take pieces other lanes of this wave wrote: keep them after the writes.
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
                            # the scale of K block h * 4 + s of the chunk: byte s of scale dword h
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
                if fx.const_expr(act_lds and i % 4 == 3 and i + 1 < per_wave):
                    s_store(
                        s_next
                    )  # after this wave's last read of the four chunks before
                if fx.const_expr(act_lds and i + 1 < per_wave):
                    # chunk i + 1 into the other buffer, which every wave read before the last barrier
                    c_store(c_next, (i + 1) % 2)
                    gpu.barrier()

            def store(j, tot):
                """Columns 4 (lane // 16) + c of route row lane % 16 in column group j: rounded to bf16 (then ReLU² and
                rounded again for up) and stored; for down, also the group's sum of squares of the rounded values."""
                vals = []
                for c in range_constexpr(4):
                    v = fx.Float32(fx.Float32(tot[c]).to(fx.BFloat16))
                    if fx.const_expr(up):
                        r = fx.max(v, fx.Float32(0.0))
                        v = r * r
                    vals.append(v)
                packed = (
                    fx.Vector.from_elements(vals, fx.Float32)
                    .to(fx.BFloat16)
                    .bitcast(fx.Int32)
                )
                col = col0 + j * 16 + grp * 4
                bo.buffer_store(
                    packed, r_out, (route * (n * 2) + col * 2) // 4, mask=valid
                )
                if fx.const_expr(not up):
                    sq = (vals[0] * vals[0] + vals[1] * vals[1]) + (
                        vals[2] * vals[2] + vals[3] * vals[3]
                    )
                    sq = sq + sq.shuffle_xor(_i32(16), _i32(64))
                    sq = sq + sq.shuffle_xor(_i32(32), _i32(64))
                    bo.buffer_store(
                        sq,
                        r_sq,
                        route * (n // 16) + (col0 + j * 16) // 16,
                        mask=valid & (grp == _i32(0)),
                    )

            # Lane l holds output columns 4 (l // 16) + c, c < 4, of route row l % 16: the item's sum over all of K
            # (by_wave), or this wave's partial, summed with the other waves' in wave order through LDS.
            if fx.const_expr(by_wave):
                for j in range_constexpr(nj):
                    store(j, acc[j])
            else:
                gpu.barrier()
                lds = smem.part.ptr
                for j in range_constexpr(nj):
                    fx.ptr_store(
                        acc[j].bitcast(fx.Int32),
                        lds + ((wave * nj + j) * 64 + lane) * 4,
                    )
                gpu.barrier()
                for j in range_constexpr(nj):
                    if wave == j % WAVES:
                        tot = fx.Vector(
                            fx.ptr_load(
                                lds + (j * 64 + lane) * 4,
                                result_type=fx.Vector.make_type(4, fx.Int32),
                            )
                        ).bitcast(fx.Float32)
                        for wv_i in range_constexpr(1, WAVES):
                            p = fx.Vector(
                                fx.ptr_load(
                                    lds + ((wv_i * nj + j) * 64 + lane) * 4,
                                    result_type=fx.Vector.make_type(4, fx.Int32),
                                )
                            ).bitcast(fx.Float32)
                            tot = tot + p
                        store(j, tot)

        if fx.const_expr(not up):
            # Rows of routes to other ranks' experts: 16 B pieces spread over the whole grid.
            r_tk = _rsrc(topk_ids, num_routes * 4)
            per_row = n // 8
            total = num_routes * per_row
            g_tid = wg * THREADS + tid
            n_z = (total - g_tid + (grid * THREADS - 1)) // (grid * THREADS)
            n_z = (g_tid < total).select(n_z, _i32(0))
            for z_idx in range(0, n_z, 1):
                piece = g_tid + _i32(arith.index_cast(T.i32, _to_raw(z_idx))) * (
                    grid * THREADS
                )
                r = piece // per_row
                eid = _i32(bo.buffer_load(r_tk, r, vec_width=1, dtype=T.i32))
                bo.buffer_store(
                    fx.full(4, 0, fx.Int32),
                    r_out,
                    r * (n // 2) + (piece % per_row) * 4,
                    mask=eid < 0,
                )

    @flyc.jit
    def launch(
        a: fx.Int64,
        w: fx.Int64,
        ws: fx.Int64,
        out: fx.Int64,
        sids: fx.Int64,
        eids: fx.Int64,
        npost: fx.Int64,
        topk_ids: fx.Int64,
        sumsq: fx.Int64,
        num_routes: fx.Int32,
        a_rows: fx.Int32,
        n_blocks: fx.Int32,
        n_sorted: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            a,
            w,
            ws,
            out,
            sids,
            eids,
            npost,
            topk_ids,
            sumsq,
            num_routes,
            a_rows,
            n_blocks,
            n_sorted,
        ).launch(grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


@functools.cache
def _num_cus(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _configs(num_tokens: int):
    """Launch configurations ``(nj, wg_per_cu, by_wave)`` of the up and down projections of a batch: column groups of
    16 a work item, workgroups a CU, and whether a wave takes whole items. One token's up projection takes one column
    group and three workgroups a CU; up to WAVE_ITEMS_TOKENS - 1 tokens two and two, with a workgroup's waves splitting
    an item's K; from WAVE_ITEMS_TOKENS tokens on, items of four column groups a wave over all of K, one workgroup a
    CU."""
    if num_tokens >= WAVE_ITEMS_TOKENS:
        return (4, 1, True), (4, 1, True)
    return ((1, 3, False) if num_tokens == 1 else (2, 2, False)), (2, 2, False)


def _projection(
    a,
    w,
    w_scale,
    out,
    sorted_ids,
    expert_ids,
    num_post,
    topk_ids,
    sumsq,
    *,
    up,
    top_k,
    cfg,
):
    """One projection into ``out``; ``topk_ids`` (down only) marks the rows to write as zeros, ``sumsq`` (down
    only) takes the rows' sums of squares a 16 columns."""
    nj, wg_per_cu, by_wave = cfg
    num_experts, n, k_packed = w.shape
    k = 2 * k_packed
    if a.shape[1] != k or k % CHUNK != 0:
        raise ValueError(
            f"FlyDSL MXFP4 experts need K = 2 * packed K, a multiple of {CHUNK}; got activation width "
            f"{a.shape[1]} and weights {tuple(w.shape)}"
        )
    if n % (16 * nj) != 0:
        raise ValueError(
            f"FlyDSL MXFP4 experts need N a multiple of a work item's {16 * nj} columns; got weights {tuple(w.shape)}"
        )
    if w_scale.shape != (num_experts, n, k // 32):
        raise ValueError(
            f"MXFP4 scales {tuple(w_scale.shape)} do not match weights {tuple(w.shape)}"
        )
    assert a.dtype == torch.bfloat16 and a.is_contiguous()
    assert w.dtype == torch.uint8 and w.is_contiguous() and w_scale.is_contiguous()
    assert up or topk_ids.dtype == torch.int32
    n_blocks = expert_ids.numel()
    grid = _num_cus(a.device.index) * wg_per_cu
    _run_compiled(
        _build(n, k, up, top_k, nj, grid, -(-n_blocks // 64), by_wave),
        a.data_ptr(),
        w.data_ptr(),
        w_scale.data_ptr(),
        out.data_ptr(),
        sorted_ids.data_ptr(),
        expert_ids.data_ptr(),
        num_post.data_ptr(),
        0 if up else topk_ids.data_ptr(),
        0 if up else sumsq.data_ptr(),
        out.shape[0],
        a.shape[0],
        n_blocks,
        sorted_ids.numel(),
        fx.Stream(torch.cuda.current_stream(a.device).cuda_stream),
    )


def ergo_decode_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unweighted ``[T * top_k, H]`` route rows (bf16) of non-gated relu2 MXFP4 experts, and their sums of squares a
    16 columns ``[T * top_k, H / 16]`` (fp32; rows of other ranks' routes not written).

    ``topk_ids`` int32 ``[T, top_k]``, -1 for routes to other ranks' experts; the sort is
    ``moe_align_block_size(topk_ids, 16, E)``'s.
    """
    if (
        expert_ids.numel() != -(-sorted_ids.numel() // BLOCK_M)
        or sorted_ids.dtype != torch.int32
    ):
        raise ValueError(
            f"FlyDSL MXFP4 experts need an int32 sort in blocks of {BLOCK_M} routes; got {sorted_ids.numel()} "
            f"sorted ids ({sorted_ids.dtype}) in {expert_ids.numel()} blocks"
        )
    num_tokens, top_k = topk_ids.shape
    num_routes = num_tokens * top_k
    inter = w1.shape[1]
    hidden = w2.shape[1]
    up_rows = torch.empty(
        (num_routes, inter), dtype=hidden_states.dtype, device=hidden_states.device
    )
    down = torch.empty(
        (num_routes, hidden), dtype=hidden_states.dtype, device=hidden_states.device
    )
    sumsq = torch.empty(
        (num_routes, hidden // 16), dtype=torch.float32, device=hidden_states.device
    )
    sort = (sorted_ids, expert_ids, num_tokens_post_padded)
    up_cfg, down_cfg = _configs(num_tokens)
    _projection(
        hidden_states,
        w1,
        w1_scale,
        up_rows,
        *sort,
        None,
        None,
        up=True,
        top_k=top_k,
        cfg=up_cfg,
    )
    _projection(
        up_rows,
        w2,
        w2_scale,
        down,
        *sort,
        topk_ids,
        sumsq,
        up=False,
        top_k=top_k,
        cfg=down_cfg,
    )
    return down, sumsq


def build(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    top_k: int,
    max_tokens: int,
) -> None:
    """Builds every kernel ``ergo_decode_experts`` runs on these weights for batches of 1 to ``max_tokens`` tokens
    sorted by ``sort_capacity`` (a projection's kernel depends on the batch only through ``_configs`` and the sort's
    block count), by launching each once on a batch whose routes all go to other ranks' experts: no weights are read
    and the route rows come out zero."""
    num_local = w1.shape[0]
    dev = w1.device
    batches = {}  # kernels of a batch -> its token count
    for num_tokens in range(1, max_tokens + 1):
        n_blocks = -(-sort_capacity(num_tokens * top_k, num_local) // BLOCK_M)
        batches.setdefault((_configs(num_tokens), -(-n_blocks // 64)), num_tokens)
    for num_tokens in batches.values():
        num_routes = num_tokens * top_k
        cap = sort_capacity(num_routes, num_local)
        ergo_decode_experts(
            torch.zeros(
                (num_tokens, w1.shape[2] * 2), dtype=torch.bfloat16, device=dev
            ),
            w1,
            w2,
            w1_scale,
            w2_scale,
            torch.full((num_tokens, top_k), -1, dtype=torch.int32, device=dev),
            torch.full((cap,), num_routes, dtype=torch.int32, device=dev),
            torch.full((-(-cap // BLOCK_M),), -1, dtype=torch.int32, device=dev),
            torch.zeros((1,), dtype=torch.int32, device=dev),
        )
