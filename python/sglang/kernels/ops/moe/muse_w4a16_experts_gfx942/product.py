"""One of the two expert products of a step on gfx942, one launch: gate/up or down.

* gate/up: ``act[pair] = silu(g) * u``, ``(g, u) = W13[expert of pair] x[token of pair]``;
  W13 ``[E, 8192, 4096]`` MXFP4, gate rows then up rows; act BF16 ``[8 S, 4096]`` with
  every 8 K in the order 0, 2, 4, 6, 1, 3, 5, 7 (what the down product reads).
* down: ``y[pair] = W2[expert of pair] act[pair]``, W2 ``[E, 4096, 4096]`` MXFP4, y BF16
  ``[8 S, 4096]`` in K order.

A task is 16 rows of a slot's expert, taken by one wave: 8 gate rows and the 8 up rows
of the same K, or 16 rows in a row of W2. Wave ``w`` of workgroup ``b`` takes tasks
``w BLOCKS + b``, ``+ BLOCKS WAVES``, ... Two forms, by the slot's pairs:

* One pair (most slots of a small decode batch): the wave's 64 lanes read **one row
  front to back**, 16 bytes a lane, 1 KiB a load, which on MI300X reads the weights
  faster than 16 rows side by side. The products come off the diagonal of the 16x16x16
  MFMA: with A the weights and B the activations of the same K in every lane,
  ``C[i][i]`` sums the products of lanes ``i``, ``i + 16``, ``i + 32``, ``i + 48``.
* More pairs: 16 rows x up to 16 columns, the lanes ``(row % 16, K / 32 % 4)`` reading
  the rows' bytes front to back (16 rows x 64 bytes a 128-K step).

Preshuffled weights are read in the second form whatever the pairs.

The MXFP4 decode, the grid and the slot table are ``w4a16_experts_gfx942``'s.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl.expr import const_expr
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import Int64

from ..w4a16_experts_gfx942._isa import (
    _STREAM,
    BLOCKS,
    CM_NT,
    TAB0,
    TAB_PAIR,
    TAB_SLOT,
    THREADS,
    WAVES,
    ld_i32,
    ld_vec,
    read_lane,
    rsrc,
    sload,
    uniform,
    xshfl,
)
from ..w4a16_experts_gfx942.mxfp4_bf16 import (
    dequant,
    mfma16,
    step_mfma,
    tables,
    weight_load,
)
from . import HIDDEN, INTER, TOP_K

ROW_DWORDS = HIDDEN // 8  # a row's weight bytes / 4
SCALE_DWORDS = HIDDEN // 128  # a row's scale bytes / 4
ROW_LOADS = HIDDEN // (64 * 32)  # 1 KiB loads a row in the one-pair form
STEPS = HIDDEN // 128  # 128-K steps a row in the 16-column form
QUADS = STEPS // 4  # a scale load covers 4 steps
HALF_SCALE_DWORDS = 8 * SCALE_DWORDS  # the scale codes of a task's gate (or up) rows
TASK_SCALE_DWORDS = 2 * HALF_SCALE_DWORDS
# The one-pair form stages a task's scale codes in the LDS, a region a wave.
LDS_BYTES = WAVES * TASK_SCALE_DWORDS * 4
assert LDS_BYTES <= 64 << 10  # gfx942's LDS a workgroup
# Weights loaded ahead of the ones being multiplied: rows in the one-pair form,
# 4-step quads in the 16-column form. Measured on MI300X: deeper did not help.
ROWS_AHEAD = 2
QUADS_AHEAD = 2


def _scale_lds():
    @fx.struct
    class Lds:
        scales: fx.Array[fx.Int32, LDS_BYTES // 4, 16]

    return fx.SharedAllocator().allocate(Lds).peek().scales.ptr


# This lane's bytes of a row: K ``2048 ld + 32 lane ..`` of load ld.
def _row_weights(a, row, lane):
    return [
        ld_vec(a["w"], row * ROW_DWORDS + 256 * ld + 4 * lane, 4, CM_NT)
        for ld in range(ROW_LOADS)
    ]


# The scale codes of the task's 8 gate rows (half 0) or 8 up rows (half 1),
# in 1 KiB loads into this wave's part of the LDS; a short load repeats its end.
def _scales_to_lds(a, row0, half, lane):
    for k in range(-(-HALF_SCALE_DWORDS // 256)):
        last = min(256, HALF_SCALE_DWORDS - 256 * k) - 4
        at = 256 * k + fx.min(4 * lane, last)
        v = ld_vec(a["s"], row0 * SCALE_DWORDS + at, 4, CM_NT)
        base = a["wave"] * TASK_SCALE_DWORDS + half * HALF_SCALE_DWORDS
        fx.ptr_store(v, a["slds"] + (base + at))


# Row r's scale dwords of this lane, from the LDS: its code is byte ``lane % 4``.
def _scale_words(a, r, lane):
    at = a["wave"] * TASK_SCALE_DWORDS + r * SCALE_DWORDS + lane // 4
    return [
        fx.Int32(fx.ptr_load(a["slds"] + (at + 16 * ld))) for ld in range(ROW_LOADS)
    ]


# The rows of task j of a slot: rows row0 .. + 7 and row0 + gap .. + 7 of its expert.
def _task_row0(a, slot, j):
    return sload(a["tab"], slot) * a["n_rows"] + a["row_step"] * j


def _task_rows(a, row0):
    return [row0 + r for r in range(8)] + [row0 + a["gap"] + r for r in range(8)]


def _task_scales_to_lds(a, row0, lane):
    _scales_to_lds(a, row0, 0, lane)
    _scales_to_lds(a, row0 + a["gap"], 1, lane)


def _mfma_row(a, row0, col):
    return row0 + (col < 8).select(col, col + (a["gap"] - 8))


# The wave's sum of the accumulator's diagonal, four lane quads at 0, 20, 40 and 60;
# entry (i, i) is element i % 4 of lane i + 16 (i // 4).
def _diagonal_sum(acc, lane):
    m = lane % 4
    d = (m == 0).select(
        acc[0], (m == 1).select(acc[1], (m == 2).select(acc[2], acc[3]))
    )
    d = d + xshfl(d, 1)
    d = d + xshfl(d, 2)
    q = [read_lane(d.bitcast(fx.Int32), 20 * g).bitcast(fx.Float32) for g in range(4)]
    return (q[0] + q[1]) + (q[2] + q[3])


# silu(gate) * up in f32, as muse_moe_triton; the pack below rounds it to BF16 once.
def _swiglu(a, g, u):
    sig = fx.Float32(1.0) / (
        fx.Float32(1.0) + fx.Float32(fmath.exp(fx.Float32(0.0) - g))
    )
    return g * sig * u


# Two f32 rounded to BF16 and packed into one word.
def _bf16_pair(lo, hi):
    packed = fx.Vector.from_elements([lo, hi], fx.Float32).to(fx.BFloat16)
    return packed.bitcast(fx.Float32)[0].bitcast(fx.Int32)


# Gate rows 8 j .. and up rows 8 j .. of the slot's expert times its one token,
# then SwiGLU: K 8 j .. of the pair's activations.
@flyc.jit
def _row_task(a, slot, j, lane):
    pair = sload(a["tab"], slot + TAB_PAIR)
    row0 = _task_row0(a, slot, j)
    at = (pair // a["per_x"]) * (HIDDEN // 2) + 16 * lane
    xs = [
        [ld_vec(a["xp"], at + 1024 * ld + 4 * d, 4) for d in range(4)]
        for ld in range(ROW_LOADS)
    ]
    _task_scales_to_lds(a, row0, lane)
    # The task's rows in order: 8 of gate, then the 8 of up.
    rows = _task_rows(a, row0)
    pend = [_row_weights(a, rows[r], lane) for r in range(ROWS_AHEAD)]
    # Left alone, LLVM's scheduler moves a load down to its first use;
    # the barriers pin each row's loads ahead of the rows multiplied before it.
    rocdl.sched_barrier(0)
    res = fx.Float32(0.0)
    for r in range_constexpr(16):
        if const_expr(r + ROWS_AHEAD < 16):
            pend.append(_row_weights(a, rows[r + ROWS_AHEAD], lane))
            rocdl.sched_barrier(0)
        ws = pend[r]
        ss = _scale_words(a, r, lane)
        accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
        for ld in range_constexpr(ROW_LOADS):
            tab = tables((ss[ld] >> ((lane % 4) * 8)) & 0xFF)
            for d in range_constexpr(4):
                even, odd = dequant(ws[ld][d], tab)
                x = xs[ld][d]
                accs[0] = mfma16(
                    even, fx.Vector.from_elements([x[0], x[1]], fx.Int32), accs[0]
                )
                accs[1] = mfma16(
                    odd, fx.Vector.from_elements([x[2], x[3]], fx.Int32), accs[1]
                )
        s = _diagonal_sum(accs[0] + accs[1], lane)
        res = (lane == r).select(s, res)
    if const_expr(a["down"]):
        word = _bf16_pair(res, xshfl(res, 1))
        if (lane < 16) & ((lane & 1) == 0):
            bo.buffer_store(
                word, rsrc(a["out"]), pair * (HIDDEN // 2) + 8 * j + lane // 2
            )
        return
    # Lanes 0 .. 7 hold the gate sums and lanes 8 .. 15 the up sums of the same K;
    # row_shl 8 brings a lane the up sum of its K.
    bits = res.bitcast(fx.Int32)
    up = fx.Int32(update_dpp_i32(bits, bits, 0x108, 0xF, 0x3, False))
    y = _swiglu(a, res, up.bitcast(fx.Float32))
    # K 0, 2 | 4, 6 | 1, 3 | 5, 7 of the group: lanes 0, 4, 1, 5 store with lane ^ 2.
    word = _bf16_pair(y, xshfl(y, 2))
    if (lane < 8) & ((lane & 2) == 0):
        dword = 2 * (lane & 1) + lane // 4
        bo.buffer_store(word, rsrc(a["out"]), pair * (INTER // 2) + 4 * j + dword)


# The lane's weights of a row for steps 4 quad .., and each step's scale code as
# (dword, bit offset of the code).
def _quad_loads(a, row, q, quad):
    if const_expr(a["preshuffled"]):
        return _preshuffled_quad_loads(a, row, q, quad)
    ws = [weight_load(a["w"], row, HIDDEN // 2, q, 4 * quad + i) for i in range(4)]
    codes = ld_vec(a["s"], row * SCALE_DWORDS + 4 * quad, 4, CM_NT)
    return ws, [(codes[i], q * 8) for i in range(4)]


# The same bytes in AITER's layout. Weights (shuffle_weight 16 x 16): 16 rows x 128 K a
# KiB, lane by lane. Scales (e8m0_shuffle): 32 rows x 256 K in 256 bytes, a dword a
# lane: 2 steps x 2 tiles of 16 rows.
def _preshuffled_quad_loads(a, row, q, quad):
    tile, r = row // 16, row % 16
    at = tile * (16 * ROW_DWORDS) + 1024 * quad + 64 * q + 4 * r
    ws = [ld_vec(a["w"], at + 256 * i, 4, CM_NT) for i in range(4)]
    at = (tile // 2) * (32 * SCALE_DWORDS) + 128 * quad + 16 * q + r
    codes = [ld_i32(a["s"], at + 64 * h, CM_NT) for h in range(2)]
    return ws, [(codes[i // 2], (2 * (i % 2) + tile % 2) * 8) for i in range(4)]


def _x_loads(a, tok, q, step):
    at = tok * (HIDDEN // 2) + 64 * step + 16 * q
    return [ld_vec(a["xp"], at + 4 * d, 4) for d in range(4)]


# Gate rows 8 j .. and up rows 8 j .. of the slot's expert times its cnt columns,
# then SwiGLU.
@flyc.jit
def _wide_task(a, slot, cnt, j, lane):
    col, q = lane % 16, lane // 16
    pair = ld_i32(a["tab"], slot + TAB_PAIR + fx.min(col, cnt - 1))
    tok = pair // a["per_x"]
    # As a row of the MFMA, lane % 16 is one of 8 gate rows, then of the 8 up rows.
    row = _mfma_row(a, _task_row0(a, slot, j), col)
    pend = [_quad_loads(a, row, q, b) for b in range(QUADS_AHEAD)]
    xs_next = _x_loads(a, tok, q, 0)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    for b in range_constexpr(QUADS):
        if const_expr(b + QUADS_AHEAD < QUADS):
            pend.append(_quad_loads(a, row, q, b + QUADS_AHEAD))
        ws, codes = pend[b]
        for i in range_constexpr(4):
            step = 4 * b + i
            xs = xs_next
            if const_expr(step + 1 < STEPS):
                xs_next = _x_loads(a, tok, q, step + 1)
            # Keeps a step's loads where they are issued;
            # LLVM's scheduler otherwise moves them many steps up, out of registers.
            rocdl.sched_barrier(0)
            word, shift = codes[i]
            code = (fx.Int32(word) >> shift) & 0xFF
            accs = step_mfma(accs, ws[i], tables(code), xs)
    # A lane holds rows 4 q .. of its column: gate in lane groups 0 and 1,
    # the up sums of the same K 32 lanes further.
    sums = accs[0] + accs[1]
    if const_expr(a["down"]):
        if col < cnt:
            at = pair * (HIDDEN // 2) + 8 * j + 2 * q
            bo.buffer_store(_bf16_pair(sums[0], sums[1]), rsrc(a["out"]), at)
            bo.buffer_store(_bf16_pair(sums[2], sums[3]), rsrc(a["out"]), at + 1)
        return
    y = [_swiglu(a, sums[n], sums[n].shuffle_xor(32, 64)) for n in range(4)]
    # K 0, 2 | 4, 6 | 1, 3 | 5, 7 of the group: this lane has K 4 q .. of it.
    if (col < cnt) & (q < 2):
        at = pair * (INTER // 2) + 4 * j + q
        bo.buffer_store(_bf16_pair(y[0], y[2]), rsrc(a["out"]), at)
        bo.buffer_store(_bf16_pair(y[1], y[3]), rsrc(a["out"]), at + 2)


@flyc.jit
def _run(a, bid, tid):
    lane = tid % 64
    wave = uniform(tid // 64)
    total = sload(a["tab"], 0) * a["tasks"]
    for task in range(wave * BLOCKS + bid, total, BLOCKS * WAVES):
        slot = TAB0 + TAB_SLOT * (task // a["tasks"])
        j = task % a["tasks"]
        cnt = sload(a["tab"], slot + 1)
        if const_expr(a["preshuffled"]):
            _wide_task(a, slot, cnt, j, lane)
        elif cnt > 1:
            _wide_task(a, slot, cnt, j, lane)
        else:
            _row_task(a, slot, j, lane)


# launch(w, s, x, tab, out, stream) takes addresses. Gate/up: x is prep's xp [S, 4096],
# out is act; down: x is act, out is y.
def build_product(*, down: bool, preshuffled: bool = False):
    name = "muse_w4a16_experts_gfx942_" + ("down" if down else "gate_up")
    if preshuffled:
        name += "_preshuffled"
    rows = HIDDEN if down else 2 * INTER  # of an expert's weight

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(w: Int64, s: Int64, x: Int64, tab: Int64, out: Int64):
        a = {"w": w, "s": s, "xp": x, "tab": tab, "out": out, "down": down}
        a["preshuffled"] = preshuffled
        a["n_rows"], a["tasks"] = rows, rows // 16
        a["gap"], a["row_step"] = (8, 16) if down else (INTER, 8)
        a["per_x"] = 1 if down else TOP_K  # pairs that share a row of x
        # Only the one-pair form, which reads the stored layout alone, stages scales.
        a["slds"] = None if preshuffled else _scale_lds()
        a["wave"] = uniform(fx.thread_idx.x // 64)
        _run(a, fx.block_idx.x, fx.thread_idx.x)

    @flyc.jit
    def launch(
        w: Int64,
        s: Int64,
        x: Int64,
        tab: Int64,
        out: Int64,
        stream: fx.Stream = _STREAM,
    ):
        kernel(w, s, x, tab, out).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch
