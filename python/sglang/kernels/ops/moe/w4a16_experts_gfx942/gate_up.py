"""The routed experts' gate/up product and SwiGLU of one rank on gfx942, one launch.

``act[pair] = swiglu(W13[expert of pair] x[token of pair])``: W13 ``[E, 2 I, 6144]``
MXFP4 (``mxfp4_bf16``), gate rows then up rows; x ``[S, 6144]`` BF16; act ``[top_k S, I]``
BF16 with every 8 K in the order 0, 2, 4, 6, 1, 3, 5, 7 (what ``down`` reads). I is
the rank's intermediate width, a constant of the build.

A task is 8 gate rows and the 8 up rows of the same K of a slot's expert, taken by one
wave: wave ``w`` of workgroup ``b`` takes tasks ``w BLOCKS + b``, ``+ BLOCKS WAVES``,
... Two forms, by the slot's pairs:

* One pair (most slots of a small decode batch): the wave's 64 lanes read **one row
  front to back**, 16 bytes a lane, 1 KiB a load, which on MI300X reads the weights
  faster than 16 rows side by side. The lane keeps its 96 K of the token's
  activations in registers, and its products come off the diagonal of the 16x16x16
  MFMA: with A the weights and B the activations of the same K in every lane,
  ``C[i][i]`` sums the products of lanes ``i``, ``i + 16``, ``i + 32``, ``i + 48``.
  After a row's 24 MFMAs the 16 diagonal entries are summed over the wave.
* More pairs: 16 rows x up to 16 columns, the lanes ``(row % 16, K / 32 % 4)`` reading
  the rows' bytes front to back (16 rows x 64 bytes a 128-K step).

Both read ``xp``, the activations in the K order above (what ``mxfp4_bf16.dequant``
leaves a weight dword in), and the slot table; ``prep`` writes both.

SwiGLU-OAI rounds to BF16 where ``_clamped_swiglu_oai`` (the stock W4A16 path) does,
and reads the sigmoid from a table ``torch.sigmoid`` filled, so given the same
gate/up product the two are bit-identical. Plain SwiGLU does the same against
``silu_and_mul``, with a table of its BF16-rounded SiLU.
"""

from typing import Optional

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Int64

from . import HIDDEN
from ._isa import (
    _STREAM,
    BLOCKS,
    CM_NT,
    TAB0,
    TAB_PAIR,
    TAB_SLOT,
    THREADS,
    WAVES,
    bf16_round,
    ld_i32,
    ld_vec,
    read_lane,
    rsrc,
    sload,
    slot_tasks,
    uniform,
    xshfl,
)
from .mxfp4_bf16 import (
    code_tables,
    dequant,
    mfma16,
    preshuffled_weight_load,
    scale_codes,
    step_mfma,
    tables,
    weight_load,
)

ROW_DWORDS = HIDDEN // 8  # a row's weight bytes / 4
SCALE_DWORDS = HIDDEN // 128  # a row's scale bytes / 4
ROW_LOADS = HIDDEN // (64 * 32)  # 1 KiB loads a row in the one-pair form
STEPS = HIDDEN // 128  # 128-K steps a row in the 16-column form
QUADS = STEPS // 4  # a scale load covers 4 steps
HALF_SCALE_DWORDS = 8 * SCALE_DWORDS  # the scale codes of a task's gate (or up) rows
TASK_SCALE_DWORDS = 2 * HALF_SCALE_DWORDS
TABLE_ENTRIES = 1 << 16  # f32 sigmoid (or SiLU) of every BF16 bit pattern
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
        ld_vec(a["w13"], row * ROW_DWORDS + 256 * ld + 4 * lane, 4, CM_NT)
        for ld in range(ROW_LOADS)
    ]


# The scale codes of the task's 8 gate rows (half 0) or 8 up rows (half 1),
# in 1 KiB loads into this wave's part of the LDS; a short load repeats its end.
def _scales_to_lds(a, row0, half, lane):
    for k in range(-(-HALF_SCALE_DWORDS // 256)):
        last = min(256, HALF_SCALE_DWORDS - 256 * k) - 4
        at = 256 * k + fx.min(4 * lane, last)
        v = ld_vec(a["s13"], row0 * SCALE_DWORDS + at, 4, CM_NT)
        base = a["wave"] * TASK_SCALE_DWORDS + half * HALF_SCALE_DWORDS
        fx.ptr_store(v, a["slds"] + (base + at))


# Row r's scale dwords of this lane, from the LDS: its code is byte ``lane % 4``.
def _scale_words(a, r, lane):
    at = a["wave"] * TASK_SCALE_DWORDS + r * SCALE_DWORDS + lane // 4
    return [
        fx.Int32(fx.ptr_load(a["slds"] + (at + 16 * ld))) for ld in range(ROW_LOADS)
    ]


# _process_weights_triton_w4a16 leaves an expert's gate rows first, then its up rows;
# only the four functions below read that order of its 2 I rows of w13.
def _task_row0(a, slot, j):
    return sload(a["tab"], slot) * (2 * a["inter"]) + 8 * j


def _task_rows(a, row0):
    up0 = row0 + a["inter"]
    return [row0 + r for r in range(8)] + [up0 + r for r in range(8)]


def _task_scales_to_lds(a, row0, lane):
    _scales_to_lds(a, row0, 0, lane)
    _scales_to_lds(a, row0 + a["inter"], 1, lane)


def _mfma_row(a, row0, col):
    return row0 + (col < 8).select(col, col + (a["inter"] - 8))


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


# The f32 table entry of a gate that holds a BF16 value.
def _lookup(a, g):
    word = (g.bitcast(fx.Int32) >> 16) & (TABLE_ENTRIES - 1)
    return ld_i32(a["act_table"], word).bitcast(fx.Float32)


# _clamped_swiglu_oai, or without a limit silu_and_mul, on a (gate, up) pair of f32
# sums: BF16 after each tensor op.
def _swiglu(a, g, u):
    if a["limit"] is None:
        return bf16_round(_lookup(a, bf16_round(g)) * bf16_round(u))
    g = fx.min(bf16_round(g), fx.Float32(a["limit"]))
    u = fx.max(fx.min(bf16_round(u), fx.Float32(a["limit"])), fx.Float32(-a["limit"]))
    ag = bf16_round(g * fx.Float32(a["alpha"]))
    return bf16_round(bf16_round(g * _lookup(a, ag)) * bf16_round(u + fx.Float32(1.0)))


# Two f32 that hold BF16 values, packed into one word.
def _bf16_pair(lo, hi):
    packed = fx.Vector.from_elements([lo, hi], fx.Float32).to(fx.BFloat16)
    return packed.bitcast(fx.Float32)[0].bitcast(fx.Int32)


# Gate rows 8 j .. and up rows 8 j .. of the slot's expert times its one token,
# then SwiGLU: K 8 j .. of the pair's activations.
@flyc.jit
def _row_task(a, slot, j, lane):
    pair = sload(a["tab"], slot + TAB_PAIR)
    row0 = _task_row0(a, slot, j)
    at = (pair // a["top_k"]) * (HIDDEN // 2) + 16 * lane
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
    # Lanes 0 .. 7 hold the gate sums and lanes 8 .. 15 the up sums of the same K;
    # row_shl 8 brings a lane the up sum of its K.
    bits = res.bitcast(fx.Int32)
    up = fx.Int32(update_dpp_i32(bits, bits, 0x108, 0xF, 0x3, False))
    y = _swiglu(a, res, up.bitcast(fx.Float32))
    # K 0, 2 | 4, 6 | 1, 3 | 5, 7 of the group: lanes 0, 4, 1, 5 store with lane ^ 2.
    word = _bf16_pair(y, xshfl(y, 2))
    if (lane < 8) & ((lane & 2) == 0):
        dword = 2 * (lane & 1) + lane // 4
        bo.buffer_store(word, rsrc(a["out"]), pair * (a["inter"] // 2) + 4 * j + dword)


# The lane's weights of a row for steps 4 quad .. and their scale codes, a step each.
def _quad_loads(a, row, q, quad):
    load = preshuffled_weight_load if a["preshuffled"] else weight_load
    ws = [load(a["w13"], row, HIDDEN // 2, q, 4 * quad + i) for i in range(4)]
    return ws, scale_codes(a["s13"], row, STEPS, q, 4 * quad, 4, a["preshuffled"])


def _x_loads(a, tok, q, step):
    at = tok * (HIDDEN // 2) + 64 * step + 16 * q
    return [ld_vec(a["xp"], at + 4 * d, 4) for d in range(4)]


# Gate rows 8 j .. and up rows 8 j .. of the slot's expert times its cnt columns,
# then SwiGLU.
@flyc.jit
def _wide_task(a, slot, cnt, j, lane):
    col, q = lane % 16, lane // 16
    pair = ld_i32(a["tab"], slot + TAB_PAIR + fx.min(col, cnt - 1))
    tok = pair // a["top_k"]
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
            accs = step_mfma(accs, ws[i], code_tables(codes[i]), xs)
    # A lane holds rows 4 q .. of its column: gate in lane groups 0 and 1,
    # the up sums of the same K 32 lanes further.
    sums = accs[0] + accs[1]
    y = [_swiglu(a, sums[n], sums[n].shuffle_xor(32, 64)) for n in range(4)]
    # K 0, 2 | 4, 6 | 1, 3 | 5, 7 of the group: this lane has K 4 q .. of it.
    if (col < cnt) & (q < 2):
        at = pair * (a["inter"] // 2) + 4 * j + q
        bo.buffer_store(_bf16_pair(y[0], y[2]), rsrc(a["out"]), at)
        bo.buffer_store(_bf16_pair(y[1], y[3]), rsrc(a["out"]), at + 2)


@flyc.jit
def _run(a, bid, tid):
    lane = tid % 64
    wave = uniform(tid // 64)
    total = sload(a["tab"], 0)
    for task in range(wave * BLOCKS + bid, total, BLOCKS * WAVES):
        slot = TAB0 + TAB_SLOT * (task // a["tasks"])
        j = task % a["tasks"]
        cnt = sload(a["tab"], slot + 1)
        # No row of the preshuffled weights is in one piece for the one-pair form.
        if const_expr(a["preshuffled"]):
            _wide_task(a, slot, cnt, j, lane)
        elif cnt > 1:
            _wide_task(a, slot, cnt, j, lane)
        else:
            _row_task(a, slot, j, lane)


# launch(w13, s13, xp, tab, act_table, out, stream) takes addresses. act_table is f32,
# indexed by BF16 bits: the sigmoid, or SiLU when alpha and limit are None.
# out: BF16 [top_k S, inter].
def build_gate_up(
    alpha: Optional[float],
    limit: Optional[float],
    inter: int,
    top_k: int,
    preshuffled: bool = False,
):
    name = "w4a16_experts_gfx942_gate_up" + ("_preshuffled" if preshuffled else "")

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        w13: Int64, s13: Int64, xp: Int64, tab: Int64, act_table: Int64, out: Int64
    ):
        a = {
            "w13": w13,
            "s13": s13,
            "xp": xp,
            "tab": tab,
            "act_table": act_table,
            "out": out,
        }
        a["alpha"], a["limit"] = alpha, limit
        a["preshuffled"], a["top_k"] = preshuffled, top_k
        a["inter"], a["tasks"] = inter, slot_tasks(inter)
        a["slds"] = _scale_lds()
        a["wave"] = uniform(fx.thread_idx.x // 64)
        _run(a, fx.block_idx.x, fx.thread_idx.x)

    @flyc.jit
    def launch(
        w13: Int64,
        s13: Int64,
        xp: Int64,
        tab: Int64,
        act_table: Int64,
        out: Int64,
        stream: fx.Stream = _STREAM,
    ):
        kernel(w13, s13, xp, tab, act_table, out).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch
