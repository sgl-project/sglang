"""What the two products read, written on the device from the step's routing: the
slot table and the K-permuted activations. One launch.

The table (``_isa``) groups the step's (token, expert) pairs by expert, in expert
order, up to SLOT_COLS a slot, an expert's pairs in the order they come. One wave
builds it, a lane for every 64th expert from its index on:

1. Which rows route to the lane's experts, as bit masks over the rows, one mask a
   position in the row. The rows are walked once (not the pairs), each of a row's
   experts broadcast to the lanes.
2. A prefix sum over the lanes of the slots each expert needs: where its slots start.
3. Every lane writes its experts' slots itself, a set bit of its masks at a time.

``xp`` is x with every 8 K in the order 0, 2, 4, 6, 1, 3, 5, 7: a byte permute, a
thread taking 8 K at a time.
"""

import functools
import operator

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Int32, Int64

from . import HIDDEN, MAX_ROWS
from ._isa import (
    _STREAM,
    BLOCKS,
    SLOT_COLS,
    TAB0,
    TAB_PAIR,
    TAB_SLOT,
    THREADS,
    ld_i32,
    ld_vec,
    read_lane,
    routed,
    rsrc,
    slot_tasks,
    uniform,
)
from .mxfp4_bf16 import perm

# Byte selectors over two words of two BF16 each: their low halves, their high halves.
_LOW_HALVES = 0x05040100
_HIGH_HALVES = 0x07060302
# A lane's row masks are two 32-bit words.
assert MAX_ROWS == 64


def _any(masks):
    return functools.reduce(operator.or_, masks)


def _popcount(v):
    return fx.Int32(fmath.ctpop(fx.Int32(v)))


# (the inclusive prefix sum of x over the wave's lanes, the wave's total)
def _wave_prefix(x, lane):
    for k in (1, 2, 4, 8):
        # row_shr k: a lane takes the lane k below it in its row of 16, the first k zero
        x = x + fx.Int32(update_dpp_i32(fx.Int32(0), x, 0x110 + k, 0xF, 0xF, True))
    rows = [read_lane(x, 16 * r + 15) for r in range(4)]
    zero = fx.Int32(0)
    below = (
        (lane >= 16).select(rows[0], zero)
        + (lane >= 32).select(rows[1], zero)
        + (lane >= 48).select(rows[2], zero)
    )
    return x + below, rows[0] + rows[1] + rows[2] + rows[3]


# A mask a position in the row for each of the lane's experts, lane + 64 g, over rows
# 32 word ..; bit t of mask j says pair j of row 32 word + t goes to it.
@flyc.jit
def _row_masks(ids, gam, rows, lane, word, top_k, groups):
    masks = tuple(fx.Int32(0) for _ in range(groups * top_k))
    step = 64 // top_k  # rows whose pairs are a lane each
    for part in range_constexpr(32 // step):
        first = 32 * word + step * part
        # an unrouted pair matches no expert
        at = fx.max(fx.min(top_k * first + lane, top_k * rows - 1), 0)
        expert = ld_i32(ids, at)
        expert = routed(expert, ld_i32(gam, at)).select(expert, fx.Int32(-1))
        for t in range(first, fx.min(first + step, rows)):
            bit = fx.Int32(1) << (t - 32 * word)
            e = [read_lane(expert, top_k * (t - first) + j) for j in range(top_k)]
            masks = tuple(
                ((lane + 64 * (n // top_k)) == e[n % top_k]).select(m | bit, m)
                for n, m in enumerate(masks)
            )
    return masks


# Writes the expert's pairs of rows 32 word .. into its slots, lowest row first,
# after the done pairs already written; returns the new done.
@flyc.jit
def _write_slots(tab, masks, word, expert, first_slot, count, done):
    top_k = len(masks)
    left = _any(masks)
    while left != 0:
        bit = left & (fx.Int32(0) - left)
        left = left ^ bit
        row = 32 * word + _popcount(bit - 1)
        # The expert's position in the row: the first, should the row name it twice.
        j = fx.Int32(top_k - 1)
        for n in range_constexpr(top_k - 2, -1, -1):
            j = ((masks[n] & bit) != 0).select(fx.Int32(n), j)
        slot = TAB0 + TAB_SLOT * (first_slot + done // SLOT_COLS)
        col = done % SLOT_COLS
        bo.buffer_store(top_k * row + j, rsrc(tab), slot + TAB_PAIR + col)
        if col == 0:
            bo.buffer_store(expert, rsrc(tab), slot)
            bo.buffer_store(fx.min(count - done, SLOT_COLS), rsrc(tab), slot + 1)
        done = done + 1
    return done


@flyc.jit
def _build_table(ids, gam, tab, rows, lane, tasks, top_k, groups):
    words = [_row_masks(ids, gam, rows, lane, w, top_k, groups) for w in range(2)]
    first = fx.Int32(0)  # the slots of the experts of the groups before
    for g in range_constexpr(groups):
        lo, hi = (m[top_k * g : top_k * (g + 1)] for m in words)
        count = _popcount(_any(lo)) + _popcount(_any(hi))
        slots = (count + (SLOT_COLS - 1)) // SLOT_COLS
        upto, total = _wave_prefix(slots, lane)
        at, expert = first + upto - slots, lane + 64 * g
        done = _write_slots(tab, lo, 0, expert, at, count, fx.Int32(0))
        _write_slots(tab, hi, 1, expert, at, count, done)
        first = first + total
    if lane == 0:
        bo.buffer_store(first * tasks, rsrc(tab), 0)
        bo.buffer_store(first, rsrc(tab), 1)


@flyc.jit
def _run(ids, gam, x, tab, xp, rows, bid, tid, tasks, top_k, groups):
    if (bid == 0) & (uniform(tid // 64) == 0):
        _build_table(ids, gam, tab, rows, tid % 64, tasks, top_k, groups)
    for v in range(bid * THREADS + tid, rows * (HIDDEN // 8), BLOCKS * THREADS):
        w = ld_vec(x, 4 * v, 4)
        out = fx.Vector.from_elements(
            [
                perm(w[1], w[0], _LOW_HALVES),
                perm(w[3], w[2], _LOW_HALVES),
                perm(w[1], w[0], _HIGH_HALVES),
                perm(w[3], w[2], _HIGH_HALVES),
            ],
            fx.Int32,
        )
        bo.buffer_store(out, rsrc(xp), 4 * v)


# launch(ids, gam, x, tab, xp, rows, stream): ids int32 and gam f32 [S, top_k],
# x and xp BF16 [S, 6144], tab int32 of tab_words(top_k S).
def build_prep(inter: int, top_k: int, max_experts: int):
    tasks, groups = slot_tasks(inter), max_experts // 64

    @flyc.kernel(name="w4a16_experts_gfx942_prep", known_block_size=[THREADS, 1, 1])
    def kernel(ids: Int64, gam: Int64, x: Int64, tab: Int64, xp: Int64, rows: Int32):
        block, thread = fx.block_idx.x, fx.thread_idx.x
        _run(ids, gam, x, tab, xp, rows, block, thread, tasks, top_k, groups)

    @flyc.jit
    def launch(
        ids: Int64,
        gam: Int64,
        x: Int64,
        tab: Int64,
        xp: Int64,
        rows: Int32,
        stream: fx.Stream = _STREAM,
    ):
        kernel(ids, gam, x, tab, xp, rows).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch
