"""What the two products read, written on the device from the step's routing: the
slot table and the K-permuted activations. One launch.

The table (``_isa``) groups the step's (token, expert) pairs by expert, in expert
order, up to SLOT_COLS a slot, an expert's pairs in the order they come. One wave
builds it, a lane for two experts (its index and its index + 64):

1. Which rows route to the lane's experts, as bit masks over the rows, one mask a
   position in the row. The rows are walked once (not the pairs), each of a row's
   four experts broadcast to the lanes.
2. A prefix sum over the lanes of the slots each expert needs: where its slots start.
3. Every lane writes its experts' slots itself, a set bit of its masks at a time.

``xp`` is x with every 8 K in the order 0, 2, 4, 6, 1, 3, 5, 7: a byte permute, a
thread taking 8 K at a time.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Int32, Int64

from . import HIDDEN, MAX_EXPERTS, MAX_ROWS, TOP_K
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
# A lane's row masks are two 32-bit words, and it stands for two experts.
assert MAX_ROWS == 64 and MAX_EXPERTS == 128 and TOP_K == 4


def _any(masks):
    return masks[0] | masks[1] | masks[2] | masks[3]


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


# (masks of expert lane, of expert lane + 64) over rows 32 word ..;
# bit t of mask j says pair j of row 32 word + t goes to it.
@flyc.jit
def _row_masks(ids, gam, rows, lane, word):
    zero = fx.Int32(0)
    lo = (zero, zero, zero, zero)
    hi = (zero, zero, zero, zero)
    for half in range_constexpr(2):
        first = 32 * word + 16 * half
        # 16 rows of pairs, a lane each; an unrouted pair matches no expert
        at = fx.max(fx.min(TOP_K * first + lane, TOP_K * rows - 1), 0)
        expert = ld_i32(ids, at)
        expert = routed(expert, ld_i32(gam, at)).select(expert, fx.Int32(-1))
        for t in range(first, fx.min(first + 16, rows)):
            bit = fx.Int32(1) << (t - 32 * word)
            e = [read_lane(expert, TOP_K * (t - first) + j) for j in range(TOP_K)]
            lo = tuple((lane == e[j]).select(lo[j] | bit, lo[j]) for j in range(TOP_K))
            hi = tuple(
                ((lane + 64) == e[j]).select(hi[j] | bit, hi[j]) for j in range(TOP_K)
            )
    return lo, hi


# Writes the expert's pairs of rows 32 word .. into its slots, lowest row first,
# after the done pairs already written; returns the new done.
@flyc.jit
def _write_slots(tab, masks, word, expert, first_slot, count, done):
    left = _any(masks)
    while left != 0:
        bit = left & (fx.Int32(0) - left)
        left = left ^ bit
        row = 32 * word + _popcount(bit - 1)
        # The expert's position in the row: the first, should the row name it twice.
        j = ((masks[2] & bit) != 0).select(fx.Int32(2), fx.Int32(3))
        j = ((masks[1] & bit) != 0).select(fx.Int32(1), j)
        j = ((masks[0] & bit) != 0).select(fx.Int32(0), j)
        slot = TAB0 + TAB_SLOT * (first_slot + done // SLOT_COLS)
        col = done % SLOT_COLS
        bo.buffer_store(TOP_K * row + j, rsrc(tab), slot + TAB_PAIR + col)
        if col == 0:
            bo.buffer_store(expert, rsrc(tab), slot)
            bo.buffer_store(fx.min(count - done, SLOT_COLS), rsrc(tab), slot + 1)
        done = done + 1
    return done


@flyc.jit
def _build_table(ids, gam, tab, rows, lane, tasks):
    lo0, hi0 = _row_masks(ids, gam, rows, lane, 0)
    lo1, hi1 = _row_masks(ids, gam, rows, lane, 1)
    count_lo = _popcount(_any(lo0)) + _popcount(_any(lo1))
    count_hi = _popcount(_any(hi0)) + _popcount(_any(hi1))
    slots_lo = (count_lo + (SLOT_COLS - 1)) // SLOT_COLS
    slots_hi = (count_hi + (SLOT_COLS - 1)) // SLOT_COLS
    upto_lo, total_lo = _wave_prefix(slots_lo, lane)
    upto_hi, total_hi = _wave_prefix(slots_hi, lane)
    done = _write_slots(tab, lo0, 0, lane, upto_lo - slots_lo, count_lo, fx.Int32(0))
    _write_slots(tab, lo1, 1, lane, upto_lo - slots_lo, count_lo, done)
    first_hi = total_lo + upto_hi - slots_hi
    done = _write_slots(tab, hi0, 0, lane + 64, first_hi, count_hi, fx.Int32(0))
    _write_slots(tab, hi1, 1, lane + 64, first_hi, count_hi, done)
    if lane == 0:
        slots = total_lo + total_hi
        bo.buffer_store(slots * tasks, rsrc(tab), 0)
        bo.buffer_store(slots, rsrc(tab), 1)


@flyc.jit
def _run(ids, gam, x, tab, xp, rows, bid, tid, tasks):
    if (bid == 0) & (uniform(tid // 64) == 0):
        _build_table(ids, gam, tab, rows, tid % 64, tasks)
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


# launch(ids, gam, x, tab, xp, rows, stream): ids int32 and gam f32 [S, 4],
# x and xp BF16 [S, 6144], tab int32 of tab_words(4 S).
def build_prep(inter: int):
    tasks = slot_tasks(inter)

    @flyc.kernel(name="w4a16_experts_gfx942_prep", known_block_size=[THREADS, 1, 1])
    def kernel(ids: Int64, gam: Int64, x: Int64, tab: Int64, xp: Int64, rows: Int32):
        _run(ids, gam, x, tab, xp, rows, fx.block_idx.x, fx.thread_idx.x, tasks)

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
