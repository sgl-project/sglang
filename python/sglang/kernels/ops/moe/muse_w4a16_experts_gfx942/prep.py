"""What the two products read, written on the device from the step's routing: the
slot table and the K-permuted activations. One launch.

The table has the slots of ``w4a16_experts_gfx942._isa``, but its word 0 is the slot
count alone, because gate/up and down cut a slot into different numbers of tasks. The
slots group the step's (token, expert) pairs by expert, in expert order, up to SLOT_COLS
a slot, an expert's pairs in token order. One wave builds the table, a lane an expert:
bit masks of the rows that route to it, kept in the LDS; a prefix sum over the lanes of
the slots each needs; then every lane writes its own slots, a set bit of its masks at a
time.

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

from ..w4a16_experts_gfx942._isa import (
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
    rsrc,
    uniform,
)
from ..w4a16_experts_gfx942.mxfp4_bf16 import perm
from . import HIDDEN, MAX_EXPERTS, MAX_ROWS, TOP_K

# Byte selectors over two words of two BF16 each: their low halves, their high halves.
_LOW_HALVES = 0x05040100
_HIGH_HALVES = 0x07060302
WALK = 64 // TOP_K  # rows whose pairs one load of the wave covers, a lane a pair
MASKS = 1 + TOP_K.bit_length() - 1  # a presence mask, then the position's bits
# A lane of the wave that builds the table stands for one expert.
assert MAX_ROWS % 32 == 0 and MAX_EXPERTS == 64 and 32 % WALK == 0 and TOP_K == 8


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


# Where a pair is in its row, for the lane's expert and rows 32 word ..: bit t of the
# first mask says row 32 word + t names the expert, and of mask 1 + k the bit k of the
# position there.
@flyc.jit
def _row_masks(ids, rows, start, experts, lane, word):
    masks = (fx.Int32(0),) * MASKS
    for part in range_constexpr(32 // WALK):
        first = 32 * word + WALK * part
        at = fx.max(fx.min(TOP_K * first + lane, TOP_K * rows - 1), 0)
        expert = ld_i32(ids, at) - start
        # another rank's expert matches no lane
        expert = ((expert >= 0) & (expert < experts)).select(expert, fx.Int32(-1))
        for t in range(first, fx.min(first + WALK, rows)):
            bit = fx.Int32(1) << (t - 32 * word)
            hit = [
                (lane == read_lane(expert, TOP_K * (t - first) + j)).select(
                    bit, fx.Int32(0)
                )
                for j in range(TOP_K)
            ]
            masks = (masks[0] | _any(hit),) + tuple(
                masks[1 + k] | _any([hit[j] for j in range(TOP_K) if j >> k & 1])
                for k in range(MASKS - 1)
            )
    return masks


# Writes the lane's expert's pairs of rows 32 word .. into its slots, lowest row
# first, after the done pairs already written; returns the new done.
@flyc.jit
def _write_slots(tab, masks, word, lane, first_slot, count, done):
    left = masks[0]
    while left != 0:
        bit = left & (fx.Int32(0) - left)
        left = left ^ bit
        row = 32 * word + _popcount(bit - 1)
        j = _any(
            [
                ((masks[1 + k] & bit) != 0).select(fx.Int32(1 << k), fx.Int32(0))
                for k in range(MASKS - 1)
            ]
        )
        slot = TAB0 + TAB_SLOT * (first_slot + done // SLOT_COLS)
        col = done % SLOT_COLS
        bo.buffer_store(TOP_K * row + j, rsrc(tab), slot + TAB_PAIR + col)
        if col == 0:
            bo.buffer_store(lane, rsrc(tab), slot)
            bo.buffer_store(fx.min(count - done, SLOT_COLS), rsrc(tab), slot + 1)
        done = done + 1
    return done


def _mask_lds():
    @fx.struct
    class Lds:
        masks: fx.Array[fx.Int32, 64 * MASKS * (MAX_ROWS // 32), 16]

    return fx.SharedAllocator().allocate(Lds).peek().masks.ptr


@flyc.jit
def _build_table(ids, tab, rows, start, experts, lds, lane):
    words = (rows + 31) // 32
    count = fx.Int32(0)
    for word in range(0, words):
        masks = _row_masks(ids, rows, start, experts, lane, word)
        for m in range_constexpr(MASKS):
            fx.ptr_store(masks[m], lds + (64 * (MASKS * word + m) + lane))
        count = count + _popcount(masks[0])
    slots = (count + (SLOT_COLS - 1)) // SLOT_COLS
    upto, total = _wave_prefix(slots, lane)
    done = fx.Int32(0)
    for word in range(0, words):
        masks = [
            fx.Int32(fx.ptr_load(lds + (64 * (MASKS * word + m) + lane)))
            for m in range(MASKS)
        ]
        done = _write_slots(tab, masks, word, lane, upto - slots, count, done)
    if lane == 0:
        bo.buffer_store(total, rsrc(tab), 0)


@flyc.jit
def _run(ids, x, tab, xp, rows, start, experts, lds, bid, tid):
    if (bid == 0) & (uniform(tid // 64) == 0):
        _build_table(ids, tab, rows, start, experts, lds, tid % 64)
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


# launch(ids, x, tab, xp, rows, start, experts, stream): ids int32 [S, 8] global,
# x and xp BF16 [S, 4096], tab int32 of tab_words(8 S), experts start .. local.
def build_prep():
    @flyc.kernel(
        name="muse_w4a16_experts_gfx942_prep", known_block_size=[THREADS, 1, 1]
    )
    def kernel(
        ids: Int64,
        x: Int64,
        tab: Int64,
        xp: Int64,
        rows: Int32,
        start: Int32,
        experts: Int32,
    ):
        lds = _mask_lds()
        _run(
            ids, x, tab, xp, rows, start, experts, lds, fx.block_idx.x, fx.thread_idx.x
        )

    @flyc.jit
    def launch(
        ids: Int64,
        x: Int64,
        tab: Int64,
        xp: Int64,
        rows: Int32,
        start: Int32,
        experts: Int32,
        stream: fx.Stream = _STREAM,
    ):
        kernel(ids, x, tab, xp, rows, start, experts).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch
