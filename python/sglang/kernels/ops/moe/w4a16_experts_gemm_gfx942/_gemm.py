"""The loop over K that the gate/up and the down launch share.

A launch works through tasks. A task is a group ``plan`` wrote (up to ROWS sorted pairs
of one expert) times a part of the expert's weight rows: task ``t`` is group
``t // parts``, part ``t % parts``. A workgroup takes a task whole, and the workgroups
that work take the same number each.

* A step is 128 K: 4 blocks of 32 K (one scale code a weight row), 2 MFMAs a block.
* An output is one f32 accumulator over the K ascending, 8 consecutive K a pass:
  triton_kernels' order. A 16x16x16 BF16 MFMA adds its 16 products in two passes,
  those of lane groups 0 and 1, then those of groups 2 and 3, so an MFMA takes 16
  consecutive K and lane group g holds K ``4 g .. 4 g + 3`` of them.
* X goes through the LDS, a step of the group's rows at a time. A row's 128 K lie as
  the lane groups read them: group g's 16 bytes of block b are its 4 K of the block's
  first MFMA, then of its second, each as ``mxfp4_bf16``'s decode leaves two bytes
  (K 0, 2, 1, 3 of the four). The LDS holds two steps: during a step every thread loads
  its pieces of the next one and writes them to the other half; a barrier ends the step.
* A wave has W_TILES tiles of 16 weight rows. A lane is ``(row % 16, g)`` and reads the
  16 bytes of block g of its row of each tile a step. Lane group j multiplies bytes
  ``2 j`` and ``2 j + 1`` of an MFMA's 8, so a lane hands each lane of its row a dword,
  that lane's two bytes of each of its block's two MFMAs (three ``ds_bpermute`` a tile
  a step), and decodes its dword of a block under the block's scale code.
* The wave keeps a sum for every (X tile, weight tile) in registers through the whole
  K: a block's weights are decoded once and multiplied with every X tile.
* A group of fewer rows runs with the narrowest of WIDTHS that holds it.
"""

from typing import Any

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from ..w4a16_experts_gfx942._isa import ld_vec, sload, uniform
from ..w4a16_experts_gfx942.mxfp4_bf16 import (
    _EVEN_BYTES,
    _ODD_BYTES,
    mfma16,
    perm,
    tables,
)
from . import BLOCKS, GROUP_WORDS, ROWS, TAB0, THREADS, TILE, W_TILES, WIDTHS

SLAB_DWORDS = 128 // 2  # a row's 128 K in the LDS, bytes / 4
# The LDS: two steps of the widest task's rows.
LDS_DWORDS = 2 * TILE * WIDTHS[0] * SLAB_DWORDS
assert LDS_DWORDS * 4 <= 64 << 10  # gfx942's LDS a workgroup
# The block of a step that asks for the next step's weights. Measured on MI300X:
# earlier, they hold 16 registers a step longer and gate/up loses its 2 waves a SIMD.
W_AHEAD = 3
# Byte selectors over two words: bytes 0 and 1 of each, bytes 2 and 3 of each.
_LOW_HALVES = 0x05040100
_HIGH_HALVES = 0x07060302
_SIGNS = 0x80808080 - (1 << 32)  # the sign bit of every byte's high nibble


class Product(msgspec.Struct, frozen=True):
    """What tells the gate/up launch from the down launch."""

    k: int  # the K of the product: the columns of x and of a weight row
    parts: int  # tasks a group
    # (a, pair) -> the row of x of a sorted pair
    x_row: Any
    # (expert, part, wave, col) -> the lane's weight row of each of the wave's tiles
    tile_rows: Any
    # x_tiles -> jit (a, accs, col, q, wave, start, cnt, part): a task's sums to memory
    make_store: Any


def lds():
    @fx.struct
    class Lds:
        x: fx.Array[fx.Float32, LDS_DWORDS, 16]

    return fx.SharedAllocator().allocate(Lds).peek().x.ptr


def _ld_ranged(res, dword):
    return fx.Vector(bo.buffer_load(res, dword, vec_width=4, dtype=T.i32))


# Lane ``at / 4``'s value of v.
def _gather(v, at):
    return fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(at), fx.Int32(v)))


# The sorted pair of row ``slot`` of a group, held inside the table;
# a row past the group's repeats its last.
def pair(a, slot, start, cnt):
    return fx.min(start + fx.min(slot, cnt - 1), a["pairs"] - 1)


# The lane's packed dword of each of a step's 4 blocks: its two bytes of the block's
# first MFMA in bytes 0 and 1, of its second in bytes 2 and 3. ``w``: block q's 16
# bytes, 2 dwords an MFMA; lane group j's bytes are ``2 (j % 2)`` and the next of dword
# ``j / 2``. A lane packs its row's, and takes block ``q ^ n``'s from ``lane ^ 16 n``.
def _handed(w, hand):
    odd, upper, same, flip, others = hand
    v = [fx.Int32(w[n]) for n in range(4)]
    own_a, own_b = upper.select(v[1], v[0]), upper.select(v[3], v[2])
    oth_a, oth_b = upper.select(v[0], v[1]), upper.select(v[2], v[3])
    got = [
        perm(own_b, own_a, same),
        _gather(perm(own_b, own_a, flip), others[0]),
        _gather(perm(oth_b, oth_a, same), others[1]),
        _gather(perm(oth_b, oth_a, flip), others[2]),
    ]
    # in block order: got[q ^ b]
    lo, lo_x = odd.select(got[1], got[0]), odd.select(got[0], got[1])
    hi, hi_x = odd.select(got[3], got[2]), odd.select(got[2], got[3])
    return [
        upper.select(hi, lo),
        upper.select(hi_x, lo_x),
        upper.select(lo, hi),
        upper.select(lo_x, hi_x),
    ]


# A packed dword as the lane's operands of its block's two MFMAs, 4 BF16 each: the
# two bytes' K 0, 2, 1, 3 (the low nibbles, then the high ones).
def _operands(word, tab):
    lo0, lo1, hi0, hi1 = tab
    word = fx.Int32(word)
    halves = []
    for codes, sign in (
        (word & 0x07070707, (word & 0x08080808) << 4),
        ((word >> 4) & 0x07070707, word & _SIGNS),
    ):
        lo = perm(lo1, lo0, codes)
        hi = perm(hi1, hi0, codes) | sign
        halves.append((perm(hi, lo, _EVEN_BYTES), perm(hi, lo, _ODD_BYTES)))
    return [
        fx.Vector.from_elements([halves[0][n], halves[1][n]], fx.Int32)
        for n in range(2)
    ]


# One width of a task: ``x_tiles`` tiles of 16 rows of X.
def _make_task(product: Product, x_tiles: int):
    steps = product.k // 128  # 128-K steps a row
    # A load of a row's scale codes covers 4 steps; the last ones of a row may be fewer.
    full_quads, rest = divmod(steps, 4)
    row_dwords = product.k // 8  # a weight row's bytes / 4
    scale_dwords = product.k // 128  # a weight row's scale bytes / 4: a dword a step
    x_row_dwords = product.k // 2  # a row of x, bytes / 4
    cap = TILE * x_tiles  # the rows of a task
    buf_dwords = cap * SLAB_DWORDS  # a step of the task's rows in the LDS
    units = cap * 16  # a step of the task's rows, in 16-byte pieces
    fills = -(-units // THREADS)  # pieces a thread a step
    store = product.make_store(x_tiles)
    assert steps >= 4

    # The row of the task that the thread's piece p of a step is of.
    def _slot(tid, p):
        return ((tid + THREADS * p) % units) // 16

    # The thread's piece of step ``step`` of x: 8 K of a row.
    def _fill_load(a, x_row, c16, step):
        return ld_vec(a["x"], x_row * x_row_dwords + 64 * step + 4 * c16, 4)

    # A piece (K ``8 c16 ..`` of the step, half an MFMA's 16 K) into LDS half ``half``:
    # 4 K to lane group ``2 h``, the next 4 to ``2 h + 1``, in block ``c16 / 4``.
    def _fill_store(a, w, tid, c16, p, half):
        block, in_block = c16 // 4, c16 % 4
        h, second = in_block % 2, in_block // 2
        row = half * buf_dwords + _slot(tid, p) * SLAB_DWORDS
        at = row + 32 * h + 4 * block + 2 * second
        for n in range(2):
            v = fx.Vector.from_elements(
                [
                    perm(w[2 * n + 1], w[2 * n], _LOW_HALVES),
                    perm(w[2 * n + 1], w[2 * n], _HIGH_HALVES),
                ],
                fx.Int32,
            )
            fx.ptr_store(v.bitcast(fx.Float32), a["lds"] + (at + 16 * n))

    # The lane's 16 bytes of X tile t for block b: its 4 K of the block's first MFMA,
    # then of its second.
    def _x(a, xbase, half, t, b):
        at = xbase + (half * buf_dwords + TILE * t * SLAB_DWORDS + 4 * b)
        v = fx.ptr_load(a["lds"] + at, result_type=fx.Vector.make_type(4, fx.Float32))
        return fx.Vector(v).bitcast(fx.Int32)

    # The lane's weights of its row of every tile for step ``step``; past the last step,
    # the read is past the buffer: zeros, no memory. Not nontemporal: groups share them.
    def _w_loads(a, tile_rows, q, step):
        on = step < steps
        past = fx.Int32(a["w_dwords"])
        return [
            _ld_ranged(a["r_w"], on.select(row * row_dwords + 16 * step + 4 * q, past))
            for row in tile_rows
        ]

    # The lane's rows' scale codes for steps 4 quad ..: 4 dwords a tile (a step a dword,
    # a block a byte); a short last quad reads the row's last 16 bytes, its codes last.
    def _codes(a, tile_rows, quad):
        on = 4 * quad < steps
        at = fx.min(4 * quad, steps - 4)
        short = 4 * quad > steps - 4
        past = fx.Int32(a["s_dwords"])
        out = []
        for row in tile_rows:
            c = _ld_ranged(a["r_s"], on.select(row * scale_dwords + at, past))
            if rest:
                c = fx.Vector.from_elements(
                    [short.select(c[4 - rest + n], c[n]) for n in range(rest)]
                    + [c[n] for n in range(rest, 4)],
                    fx.Int32,
                )
            out.append(c)
        return out

    # Step ``4 quad + i``: (sums, this step's weights as loaded, the quad's codes) ->
    # (sums, the next step's weights, codes). ``last``: the last step fetches nothing.
    def _step(a, env, state, quad, i, last=False):
        tid, c16, q, x_rows, tile_rows, xbase, hand = env
        accs, wn, codes = state
        step = 4 * quad + i
        half = i % 2
        ahead = fx.min(step + 1, steps - 1)
        words = [_handed(wn[j], hand) for j in range(W_TILES)]
        scales = [fx.Int32(codes[j][i]) for j in range(W_TILES)]
        new = list(accs)
        xv = _x(a, xbase, half, 0, 0)
        for b in range(4):
            # The next step's X, a piece a block, and its weights: asked for here,
            # used after this block's MFMAs or in the next step.
            mine = [] if last else [p for p in range(fills) if p % 4 == b]
            got = [_fill_load(a, x_rows[p], c16, ahead) for p in mine]
            if b == W_AHEAD and not last:
                wn = tuple(_w_loads(a, tile_rows, q, step + 1))
            ops = [
                _operands(words[j][b], tables((scales[j] >> (8 * b)) & 0xFF))
                for j in range(W_TILES)
            ]
            # Left alone, LLVM's scheduler hoists the later blocks' decodes and LDS
            # reads above these MFMAs, out of registers; the barriers pin a tile's.
            rocdl.sched_barrier(0)
            for t in range(x_tiles):
                x0 = fx.Vector.from_elements([xv[0], xv[1]], fx.Int32)
                x1 = fx.Vector.from_elements([xv[2], xv[3]], fx.Int32)
                # the next tile's X, or the next block's first, a tile ahead
                if t + 1 < x_tiles:
                    xv = _x(a, xbase, half, t + 1, b)
                elif b + 1 < 4:
                    xv = _x(a, xbase, half, 0, b + 1)
                # an accumulator's two MFMAs of the block in K order
                for j in range(W_TILES):
                    n = W_TILES * t + j
                    new[n] = mfma16(ops[j][0], x0, new[n])
                for j in range(W_TILES):
                    n = W_TILES * t + j
                    new[n] = mfma16(ops[j][1], x1, new[n])
                rocdl.sched_barrier(0)
            for n, p in enumerate(mine):
                _fill_store(a, got[n], tid, c16, p, 1 - half)
        if i == 3:
            codes = tuple(_codes(a, tile_rows, quad + 1))
        # Every wave is past this step's half of the LDS and has written the next.
        gpu.barrier()
        return tuple(new), wn, codes

    @flyc.jit
    def _task(a, task, tid, lane, wave):
        col, q = lane % 16, lane // 16
        c16 = tid % 16
        group = TAB0 + GROUP_WORDS * (task // product.parts)
        part = task % product.parts
        # A table entry is held inside its range before it becomes an address.
        e = fx.max(fx.min(sload(a["grp"], group), a["experts"] - 1), 0)
        start = fx.max(fx.min(sload(a["grp"], group + 1), a["pairs"] - 1), 0)
        cnt = fx.max(fx.min(sload(a["grp"], group + 2), cap), 1)
        x_rows = [
            product.x_row(a, pair(a, _slot(tid, p), start, cnt)) for p in range(fills)
        ]
        tile_rows = product.tile_rows(e, part, wave, col)
        xbase = col * SLAB_DWORDS + 16 * q
        # ``_handed``'s keys: the group's parity and pair, a dword pair's bytes of that
        # parity and of the other, and the row's three other lanes.
        odd, upper = (q & 1) != 0, q >= 2
        hand = (
            odd,
            upper,
            odd.select(fx.Int32(_HIGH_HALVES), fx.Int32(_LOW_HALVES)),
            odd.select(fx.Int32(_LOW_HALVES), fx.Int32(_HIGH_HALVES)),
            [4 * (lane ^ 16), 4 * (lane ^ 32), 4 * (lane ^ 48)],
        )
        env = (tid, c16, q, x_rows, tile_rows, xbase, hand)

        for p in range_constexpr(fills):
            first = _fill_load(a, x_rows[p], c16, fx.Int32(0))
            _fill_store(a, first, tid, c16, p, 0)
        wn = tuple(_w_loads(a, tile_rows, q, fx.Int32(0)))
        codes = tuple(_codes(a, tile_rows, fx.Int32(0)))
        accs = tuple(
            fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(x_tiles * W_TILES)
        )
        gpu.barrier()
        for quad in range(full_quads):
            for i in range_constexpr(4):
                state = _step(a, env, (accs, wn, codes), quad, i)
                accs = state[0]
                wn = state[1]
                codes = state[2]
        for i in range_constexpr(rest):
            state = _step(
                a, env, (accs, wn, codes), fx.Int32(full_quads), i, i == rest - 1
            )
            accs = state[0]
            wn = state[1]
            codes = state[2]
        store(a, accs, col, q, wave, start, cnt, part)

    return _task


# run(a, bid, tid): the workgroup's share of the launch's tasks.
def make_run(product: Product):
    tasks = [_make_task(product, width) for width in WIDTHS]
    # A group of cnt rows runs with the narrowest width that holds them.
    upper = [TILE * width for width in WIDTHS]
    lower = upper[1:] + [0]

    @flyc.jit
    def _run(a, bid, tid):
        lane = tid % 64
        wave = uniform(tid // 64)
        # No more groups than the table plan_words gives has room for.
        cap = a["pairs"] // ROWS + a["experts"]
        total = product.parts * fx.max(fx.min(sload(a["grp"], 0), cap), 0)
        # Every working workgroup takes the same number of tasks (of 756: 252 take 3,
        # 52 none). Idle ones are not lost: at the card's power cap the rest run faster.
        rounds = fx.max((total + (BLOCKS - 1)) // BLOCKS, 1)
        share = (total + rounds - 1) // rounds
        first = (bid < share).select(bid, total)
        for task in range(first, total, share):
            cnt = sload(a["grp"], TAB0 + GROUP_WORDS * (task // product.parts) + 2)
            for v in range_constexpr(len(WIDTHS)):
                if const_expr(v == 0):
                    if cnt > lower[v]:
                        tasks[v](a, task, tid, lane, wave)
                if const_expr(v > 0):
                    if (cnt > lower[v]) & (cnt <= upper[v]):
                        tasks[v](a, task, tid, lane, wave)

    return _run
