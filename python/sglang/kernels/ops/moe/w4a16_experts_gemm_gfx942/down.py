"""The routed experts' down product of one rank on gfx942 for a large batch, one
launch.

``out[slots[p]] = gam[p] * W2[expert of p] act[p]`` for the sorted pairs ``p`` of the
groups ``plan`` wrote: W2 ``[E, 6144, 768]`` MXFP4 (``mxfp4_bf16``); act ``[P, 768]``
BF16, the gate/up launch's output; slots ``[P]`` int32, the row of out of every sorted
pair (its flat slot, token * top-k + j); gam ``[P]`` f32, its routing weight; out
``[P, 6144]`` f32.

A task is a group times PART_COLS of the expert's output columns; ``_gemm`` has its
loop over K. Wave ``w`` has output columns ``64 w ..`` of the part, 4 tiles of 16
weight rows, and stores every sum times the pair's weight.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Int32, Int64

from ..w4a16_experts_gfx942 import HIDDEN, INTER
from ..w4a16_experts_gfx942._isa import _STREAM, ld_i32
from . import BLOCKS, THREADS, TILE, W_TILES, WAVES
from ._gemm import Product, lds, make_run, pair

WAVE_COLS = W_TILES * TILE  # output columns a wave
PART_COLS = WAVES * WAVE_COLS  # output columns a task
PARTS = HIDDEN // PART_COLS  # tasks a group
assert HIDDEN % PART_COLS == 0


# A sorted pair's row of act is the pair itself.
def _x_row(a, pos):
    return pos


def _tile_rows(expert, part, wave, col):
    row0 = expert * HIDDEN + part * PART_COLS + wave * WAVE_COLS + col
    return [row0 + TILE * j for j in range(W_TILES)]


# ``value`` (a vector of dwords) at a lane's own 64-bit byte address. A buffer store
# takes a 32-bit byte offset, and out is past 4 GiB from 43691 rows of 4 pairs on.
def _store_at(addr, value):
    v = fx.Vector(value)
    width = 4 * (v.numel * v.dtype.width // 32)
    ptr = fx.inttoptr(
        fx.PointerType.get(v.dtype.ir_type, fx.AddressSpace.Global, width),
        fx.Int64(addr),
    )
    fx.generic_store(ptr, v)


def _make_store(x_tiles):
    # A lane holds output columns 4 q .. of its pair of every tile.
    @flyc.jit
    def _store(a, accs, col, q, wave, start, cnt, part):
        for t in range_constexpr(x_tiles):
            slot = TILE * t + col
            pos = pair(a, slot, start, cnt)
            gam = ld_i32(a["gam"], pos).bitcast(fx.Float32)
            # The pair's row of out, held inside it: nothing else bounds the store.
            row = fx.max(fx.min(ld_i32(a["slots"], pos), a["pairs"] - 1), 0)
            first = part * PART_COLS + wave * WAVE_COLS + 4 * q
            home = (
                fx.Int64(a["out"])
                + fx.Int64(row) * fx.Int64(4 * HIDDEN)
                + fx.Int64(4 * first)
            )
            for j in range_constexpr(W_TILES):
                acc = accs[W_TILES * t + j]
                y = fx.Vector.from_elements(
                    [acc[n] * gam for n in range(4)], fx.Float32
                )
                if slot < cnt:
                    _store_at(home + fx.Int64(4 * TILE * j), y.bitcast(fx.Int32))

    return _store


_run = make_run(
    Product(
        k=INTER,
        parts=PARTS,
        x_row=_x_row,
        tile_rows=_tile_rows,
        make_store=_make_store,
    )
)


# launch(w2, s2, act, slots, grp, gam, out, n_pairs, stream) takes addresses; out is
# f32 [n_pairs, 6144]. ``experts``: the experts of w2, which bounds its reads.
def build_down(*, experts: int):
    w_dwords = experts * HIDDEN * (INTER // 8)
    s_dwords = experts * HIDDEN * (INTER // 128)
    assert w_dwords * 4 < 1 << 32

    @flyc.kernel(
        name="w4a16_experts_gemm_gfx942_down", known_block_size=[THREADS, 1, 1]
    )
    def kernel(
        w2: Int64,
        s2: Int64,
        act: Int64,
        slots: Int64,
        grp: Int64,
        gam: Int64,
        out: Int64,
        n_pairs: Int32,
    ):
        a = {"x": act, "slots": slots, "grp": grp, "gam": gam, "out": out}
        a["pairs"], a["experts"] = n_pairs, experts
        a["w_dwords"], a["s_dwords"] = w_dwords, s_dwords
        a["r_w"] = bo.create_buffer_resource_from_addr(
            w2, num_records_bytes=4 * w_dwords
        )
        a["r_s"] = bo.create_buffer_resource_from_addr(
            s2, num_records_bytes=4 * s_dwords
        )
        a["lds"] = lds()
        _run(a, fx.block_idx.x, fx.thread_idx.x)

    @flyc.jit
    def launch(
        w2: Int64,
        s2: Int64,
        act: Int64,
        slots: Int64,
        grp: Int64,
        gam: Int64,
        out: Int64,
        n_pairs: Int32,
        stream: fx.Stream = _STREAM,
    ):
        kernel(w2, s2, act, slots, grp, gam, out, n_pairs).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch
