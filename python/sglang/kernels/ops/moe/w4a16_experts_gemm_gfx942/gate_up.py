"""The routed experts' gate/up product and SwiGLU of one rank on gfx942 for a large
batch, one launch.

``act[p] = swiglu(W13[expert of p] x[rows[p]])`` for the sorted pairs ``p`` of the
groups ``plan`` wrote: W13 ``[E, 1536, 6144]`` MXFP4 (``mxfp4_bf16``), gate rows then
up rows; x ``[S, 6144]`` BF16; rows ``[P]`` int32, the token row of every sorted pair;
act ``[P, 768]`` BF16.

A task is a group times PART_COLS of the expert's intermediate columns; ``_gemm`` has
its loop over K. Wave ``w`` has intermediate columns ``32 w ..`` of the part: 2 tiles
of 16 gate rows and the 2 tiles of up rows of the same columns, so it applies SwiGLU
itself.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Int32, Int64

from ..w4a16_experts_gfx942 import HIDDEN, INTER
from ..w4a16_experts_gfx942._isa import _STREAM, UP_ROWS, ld_i32, rsrc
from ..w4a16_experts_gfx942.gate_up import _bf16_pair, _swiglu
from . import BLOCKS, THREADS, TILE, W_TILES, WAVES
from ._gemm import Product, lds, make_run, pair

GATE_TILES = W_TILES // 2  # a wave's tiles of gate rows; as many of up rows
WAVE_COLS = GATE_TILES * TILE  # intermediate columns a wave
PART_COLS = WAVES * WAVE_COLS  # intermediate columns a task
PARTS = INTER // PART_COLS  # tasks a group
assert INTER % PART_COLS == 0


# The token row of a sorted pair, held inside x.
def _x_row(a, pos):
    return fx.max(fx.min(ld_i32(a["rows"], pos), a["n_rows"] - 1), 0)


# Gate rows in the first two tiles, the up rows of the same columns in the last two.
def _tile_rows(expert, part, wave, col):
    row0 = expert * UP_ROWS + part * PART_COLS + wave * WAVE_COLS + col
    gate = [row0 + TILE * j for j in range(GATE_TILES)]
    return gate + [row + INTER for row in gate]


def _make_store(x_tiles):
    # A lane holds rows 4 q .. of its column of every tile.
    @flyc.jit
    def _store(a, accs, col, q, wave, start, cnt, part):
        out = rsrc(a["out"])
        for t in range_constexpr(x_tiles):
            slot = TILE * t + col
            pos = pair(a, slot, start, cnt)
            for j in range_constexpr(GATE_TILES):
                g = accs[W_TILES * t + j]
                u = accs[W_TILES * t + GATE_TILES + j]
                y = [_swiglu(a, g[n], u[n]) for n in range(4)]
                at = pos * (INTER // 2) + (
                    part * (PART_COLS // 2) + wave * (WAVE_COLS // 2) + 8 * j + 2 * q
                )
                if slot < cnt:
                    bo.buffer_store(_bf16_pair(y[0], y[1]), out, at)
                    bo.buffer_store(_bf16_pair(y[2], y[3]), out, at + 1)

    return _store


_run = make_run(
    Product(
        k=HIDDEN,
        parts=PARTS,
        x_row=_x_row,
        tile_rows=_tile_rows,
        make_store=_make_store,
    )
)


# launch(w13, s13, x, rows, grp, sig, out, n_rows, n_pairs, stream) takes addresses;
# sig is the f32 sigmoid by BF16 bits, out BF16 [n_pairs, 768]; ``experts`` bounds w13.
def build_gate_up(*, alpha: float, limit: float, experts: int):
    w_dwords = experts * UP_ROWS * (HIDDEN // 8)
    s_dwords = experts * UP_ROWS * (HIDDEN // 128)
    assert w_dwords * 4 < 1 << 32

    @flyc.kernel(
        name="w4a16_experts_gemm_gfx942_gate_up", known_block_size=[THREADS, 1, 1]
    )
    def kernel(
        w13: Int64,
        s13: Int64,
        x: Int64,
        rows: Int64,
        grp: Int64,
        sig: Int64,
        out: Int64,
        n_rows: Int32,
        n_pairs: Int32,
    ):
        a = {"x": x, "rows": rows, "grp": grp, "sig": sig, "out": out}
        a["n_rows"], a["pairs"] = n_rows, n_pairs
        a["alpha"], a["limit"], a["experts"] = alpha, limit, experts
        a["w_dwords"], a["s_dwords"] = w_dwords, s_dwords
        a["r_w"] = bo.create_buffer_resource_from_addr(
            w13, num_records_bytes=4 * w_dwords
        )
        a["r_s"] = bo.create_buffer_resource_from_addr(
            s13, num_records_bytes=4 * s_dwords
        )
        a["lds"] = lds()
        _run(a, fx.block_idx.x, fx.thread_idx.x)

    @flyc.jit
    def launch(
        w13: Int64,
        s13: Int64,
        x: Int64,
        rows: Int64,
        grp: Int64,
        sig: Int64,
        out: Int64,
        n_rows: Int32,
        n_pairs: Int32,
        stream: fx.Stream = _STREAM,
    ):
        kernel(w13, s13, x, rows, grp, sig, out, n_rows, n_pairs).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch
