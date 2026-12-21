"""The fused q | k | v | output-gate projection of one Muse Spark rank.

The rank's BF16 weight is ``[2304, 8192]``: 144 blocks of 16 rows. A task takes one block and one half of K
(128 KiB): one CU cannot stream 256 KiB as fast as the memory can, so the q | k | v blocks spread over 160 CTAs.

* qkvg, 160 tasks: the q | k | v blocks (rows 0 .. 1279).
* gate, 128 tasks: the output-gate blocks (rows 1280 .. 2303).
* qnext, 160 tasks: the fused next-layer QKV projection (not enabled by the runner yet, see ``layer.layer_plan``):
  the next layer's qkvg tasks at the end of this launch. Their input is this launch's output rows, which the out
  tasks publish as plain words (``moe_tail``); their partial sums go to global memory, where the next launch's head
  and attention tasks read them with plain loads instead of polling ``qkvg``. That launch has no qkvg stage: its
  attention starts at once.

A task issues its weight loads first, then reads its K half of the attention input rows that the previous launch
wrote, and publishes its 16 FP32 partial sums per row. A consumer adds the two halves and rounds the sum to BF16
(:func:`rows`), as the regular path rounds its FP32 sums.
"""

from __future__ import annotations

import triton
import triton.experimental.gluon.language as gl  # layout specs only (glayout)
import triton.language as tl
import triton.language.extra.tlx as tlx

from .. import bf16, schedule
from .._tlx import barrier, glayout, lanes
from ..plan import Stage, placement
from .dims import GATE_ROW, HIDDEN, QKVG

KSPLIT = tl.constexpr(2)
QKV_BLOCKS = tl.constexpr(GATE_ROW // 16)  # 80
GATE_BLOCKS = tl.constexpr((QKVG - GATE_ROW) // 16)  # 64

# FP32 partial sums [K half][row]: of q | k | v, and of the gate.
REGIONS = (
    ("qkvg", int(KSPLIT) * int(GATE_ROW)),
    ("gate", int(KSPLIT) * (int(QKVG) - int(GATE_ROW))),
)

# A projection row in global memory (qnext's output, the next launch's input).
PROJ_WORDS = tl.constexpr(int(KSPLIT) * int(GATE_ROW))


def stages(bases: dict[str, int], own: bool) -> tuple[Stage, ...]:
    """QKVG (when the launch computes its own projection: ``own``) and gate, placed by ``bases``: a task a 16-row
    block and K half."""
    qkv, gate = placement(bases, ("qkvg", "gate"))
    return ((Stage("qkvg", int(KSPLIT * QKV_BLOCKS), qkv, writes=("qkvg", )), ) if own else
            ()) + (Stage("gate", int(KSPLIT * GATE_BLOCKS), gate, writes=("gate", )), )


def next_stages(bases: dict[str, int]) -> tuple[Stage, ...]:
    """The next layer's qkvg tasks (qnext), placed by ``bases``."""
    (qnext, ) = placement(bases, ("qnext", ))
    return (Stage("qnext", int(KSPLIT * QKV_BLOCKS), qnext, reads=("anx", "anxf")), )


@triton.jit
def _block_stage(mb, task, w, a, a_stride, FIRST: tl.constexpr, N: tl.constexpr, region: tl.constexpr):
    """Task ``task`` of a stage of ``N`` rows from block ``FIRST``: block ``FIRST + task // 2``, K half
    ``task % 2``."""
    R: tl.constexpr = schedule.rows(mb.plan)
    blk = task // KSPLIT
    half = task % KSPLIT
    KITS: tl.constexpr = HIDDEN // 32 // KSPLIT
    tiles = bf16.load_weight_tiles(
        w,
        nb0=FIRST + blk,
        K=HIDDEN,
        kit0=half * KITS,
        KITS=KITS,
        SPLIT=8,
        NW=1,
        GROUP=1,
        GROUP_STRIDE=0,
    )
    x_smem = bf16.load_global_rows(a, a_stride, half * (HIDDEN // KSPLIT), HIDDEN // KSPLIT, R)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)  # FP32 [RP, 16]
    return out, half * N + blk * 16


@triton.constexpr_function
def _rows_put_layout(nw, RP):
    """``BlockedLayout([1, 1], [4, 16], [nw, 1], [1, 0])`` of ``[RP, 16]``: each value in few lanes (the GEMV result layout repeats each value across many lanes, and every copy would be a store)."""
    return glayout(gl.BlockedLayout([1, 1], [4, 16], [nw, 1], [1, 0]), [RP, 16])


@triton.jit
def _put_rows(mb, region: tl.constexpr, out, at):
    """Put the 16 partial sums of every row of ``out`` (FP32 ``[RP, 16]``) at ``at`` of each row's copy of
    ``region``, in one put."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = out.shape[0]
    cl: tl.constexpr = _rows_put_layout(tlx.num_warps(), RP)
    # + 0.0 maps -0.0 to +0.0, as a sum that starts from zero does.
    v = tlx.require_layout(out + 0.0, cl)
    r = tl.arange(0, RP)[:, None]
    i = tl.arange(0, 16)[None, :]
    # The padding rows repeat the last row; the mask skips their stores. (i >= 0) is always true: it broadcasts the
    # row mask to the tile's shape.
    mb.put_pinned(region, tlx.require_layout(mb.row_offset(r) + at + i, cl), v.to(tl.int32, bitcast=True), cl,
                  mask=tlx.require_layout((r < R) & (i >= 0), cl))


@triton.jit
def qkvg_stage(mb, task, w, a, a_stride):
    """QKVG task ``task``: half ``task % 2`` of K of q | k | v rows ``16 (task // 2) ..`` of every token row.

    Args:
        w: The rank's fused weight, BF16 ``[2304, 8192]`` (``weights.bf16_tiles``).
        a: The attention input, BF16 ``[rows, 8192]`` with row stride ``a_stride`` (the previous launch's output).
    """
    out, at = _block_stage(mb, task, w, a, a_stride, 0, GATE_ROW, "qkvg")
    _put_rows(mb, "qkvg", out, at)


@triton.jit
def gate_stage(mb, task, w, a, a_stride):
    """Gate task ``task``: half ``task % 2`` of K of gate rows ``16 (task // 2) ..`` (rows ``1280 + 16 (task // 2)
    ..`` of ``w``), as :func:`qkvg_stage`."""
    out, at = _block_stage(mb, task, w, a, a_stride, QKV_BLOCKS, QKVG - GATE_ROW, "gate")
    _put_rows(mb, "gate", out, at)


@triton.jit
def qnext_stage(mb, task, w, proj, OUT_PER_ROW: tl.constexpr):
    """Qnext task ``task``: :func:`qkvg_stage` of the next layer, from this launch's output rows.

    It issues its weight loads, polls the flags of the out tasks of its K half in every row, reads their words
    (``anx``), and stores its 16 FP32 partial sums per row at ``proj`` + row * ``PROJ_WORDS``, as the qkvg region
    holds them.

    Args:
        w: The next layer's fused weight, BF16 ``[2304, 8192]``.
        proj: int32 ``[rows, PROJ_WORDS]``: the next launch's projection.
        OUT_PER_ROW: Out tasks a row; each publishes ``8192 / OUT_PER_ROW`` values of its row and raises flag
            ``task`` of ``anxf``.
    """
    R: tl.constexpr = schedule.rows(mb.plan)
    blk = task // KSPLIT
    half = task % KSPLIT
    KITS: tl.constexpr = HIDDEN // 32 // KSPLIT
    tiles = bf16.load_weight_tiles(
        w,
        nb0=blk,
        K=HIDDEN,
        kit0=half * KITS,
        KITS=KITS,
        SPLIT=8,
        NW=1,
        GROUP=1,
        GROUP_STRIDE=0,
    )
    # The out tasks of this K half, in every row: one flag each, a flag a thread.
    F: tl.constexpr = OUT_PER_ROW // KSPLIT
    n = lanes()
    flag = mb.row_offset(tl.minimum(n // F, R - 1)) + half * F + n % F
    mb.poll_many(("anxf", ), (flag, ))
    barrier()
    x_smem = bf16.load_local_word_rows(mb, "anx", half * (HIDDEN // KSPLIT), HIDDEN // KSPLIT, R)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)  # FP32 [RP, 16]
    r = tl.arange(0, out.shape[0])[:, None]
    i = tl.arange(0, 16)[None, :]
    at = r * PROJ_WORDS + half * GATE_ROW + blk * 16 + i
    tl.store(proj + at, out.to(tl.int32, bitcast=True), mask=(r < R) & (i >= 0))


@triton.jit
def rows(got, AXIS: tl.constexpr):
    """The BF16-rounded projection values (FP32) from the polled partial sums ``got``, whose ``AXIS`` holds (half 0,
    half 1)."""
    halves = got.to(tl.float32, bitcast=True)
    return tl.sum(halves, axis=AXIS).to(tl.bfloat16).to(tl.float32)
