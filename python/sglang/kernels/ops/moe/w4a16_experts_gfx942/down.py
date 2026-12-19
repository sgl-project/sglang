"""The routed experts' down product of one rank on gfx942, one launch.

``y[pair] = gamma[pair] W2[expert of pair] act[pair]``: W2 ``[E, 6144, 768]`` MXFP4
(``mxfp4_bf16``), act ``[4 S, 768]`` BF16 (the SwiGLU output), gamma the routing
weights, y ``[4 S, 6144]`` f32 (what the stock down kernel leaves for the top-k sum).
The slot table keeps one pair an expert a row, so that pair's gamma is the sum over
the row's pairs that name the expert: a row that names it twice counts both weights.

A row of W2 is 384 bytes, so 16 rows are 6 KiB of consecutive memory: a wave takes
them as the 16 rows of an MFMA, its lanes ``(row % 16, K / 32 % 4)``, in six 128-K
steps, against the slot's up to 16 columns. A lane's 192 K of its column's
activations stay in registers for the task (96 dwords), so the steps' only memory
traffic is the weights. A task is ``TASK_GROUPS`` such 16-row groups; wave ``w`` of
workgroup ``b`` takes tasks ``w BLOCKS + b``, ``+ BLOCKS WAVES``, ...

``actp`` is act with every 8 K in the order 0, 2, 4, 6, 1, 3, 5, 7.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Int64

from . import HIDDEN, INTER, TOP_K
from ._isa import (
    _STREAM,
    BLOCKS,
    CM_NT,
    SLOT_TASKS,
    TAB0,
    TAB_PAIR,
    TAB_SLOT,
    THREADS,
    WAVES,
    ld_i32,
    ld_vec,
    rsrc,
    uniform,
)
from .mxfp4_bf16 import step_mfma, tables, weight_load

STEPS = INTER // 128
SCALE_DWORDS = INTER // 128  # a row's scale bytes / 4
TASK_GROUPS = HIDDEN // (16 * SLOT_TASKS)  # 16-row groups a task
# 16-row groups of weights in flight beyond the one being multiplied.
GROUPS_AHEAD = 1


# The lane's weights of its row for the six steps and the row's scale codes,
# the code of a step in dword step, byte q.
def _group_loads(a, row, q):
    ws = [weight_load(a["w2"], row, INTER // 2, q, st) for st in range(STEPS)]
    lo = ld_vec(a["s2"], row * SCALE_DWORDS, 4, CM_NT)
    hi = ld_vec(a["s2"], row * SCALE_DWORDS + 4, 2, CM_NT)
    return ws, [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1]]


# TASK_GROUPS 16-row groups of a slot's expert times the slot's columns;
# the f32 results, times the columns' gammas, go to out.
@flyc.jit
def _down_task(a, task, lane):
    col, q = lane % 16, lane // 16
    u, j = task // SLOT_TASKS, task % SLOT_TASKS
    slot = TAB0 + TAB_SLOT * u
    e = uniform(ld_i32(a["tab"], slot))
    cnt = uniform(ld_i32(a["tab"], slot + 1))
    pair = ld_i32(a["tab"], slot + TAB_PAIR + fx.min(col, cnt - 1))
    first = pair - pair % TOP_K
    experts = ld_vec(a["ids"], first, TOP_K)
    gammas = ld_vec(a["gam"], first, TOP_K).bitcast(fx.Float32)
    gamma = fx.Float32(0.0)
    for n in range_constexpr(TOP_K):
        gamma = gamma + (experts[n] == e).select(gammas[n], fx.Float32(0.0))
    at = pair * (INTER // 2) + 16 * q
    xs = [
        [ld_vec(a["actp"], at + 64 * st + 4 * d, 4) for d in range(4)]
        for st in range(STEPS)
    ]
    row = e * HIDDEN + 16 * TASK_GROUPS * j + col
    pend = [_group_loads(a, row + 16 * g, q) for g in range(GROUPS_AHEAD)]
    rocdl.sched_barrier(0)
    for g in range_constexpr(TASK_GROUPS):
        if const_expr(g + GROUPS_AHEAD < TASK_GROUPS):
            pend.append(_group_loads(a, row + 16 * (g + GROUPS_AHEAD), q))
            rocdl.sched_barrier(0)
        ws, codes = pend[g]
        accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
        for st in range_constexpr(STEPS):
            tab = tables((fx.Int32(codes[st]) >> (q * 8)) & 0xFF)
            accs = step_mfma(accs, ws[st], tab, xs[st])
        y = accs[0] + accs[1]
        y = fx.Vector.from_elements([y[n] * gamma for n in range(4)], fx.Float32)
        if col < cnt:
            bo.buffer_store(
                y.bitcast(fx.Int32),
                rsrc(a["out"]),
                pair * HIDDEN + 16 * (TASK_GROUPS * j + g) + 4 * q,
            )


@flyc.jit
def _run(a, bid, tid):
    lane = tid % 64
    wave = uniform(tid // 64)
    total = uniform(ld_i32(a["tab"], 0))
    for task in range(wave * BLOCKS + bid, total, BLOCKS * WAVES):
        _down_task(a, task, lane)


# launch(w2, s2, actp, tab, ids, gam, out, stream) takes addresses;
# ids int32 and gam f32 are [4 S], out is f32 [4 S, 6144].
def build_down():
    @flyc.kernel(name="w4a16_experts_gfx942_down", known_block_size=[THREADS, 1, 1])
    def kernel(
        w2: Int64,
        s2: Int64,
        actp: Int64,
        tab: Int64,
        ids: Int64,
        gam: Int64,
        out: Int64,
    ):
        a = {
            "w2": w2,
            "s2": s2,
            "actp": actp,
            "tab": tab,
            "ids": ids,
            "gam": gam,
            "out": out,
        }
        _run(a, fx.block_idx.x, fx.thread_idx.x)

    @flyc.jit
    def launch(
        w2: Int64,
        s2: Int64,
        actp: Int64,
        tab: Int64,
        ids: Int64,
        gam: Int64,
        out: Int64,
        stream: fx.Stream = _STREAM,
    ):
        kernel(w2, s2, actp, tab, ids, gam, out).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch
