"""The routed experts' down product of one rank on gfx942, one launch.

``y[pair] = gamma[pair] W2[expert of pair] act[pair]``: W2 ``[E, 6144, I]`` MXFP4
(``mxfp4_bf16``), act ``[top_k S, I]`` BF16 (the SwiGLU output), gamma the routing
weights, y ``[top_k S, 6144]`` f32 (what the stock down kernel leaves for the top-k sum).
The slot table keeps one pair an expert a row, so that pair's gamma is the sum over
the row's pairs that name the expert: a row that names it twice counts both weights.

A wave takes 16 consecutive rows of W2 as the 16 rows of an MFMA, its lanes ``(row %
16, K / 32 % 4)``, in I / 128 steps of 128 K, against the slot's up to 16 columns. A
task is ``HIDDEN / (16 slot_tasks)`` such 16-row groups; wave ``w`` of workgroup ``b``
takes tasks ``w BLOCKS + b``, ``+ BLOCKS WAVES``, ... Two loop orders, by I:

* I = 768, groups outside: a lane's 192 K of its column's activations stay in
  registers for the task (96 dwords), so the steps' only memory traffic is the weights.
* I = 1536, steps outside: those would be 192 dwords next to the weights in flight,
  more than a lane has. A task is two groups, so each step's activations are loaded
  once, multiply both groups and are dropped.

``actp`` is act with every 8 K in the order 0, 2, 4, 6, 1, 3, 5, 7.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Int64

from . import HIDDEN
from ._isa import (
    _STREAM,
    BLOCKS,
    TAB0,
    TAB_PAIR,
    TAB_SLOT,
    THREADS,
    WAVES,
    ld_i32,
    ld_vec,
    ld_words,
    rsrc,
    slot_tasks,
    uniform,
)
from .mxfp4_bf16 import (
    code_tables,
    preshuffled_weight_load,
    scale_codes,
    step_mfma,
    weight_load,
)

# 16-row groups of weights in flight beyond the one being multiplied.
GROUPS_AHEAD = 1
# The same for the 128-K steps of both groups, where the steps are outside.
STEPS_AHEAD = 3
# The widest I whose activations a lane keeps for the whole task.
MAX_INTER_IN_REGISTERS = 768


# The row's scale codes of lane group q, a step each.
def _scale_codes(a, row, q):
    steps = a["steps"]
    codes = []
    for at in range(0, steps, 4):
        n = min(4, steps - at)
        codes += scale_codes(a["s2"], row, steps, q, at, n, a["preshuffled"])
    return codes


def _step_weights(a, row, q, st):
    load = preshuffled_weight_load if a["preshuffled"] else weight_load
    return load(a["w2"], row, a["inter"] // 2, q, st)


def _step_acts(a, at, st):
    return [ld_vec(a["actp"], at + 64 * st + 4 * d, 4) for d in range(4)]


# The lane's weights of its row for every step, and the row's scale codes.
def _group_loads(a, row, q):
    return [_step_weights(a, row, q, st) for st in range(a["steps"])], _scale_codes(
        a, row, q
    )


def _zero_accs():
    return [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]


# A group's f32 results times the columns' gammas, to out.
@flyc.jit
def _store_group(a, accs, gamma, cnt, pair, group, col, q):
    y = accs[0] + accs[1]
    y = fx.Vector.from_elements([y[n] * gamma for n in range(4)], fx.Float32)
    if col < cnt:
        bo.buffer_store(
            y.bitcast(fx.Int32), rsrc(a["out"]), pair * HIDDEN + 16 * group + 4 * q
        )


# The task's 16-row groups one after another, the activations kept in registers.
@flyc.jit
def _groups_outside(a, row, at, gamma, cnt, pair, group0, col, q):
    groups, steps = a["groups"], a["steps"]
    xs = [_step_acts(a, at, st) for st in range(steps)]
    pend = [_group_loads(a, row + 16 * g, q) for g in range(GROUPS_AHEAD)]
    rocdl.sched_barrier(0)
    for g in range_constexpr(groups):
        if const_expr(g + GROUPS_AHEAD < groups):
            pend.append(_group_loads(a, row + 16 * (g + GROUPS_AHEAD), q))
            rocdl.sched_barrier(0)
        ws, codes = pend[g]
        accs = _zero_accs()
        for st in range_constexpr(steps):
            accs = step_mfma(accs, ws[st], code_tables(codes[st]), xs[st])
        _store_group(a, accs, gamma, cnt, pair, group0 + g, col, q)


# All the task's groups a step at a time, the step's activations loaded for them once.
@flyc.jit
def _steps_outside(a, row, at, gamma, cnt, pair, group0, col, q):
    groups, steps = a["groups"], a["steps"]
    rows = [row + 16 * g for g in range(groups)]
    codes = [_scale_codes(a, r, q) for r in rows]

    def loads(st):
        return [_step_weights(a, r, q, st) for r in rows], _step_acts(a, at, st)

    pend = [loads(st) for st in range(STEPS_AHEAD)]
    rocdl.sched_barrier(0)
    accs = [_zero_accs() for _ in range(groups)]
    for st in range_constexpr(steps):
        if const_expr(st + STEPS_AHEAD < steps):
            pend.append(loads(st + STEPS_AHEAD))
        rocdl.sched_barrier(0)
        ws, xs = pend[st]
        for g in range_constexpr(groups):
            tab = code_tables(codes[g][st])
            accs[g] = step_mfma(accs[g], ws[g], tab, xs)
    for g in range_constexpr(groups):
        _store_group(a, accs[g], gamma, cnt, pair, group0 + g, col, q)


# A task's 16-row groups of a slot's expert times the slot's columns.
@flyc.jit
def _down_task(a, task, lane):
    col, q = lane % 16, lane // 16
    u, j = task // a["tasks"], task % a["tasks"]
    slot = TAB0 + TAB_SLOT * u
    e = uniform(ld_i32(a["tab"], slot))
    cnt = uniform(ld_i32(a["tab"], slot + 1))
    pair = ld_i32(a["tab"], slot + TAB_PAIR + fx.min(col, cnt - 1))
    top_k = a["top_k"]
    first = pair - pair % top_k
    experts = ld_words(a["ids"], first, top_k)
    gammas = [g.bitcast(fx.Float32) for g in ld_words(a["gam"], first, top_k)]
    gamma = fx.Float32(0.0)
    for n in range_constexpr(top_k):
        gamma = gamma + (experts[n] == e).select(gammas[n], fx.Float32(0.0))
    at = pair * (a["inter"] // 2) + 16 * q
    row = e * HIDDEN + 16 * a["groups"] * j + col
    group0 = a["groups"] * j
    if const_expr(a["inter"] <= MAX_INTER_IN_REGISTERS):
        _groups_outside(a, row, at, gamma, cnt, pair, group0, col, q)
    else:
        _steps_outside(a, row, at, gamma, cnt, pair, group0, col, q)


@flyc.jit
def _run(a, bid, tid):
    lane = tid % 64
    wave = uniform(tid // 64)
    total = uniform(ld_i32(a["tab"], 0))
    for task in range(wave * BLOCKS + bid, total, BLOCKS * WAVES):
        _down_task(a, task, lane)


# launch(w2, s2, actp, tab, ids, gam, out, stream) takes addresses;
# ids int32 and gam f32 are [top_k S], out is f32 [top_k S, 6144].
def build_down(inter: int, top_k: int, preshuffled: bool = False):
    name = "w4a16_experts_gfx942_down" + ("_preshuffled" if preshuffled else "")

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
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
        a["inter"], a["tasks"] = inter, slot_tasks(inter)
        a["preshuffled"], a["top_k"] = preshuffled, top_k
        a["steps"] = inter // 128  # 128-K steps, and a row's scale bytes / 4
        a["groups"] = HIDDEN // (16 * a["tasks"])  # 16-row groups a task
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
