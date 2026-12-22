"""The device-side view of a launch's :class:`plan.Plan`: its sizes, and which tasks of each stage this CTA runs.

Every function takes the kernel's ``PLAN`` (a :class:`plan.PlanKey`). Each result resolves at compile time, except the
task indices, which follow from the CTA's program id.
"""

from __future__ import annotations

import triton
import triton.language as tl

from ._tlx import asm_void


@triton.constexpr_function
def grid(plan):
    """CTAs of a launch."""
    return plan.plan.grid


@triton.constexpr_function
def rows(plan):
    """Token rows a launch serves (``Plan.rows``)."""
    return plan.plan.rows


@triton.constexpr_function
def chain(plan):
    """Consecutive rows that are one request's tokens (``Plan.chain``)."""
    return plan.plan.chain


@triton.constexpr_function
def row_pairs(plan):
    """Mailbox pairs between two rows' copies of a region."""
    return plan.plan.row_pairs


@triton.constexpr_function
def region(plan, name):
    """Pair offset of row 0 of mailbox region ``name``."""
    return plan.plan.offset(name)


@triton.constexpr_function
def world(plan):
    """Ranks that run the plan together (``Plan.world``)."""
    return plan.plan.world


@triton.constexpr_function
def is_peer(plan, name):
    """Whether other ranks write mailbox region ``name``."""
    return plan.plan.is_peer(name)


@triton.constexpr_function
def peer_copy(plan, name):
    """Pairs between the two copies of peer region ``name``."""
    return plan.plan.peer_copy(name)


@triton.constexpr_function
def has_stage(plan, name):
    """Whether the plan has stage ``name``."""
    return plan.plan.has_stage(name)


@triton.constexpr_function
def _stage_base(plan, name):
    return plan.plan.stage(name).base


@triton.constexpr_function
def _stage_tasks(plan, name):
    return plan.plan.stage(name).tasks


@triton.constexpr_function
def stage_tasks(plan, name):
    """The number of tasks of stage ``name``."""
    return _stage_tasks(plan, name)


@triton.jit
def stage_task(plan: tl.constexpr, name: tl.constexpr):
    """``(task, active)``: this CTA's task of stage ``name``, a stage of at most ``grid`` tasks (one round, see
    :func:`stage_rounds`)."""
    base: tl.constexpr = _stage_base(plan, name)
    tasks: tl.constexpr = _stage_tasks(plan, name)
    G: tl.constexpr = grid(plan)
    tl.static_assert(tasks <= G, "a stage of more tasks than CTAs runs in rounds")
    task = (tl.program_id(0) + G - base) % G
    return task, task < tasks


@triton.jit
def stage_rounds(plan: tl.constexpr, name: tl.constexpr):
    """``(task, rounds)``: this CTA runs tasks ``task + i * grid`` of stage ``name`` for ``i < rounds`` (0 rounds when
    it has no task)."""
    base: tl.constexpr = _stage_base(plan, name)
    tasks: tl.constexpr = _stage_tasks(plan, name)
    G: tl.constexpr = grid(plan)
    task = (tl.program_id(0) + G - base) % G
    return task, (tasks - task + G - 1) // G


@triton.jit
def row_task(plan: tl.constexpr, task, PER_ROW: tl.constexpr):
    """``(row, task, tok)`` of task ``task`` of a stage that runs ``PER_ROW`` tasks per row: the row, the task within
    it, and the row's token index in its request."""
    row = task // PER_ROW
    return row, task % PER_ROW, row % chain(plan)


@triton.constexpr_function
def _sleep_asm(units):
    return f"s_sleep {units}"


@triton.jit
def head_sleep(plan: tl.constexpr, first: tl.constexpr, second: tl.constexpr, units: tl.constexpr):
    """Delay CTAs with no task in stage ``first`` or ``second`` by ``units`` ``s_sleep`` units (64 clocks each).

    The first stages of a launch are its critical path. Every other CTA issues the later stages' weight streams at
    once, and these streams would compete with the loads of the first stages.
    """
    _, a = stage_rounds(plan, first)
    _, b = stage_rounds(plan, second)
    if not ((a > 0) or (b > 0)):
        for i in tl.static_range(units // 127):
            asm_void("s_sleep 127")
        if units % 127:
            asm_void(_sleep_asm(units % 127))
