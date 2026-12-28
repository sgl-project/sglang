"""Coordinate CUDA graph updates across participating ranks.

Adapter probes and canaries use an explicit torch process group. Scheduler RPCs
must instead vote across the control request's groups, not the default world.
The local graph state, receipts and module ownership live in step.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch
from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    GraphPlan,
    GraphRollbackError,
    GraphUpdateRefused,
)

if TYPE_CHECKING:
    from sglang.srt.live_update.cuda_graph.step import GraphStep
    from sglang.srt.live_update.cuda_graph.updater import GraphReceipt


def rank_id() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def world_size(group=None) -> int:
    if not torch.distributed.is_initialized():
        return 1
    return torch.distributed.get_world_size(group=group)


def gather(value, group=None) -> list:
    """Gather in the adapter's process group, including a local failure vote."""
    size = world_size(group)
    if size < 1:
        raise GraphUpdateRefused("not a member of the graph update group")
    if size == 1:
        return [value]
    values = [None] * size
    torch.distributed.all_gather_object(values, value, group=group)
    return values


def control_gather(value) -> list:
    """Use the same participants and rank order as the scheduler's RPC error gather."""
    if world_size() == 1:
        return [value]
    from sglang.srt.distributed.communication_op import (
        control_request_all_gather_object,
    )

    return control_request_all_gather_object(value)


def agree_graph_plans(
    step: GraphStep, decide: Callable[[], GraphPlan], *, gather: Callable
) -> GraphPlan:
    """Vote even if local planning fails. Only recapture must be unanimous."""
    local = error = reasons = None
    try:
        local = decide()
        # Never send process-local handles or launch arguments to peers. An
        # empty tuple still requests recapture; None means reuse is possible.
        if local.release_graphs:
            reasons = local.reasons
    except GraphUpdateRefused as exc:
        reasons = (str(exc),)
        local = GraphPlan(action=GraphAction.RECAPTURE, reasons=reasons)
    except Exception as exc:
        error = f"rank {rank_id()}: {exc}"
    votes = gather((reasons, error))
    errors = [e for _, e in votes if e]
    if errors:
        step.graph_plan = None
        raise RuntimeError("no rank changed anything: " + "; ".join(errors))
    step.graph_plan = local
    return step.agree(
        [
            GraphPlan(action=GraphAction.RECAPTURE, reasons=r)
            for r, _ in votes
            if r is not None
        ]
    )


def agree_apply_results(
    step: GraphStep, apply: Callable[[], GraphReceipt], *, gather: Callable
) -> GraphReceipt:
    """Apply locally and undo only successful peers if any rank failed."""
    receipt = error = rollback_error = None
    try:
        receipt = apply()
    except Exception as exc:
        error = f"rank {rank_id()}: {exc}"
        if isinstance(exc, GraphRollbackError):
            rollback_error = error
    errors = [e for e in gather(error) if e]
    if not errors:
        return receipt

    # A failed apply already tried to undo its partial work. Only peers
    # holding a new receipt may pop it. All ranks must vote on cleanup.
    if receipt is not None:
        try:
            step.undo(expected=receipt)
        except Exception as exc:
            rollback_error = f"rank {rank_id()}: {exc}"
    failures = [e for e in gather(rollback_error) if e]
    if failures:
        step.rollback_error = "rollback failed; recapture required: " + "; ".join(
            failures
        )
        step.graph_plan = GraphPlan(
            action=GraphAction.RECAPTURE, reasons=(step.rollback_error,)
        )
        raise GraphRollbackError(step.rollback_error)
    raise RuntimeError("commit undone on every rank: " + "; ".join(errors))
