"""Coordinate CUDA graph updates across participating ranks.

Adapter probes and canaries use an explicit torch process group. Scheduler RPCs
must instead vote across the control request's groups, not the default world.
The local graph state, receipts and module ownership live in step.py.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import torch

from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    GraphPlan,
    GraphRollbackError,
    GraphSwap,
    GraphUpdateRefused,
    KernelCommunication,
)
from sglang.srt.live_update.cuda_graph.step import (
    GraphStep,
    _adapter_swaps,
    _graph_inputs,
)
from sglang.srt.live_update.kernels import KernelAdapter, KernelBuild

if TYPE_CHECKING:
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


def barrier(group=None) -> None:
    if world_size(group) > 1:
        torch.distributed.barrier(group=group)


def collective_agree(value: bool | int, group=None) -> bool:
    """Require at least two ranks and unanimous success or equal positive counts."""
    # A failed rank must still participate before anyone can launch the next kernel.
    values = gather(value, group)
    return len(values) > 1 and value > 0 and all(v == value for v in values)


def graph_swaps(
    adapters: Sequence[KernelAdapter],
    previous: Sequence[KernelBuild],
    builds: Sequence[KernelBuild],
    *,
    group=None,
) -> Optional[list[GraphSwap]]:
    """Agree on every adapter before any rank can warm up a collective."""
    try:
        jobs = _graph_inputs(adapters, previous, builds)
        signature = (
            None
            if jobs is None
            else [
                (
                    a.family,
                    mode.value,
                    len(old),
                    [(b.name, b.digest) for b in (*old, *new)],
                )
                for a, old, new, mode, _ in jobs
            ]
        )
    except Exception:
        # A metadata error is a failed vote, not an early return on this rank.
        logging.getLogger(__name__).exception("Cannot determine graph communication")
        jobs = signature = None
    votes = gather(signature, group)
    if jobs is None or any(other != signature for other in votes):
        return None

    # Run at most one collective adapter, before any local probe can fail.
    jobs.sort(key=lambda job: job[3] is not KernelCommunication.COLLECTIVE)
    if jobs and jobs[0][3] is KernelCommunication.COLLECTIVE:
        if len(votes) < 2 or (
            len(jobs) > 1 and jobs[1][3] is KernelCommunication.COLLECTIVE
        ):
            return None
    return _adapter_swaps(jobs, group)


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
            step.undo()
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


def check_rollback_history(
    pending: int, sites: int, keep: int, *, gather: Callable
) -> None:
    states = gather((pending, sites, keep))
    if pending != sites or any(state != states[0] for state in states):
        raise GraphUpdateRefused("ranks disagree on graph rollback history")
