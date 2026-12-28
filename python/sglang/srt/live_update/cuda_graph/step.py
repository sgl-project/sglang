"""Local graph lifecycle: adapter coverage, planning, rollback history and build release.

GraphStep.run coordinates peers via rank.py. Only RECAPTURE releases the old graphs
and reruns Stage.GRAPHS; that path is owned by stages.rebuild, not GraphStep.
"""

from __future__ import annotations

import collections
from typing import Callable, Optional, Sequence, TypeVar

import torch
from sglang.srt.live_update.cuda_graph import driver, rank
from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    GraphPlan,
    GraphRollbackError,
    GraphUpdateRefused,
    KernelRef,
)
from sglang.srt.live_update.cuda_graph.updater import CudaGraphUpdater, GraphReceipt
from sglang.srt.live_update.kernels import KernelBuild
from sglang.srt.live_update.plan import Plan
from sglang.srt.live_update.recorder import Stage

T = TypeVar("T")


class GraphStep:
    """Own the local plan and rollback history. Only run() initiates rank votes."""

    def __init__(self, updater: Optional[CudaGraphUpdater] = None):
        self.updater = updater if updater is not None else CudaGraphUpdater()
        self.graph_plan: Optional[GraphPlan] = None
        self.rollback_error: Optional[str] = None
        self._receipts: list[GraphReceipt] = []
        self._restore_bindings = {}

    @property
    def receipts(self) -> tuple[GraphReceipt, ...]:
        """Read-only view of unretired receipts on this step."""
        return tuple(self._receipts)

    def run(
        self,
        *,
        plan: Plan,
        gather: Callable,
        swaps=None,
        verified_unused_modules=(),
        op_impls=None,
        verify=None,
        scheduler=None,
        previous_builds=(),
    ) -> GraphPlan | GraphReceipt:
        """Return a RECAPTURE plan without applying, or a receipt after all ranks succeed."""

        def decide():
            return self.decide(
                plan=plan, swaps=swaps, verified_unused_modules=verified_unused_modules
            )

        decision = rank.agree_graph_plans(self, decide, gather=gather)
        if decision.release_graphs:
            return decision

        def apply():
            return self.rebuild(
                scheduler=scheduler,
                previous_builds=previous_builds,
                op_impls=op_impls,
                verify=verify,
            )

        return rank.agree_apply_results(self, apply, gather=gather)

    def decide(self, **kwargs):
        if self.rollback_error:
            raise GraphRollbackError(self.rollback_error)
        self.graph_plan = self.updater.plan(**kwargs)
        return self.graph_plan

    def agree(self, plans: Sequence[GraphPlan]) -> GraphPlan:
        """Adopt a recapture from already collected votes; keep all other local actions."""
        if not self.graph_plan.release_graphs:
            for plan in plans:
                if plan.release_graphs:
                    self.graph_plan = GraphPlan(
                        action=GraphAction.RECAPTURE,
                        reasons=("another rank recaptures", *plan.reasons),
                    )
                    break
        return self.graph_plan

    def stage_rerun(self, plan: Plan) -> tuple[Stage, ...]:
        """The stages stages.rebuild re-runs: GRAPHS only when the graphs were released."""
        if self.graph_plan.release_graphs:
            return plan.rerun
        return tuple(s for s in plan.rerun if s is not Stage.GRAPHS)

    def rebuild(self, *, scheduler=None, previous_builds=(), **kwargs):
        if self.rollback_error:
            raise GraphRollbackError(self.rollback_error)
        if self.graph_plan is None or self.graph_plan.release_graphs:
            raise GraphUpdateRefused("no reusable plan")
        if scheduler is not None and self.graph_plan.action is not GraphAction.KEEP:
            scheduler.invalidate_cuda_graph_archive()
        previous = tuple(previous_builds)
        try:
            receipt = self.updater.apply(self.graph_plan, **kwargs)
        except GraphRollbackError as exc:
            self.rollback_error = str(exc)
            raise
        receipt.previous_builds = previous
        self._receipts.append(receipt)
        return receipt

    def is_latest(self, receipt):
        return bool(self._receipts) and self._receipts[-1] is receipt

    def commit_prepared(
        self, decision, *, op_impls, owners, activate=None, restore=None
    ):
        """Pair an atomic eager switch with its graph transaction and inverse."""
        if (
            decision is not self.graph_plan
            or self.rollback_error
            or decision.release_graphs
        ):
            raise GraphUpdateRefused("stale or unusable graph decision")
        if (activate is None) != (restore is None):
            raise GraphUpdateRefused("missing inverse binding")
        owners = tuple(owners)
        if activate is not None:
            activate()
        try:
            receipt = self.rebuild(op_impls=op_impls)
        except Exception:
            if restore is not None:
                self._restore(restore)
            raise
        receipt._keep.extend(owners)
        if restore is not None:
            self._restore_bindings[id(receipt)] = restore
        return receipt

    def _restore(self, restore):
        try:
            restore()
        except Exception as exc:
            self.rollback_error = f"binding rollback failed: {exc}"
            raise GraphRollbackError(self.rollback_error) from exc

    def undo(self, *, expected=None):
        if self.rollback_error:
            raise GraphRollbackError(self.rollback_error)
        if not self.pending or (expected is not None and not self.is_latest(expected)):
            raise GraphUpdateRefused("not the latest graph update")
        try:
            self.updater.undo(self._receipts[-1])
        except Exception as exc:
            self.rollback_error = str(exc)
            raise GraphRollbackError(f"graph rollback failed: {exc}") from exc
        receipt = self._receipts.pop()
        restore = self._restore_bindings.pop(id(receipt), None)
        if restore is not None:
            self._restore(restore)
        return receipt

    @property
    def pending(self) -> int:
        return len(self._receipts)

    def rollback_builds(self) -> set[KernelBuild]:
        return {b for receipt in self._receipts for b in receipt.previous_builds}

    def retire(self, *, keep: int = 0) -> int:
        """Make all but the newest ``keep`` receipts permanent (they can no longer be undone); returns how many."""
        if type(keep) is not int or keep < 0:
            raise ValueError("keep must be a nonnegative integer")
        if self.rollback_error:
            raise GraphRollbackError(self.rollback_error)
        n = max(len(self._receipts) - keep, 0)
        for receipt in self._receipts[:n]:
            self.updater.retire(receipt)
            self._restore_bindings.pop(id(receipt), None)
        del self._receipts[:n]
        return n

    def references(self) -> collections.Counter:
        """CUfunction handle -> graph nodes that can still launch it, pending undos included."""
        return self.updater.references(self._receipts)

    def release_blockers(self, kernels: Sequence[KernelRef]) -> tuple[str, ...]:
        """Why the modules ``kernels`` were loaded from cannot be unloaded yet; empty when no registered graph,
        executable shadowed by an installed one, or pending undo can launch any function of those modules."""
        if not kernels or any(not k.func for k in kernels):
            return ("a kernel to release has no CUfunction handle",)
        if self.rollback_error or self.rollback_builds() or self._restore_bindings:
            return ("failed rollback or bindings retained for undo",)
        if reasons := self.updater.registry.unpatchable():
            return reasons
        try:
            modules = {driver.func_module(k.func) for k in kernels}
            return tuple(
                f"{n} graph nodes can still launch {driver.func_name(func)}"
                for func, n in self.references().items()
                if driver.func_module(func) in modules
            )
        except GraphUpdateRefused as exc:
            return (str(exc),)

    def release(self, kernels: Sequence[KernelRef], unload: Callable[[], T]) -> T:
        """Run ``unload`` for the modules of ``kernels`` once no captured graph can launch them."""
        reasons = self.release_blockers(kernels)
        if reasons:
            raise GraphUpdateRefused("; ".join(reasons))
        torch.cuda.synchronize()  # replays in flight may still run the module's kernels
        try:
            return unload()
        finally:
            driver.forget_functions()
