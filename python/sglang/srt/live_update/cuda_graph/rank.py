"""How the live-update steps of one TP rank use the CUDA graph module.

``RankUpdater`` (manager.py) owns one ``GraphStep`` and calls it around the existing stage helpers:

    SWAP_AND_FLUSH      gp = graphs.decide(plan=plan, swaps=graph_swaps(adapters, previous, builds))
                        gp = graphs.agree(all_gather(gp))
                        baseline = stages.teardown_before_swap(
                            scheduler=s, invalidate_archive=plan.invalidate_graph_archive,
                            release_graphs=gp.release_graphs)
                        swap.apply(...); previous = adapter.activate(builds); resets.run_resets(); s.flush_cache()
    REBUILD_AND_VERIFY  stages.rebuild(scheduler=s, rerun=graphs.stage_rerun(plan), baseline_signature=baseline)
                        graphs.rebuild(scheduler=s)      # PATCH / REINSTANTIATE / KEEP; nothing after RECAPTURE
    FINALIZE            the receipt stays for the rollback of this commit; once the commit can no longer roll back:
                        graphs.retire(keep=...)                   # frees what only undo needed
                        release_builds(graphs, adapters, superseded)  # unloads builds no graph can launch
    UNDO                graphs.undo() when the graphs were never released; after RECAPTURE the ranks
                        warm-restart from the old tree, as before

Only RECAPTURE runs collectives (capture warms up with TP barriers), so it must be unanimous; PATCH, REINSTANTIATE
and KEEP touch only local graphs, and each rank may apply its own.
"""

from __future__ import annotations

import collections
import gc
from typing import (
    Callable,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    TypeVar,
    runtime_checkable,
)

import torch

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.cost import GraphCosts
from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    GraphPlan,
    GraphUpdateRefused,
    KernelRef,
    KernelSwap,
    OpSwap,
    RegionSwap,
    TopologyEdit,
)
from sglang.srt.live_update.cuda_graph.updater import CudaGraphUpdater, GraphReceipt
from sglang.srt.live_update.kernels import KernelAdapter, KernelBuild
from sglang.srt.live_update.plan import Plan
from sglang.srt.live_update.recorder import Stage
from sglang.srt.live_update.scheduler import RankScheduler


@runtime_checkable
class GraphAwareKernelAdapter(Protocol):
    """Optional for a KernelAdapter: describe a switch of builds as kernel swaps, so graphs can be patched."""

    def graph_swaps(
        self, previous: Sequence[KernelBuild], builds: Sequence[KernelBuild]
    ) -> Optional[list[KernelSwap]]:
        """The swaps that switching from ``previous`` to ``builds`` amounts to in captured graphs, or None when
        the builds do not map one kernel to one kernel with the same arguments.

        To avoid recapturing when an edit also touches a thin Python wrapper owned by this adapter, set
        ``covered_functions`` on the swap and verify the old/new wrappers with ``probe.verify_swap``.
        """


@runtime_checkable
class ReleasableKernelAdapter(Protocol):
    """Optional for a KernelAdapter: name one loaded function of each build, so the CUDA graph step can tell
    whether a captured graph can still launch code of its module before ``KernelAdapter.release`` unloads it."""

    def graph_kernels(self, builds: Sequence[KernelBuild]) -> list[KernelRef]:
        """A function of every module ``builds`` were loaded into (with its CUfunction handle)."""


T = TypeVar("T")


def graph_swaps(
    adapters: Sequence[KernelAdapter],
    previous: Sequence[KernelBuild],
    builds: Sequence[KernelBuild],
) -> Optional[list[KernelSwap]]:
    """Swaps across all adapters; None as soon as one adapter cannot describe its builds."""
    swaps: list[KernelSwap] = []
    for adapter in adapters:
        mine = [b for b in builds if adapter.owns(b.path)]
        if not mine:
            continue
        if not isinstance(adapter, GraphAwareKernelAdapter):
            return None
        found = adapter.graph_swaps([p for p in previous if adapter.owns(p.path)], mine)
        if found is None:
            return None
        swaps += found
    return swaps


class GraphStep:
    def __init__(self, updater: Optional[CudaGraphUpdater] = None):
        self.updater = updater or CudaGraphUpdater()
        self.graph_plan: Optional[GraphPlan] = None
        self._receipts: list[GraphReceipt] = []

    def decide(
        self,
        *,
        plan: Plan,
        swaps: Optional[Sequence[KernelSwap]] = None,
        op_swaps: Sequence[OpSwap] = (),
        region_swaps: Sequence[RegionSwap] = (),
        edits: Sequence[TopologyEdit] = (),
        compact: bool = False,
        costs: Optional[GraphCosts] = None,
    ) -> GraphPlan:
        """Apply any local cost veto before agree(), never after the ranks have voted."""
        self.graph_plan = self.updater.plan(
            plan=plan,
            swaps=swaps,
            op_swaps=op_swaps,
            region_swaps=region_swaps,
            edits=edits,
            compact=compact,
            costs=costs,
        )
        return self.graph_plan

    def agree(self, plans: Sequence[GraphPlan]) -> GraphPlan:
        """Every rank recaptures if any rank must; otherwise each keeps its own plan."""
        recapture = [p for p in plans if p.action is GraphAction.RECAPTURE]
        if recapture and self.graph_plan.action is not GraphAction.RECAPTURE:
            self.graph_plan = GraphPlan(
                action=GraphAction.RECAPTURE,
                reasons=("another rank recaptures",) + recapture[0].reasons,
            )
        return self.graph_plan

    def stage_rerun(self, plan: Plan) -> tuple[Stage, ...]:
        """The stages stages.rebuild re-runs: GRAPHS only when the graphs were released."""
        if self.graph_plan.release_graphs:
            return plan.rerun
        return tuple(s for s in plan.rerun if s is not Stage.GRAPHS)

    def rebuild(
        self,
        *,
        scheduler: Optional[RankScheduler] = None,
        op_impls: Optional[Mapping[str, Callable]] = None,
    ) -> GraphReceipt:
        """Bring the graphs in line with the swapped code without capturing them again."""
        receipt = self.updater.apply(self.graph_plan, op_impls=op_impls)
        if scheduler is not None and self.graph_plan.action is not GraphAction.KEEP:
            scheduler.invalidate_cuda_graph_archive()
        self._receipts.append(receipt)
        return receipt

    def compact(self) -> GraphReceipt:
        """Instantiate the graphs patched in place again, on an idle engine after the commit."""
        receipt = self.updater.compact()
        self._receipts.append(receipt)
        return receipt

    def undo(self) -> GraphReceipt:
        receipt = self._receipts.pop()
        self.updater.undo(receipt)
        return receipt

    def retire(self, *, keep: int = 0) -> int:
        """Make all but the newest ``keep`` receipts permanent (they can no longer be undone); returns how many."""
        n = max(len(self._receipts) - keep, 0)
        for receipt in self._receipts[:n]:
            self.updater.retire(receipt)
        del self._receipts[:n]
        return n

    def references(self) -> collections.Counter:
        """CUfunction handle -> graph nodes that can still launch it, pending undos included."""
        return self.updater.references(self._receipts)

    def release_blockers(self, kernels: Sequence[KernelRef]) -> tuple[str, ...]:
        """Why the modules ``kernels`` were loaded from cannot be unloaded yet; empty when no registered graph,
        executable shadowed by an installed one, or pending undo can launch any function of those modules."""
        reasons = list(self.updater.registry.unpatchable())
        if any(not k.func for k in kernels):
            reasons.append("a kernel to release has no CUfunction handle")
        if reasons:
            return tuple(reasons)
        gc.collect()  # graphs only garbage still holds release their executables and entries
        modules = {driver.func_module(k.func) for k in kernels}
        held: collections.Counter = collections.Counter()
        for func, n in self.references().items():
            if driver.func_module(func) in modules:
                held[driver.func_name(func)] += n
        return tuple(
            f"{n} graph nodes can still launch {name}" for name, n in held.items()
        )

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


def release_builds(
    step: GraphStep,
    adapters: Sequence[KernelAdapter],
    builds: Sequence[KernelBuild],
) -> list[KernelBuild]:
    """Unload ``builds`` (neither bound nor kept for rollback) that no captured graph can launch; returns the
    builds released. Builds of an adapter that cannot name their kernels stay loaded until a warm restart."""
    released: list[KernelBuild] = []
    for adapter in adapters:
        mine = [b for b in builds if adapter.owns(b.path)]
        if not mine or not isinstance(adapter, ReleasableKernelAdapter):
            continue
        try:
            released += step.release(
                adapter.graph_kernels(mine), lambda: adapter.release(mine)
            )
        except GraphUpdateRefused:
            continue
    return released
