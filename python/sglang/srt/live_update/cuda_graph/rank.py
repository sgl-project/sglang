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
    FINALIZE            the receipt stays for the rollback of this commit
    UNDO                graphs.undo() when the graphs were never released; after RECAPTURE the ranks
                        warm-restart from the old tree, as before

Only RECAPTURE runs collectives (capture warms up with TP barriers), so it must be unanimous; PATCH, REINSTANTIATE
and KEEP touch only local graphs, and each rank may apply its own.
"""

from __future__ import annotations

from typing import Optional, Protocol, Sequence, runtime_checkable

from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    GraphPlan,
    KernelSwap,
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
        the builds do not map one kernel to one kernel with the same arguments."""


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
        edits: Sequence[TopologyEdit] = (),
        compact: bool = False,
    ) -> GraphPlan:
        """This rank's graph action for ``plan``, before anything changes."""
        self.graph_plan = self.updater.plan(
            plan=plan, swaps=swaps, edits=edits, compact=compact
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

    def rebuild(self, *, scheduler: Optional[RankScheduler] = None) -> GraphReceipt:
        """Bring the graphs in line with the swapped code without capturing them again."""
        receipt = self.updater.apply(self.graph_plan)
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
