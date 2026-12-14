"""Optional, rank-local cost veto for an already safe graph plan. No CUDA imports."""

from __future__ import annotations

import math
from collections import OrderedDict, deque
from dataclasses import dataclass
from statistics import median
from typing import Callable, Optional

from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    GraphInventory,
    GraphPlan,
)
from sglang.srt.live_update.plan import Plan
from sglang.srt.live_update.recorder import Stage


@dataclass(frozen=True)
class GraphWorkload:
    """Match a local calibration without retaining graph, tensor or CUfunction handles."""

    action: GraphAction
    pool: tuple[tuple[str, int], ...]  # (capture tag, node count) for each graph
    targets: tuple[tuple[str, str, int], ...]  # kind, name, affected sites
    paths: tuple[str, ...]
    replacements: tuple[tuple[str, str], ...]
    compact: bool


def _targets(gp: GraphPlan, inv: GraphInventory) -> tuple[tuple[str, str, int], ...]:
    # A checked kernel may have several specializations. The safety planner
    # already required complete coverage, so count the symbol just once.
    targets = [
        ("kernel", name, inv.kernel_nodes[name])
        for name in {s.old.name for s in gp.swaps}
    ]
    targets.extend(
        ("stage" if s.stage_launches is not None else "op", s.op, inv.op_sites[s.op])
        for s in gp.op_swaps
    )
    for s in gp.region_swaps:
        if s.schedule_only:
            kind = "schedule"
        elif s.private_modules is not None:
            kind = "private"
        else:
            kind = f"region:{s.scratch_bytes}:{s.preserve_internal_pdl}"
        targets.append((kind, s.region, len(inv.region_signatures[s.region])))
    return tuple(sorted(targets))


class GraphCosts:
    """Keep paired timings from one engine/rank. Opt in by passing this to decide().

    Save ``current`` after decide, then call ``record`` with *successful*
    measurements for that workload. Compare the entire GraphStep.rebuild call
    (not GraphReceipt.apply_ms) with release plus a recorded capture. Canary
    and planning are already paid at this decision point. Never benchmark a
    second path on the live request.
    """

    def __init__(self):
        self.current: Optional[GraphWorkload] = None
        self._samples: OrderedDict[GraphWorkload, deque[tuple[float, float]]] = (
            OrderedDict()
        )

    def record(
        self, workload: GraphWorkload, *, apply_ms: float, recapture_ms: float
    ) -> None:
        if not isinstance(workload, GraphWorkload):
            raise TypeError("expected a workload from a cost-eligible plan")
        if not all(math.isfinite(t) and t > 0 for t in (apply_ms, recapture_ms)):
            raise ValueError("graph timings must be positive finite milliseconds")
        pairs = self._samples.setdefault(workload, deque(maxlen=7))
        pairs.append((apply_ms, recapture_ms))
        self._samples.move_to_end(workload)
        if len(self._samples) > 128:
            self._samples.popitem(last=False)

    def choose(
        self,
        plan: Plan,
        gp: GraphPlan,
        inventory: GraphInventory,
        pool: Callable[[], tuple[tuple[str, int], ...]],
    ) -> GraphPlan:
        self.current = None
        if (
            gp.action not in (GraphAction.PATCH, GraphAction.REINSTANTIATE)
            or Stage.GRAPHS not in plan.rerun
            or gp.edits  # a graph-only topology edit cannot be reproduced by recapture
            or not (gp.swaps or gp.op_swaps or gp.region_swaps)
        ):
            return gp
        layout = pool()
        if not layout or len(layout) != inventory.graphs:
            return gp
        key = GraphWorkload(
            action=gp.action,
            pool=layout,
            targets=_targets(gp, inventory),
            paths=tuple(sorted(plan.kernel_paths)),
            replacements=tuple(sorted((s.old.name, s.new.name) for s in gp.swaps)),
            compact=gp.compact,
        )
        self.current = key
        pairs = self._samples.get(key)
        if not pairs or len(pairs) < 3:
            return gp
        # Require a material advantage in the median paired comparison. A single
        # outlier or a near tie should not force a destructive graph release.
        ratio = median(capture / apply for apply, capture in pairs)
        if ratio >= 0.9:
            return gp
        return GraphPlan(
            action=GraphAction.RECAPTURE,
            reasons=(
                f"cost: recapture / {gp.action.value} = {ratio:.3f} "
                f"({len(pairs)} pairs, {len(layout)} graphs, "
                f"{sum(n for _, n in layout)} nodes)",
            ),
        )
