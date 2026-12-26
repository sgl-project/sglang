"""Decide what the captured graphs need after a commit, from the edit's plan and what the graphs launch.

The rule reads three inputs and changes nothing:

- the live-update ``Plan``: its level, the stages each changed function ran in, and the kernel sources it changes;
- the ``GraphSwap`` list a kernel adapter derives from the builds it switches, or None when it cannot;
- the ``GraphInventory`` of the rank: how many nodes of each swapped kernel the registered graphs hold.

Each rule names an action, and the plan takes the heaviest one. A Python function that ran while graphs were
captured baked its control flow and launch arguments into them, so only a recapture reproduces a cold start. A
kernel build that keeps its arguments changes only the function a node launches, and the graphs can be patched.
"""

from __future__ import annotations

from typing import Optional, Sequence

from sglang.srt.live_update.cuda_graph.spec import (
    ORDER,
    EditKind,
    GraphAction,
    GraphInventory,
    GraphPlan,
    GraphSwap,
    KernelCommunication,
    KernelSwap,
    Launch,
    RegionSwap,
    TopologyEdit,
    communication_error,
    split_swaps,
)
from sglang.srt.live_update.plan import Level, Plan
from sglang.srt.live_update.recorder import Stage


def launch_coverage_error(
    swaps: Sequence[KernelSwap], name: str, launches: Sequence[tuple[int, Launch]]
) -> Optional[str]:
    """A symbol is insufficient: all of its captured specializations must be mapped exactly once."""
    checked = {}
    for swap in swaps:
        if swap.old.name != name:
            continue
        if (
            not swap.old.func
            or not swap.new.func
            or not swap.canary_verified
            or swap.mismatches
            or not swap.verified_launches
            or swap.old.func in checked
        ):
            return f"{name}: ambiguous or unverified kernel specialization"
        checked[swap.old.func] = swap.verified_launches
    if checked.keys() != {func for func, _ in launches} or any(
        launch not in checked[func] for func, launch in launches
    ):
        return f"{name}: missing canary or stale kernel specialization"
    return None


def mixed_region_error(
    kernels: Sequence[KernelSwap],
    regions: Sequence[RegionSwap],
    edits: Sequence[TopologyEdit],
) -> Optional[str]:
    """Only exact local repoints may share a clone with region splices."""
    if not kernels:
        return "topology edits with regions" if edits else None
    if any(r.schedule_only or r.private_modules is not None for r in regions):
        return "schedule or private regions require isolation"
    sources = {s.old.func for s in kernels}
    if len(sources) != len(kernels) or any(
        s.communication is not KernelCommunication.LOCAL
        or not s.old.func
        or not s.new.func
        or (s.old.func != s.new.func and s.new.func in sources)
        or not s.canary_verified
        or s.mismatches
        or not s.verified_launches
        or not s.covered_kernel_paths
        or not s.launcher_unchanged
        or s.launch is not None
        for s in kernels
    ):
        return "mixed regions require verified local kernel specializations"
    paths = {p for s in kernels for p in s.covered_kernel_paths}
    if any(paths.intersection(r.covered_kernel_paths) for r in regions):
        return "overlapping region and kernel sources"
    # The planner may need to serialize inputs to the freshly repointed
    # kernels. No independent topology change may target a spliced node.
    if any(
        e.kind is not EditKind.SERIALIZE_INPUTS
        or e.communication is not KernelCommunication.LOCAL
        or not any(not s.pdl_safe and e.kernel == s.new for s in kernels)
        for e in edits
    ):
        return "unrelated topology edit with regions"
    return None


class _Decision:
    """Accumulate the strongest action, its reasons and exactly the validated edits."""

    def __init__(self, inventory):
        self.inventory = inventory
        self.action = GraphAction.KEEP
        self.reasons = []
        self.kernels, self.ops, self.edits = [], [], []
        self.covered = set()

    def vote(self, action, reason):
        if ORDER.index(action) > ORDER.index(self.action):
            self.action = action
            self.reasons.clear()
        if self.action is action:
            self.reasons.append(reason)

    def refuse(self, reason):
        self.vote(GraphAction.RECAPTURE, reason)

    def verify_launches(self, kernels):
        for name in {s.old.name for s in kernels if s.verified_launches is not None}:
            n = self.inventory.kernel_nodes.get(name, 0)
            if n:
                launches = self.inventory.kernel_launches.get(name, ())
                reason = launch_coverage_error(kernels, name, launches)
                if reason or len(launches) != n:
                    self.refuse(reason or f"{name}: incomplete inventory")

    def kernel(self, swap):
        inv, name, new = self.inventory, swap.old.name, swap.new.name
        n = inv.kernel_nodes.get(name, 0)
        if swap.verified_launches is not None:
            n = sum(
                func == swap.old.func for func, _ in inv.kernel_launches.get(name, ())
            )
        if not n:
            return self.vote(GraphAction.KEEP, f"no graph launches {name}")
        if swap.mismatches:
            return self.refuse(
                f"{new}: repointed nodes compute differently from its own launch at "
                + ", ".join(swap.mismatches)
            )
        if swap.launch is None and not swap.launcher_unchanged:
            return self.refuse(
                f"{new}: its host launcher may pick another launch configuration"
            )
        self.kernels.append(swap)
        if swap.canary_verified:
            self.covered.update(swap.covered_functions)
        edges = inv.pdl_in_edges.get(name, 0)
        if swap.pdl_safe or not edges:
            return self.vote(GraphAction.PATCH, f"{n} nodes of {name} -> {new}")
        if swap.communication is KernelCommunication.COLLECTIVE:
            return self.refuse("cannot edit collective PDL edges")
        self.edits.append(
            TopologyEdit(
                kind=EditKind.SERIALIZE_INPUTS,
                kernel=swap.new,
                communication=swap.communication,
            )
        )
        self.serialize(new, edges)

    def serialize(self, name, edges):
        self.vote(
            GraphAction.REINSTANTIATE,
            f"{name} is not PDL-safe; {edges} programmatic in-edges become full dependencies",
        )

    def stage_error(self, swap, n, isolated, paths):
        inv, name = self.inventory, swap.op
        signatures = inv.stage_signatures.get(name, ())
        reason = inv.stage_errors.get(name) or swap.stage_refusal(signatures)
        if not isolated:
            return "stage relaunch requires an isolated edit"
        if set(paths) - set(swap.covered_kernel_paths):
            return "kernel edit outside verified stage"
        if n != len(signatures):
            return "incomplete stage inventory"
        return reason

    def operator(self, swap, isolated, paths):
        inv, name = self.inventory, swap.op
        if name in inv.op_errors:
            return self.refuse(f"op {name}: {inv.op_errors[name]}")
        n = inv.op_sites.get(name, 0)
        if swap.expected_sites is not None and (
            not swap.canary_verified or not n or n != swap.expected_sites
        ):
            return self.refuse(f"op {name}: incomplete verified sites")
        if swap.stage_launches is not None:
            if reason := self.stage_error(swap, n, isolated, paths):
                return self.refuse(f"stage {name}: {reason}")
        if not n:
            return self.vote(GraphAction.KEEP, f"no graph recorded op {name}")
        if swap.mismatches:
            return self.refuse(
                f"op {name}: relaunched nodes compute differently at "
                + ", ".join(swap.mismatches)
            )
        self.ops.append(swap)
        if swap.canary_verified:
            self.covered.update(swap.covered_functions)
        edges = inv.op_pdl_in_edges.get(name, 0)
        if edges and not swap.pdl_safe:
            self.serialize(f"op {name}", edges)
        else:
            self.vote(GraphAction.PATCH, f"{n} recorded sites of op {name}")

    def regions(self, regions, kernels, paths):
        if kernels:
            reason = mixed_region_error(kernels, regions, self.edits)
            if reason or len(self.kernels) != len(kernels):
                self.refuse(reason or "missing mixed kernel launch")
            targets = {s.old.func for s in kernels}
            for region in regions:
                funcs = self.inventory.region_kernel_funcs.get(region.region)
                if funcs is None or targets.intersection(funcs):
                    self.refuse(
                        f"region {region.region}: cannot rule out kernel overlap"
                    )
        covered = {p for s in (*regions, *self.kernels) for p in s.covered_kernel_paths}
        if set(paths) - covered:
            self.refuse("kernel edit outside verified swaps")
        for swap in regions:
            name = swap.region
            signatures = self.inventory.region_signatures.get(name, ())
            reason = self.inventory.region_errors.get(name) or swap.refusal(signatures)
            if reason:
                self.refuse(f"region {name}: {reason}")
            else:
                self.covered.update(swap.covered_functions)
                self.vote(
                    GraphAction.REINSTANTIATE,
                    f"{len(signatures)} sites of region {name}",
                )

    def finish(self, plan, swaps, regions):
        for fn in plan.functions:
            if Stage.GRAPHS in fn.stages and fn.function not in self.covered:
                self.refuse(f"{fn.function} ran while graphs were captured")
        modules = tuple(sorted({m for s in swaps for m in s.source_modules}))
        if modules or self.kernels or self.ops or regions or self.edits:
            for reason in self.inventory.unpatchable:
                self.refuse(reason)
        reasons = tuple(self.reasons) or ("no changed code ran in a captured graph",)
        if self.action is GraphAction.RECAPTURE:
            return GraphPlan(action=self.action, reasons=reasons)
        return GraphPlan(
            action=self.action,
            reasons=reasons,
            swaps=tuple(self.kernels),
            op_swaps=tuple(self.ops),
            region_swaps=tuple(regions),
            edits=tuple(self.edits),
            source_modules=modules,
        )


def plan_graph_update(
    *,
    plan: Plan,
    inventory: GraphInventory,
    swaps: Optional[Sequence[GraphSwap]] = None,
    edits: Sequence[TopologyEdit] = (),
) -> GraphPlan:
    """The graph action for ``plan`` on one rank; the commit runs it on every rank in the same step."""
    if plan.level is not Level.MODEL_FORWARD:
        # Runtime and swap-only edits never ran under a captured forward; restarts never reach the ranks.
        return GraphPlan(
            action=GraphAction.KEEP, reasons=(f"level {plan.level.value}",)
        )

    for change in (*(swaps or ()), *edits):
        if reason := communication_error(change):
            return GraphPlan(action=GraphAction.RECAPTURE, reasons=(reason,))
    decision = _Decision(inventory)
    if Stage.BACKENDS in plan.rerun:
        decision.refuse(
            "attention backends are rebuilt; graphs read the old backends' buffers"
        )
    for edit in edits:
        name = edit.kernel.name
        n = inventory.kernel_nodes.get(name, 0)
        if not n:
            decision.vote(GraphAction.KEEP, f"no graph launches {name}")
        else:
            decision.edits.append(edit)
            decision.vote(
                GraphAction.REINSTANTIATE, f"{edit.kind.value} on {n} nodes of {name}"
            )
    if plan.kernel_paths and swaps is None:
        decision.refuse("the kernel adapter cannot map its builds to graph swaps")
    kernels, ops, regions = split_swaps(swaps or ())
    decision.verify_launches(kernels)
    for swap in kernels:
        decision.kernel(swap)
    if len({s.op for s in ops}) != len(ops):
        decision.refuse("duplicate op edits")
    isolated = not (kernels or edits or regions) and len(ops) == 1
    for swap in ops:
        decision.operator(swap, isolated, plan.kernel_paths)
    if regions:
        if edits or ops or len({s.region for s in regions}) != len(regions):
            decision.refuse("mixed or duplicate region edits")
        decision.regions(regions, kernels, plan.kernel_paths)
    return decision.finish(plan, swaps or (), regions)
