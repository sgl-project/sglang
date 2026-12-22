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
    OpSwap,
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
    votes: list[tuple[GraphAction, str]] = []
    if Stage.BACKENDS in plan.rerun:
        votes.append(
            (
                GraphAction.RECAPTURE,
                "attention backends are rebuilt; graphs read the old backends' buffers",
            )
        )

    kept_swaps: list[KernelSwap] = []
    kept_op_swaps: list[OpSwap] = []
    kept_edits: list[TopologyEdit] = []
    verified_covered: set[str] = set()
    for edit in edits:
        name = edit.kernel.name
        n = inventory.kernel_nodes.get(name, 0)
        if n == 0:
            votes.append((GraphAction.KEEP, f"no graph launches {name}"))
        else:
            kept_edits.append(edit)
            votes.append(
                (GraphAction.REINSTANTIATE, f"{edit.kind.value} on {n} nodes of {name}")
            )
    if plan.kernel_paths and swaps is None:
        votes.append(
            (
                GraphAction.RECAPTURE,
                "the kernel adapter cannot map its builds to graph swaps",
            )
        )
    kernels, op_swaps, region_swaps = split_swaps(swaps or ())
    if kernels:
        for name in {s.old.name for s in kernels if s.verified_launches is not None}:
            n = inventory.kernel_nodes.get(name, 0)
            if n:
                launches = inventory.kernel_launches.get(name, ())
                reason = launch_coverage_error(kernels, name, launches)
                if reason or len(launches) != n:
                    votes.append(
                        (
                            GraphAction.RECAPTURE,
                            reason or f"{name}: incomplete inventory",
                        )
                    )
        for swap in kernels:
            n = inventory.kernel_nodes.get(swap.old.name, 0)
            if swap.verified_launches is not None:
                n = sum(
                    func == swap.old.func
                    for func, _ in inventory.kernel_launches.get(swap.old.name, ())
                )
            if n == 0:
                votes.append((GraphAction.KEEP, f"no graph launches {swap.old.name}"))
                continue
            if swap.mismatches:
                votes.append(
                    (
                        GraphAction.RECAPTURE,
                        f"{swap.new.name}: repointed nodes compute differently from its own launch at "
                        + ", ".join(swap.mismatches),
                    )
                )
                continue
            if swap.launch is None and not swap.launcher_unchanged:
                votes.append(
                    (
                        GraphAction.RECAPTURE,
                        f"{swap.new.name}: its host launcher may pick another launch configuration",
                    )
                )
                continue
            kept_swaps.append(swap)
            if swap.canary_verified:
                verified_covered.update(swap.covered_functions)
            if not swap.pdl_safe and inventory.pdl_in_edges.get(swap.old.name, 0):
                if swap.communication is KernelCommunication.COLLECTIVE:
                    votes.append(
                        (GraphAction.RECAPTURE, "cannot edit collective PDL edges")
                    )
                    continue
                # The new kernel may read its input before the producer finishes: make the edges full ones.
                kept_edits.append(
                    TopologyEdit(
                        kind=EditKind.SERIALIZE_INPUTS,
                        kernel=swap.new,
                        communication=swap.communication,
                    )
                )
                votes.append(
                    (
                        GraphAction.REINSTANTIATE,
                        f"{swap.new.name} is not PDL-safe; {inventory.pdl_in_edges[swap.old.name]} "
                        "programmatic in-edges become full dependencies",
                    )
                )
            else:
                votes.append(
                    (
                        GraphAction.PATCH,
                        f"{n} nodes of {swap.old.name} -> {swap.new.name}",
                    )
                )
    if len({s.op for s in op_swaps}) != len(op_swaps):
        votes.append((GraphAction.RECAPTURE, "duplicate op edits"))
    for op_swap in op_swaps:
        # Neither zero nor a nonzero site count proves coverage after a recording failure.
        if op_swap.op in inventory.op_errors:
            reason = inventory.op_errors[op_swap.op]
            votes.append((GraphAction.RECAPTURE, f"op {op_swap.op}: {reason}"))
            continue
        n = inventory.op_sites.get(op_swap.op, 0)
        if op_swap.expected_sites is not None and (
            not op_swap.canary_verified or not n or n != op_swap.expected_sites
        ):
            votes.append(
                (GraphAction.RECAPTURE, f"op {op_swap.op}: incomplete verified sites")
            )
            continue
        if op_swap.stage_launches is not None:
            signatures = inventory.stage_signatures.get(op_swap.op, ())
            reason = inventory.stage_errors.get(op_swap.op) or op_swap.stage_refusal(
                signatures
            )
            if kernels or edits or region_swaps or len(op_swaps) != 1:
                reason = "stage relaunch requires an isolated edit"
            elif set(plan.kernel_paths) - set(op_swap.covered_kernel_paths):
                reason = "kernel edit outside verified stage"
            elif n != len(signatures):
                reason = "incomplete stage inventory"
            if reason:
                votes.append((GraphAction.RECAPTURE, f"stage {op_swap.op}: {reason}"))
                continue
        if n == 0:
            votes.append((GraphAction.KEEP, f"no graph recorded op {op_swap.op}"))
            continue
        if op_swap.mismatches:
            votes.append(
                (
                    GraphAction.RECAPTURE,
                    f"op {op_swap.op}: relaunched nodes compute differently at "
                    + ", ".join(op_swap.mismatches),
                )
            )
            continue
        kept_op_swaps.append(op_swap)
        if op_swap.canary_verified:
            verified_covered.update(op_swap.covered_functions)
        if not op_swap.pdl_safe and inventory.op_pdl_in_edges.get(op_swap.op, 0):
            votes.append(
                (
                    GraphAction.REINSTANTIATE,
                    f"op {op_swap.op} is not PDL-safe; {inventory.op_pdl_in_edges[op_swap.op]} "
                    "programmatic in-edges become full dependencies",
                )
            )
        else:
            votes.append((GraphAction.PATCH, f"{n} recorded sites of op {op_swap.op}"))
    if region_swaps:
        if (
            edits
            or op_swaps
            or len({s.region for s in region_swaps}) != len(region_swaps)
        ):
            votes.append((GraphAction.RECAPTURE, "mixed or duplicate region edits"))
        if kernels:
            reason = mixed_region_error(kernels, region_swaps, kept_edits)
            if reason or len(kept_swaps) != len(kernels):
                votes.append(
                    (GraphAction.RECAPTURE, reason or "missing mixed kernel launch")
                )
            targets = {s.old.func for s in kernels}
            for region in region_swaps:
                funcs = inventory.region_kernel_funcs.get(region.region)
                if funcs is None or targets.intersection(funcs):
                    votes.append(
                        (
                            GraphAction.RECAPTURE,
                            f"region {region.region}: kernel disjointness not proven",
                        )
                    )
        covered_paths = {p for s in region_swaps for p in s.covered_kernel_paths}
        covered_paths.update(p for s in kept_swaps for p in s.covered_kernel_paths)
        if set(plan.kernel_paths) - covered_paths:
            votes.append((GraphAction.RECAPTURE, "kernel edit outside verified swaps"))
        for swap in region_swaps:
            name = swap.region
            signatures = inventory.region_signatures.get(name, ())
            reason = inventory.region_errors.get(name) or swap.refusal(signatures)
            if reason:
                votes.append((GraphAction.RECAPTURE, f"region {name}: {reason}"))
                continue
            verified_covered.update(swap.covered_functions)
            votes.append(
                (GraphAction.REINSTANTIATE, f"{len(signatures)} sites of region {name}")
            )
    for fn in plan.functions:
        if Stage.GRAPHS in fn.stages and fn.function not in verified_covered:
            votes.append(
                (GraphAction.RECAPTURE, f"{fn.function} ran while graphs were captured")
            )
    modules = tuple(sorted({m for s in swaps or () for m in s.source_modules}))
    if (
        modules or kept_swaps or kept_op_swaps or region_swaps or kept_edits
    ) and inventory.unpatchable:
        votes += [(GraphAction.RECAPTURE, r) for r in inventory.unpatchable]
    if not votes:
        votes.append((GraphAction.KEEP, "no changed code ran in a captured graph"))

    action = max((a for a, _ in votes), key=ORDER.index)
    reasons = tuple(r for a, r in votes if a is action)
    if action is GraphAction.RECAPTURE:
        return GraphPlan(action=action, reasons=reasons)
    return GraphPlan(
        action=action,
        reasons=reasons,
        swaps=tuple(kept_swaps),
        op_swaps=tuple(kept_op_swaps),
        region_swaps=tuple(region_swaps),
        edits=tuple(kept_edits),
        source_modules=modules,
    )
