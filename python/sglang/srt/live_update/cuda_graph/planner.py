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
    KernelSwap,
    Launch,
    OpSwap,
    TopologyEdit,
    is_collective,
    is_unpatchable_collective,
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


def plan_graph_update(
    *,
    plan: Plan,
    inventory: GraphInventory,
    swaps: Optional[Sequence[GraphSwap]] = None,
    edits: Sequence[TopologyEdit] = (),
    compact: bool = False,
) -> GraphPlan:
    """The graph action for ``plan`` on one rank; the commit runs it on every rank in the same step."""
    if plan.level is not Level.MODEL_FORWARD:
        # Runtime and swap-only edits never ran under a captured forward; restarts never reach the ranks.
        return GraphPlan(
            action=GraphAction.KEEP, reasons=(f"level {plan.level.value}",)
        )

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
        elif is_collective(name):
            votes.append(
                (
                    GraphAction.RECAPTURE,
                    f"{name} is a collective kernel: every rank must change it together",
                )
            )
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
            if is_unpatchable_collective(swap.old.name) or is_unpatchable_collective(
                swap.new.name
            ):
                votes.append(
                    (
                        GraphAction.RECAPTURE,
                        f"{swap.old.name} -> {swap.new.name} is an external/proxy collective kernel and must recapture",
                    )
                )
                continue
            if (is_collective(swap.old.name) or is_collective(swap.new.name)) and not (
                swap.collective_verified and swap.canary_verified
            ):
                votes.append(
                    (
                        GraphAction.RECAPTURE,
                        f"{swap.old.name} -> {swap.new.name} is a collective kernel: every rank must "
                        "verify and change it together",
                    )
                )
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
                # The new kernel may read its input before the producer finishes: make the edges full ones.
                kept_edits.append(
                    TopologyEdit(kind=EditKind.SERIALIZE_INPUTS, kernel=swap.new)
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
        # A second edit could refer to a node that the splice deletes. Keep v1 transactions disjoint.
        if (
            kernels
            or edits
            or op_swaps
            or len({s.region for s in region_swaps}) != len(region_swaps)
        ):
            votes.append((GraphAction.RECAPTURE, "mixed or duplicate region edits"))
        covered_paths = {p for s in region_swaps for p in s.covered_kernel_paths}
        if set(plan.kernel_paths) - covered_paths:
            votes.append(
                (GraphAction.RECAPTURE, "kernel edit outside verified regions")
            )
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
        compact=compact and action is GraphAction.PATCH,
        source_modules=modules,
    )
