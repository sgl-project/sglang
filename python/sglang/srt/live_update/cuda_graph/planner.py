"""Pure rank-local votes. No CUDA calls or launcher execution."""

from functools import singledispatch

from sglang.srt.live_update.cuda_graph.spec import (
    ORDER,
    GraphAction,
    GraphPlan,
    GraphUpdateRefused,
    KernelCommunication,
    KernelSwap,
    OpSwap,
    communication_error,
)
from sglang.srt.live_update.plan import Level
from sglang.srt.live_update.recorder import Stage


@singledispatch
def vote(change, inventory):
    raise GraphUpdateRefused("unsupported graph change")


@vote.register
def _(change: KernelSwap, inventory):
    name = change.old.name
    if not change.old.func or not change.new.func or not change.launcher_unchanged:
        raise GraphUpdateRefused(f"{name}: missing handle or changed launch")
    launches = inventory.kernel_launches.get(name, ())
    if not launches:
        return GraphAction.KEEP
    for func, launch in launches:
        if func != change.old.func or (
            change.verified_launches is not None
            and launch not in change.verified_launches
        ):
            raise GraphUpdateRefused(f"{name}: uncovered specialization")
    if inventory.pdl_in_edges.get(name) and not change.pdl_safe:
        return GraphAction.REINSTANTIATE
    return GraphAction.PATCH


@vote.register
def _(change: OpSwap, inventory):
    n = inventory.op_sites.get(change.op, 0)
    if change.communication is not KernelCommunication.LOCAL:
        raise GraphUpdateRefused("operator relaunch requires local communication")
    if (
        change.op in inventory.op_errors
        or not n
        or change.expected_sites not in (None, n)
    ):
        raise GraphUpdateRefused(
            f"{change.op}: missing or incomplete operator recording"
        )
    return GraphAction.REINSTANTIATE


def plan_graph_update(*, plan, inventory, swaps=None, verified_unused_modules=()):
    if plan.level is not Level.MODEL_FORWARD:
        return GraphPlan(action=GraphAction.KEEP, templates=inventory.templates)
    try:
        if Stage.BACKENDS in plan.rerun:
            raise GraphUpdateRefused("backend buffers will be rebuilt")
        if plan.kernel_paths and not swaps and not verified_unused_modules:
            raise GraphUpdateRefused("missing kernel mapping")
        if len(plan.kernel_paths) > 1 and not set(plan.kernel_paths).issubset(
            path for change in swaps or () for path in change.covered_kernel_paths
        ):
            raise GraphUpdateRefused("incomplete source coverage")
        if inventory.unpatchable:
            raise GraphUpdateRefused("; ".join(inventory.unpatchable))
        kernels, ops = {}, {}
        votes = [GraphAction.KEEP]
        covered, modules = set(), set(verified_unused_modules)
        for change in swaps or ():
            if reason := communication_error(change):
                raise GraphUpdateRefused(reason)
            action = vote(change, inventory)
            modules.update(change.source_modules)
            if action is GraphAction.KEEP:
                continue
            if isinstance(change, KernelSwap):
                target, key = kernels, change.old.func
            else:
                target, key = ops, change.op
            if key in target:
                raise GraphUpdateRefused("overlapping graph edits")
            target[key] = change
            covered.update(change.covered_functions)
            votes.append(action)
        if kernels and ops:
            raise GraphUpdateRefused(
                "mixed kernel and operator edits require separate coverage"
            )
        for fn in plan.functions:
            if Stage.GRAPHS in fn.stages and fn.function not in covered:
                raise GraphUpdateRefused(f"{fn.function} ran during graph capture")
        return GraphPlan(
            action=max(votes, key=ORDER.index),
            swaps=tuple(kernels.values()),
            op_swaps=tuple(ops.values()),
            source_modules=tuple(sorted(modules)),
            templates=inventory.templates,
        )
    except GraphUpdateRefused as exc:
        return GraphPlan(action=GraphAction.RECAPTURE, reasons=(str(exc),))
