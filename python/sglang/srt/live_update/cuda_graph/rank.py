"""How the live-update steps of one TP rank use the CUDA graph module.

``RankUpdater`` (manager.py) owns one ``GraphStep`` and calls it around the existing stage helpers:

    SWAP_AND_FLUSH      gp = graphs.decide(plan=plan, swaps=graph_swaps(adapters, previous, builds))
                        gp = graphs.agree(all_gather(gp))
                        baseline = stages.teardown_before_swap(
                            scheduler=s, invalidate_archive=plan.invalidate_graph_archive,
                            release_graphs=gp.release_graphs)
                        swap.apply(...); previous = adapter.activate(builds); resets.run_resets(); s.flush_cache()
    REBUILD_AND_VERIFY  stages.rebuild(scheduler=s, rerun=graphs.stage_rerun(plan), baseline_signature=baseline)
                        graphs.rebuild(scheduler=s, previous_builds=previous, op_impls=launchers)
    FINALIZE            after every rank verified the commit, while ingress is still closed:
                        result = graphs.finalize(adapters=adapters, loaded=loaded, active=active, keep=1)
                        # The parent must warm-restart the group if any rank reports restart_reasons.
    UNDO                graphs.undo() when the graphs were never released; after RECAPTURE the ranks
                        warm-restart from the old tree, as before

Only RECAPTURE runs collectives (capture warms up with TP barriers), so it must be unanimous; PATCH, REINSTANTIATE
and KEEP touch only local graphs, and each rank may apply its own.
"""

from __future__ import annotations

import collections
import gc
import logging
from typing import (
    Callable,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    TypeVar,
    runtime_checkable,
)

import msgspec
import torch

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.probe import ReplayCheck
from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    GraphDispatchRefused,
    GraphPlan,
    GraphSwap,
    GraphUpdateRefused,
    KernelCommunication,
    KernelRef,
    KernelSwap,
    OpSwap,
    RegionSwap,
    TopologyEdit,
    communication_error,
)
from sglang.srt.live_update.cuda_graph.updater import CudaGraphUpdater, GraphReceipt
from sglang.srt.live_update.kernels import KernelAdapter, KernelBuild
from sglang.srt.live_update.plan import Plan
from sglang.srt.live_update.recorder import Stage
from sglang.srt.live_update.scheduler import RankScheduler


@runtime_checkable
class GraphAwareKernelAdapter(Protocol):
    """Optional for a KernelAdapter: describe a build switch on captured graphs."""

    def graph_communication(self, build: KernelBuild) -> KernelCommunication:
        """Metadata only, before any probe. Return UNKNOWN for mixed or unresolved dispatch."""

    def graph_swaps(
        self,
        previous: Sequence[KernelBuild],
        builds: Sequence[KernelBuild],
        *,
        communication: KernelCommunication,
        group=None,
    ) -> Optional[Sequence[GraphSwap]]:
        """Return replacements covering the old builds, or None if coverage is unknown.

        Pass communication to probes and swaps. Use only coordinated probes and
        canaries for collectives, in the same order on all participating ranks.
        Verify op and region launchers before planning and supply them separately
        to rebuild(op_impls=...). Only verified swaps may cover changed wrappers.
        """


@runtime_checkable
class ReleasableKernelAdapter(Protocol):
    """Optional for a KernelAdapter: name one loaded function of each build, so the CUDA graph step can tell
    whether a captured graph can still launch code of its module before ``KernelAdapter.release`` unloads it."""

    def graph_kernels(self, builds: Sequence[KernelBuild]) -> list[KernelRef]:
        """Look up a loaded CUfunction per module without running any launcher."""


T = TypeVar("T")


def _owns(adapter: KernelAdapter, build: KernelBuild) -> bool:
    # A baseline has no path, and a staged .so path is not necessarily a source path.
    return adapter.family == build.family if build.family else adapter.owns(build.path)


def _graph_inputs(adapters, previous, builds):
    """Resolve metadata for the whole transaction before entering any adapter's probes."""
    if any(sum(_owns(a, b) for a in adapters) != 1 for b in (*previous, *builds)):
        return None
    jobs = []
    for adapter in adapters:
        mine = [b for b in builds if _owns(adapter, b)]
        old = [b for b in previous if _owns(adapter, b)]
        if not mine and not old:
            continue
        if not mine or not old or not isinstance(adapter, GraphAwareKernelAdapter):
            return None
        if not isinstance(adapter, ReleasableKernelAdapter):
            return None
        mode = adapter.graph_communication(old[0])
        if not isinstance(mode, KernelCommunication) or not mode.allows(old[0].name):
            return None
        if any(
            adapter.graph_communication(b) is not mode or not mode.allows(b.name)
            for b in (*old[1:], *mine)
        ):
            return None
        modules = set()
        for build in old:
            refs = adapter.graph_kernels([build])
            if not refs or any(
                not ref.func or not mode.allows(ref.name) for ref in refs
            ):
                return None
            modules.update(driver.func_module(ref.func) for ref in refs)
        jobs.append((adapter, old, mine, mode, modules))
    return jobs


def graph_swaps(
    adapters: Sequence[KernelAdapter],
    previous: Sequence[KernelBuild],
    builds: Sequence[KernelBuild],
    *,
    group=None,
) -> Optional[list[GraphSwap]]:
    """All ranks in group must enter before any adapter may warm up a collective."""
    try:
        jobs = _graph_inputs(adapters, previous, builds)
    except Exception:
        # Adapter metadata is external code. A local exception must not strand
        # the other ranks in the preflight vote.
        logging.getLogger(__name__).exception("Cannot determine graph communication")
        jobs = None
    world = (
        torch.distributed.get_world_size(group)
        if torch.distributed.is_initialized()
        else 1
    )
    if world > 1:
        # Even a failed rank votes, before peers can enter a different probe path.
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
        gathered = [None] * world
        torch.distributed.all_gather_object(gathered, signature, group=group)
        if any(other != signature for other in gathered):
            return None
    if jobs is None:
        return None
    # Run at most one collective adapter, before any local probe can fail.
    jobs.sort(key=lambda job: job[3] is not KernelCommunication.COLLECTIVE)
    if jobs and jobs[0][3] is KernelCommunication.COLLECTIVE:
        if world < 2 or (
            len(jobs) > 1 and jobs[1][3] is KernelCommunication.COLLECTIVE
        ):
            return None
    swaps: list[GraphSwap] = []
    for adapter, old, mine, mode, modules in jobs:
        try:
            found = adapter.graph_swaps(old, mine, communication=mode, group=group)
        except GraphUpdateRefused:
            return None
        if not found:
            return None
        for swap in found:
            if isinstance(swap, KernelSwap):
                if (
                    not swap.old.func
                    or not swap.new.func
                    or driver.func_module(swap.old.func) not in modules
                ):
                    return None
            elif isinstance(swap, OpSwap):
                if not swap.canary_verified or swap.mismatches:
                    return None
            elif isinstance(swap, RegionSwap):
                if swap.schedule_only or not swap.verified or swap.mismatches:
                    return None
            else:
                return None
            if swap.communication is not mode or communication_error(swap):
                return None
            swaps.append(
                msgspec.structs.replace(swap, source_modules=tuple(sorted(modules)))
            )
    return swaps


class FinalizeResult(msgspec.Struct, frozen=True, kw_only=True):
    """Rank-local inventory after cleanup. None means at least one size was unknown."""

    retired: int
    pending: int
    released: tuple[KernelBuild, ...]
    remaining: tuple[KernelBuild, ...]
    loaded_bytes: Optional[int]
    restart_reasons: tuple[str, ...]


def _check_limit(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


class GraphStep:
    def __init__(self, updater: Optional[CudaGraphUpdater] = None):
        self.updater = updater or CudaGraphUpdater()
        self.graph_plan: Optional[GraphPlan] = None
        self._receipts: list[GraphReceipt] = []

    def decide(
        self,
        *,
        plan: Plan,
        swaps: Optional[Sequence[GraphSwap]] = None,
        edits: Sequence[TopologyEdit] = (),
        compact: bool = False,
    ) -> GraphPlan:
        """This rank's graph action for ``plan``, before anything changes."""
        self.graph_plan = self.updater.plan(
            plan=plan,
            swaps=swaps,
            edits=edits,
            compact=compact,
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
        replay_checks: Optional[Mapping[torch.cuda.CUDAGraph, ReplayCheck]] = None,
        previous_builds: Sequence[KernelBuild] = (),
    ) -> GraphReceipt:
        """Optionally compare every affected graph with eager before accepting the transaction."""
        previous = tuple(previous_builds)
        try:
            receipt = self.updater.apply(
                self.graph_plan, op_impls=op_impls, replay_checks=replay_checks
            )
        except GraphDispatchRefused as exc:
            # Never enter a collective from a single rank. The caller must
            # undo successful peers and agree again before releasing graphs.
            self.graph_plan = GraphPlan(
                action=GraphAction.RECAPTURE, reasons=(str(exc),)
            )
            raise
        receipt.previous_builds = previous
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
        receipt = self._receipts[-1]
        self.updater.undo(receipt)
        return self._receipts.pop()

    @property
    def pending(self) -> int:
        return len(self._receipts)

    def rollback_builds(self) -> set[KernelBuild]:
        return {b for receipt in self._receipts for b in receipt.previous_builds}

    def retire(self, *, keep: int = 0) -> int:
        """Make all but the newest ``keep`` receipts permanent (they can no longer be undone); returns how many."""
        _check_limit("keep", keep)
        n = max(len(self._receipts) - keep, 0)
        for receipt in self._receipts[:n]:
            self.updater.retire(receipt)
        del self._receipts[:n]
        return n

    def finalize(
        self,
        *,
        adapters: Sequence[KernelAdapter],
        loaded: Mapping[KernelBuild, Optional[int]],
        active: Sequence[KernelBuild],
        keep: int = 1,
        max_builds: Optional[int] = None,
        max_bytes: Optional[int] = None,
    ) -> FinalizeResult:
        """Finalize a verified commit on an idle rank. Never trim rollback to fit a budget.

        ``loaded`` is the complete adapter inventory (build -> resident bytes or None),
        including previously deferred releases. Baseline bindings are never unloadable
        and do not count toward the extra-build budget. ``active`` includes eager paths.
        """
        for name, limit in (("max_builds", max_builds), ("max_bytes", max_bytes)):
            if limit is not None:
                _check_limit(name, limit)
        inventory = dict(loaded)
        for size in inventory.values():
            if size is not None:
                _check_limit("build bytes", size)
        # Validate before the irreversible retirement, including the oldest receipt.
        bound = set(active) | self.rollback_builds()
        if any(not b.is_baseline and b not in inventory for b in bound):
            raise ValueError("incomplete loaded build inventory")

        retired = self.retire(keep=keep)
        released = release_builds(self, adapters, list(inventory), active=active)
        for build in released:
            del inventory[build]
        remaining = tuple(b for b in inventory if not b.is_baseline)
        sizes = [
            size
            for b, size in inventory.items()
            if not b.is_baseline and size is not None
        ]
        total = sum(sizes) if len(sizes) == len(remaining) else None
        reasons = []
        if max_builds is not None and len(remaining) > max_builds:
            reasons.append(f"{len(remaining)} loaded builds exceed limit {max_builds}")
        if max_bytes is not None:
            if total is None:
                reasons.append("unknown loaded build size under a byte limit")
            elif total > max_bytes:
                reasons.append(f"{total} loaded bytes exceed limit {max_bytes}")
        return FinalizeResult(
            retired=retired,
            pending=self.pending,
            released=tuple(released),
            remaining=remaining,
            loaded_bytes=total,
            restart_reasons=tuple(reasons),
        )

    def references(self) -> collections.Counter:
        """CUfunction handle -> graph nodes that can still launch it, pending undos included."""
        return self.updater.references(self._receipts)

    def _module_refs(self) -> dict[int, collections.Counter]:
        """One snapshot for the entire release pass, valid only on this idle rank."""
        reasons = self.updater.registry.unpatchable()
        if reasons:
            raise GraphUpdateRefused("; ".join(reasons))
        gc.collect()  # discard graphs held only by garbage before scanning templates
        modules = collections.defaultdict(collections.Counter)
        for func, n in self.references().items():
            modules[driver.func_module(func)][func] += n
        return modules

    def release_blockers(self, kernels: Sequence[KernelRef]) -> tuple[str, ...]:
        """Why the modules ``kernels`` were loaded from cannot be unloaded yet; empty when no registered graph,
        executable shadowed by an installed one, or pending undo can launch any function of those modules."""
        if not kernels or any(not k.func for k in kernels):
            return ("a kernel to release has no CUfunction handle",)
        if self.rollback_builds():
            return ("use finalize to check adapter bindings retained for rollback",)
        try:
            references = self._module_refs()
        except GraphUpdateRefused as exc:
            return (str(exc),)
        held: collections.Counter = collections.Counter()
        for module in {driver.func_module(k.func) for k in kernels}:
            for func, n in references.get(module, {}).items():
                held[driver.func_name(func)] += n
        return tuple(
            f"{n} graph nodes can still launch {name}" for name, n in held.items()
        )

    def release(self, kernels: Sequence[KernelRef], unload: Callable[[], T]) -> T:
        """Run ``unload`` for the modules of ``kernels`` once no captured graph can launch them."""
        reasons = self.release_blockers(kernels)
        if reasons:
            raise GraphUpdateRefused("; ".join(reasons))
        return _unload(unload)


def _unload(unload: Callable[[], T]) -> T:
    torch.cuda.synchronize()  # replays in flight may still run the module's kernels
    try:
        return unload()
    finally:
        driver.forget_functions()


def release_builds(
    step: GraphStep,
    adapters: Sequence[KernelAdapter],
    builds: Sequence[KernelBuild],
    *,
    active: Sequence[KernelBuild] = (),
) -> list[KernelBuild]:
    """Release only independently owned libraries. Retry deferred builds on a later FINALIZE."""
    pinned = set(active) | step.rollback_builds()
    candidates = dict.fromkeys(
        b for b in builds if not b.is_baseline and b not in pinned
    )
    if not candidates:
        return []

    # Snapshot every handle before the first unload. A build may share a .so
    # or a CUmodule with an eager-only binding that graph references cannot see.
    inventory = set(builds) | pinned
    paths = collections.Counter(b.path for b in inventory if b.path)
    modules, owners = {}, {}
    for b in inventory:
        matches = [a for a in adapters if _owns(a, b)]
        if len(matches) != 1 or not isinstance(matches[0], ReleasableKernelAdapter):
            continue
        try:
            refs = matches[0].graph_kernels([b])
        except GraphUpdateRefused:
            continue
        if not refs or any(not ref.func for ref in refs):
            continue
        modules[b] = {driver.func_module(ref.func) for ref in refs}
        owners[b] = matches[0]
    # An unidentified pinned module might alias a candidate under another name.
    if not modules or any(b not in modules for b in pinned):
        return []
    shared = collections.Counter(m for group in modules.values() for m in group)
    try:
        held = step._module_refs()
    except GraphUpdateRefused:
        return []
    released = []
    for b in candidates:
        if b not in modules or not b.path or paths[b.path] != 1:
            continue
        if any(shared[m] != 1 or m in held for m in modules[b]):
            continue
        try:
            result = _unload(lambda b=b: owners[b].release([b]))
        except GraphUpdateRefused:
            continue
        if result:
            if result != [b]:
                raise RuntimeError("adapter reported an unexpected released build")
            released.append(b)
    return released
