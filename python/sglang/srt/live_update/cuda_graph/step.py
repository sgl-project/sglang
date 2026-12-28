"""Local graph lifecycle: adapter coverage, planning, rollback history and build release.

The caller coordinates peers via rank.py. Only RECAPTURE releases the old graphs
and reruns Stage.GRAPHS; that path is owned by stages.rebuild, not GraphStep.
"""

from __future__ import annotations

import collections
import gc
from typing import (
    TYPE_CHECKING,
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
from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    GraphDispatchRefused,
    GraphPlan,
    GraphRollbackError,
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
from sglang.srt.live_update.kernels import KernelAdapter, KernelBuild
from sglang.srt.live_update.plan import Plan
from sglang.srt.live_update.recorder import Stage
from sglang.srt.live_update.scheduler import RankScheduler

if TYPE_CHECKING:
    from sglang.srt.live_update.cuda_graph.capture import ReplayCheck
    from sglang.srt.live_update.cuda_graph.updater import CudaGraphUpdater, GraphReceipt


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


def _adapter_swaps(jobs, group) -> Optional[list[GraphSwap]]:
    """Run the preflighted adapters and bind each replacement to its old modules."""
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
    """Own the local plan and rollback history. No method initiates a rank vote."""

    def __init__(
        self,
        updater: Optional[CudaGraphUpdater] = None,
        *,
        global_refs_fn: Optional[Callable[[], collections.Counter]] = None,
        global_unpatchable_fn: Optional[Callable[[], tuple[str, ...]]] = None,
    ):
        if updater is None:
            # The updater's probes use rank coordination. Keep the import out of module initialization.
            from sglang.srt.live_update.cuda_graph.updater import CudaGraphUpdater

            updater = CudaGraphUpdater()
        self.updater = updater
        self._global_refs_fn = global_refs_fn
        self._global_unpatchable_fn = global_unpatchable_fn
        self.graph_plan: Optional[GraphPlan] = None
        self.rollback_error: Optional[str] = None
        self._receipts: list[GraphReceipt] = []
        self.has_retired_graph_edits = False
        self._restore_bindings: dict[int, Callable[[], None]] = {}

    @property
    def receipts(self) -> tuple[GraphReceipt, ...]:
        """Read-only view of unretired receipts on this step."""
        return tuple(self._receipts)

    def decide(
        self,
        *,
        plan: Plan,
        swaps: Optional[Sequence[GraphSwap]] = None,
        edits: Sequence[TopologyEdit] = (),
        verified_unused_modules: Sequence[int] = (),
    ) -> GraphPlan:
        """This rank's graph action for ``plan``, before anything changes."""
        self.graph_plan = self.updater.plan(
            plan=plan,
            swaps=swaps,
            edits=edits,
            verified_unused_modules=verified_unused_modules,
        )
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

    def record_recapture(
        self, graphs: int, nodes: int, elapsed_ms: float, restore: Callable[[], None]
    ) -> GraphReceipt:
        """Keep the inverse rebuild, not the released runner or its graph handles."""
        from sglang.srt.live_update.cuda_graph.updater import GraphReceipt

        receipt = GraphReceipt(
            action=GraphAction.RECAPTURE,
            graphs=graphs,
            nodes=nodes,
            apply_ms=elapsed_ms,
        )
        self._restore_bindings[id(receipt)] = restore
        self._receipts.append(receipt)
        return receipt

    def commit_prepared(
        self,
        decision: GraphPlan,
        *,
        op_impls: Mapping[str, Callable],
        owners: Sequence[object],
        activate: Optional[Callable] = None,
        restore: Optional[Callable] = None,
    ) -> GraphReceipt:
        """Bind eager and graph changes to one receipt, including peer compensation."""
        if decision is not self.graph_plan or self.rollback_error:
            raise GraphUpdateRefused("stale operator decision")
        if decision.action not in (GraphAction.PATCH, GraphAction.REINSTANTIATE):
            raise GraphUpdateRefused("operator requires full recapture")
        if (activate is None) != (restore is None):
            raise GraphUpdateRefused("missing inverse binding")
        if activate is not None:
            activate()  # Providers must switch atomically or leave the old binding.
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
            self.rollback_error = f"eager rollback failed: {exc}"
            self.graph_plan = GraphPlan(
                action=GraphAction.RECAPTURE, reasons=(self.rollback_error,)
            )
            raise GraphRollbackError(self.rollback_error) from exc

    def is_latest(self, receipt: GraphReceipt) -> bool:
        """Never compensate an earlier transaction by undoing a later one."""
        return bool(self._receipts) and self._receipts[-1] is receipt

    @property
    def undo_requires_recapture(self) -> bool:
        return bool(
            self._receipts
            and self._receipts[-1].action is GraphAction.RECAPTURE
            and self._receipts[-1].graphs
        )

    def undo(
        self,
        *,
        expected: Optional[GraphReceipt] = None,
        recapture: bool = False,
    ) -> GraphReceipt:
        if expected is not None and not self.is_latest(expected):
            raise GraphUpdateRefused("operator undo is not at the top of the stack")
        # A single-rank compensation must never enter collective forwards.
        if recapture != self.undo_requires_recapture:
            raise GraphUpdateRefused("decode recapture undo requires rank agreement")
        receipt = self._receipts[-1]
        if recapture:
            self._restore_bindings[id(receipt)]()
        else:
            self.updater.undo(receipt)
        self._receipts.pop()
        restore = self._restore_bindings.pop(id(receipt), None)
        if restore is not None and not recapture:
            self._restore(restore)
        return receipt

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
            if receipt.action in (GraphAction.PATCH, GraphAction.REINSTANTIATE):
                # The RPC cannot reconstruct arbitrary permanent graph-only edits.
                self.has_retired_graph_edits = True
            self._restore_bindings.pop(id(receipt), None)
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
        reasons = (
            self._global_unpatchable_fn()
            if self._global_unpatchable_fn is not None
            else self.updater.registry.unpatchable()
        )
        if reasons:
            raise GraphUpdateRefused("; ".join(reasons))
        gc.collect()  # discard graphs held only by garbage before scanning templates
        modules = collections.defaultdict(collections.Counter)
        refs = (
            self._global_refs_fn()
            if self._global_refs_fn is not None
            else self.references()
        )
        for func, n in refs.items():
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
