"""One transaction protocol for direct edits, prepared builds, restart and undo."""

from __future__ import annotations

import enum
import math
import os
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Protocol

import msgspec

from sglang.srt.live_update import recorder, stages, swap
from sglang.srt.live_update.capabilities import build_capabilities
from sglang.srt.live_update.kernels import KernelBuild, validate_kernel_builds
from sglang.srt.live_update.plan import FileChange, Level, Plan, evaluate_apply_policy
from sglang.srt.live_update.plan import plan as make_plan
from sglang.srt.live_update.plan import undo_covered
from sglang.srt.live_update.recorder import ProcessRole, StageRecord
from sglang.srt.live_update.source_tree import (
    InvalidSourcePathError,
    SourceRollbackFailedError,
    StaleTreeError,
    _module,
    validate_rel_path,
)


class Phase(str, enum.Enum):
    CHECK = "check"
    PREPARE = "prepare"
    COMMIT = "commit"
    ROLLBACK = "rollback"
    RESTART = "restart"
    STATUS = "status"
    CAPABILITIES = "capabilities"


class EngineState(str, enum.Enum):
    SERVING = "serving"
    PREPARING = "preparing"
    UPDATING = "updating"
    RESTARTING = "restarting"
    UNHEALTHY = "unhealthy"


class RankStep(str, enum.Enum):
    SNAPSHOT = "snapshot"
    QUIESCE = "quiesce"
    ABORT = "abort"
    GRAPH_PLAN = "graph_plan"
    GRAPH_APPLY = "graph_apply"
    GRAPH_UNDO = "graph_undo"
    SWAP_AND_FLUSH = "swap_and_flush"
    REBUILD_AND_VERIFY = "rebuild_and_verify"
    RECOVERY_VOTE = "recovery_vote"
    FAST_UNDO = "fast_undo"
    FINALIZE = "finalize"
    UNDO = "undo"


class RankStepReply(
    msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True
):
    rank: int
    pid: int
    generation: int
    tx_id: str
    step: RankStep
    ok: bool = True
    busy: bool = False
    graph_action: str = ""
    can_stash_graphs: bool = False
    stashed_graph_epoch: str = ""
    free_bytes: int = 0
    refresh_deepgemm: bool = False
    weights_corrupted: bool = False
    error: str = ""
    record: StageRecord | None = None
    previous_kernels: tuple[KernelBuild, ...] = ()


class PreparedUpdate(msgspec.Struct, frozen=True, kw_only=True):
    tx_id: str
    base_digest: str
    candidate_digest: str
    weight_digest: str
    forward_digest: str
    plan: Plan
    loaded_kernels: tuple[str, ...] = ()
    kernel_builds: tuple[KernelBuild, ...] = ()


class LiveUpdateReply(msgspec.Struct, frozen=True, kw_only=True):
    success: bool
    message: str = ""
    tx_id: str = ""
    error_code: str = ""
    tree_digest: str = ""  # of the tree the engine runs after the phase
    plan: Plan | None = None
    status: LiveUpdateStatus | None = None
    capabilities: dict | None = None
    graph_action: str = ""
    seconds: dict[str, float] = {}


class LiveUpdateStatus(msgspec.Struct, frozen=True, kw_only=True):
    tree_digest: str
    enabled: bool = True
    ready: bool = True
    state: EngineState = EngineState.SERVING
    weight_digest: str = ""
    forward_digest: str = ""
    # Live updates since the ranks started; 0 means they run as after a cold start.
    updates: int = 0
    rollback_depth: int = 0
    retained_versions: int = 0
    loaded_kernels: dict[str, str] = {}
    last_error: str = ""


class WorkerSupervisor(Protocol):
    def expected_processes(self): ...
    def collect_records(self, deadline_s): ...
    def run_rank_step(self, tx_id, step, **kwargs): ...
    def warm_restart(self, **kwargs): ...


@dataclass
class _RankTxn:
    id: str
    phase: RankStep = RankStep.QUIESCE
    plan: Plan | None = None
    signature: bytes | None = None
    invariants: dict | None = None
    swaps: list = field(default_factory=list)
    kernels: list = field(default_factory=list)
    reversing: bool = False
    noop: bool = False
    resource_generation: int = 0
    graph_edit: object = None
    graph_payload: tuple | None = None

    def check_bindings(self, resolve):
        for path, report in self.swaps:
            swap.verify_installed(resolve(path), report)

    def undo(self):
        for adapter, previous, _ in reversed(self.kernels):
            adapter.activate(previous)
            adapter.verify(previous)
        for _, report in reversed(self.swaps):
            swap.rollback(report)


def _live_plan(plan):
    return (
        plan
        and plan.level in (Level.RUNTIME, Level.MODEL_FORWARD)
        and evaluate_apply_policy(plan).allowed
    )


class RankUpdater:
    """A rank retains one inverse. A stale barrier can never open a newer gate."""

    def __init__(
        self,
        rank,
        scheduler,
        kernels=(),
        resets=None,
        generation=0,
        snapshot_fn=None,
        *,
        pid=None,
        module_resolver=None,
    ):
        self.rank, self.pid, self._generation = rank, pid or os.getpid(), generation
        self._scheduler = scheduler
        self._snapshot_fn = snapshot_fn or recorder.snapshot
        self._resolve = module_resolver or (lambda path: sys.modules.get(_module(path)))
        self.adapters = {a.family: a for a in kernels}
        self.resets = resets or stages.ResetRegistry()
        self.raw = getattr(scheduler, "scheduler", None)
        if self.raw is not None:
            stages.register_builtin_resets(self.resets, self.raw)
        self._tx = self._last = None

    def _reply(self, tx_id, step, **kwargs):
        return RankStepReply(
            tx_id=tx_id,
            step=step,
            rank=self.rank,
            pid=self.pid,
            generation=self._generation,
            **kwargs,
        )

    def _snapshot(self):
        record = self._snapshot_fn()
        if record is None:
            return None
        return msgspec.structs.replace(
            record, managed_slots=tuple(sorted(self.resets.managed))
        )

    def _quiesce(self, tx_id, plan, restore_epoch):
        if self._tx:
            raise RuntimeError("Transaction already active")
        sc = self._scheduler
        sc.set_live_update_gate(True)
        self._tx = _RankTxn(tx_id)
        if not sc.is_fully_idle():
            return self._reply(
                tx_id, RankStep.QUIESCE, ok=False, busy=True, error="Rank is busy"
            )
        level = plan.level if plan is not None else None
        self._tx.noop = level == Level.SWAP_ONLY
        graph = level == Level.MODEL_FORWARD
        if graph or level == Level.RUNTIME:
            if restore_epoch:
                if (
                    not self._last
                    or self._last.id != restore_epoch
                    or self._last.plan != plan
                ):
                    raise RuntimeError("Lost rank undo journal")
                self._last.check_bindings(self._resolve)
                for adapter, _, builds in self._last.kernels:
                    adapter.verify(builds)
            self._tx.signature = sc.capture_model_signature()
            self._tx.invariants = (
                stages.capture_scheduler_invariants(self.raw) if self.raw else None
            )
        action = ""
        if graph and getattr(sc, "graph_reuse_enabled", lambda: False)():
            if not restore_epoch:
                action = "ready"
            elif self._last.graph_edit and self._last.graph_edit.current(sc.runner):
                action = "undo"
        return self._reply(
            tx_id,
            RankStep.QUIESCE,
            graph_action=action,
            record=self._snapshot(),
            can_stash_graphs=graph
            and not restore_epoch
            and bool(getattr(sc, "can_stash_cuda_graphs", lambda: False)()),
            stashed_graph_epoch=sc.matching_graph_epoch(self._tx.signature)
            if graph and restore_epoch
            else "",
        )

    def _swap(self, tx, old, files, builds):
        validate_kernel_builds(builds)
        families = {family for _, family in tx.plan.kernel_families}
        if {
            b.family for b in builds
        } != families or not families <= self.adapters.keys():
            raise RuntimeError("Missing rank kernel adapter or specialization")
        triton = {b.name: b for b in builds if b.family == "triton.jit"}
        paths = {
            f.function.partition("::")[0] for f in tx.plan.functions
        } | triton.keys()
        for path in sorted(paths):
            module = self._resolve(path)
            if module is None:
                raise RuntimeError(f"Missing live module: {path}")
            if b := triton.get(path):
                self.adapters[b.family].verify_baseline(module, old[path], b.symbols)
            if tx.plan.requires_graph_mapping and not tx.graph_edit:
                raise RuntimeError("Missing verified graph edit")
            verified = path if tx.plan.requires_graph_mapping else None
            report = swap.apply(module, old[path], files[path], verified_path=verified)
            tx.swaps.append((path, report))
        for family in sorted(families):
            adapter = self.adapters[family]
            mine = [b for b in builds if b.family == family]
            previous = adapter.activate(mine)
            tx.kernels.append((adapter, previous, mine))
            if {b.name for b in previous} != {b.name for b in mine}:
                raise RuntimeError("Incomplete kernel inverse")
            adapter.verify(mine)

    def _mutate(self, tx, step, plan, old, files, builds, epoch):
        sc = self._scheduler
        if not _live_plan(plan):
            raise RuntimeError("Invalid live plan")
        tx.plan = plan
        tx.reversing = step in (RankStep.UNDO, RankStep.GRAPH_UNDO, RankStep.FAST_UNDO)
        if tx.signature is None:
            raise RuntimeError("Missing pre-mutation rank signature")
        graph = plan.level == Level.MODEL_FORWARD
        reuse = step in (RankStep.GRAPH_APPLY, RankStep.GRAPH_UNDO)
        if not reuse:
            # One peer may have refused a locally valid proposal.
            tx.graph_edit = tx.graph_payload = None
        if graph and not reuse:
            if self._last and self._last.graph_edit:
                self._last.graph_edit.step.retire()
                self._last.graph_edit = None
            self._retire_graphs(tx, epoch)
        elif reuse:
            if not graph or epoch:
                raise RuntimeError("Invalid graph reuse request")
            if plan.invalidate_graph_archive:
                sc.invalidate_cuda_graph_archive()
        if tx.reversing:
            self._undo(tx, step, epoch, reuse, builds)
        else:
            self._swap(tx, old, files, builds)
        tx.resource_generation = self.resets.run_resets(
            graph=graph, slots=plan.reset_slots
        )
        if not sc.flush_cache():
            raise RuntimeError("Scheduler refused cache flush")
        tx.phase = step
        if not tx.reversing or graph and not (epoch or reuse):
            # All ranks vote before any of them starts capturing a new graph.
            if graph and self.raw:
                stages.verify_serving_headroom(self.raw, before_capture=True)
            return {}
        if graph and not reuse:
            baseline = sc.restore_stashed_cuda_graphs(epoch)
            if baseline != tx.signature:
                raise stages.WeightCorruptedError("Stash does not match active model")
        return self._verified(tx)

    def _undo(self, tx, step, epoch, reuse, late_builds):
        # On a rejected commit the inverse is in the open transaction.
        journal = tx if step == RankStep.FAST_UNDO else self._last
        if not journal or journal.plan != tx.plan or epoch and epoch != journal.id:
            raise RuntimeError("Lost rank undo journal")
        if reuse:
            if journal.graph_edit is None:
                raise RuntimeError("Missing graph undo receipt")
            journal.graph_edit.undo(self._scheduler.runner)
        journal.undo()
        if late_builds:
            self.adapters["cuda_jit"].restore_late(late_builds)
        tx.kernels.clear()  # undo verified the old bindings; the candidate is gone.

    def _retire_graphs(self, tx, epoch):
        sc = self._scheduler
        if tx.plan.invalidate_graph_archive:
            sc.invalidate_cuda_graph_archive()
        if not epoch:
            sc.release_cuda_graphs()
        elif tx.reversing:
            sc.release_cuda_graphs(evict_stash=False)
        else:
            sc.stash_cuda_graphs(epoch, tx.signature)

    def _check_scheduler(self, tx):
        if self.raw:
            after = stages.capture_scheduler_invariants(self.raw)
            stages.verify_scheduler_invariants(
                tx.invariants, after, graph_changed=tx.plan.level == Level.MODEL_FORWARD
            )

    def _verified(self, tx):
        if recorder.coverage_lost():
            raise RuntimeError("Live update lost coverage during rebuild")
        # Shared by rebuild and graph-stash restore. Neither path may skip
        # validating the derived state that can survive into the next request.
        if tx.phase == RankStep.REBUILD_AND_VERIFY:
            self.resets.require_verified(tx.resource_generation)
        else:
            self.resets.verify(tx.resource_generation)
        graph = tx.plan.level == Level.MODEL_FORWARD
        self._check_scheduler(tx)
        for adapter, _, builds in tx.kernels:
            adapter.verify(builds)
        if tx.phase != RankStep.REBUILD_AND_VERIFY:
            self._scheduler.verify_model_signature(tx.signature)
        free, refresh = (
            stages.verify_serving_headroom(self.raw)
            if graph and self.raw
            else (0, False)
        )
        tx.phase = RankStep.REBUILD_AND_VERIFY
        return {"free_bytes": free, "refresh_deepgemm": refresh}

    def _finish(self, tx, abort, budget, retire_epoch):
        if abort:
            if tx and tx.plan:
                if tx.reversing or tx.plan.level == Level.MODEL_FORWARD:
                    raise RuntimeError(
                        "Graph teardown or undo requires full group recovery"
                    )
                tx.undo()
                # A peer may have finished SWAP_AND_FLUSH before this rank failed.
                # Never reopen admission with different prefix trees or allocators.
                if not self._scheduler.flush_cache():
                    raise RuntimeError("Cannot restore consistent rank caches")
                generation = self.resets.run_resets(
                    graph=False, slots=tx.plan.reset_slots
                )
                self.resets.verify(generation)
                self._check_scheduler(tx)
                self._scheduler.verify_model_signature(tx.signature)
        else:
            if recorder.coverage_lost():
                raise RuntimeError("Cannot finalize incomplete live update evidence")
            if not tx.noop:
                if tx.phase != RankStep.REBUILD_AND_VERIFY:
                    raise RuntimeError("Finalize without verification")
                self.resets.require_verified(tx.resource_generation)
            if retire_epoch:
                # The coordinator retires the same superseded slot on every rank.
                self._scheduler.evict_stashed_cuda_graphs()
            if budget:
                stages.refresh_deepgemm_budget(budget)
            if self._last and self._last.graph_edit and not tx.reversing:
                self._last.graph_edit.step.retire(keep=int(tx.graph_edit is not None))
            self._last = None if tx.noop or tx.reversing else tx
            if (graph_step := getattr(self._scheduler, "graph_step", None)) is not None:
                from sglang.srt.live_update.cuda_jit_adapter import retire_libraries

                retire_libraries(graph_step, self._last.kernels if self._last else ())
            if tx.plan and tx.plan.reenter_event_loop:
                self._scheduler.request_event_loop_reentry()
        self._tx = None
        self._scheduler.set_live_update_gate(False)

    def _dispatch(self, tx, step, payload):
        if tx.noop:
            raise RuntimeError("Source-only transaction cannot mutate a worker")
        if step == RankStep.RECOVERY_VOTE:
            # The release path has collectives. No rank may start teardown
            # until every peer has finished capture and owns the same stash.
            if (
                tx.phase == RankStep.REBUILD_AND_VERIFY
                and not tx.reversing
                and tx.graph_edit is None
                and tx.plan.level == Level.MODEL_FORWARD
                and self._scheduler.is_fully_idle()
                and self._scheduler.matching_graph_epoch(tx.signature) == tx.id
            ):
                tx.check_bindings(self._resolve)
                tx.phase = step
                return {"stashed_graph_epoch": tx.id}
            return {}
        if step == RankStep.FAST_UNDO and tx.phase == RankStep.RECOVERY_VOTE:
            return self._mutate(tx, step, tx.plan, {}, {}, (), tx.id)
        if step == RankStep.GRAPH_PLAN and tx.phase == RankStep.QUIESCE:
            from sglang.srt.live_update.graph_bridge import prepare

            plan, old, files, builds, _ = payload
            if not (
                plan.level == Level.MODEL_FORWARD
                and _live_plan(plan)
                and self._scheduler.graph_reuse_enabled()
            ):
                raise RuntimeError("Unexpected graph proposal")
            validate_kernel_builds(builds)
            tx.graph_edit = prepare(self._scheduler, plan, old, files, builds)
            tx.phase = step
            if tx.graph_edit:
                tx.graph_payload = payload
                return {"graph_action": tx.graph_edit.decision.action.value}
            return {"graph_action": "recapture"}
        if (
            step == RankStep.GRAPH_APPLY
            and tx.phase == RankStep.GRAPH_PLAN
            and tx.graph_edit
        ):
            # Execute exactly the bytes and builds that this rank voted on.
            accepted, tx.graph_payload = tx.graph_payload, None
            return self._mutate(tx, step, *accepted)
        if tx.phase == RankStep.QUIESCE and step in (
            RankStep.UNDO,
            RankStep.GRAPH_UNDO,
        ):
            return self._mutate(tx, step, *payload)
        if step == RankStep.SWAP_AND_FLUSH and tx.phase in (
            RankStep.QUIESCE,
            RankStep.GRAPH_PLAN,
        ):
            return self._mutate(tx, step, *payload)
        if step == RankStep.REBUILD_AND_VERIFY and tx.phase in (
            RankStep.SWAP_AND_FLUSH,
            RankStep.UNDO,
            RankStep.GRAPH_APPLY,
        ):
            rerun = tx.plan.rerun
            if tx.graph_edit:
                tx.graph_edit.apply(self._scheduler.runner)
                rerun = tx.graph_edit.step.stage_rerun(tx.plan)
            stages.rebuild(self._scheduler, rerun, tx.signature, self.resets)
            tx.phase = step
            return self._verified(tx)
        raise RuntimeError(f"Unexpected {step} after {tx.phase}")

    def handle_step(
        self,
        tx_id,
        step,
        old_files=None,
        files=None,
        plan=None,
        kernel_builds=(),
        stash_epoch="",
        min_free_bytes=0,
    ):
        try:
            if step == RankStep.SNAPSHOT:
                return self._reply(tx_id, step, record=self._snapshot())
            if step == RankStep.QUIESCE:
                return self._quiesce(tx_id, plan, stash_epoch)
            tx = self._tx
            if (tx and tx.id != tx_id) or (not tx and step != RankStep.ABORT):
                raise RuntimeError("Stale rank transaction")
            if step in (RankStep.ABORT, RankStep.FINALIZE):
                self._finish(tx, step == RankStep.ABORT, min_free_bytes, stash_epoch)
                return self._reply(tx_id, step)
            payload = plan, old_files or {}, files or {}, kernel_builds, stash_epoch
            return self._reply(tx_id, step, **self._dispatch(tx, step, payload))
        except Exception as exc:  # noqa: BLE001 - rank error envelope
            corrupted = (
                isinstance(exc, stages.WeightCorruptedError) or recorder.coverage_lost()
            )
            if self._tx and self._tx.signature is not None:
                try:
                    self._scheduler.verify_model_signature(self._tx.signature)
                except Exception:  # noqa: BLE001 - failed proof requires reload
                    corrupted = True
            return self._reply(
                tx_id,
                step,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                weights_corrupted=corrupted,
            )


@dataclass
class _Change:
    prepared: PreparedUpdate
    old: dict
    new: dict
    roster: tuple
    records: list
    epoch: str = ""
    restart: bool = False
    undo_id: str = ""
    impact: set = field(default_factory=set)
    stash: str = ""
    force: bool = False
    finalizing: bool = False


class _Failure(RuntimeError):
    def __init__(self, code, message="", *, corrupt=False):
        super().__init__(message or code)
        self.code, self.corrupt = code, corrupt


# Seconds from request start. Recovery starts a new, bounded clock.
_DEFAULT_S = 120.0
_CAPTURE_S = 900.0
_RESTART_S = 1800.0


def _remaining(end):
    seconds = end - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("Live update deadline expired")
    return seconds


def _inventory(records):
    return tuple(sorted({k for r in records if r.is_rank for k in r.loaded_kernels}))


def _rank_payload(change):
    u = change.prepared
    return dict(
        plan=u.plan,
        old_files=change.old,
        files=change.new,
        kernel_builds=u.kernel_builds,
    )


def _patch(files):
    return {
        validate_rel_path(p): v.encode() if v is not None else None
        for p, v in files.items()
    }


class LiveUpdateManager:
    """One serialized writer. Status and ASGI admission never take the writer lock."""

    def __init__(
        self,
        source_tree,
        supervisor,
        kernels=(),
        backend_certified=False,
        allow_live_runtime=False,
        *,
        text_only=False,
    ):
        self.tree, self.host = source_tree, supervisor
        self.text_only = text_only
        self.adapters = {a.family: a for a in kernels}
        self.flags = {
            "backend_certified": backend_certified,
            "allow_live_runtime": allow_live_runtime,
        }
        self.lock = threading.Lock()
        self.pending = self.previous = None
        self.grants = {}
        self.loaded = {}
        self.launch_delta = {}
        self._preview_digests = None
        self.state, self.error = EngineState.SERVING, ""
        self.updates = 0
        self.launch = self.digest = self.tree.active_digest()
        self.weight = self.tree.weight_producer_digest()
        self.forward = self.tree.forward_digest()

    @property
    def is_unhealthy(self):
        return self.state == EngineState.UNHEALTHY

    def status(self):
        return LiveUpdateStatus(
            tree_digest=self.digest,
            weight_digest=self.weight,
            forward_digest=self.forward,
            state=self.state,
            ready=self.state == EngineState.SERVING,
            updates=self.updates,
            rollback_depth=int(self.previous is not None),
            retained_versions=1 + int(self.previous is not None),
            loaded_kernels=self.loaded.copy(),
            last_error=self.error,
        )

    def _records(self, records):
        result = []
        for r in records:
            if r.is_rank and r.live_entries is not None:
                trusted = self.grants.setdefault(
                    r.rank, r.live_entries.copy() if r.generation == 0 else {}
                )
                allowed = {
                    k: v for k, v in r.live_entries.items() if trusted.get(k) == v
                }
                r = msgspec.structs.replace(r, live_entries=allowed)
            result.append(r)
        return result

    def _snapshot(self, end):
        roster = tuple(self.host.expected_processes())
        records = self._records(self.host.collect_records(deadline_s=_remaining(end)))
        return roster, records

    def _preview(self, files, roster, records, epoch, force=False, impact=None):
        data = _patch(files)
        view = self.tree.stage_for_plan(data, self.digest)
        old = {p: self.tree.read(p) for p in view._patch}
        new = {p: files[p] for p in old}
        changes = [FileChange(path=p, old=old[p], new=new[p]) for p in old]
        # Keep only source-derived hashes. Process evidence and gates remain live.
        key = self.digest, view._patch
        if not self._preview_digests or self._preview_digests[0] != key:
            self._preview_digests = (
                key,
                view.digest(),
                view.weight_producer_digest(),
                view.forward_digest(),
            )
        _, candidate, weight, forward = self._preview_digests
        p = make_plan(
            changes,
            records,
            view,
            tuple(self.adapters.values()),
            roster,
            weight_changed=force or weight != self.weight,
            forward_changed=forward != self.forward,
            base_digest=self.digest,
            capability_epoch=epoch or None,
            text_only=self.text_only,
            _impact=impact,
            **self.flags,
        )
        update = PreparedUpdate(
            tx_id=uuid.uuid4().hex,
            base_digest=self.digest,
            candidate_digest=candidate,
            plan=p,
            weight_digest=weight,
            forward_digest=forward,
            loaded_kernels=_inventory(records),
        )
        return _Change(update, old, new, roster, records, epoch, force=force)

    def _compile(self, change, end):
        update = change.prepared
        if not update.plan.kernel_families:
            return
        view = self.tree.stage_for_plan(_patch(change.new), self.digest)
        builds = []
        for family, adapter in self.adapters.items():
            paths = [
                path for path, name in update.plan.kernel_families if name == family
            ]
            if not paths:
                continue
            extra = {"deadline_s": _remaining(end)} if family == "cuda_jit" else {}
            batch = adapter.prepare(view, paths, update.loaded_kernels, **extra)
            if not batch or any(b.family != family for b in batch):
                raise _Failure("build_failed", f"No verified {family} builds")
            builds.extend(batch)
        validate_kernel_builds(builds)
        view.verify_staged()
        change.prepared = msgspec.structs.replace(update, kernel_builds=tuple(builds))

    def _step(self, change, step, end, **kwargs):
        tx = change.prepared.tx_id
        start = time.monotonic()
        replies = self.host.run_rank_step(
            tx_id=tx, step=step, deadline_s=_remaining(end), **kwargs
        )
        self.seconds[step.value] = time.monotonic() - start
        expected = {
            (i, p, g) for role, i, p, g in change.roster if role == ProcessRole.RANK
        }
        actual = {
            (r.rank, r.pid, r.generation)
            for r in replies
            if r.tx_id == tx and r.step == step
        }
        if not expected or actual != expected or len(replies) != len(expected):
            raise _Failure(
                "quorum_failed", f"Rank roster changed during {step}", corrupt=True
            )
        failed = [
            r for r in replies if r.ok is not True or r.busy or r.weights_corrupted
        ]
        if failed:
            # One busy peer must not hide a binding failure reported by another.
            code = "busy" if all(r.busy for r in failed) else "swap_failed"
            # Before REBUILD, a successful peer has not yet proved that
            # graph teardown and the candidate left shared weights intact.
            uncertain = (
                step
                in (
                    RankStep.SWAP_AND_FLUSH,
                    RankStep.UNDO,
                    RankStep.GRAPH_APPLY,
                    RankStep.GRAPH_UNDO,
                )
                and change.prepared.plan.level == Level.MODEL_FORWARD
                and any(r.ok for r in replies)
            )
            raise _Failure(
                code,
                "; ".join(r.error for r in replies if r.error),
                corrupt=uncertain or any(r.weights_corrupted for r in replies),
            )
        return replies

    def _recheck(self, change, replies, end):
        if tuple(self.host.expected_processes()) != change.roster:
            raise _Failure("stale_prepare")
        fresh = []
        for reply in replies:
            rec = reply.record
            if (
                not rec
                or not rec.is_rank
                or not recorder.has_complete_coverage(rec)
                or (rec.rank, rec.pid, rec.generation)
                != (reply.rank, reply.pid, reply.generation)
            ):
                raise _Failure("refresh", "Invalid quiesced evidence")
            fresh.append(rec)
        records = [r for r in change.records if not r.is_rank] + self._records(fresh)
        old = change.prepared
        if change.undo_id and not change.restart:
            if not undo_covered(
                old.plan, change.old, change.impact, records, change.roster
            ):
                raise _Failure(
                    "stale_history", "Undo no longer covers observed dependencies"
                )
            paths = [
                p for p, family in old.plan.kernel_families if family == "cuda_jit"
            ]
            inventory = _inventory(fresh)
            if paths and inventory != old.loaded_kernels:
                view = self.tree.stage_for_plan(_patch(change.new), self.digest)
                late = self.adapters["cuda_jit"].prepare(
                    view,
                    paths,
                    inventory,
                    deadline_s=_remaining(end),
                    undo_inventory=old.loaded_kernels,
                )
                view.verify_staged()
                change.prepared = msgspec.structs.replace(
                    old, kernel_builds=tuple(late)
                )
            return
        impact = None if change.undo_id else change.impact
        checked = self._preview(
            change.new, change.roster, records, change.epoch, change.force, impact
        ).prepared
        if change.undo_id:
            # A restart discarded the workers' undo journals. Replan the inverse
            # against the new roster, within the original restart's authority.
            if (
                checked.candidate_digest != old.candidate_digest
                or checked.weight_digest != old.weight_digest
                or checked.forward_digest != old.forward_digest
                or not evaluate_apply_policy(checked.plan, allow_fallback=True).allowed
                or (checked.plan.reload_weights and not old.plan.reload_weights)
            ):
                raise _Failure("stale_history", "Restart no longer covers the inverse")
            return
        if checked.plan != old.plan or (
            old.kernel_builds and checked.loaded_kernels != old.loaded_kernels
        ):
            raise _Failure("stale_prepare", "Stage or kernel inventory changed")

    def _graph_vote(self, change, votes, end):
        u = change.prepared
        if change.restart or change.undo_id or u.plan.level != Level.MODEL_FORWARD:
            return ""
        if all(r.graph_action == "ready" for r in votes):
            decisions = self._step(
                change, RankStep.GRAPH_PLAN, end, **_rank_payload(change)
            )
            actions = {r.graph_action for r in decisions}
            if (
                actions == {"keep"}
                and u.kernel_builds
                and all(b.family == "cuda_jit" for b in u.kernel_builds)
                and not u.plan.functions
                and not u.plan.requires_graph_mapping
            ):
                return "keep"
            if actions <= {"patch", "reinstantiate"}:
                return "reinstantiate" if "reinstantiate" in actions else "patch"
        if u.plan.requires_graph_mapping:
            raise _Failure(
                "reject", "No verified graph mapping on every rank. Use warm restart."
            )
        return ""

    def _run_live(self, change, votes, end, graph_action):
        u = change.prepared
        graph = u.plan.level == Level.MODEL_FORWARD
        payload = _rank_payload(change)
        step = RankStep.UNDO if change.undo_id else RankStep.SWAP_AND_FLUSH
        action = "recapture"
        if graph and change.undo_id:
            if all(r.graph_action == "undo" for r in votes):
                step, action = RankStep.GRAPH_UNDO, "undo"
            elif change.stash and all(
                r.stashed_graph_epoch == change.stash for r in votes
            ):
                payload["stash_epoch"] = change.stash
                action = "restore"
        elif graph and graph_action:
            action, step, payload = graph_action, RankStep.GRAPH_APPLY, {}
        elif graph and all(r.can_stash_graphs for r in votes):
            change.stash = payload["stash_epoch"] = u.tx_id
        results = self._step(change, step, end, **payload)
        if not change.undo_id or graph and action == "recapture":
            results = self._step(change, RankStep.REBUILD_AND_VERIFY, end)
        self._finalize(change, end, results, reused=step == RankStep.GRAPH_APPLY)
        if graph:
            return action
        return "undo" if change.undo_id else "keep"

    def _finalize(self, change, end, results=(), *, reused=False):
        # Only FINALIZE replaces the single undo record. ABORT must preserve it.
        retire = ""
        if self.previous and (
            reused or change.prepared.plan.level != Level.MODEL_FORWARD
        ):
            retire = self.previous[0].stash
        budget = (
            min(r.free_bytes for r in results)
            if any(r.refresh_deepgemm for r in results)
            else 0
        )
        change.finalizing = True
        self._step(
            change, RankStep.FINALIZE, end, stash_epoch=retire, min_free_bytes=budget
        )

    def _restart(self, digest, weight, forward, reload, end):
        self.state = EngineState.RESTARTING
        start = time.monotonic()
        self.host.warm_restart(
            tree_digest=digest,
            weight_digest=weight,
            forward_digest=forward,
            reload_weights=reload,
            invalidate_graph_archive=True,
            deadline_s=_remaining(end),
        )
        self.seconds["restart"] = time.monotonic() - start
        self.updates = 0
        self.loaded = {}
        self.pending = self.previous = None

    def _unhealthy(self, exc):
        self.state, self.error = EngineState.UNHEALTHY, str(exc)
        raise _Failure("unhealthy", self.error) from exc

    def _abort(self, change):
        try:
            self._step(change, RankStep.ABORT, time.monotonic() + _DEFAULT_S)
        except Exception as exc:  # noqa: BLE001 - no quorum
            self._unhealthy(exc)

    def _publish(self, files, source, target):
        self.tree.write_bytes(_patch(files), source, expected_digest=target)

    def _restore_rejected(self, change, end):
        votes = self._step(change, RankStep.RECOVERY_VOTE, end)
        if not all(r.stashed_graph_epoch == change.stash for r in votes):
            return False
        results = self._step(change, RankStep.FAST_UNDO, end)
        self._finalize(change, end, results)
        # The single spare slot and its inverse have both been consumed.
        self.pending = self.previous = None
        return True

    def _recover(self, change, exc):
        """Revert disk first. Reuse IPC weights only after affirmative integrity checks."""
        end = time.monotonic() + _RESTART_S
        try:
            self._publish(change.old, change.prepared.candidate_digest, self.digest)
            if change.restart and getattr(exc, "preflight_only", False):
                self._abort(change)
            elif (
                isinstance(exc, TimeoutError)
                or change.restart
                or change.undo_id
                or change.finalizing
                or getattr(exc, "corrupt", False)
                or change.prepared.plan.level == Level.MODEL_FORWARD
            ):
                reload = not isinstance(exc, _Failure) or exc.corrupt
                if (
                    change.stash
                    and not (change.undo_id or change.finalizing or reload)
                    and exc.code == "swap_failed"
                    # A failed capture may have loaded new specializations without an inverse.
                    and not any(
                        b.family == "cuda_jit" for b in change.prepared.kernel_builds
                    )
                ):
                    try:
                        restored = self._restore_rejected(
                            change, min(end, time.monotonic() + _DEFAULT_S)
                        )
                    except Exception as recovery:
                        reload = (
                            True  # A partial restore cannot certify shared weights.
                        )
                        exc = RuntimeError(f"{exc} (fast undo failed: {recovery})")
                    else:
                        if restored:
                            raise _Failure("recovered_via_fast_undo", str(exc))
                self._restart(self.digest, self.weight, self.forward, reload, end)
                raise _Failure("recovered_via_warm_restart", str(exc))
            else:
                self._abort(change)
        except _Failure:
            raise
        except Exception as recovery:  # noqa: BLE001 - recovery failed
            self._unhealthy(recovery)
        raise _Failure("swap_failed", str(exc))

    def _apply(self, change, end):
        u = change.prepared
        self.state = EngineState.UPDATING
        try:
            epoch = "" if change.restart else change.undo_id
            votes = self._step(
                change, RankStep.QUIESCE, end, plan=u.plan, stash_epoch=epoch
            )
            self._recheck(change, votes, end)
            graph_action = self._graph_vote(change, votes, end)
            _remaining(end)
            self._publish(change.new, self.digest, u.candidate_digest)
        except SourceRollbackFailedError as exc:
            self._unhealthy(exc)
        except Exception as exc:
            if getattr(exc, "corrupt", False):
                # A failed probe can damage weights before the source is published.
                # Keep the ranks gated until repair replaces the worker group.
                self._unhealthy(exc)
            self._abort(change)
            if (
                change.undo_id
                and isinstance(exc, _Failure)
                and exc.code == "swap_failed"
            ):
                self._unhealthy(exc)
            raise
        try:
            if change.restart:
                self._restart(
                    u.candidate_digest,
                    u.weight_digest,
                    u.forward_digest,
                    u.plan.reload_weights,
                    end,
                )
                action = "restart"
            elif u.plan.level == Level.SWAP_ONLY:
                self._finalize(change, end)
                action = "noop"
            else:
                action = self._run_live(change, votes, end, graph_action)
        except Exception as exc:  # noqa: BLE001 - restore the last verified tree
            self._recover(change, exc)
        self._record(change)
        return action

    def _record(self, change):
        u = change.prepared
        self.pending = None
        if not change.restart:
            self.updates += -1 if change.undo_id else 1
        if change.undo_id:
            self.previous = None
            self.loaded = self._previous_kernels.copy() if not change.restart else {}
        else:
            for path, source in change.old.items():
                self.launch_delta.setdefault(path, source)
            self._previous_kernels = self.loaded.copy()
            change.records = []
            self.previous = (change, self.weight, self.forward)
        self.loaded.update((b.name, b.digest) for b in u.kernel_builds)
        self.digest, self.weight, self.forward = (
            u.candidate_digest,
            u.weight_digest,
            u.forward_digest,
        )

    def _inverse(self, roster, records):
        if not self.previous:
            raise _Failure("no_rollback_history")
        change, weight, forward = self.previous
        u = change.prepared
        if u.candidate_digest != self.digest or (
            not change.restart and roster != change.roster
        ):
            raise _Failure("stale_history")
        inverse = msgspec.structs.replace(
            u,
            tx_id=uuid.uuid4().hex,
            base_digest=self.digest,
            candidate_digest=u.base_digest,
            weight_digest=weight,
            forward_digest=forward,
            kernel_builds=(),
        )
        return _Change(
            inverse,
            change.new,
            change.old,
            roster,
            records,
            restart=change.restart,
            undo_id=u.tx_id,
            impact=change.impact,
            stash=change.stash,
        )

    def _refresh_observers(self, change, end):
        # QUIESCE supplies rank evidence without an extra TP-wide SNAPSHOT.
        observe = getattr(self.host, "collect_observers", self.host.collect_records)
        change.records = observe(deadline_s=_remaining(end))
        return change

    def _select(self, phase, tx_id, files, target, epoch, force, end):
        if tx_id:
            if not self.pending or tx_id != self.pending.prepared.tx_id:
                raise _Failure("unknown_tx_id")
            if phase == Phase.ROLLBACK:
                self.pending = None
                return None
            if epoch and epoch != self.pending.epoch:
                raise _Failure("stale_prepare")
            return self._refresh_observers(self.pending, end)
        if phase == Phase.ROLLBACK:
            roster = tuple(self.host.expected_processes())
            change = self._inverse(roster, [])
            if any(role != ProcessRole.RANK for role, *_ in roster):
                return self._refresh_observers(change, end)
            return change
        roster, records = self._snapshot(end)
        if target and target != self.digest:
            if target == self.launch:
                files = self.launch_delta
            elif self.previous and target == self.previous[0].prepared.base_digest:
                files = self.previous[0].old
            else:
                raise _Failure("unknown_target_digest")
        change = self._preview(files or {}, roster, records, epoch, force)
        if target and change.prepared.candidate_digest != target:
            raise _Failure("stale_history")
        return change

    def _repair(self, phase, files, target, tx_id, end):
        if phase != Phase.RESTART or files is not None or target or tx_id:
            raise _Failure("unhealthy", self.error)
        try:
            self._restart(self.digest, self.weight, self.forward, True, end)
        except Exception as exc:  # noqa: BLE001 - manual recovery failed
            self._unhealthy(exc)
        self.pending, self.error = None, ""
        return {"graph_action": "restart"}

    def _capabilities(self, end):
        roster, records = self._snapshot(end)
        caps = build_capabilities(
            records, tree_digest=self.digest, expected_processes=roster, **self.flags
        )
        return {
            "capabilities": {
                **msgspec.to_builtins(caps),
                "supported_kernel_families": sorted(self.adapters),
            }
        }

    def _run(
        self,
        phase,
        base,
        target,
        tx_id,
        files,
        fallback,
        epoch,
        force,
        start,
        deadline_s,
    ):
        end = start + (
            deadline_s or (_RESTART_S if phase == Phase.RESTART else _DEFAULT_S)
        )
        if self.tree.active_digest() != self.digest or base and base != self.digest:
            raise _Failure("stale_base_digest")
        if self.is_unhealthy:
            return self._repair(phase, files, target, tx_id, end)
        if phase == Phase.CAPABILITIES:
            return self._capabilities(end)
        if phase in (Phase.COMMIT, Phase.PREPARE) and not base:
            raise _Failure("missing_base_digest")
        change = self._select(phase, tx_id, files, target, epoch, force, end)
        if not change:
            return {"tx_id": tx_id}
        self.current = change.prepared
        if not change.undo_id:
            can_restart = phase in (Phase.CHECK, Phase.RESTART) or fallback
            decision = evaluate_apply_policy(self.current.plan, can_restart)
            if not decision.allowed:
                detail = "" if phase == Phase.CHECK else self.current.plan.level.value
                raise _Failure(decision.action, detail)
            if phase == Phase.CHECK:
                return {}
            change.restart = phase == Phase.RESTART or decision.action == "restart"
        if deadline_s is None:
            if change.restart:
                end = start + _RESTART_S
            elif self.current.plan.level == Level.MODEL_FORWARD:
                end = start + _CAPTURE_S
        if not (change.restart or change.undo_id or tx_id):
            self._compile(change, end)
            self.current = change.prepared
        _remaining(end)
        if phase == Phase.PREPARE:
            self.pending = change
            return {}
        return {"graph_action": self._apply(change, end)}

    @staticmethod
    def _validate_request(
        phase,
        deadline_s,
        allow_fallback,
        force_reload_weights,
        files,
        tx_id,
        target_digest,
    ):
        if type(allow_fallback) is not bool or type(force_reload_weights) is not bool:
            raise _Failure("bad_request", "Expected strict boolean flags")
        if deadline_s is not None and (
            type(deadline_s) not in (float, int)
            or not math.isfinite(deadline_s)
            or deadline_s <= 0
        ):
            raise _Failure("bad_request", "Invalid deadline")
        if tx_id and (files is not None or phase not in (Phase.COMMIT, Phase.ROLLBACK)):
            raise _Failure("bad_request", "Unexpected transaction payload")
        restart_flags = target_digest or force_reload_weights
        if (restart_flags and phase != Phase.RESTART) or (
            target_digest and files is not None
        ):
            raise _Failure("bad_request", "Unexpected restart payload")
        if phase in (Phase.ROLLBACK, Phase.CAPABILITIES) and files is not None:
            raise _Failure("bad_request", "Unexpected source files")

    def execute(
        self,
        phase,
        base_digest="",
        target_digest="",
        tx_id="",
        files=None,
        deadline_s=None,
        force_reload_weights=False,
        allow_fallback=False,
        capability_epoch="",
    ):
        start = time.monotonic()
        if phase == Phase.STATUS:
            if (
                tx_id
                or files is not None
                or target_digest
                or force_reload_weights
                or allow_fallback is not False
            ):
                return LiveUpdateReply(
                    success=False, error_code="bad_request", tree_digest=self.digest
                )
            return LiveUpdateReply(
                success=True, status=self.status(), tree_digest=self.digest
            )
        if not self.lock.acquire(blocking=False):
            return LiveUpdateReply(
                success=False, error_code="busy", tree_digest=self.digest
            )
        self.seconds, self.current = {}, None
        result, code, message = {}, "", ""
        try:
            phase = Phase(phase)
            self._validate_request(
                phase,
                deadline_s,
                allow_fallback,
                force_reload_weights,
                files,
                tx_id,
                target_digest,
            )
            if not self.is_unhealthy:
                self.state = EngineState.PREPARING
            result = self._run(
                phase,
                base_digest,
                target_digest,
                tx_id,
                files,
                allow_fallback,
                capability_epoch,
                force_reload_weights,
                start,
                deadline_s,
            )
        except _Failure as exc:
            code, message = exc.code, str(exc)
            if code == "recovered_via_fast_undo":
                result["graph_action"] = "fast_undo"
        except (InvalidSourcePathError, UnicodeError) as exc:
            code, message = "fix_source", str(exc)
        except StaleTreeError as exc:
            code, message = "refresh", str(exc)
        except Exception as exc:  # noqa: BLE001 - control plane boundary
            code, message = "update_failed", str(exc)
        finally:
            try:
                reply = self._reply(start, code, message, tx_id, result)
            finally:
                self.lock.release()
        return reply

    def _reply(self, start, code, message, tx_id, result):
        if not self.is_unhealthy:
            self.state = EngineState.SERVING
        self.seconds["total"] = time.monotonic() - start
        return LiveUpdateReply(
            success=not code,
            message=message,
            error_code=code,
            tree_digest=self.digest,
            plan=self.current.plan if self.current else None,
            seconds=self.seconds,
            status=self.status(),
            tx_id=result.pop("tx_id", self.current.tx_id if self.current else tx_id),
            **result,
        )

    def check(self, files, deadline_s=30.0, capability_epoch=""):
        return self.execute(
            Phase.CHECK,
            files=files,
            deadline_s=deadline_s,
            capability_epoch=capability_epoch,
        )

    def prepare(self, files, base_digest, deadline_s=None, **kwargs):
        return self.execute(
            Phase.PREPARE, base_digest, files=files, deadline_s=deadline_s, **kwargs
        )

    def commit(self, base_digest, tx_id="", files=None, deadline_s=None, **kwargs):
        return self.execute(
            Phase.COMMIT,
            base_digest,
            tx_id=tx_id,
            files=files,
            deadline_s=deadline_s,
            **kwargs,
        )

    def rollback(self, tx_id="", base_digest="", deadline_s=None):
        return self.execute(
            Phase.ROLLBACK, base_digest, tx_id=tx_id, deadline_s=deadline_s
        )

    def restart(
        self,
        base_digest="",
        target_digest="",
        files=None,
        deadline_s=None,
        force_reload_weights=False,
    ):
        return self.execute(
            Phase.RESTART,
            base_digest,
            target_digest,
            files=files,
            deadline_s=deadline_s,
            force_reload_weights=force_reload_weights,
        )

    def capabilities(self, deadline_s=30.0):
        return self.execute(Phase.CAPABILITIES, deadline_s=deadline_s)


def handle_scheduler_live_update_step(updater, recv_req, tp_rank=0, all_gather=None):
    from sglang.srt.managers.io_struct import LiveUpdateWorkerReqOutput

    tx = recv_req.tx_id
    try:
        step = RankStep(recv_req.step)
        if not tx or updater is None:
            raise ValueError("Missing transaction or updater")
        result = updater.handle_step(
            tx,
            step,
            recv_req.old_files,
            recv_req.files,
            msgspec.convert(recv_req.plan_payload, type=Plan | None),
            msgspec.convert(recv_req.kernel_builds_payload, type=list[KernelBuild]),
            recv_req.stash_epoch,
            recv_req.min_free_bytes,
        )
        wire = msgspec.to_builtins(result)
    except Exception as exc:  # noqa: BLE001 - participate in the reply barrier
        wire = {
            "rank": tp_rank,
            "pid": os.getpid(),
            "generation": -1,
            "tx_id": tx,
            "step": recv_req.step,
            "ok": False,
            "error": str(exc),
        }
    replies = all_gather(wire) if all_gather else [wire]
    if tp_rank == 0:
        return LiveUpdateWorkerReqOutput(rid=recv_req.rid, replies=list(replies))


def decode_rank_step_replies(wire_outputs):
    if len(wire_outputs) != 1 or not (rows := wire_outputs[0].replies):
        raise RuntimeError("Expected one nonempty TP reply")
    if any(not isinstance(row, dict) or "ok" not in row for row in rows):
        raise RuntimeError("Missing RPC outcome")
    try:
        replies = msgspec.convert(rows, type=list[RankStepReply])
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Invalid RPC envelope") from exc
    replies.sort(key=lambda r: r.rank)
    for i, reply in enumerate(replies):
        if i != reply.rank or not reply.tx_id or reply.pid <= 0 or reply.generation < 0:
            raise RuntimeError("Invalid process roster")
        if (
            reply.ok
            and reply.step in (RankStep.SNAPSHOT, RankStep.QUIESCE)
            and not reply.record
        ):
            raise RuntimeError("Missing rank snapshot")
        if reply.ok and (reply.busy or reply.error or reply.weights_corrupted):
            raise RuntimeError("Contradictory rank outcome")
        if (reply.step, reply.tx_id) != (replies[0].step, replies[0].tx_id):
            raise RuntimeError("Mixed rank steps")
    return replies


def format_live_update_reply(reply):
    from sglang.srt.managers.io_struct import LiveUpdateReqOutput

    fields = msgspec.to_builtins(reply)
    if p := fields["plan"]:
        fields.update(
            level=p["level"],
            reload_weights=p["reload_weights"],
            invalidate_graph_archive=p["invalidate_graph_archive"],
            diagnostics=p["diagnostics"],
        )
    return LiveUpdateReqOutput(**fields)
