"""Multi-role transaction coordinator for live swaps, kernel builds, restart, and undo."""

from __future__ import annotations

import math
import os
import sys
import threading
import time
import uuid
from typing import Protocol

import msgspec
from sglang_live_update import config_update, recorder, stages, swap
from sglang_live_update.capabilities import build_capabilities
from sglang_live_update.kernels import KernelBuild, validate_kernel_builds
from sglang_live_update.plan import (
    FileChange,
    Level,
    Plan,
    evaluate_apply_policy,
)
from sglang_live_update.plan import plan as make_plan
from sglang_live_update.plan import (
    undo_covered,
)
from sglang_live_update.source_tree import (
    InvalidSourcePathError,
    SourceRollbackFailedError,
    StaleTreeError,
    _module,
    validate_rel_path,
)

from sglang.srt.live_update.lifecycle import ProcessRole
from sglang.srt.live_update.manager import (
    EngineState,
    LiveUpdateReply,
    LiveUpdateReqOutput,
    LiveUpdateStatus,
    Phase,
    PreparedUpdate,
    RankStep,
    RankStepReply,
)


class WorkerSupervisor(Protocol):
    def expected_processes(self): ...
    def collect_records(self, deadline_s): ...
    def run_rank_step(self, tx_id, step, **kwargs): ...
    def warm_restart(self, **kwargs): ...


def _rank_needs_mutation(plan: Plan | None) -> bool:
    if plan is None or plan.level == Level.SWAP_ONLY:
        return False
    return ProcessRole.RANK in plan.target_roles or bool(plan.kernel_families)


class _RankTxn(msgspec.Struct):
    id: str
    phase: RankStep = RankStep.QUIESCE
    plan: Plan | None = None
    signature: bytes | None = None
    invariants: dict | None = None
    swaps: list = []
    kernels: list = []
    reversing: bool = False
    noop: bool = False
    resource_generation: int = 0

    def check_bindings(self, resolve):
        for path, report in self.swaps:
            swap.verify_installed(resolve(path), report)

    def undo(self):
        for adapter, previous, _ in reversed(self.kernels):
            adapter.activate(previous)
            adapter.verify(previous)
        swap.revert(self.swaps)


def _live_plan(plan: Plan | None) -> bool:
    return (
        plan is not None
        and plan.level in (Level.RUNTIME, Level.MODEL_FORWARD)
        and evaluate_apply_policy(plan).allowed
    )


class RankUpdater:
    """Rank-side transaction state machine with 1-step inverse and graph stash."""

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
        rank_mut = _rank_needs_mutation(plan)
        self._tx.noop = plan is not None and not rank_mut
        graph = rank_mut and plan.level == Level.MODEL_FORWARD
        if rank_mut:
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
        return self._reply(
            tx_id,
            RankStep.QUIESCE,
            record=self._snapshot_fn(),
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
            path
            for path in tx.plan.role_files.get(ProcessRole.RANK, ())
            if path.endswith(".py")
        }
        for path, build in triton.items():
            self.adapters[build.family].verify_baseline(
                self._resolve(path), old[path], build.symbols
            )
        tx.swaps = swap.apply_files(paths | triton.keys(), old, files, self._resolve)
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
        tx.reversing = step in (RankStep.UNDO, RankStep.FAST_UNDO)
        if tx.signature is None:
            raise RuntimeError("Missing pre-mutation rank signature")
        graph = plan.level == Level.MODEL_FORWARD
        if graph:
            self._retire_graphs(tx, epoch)
        if tx.reversing:
            self._undo(tx, step, epoch, builds)
        elif isinstance(plan, config_update.GraphPlan):
            config_update.install_graph_settings(plan)
        else:
            self._swap(tx, old, files, builds)
        tx.resource_generation = self.resets.run_resets(graph=graph)
        if not sc.flush_cache():
            raise RuntimeError("Scheduler refused cache flush")
        tx.phase = step
        if not tx.reversing or graph and not epoch:
            if graph and self.raw:
                stages.verify_serving_headroom(self.raw, before_capture=True)
            return {}
        if graph:
            baseline = sc.restore_stashed_cuda_graphs(epoch)
            if baseline != tx.signature:
                raise stages.WeightCorruptedError("Stash does not match active model")
        return self._verified(tx)

    def _undo(self, tx, step, epoch, late_builds):
        journal = tx if step == RankStep.FAST_UNDO else self._last
        if not journal or journal.plan != tx.plan or epoch and epoch != journal.id:
            raise RuntimeError("Lost rank undo journal")
        journal.undo()
        if late_builds:
            self.adapters["cuda_jit"].restore_late(late_builds)
        tx.kernels.clear()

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
                tx.invariants,
                after,
                graph_changed=tx.plan.level == Level.MODEL_FORWARD,
                graph_target=tx.plan.graph_settings["cuda_graph_config"]
                if isinstance(tx.plan, config_update.GraphPlan)
                else None,
            )

    def _verified(self, tx):
        if recorder.coverage_lost():
            # Refuse this build. The failure handler checks weight integrity
            # against the pre-mutation signature independently.
            raise RuntimeError("Live update lost coverage during rebuild")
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
                if not self._scheduler.flush_cache():
                    raise RuntimeError("Cannot restore consistent rank caches")
                generation = self.resets.run_resets(graph=False)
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
                self._scheduler.evict_stashed_cuda_graphs()
            if budget:
                stages.refresh_deepgemm_budget(budget)
            if not tx.noop:
                self._last = (
                    None
                    if tx.reversing or isinstance(tx.plan, config_update.GraphPlan)
                    else tx
                )
            if tx.plan and tx.plan.reenter_event_loop:
                self._scheduler.request_event_loop_reentry()
        self._tx = None
        self._scheduler.set_live_update_gate(False)

    def _dispatch(self, tx, step, payload):
        if tx.noop:
            raise RuntimeError("Non-rank transaction cannot mutate a rank worker")
        if step == RankStep.RECOVERY_VOTE:
            if (
                tx.phase == RankStep.REBUILD_AND_VERIFY
                and not tx.reversing
                and tx.plan.level == Level.MODEL_FORWARD
                and not recorder.coverage_lost()
                and self._scheduler.is_fully_idle()
                and self._scheduler.matching_graph_epoch(tx.signature) == tx.id
            ):
                tx.check_bindings(self._resolve)
                tx.phase = step
                return {"stashed_graph_epoch": tx.id}
            return {}
        if step == RankStep.FAST_UNDO and tx.phase == RankStep.RECOVERY_VOTE:
            return self._mutate(tx, step, tx.plan, {}, {}, (), tx.id)
        if tx.phase == RankStep.QUIESCE and step == RankStep.UNDO:
            return self._mutate(tx, step, *payload)
        if step == RankStep.SWAP_AND_FLUSH and tx.phase == RankStep.QUIESCE:
            return self._mutate(tx, step, *payload)
        if step == RankStep.REBUILD_AND_VERIFY and tx.phase in (
            RankStep.SWAP_AND_FLUSH,
            RankStep.UNDO,
        ):
            stages.rebuild(
                self._scheduler,
                tx.plan.rerun,
                tx.signature,
                self.resets,
                capture_scope=recorder.capture_scope,
            )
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
        prefill_chunk=None,
    ):
        try:
            if step == RankStep.SNAPSHOT:
                return self._reply(tx_id, step, record=self._snapshot_fn())
            if step == RankStep.QUIESCE:
                return self._quiesce(tx_id, plan, stash_epoch)
            tx = self._tx
            if (tx and tx.id != tx_id) or (not tx and step != RankStep.ABORT):
                raise RuntimeError("Stale rank transaction")
            if step == RankStep.FINALIZE and prefill_chunk is not None:
                config_update.apply_chunk(self._scheduler, prefill_chunk)
            if step in (RankStep.ABORT, RankStep.FINALIZE):
                self._finish(tx, step == RankStep.ABORT, min_free_bytes, stash_epoch)
                return self._reply(tx_id, step)
            payload = plan, old_files or {}, files or {}, kernel_builds, stash_epoch
            return self._reply(tx_id, step, **self._dispatch(tx, step, payload))
        except Exception as exc:  # noqa: BLE001 - rank error envelope
            # Separate incomplete capture coverage from confirmed weight corruption
            # so client-mode engines can recover from ordinary forward exceptions.
            corrupted = isinstance(exc, stages.WeightCorruptedError)
            if self._tx and self._tx.signature is not None:
                try:
                    self._scheduler.verify_model_signature(self._tx.signature)
                except Exception:  # noqa: BLE001
                    corrupted = True
            # Write an out-of-band failure marker before entering any TP collective
            # so the host watcher can retire an asymmetrically stalled TP group promptly.
            if step == RankStep.REBUILD_AND_VERIFY and (
                out_dir := recorder.get_out_dir()
            ):
                try:
                    from pathlib import Path

                    marker = Path(out_dir) / f"fail-{tx_id}-rank{self.rank}.json"
                    tmp = marker.with_suffix(".tmp")
                    tmp.write_bytes(
                        msgspec.json.encode(
                            {
                                "tx_id": tx_id,
                                "rank": self.rank,
                                "error": f"{type(exc).__name__}: {exc}",
                                "corrupt": corrupted,
                            }
                        )
                    )
                    tmp.replace(marker)
                except OSError:
                    pass
            return self._reply(
                tx_id,
                step,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                weights_corrupted=corrupted,
            )


class _Change(msgspec.Struct):
    prepared: PreparedUpdate
    old: dict
    new: dict
    roster: tuple
    records: list
    epoch: str = ""
    restart: bool = False
    undo_id: str = ""
    stash: str = ""
    finalizing: bool = False
    ranks_verified: bool = False
    restart_started: bool = False
    http_swaps: list = []
    http_undone: bool = False
    detok_attempted: bool = False
    detok_uncertain: bool = False
    baseline_loaded: dict = {}
    config: config_update.ConfigUpdate | None = None


class _Failure(RuntimeError):
    def __init__(self, code, message="", *, corrupt=False):
        super().__init__(message or code)
        self.code, self.corrupt = code, corrupt


_DEFAULT_S = 120.0
_CAPTURE_S = 900.0
_RESTART_S = 1800.0


def _remaining(end: float) -> float:
    seconds = end - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("Live update deadline expired")
    return seconds


def _inventory(records) -> tuple[str, ...]:
    return tuple(sorted({k for r in records if r.is_rank for k in r.loaded_kernels}))


def _rank_payload(change: _Change) -> dict:
    u = change.prepared
    return dict(
        plan=u.plan,
        old_files=change.old,
        files=change.new,
        kernel_builds=u.kernel_builds,
    )


def _patch(files: dict) -> dict[str, bytes | None]:
    return {
        validate_rel_path(p): v.encode() if v is not None else None
        for p, v in files.items()
    }


class LiveUpdateManager:
    """Serialized coordinator for HTTP, Detokenizer, and TP Rank updates."""

    def __init__(
        self,
        source_tree,
        supervisor,
        kernels=(),
        backend_certified: bool = False,
        allow_live_runtime: bool = False,
        *,
        text_only: bool = False,
        http_module_resolver=None,
    ):
        self._text_only = text_only is True
        self.tree, self.host = source_tree, supervisor
        self.adapters = {a.family: a for a in kernels}
        self._resolve_http = http_module_resolver or (
            lambda path: sys.modules.get(_module(path))
        )
        self.flags = {
            "backend_certified": backend_certified,
            "allow_live_runtime": allow_live_runtime,
        }
        self.lock = threading.Lock()
        self.pending = self.previous = None
        self.loaded: dict[str, str] = {}
        self._previous_kernels: dict[str, str] = {}
        self.launch_delta: dict[str, str | None] = {}
        self._preview_digests = None
        self.state, self.error = EngineState.SERVING, ""
        self._unhealthy_corrupt = False
        self.updates = 0
        self.launch = self.digest = self.tree.active_digest()
        self.forward = self.tree.forward_digest()

    @property
    def is_unhealthy(self) -> bool:
        return self.state == EngineState.UNHEALTHY

    def status(self) -> LiveUpdateStatus:
        return LiveUpdateStatus(
            tree_digest=self.digest,
            forward_digest=self.forward,
            state=self.state,
            ready=self.state == EngineState.SERVING,
            updates=self.updates,
            rollback_depth=int(self.previous is not None),
            retained_versions=1 + int(self.previous is not None),
            loaded_kernels=self.loaded.copy(),
            last_error=self.error,
        )

    def _snapshot(self, end: float):
        roster = tuple(self.host.expected_processes())
        records = self.host.collect_records(deadline_s=_remaining(end))
        return roster, records

    def _preview(self, files, roster, records, epoch, force=False) -> _Change:
        data = _patch(files)
        view = self.tree.stage_for_plan(data, self.digest)
        old = {p: self.tree.read(p) for p in view._patch}
        new = {p: files[p] for p in old}
        changes = [FileChange(path=p, old=old[p], new=new[p]) for p in old]
        key = self.digest, view._patch
        if not self._preview_digests or self._preview_digests[0] != key:
            self._preview_digests = (
                key,
                view.digest(),
                view.forward_digest(),
            )
        _, candidate, forward = self._preview_digests
        p = make_plan(
            changes,
            records,
            view,
            tuple(self.adapters.values()),
            roster,
            weight_changed=force,
            forward_changed=forward != self.forward,
            base_digest=self.digest,
            capability_epoch=epoch or None,
            text_only=self._text_only,
            **self.flags,
        )
        update = PreparedUpdate(
            tx_id=uuid.uuid4().hex,
            base_digest=self.digest,
            candidate_digest=candidate,
            plan=p,
            forward_digest=forward,
            loaded_kernels=_inventory(records),
        )
        baseline_loaded = {
            p: frozenset(
                r.role
                for r in records
                if r.role
                in (ProcessRole.HTTP, ProcessRole.DETOKENIZER, ProcessRole.RANK)
                and p in r.loaded_files
            )
            for p in old
        }
        return _Change(
            update,
            old,
            new,
            roster,
            records,
            epoch,
            baseline_loaded=baseline_loaded,
        )

    def _compile(self, change: _Change, end: float) -> None:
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

    def _corruption_reported(self, tx_id):
        drain = getattr(self.host, "drain_failure_corruption", None)
        return drain is not None and bool(drain(tx_id))

    def _step(self, change: _Change, step: RankStep, end: float, **kwargs):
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
        marker_corrupt = (
            step == RankStep.REBUILD_AND_VERIFY and self._corruption_reported(tx)
        )
        failed = [
            r for r in replies if r.ok is not True or r.busy or r.weights_corrupted
        ]
        if failed or marker_corrupt:
            code = "busy" if failed and all(r.busy for r in failed) else "swap_failed"
            uncertain = (
                step in (RankStep.SWAP_AND_FLUSH, RankStep.UNDO)
                and change.prepared.plan.level == Level.MODEL_FORWARD
                and any(r.ok for r in replies)
            )
            raise _Failure(
                code,
                "; ".join(r.error for r in replies if r.error)
                or "Weight corruption marker",
                corrupt=uncertain
                or marker_corrupt
                or any(r.weights_corrupted for r in replies),
            )
        return replies

    def _swap_http(self, change, paths):
        start = time.monotonic()
        change.http_swaps = swap.apply_files(
            paths,
            change.old,
            change.new,
            self._resolve_http,
        )
        self.seconds["http_swap"] = time.monotonic() - start

    def _undo_http(self, change):
        start = time.monotonic()
        change.http_swaps = swap.revert(change.http_swaps)
        change.http_undone = True
        self.seconds["http_undo"] = time.monotonic() - start

    def _detok_rpc(self, change: _Change, step: str, end: float, **kwargs) -> None:
        runner = getattr(self.host, "run_detokenizer_step", None)
        if runner is None:
            raise RuntimeError(f"Supervisor does not support {step}")
        start = time.monotonic()
        change.detok_attempted = True
        try:
            runner(
                change.prepared.tx_id,
                step,
                deadline_s=_remaining(end),
                **kwargs,
            )
        except TimeoutError:
            change.detok_uncertain = True
            raise
        finally:
            self.seconds[step] = time.monotonic() - start

    def _abort_detokenizer(self, change: _Change, end: float) -> None:
        if not change.detok_attempted:
            return
        try:
            self._detok_rpc(change, "detokenizer_abort", end)
        except Exception:  # noqa: BLE001 - uncertain detokenizer state forces worker replacement
            change.detok_uncertain = True

    def _recheck(self, change: _Change, replies, end: float) -> None:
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
        records = [r for r in change.records if not r.is_rank] + fresh
        old = change.prepared
        if change.undo_id:
            if not undo_covered(
                old.plan,
                change.old,
                records,
                change.roster,
                change.baseline_loaded,
                restarting=change.restart,
            ):
                raise _Failure(
                    "stale_history", "Undo no longer covers observed dependencies"
                )
            if change.restart:
                # All workers are replaced. The surviving HTTP process has a
                # reversible journal, so a second AST plan of B -> A is unnecessary.
                view = self.tree.stage_for_plan(_patch(change.new), self.digest)
                if (view.digest(), view.forward_digest()) != (
                    old.candidate_digest,
                    old.forward_digest,
                ):
                    raise _Failure("stale_history", "Invalid restart inverse")
                return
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
        checked = self._preview(
            change.new, change.roster, records, change.epoch, old.plan.reload_weights
        ).prepared
        if checked.plan != old.plan or (
            old.kernel_builds and checked.loaded_kernels != old.loaded_kernels
        ):
            raise _Failure("stale_prepare", "Stage or kernel inventory changed")

    def _run_live(self, change: _Change, votes, end: float) -> str:
        u = change.prepared
        undo = bool(change.undo_id)
        graph = u.plan.level == Level.MODEL_FORWARD
        results = ()
        action = "undo" if undo else "keep"
        if _rank_needs_mutation(u.plan):
            payload = _rank_payload(change)
            if graph:
                action = "recapture"
                if (
                    undo
                    and change.stash
                    and all(r.stashed_graph_epoch == change.stash for r in votes)
                ):
                    payload["stash_epoch"] = change.stash
                    action = "restore"
                elif (
                    not undo
                    and not change.config
                    and all(r.can_stash_graphs for r in votes)
                ):
                    change.stash = payload["stash_epoch"] = u.tx_id
            step = RankStep.UNDO if undo else RankStep.SWAP_AND_FLUSH
            results = self._step(change, step, end, **payload)
            if not undo or action == "recapture":
                results = self._step(change, RankStep.REBUILD_AND_VERIFY, end)
        change.ranks_verified = True
        if paths := u.plan.role_files.get(ProcessRole.DETOKENIZER):
            self._detok_rpc(
                change,
                "detokenizer_undo" if undo else "detokenizer_swap",
                end,
                old_files={p: change.old[p] for p in paths},
                files={p: change.new[p] for p in paths},
                stash_epoch=change.undo_id,
            )
        if paths := u.plan.role_files.get(ProcessRole.HTTP):
            if undo:
                self._undo_http(change)
            else:
                self._swap_http(change, paths)
        self._finalize(change, end, results)
        return action

    def _finalize(self, change: _Change, end: float, results=()):
        retire = ""
        if self.previous and change.prepared.plan.level != Level.MODEL_FORWARD:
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
        if change.detok_attempted:
            self._detok_rpc(change, "detokenizer_finalize", end)

    def _restart(
        self, digest, forward, reload, end: float, change: _Change | None = None
    ):
        deadline_s = _remaining(end)
        self.state = EngineState.RESTARTING
        if change is not None:
            change.restart_started = True
        start = time.monotonic()
        self.host.warm_restart(
            tree_digest=digest,
            forward_digest=forward,
            reload_weights=reload,
            invalidate_graph_archive=True,
            deadline_s=deadline_s,
            config=change.config if change else None,
        )
        self.seconds["restart"] = time.monotonic() - start
        self.updates = 0
        self.loaded = {}
        self.pending = self.previous = None

    def _unhealthy(self, exc):
        self.state, self.error = EngineState.UNHEALTHY, str(exc)
        # Confirmed weight corruption is sticky until a verified weight reload succeeds.
        self._unhealthy_corrupt = self._unhealthy_corrupt or bool(
            getattr(exc, "corrupt", False)
        )
        raise _Failure("unhealthy", self.error) from exc

    def _abort(self, change: _Change, *, uncertain_weights: bool = False):
        try:
            self._step(change, RankStep.ABORT, time.monotonic() + _DEFAULT_S)
        except Exception as exc:  # noqa: BLE001
            if uncertain_weights and not getattr(self.host, "weights_read_only", False):
                self._unhealthy_corrupt = True
            self._unhealthy(exc)

    def _publish(self, files, source, target):
        self.tree.write_bytes(_patch(files), source, expected_digest=target)

    def _restore_rejected(self, change: _Change, end: float) -> bool:
        votes = self._step(change, RankStep.RECOVERY_VOTE, end)
        if not all(r.stashed_graph_epoch == change.stash for r in votes):
            return False
        results = self._step(change, RankStep.FAST_UNDO, end)
        self._finalize(change, end, results)
        self.pending = self.previous = None
        return True

    def _recovery_needs_reload(self, change, exc, rank_mut):
        # An explicit refresh or a failed, unverified writable mapping cannot
        # be reused when rolling back to the last published source tree.
        if self._corruption_reported(change.prepared.tx_id) or getattr(
            exc, "corrupt", False
        ):
            return True
        writable = not getattr(self.host, "weights_read_only", False)
        if change.restart:
            return change.restart_started and (
                change.prepared.plan.reload_weights or writable
            )
        if change.ranks_verified or not rank_mut or not writable:
            return False
        verified = isinstance(exc, _Failure) or (
            getattr(exc, "corrupt", None) is False
            and getattr(exc, "all_ranks_verified", False)
        )
        return isinstance(exc, TimeoutError) or not verified

    def _recover(self, change: _Change, exc):
        end = time.monotonic() + _RESTART_S
        rank_mut = _rank_needs_mutation(change.prepared.plan)
        try:
            if change.http_swaps and (not change.undo_id or change.http_undone):
                swap.revert(change.http_swaps)
            if change.detok_attempted and not change.detok_uncertain:
                self._abort_detokenizer(change, min(end, time.monotonic() + _DEFAULT_S))
            self._publish(change.old, change.prepared.candidate_digest, self.digest)
            if change.restart and getattr(exc, "preflight_only", False):
                self._abort(change)
            elif (
                not rank_mut
                and not change.restart
                and not change.finalizing
                and not change.detok_uncertain
            ):
                self._abort(change)
            elif (
                isinstance(exc, TimeoutError)
                or change.restart
                or change.undo_id
                or change.finalizing
                or change.detok_uncertain
                or getattr(exc, "corrupt", False)
                or change.prepared.plan.level == Level.MODEL_FORWARD
            ):
                reload = self._recovery_needs_reload(change, exc, rank_mut)
                if (
                    change.stash
                    and not (
                        change.undo_id
                        or change.finalizing
                        or reload
                        or change.detok_uncertain
                    )
                    and isinstance(exc, _Failure)
                    and exc.code == "swap_failed"
                    and not any(
                        b.family == "cuda_jit" for b in change.prepared.kernel_builds
                    )
                ):
                    try:
                        restored = self._restore_rejected(
                            change, min(end, time.monotonic() + _DEFAULT_S)
                        )
                    except Exception as recovery:
                        reload = not getattr(
                            self.host, "weights_read_only", False
                        ) or bool(getattr(recovery, "corrupt", False))
                        exc = RuntimeError(f"{exc} (fast undo failed: {recovery})")
                    else:
                        if restored:
                            raise _Failure("recovered_via_fast_undo", str(exc))
                # Stop any still-running failed workers before final marker drain
                # so no late corruption marker can arrive after we decide reuse.
                coord = getattr(self.host, "coordinator", None)
                if coord is not None and not reload:
                    if hasattr(self.host, "deadline"):
                        self.host.deadline = end
                    coord.guard(True)
                    try:
                        coord.stop()
                    finally:
                        coord.guard(False)
                        if self._corruption_reported(change.prepared.tx_id):
                            reload = self._unhealthy_corrupt = True
                reload |= self._corruption_reported(change.prepared.tx_id)
                if reload:
                    self._unhealthy_corrupt = True
                self._restart(self.digest, self.forward, reload, end)
                if reload:
                    self._unhealthy_corrupt = False
                raise _Failure("recovered_via_warm_restart", str(exc))
            else:
                self._abort(change, uncertain_weights=rank_mut)
        except _Failure:
            raise
        except Exception as recovery:  # noqa: BLE001
            self._unhealthy(recovery)
        raise _Failure("swap_failed", str(exc))

    def _apply(self, change: _Change, end: float) -> str:
        u = change.prepared
        self.state = EngineState.UPDATING
        try:
            epoch = "" if change.restart else change.undo_id
            votes = self._step(
                change,
                RankStep.QUIESCE,
                end,
                plan=(change.config.graph_plan if change.config else None) or u.plan,
                stash_epoch=epoch,
            )
            self._recheck(change, votes, end)
            _remaining(end)
            self._publish(change.new, self.digest, u.candidate_digest)
        except SourceRollbackFailedError as exc:
            self._unhealthy(exc)
        except Exception as exc:
            if getattr(exc, "corrupt", False):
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
                http_files = u.plan.role_files.get(ProcessRole.HTTP, ())
                if not change.undo_id and http_files:
                    self._swap_http(change, http_files)
                self._restart(
                    u.candidate_digest,
                    u.forward_digest,
                    u.plan.reload_weights,
                    end,
                    change=change,
                )
                if change.undo_id and change.http_swaps:
                    self._undo_http(change)
                action = "restart"
            elif change.config and change.config.graph_plan:
                # Recheck the original empty source diff before dispatching a graph-only plan.
                change.prepared = self.current
                action = self._run_live(change, votes, end)
                self.previous = None
            elif change.config:
                change.finalizing = True
                self._step(
                    change,
                    RankStep.FINALIZE,
                    end,
                    prefill_chunk=change.config.values["chunked_prefill_size"],
                )
                action = "keep"
            elif u.plan.level == Level.SWAP_ONLY:
                self._finalize(change, end)
                action = "noop"
            else:
                action = self._run_live(change, votes, end)
            if change.config:
                change.config.publish(self.host.tm)
                self.host.active_config = change.config
        except Exception as exc:  # noqa: BLE001
            self._recover(change, exc)
        if change.config:
            self.pending = None
        else:
            self._record(change)
        return action

    def _record(self, change: _Change):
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
            self.previous = (change, self.forward)
        self.loaded.update((b.name, b.digest) for b in u.kernel_builds)
        self.digest, self.forward = u.candidate_digest, u.forward_digest

    def _inverse(self, roster, records) -> _Change:
        if not self.previous:
            raise _Failure("no_rollback_history")
        change, forward = self.previous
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
            stash=change.stash,
            http_swaps=list(change.http_swaps),
            baseline_loaded=dict(change.baseline_loaded),
        )

    def _refresh_observers(self, change: _Change, end: float) -> _Change:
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
            return self._refresh_observers(msgspec.structs.replace(self.pending), end)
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

    def _repair(self, phase, files, target, tx_id, force, end):
        if phase != Phase.RESTART or files is not None or target or tx_id:
            raise _Failure("unhealthy", self.error)
        reload = bool(force or self._unhealthy_corrupt)
        try:
            self._restart(self.digest, self.forward, reload, end)
        except Exception as exc:  # noqa: BLE001
            self._unhealthy(exc)
        self.pending, self.error, self._unhealthy_corrupt = None, "", False
        return {"graph_action": "restart"}

    def _capabilities(self, end: float):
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
        config,
    ):
        end = start + (
            deadline_s or (_RESTART_S if phase == Phase.RESTART else _DEFAULT_S)
        )
        if self.tree.active_digest() != self.digest or base and base != self.digest:
            raise _Failure("stale_base_digest")
        if self.is_unhealthy:
            if config is not None:
                raise _Failure("unhealthy", self.error)
            return self._repair(phase, files, target, tx_id, force, end)
        if phase == Phase.CAPABILITIES:
            return self._capabilities(end)
        if phase in (Phase.COMMIT, Phase.PREPARE) and not base:
            raise _Failure("missing_base_digest")
        change = self._select(phase, tx_id, files, target, epoch, force, end)
        if not change:
            return {"tx_id": tx_id}
        self.current = change.prepared
        if config is not None:
            try:
                change.config = config_update.prepare(
                    self.host,
                    config,
                    restart=None if phase == Phase.CHECK else phase == Phase.RESTART,
                    allow_graph=self.flags["backend_certified"] and self._text_only,
                )
                if change.config is None:
                    return {"graph_action": "noop"}
            except (ValueError, TypeError, AssertionError) as exc:
                raise _Failure("bad_request", str(exc)) from exc
        if not change.undo_id:
            can_restart = phase in (Phase.CHECK, Phase.RESTART) or fallback
            decision = evaluate_apply_policy(self.current.plan, can_restart)
            if (
                self.current.plan.reload_weights
                and decision.action in ("restart", "external_cold_start")
                and getattr(self.host, "external_weight_cache", False)
            ):
                from sglang_live_update.warm_restart import EXTERNAL_REFRESH

                raise _Failure("external_cold_start", EXTERNAL_REFRESH)
            if not decision.allowed:
                detail = "" if phase == Phase.CHECK else self.current.plan.level.value
                raise _Failure(decision.action, detail)
            # A repeated payload must not retire the last real graph or undo slot.
            if (
                phase in (Phase.COMMIT, Phase.PREPARE)
                and not change.new
                and not change.config
            ):
                raise _Failure(
                    "no_changes", "No source changes. Undo history unchanged."
                )
            change.restart = phase == Phase.RESTART or decision.action == "restart"
            if change.config:
                change.restart = change.restart or change.config.restart
                self.current = msgspec.structs.replace(
                    self.current,
                    plan=change.config.graph_plan
                    or Plan(
                        level=Level.WARM_RESTART if change.restart else Level.RUNTIME,
                        worker_restart=change.restart,
                        fallback_level=Level.WARM_RESTART if change.restart else None,
                        invalidate_graph_archive=change.restart,
                        live_eligible=not change.restart,
                    ),
                )
            if phase == Phase.CHECK:
                return {}
        if deadline_s is None:
            if change.restart:
                end = start + _RESTART_S
            elif self.current.plan.level == Level.MODEL_FORWARD:
                end = start + _CAPTURE_S
        if not (change.restart or change.undo_id or tx_id or change.config):
            self._compile(change, end)
            self.current = change.prepared
        _remaining(end)
        if phase == Phase.PREPARE:
            self.pending = change
            return {}
        return {"graph_action": self._apply(change, end)}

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
        config=None,
    ):
        start = time.monotonic()
        if phase == Phase.STATUS:
            if (
                tx_id
                or files is not None
                or target_digest
                or force_reload_weights
                or allow_fallback is not False
                or config is not None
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
            if (
                type(allow_fallback) is not bool
                or type(force_reload_weights) is not bool
            ):
                raise _Failure("bad_request", "Expected strict boolean flags")
            if deadline_s is not None and (
                type(deadline_s) not in (float, int)
                or not math.isfinite(deadline_s)
                or deadline_s <= 0
            ):
                raise _Failure("bad_request", "Invalid deadline")
            if tx_id and (
                files is not None or phase not in (Phase.COMMIT, Phase.ROLLBACK)
            ):
                raise _Failure("bad_request", "Unexpected transaction payload")
            if config is not None and (
                phase not in (Phase.CHECK, Phase.RESTART, Phase.COMMIT)
                or not base_digest
                or tx_id
                or files is not None
                or target_digest
                or force_reload_weights
            ):
                raise _Failure(
                    "bad_request",
                    "Config requires a standalone check, commit or restart with base_digest",
                )
            restart_flags = target_digest or force_reload_weights
            if (restart_flags and phase != Phase.RESTART) or (
                target_digest and files is not None
            ):
                raise _Failure("bad_request", "Unexpected restart payload")
            if phase in (Phase.ROLLBACK, Phase.CAPABILITIES) and files is not None:
                raise _Failure("bad_request", "Unexpected source files")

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
                config,
            )
        except _Failure as exc:
            code, message = exc.code, str(exc)
            if code == "recovered_via_fast_undo":
                result["graph_action"] = "fast_undo"
        except (InvalidSourcePathError, UnicodeError) as exc:
            code, message = "fix_source", str(exc)
        except StaleTreeError as exc:
            code, message = "refresh", str(exc)
        except Exception as exc:  # noqa: BLE001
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
            msgspec.convert(
                recv_req.plan_payload,
                type=config_update.GraphPlan
                if "graph_settings" in (recv_req.plan_payload or {})
                else Plan | None,
            ),
            msgspec.convert(recv_req.kernel_builds_payload, type=list[KernelBuild]),
            recv_req.stash_epoch,
            recv_req.min_free_bytes,
            recv_req.prefill_chunk,
        )
        wire = msgspec.to_builtins(result)
    except Exception as exc:  # noqa: BLE001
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

    fields = msgspec.to_builtins(reply)
    if p := fields["plan"]:
        fields.update(
            level=p["level"],
            reload_weights=p["reload_weights"],
            invalidate_graph_archive=p["invalidate_graph_archive"],
            diagnostics=p["diagnostics"],
        )
    return LiveUpdateReqOutput(**fields)
