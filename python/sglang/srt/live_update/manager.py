"""Parent coordinator and rank-side lockstep steps for live code updates (Part 1.6).

``LiveUpdateManager`` lives in the surviving HTTP / ``TokenizerManager`` parent
process: it owns the single ``SourceTree``, runs out-of-rank kernel builds at
``prepare``, serializes write transactions, drives TP ranks across four named
quorum barriers (``QUIESCE -> SWAP_AND_FLUSH -> REBUILD_AND_VERIFY -> FINALIZE``),
and warm-restarts the worker group if a rank fails after releasing CUDA graphs.

``RankUpdater`` lives in each TP ``Scheduler`` process and executes rank-local
steps, turning worker exceptions into structured ``RankStepReply`` payloads so
no error kills ``Scheduler`` with ``SIGQUIT`` (while letting
``LiveUpdateLoopReentry`` unwind the loop in Part 5).
"""

from __future__ import annotations

import enum
import hashlib
import json
import logging
import math
import os
import sys
import threading
import time
import types
import uuid
from collections import deque
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

import msgspec

from sglang.srt.live_update import plan as _plan_mod
from sglang.srt.live_update import recorder as _recorder_mod
from sglang.srt.live_update import stages as _stages_mod
from sglang.srt.live_update import swap as _swap_mod
from sglang.srt.live_update.kernels import (
    KernelAdapter,
    KernelBuild,
    validate_kernel_builds,
)
from sglang.srt.live_update.plan import FileChange, Level, Plan
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.srt.live_update.scheduler import LiveUpdateLoopReentry, RankScheduler
from sglang.srt.live_update.source_tree import (
    SourceTree,
    StaleTreeError,
    _PlanView,
    validate_rel_path,
)
from sglang.srt.live_update.stages import ResetRegistry, WeightCorruptedError
from sglang.srt.live_update.state_guard import (
    ResourceReport,
    Snapshot,
    StateGuard,
    agree,
    coverage_gaps,
)
from sglang.srt.live_update.swap import SwapReport

logger = logging.getLogger(__name__)

_UNRECOVERABLE_ERROR_TOKENS = (
    "illegal memory access",
    "illegal address",
    "device-side assert",
    "cudaerrorillegaladdress",
    "nccl",
    "communicator",
)


# Reserve space for the launch tree and the current head in addition to
# every reachable rollback target. Repeated digests still count as separate
# undo steps (they can carry different kernel bindings).
_ROLLBACK_LIMIT = 8
_TREE_LIMIT = _ROLLBACK_LIMIT + 2


class Phase(str, enum.Enum):
    CHECK = "check"
    PREPARE = "prepare"
    COMMIT = "commit"
    ROLLBACK = "rollback"
    RESTART = "restart"
    STATUS = "status"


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
    SWAP_AND_FLUSH = "swap_and_flush"
    REBUILD_AND_VERIFY = "rebuild_and_verify"
    REFRESH_BUDGET = "refresh_budget"
    FAST_UNDO = "fast_undo"
    FINALIZE = "finalize"
    UNDO = "undo"


class RankStepReply(msgspec.Struct, frozen=True, kw_only=True):
    rank: int
    pid: int
    generation: int
    tx_id: str
    step: RankStep
    ok: bool = True
    busy: bool = False
    weights_corrupted: bool = False
    error: str = ""
    record: Optional[StageRecord] = None
    previous_kernels: tuple[KernelBuild, ...] = ()
    can_stash_graph: bool = False
    stashed_graph_epoch: str = ""
    graph_stash_ready: bool = True
    resources: Optional[ResourceReport] = None
    free_after_swap: Optional[int] = None
    stash_intact: bool = False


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
    plan: Optional[Plan] = None
    status: Optional[LiveUpdateStatus] = None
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
    """Parent-process transport and lifecycle hooks implemented by the engine host."""

    def expected_processes(self) -> Sequence[tuple[ProcessRole, int, int, int]]:
        """Authoritative live ``(role, rank, pid, generation)`` roster."""

    def collect_records(self, deadline_s: float = 30.0) -> list[StageRecord]:
        """Snapshot StageRecords of HTTP, Detokenizer, all TP ranks, and WeightDaemon."""

    def run_rank_step(
        self,
        tx_id: str,
        step: RankStep,
        old_files: Optional[Mapping[str, Optional[str]]] = None,
        files: Optional[Mapping[str, Optional[str]]] = None,
        plan: Optional[Plan] = None,
        kernel_builds: Sequence[KernelBuild] = (),
        deadline_s: float = 120.0,
    ) -> list[RankStepReply]:
        """Broadcast ``step`` to every TP rank in lockstep and collect named replies."""

    def warm_restart(
        self,
        tree_digest: str,
        weight_digest: str,
        forward_digest: str,
        reload_weights: bool,
        invalidate_graph_archive: bool,
        active_kernels: Sequence[KernelBuild] = (),
        deadline_s: float = 120.0,
    ) -> None:
        """Respawn TP ranks and detokenizer on ``tree_digest`` while HTTP stays up (Part 2).

        Reuses ``WeightCacheDaemon`` (#53081 ``LoadSpec`` / #51486 ``SnapshotManifest``)
        when ``reload_weights`` is False, and forces a new weight generation when True.
        """


class _Deadline:
    def __init__(self, deadline_s: float) -> None:
        if not math.isfinite(deadline_s) or deadline_s <= 0.0:
            raise ValueError(
                f"deadline_s must be a positive finite number, got {deadline_s!r}"
            )
        self._start = time.monotonic()
        self._end = self._start + deadline_s

    def elapsed(self) -> float:
        return round(time.monotonic() - self._start, 4)

    def remaining(self, *, floor_s: float = 0.0) -> float:
        rem = self._end - time.monotonic()
        if rem <= 0.0:
            if floor_s > 0.0:
                return floor_s
            raise TimeoutError("live update deadline exceeded")
        return rem


def _plan_digest(p: Plan) -> str:
    encoded = json.dumps(msgspec.to_builtins(p), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _module_name_for_rel_path(rel_path: str) -> Optional[str]:
    norm = validate_rel_path(rel_path)
    if not norm.endswith(".py"):
        return None
    stem = norm[:-3]
    if stem == "__init__":
        return "sglang"
    if stem.endswith("/__init__"):
        return "sglang." + stem[: -len("/__init__")].replace("/", ".")
    return "sglang." + stem.replace("/", ".")


class _RankTx:
    def __init__(self, tx_id: str) -> None:
        self.tx_id = tx_id
        self.state = "quiesced"
        self.baseline_sig = b""
        self.swap_reports: list[SwapReport] = []
        self.kernel_undos: list[tuple[KernelAdapter, list[KernelBuild]]] = []
        self.unloaded_edited_modules: list[str] = []
        self.reenter_event_loop: bool = False
        self.before: Optional[Snapshot] = None
        self.pending_budget: Optional[int] = None


class RankUpdater:
    """Rank-local executor hosted inside each TP ``Scheduler`` process."""

    def __init__(
        self,
        rank: int,
        scheduler: RankScheduler,
        kernels: Sequence[KernelAdapter] = (),
        resets: Optional[ResetRegistry] = None,
        pid: Optional[int] = None,
        generation: int = 0,
        snapshot_fn: Callable[[], Optional[StageRecord]] = _recorder_mod.snapshot,
        module_lookup_fn: Optional[Callable[[str], Optional[types.ModuleType]]] = None,
        swap_apply_fn: Callable[..., SwapReport] = _swap_mod.apply,
        swap_verify_fn: Callable[..., None] = _swap_mod.verify,
        swap_rollback_fn: Callable[[SwapReport], None] = _swap_mod.rollback,
        teardown_fn: Callable[..., bytes] = _stages_mod.teardown_before_swap,
        rebuild_fn: Callable[..., None] = _stages_mod.rebuild,
        state_guard: Optional[StateGuard] = None,
    ):
        self._rank = rank
        self._scheduler = scheduler
        self._kernels = tuple(kernels)
        self._resets = resets if resets is not None else ResetRegistry()
        self._pid = os.getpid() if pid is None else pid
        self._generation = generation
        self._snapshot_fn = snapshot_fn
        self._module_lookup = (
            module_lookup_fn
            if module_lookup_fn is not None
            else lambda mod_name: sys.modules.get(mod_name)
        )
        self._swap_apply_fn = swap_apply_fn
        self._swap_verify_fn = swap_verify_fn
        self._swap_rollback_fn = swap_rollback_fn
        self._teardown_fn = teardown_fn
        self._rebuild_fn = rebuild_fn
        self._state_guard = state_guard
        self._tx: Optional[_RankTx] = None
        self._last_finalized_tx: str = ""

    @property
    def resets(self) -> ResetRegistry:
        return self._resets

    def _reply(
        self,
        tx_id: str,
        step: RankStep,
        *,
        ok: bool = True,
        busy: bool = False,
        weights_corrupted: bool = False,
        error: str = "",
        record: Optional[StageRecord] = None,
        previous_kernels: tuple[KernelBuild, ...] = (),
        can_stash_graph: bool = False,
        stashed_graph_epoch: str = "",
        graph_stash_ready: bool = True,
        resources: Optional[ResourceReport] = None,
        free_after_swap: Optional[int] = None,
        stash_intact: bool = False,
    ) -> RankStepReply:
        return RankStepReply(
            rank=self._rank,
            pid=self._pid,
            generation=self._generation,
            tx_id=tx_id,
            step=step,
            ok=ok,
            busy=busy,
            weights_corrupted=weights_corrupted,
            error=error,
            record=record,
            previous_kernels=previous_kernels,
            can_stash_graph=can_stash_graph,
            stashed_graph_epoch=stashed_graph_epoch,
            graph_stash_ready=graph_stash_ready,
            resources=resources,
            free_after_swap=free_after_swap,
            stash_intact=stash_intact,
        )

    def _require_tx(self, tx_id: str, expected_state: str) -> _RankTx:
        ctx = self._tx
        if ctx is None or ctx.tx_id != tx_id:
            raise RuntimeError(f"No active rank transaction for tx_id={tx_id!r}")
        if ctx.state != expected_state:
            raise RuntimeError(
                f"Invalid step order for tx_id={tx_id!r}: state={ctx.state!r}, expected={expected_state!r}"
            )
        return ctx

    def handle_step(
        self,
        tx_id: str,
        step: RankStep,
        old_files: Optional[Mapping[str, Optional[str]]] = None,
        files: Optional[Mapping[str, Optional[str]]] = None,
        plan: Optional[Plan] = None,
        kernel_builds: Sequence[KernelBuild] = (),
    ) -> RankStepReply:
        """Execute one lockstep barrier step on this rank without crashing Scheduler."""
        try:
            if step == RankStep.SNAPSHOT:
                return self._reply(tx_id, step, record=self._snapshot_fn())
            if step == RankStep.QUIESCE:
                return self._step_quiesce(tx_id)
            if step == RankStep.ABORT:
                return self._step_abort(tx_id)
            if step == RankStep.SWAP_AND_FLUSH:
                return self._step_swap_and_flush(
                    tx_id=tx_id,
                    old_files=old_files or {},
                    files=files or {},
                    plan=plan,
                    kernel_builds=kernel_builds,
                )
            if step == RankStep.REBUILD_AND_VERIFY:
                return self._step_rebuild_and_verify(tx_id=tx_id, plan=plan)
            if step == RankStep.REFRESH_BUDGET:
                return self._step_refresh_budget(tx_id=tx_id, plan=plan)
            if step == RankStep.FAST_UNDO:
                return self._step_fast_undo(tx_id=tx_id, plan=plan)
            if step == RankStep.FINALIZE:
                return self._step_finalize(tx_id)
            if step == RankStep.UNDO:
                return self._step_undo(tx_id)
            return self._reply(
                tx_id, step, ok=False, error=f"Unsupported rank step: {step}"
            )
        except LiveUpdateLoopReentry:
            raise
        except WeightCorruptedError as exc:
            return self._reply(
                tx_id, step, ok=False, weights_corrupted=True, error=str(exc)
            )
        except Exception as exc:
            intact = bool(getattr(self._scheduler, "stashed_graph_epoch", ""))
            return self._reply(
                tx_id,
                step,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                stash_intact=intact,
            )

    def _step_quiesce(self, tx_id: str) -> RankStepReply:
        if self._tx is not None:
            raise RuntimeError(
                f"Rank already holds active tx_id={self._tx.tx_id!r} (state={self._tx.state!r})"
            )
        if not self._scheduler.is_fully_idle():
            return self._reply(
                tx_id, RankStep.QUIESCE, ok=False, busy=True, error="engine is busy"
            )
        self._scheduler.set_live_update_gate(True)
        try:
            rec = self._snapshot_fn()
            if rec is None:
                rec = StageRecord(
                    pid=self._pid,
                    role=ProcessRole.RANK,
                    rank=self._rank,
                    generation=self._generation,
                    coverage_complete=False,
                )
            self._tx = _RankTx(tx_id)
            if self._state_guard is not None:
                self._tx.before = self._state_guard.snapshot()
            can_stash_fn = getattr(self._scheduler, "can_stash_cuda_graphs", None)
            can_stash = bool(can_stash_fn()) if callable(can_stash_fn) else False
            stashed_ep = str(getattr(self._scheduler, "stashed_graph_epoch", "") or "")
            return self._reply(
                tx_id,
                RankStep.QUIESCE,
                record=rec,
                can_stash_graph=can_stash,
                stashed_graph_epoch=stashed_ep,
                resources=(
                    self._tx.before.report if self._tx.before is not None else None
                ),
            )
        except Exception:
            self._scheduler.set_live_update_gate(False)
            self._tx = None
            raise

    def _step_abort(self, tx_id: str) -> RankStepReply:
        if self._tx is not None and self._tx.tx_id != tx_id:
            raise RuntimeError(
                f"Cannot abort tx_id={tx_id!r}; rank holds {self._tx.tx_id!r}"
            )
        if self._tx is not None and self._tx.state not in ("quiesced", "fast_undone"):
            raise RuntimeError(f"Cannot abort pre-release in state={self._tx.state!r}")
        if self._tx is not None and self._tx.pending_budget is not None:
            raise RuntimeError("DeepGEMM budget refresh still pending after fast undo")
        self._tx = None
        self._scheduler.set_live_update_gate(False)
        return self._reply(tx_id, RankStep.ABORT)

    def _activate_rank_kernels(
        self, ctx: _RankTx, kernel_builds: Sequence[KernelBuild]
    ) -> list[KernelBuild]:
        if not kernel_builds:
            return []
        if not self._kernels:
            raise RuntimeError(
                "Kernel builds provided with no KernelAdapter configured"
            )
        all_prev: list[KernelBuild] = []
        handled: set[str] = set()
        for adapter in self._kernels:
            matched = [
                b
                for b in kernel_builds
                if (b.family and b.family == adapter.family)
                or (not b.family and len(self._kernels) == 1)
            ]
            if not matched:
                continue
            prev = list(adapter.activate(matched))
            ctx.kernel_undos.append((adapter, prev))
            adapter.verify(matched)
            all_prev.extend(prev)
            handled.update(b.name for b in matched)
        unhandled = sorted({b.name for b in kernel_builds} - handled)
        if unhandled:
            raise RuntimeError(f"No KernelAdapter matched build(s): {unhandled}")
        return all_prev

    def _step_swap_and_flush(
        self,
        *,
        tx_id: str,
        old_files: Mapping[str, Optional[str]],
        files: Mapping[str, Optional[str]],
        plan: Optional[Plan],
        kernel_builds: Sequence[KernelBuild],
    ) -> RankStepReply:
        if plan is None:
            raise ValueError("RankStep.SWAP_AND_FLUSH requires a Plan")
        ctx = self._require_tx(tx_id, "quiesced")
        ctx.state = "swapping"
        ctx.reenter_event_loop = bool(plan.reenter_event_loop)

        graph_stash_ready = True
        if plan.level == Level.MODEL_FORWARD:
            stash_op = plan.graph_stash_op
            if stash_op.startswith("stash|") and callable(
                getattr(self._scheduler, "stash_cuda_graphs", None)
            ):
                _, prev_ep, _ = stash_op.split("|", 2)
                ctx.baseline_sig = self._scheduler.capture_model_signature()
                if plan.invalidate_graph_archive:
                    self._scheduler.invalidate_cuda_graph_archive()
                # Stash BEFORE clearing LRU caches so stash_cuda_graphs pins any
                # graph-referenced @lru_cache CUDA tensors before eviction.
                self._scheduler.stash_cuda_graphs(prev_ep, ctx.baseline_sig)
                _stages_mod.clear_sglang_lru_caches()
            elif stash_op.startswith("restore|") and callable(
                getattr(self._scheduler, "restore_stashed_cuda_graphs", None)
            ):
                ctx.baseline_sig = self._scheduler.capture_model_signature()
                _stages_mod.clear_sglang_lru_caches()
                if plan.invalidate_graph_archive:
                    self._scheduler.invalidate_cuda_graph_archive()
                self._scheduler.release_cuda_graphs(evict_stash=False)
            else:
                ctx.baseline_sig = self._teardown_fn(
                    scheduler=self._scheduler,
                    invalidate_archive=plan.invalidate_graph_archive,
                    release_graphs=True,
                )
        else:
            # Active CUDA graphs remain live on RUNTIME/SWAP_ONLY; leave any
            # @lru_cache holding CUDA tensors intact instead of reallocating/leaking.
            _stages_mod.clear_sglang_lru_caches(preserve_cuda_tensors=True)
            if plan.invalidate_graph_archive:
                self._scheduler.invalidate_cuda_graph_archive()
            ctx.baseline_sig = self._scheduler.capture_model_signature()

        for rel_path in sorted(files):
            new_src = files[rel_path]
            old_src = old_files.get(rel_path)
            mod_name = _module_name_for_rel_path(rel_path)
            if mod_name is None or new_src is None or old_src == new_src:
                continue
            mod = self._module_lookup(mod_name)
            if mod is None:
                ctx.unloaded_edited_modules.append(mod_name)
                continue
            if old_src is None:
                raise RuntimeError(
                    f"Loaded module {mod_name!r} has no baseline source in tree"
                )
            rep = self._swap_apply_fn(module=mod, old_src=old_src, new_src=new_src)
            ctx.swap_reports.append(rep)
            self._swap_verify_fn(module=mod, expected_src=new_src)

        prev_kernels = self._activate_rank_kernels(ctx, kernel_builds)
        self._resets.run_resets()
        if plan.level in (Level.RUNTIME, Level.MODEL_FORWARD) or bool(kernel_builds):
            if not self._scheduler.flush_cache():
                raise RuntimeError("Scheduler.flush_cache() refused while gated")

        if plan.level == Level.MODEL_FORWARD and plan.graph_stash_op:
            ready_fn = getattr(self._scheduler, "check_graph_stash_ready", None)
            if callable(ready_fn):
                graph_stash_ready = bool(ready_fn(plan.graph_stash_op))

        ctx.state = "swapped"
        stash_intact = bool(getattr(self._scheduler, "stashed_graph_epoch", ""))
        return self._reply(
            tx_id,
            RankStep.SWAP_AND_FLUSH,
            previous_kernels=tuple(prev_kernels),
            graph_stash_ready=graph_stash_ready,
            free_after_swap=(
                self._state_guard.available_bytes()
                if self._state_guard is not None and plan.level == Level.MODEL_FORWARD
                else None
            ),
            stash_intact=stash_intact,
        )

    def _step_rebuild_and_verify(
        self, *, tx_id: str, plan: Optional[Plan]
    ) -> RankStepReply:
        if plan is None:
            raise ValueError("RankStep.REBUILD_AND_VERIFY requires a Plan")
        ctx = self._require_tx(tx_id, "swapped")
        ctx.state = "rebuilding"
        if plan.level == Level.MODEL_FORWARD:
            stash_op = plan.graph_stash_op
            if stash_op.startswith("restore|") and callable(
                getattr(self._scheduler, "restore_stashed_cuda_graphs", None)
            ):
                _, target_ep = stash_op.split("|", 1)
                _stages_mod.clear_sglang_lru_caches()
                orig_sig = self._scheduler.restore_stashed_cuda_graphs(target_ep)
                self._scheduler.verify_model_signature(orig_sig)
                self._scheduler.verify_model_signature(ctx.baseline_sig)
            elif stash_op.startswith("stash|") and callable(
                getattr(self._scheduler, "stash_cuda_graphs", None)
            ):
                _, _, new_ep = stash_op.split("|", 2)
                # Always build a fresh AttentionBackend so B's graph metadata
                # never overwrites the stashed A backend's device buffers.
                # Keep the stash intact on failure so parent can coordinate FAST_UNDO.
                self._rebuild_fn(
                    scheduler=self._scheduler,
                    rerun=(Stage.BACKENDS, Stage.GRAPHS),
                    baseline_signature=ctx.baseline_sig,
                    resets=self._resets,
                )
                self._scheduler.current_graph_epoch = new_ep
            else:
                evict_fn = getattr(
                    self._scheduler, "evict_stashed_cuda_graphs", None
                )
                if callable(evict_fn):
                    evict_fn()
                self._rebuild_fn(
                    scheduler=self._scheduler,
                    rerun=plan.rerun,
                    baseline_signature=ctx.baseline_sig,
                    resets=self._resets,
                )
                if hasattr(self._scheduler, "current_graph_epoch"):
                    self._scheduler.current_graph_epoch = f"tx_{tx_id}"
            # Re-run resets after recapture/restore so warmup-populated caches (e.g. DSA budget) stay fresh.
            self._resets.run_resets()
        else:
            self._scheduler.verify_model_signature(ctx.baseline_sig)

        drifted = self._resets.verify_derived()
        if drifted:
            raise RuntimeError("Derived value mismatch: " + "; ".join(drifted))
        # Check AFTER all rebuild and derived-value callbacks so lazy imports cannot slip through!
        stale_imported = [
            m for m in ctx.unloaded_edited_modules if self._module_lookup(m) is not None
        ]
        if stale_imported:
            raise RuntimeError(
                f"Rebuild dynamically imported pre-write module(s) {stale_imported}; warm restart required"
            )
        resources = None
        if self._state_guard is not None:
            if ctx.before is None:
                raise RuntimeError("missing pre-update resource snapshot")
            changed = plan.level == Level.MODEL_FORWARD
            restoring = changed and plan.graph_stash_op.startswith("restore|")
            resources = self._state_guard.after_rebuild(
                ctx.before,
                graph_changed=changed,
                restoring_prior_graph=restoring,
            )
            if changed and resources.refresh_budget:
                ctx.pending_budget = resources.free_bytes
        ctx.state = "rebuilt"
        stash_intact = bool(getattr(self._scheduler, "stashed_graph_epoch", ""))
        return self._reply(
            tx_id,
            RankStep.REBUILD_AND_VERIFY,
            resources=resources,
            stash_intact=stash_intact,
        )

    def _step_refresh_budget(
        self, *, tx_id: str, plan: Optional[Plan]
    ) -> RankStepReply:
        ctx = self._tx
        if ctx is None or ctx.tx_id != tx_id:
            raise RuntimeError(f"No active rank transaction for tx_id={tx_id!r}")
        if ctx.state not in ("rebuilt", "fast_undone"):
            raise RuntimeError(
                f"Invalid step order for tx_id={tx_id!r}: state={ctx.state!r}"
            )
        amount = plan.group_free_bytes if plan is not None else None
        if (
            self._state_guard is None
            or ctx.pending_budget is None
            or amount is None
            or not 0 <= amount <= ctx.pending_budget
        ):
            raise RuntimeError("unexpected group memory budget")
        self._state_guard.refresh(amount)
        ctx.pending_budget = None
        return self._reply(tx_id, RankStep.REFRESH_BUDGET)

    def _step_fast_undo(self, *, tx_id: str, plan: Optional[Plan]) -> RankStepReply:
        """Restore the 1-slot stashed previous version in-process without evicting it."""
        if plan is None or not plan.graph_stash_op.startswith("stash|"):
            raise RuntimeError("FAST_UNDO requires an active stash|<prev>|<new> plan")
        ctx = self._tx
        if ctx is None or ctx.tx_id != tx_id:
            raise RuntimeError(f"No active rank transaction for tx_id={tx_id!r}")
        if ctx.state not in ("swapped", "rebuilding", "rebuilt"):
            raise RuntimeError(
                f"Cannot fast-undo tx_id={tx_id!r} from state={ctx.state!r}"
            )
        _, prev_ep, _ = plan.graph_stash_op.split("|", 2)
        restore_fn = getattr(self._scheduler, "restore_stashed_cuda_graphs", None)
        if not callable(restore_fn):
            raise RuntimeError("Scheduler does not support stashed graph restoration")
        if str(getattr(self._scheduler, "stashed_graph_epoch", "") or "") != prev_ep:
            raise RuntimeError(
                f"Stashed graph epoch missing or mismatched for FAST_UNDO (expected {prev_ep!r})"
            )

        ctx.pending_budget = None
        self._scheduler.release_cuda_graphs(evict_stash=False)
        for adapter, prev in reversed(ctx.kernel_undos):
            adapter.activate(prev)
        ctx.kernel_undos.clear()
        for rep in reversed(ctx.swap_reports):
            _stages_mod.clear_sglang_lru_caches()
            self._swap_rollback_fn(rep)
        ctx.swap_reports.clear()

        _stages_mod.clear_sglang_lru_caches()
        orig_sig = restore_fn(prev_ep)
        self._scheduler.verify_model_signature(orig_sig)
        self._scheduler.verify_model_signature(ctx.baseline_sig)
        self._resets.run_resets()
        drifted = self._resets.verify_derived()
        if drifted:
            raise RuntimeError("Derived value mismatch after FAST_UNDO: " + "; ".join(drifted))

        resources = None
        if self._state_guard is not None:
            if ctx.before is None:
                raise RuntimeError("missing pre-update resource snapshot for FAST_UNDO")
            resources = self._state_guard.after_rebuild(
                ctx.before, graph_changed=True, restoring_prior_graph=True
            )
            if resources.refresh_budget:
                ctx.pending_budget = resources.free_bytes
        ctx.state = "fast_undone"
        return self._reply(tx_id, RankStep.FAST_UNDO, resources=resources)

    def _step_finalize(self, tx_id: str) -> RankStepReply:
        if self._tx is None and self._last_finalized_tx == tx_id:
            return self._reply(tx_id, RankStep.FINALIZE)
        ctx = self._require_tx(tx_id, "rebuilt")
        if ctx.pending_budget is not None:
            raise RuntimeError("DeepGEMM budget refresh still pending")
        need_reentry = bool(getattr(ctx, "reenter_event_loop", False))
        self._tx = None
        self._last_finalized_tx = tx_id
        _recorder_mod.clear_code_lookups()
        self._scheduler.set_live_update_gate(False)
        if need_reentry and hasattr(self._scheduler, "request_event_loop_reentry"):
            self._scheduler.request_event_loop_reentry()
        return self._reply(tx_id, RankStep.FINALIZE)

    def _step_undo(self, tx_id: str) -> RankStepReply:
        ctx = self._tx
        errs: list[str] = []
        if ctx is not None and ctx.tx_id == tx_id:
            for adapter, prev in reversed(ctx.kernel_undos):
                try:
                    adapter.activate(prev)
                except Exception as exc:
                    errs.append(f"kernel_undo: {exc}")
            for rep in reversed(ctx.swap_reports):
                try:
                    self._swap_rollback_fn(rep)
                except Exception as exc:
                    errs.append(f"swap_undo: {exc}")
            self._tx = None
        evict_fn = getattr(self._scheduler, "evict_stashed_cuda_graphs", None)
        if callable(evict_fn):
            try:
                evict_fn()
            except Exception as exc:
                errs.append(f"graph_stash_evict: {exc}")
        return self._reply(tx_id, RankStep.UNDO, ok=not errs, error="; ".join(errs))


class _PendingBundle(msgspec.Struct, frozen=True, kw_only=True):
    prepared: PreparedUpdate
    staged_tree: Any
    old_files: dict[str, Optional[str]]
    files: dict[str, Optional[str]]
    raw_patch: dict[str, Optional[bytes]]
    roster: tuple[tuple[ProcessRole, int, int, int], ...]


class _CommittedEntry(msgspec.Struct, frozen=True, kw_only=True):
    prev_digest: str
    head_digest: str
    undo_bytes: dict[str, Optional[bytes]]
    previous_kernels: tuple[KernelBuild, ...] = ()
    activated_names: tuple[str, ...] = ()
    loaded_kernels: tuple[str, ...] = ()
    worker_generation: Optional[int] = None
    prev_graph_epoch: str = ""
    new_graph_epoch: str = ""


class LiveUpdateManager:
    """Parent-process coordinator serialized across admin requests."""

    def __init__(
        self,
        source_tree: SourceTree,
        supervisor: WorkerSupervisor,
        kernels: Sequence[KernelAdapter] = (),
        plan_fn: Callable[..., Plan] = _plan_mod.plan,
        backend_certified: bool = False,
        allow_live_runtime: bool = False,
        require_state_guard: bool = False,
    ):
        self._source_tree = source_tree
        self._supervisor = supervisor
        self._kernels = tuple(kernels)
        self._plan_fn = plan_fn
        self._backend_certified = backend_certified
        self._allow_live_runtime = allow_live_runtime
        self._require_state_guard = require_state_guard
        self._last_gaps: tuple[str, ...] = ()

        self._lock = threading.Lock()
        self._state = EngineState.SERVING
        self._last_good_digest = source_tree.digest()
        self._last_good_w = source_tree.weight_digest()
        self._last_good_f = source_tree.forward_digest()
        self._launch_digest = self._last_good_digest
        self._retained_trees: dict[str, dict[str, bytes]] = {
            self._last_good_digest: source_tree.read_all_bytes()
        }
        self._weights_tainted = False
        self._pending: Optional[_PendingBundle] = None
        self._history: deque[_CommittedEntry] = deque(maxlen=_ROLLBACK_LIMIT)
        self._active_kernels: dict[str, KernelBuild] = {}
        self._graph_epoch: str = "boot"
        self._last_quiesce_replies: list[RankStepReply] = []
        self._last_swap_stash_ready: bool = True
        self._updates = 0
        self._last_error = ""
        self._published_status = self._build_status()

    def _build_status(self) -> LiveUpdateStatus:
        return LiveUpdateStatus(
            tree_digest=self._last_good_digest,
            enabled=True,
            ready=True,
            state=self._state,
            weight_digest=self._last_good_w,
            forward_digest=self._last_good_f,
            updates=self._updates,
            rollback_depth=len(self._history),
            retained_versions=len(self._retained_trees),
            loaded_kernels={
                name: b.digest
                for name, b in sorted(self._active_kernels.items())
                if not b.is_baseline
            },
            last_error=self._last_error,
        )

    def _publish_state(
        self, state: EngineState, *, last_error: Optional[str] = None
    ) -> LiveUpdateStatus:
        self._state = state
        if last_error is not None:
            self._last_error = last_error
        self._published_status = self._build_status()
        return self.status()

    def status(self) -> LiveUpdateStatus:
        """O(1) coherent snapshot reported in ``/server_info`` (never blocks serving)."""
        snap = self._published_status
        return msgspec.structs.replace(snap, loaded_kernels=dict(snap.loaded_kernels))

    def _fail_unlocked(
        self,
        message: str,
        *,
        tx_id: str = "",
        error_code: str = "",
    ) -> LiveUpdateReply:
        """Build a failure reply without mutating state owned by the lock holder."""
        st = self.status()
        return LiveUpdateReply(
            success=False,
            message=message,
            tx_id=tx_id,
            error_code=error_code,
            tree_digest=st.tree_digest,
            status=st,
        )

    def _fail(
        self,
        message: str,
        *,
        tx_id: str = "",
        error_code: str = "",
        plan: Optional[Plan] = None,
        seconds: Optional[dict[str, float]] = None,
    ) -> LiveUpdateReply:
        st = self._publish_state(self._state, last_error=message)
        return LiveUpdateReply(
            success=False,
            message=message,
            tx_id=tx_id,
            error_code=error_code,
            tree_digest=st.tree_digest,
            plan=plan,
            status=msgspec.structs.replace(st, loaded_kernels=dict(st.loaded_kernels)),
            seconds=seconds or {},
        )

    def execute(
        self,
        phase: Phase,
        base_digest: str = "",
        target_digest: str = "",
        tx_id: str = "",
        files: Optional[Mapping[str, Optional[str]]] = None,
        deadline_s: float = 120.0,
        force_reload_weights: bool = False,
    ) -> LiveUpdateReply:
        """Unified dispatcher invoked by the HTTP / TokenizerManager control route."""
        if phase == Phase.STATUS:
            st = self.status()
            return LiveUpdateReply(
                success=True,
                message=st.state.value,
                tree_digest=st.tree_digest,
                status=st,
            )
        if phase == Phase.CHECK:
            return self.check(files=files or {}, deadline_s=deadline_s)
        if phase == Phase.PREPARE:
            return self.prepare(
                files=files or {}, base_digest=base_digest, deadline_s=deadline_s
            )
        if phase == Phase.COMMIT:
            return self.commit(
                base_digest=base_digest,
                tx_id=tx_id,
                files=files,
                deadline_s=deadline_s,
            )
        if phase == Phase.ROLLBACK:
            return self.rollback(
                tx_id=tx_id, base_digest=base_digest, deadline_s=deadline_s
            )
        if phase == Phase.RESTART:
            return self.restart(
                base_digest=base_digest,
                target_digest=target_digest,
                files=files,
                deadline_s=deadline_s,
                force_reload_weights=force_reload_weights,
            )
        return self._fail_unlocked(f"Unknown phase: {phase}")

    def _sorted_roster(self) -> tuple[tuple[ProcessRole, int, int, int], ...]:
        roster = tuple(
            sorted(
                self._supervisor.expected_processes(),
                key=lambda item: (item[0].value, item[1], item[2], item[3]),
            )
        )
        if not any(role == ProcessRole.RANK for role, _, _, _ in roster):
            raise RuntimeError("WorkerSupervisor reported zero rank processes")
        return roster

    @staticmethod
    def _expected_ranks(
        roster: Sequence[tuple[ProcessRole, int, int, int]],
    ) -> tuple[tuple[int, int, int], ...]:
        ranks = tuple(
            (rank, pid, gen)
            for role, rank, pid, gen in roster
            if role == ProcessRole.RANK
        )
        if not ranks:
            raise RuntimeError("No TP rank processes in roster")
        return ranks

    def _verify_records_quorum(
        self,
        records: Sequence[StageRecord],
        roster: Sequence[tuple[ProcessRole, int, int, int]],
    ) -> None:
        got = [(r.role, r.rank, r.pid, r.generation) for r in records]
        if len(got) != len(set(got)):
            raise RuntimeError(f"Duplicate StageRecord entries: {got}")
        if set(got) != set(roster):
            raise RuntimeError(
                f"StageRecord quorum mismatch: expected {list(roster)}, got {got}"
            )

    def _call_rank_quorum(
        self,
        *,
        expected_ranks: Sequence[tuple[int, int, int]],
        tx_id: str,
        step: RankStep,
        budget: _Deadline,
        floor_s: float = 0.0,
        destructive: bool = False,
        old_files: Optional[Mapping[str, Optional[str]]] = None,
        files: Optional[Mapping[str, Optional[str]]] = None,
        plan: Optional[Plan] = None,
        kernel_builds: Sequence[KernelBuild] = (),
    ) -> tuple[bool, list[RankStepReply], str]:
        try:
            replies = list(
                self._supervisor.run_rank_step(
                    tx_id=tx_id,
                    step=step,
                    old_files=old_files,
                    files=files,
                    plan=plan,
                    kernel_builds=kernel_builds,
                    deadline_s=budget.remaining(floor_s=floor_s),
                )
            )
        except Exception as exc:
            if destructive:
                self._weights_tainted = True
            return (
                False,
                [],
                f"{step.value} transport error: {type(exc).__name__}: {exc}",
            )

        if any(r.weights_corrupted for r in replies):
            self._weights_tainted = True
        got_ids = [(r.rank, r.pid, r.generation) for r in replies]
        if len(got_ids) != len(expected_ranks) or set(got_ids) != set(expected_ranks):
            if destructive:
                self._weights_tainted = True
            return (
                False,
                replies,
                f"{step.value} quorum mismatch: expected {list(expected_ranks)}, got {got_ids}",
            )
        for rep in replies:
            if rep.tx_id != tx_id or rep.step != step:
                if destructive:
                    self._weights_tainted = True
                return (
                    False,
                    replies,
                    f"{step.value} reply envelope mismatch: ({rep.tx_id!r}, {rep.step!r})",
                )
        failed = [r for r in replies if not r.ok]
        if failed:
            err = "; ".join(f"rank {r.rank}: {r.error or 'failed'}" for r in failed)
            return False, replies, err
        return True, replies, ""

    @staticmethod
    def _decode_patch_to_text(
        raw_map: Mapping[str, Optional[bytes]],
    ) -> dict[str, Optional[str]]:
        out: dict[str, Optional[str]] = {}
        for p, val in raw_map.items():
            if val is None:
                out[p] = None
            else:
                try:
                    out[p] = val.decode("utf-8")
                except UnicodeDecodeError:
                    out[p] = f"<binary:{hashlib.sha256(val).hexdigest()}>"
        return out

    def _stage_and_plan_bytes(
        self,
        *,
        base_digest: str,
        raw_patch: Mapping[str, Optional[bytes]],
        budget: _Deadline,
        override_records: Optional[Sequence[StageRecord]] = None,
        materialize: bool = False,
    ) -> tuple[
        SourceTree | _PlanView,
        dict[str, Optional[str]],
        dict[str, Optional[str]],
        dict[str, Optional[bytes]],
        Plan,
        str,
        str,
        tuple[tuple[ProcessRole, int, int, int], ...],
        list[StageRecord],
    ]:
        # Only the built-in planner knows how to read an in-memory candidate.
        # Compilers and external planners always receive a real scratch tree.
        stage = (
            self._source_tree.stage_for_plan
            if not materialize and self._plan_fn is _plan_mod.plan
            else self._source_tree.stage_bytes
        )
        staged = stage(raw_patch, base_digest=base_digest)
        try:
            norm_raw = {validate_rel_path(k): v for k, v in raw_patch.items()}
            old_raw = {p: self._source_tree.read_bytes(p) for p in norm_raw}
            old_text = self._decode_patch_to_text(old_raw)
            new_text = self._decode_patch_to_text(norm_raw)
            changes = [
                FileChange(path=p, old=old_text[p], new=new_text[p])
                for p in sorted(norm_raw)
                if old_raw[p] != norm_raw[p]
            ]
            roster = self._sorted_roster()
            records = (
                list(override_records)
                if override_records is not None
                else list(
                    self._supervisor.collect_records(deadline_s=budget.remaining())
                )
            )
            self._verify_records_quorum(records, roster)
            cand_w = staged.weight_digest()
            cand_f = staged.forward_digest()
            w_changed = cand_w != self._last_good_w
            f_changed = cand_f != self._last_good_f
            computed_plan = self._plan_fn(
                changes=changes,
                records=records,
                source_tree=staged,
                kernels=self._kernels,
                expected_processes=list(roster),
                weight_changed=w_changed,
                forward_changed=f_changed,
                backend_certified=self._backend_certified,
                allow_live_runtime=self._allow_live_runtime,
            )
            return (
                staged,
                old_text,
                new_text,
                norm_raw,
                computed_plan,
                cand_w,
                cand_f,
                roster,
                records,
            )
        except Exception:
            staged.discard_staged()
            raise

    @staticmethod
    def _encode_text_patch(
        files: Mapping[str, Optional[str]],
    ) -> dict[str, Optional[bytes]]:
        out: dict[str, Optional[bytes]] = {}
        for k, v in files.items():
            if v is not None and not isinstance(v, str):
                raise TypeError(
                    f"File content for {k!r} must be str or None, got {type(v).__name__}"
                )
            out[validate_rel_path(k)] = v.encode("utf-8") if v is not None else None
        return out

    def _discard_pending(self) -> None:
        if self._pending is not None:
            try:
                self._pending.staged_tree.discard_staged()
            except Exception:
                pass
            self._pending = None

    def check(
        self, files: Mapping[str, Optional[str]], deadline_s: float = 30.0
    ) -> LiveUpdateReply:
        """Plan ``files`` against every process's stage records; changes nothing."""
        try:
            budget = _Deadline(deadline_s)
        except Exception as exc:
            return self._fail_unlocked(str(exc), error_code="bad_request")
        if not self._lock.acquire(blocking=False):
            return self._fail_unlocked(
                f"another update is in progress ({self.status().state.value})"
            )
        try:
            raw_patch = self._encode_text_patch(files)
            active = self._source_tree.digest()
            staged, _, _, _, p, _, _, _, _ = self._stage_and_plan_bytes(
                base_digest=active, raw_patch=raw_patch, budget=budget
            )
            staged.discard_staged()
            return LiveUpdateReply(
                success=True,
                message=p.level.value,
                tree_digest=active,
                plan=p,
                status=self.status(),
                seconds={"check": budget.elapsed()},
            )
        except Exception as exc:
            return self._fail(str(exc), seconds={"check": budget.elapsed()})
        finally:
            self._lock.release()

    def prepare(
        self,
        files: Mapping[str, Optional[str]],
        base_digest: str,
        deadline_s: float = 120.0,
    ) -> LiveUpdateReply:
        """Stage ``files`` and build affected kernels out-of-process while serving (Part 4)."""
        try:
            budget = _Deadline(deadline_s)
        except Exception as exc:
            return self._fail_unlocked(str(exc), error_code="bad_request")
        if not self._lock.acquire(blocking=False):
            return self._fail_unlocked(
                f"another update is in progress ({self.status().state.value})"
            )
        prior = self._state
        staged: Optional[SourceTree | _PlanView] = None
        try:
            if self._state == EngineState.UNHEALTHY:
                return self._fail(
                    f"engine is UNHEALTHY ({self._last_error}); invoke restart first"
                )
            raw_patch = self._encode_text_patch(files)
            self._discard_pending()
            # Plan with zero-copy in-memory _PlanView first; only materialize an on-disk
            # staging directory when a kernel adapter actually needs to compile staged files.
            (
                staged,
                old_files,
                norm_files,
                norm_raw,
                p,
                cand_w,
                cand_f,
                roster,
                records,
            ) = self._stage_and_plan_bytes(
                base_digest=base_digest,
                raw_patch=raw_patch,
                budget=budget,
                materialize=False,
            )
            if p.level in (Level.WARM_RESTART, Level.WEIGHT, Level.FULL_RESTART):
                staged.discard_staged()
                return LiveUpdateReply(
                    success=True,
                    message=f"plan requires {p.level.value}",
                    tx_id="",
                    tree_digest=self._last_good_digest,
                    plan=p,
                    status=self.status(),
                    seconds={"prepare": budget.elapsed()},
                )

            self._publish_state(EngineState.PREPARING)
            active_specs = tuple(sorted({k for r in records for k in r.loaded_kernels}))
            if p.kernel_paths and not isinstance(staged, SourceTree):
                disk_staged = self._source_tree.stage_bytes(
                    norm_raw, base_digest=base_digest
                )
                staged.discard_staged()
                staged = disk_staged
            built_kernels = self._build_kernels_for_plan(staged, p, active_specs)
            tx_id = uuid.uuid4().hex[:12]
            prep = PreparedUpdate(
                tx_id=tx_id,
                base_digest=base_digest,
                candidate_digest=staged.digest(),
                weight_digest=cand_w,
                forward_digest=cand_f,
                plan=p,
                loaded_kernels=active_specs,
                kernel_builds=built_kernels,
            )
            self._pending = _PendingBundle(
                prepared=prep,
                staged_tree=staged,
                old_files=old_files,
                files=norm_files,
                raw_patch=norm_raw,
                roster=roster,
            )
            staged = None
            st = self._publish_state(EngineState.SERVING)
            return LiveUpdateReply(
                success=True,
                message="prepared",
                tx_id=tx_id,
                tree_digest=st.tree_digest,
                plan=p,
                status=st,
                seconds={"prepare": budget.elapsed()},
            )
        except Exception as exc:
            self._publish_state(prior)
            if staged is not None:
                staged.discard_staged()
            return self._fail(str(exc), seconds={"prepare": budget.elapsed()})
        finally:
            self._lock.release()

    def _build_kernels_for_plan(
        self,
        staged: SourceTree,
        p: Plan,
        active_specs: Sequence[str],
    ) -> tuple[KernelBuild, ...]:
        if not p.kernel_paths:
            return ()
        all_builds: list[KernelBuild] = []
        covered: set[str] = set()
        for adapter in self._kernels:
            owned = [path for path in p.kernel_paths if adapter.owns(path)]
            if not owned:
                continue
            covered.update(owned)
            builds = list(
                adapter.prepare(
                    staged_tree=staged,
                    changed_paths=owned,
                    active_kernels=active_specs,
                )
            )
            if not builds:
                raise RuntimeError(
                    f"KernelAdapter {type(adapter).__name__} returned empty builds for {owned}"
                )
            validate_kernel_builds(builds, allow_baseline=False)
            all_builds.extend(builds)
        uncovered = sorted(set(p.kernel_paths) - covered)
        if uncovered:
            raise RuntimeError(f"No KernelAdapter owned kernel_paths: {uncovered}")
        validate_kernel_builds(all_builds, allow_baseline=False)
        return tuple(all_builds)

    def _resolve_commit_bundle(
        self,
        *,
        base_digest: str,
        tx_id: str,
        files: Optional[Mapping[str, Optional[str]]],
        budget: _Deadline,
    ) -> tuple[_PendingBundle, bool]:
        active = self._source_tree.digest()
        if base_digest != active:
            raise StaleTreeError(
                f"stale base_digest {base_digest!r} != current {active!r}"
            )
        if tx_id:
            b = self._pending
            if b is None or b.prepared.tx_id != tx_id:
                raise RuntimeError(f"Unknown or expired prepared tx_id {tx_id!r}")
            if b.prepared.base_digest != active:
                self._discard_pending()
                raise StaleTreeError("prepared update base_digest is stale")
            if files is not None:
                if self._encode_text_patch(files) != b.raw_patch:
                    raise RuntimeError(
                        f"commit files do not match immutable prepared tx_id {tx_id!r}"
                    )
            if self._sorted_roster() != b.roster:
                self._discard_pending()
                raise RuntimeError(
                    f"process roster changed since prepare for tx_id {tx_id!r}"
                )
            if b.prepared.plan.kernel_paths:
                validate_kernel_builds(b.prepared.kernel_builds, allow_baseline=False)
            return b, True

        if files is None:
            raise ValueError("commit requires either tx_id or files")
        raw_patch = self._encode_text_patch(files)
        self._discard_pending()
        (
            staged,
            old_files,
            norm_files,
            norm_raw,
            p,
            cand_w,
            cand_f,
            roster,
            records,
        ) = self._stage_and_plan_bytes(
            base_digest=base_digest, raw_patch=raw_patch, budget=budget
        )
        if p.kernel_paths and p.level not in (
            Level.WARM_RESTART,
            Level.WEIGHT,
            Level.FULL_RESTART,
        ):
            staged.discard_staged()
            raise RuntimeError("kernel edits require phase='prepare' before commit")
        active_specs = tuple(sorted({k for r in records for k in r.loaded_kernels}))
        prep = PreparedUpdate(
            tx_id=uuid.uuid4().hex[:12],
            base_digest=base_digest,
            candidate_digest=staged.digest(),
            weight_digest=cand_w,
            forward_digest=cand_f,
            plan=p,
            loaded_kernels=active_specs,
        )
        return (
            _PendingBundle(
                prepared=prep,
                staged_tree=staged,
                old_files=old_files,
                files=norm_files,
                raw_patch=norm_raw,
                roster=roster,
            ),
            False,
        )

    def _abort_or_recover(
        self,
        *,
        expected_ranks: Sequence[tuple[int, int, int]],
        tx_id: str,
        plan: Plan,
        timings: dict[str, float],
        error: str,
        budget: _Deadline,
    ) -> LiveUpdateReply:
        ok, _, abort_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.ABORT,
            budget=budget,
            floor_s=5.0,
        )
        if not ok:
            return self._recover_to_last_good(
                tx_id=tx_id,
                plan=plan,
                timings=timings,
                error=f"{error}; abort failed ({abort_err})",
                budget=budget,
            )
        self._publish_state(EngineState.SERVING)
        return self._fail(
            f"aborted before release: {error}",
            tx_id=tx_id,
            plan=plan,
            seconds=timings,
        )

    def _recover_to_last_good(
        self,
        *,
        tx_id: str,
        plan: Optional[Plan],
        timings: dict[str, float],
        error: str,
        budget: _Deadline,
    ) -> LiveUpdateReply:
        target = self._last_good_digest
        reload_w = self._weights_tainted or (plan is not None and plan.reload_weights)
        if reload_w:
            self._weights_tainted = True
        self._publish_state(EngineState.UNHEALTHY, last_error=error)
        notes: list[str] = []

        try:
            self._supervisor.run_rank_step(
                tx_id=tx_id,
                step=RankStep.UNDO,
                deadline_s=budget.remaining(floor_s=5.0),
            )
        except Exception as exc:
            notes.append(f"undo: {exc}")

        self._discard_pending()
        tree_ok = False
        try:
            tree_ok = self._restore_tree_snapshot(target)
        except Exception as exc:
            notes.append(f"restore_tree: {exc}")

        sup_ok = False
        if tree_ok:
            try:
                self._supervisor.warm_restart(
                    tree_digest=target,
                    weight_digest=self._source_tree.weight_digest(),
                    forward_digest=self._source_tree.forward_digest(),
                    reload_weights=reload_w,
                    invalidate_graph_archive=True,
                    active_kernels=tuple(self._active_kernels.values()),
                    deadline_s=budget.remaining(floor_s=15.0),
                )
                sup_ok = True
            except Exception as exc:
                notes.append(f"supervisor: {exc}")

        if tree_ok and sup_ok:
            if reload_w:
                self._weights_tainted = False
            self._graph_epoch = "boot"
            self._publish_state(EngineState.SERVING)
            msg = f"failed after release; recovered on {target}: {error}"
        else:
            detail = "; ".join(notes) or "state diverged"
            msg = f"failed ({error}) and recovery incomplete ({detail})"
        return self._fail(msg, tx_id=tx_id, plan=plan, seconds=timings)

    def _remember_tree(
        self, digest: str, base_digest: str, patch: Mapping[str, Optional[bytes]]
    ) -> None:
        """Publish a verified head only after the transaction has succeeded.

        Snapshot dictionaries share immutable file bytes. Their insertion order
        tracks activation order, including rollbacks and same-digest restarts.
        Update the undo stack before calling this so eviction sees its new pins.
        """
        trees = self._retained_trees
        if digest in trees:
            snapshot = trees.pop(digest)
        elif base_digest in trees:
            snapshot = trees[base_digest].copy()
            for path, data in patch.items():
                if data is None:
                    snapshot.pop(path, None)
                elif snapshot.get(path) != data:
                    snapshot[path] = data
        else:
            # The working tree diverged from all known versions. Never derive
            # a snapshot from a different base, even during recovery.
            snapshot = self._source_tree.read_all_bytes()
        trees[digest] = snapshot
        self._last_good_digest = digest
        if len(trees) > _TREE_LIMIT:
            pinned = {self._launch_digest, digest}
            pinned.update(entry.prev_digest for entry in self._history)
            oldest = next(key for key in trees if key not in pinned)
            del trees[oldest]

    def _snapshot_patch(
        self, active: str, target: Mapping[str, bytes]
    ) -> dict[str, Optional[bytes]]:
        current = self._retained_trees.get(active)
        if current is None:
            # A failed write can leave the disk on an unpublished version.
            current = self._source_tree.read_all_bytes()
        patch: dict[str, Optional[bytes]] = {
            p: None for p in current if p not in target
        }
        for path, raw in target.items():
            if current.get(path) != raw:
                patch[path] = raw
        return patch

    def _restore_tree_snapshot(self, target_digest: str) -> bool:
        active = self._source_tree.digest()
        if active == target_digest:
            return True
        snap = self._retained_trees.get(target_digest)
        if snap is None:
            return False
        self._source_tree.write_bytes(self._snapshot_patch(active, snap))
        return self._source_tree.digest() == target_digest

    def _quiesce_and_recheck(
        self,
        *,
        expected_ranks: Sequence[tuple[int, int, int]],
        roster: Sequence[tuple[ProcessRole, int, int, int]],
        tx_id: str,
        base_digest: str,
        raw_patch: Mapping[str, Optional[bytes]],
        expected_plan: Plan,
        expected_w: str,
        expected_f: str,
        expected_loaded_kernels: Optional[tuple[str, ...]],
        timings: dict[str, float],
        budget: _Deadline,
        on_fail_cleanup: Callable[[bool], None],
    ) -> Optional[LiveUpdateReply]:
        tq = time.monotonic()
        self._last_quiesce_replies = []
        q_ok, q_replies, q_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.QUIESCE,
            budget=budget,
        )
        timings["quiesce"] = round(time.monotonic() - tq, 4)
        if q_ok:
            self._last_quiesce_replies = list(q_replies)
        if not q_ok:
            failed = [r for r in q_replies if not r.ok]
            only_busy = (
                bool(failed)
                and all(r.busy for r in failed)
                and len(q_replies) == len(expected_ranks)
            )
            on_fail_cleanup(only_busy)
            return self._abort_or_recover(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                plan=expected_plan,
                timings=timings,
                error=q_err,
                budget=budget,
            )

        try:
            checked = agree(
                [r.resources for r in q_replies], required=self._require_state_guard
            )
            if (
                checked is not None
                and expected_plan.level == Level.MODEL_FORWARD
                and checked.capture_min_bytes > 0
                and checked.free_bytes < checked.capture_min_bytes
            ):
                logger.warning(
                    "Live update pre-teardown notice: min free=%d < capture_min=%d bytes; "
                    "will verify actual headroom after graph stash/release.",
                    checked.free_bytes,
                    checked.capture_min_bytes,
                )
            if self._sorted_roster() != tuple(roster):
                raise RuntimeError("process roster changed during quiesce")
            rank_records = [r.record for r in q_replies if r.record is not None]
            non_rank = [
                r
                for r in self._supervisor.collect_records(deadline_s=budget.remaining())
                if r.role != ProcessRole.RANK
            ]
            combined_records = [*non_rank, *rank_records]
            if expected_plan.kernel_paths and expected_loaded_kernels is not None:
                fresh_specs = tuple(
                    sorted({k for r in combined_records for k in r.loaded_kernels})
                )
                if fresh_specs != expected_loaded_kernels:
                    raise RuntimeError(
                        f"loaded kernel specializations changed since prepare: {expected_loaded_kernels} -> {fresh_specs}"
                    )
            staged, _, _, _, fresh_plan, cand_w, cand_f, _, _ = (
                self._stage_and_plan_bytes(
                    base_digest=base_digest,
                    raw_patch=raw_patch,
                    budget=budget,
                    override_records=combined_records,
                )
            )
            staged.discard_staged()
            if cand_w != expected_w or cand_f != expected_f:
                raise RuntimeError("candidate boundary digest changed since prepare")
            if _plan_digest(fresh_plan) != _plan_digest(expected_plan):
                raise RuntimeError(
                    f"plan changed after quiesce ({expected_plan.level.value} -> {fresh_plan.level.value})"
                )
        except Exception as exc:
            on_fail_cleanup(False)
            return self._abort_or_recover(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                plan=expected_plan,
                timings=timings,
                error=str(exc),
                budget=budget,
            )
        return None

    @staticmethod
    def _unanimous_previous_kernels(
        replies: Sequence[RankStepReply],
    ) -> tuple[KernelBuild, ...]:
        if not replies:
            return ()
        first = replies[0].previous_kernels
        sig0 = [(b.name, b.digest) for b in first]
        for rep in replies[1:]:
            if [(b.name, b.digest) for b in rep.previous_kernels] != sig0:
                raise RuntimeError(
                    f"Rank {rep.rank} reported divergent previous kernel bindings"
                )
        validate_kernel_builds(first, allow_baseline=True)
        return first

    @staticmethod
    def _is_recoverable_error(error: str) -> bool:
        low = error.lower()
        return not any(tok in low for tok in _UNRECOVERABLE_ERROR_TOKENS)

    def _fast_undo_or_recover(
        self,
        *,
        expected_ranks: Sequence[tuple[int, int, int]],
        tx_id: str,
        plan: Plan,
        timings: dict[str, float],
        error: str,
        budget: _Deadline,
        replies: Sequence[RankStepReply] = (),
    ) -> LiveUpdateReply:
        """Restore the 1-slot stashed version in-process on recoverable rejection;
        fall back to warm restart when the stash is unavailable or restoration fails."""
        can_try = (
            plan.level == Level.MODEL_FORWARD
            and plan.graph_stash_op.startswith("stash|")
            and not self._weights_tainted
            and self._is_recoverable_error(error)
            and len(replies) == len(expected_ranks)
            and all(
                r.stash_intact and not r.weights_corrupted for r in replies
            )
        )
        if not can_try:
            return self._recover_to_last_good(
                tx_id=tx_id, plan=plan, timings=timings, error=error, budget=budget
            )

        t_undo = time.monotonic()
        u_ok, u_replies, u_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.FAST_UNDO,
            plan=plan,
            budget=budget,
            destructive=True,
        )
        timings["fast_undo"] = round(time.monotonic() - t_undo, 4)
        if not u_ok:
            return self._recover_to_last_good(
                tx_id=tx_id,
                plan=plan,
                timings=timings,
                error=f"{error}; fast_undo failed ({u_err})",
                budget=budget,
            )

        try:
            checked = agree(
                [r.resources for r in u_replies],
                required=self._require_state_guard
                or any(q.resources is not None for q in self._last_quiesce_replies),
            )
            if checked is not None and checked.refresh_budget:
                rb_ok, _, rb_err = self._call_rank_quorum(
                    expected_ranks=expected_ranks,
                    tx_id=tx_id,
                    step=RankStep.REFRESH_BUDGET,
                    plan=msgspec.structs.replace(
                        plan, group_free_bytes=checked.free_bytes
                    ),
                    budget=budget,
                    destructive=True,
                )
                if not rb_ok:
                    raise RuntimeError(f"refresh_budget after fast_undo failed: {rb_err}")
            a_ok, _, a_err = self._call_rank_quorum(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                step=RankStep.ABORT,
                budget=budget,
                floor_s=5.0,
            )
            if not a_ok:
                raise RuntimeError(f"abort after fast_undo failed: {a_err}")
        except Exception as exc:
            return self._recover_to_last_good(
                tx_id=tx_id,
                plan=plan,
                timings=timings,
                error=f"{error}; fast_undo finalize failed ({exc})",
                budget=budget,
            )

        self._discard_pending()
        self._publish_state(EngineState.SERVING)
        return self._fail(
            f"rejected and fast-restored previous version: {error}",
            tx_id=tx_id,
            plan=plan,
            seconds=timings,
        )

    def _run_four_step_barriers(
        self,
        *,
        expected_ranks: Sequence[tuple[int, int, int]],
        tx_id: str,
        old_files: Mapping[str, Optional[str]],
        files: Mapping[str, Optional[str]],
        plan: Plan,
        kernel_builds: Sequence[KernelBuild],
        write_tree_fn: Callable[[], tuple[dict[str, Optional[bytes]], str]],
        finalize_state_fn: Callable[
            [dict[str, Optional[bytes]], str, tuple[KernelBuild, ...]], None
        ],
        timings: dict[str, float],
        budget: _Deadline,
    ) -> Optional[LiveUpdateReply]:
        ts = time.monotonic()
        s_ok, s_replies, s_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.SWAP_AND_FLUSH,
            budget=budget,
            destructive=True,
            old_files=old_files,
            files=files,
            plan=plan,
            kernel_builds=kernel_builds,
        )
        timings["swap"] = round(time.monotonic() - ts, 4)
        if not s_ok:
            return self._recover_to_last_good(
                tx_id=tx_id, plan=plan, timings=timings, error=s_err, budget=budget
            )

        try:
            prev_kernels = self._unanimous_previous_kernels(s_replies)
        except Exception as exc:
            return self._recover_to_last_good(
                tx_id=tx_id, plan=plan, timings=timings, error=str(exc), budget=budget
            )

        orig_stash_op = plan.graph_stash_op
        self._last_swap_stash_ready = all(r.graph_stash_ready for r in s_replies)
        if (
            plan.level == Level.MODEL_FORWARD
            and plan.graph_stash_op
            and not self._last_swap_stash_ready
        ):
            fallback_rerun = (
                (Stage.BACKENDS, Stage.GRAPHS)
                if Stage.BACKENDS not in plan.rerun
                else plan.rerun
            )
            plan = msgspec.structs.replace(
                plan, graph_stash_op="", rerun=fallback_rerun
            )

        # Verify actual post-stash/release headroom Fs before any rank starts capture.
        if plan.level == Level.MODEL_FORWARD and not plan.graph_stash_op.startswith(
            "restore|"
        ):
            try:
                before_by_rank = {
                    r.rank: r.resources for r in self._last_quiesce_replies
                }
                pressure_ranks: list[int] = []
                min_fs: Optional[int] = None
                for r in s_replies:
                    info = before_by_rank.get(r.rank)
                    if info is None:
                        continue
                    free = r.free_after_swap
                    if free is None or free < max(
                        info.capture_min_bytes, info.reserve_bytes
                    ):
                        raise RuntimeError(
                            f"rank {r.rank} insufficient headroom before graph capture "
                            f"(free={free}, required={max(info.capture_min_bytes, info.reserve_bytes)})"
                        )
                    min_fs = free if min_fs is None else min(min_fs, free)
                    if free < info.graph_bytes + info.reserve_bytes:
                        pressure_ranks.append(r.rank)
                if pressure_ranks and min_fs is not None:
                    sample = before_by_rank[pressure_ranks[0]]
                    assert sample is not None
                    logger.warning(
                        "Live update capture pressure on %d rank(s) (min free=%.2f GiB, "
                        "prev graph=%.2f GiB, reserve=%.2f GiB); capture peak unknown.",
                        len(pressure_ranks),
                        min_fs / (1 << 30),
                        sample.graph_bytes / (1 << 30),
                        sample.reserve_bytes / (1 << 30),
                    )
            except Exception as exc:
                undo_plan = (
                    msgspec.structs.replace(plan, graph_stash_op=orig_stash_op)
                    if orig_stash_op.startswith("stash|")
                    else plan
                )
                return self._fast_undo_or_recover(
                    expected_ranks=expected_ranks,
                    tx_id=tx_id,
                    plan=undo_plan,
                    timings=timings,
                    error=str(exc),
                    budget=budget,
                    replies=s_replies,
                )

        tr = time.monotonic()
        r_ok, r_replies, r_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.REBUILD_AND_VERIFY,
            budget=budget,
            destructive=True,
            plan=plan,
        )
        timings["rebuild"] = round(time.monotonic() - tr, 4)
        if not r_ok:
            return self._fast_undo_or_recover(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                plan=plan,
                timings=timings,
                error=r_err,
                budget=budget,
                replies=r_replies,
            )

        checked: Optional[ResourceReport] = None
        gaps: tuple[str, ...] = ()
        try:
            reports = [r.resources for r in r_replies]
            checked = agree(
                reports,
                required=self._require_state_guard
                or any(q.resources is not None for q in self._last_quiesce_replies),
            )
            gaps = coverage_gaps(checked) if checked is not None else ()
            if (
                checked is not None
                and plan.level == Level.MODEL_FORWARD
                and checked.refresh_budget
            ):
                t_refresh = time.monotonic()
                ok, _, error = self._call_rank_quorum(
                    expected_ranks=expected_ranks,
                    tx_id=tx_id,
                    step=RankStep.REFRESH_BUDGET,
                    plan=msgspec.structs.replace(
                        plan, group_free_bytes=checked.free_bytes
                    ),
                    budget=budget,
                    destructive=True,
                )
                timings["refresh_budget"] = round(time.monotonic() - t_refresh, 4)
                if not ok:
                    raise RuntimeError(error)
        except Exception as exc:
            return self._fast_undo_or_recover(
                expected_ranks=expected_ranks,
                tx_id=tx_id,
                plan=plan,
                timings=timings,
                error=str(exc),
                budget=budget,
                replies=r_replies,
            )

        # Write candidate files before opening ingress, keeping _last_good_digest
        # and _history untouched until FINALIZE quorum completes!
        try:
            undo_bytes, written_digest = write_tree_fn()
        except Exception as exc:
            return self._recover_to_last_good(
                tx_id=tx_id, plan=plan, timings=timings, error=str(exc), budget=budget
            )

        f_ok, _, f_err = self._call_rank_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=RankStep.FINALIZE,
            budget=budget,
            destructive=True,
        )
        if not f_ok:
            return self._recover_to_last_good(
                tx_id=tx_id, plan=plan, timings=timings, error=f_err, budget=budget
            )

        finalize_state_fn(undo_bytes, written_digest, prev_kernels)
        if checked is not None:
            q_reports = [
                q.resources
                for q in self._last_quiesce_replies
                if q.resources is not None
            ]
            if q_reports:
                f0 = min(r.free_bytes for r in q_reports)
                g0 = max(r.graph_bytes for r in q_reports)
                logger.info(
                    "Live update memory summary: min_free %.2f -> %.2f GiB (delta %+.2f GiB), "
                    "graph %.2f -> %.2f GiB (delta %+.2f GiB)",
                    f0 / (1 << 30),
                    checked.free_bytes / (1 << 30),
                    (checked.free_bytes - f0) / (1 << 30),
                    g0 / (1 << 30),
                    checked.graph_bytes / (1 << 30),
                    (checked.graph_bytes - g0) / (1 << 30),
                )
        if gaps and gaps != self._last_gaps:
            logger.warning(
                "Live update: %s. Some batches may run eagerly. The peak memory "
                "for those batches has not been tested.",
                ", ".join(gaps),
            )
        self._last_gaps = gaps
        return None

    def commit(
        self,
        base_digest: str,
        tx_id: str = "",
        files: Optional[Mapping[str, Optional[str]]] = None,
        deadline_s: float = 120.0,
    ) -> LiveUpdateReply:
        """Apply a prepared ``tx_id`` or direct ``files`` edit on an idle engine."""
        try:
            budget = _Deadline(deadline_s)
        except Exception as exc:
            return self._fail_unlocked(str(exc), tx_id=tx_id, error_code="bad_request")
        if not self._lock.acquire(blocking=False):
            return self._fail_unlocked(
                f"another update is in progress ({self.status().state.value})",
                tx_id=tx_id,
            )
        prior = self._state
        try:
            if self._state == EngineState.UNHEALTHY:
                return self._fail(
                    f"engine is UNHEALTHY ({self._last_error}); invoke restart first",
                    tx_id=tx_id,
                )
            bundle, from_pending = self._resolve_commit_bundle(
                base_digest=base_digest, tx_id=tx_id, files=files, budget=budget
            )
            prep = bundle.prepared
            p = prep.plan
            if p.level in (Level.WARM_RESTART, Level.WEIGHT, Level.FULL_RESTART):
                bundle.staged_tree.discard_staged()
                if from_pending:
                    self._pending = None
                hint = (
                    "restart the server externally"
                    if p.level == Level.FULL_RESTART
                    else "invoke phase='restart'"
                )
                return self._fail(
                    f"plan requires {p.level.value}; {hint}",
                    tx_id=prep.tx_id,
                    plan=p,
                )

            if (
                p.level == Level.SWAP_ONLY
                and not p.functions
                and not p.kernel_paths
                and not prep.kernel_builds
            ):
                return self._commit_noop(
                    bundle=bundle, from_pending=from_pending, budget=budget
                )

            return self._commit_live(
                bundle=bundle, from_pending=from_pending, budget=budget
            )
        except Exception as exc:
            if self._state == EngineState.PREPARING:
                self._publish_state(prior)
            elif self._state == EngineState.UPDATING:
                self._publish_state(EngineState.UNHEALTHY)
            return self._fail(str(exc), tx_id=tx_id)
        finally:
            self._lock.release()

    def _commit_noop(
        self, *, bundle: _PendingBundle, from_pending: bool, budget: _Deadline
    ) -> LiveUpdateReply:
        prep = bundle.prepared
        try:
            noop_undo = self._source_tree.write_bytes(
                bundle.raw_patch, base_digest=prep.base_digest
            )
            bundle.staged_tree.discard_staged()
            if from_pending:
                self._pending = None
            new_digest = self._source_tree.digest()
            if new_digest != prep.candidate_digest:
                if not self._restore_tree_snapshot(self._last_good_digest):
                    self._publish_state(EngineState.UNHEALTHY)
                return self._fail("Committed tree digest mismatch", tx_id=prep.tx_id)
            self._last_good_w = self._source_tree.weight_digest()
            self._last_good_f = self._source_tree.forward_digest()
            if self._history and self._history[-1].head_digest == prep.base_digest:
                prev_entry = self._history[-1]
                merged_undo = dict(noop_undo)
                merged_undo.update(prev_entry.undo_bytes)
                self._history[-1] = msgspec.structs.replace(
                    prev_entry, head_digest=new_digest, undo_bytes=merged_undo
                )
            self._remember_tree(new_digest, prep.base_digest, bundle.raw_patch)
            st = self._publish_state(EngineState.SERVING, last_error="")
            return LiveUpdateReply(
                success=True,
                message="noop",
                tx_id=prep.tx_id,
                tree_digest=new_digest,
                plan=prep.plan,
                status=st,
                seconds={"commit": budget.elapsed()},
            )
        except Exception as exc:
            bundle.staged_tree.discard_staged()
            if from_pending:
                self._pending = None
            return self._fail(str(exc), tx_id=prep.tx_id, plan=prep.plan)

    def _commit_live(
        self, *, bundle: _PendingBundle, from_pending: bool, budget: _Deadline
    ) -> LiveUpdateReply:
        prep = bundle.prepared
        expected_ranks = self._expected_ranks(bundle.roster)
        timings: dict[str, float] = {}
        self._publish_state(EngineState.UPDATING)

        def _cleanup_on_quiesce_fail(only_busy: bool) -> None:
            if from_pending and only_busy:
                self._pending = bundle
            else:
                bundle.staged_tree.discard_staged()
                if from_pending:
                    self._pending = None

        q_err = self._quiesce_and_recheck(
            expected_ranks=expected_ranks,
            roster=bundle.roster,
            tx_id=prep.tx_id,
            base_digest=prep.base_digest,
            raw_patch=bundle.raw_patch,
            expected_plan=prep.plan,
            expected_w=prep.weight_digest,
            expected_f=prep.forward_digest,
            expected_loaded_kernels=prep.loaded_kernels,
            timings=timings,
            budget=budget,
            on_fail_cleanup=_cleanup_on_quiesce_fail,
        )
        if q_err is not None:
            return q_err

        if from_pending:
            self._pending = None

        def _write_tree() -> tuple[dict[str, Optional[bytes]], str]:
            undo_b = self._source_tree.write_bytes(
                bundle.raw_patch, base_digest=prep.base_digest
            )
            new_d = self._source_tree.digest()
            if new_d != prep.candidate_digest:
                raise RuntimeError("Committed tree digest mismatch")
            return undo_b, new_d

        prev_ep = self._graph_epoch
        new_ep = (
            f"tx_{prep.tx_id}"
            if prep.plan.level == Level.MODEL_FORWARD
            else prev_ep
        )
        exec_plan = prep.plan
        if (
            prep.plan.level == Level.MODEL_FORWARD
            and self._last_quiesce_replies
            and all(r.can_stash_graph for r in self._last_quiesce_replies)
        ):
            exec_plan = msgspec.structs.replace(
                prep.plan, graph_stash_op=f"stash|{prev_ep}|{new_ep}"
            )

        def _finalize_commit(
            undo_b: dict[str, Optional[bytes]],
            new_d: str,
            prev_kernels: tuple[KernelBuild, ...],
        ) -> None:
            for kb in prep.kernel_builds:
                self._active_kernels[kb.name] = kb
            self._last_good_w = prep.weight_digest
            self._last_good_f = prep.forward_digest
            self._graph_epoch = new_ep
            self._updates += 1
            self._history.append(
                _CommittedEntry(
                    prev_digest=prep.base_digest,
                    head_digest=new_d,
                    undo_bytes=undo_b,
                    previous_kernels=prev_kernels,
                    activated_names=tuple(kb.name for kb in prep.kernel_builds),
                    loaded_kernels=prep.loaded_kernels,
                    worker_generation=expected_ranks[0][2] if expected_ranks else None,
                    prev_graph_epoch=prev_ep,
                    new_graph_epoch=new_ep,
                )
            )
            self._remember_tree(new_d, prep.base_digest, bundle.raw_patch)

        try:
            b_err = self._run_four_step_barriers(
                expected_ranks=expected_ranks,
                tx_id=prep.tx_id,
                old_files=bundle.old_files,
                files=bundle.files,
                plan=exec_plan,
                kernel_builds=prep.kernel_builds,
                write_tree_fn=_write_tree,
                finalize_state_fn=_finalize_commit,
                timings=timings,
                budget=budget,
            )
        finally:
            bundle.staged_tree.discard_staged()
        if b_err is not None:
            return b_err

        # Refresh committed entry's `loaded_kernels` with post-activation manifest tokens
        # (e.g. replaced CUDA JIT manifests) so subsequent rollback matches cleanly.
        if self._history and prep.kernel_builds:
            post_recs = self._supervisor.collect_records()
            post_specs = tuple(
                sorted({k for r in post_recs for k in r.loaded_kernels})
            )
            if post_specs:
                self._history[-1] = msgspec.structs.replace(
                    self._history[-1], loaded_kernels=post_specs
                )

        st = self._publish_state(EngineState.SERVING, last_error="")
        timings["commit"] = budget.elapsed()
        return LiveUpdateReply(
            success=True,
            message="committed",
            tx_id=prep.tx_id,
            tree_digest=self._last_good_digest,
            plan=prep.plan,
            status=st,
            seconds=timings,
        )

    def rollback(
        self,
        tx_id: str = "",
        base_digest: str = "",
        deadline_s: float = 120.0,
    ) -> LiveUpdateReply:
        """Discard a pending ``tx_id`` built by ``prepare``, or when ``tx_id`` is
        empty, reverse-plan and return the serving engine to the previous commit."""
        try:
            budget = _Deadline(deadline_s)
        except Exception as exc:
            return self._fail_unlocked(str(exc), tx_id=tx_id, error_code="bad_request")
        if not self._lock.acquire(blocking=False):
            return self._fail_unlocked(
                f"another update is in progress ({self.status().state.value})",
                tx_id=tx_id,
            )
        try:
            if tx_id:
                if self._pending is None or self._pending.prepared.tx_id != tx_id:
                    return self._fail(
                        f"Unknown or expired prepared tx_id {tx_id!r}", tx_id=tx_id
                    )
                self._discard_pending()
                st = self.status()
                return LiveUpdateReply(
                    success=True,
                    message="discarded prepared update",
                    tx_id=tx_id,
                    tree_digest=st.tree_digest,
                    status=st,
                    seconds={"rollback": budget.elapsed()},
                )
            if self._state == EngineState.UNHEALTHY:
                return self._fail(
                    f"engine is UNHEALTHY ({self._last_error}); invoke restart first"
                )
            return self._rollback_committed(base_digest=base_digest, budget=budget)
        except Exception as exc:
            if self._state == EngineState.UPDATING:
                self._publish_state(EngineState.UNHEALTHY)
            return self._fail(str(exc), tx_id=tx_id)
        finally:
            self._lock.release()

    def _rollback_committed(
        self, *, base_digest: str, budget: _Deadline
    ) -> LiveUpdateReply:
        active = self._source_tree.digest()
        if base_digest and base_digest != active:
            return self._fail(
                f"stale base_digest {base_digest!r} != current {active!r}"
            )
        if not self._history:
            if self._updates:
                return self._fail(
                    "rollback history exhausted; restart with the launch digest "
                    f"{self._launch_digest!r} or submit the desired files"
                )
            return self._fail("no committed live update to roll back")
        entry = self._history[-1]
        if entry.head_digest != active:
            return self._fail(
                f"active tree {active!r} diverged from rollback head {entry.head_digest!r}"
            )

        (
            staged,
            old_files,
            norm_text,
            norm_raw,
            rb_plan,
            cand_w,
            cand_f,
            roster,
            records,
        ) = self._stage_and_plan_bytes(
            base_digest=active, raw_patch=entry.undo_bytes, budget=budget
        )
        staged.discard_staged()

        if rb_plan.level in (Level.WARM_RESTART, Level.WEIGHT, Level.FULL_RESTART):
            hint = (
                f"invoke restart with target_digest={entry.prev_digest!r}"
                if rb_plan.level != Level.FULL_RESTART
                else "restart the server externally"
            )
            return self._fail(
                f"rollback requires {rb_plan.level.value}; {hint}", plan=rb_plan
            )
        expected_ranks = self._expected_ranks(roster)
        if rb_plan.kernel_paths:
            cur_gen = expected_ranks[0][2] if expected_ranks else None
            if (
                entry.worker_generation is not None
                and cur_gen is not None
                and entry.worker_generation != cur_gen
            ):
                return self._fail(
                    f"worker generation changed since kernel commit ({entry.worker_generation} -> {cur_gen}); "
                    f"invoke restart with target_digest={entry.prev_digest!r}",
                    plan=rb_plan,
                )
            if not entry.previous_kernels:
                return self._fail(
                    f"rollback kernel snapshot missing; invoke restart with target_digest={entry.prev_digest!r}",
                    plan=rb_plan,
                )
            cur_specs = tuple(sorted({k for r in records for k in r.loaded_kernels}))
            if cur_specs != entry.loaded_kernels:
                return self._fail(
                    f"loaded kernel specializations changed since commit ({entry.loaded_kernels} -> {cur_specs}); invoke restart with target_digest={entry.prev_digest!r}",
                    plan=rb_plan,
                )

        rb_tx = uuid.uuid4().hex[:12]
        timings: dict[str, float] = {}
        self._publish_state(EngineState.UPDATING)

        q_err = self._quiesce_and_recheck(
            expected_ranks=expected_ranks,
            roster=roster,
            tx_id=rb_tx,
            base_digest=active,
            raw_patch=norm_raw,
            expected_plan=rb_plan,
            expected_w=cand_w,
            expected_f=cand_f,
            expected_loaded_kernels=(
                entry.loaded_kernels if rb_plan.kernel_paths else None
            ),
            timings=timings,
            budget=budget,
            on_fail_cleanup=lambda _busy: None,
        )
        if q_err is not None:
            return q_err

        def _write_rb_tree() -> tuple[dict[str, Optional[bytes]], str]:
            if not self._history or self._history[-1] != entry:
                raise RuntimeError("rollback history changed concurrently")
            undo_b = self._source_tree.write_bytes(norm_raw, base_digest=active)
            restored = self._source_tree.digest()
            if restored != entry.prev_digest:
                raise RuntimeError("Restored tree digest did not match previous commit")
            return undo_b, restored

        target_ep = entry.prev_graph_epoch
        can_fast_restore = (
            rb_plan.level == Level.MODEL_FORWARD
            and bool(target_ep)
            and bool(self._last_quiesce_replies)
            and all(
                r.stashed_graph_epoch == target_ep for r in self._last_quiesce_replies
            )
        )
        rb_exec_plan = (
            msgspec.structs.replace(rb_plan, graph_stash_op=f"restore|{target_ep}")
            if can_fast_restore
            else rb_plan
        )

        def _finalize_rb(
            _undo_b: dict[str, Optional[bytes]],
            restored: str,
            _prev_k: tuple[KernelBuild, ...],
        ) -> None:
            self._history.pop()
            for name in entry.activated_names:
                self._active_kernels.pop(name, None)
            for prev_b in entry.previous_kernels:
                if not prev_b.is_baseline:
                    self._active_kernels[prev_b.name] = prev_b
            self._remember_tree(restored, active, norm_raw)
            self._last_good_w = cand_w
            self._last_good_f = cand_f
            if rb_plan.level == Level.MODEL_FORWARD:
                self._graph_epoch = (
                    target_ep
                    if (can_fast_restore and self._last_swap_stash_ready)
                    else f"tx_{rb_tx}"
                )
            elif target_ep:
                self._graph_epoch = target_ep
            self._updates = max(0, self._updates - 1)

        b_err = self._run_four_step_barriers(
            expected_ranks=expected_ranks,
            tx_id=rb_tx,
            old_files=old_files,
            files=norm_text,
            plan=rb_exec_plan,
            kernel_builds=entry.previous_kernels,
            write_tree_fn=_write_rb_tree,
            finalize_state_fn=_finalize_rb,
            timings=timings,
            budget=budget,
        )
        if b_err is not None:
            return b_err

        st = self._publish_state(EngineState.SERVING, last_error="")
        timings["rollback"] = budget.elapsed()
        return LiveUpdateReply(
            success=True,
            message="rolled back",
            tx_id=rb_tx,
            tree_digest=self._last_good_digest,
            plan=rb_plan,
            status=st,
            seconds=timings,
        )

    def restart(
        self,
        base_digest: str = "",
        target_digest: str = "",
        files: Optional[Mapping[str, Optional[str]]] = None,
        deadline_s: float = 120.0,
        force_reload_weights: bool = False,
    ) -> LiveUpdateReply:
        """Warm-restart the worker group onto ``files``, ``target_digest``, or last-good recovery."""
        try:
            budget = _Deadline(deadline_s)
        except Exception as exc:
            return self._fail_unlocked(str(exc), error_code="bad_request")
        if not self._lock.acquire(blocking=False):
            return self._fail_unlocked(
                f"another update is in progress ({self.status().state.value})"
            )
        prior = self._state
        try:
            self._discard_pending()
            if prior == EngineState.UNHEALTHY and not target_digest and files is None:
                return self._emergency_restart(base_digest=base_digest, budget=budget)
            return self._planned_restart(
                prior_state=prior,
                base_digest=base_digest,
                target_digest=target_digest,
                files=files,
                budget=budget,
                force_reload_weights=force_reload_weights,
            )
        except Exception as exc:
            self._publish_state(
                EngineState.UNHEALTHY
                if self._state == EngineState.RESTARTING
                else prior
            )
            return self._fail(str(exc))
        finally:
            self._lock.release()

    def _emergency_restart(
        self, *, base_digest: str, budget: _Deadline
    ) -> LiveUpdateReply:
        target = self._last_good_digest
        if base_digest and base_digest != target:
            return self._fail(
                f"stale base_digest {base_digest!r} != last_good {target!r}"
            )
        self._weights_tainted = True
        self._publish_state(EngineState.RESTARTING)
        tree_ok = self._restore_tree_snapshot(target)
        if not tree_ok:
            self._publish_state(EngineState.UNHEALTHY)
            return self._fail(f"failed to restore snapshot {target!r}")
        self._supervisor.warm_restart(
            tree_digest=target,
            weight_digest=self._source_tree.weight_digest(),
            forward_digest=self._source_tree.forward_digest(),
            reload_weights=True,
            invalidate_graph_archive=True,
            active_kernels=tuple(self._active_kernels.values()),
            deadline_s=budget.remaining(floor_s=15.0),
        )
        self._weights_tainted = False
        self._graph_epoch = "boot"
        self._last_good_w = self._source_tree.weight_digest()
        self._last_good_f = self._source_tree.forward_digest()
        st = self._publish_state(EngineState.SERVING, last_error="")
        return LiveUpdateReply(
            success=True,
            message="recovered",
            tree_digest=target,
            status=st,
            seconds={"restart": budget.elapsed()},
        )

    def _planned_restart(
        self,
        *,
        prior_state: EngineState,
        base_digest: str,
        target_digest: str,
        files: Optional[Mapping[str, Optional[str]]],
        budget: _Deadline,
        force_reload_weights: bool = False,
    ) -> LiveUpdateReply:
        active = self._source_tree.digest()
        if target_digest:
            if files is not None:
                return self._fail("cannot combine target_digest with files")
            if base_digest and base_digest != active:
                return self._fail(
                    f"stale base_digest {base_digest!r} != current {active!r}"
                )
            snap = self._retained_trees.get(target_digest)
            if snap is None:
                return self._fail(
                    f"unknown retained target_digest {target_digest!r} "
                    "(never committed or evicted); submit the desired files"
                )
            raw_patch = self._snapshot_patch(active, snap)
            base_digest = active
        else:
            if files is None:
                return self._fail(
                    "restart requires files or target_digest when healthy"
                )
            raw_patch = self._encode_text_patch(files)

        # Reject invalid Python syntax before tearing down healthy workers.
        for path, data in raw_patch.items():
            if data is not None and path.endswith(".py"):
                compile(data, path, "exec", dont_inherit=True)

        staged, _, _, norm_raw, p, cand_w, cand_f, _, _ = self._stage_and_plan_bytes(
            base_digest=base_digest, raw_patch=raw_patch, budget=budget
        )
        expected_digest = target_digest or staged.digest()
        staged.discard_staged()
        if p.level == Level.FULL_RESTART:
            self._publish_state(prior_state)
            return self._fail(
                "plan requires full restart; restart the server externally", plan=p
            )

        prev_tainted = self._weights_tainted
        prev_state = self._state
        reload_w = (
            force_reload_weights
            or p.level == Level.WEIGHT
            or p.reload_weights
            or self._weights_tainted
        )
        if reload_w:
            self._weights_tainted = True
        inv_arch = p.invalidate_graph_archive or reload_w
        if reload_w:
            p = msgspec.structs.replace(
                p, reload_weights=True, invalidate_graph_archive=True
            )
        same_head = expected_digest == self._last_good_digest
        carry_kernels = tuple(self._active_kernels.values()) if same_head else ()

        self._publish_state(EngineState.RESTARTING)
        self._source_tree.write_bytes(norm_raw, base_digest=base_digest)
        new_digest = self._source_tree.digest()
        if new_digest != expected_digest:
            return self._recover_to_last_good(
                tx_id="restart",
                plan=p,
                timings={"restart": budget.elapsed()},
                error=f"post-write digest {new_digest!r} != expected {expected_digest!r}",
                budget=budget,
            )
        try:
            self._supervisor.warm_restart(
                tree_digest=new_digest,
                weight_digest=cand_w,
                forward_digest=cand_f,
                reload_weights=reload_w,
                invalidate_graph_archive=inv_arch,
                active_kernels=carry_kernels,
                deadline_s=budget.remaining(),
            )
        except Exception as exc:
            if getattr(exc, "preflight_only", False) and self._restore_tree_snapshot(
                self._last_good_digest
            ):
                self._weights_tainted = prev_tainted
                self._publish_state(prev_state)
                return self._fail(
                    f"warm restart rejected before teardown: {exc}",
                    plan=p,
                    seconds={"restart": budget.elapsed()},
                )
            return self._recover_to_last_good(
                tx_id="restart",
                plan=p,
                timings={"restart": budget.elapsed()},
                error=str(exc),
                budget=budget,
            )

        if reload_w:
            self._weights_tainted = False
        self._last_good_w = cand_w
        self._last_good_f = cand_f
        self._graph_epoch = "boot"
        if not same_head:
            self._active_kernels.clear()
            self._history.clear()
            self._updates = 0
        self._remember_tree(new_digest, active, norm_raw)
        st = self._publish_state(EngineState.SERVING, last_error="")
        return LiveUpdateReply(
            success=True,
            message="warm_restarted",
            tree_digest=new_digest,
            plan=p,
            status=st,
            seconds={"restart": budget.elapsed()},
        )


def format_live_update_reply(reply: LiveUpdateReply) -> Any:
    """Convert ``LiveUpdateReply`` into wire ``LiveUpdateReqOutput``."""
    from sglang.srt.managers.io_struct import LiveUpdateReqOutput

    p = reply.plan
    return LiveUpdateReqOutput(
        success=reply.success,
        message=reply.message,
        tx_id=reply.tx_id,
        error_code=reply.error_code,
        tree_digest=reply.tree_digest,
        level=p.level.value if p is not None else "",
        reload_weights=p.reload_weights if p is not None else False,
        invalidate_graph_archive=(
            p.invalidate_graph_archive if p is not None else False
        ),
        plan=msgspec.to_builtins(p) if p is not None else None,
        status=msgspec.to_builtins(reply.status) if reply.status is not None else None,
        seconds=dict(reply.seconds),
    )


def _decode_one_rank_payload(payload: Mapping[str, Any]) -> RankStepReply:
    rank = int(payload.get("rank", -1))
    pid = int(payload.get("pid", 0))
    if rank < 0 or pid <= 0:
        raise RuntimeError(f"Worker reply missing valid rank/pid identity: {payload}")
    rec_raw = payload.get("record")
    rec = msgspec.convert(rec_raw, StageRecord) if rec_raw is not None else None
    prev_k = tuple(
        msgspec.convert(item, KernelBuild)
        for item in payload.get("previous_kernels", ())
    )
    return RankStepReply(
        rank=rank,
        pid=pid,
        generation=int(payload.get("generation", 0)),
        tx_id=str(payload.get("tx_id", "")),
        step=RankStep(str(payload["step"])),
        ok=bool(payload.get("ok", False)),
        busy=bool(payload.get("busy", False)),
        weights_corrupted=bool(payload.get("weights_corrupted", False)),
        error=str(payload.get("error", "")),
        record=rec,
        previous_kernels=prev_k,
        can_stash_graph=bool(payload.get("can_stash_graph", False)),
        stashed_graph_epoch=str(payload.get("stashed_graph_epoch", "") or ""),
        graph_stash_ready=bool(payload.get("graph_stash_ready", True)),
        resources=(
            msgspec.convert(payload["resources"], ResourceReport)
            if payload.get("resources") is not None
            else None
        ),
        free_after_swap=msgspec.convert(
            payload.get("free_after_swap"), Optional[int]
        ),
        stash_intact=bool(payload.get("stash_intact", False)),
    )


def decode_rank_step_replies(wire_outputs: Sequence[Any]) -> list[RankStepReply]:
    """Decode DP communicator ``LiveUpdateWorkerReqOutput``s into per-TP-rank replies."""
    out: list[RankStepReply] = []
    for wire in wire_outputs:
        for payload in wire.replies:
            out.append(_decode_one_rank_payload(payload))
    return out


def decode_rank_step_reply(wire: Any) -> RankStepReply:
    """Decode a single-rank ``LiveUpdateWorkerReqOutput``."""
    decoded = decode_rank_step_replies([wire])
    if len(decoded) != 1:
        raise RuntimeError(f"Expected 1 rank reply, got {len(decoded)}")
    return decoded[0]


def handle_scheduler_live_update_step(
    updater: Optional[RankUpdater],
    recv_req: Any,
    *,
    tp_rank: int = 0,
    all_gather: Optional[Callable[[Any], list[Any]]] = None,
) -> Any:
    """Adapter invoked by ``Scheduler.handle_live_update_step`` across TP ranks."""
    from sglang.srt.managers.io_struct import LiveUpdateWorkerReqOutput

    gather = all_gather if all_gather is not None else (lambda item: [item])
    if updater is None:
        local_payload: dict[str, Any] = {
            "rank": max(0, tp_rank),
            "pid": os.getpid(),
            "generation": 0,
            "tx_id": recv_req.tx_id,
            "step": recv_req.step,
            "ok": False,
            "busy": False,
            "weights_corrupted": False,
            "error": "rank live_update_updater is not initialized",
            "record": None,
            "previous_kernels": [],
        }
        return LiveUpdateWorkerReqOutput(replies=gather(local_payload))

    try:
        step = RankStep(recv_req.step)
        plan_obj = (
            msgspec.convert(recv_req.plan_payload, Plan)
            if recv_req.plan_payload is not None
            else None
        )
        k_builds = [
            msgspec.convert(item, KernelBuild)
            for item in recv_req.kernel_builds_payload
        ]
        reply = updater.handle_step(
            tx_id=recv_req.tx_id,
            step=step,
            old_files=recv_req.old_files,
            files=recv_req.files,
            plan=plan_obj,
            kernel_builds=k_builds,
        )
        local_payload = msgspec.to_builtins(reply)
    except LiveUpdateLoopReentry:
        raise
    except Exception as exc:
        local_payload = {
            "rank": updater._rank,
            "pid": updater._pid,
            "generation": updater._generation,
            "tx_id": recv_req.tx_id,
            "step": recv_req.step,
            "ok": False,
            "busy": False,
            "weights_corrupted": False,
            "error": f"{type(exc).__name__}: {exc}",
            "record": None,
            "previous_kernels": [],
        }
    return LiveUpdateWorkerReqOutput(replies=gather(local_payload))
