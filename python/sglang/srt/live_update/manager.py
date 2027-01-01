"""Parent coordinator and rank-side lockstep steps for live code updates.

``LiveUpdateManager`` lives in the surviving HTTP / ``TokenizerManager`` parent
process: it owns the single ``SourceTree``, runs out-of-rank kernel builds at
``prepare``, serializes write transactions, drives TP ranks across four named
quorum barriers (``QUIESCE -> SWAP_AND_FLUSH -> REBUILD_AND_VERIFY -> FINALIZE``),
and warm-restarts the worker group if a rank fails after releasing CUDA graphs.

``RankUpdater`` lives in each TP ``Scheduler`` process and executes rank-local
steps, turning worker exceptions into structured ``RankStepReply`` payloads so
no error kills ``Scheduler`` with ``SIGQUIT`` (while letting
``LiveUpdateLoopReentry`` unwind the event loop).
"""

from __future__ import annotations

import enum
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

import msgspec

from sglang.srt.live_update.kernels import KernelAdapter, KernelBuild
from sglang.srt.live_update.plan import Plan
from sglang.srt.live_update.recorder import ProcessRole, StageRecord
from sglang.srt.live_update.scheduler import RankScheduler
from sglang.srt.live_update.source_tree import SourceTree
from sglang.srt.live_update.stages import ResetRegistry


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
        """Respawn TP ranks and detokenizer on ``tree_digest`` while HTTP stays up.

        Reuses ``WeightCacheDaemon`` (``LoadSpec`` / ``SnapshotManifest``) when
        ``reload_weights`` is False, and forces a new weight generation when True.
        """


class RankUpdater:
    """Rank-local executor hosted inside each TP ``Scheduler`` process."""

    def __init__(
        self,
        rank: int,
        scheduler: RankScheduler,
        kernels: Sequence[KernelAdapter] = (),
        resets: Optional[ResetRegistry] = None,
        generation: int = 0,
        snapshot_fn: Optional[Callable[[], Optional[StageRecord]]] = None,
    ):
        self._rank = rank
        self._scheduler = scheduler
        self._kernels = kernels
        self._resets = resets
        self._generation = generation
        self._snapshot_fn = snapshot_fn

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
        raise NotImplementedError


class LiveUpdateManager:
    """Parent-process coordinator serialized across admin requests."""

    def __init__(
        self,
        source_tree: SourceTree,
        supervisor: WorkerSupervisor,
        kernels: Sequence[KernelAdapter] = (),
        backend_certified: bool = False,
        allow_live_runtime: bool = False,
    ):
        self._source_tree = source_tree
        self._supervisor = supervisor
        self._kernels = kernels
        self._backend_certified = backend_certified
        self._allow_live_runtime = allow_live_runtime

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
        raise NotImplementedError

    def check(
        self, files: Mapping[str, Optional[str]], deadline_s: float = 30.0
    ) -> LiveUpdateReply:
        """Plan ``files`` against every process's stage records; changes nothing."""
        raise NotImplementedError

    def prepare(
        self,
        files: Mapping[str, Optional[str]],
        base_digest: str,
        deadline_s: float = 120.0,
    ) -> LiveUpdateReply:
        """Stage ``files`` and build affected kernels out-of-process while serving."""
        raise NotImplementedError

    def commit(
        self,
        base_digest: str,
        tx_id: str = "",
        files: Optional[Mapping[str, Optional[str]]] = None,
        deadline_s: float = 120.0,
    ) -> LiveUpdateReply:
        """Apply a prepared ``tx_id`` or direct ``files`` edit on an idle engine.

        Re-verifies the plan after quiescence, swaps code and activates kernels
        across all ranks before entering collective stage rebuilds, promotes
        ``source_tree`` before opening ingress, and warm-restarts to the last
        good tree if any rank fails after releasing CUDA graphs.
        """
        raise NotImplementedError

    def rollback(
        self,
        tx_id: str = "",
        base_digest: str = "",
        deadline_s: float = 120.0,
    ) -> LiveUpdateReply:
        """Discard a pending ``tx_id`` built by ``prepare``, or when ``tx_id`` is
        empty, reverse-plan and return the serving engine to the previous commit."""
        raise NotImplementedError

    def restart(
        self,
        base_digest: str = "",
        target_digest: str = "",
        files: Optional[Mapping[str, Optional[str]]] = None,
        deadline_s: float = 120.0,
        force_reload_weights: bool = False,
    ) -> LiveUpdateReply:
        """Warm-restart the worker group onto ``files``, ``target_digest``, or last-good recovery."""
        raise NotImplementedError

    def status(self) -> LiveUpdateStatus:
        """Reported in ``/server_info``."""
        raise NotImplementedError


def handle_scheduler_live_update_step(
    updater: Optional[RankUpdater],
    recv_req: Any,
    tp_rank: int = 0,
    all_gather: Optional[Callable[[Any], list[Any]]] = None,
) -> Any:
    """Dispatch one ``LiveUpdateWorkerReqInput`` on a TP scheduler rank."""
    raise NotImplementedError


def decode_rank_step_replies(wire_outputs: Sequence[Any]) -> list[RankStepReply]:
    """Decode ``LiveUpdateWorkerReqOutput`` replies from the worker communicator."""
    raise NotImplementedError


def format_live_update_reply(reply: LiveUpdateReply) -> Any:
    """Convert a ``LiveUpdateReply`` into the HTTP ``LiveUpdateReqOutput`` payload."""
    raise NotImplementedError
