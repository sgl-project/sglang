"""Live Update control protocol. The optional package implements the state machines."""

from __future__ import annotations

import enum
from typing import Any, Literal

import msgspec

from sglang.srt.live_update.kernels import KernelBuild
from sglang.srt.live_update.plan import Plan
from sglang.srt.live_update.recorder import StageRecord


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
    weight_digest: str = ""
    forward_digest: str
    plan: Plan
    loaded_kernels: tuple[str, ...] = ()
    kernel_builds: tuple[KernelBuild, ...] = ()


class LiveUpdateReply(msgspec.Struct, frozen=True, kw_only=True):
    success: bool
    message: str = ""
    tx_id: str = ""
    error_code: str = ""
    tree_digest: str = ""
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
    updates: int = 0
    rollback_depth: int = 0
    retained_versions: int = 0
    loaded_kernels: dict[str, str] = {}
    last_error: str = ""


class LiveUpdateReqInput(msgspec.Struct, kw_only=True, forbid_unknown_fields=True):
    phase: Literal[
        "check", "prepare", "commit", "rollback", "restart", "status", "capabilities"
    ] = "check"
    base_digest: str = ""
    target_digest: str = ""
    tx_id: str = ""
    capability_epoch: str = ""
    # Relative path under the sglang package -> UTF-8 file text, or None to delete.
    files: dict[str, str | None] | None = None
    # Omitted selects the plan's default. Recovery has a separate safety deadline.
    deadline_s: float | None = None
    force_reload_weights: bool = False
    allow_fallback: bool = False
    config: dict[str, Any] | None = None


def parse_live_update_http_json(raw_body: bytes) -> LiveUpdateReqInput:
    return msgspec.json.decode(raw_body, type=LiveUpdateReqInput)


class LiveUpdateReqOutput(msgspec.Struct, kw_only=True):
    success: bool = False
    message: str = ""
    tx_id: str = ""
    error_code: str = ""
    tree_digest: str = ""
    level: str = ""
    graph_action: str = ""
    reload_weights: bool = False
    invalidate_graph_archive: bool = False
    diagnostics: list[dict[str, Any]] = []
    plan: dict[str, Any] | None = None
    status: dict[str, Any] | None = None
    capabilities: dict[str, Any] | None = None
    seconds: dict[str, float] = {}
