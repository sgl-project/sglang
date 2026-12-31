"""Internal transaction messages. The engine owns the HTTP request and response."""

from __future__ import annotations

import enum
from typing import Any

import msgspec

from sglang.srt.live_update.manager import LiveUpdateStatus

from .kernels import KernelBuild
from .plan import Plan
from .records import StageRecord


class Phase(str, enum.Enum):
    CHECK = "check"
    PREPARE = "prepare"
    COMMIT = "commit"
    ROLLBACK = "rollback"
    RESTART = "restart"
    STATUS = "status"
    CAPABILITIES = "capabilities"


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
    capabilities: dict[str, Any] | None = None
    graph_action: str = ""
    seconds: dict[str, float] = {}
