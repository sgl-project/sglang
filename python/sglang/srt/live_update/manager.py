"""HTTP request, response and status contracts. The engine never imports the tool."""

from __future__ import annotations

import enum
from typing import Any, Literal

import msgspec


class EngineState(str, enum.Enum):
    SERVING = "serving"
    PREPARING = "preparing"
    UPDATING = "updating"
    RESTARTING = "restarting"
    UNHEALTHY = "unhealthy"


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
