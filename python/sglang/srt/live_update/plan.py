"""Serializable plan shared by the planner, coordinator and workers."""

from __future__ import annotations

from typing import Literal

import msgspec

from sglang.srt.live_update.lifecycle import STAGE_LEVEL as STAGE_LEVEL
from sglang.srt.live_update.lifecycle import Level, ProcessRole, Stage


class Diagnostic(msgspec.Struct, frozen=True):
    code: str
    category: Literal["REWRITE", "RESTART", "REFRESH", "INVALID"]
    path: str
    symbol: str
    reason: str
    risk: str
    rewrite: str
    rewrite_allowed: bool
    fallback: str | None


class FileChange(msgspec.Struct, frozen=True, kw_only=True):
    path: str
    old: str | None
    new: str | None


class FunctionPlan(msgspec.Struct, frozen=True, kw_only=True):
    function: str  # "<file>::<qualname>"
    level: Level
    stages: dict[Stage, tuple[str, ...]] = {}
    swappable: bool = True
    inferred_stage: Stage | None = None
    inferred_stages: tuple[Stage, ...] = ()


class Plan(msgspec.Struct, frozen=True, kw_only=True):
    level: Level
    rerun: tuple[Stage, ...] = ()
    functions: tuple[FunctionPlan, ...] = ()
    kernel_paths: tuple[str, ...] = ()
    kernel_families: tuple[tuple[str, str], ...] = ()
    target_roles: tuple[ProcessRole, ...] = ()
    role_files: dict[ProcessRole, tuple[str, ...]] = {}
    semantic_files: tuple[str, ...] = ()
    reload_weights: bool = False
    invalidate_graph_archive: bool = False
    reenter_event_loop: bool = False
    refused: tuple[str, ...] = ()
    stale: tuple[str, ...] = ()
    full_restart: bool = False
    worker_restart: bool = False
    rebuild_backends: bool = False
    rebuild_graphs: bool = False
    diagnostics: tuple[Diagnostic, ...] = ()
    live_eligible: bool = False
    rewrite_limit: int = 0
    fallback_level: Level | None = None
