"""Update plan types and planner interface."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import msgspec

from sglang.srt.live_update.lifecycle import Level, ProcessRole, Stage

from .kernels import KernelFamily
from .records import StageRecord
from .source_tree import SourceTree


class Diagnostic(msgspec.Struct, frozen=True, kw_only=True):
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
    """Package-relative path with None for an absent side of an add or delete."""

    path: str
    old: str | None
    new: str | None


class FunctionPlan(msgspec.Struct, frozen=True, kw_only=True):
    """Keep rank observations separate from fallback and inferred dependencies."""

    function: str  # "<file>::<qualname>"
    level: Level
    stages: dict[Stage, tuple[str, ...]] = {}
    swappable: bool = True
    inferred_stage: Stage | None = None
    inferred_stages: tuple[Stage, ...] = ()


class Plan(msgspec.Struct, frozen=True, kw_only=True):
    """The heaviest required action across processes, plus independent effects.

    A helper used in both SERVE and GRAPHS can require graph recapture and
    event-loop reentry. A restart can still require a separate weight refresh.
    """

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


# The live roster includes pid and generation to detect a respawn at the same rank.
ProcessIdentity = tuple[ProcessRole, int] | tuple[ProcessRole, int, int, int]


def plan(
    changes: Sequence[FileChange],
    records: Sequence[StageRecord],
    source_tree: SourceTree | None = None,
    kernels: Sequence[KernelFamily] = (),
    expected_processes: Sequence[ProcessIdentity] = (),
    base_digest: str | None = None,
    capability_epoch: str | None = None,
    weight_changed: bool = False,
    forward_changed: bool = False,
    backend_certified: bool = False,
    allow_live_runtime: bool = False,
    text_only: bool = False,
    infer_dormant: bool = False,
) -> Plan:
    """Match changed definitions to observations by '<file>::<qualname>'.

    Check the staged revision and process roster. Use StageRecord.matches_revision
    with the active digest and capability epoch before trusting observations.
    Report stale inputs separately from unsupported edits.
    Only use a default stage for a symbol that was never observed.

    Combine the required actions across all processes. Preserve weight refresh
    and graph invalidation independently of the final restart level. When both
    stages need rebuilding, run BACKENDS before GRAPHS.
    """
    raise NotImplementedError
