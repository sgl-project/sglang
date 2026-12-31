"""Preview rank-only Model Forward edits without executing candidate code."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import msgspec

from sglang.srt.live_update.lifecycle import Level, ProcessRole, Stage

from .differ import FileDiff, diff_source
from .kernels import KernelFamily
from .records import StageRecord, has_complete_coverage
from .source_tree import InvalidSourcePathError, SourceTree, validate_rel_path
from .stage_defaults import INITIALIZERS, unobserved_stage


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
    """Rank work and diagnostics for one complete batch.

    The Model Forward planner emits Python targets in functions and Triton
    targets in kernel_families. Refusals leave role_files and rerun empty.
    Check live_eligible before acting on any level or individual function.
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
    *,
    base_digest: str | None = None,
    capability_epoch: str | None = None,
    weight_changed: bool = False,
    forward_changed: bool = False,
    backend_certified: bool = False,
    allow_live_runtime: bool = False,
    text_only: bool = False,
    infer_dormant: bool = False,
) -> Plan:
    """Preview an atomic TP1 edit using a sealed rank-zero snapshot.

    Supply the full expected identity to detect worker replacement. Without a
    source tree the caller owns source consistency. A supplied tree must be
    staged and is verified before and after classification.

    Only live_eligible plans authorize work. Every edited body needs direct
    FWD or GRAPHS evidence and a certified graph rebuild. Runtime permissions,
    dormant inference and text-only mode never broaden this boundary.
    """
    if len(records) != 1 or not records[0].is_rank or records[0].rank != 0:
        return _refuse("LU_PROVENANCE_GAP", "Expected exactly one rank-zero record")
    record = records[0]
    if record.pid <= 0 or record.generation < 0 or not has_complete_coverage(record):
        return _refuse("LU_PROVENANCE_GAP", "Incomplete rank coverage")
    identity = (record.role, record.rank, record.pid, record.generation)
    if expected_processes and tuple(expected_processes) not in (
        (identity[:2],),
        (identity,),
    ):
        return _refuse("LU_PROVENANCE_GAP", "Missing, duplicate or replaced process")
    if weight_changed:
        return _refuse("LU_RESTART_REQUIRED", "Weight changes are unsupported")
    if not backend_certified:
        return _refuse("LU_RESTART_REQUIRED", "Graph rebuild is uncertified")

    files = {}
    for change in changes:
        try:
            path = validate_rel_path(change.path)
        except InvalidSourcePathError as exc:
            return _refuse("LU_INVALID_SOURCE", str(exc))
        if path in files or not path.endswith(".py"):
            return _refuse(
                "LU_INVALID_SOURCE", "Invalid or duplicate Python path", path
            )
        if change.old is None or change.new is None:
            return _refuse("LU_FILE_ADDED_DELETED", "Expected an existing file", path)
        files[path] = change

    pinned = base_digest is not None or capability_epoch is not None
    try:
        if source_tree is not None:
            source_tree.verify_staged()
            source_tree.verify_changes(files, pinned=pinned)
        if pinned:
            digest = source_tree.active_digest() if source_tree is not None else ""
            if base_digest is not None and (not digest or base_digest != digest):
                return _refuse("LU_STALE_CAPABILITY", "Cannot verify base digest")
            if capability_epoch is not None and capability_epoch != _epoch(
                digest,
                backend_certified,
                allow_live_runtime,
                expected_processes,
                records,
            ):
                return _refuse("LU_STALE_CAPABILITY", "Capability epoch changed")
    except (RuntimeError, ValueError, OSError) as exc:
        return _refuse("LU_STALE_CAPABILITY", str(exc))

    result = _classify(changes, record, kernels)
    if source_tree is not None:
        try:
            source_tree.verify_staged()
        except (RuntimeError, ValueError, OSError) as exc:
            return _refuse("LU_STALE_CAPABILITY", str(exc))
    return result


def _epoch(digest, backend, runtime, expected, records) -> str:
    import hashlib

    value = [digest, backend, runtime, expected, records]
    return hashlib.sha256(
        msgspec.json.Encoder(order="sorted").encode(value)
    ).hexdigest()


def _refuse(
    code: str,
    reason: str,
    path: str = "",
    symbol: str = "",
    *,
    functions: tuple[FunctionPlan, ...] = (),
) -> Plan:
    category = "RESTART"
    if code in ("LU_PROVENANCE_GAP", "LU_STALE_CAPABILITY"):
        category = "REFRESH"
    elif code == "LU_INVALID_SOURCE":
        category = "INVALID"
    elif code in (
        "LU_LAYOUT_CHANGED",
        "LU_SIGNATURE_CHANGED",
        "LU_KERNEL_SIGNATURE_CHANGED",
        "LU_IMPORT_NOT_READY",
        "LU_NEW_HELPER",
    ):
        category = "REWRITE"
    location = f"{path}::{symbol}" if symbol else path
    message = f"{location}: {reason}" if location else reason
    diagnostic = Diagnostic(
        code=code,
        category=category,
        path=path,
        symbol=symbol,
        reason=message,
        risk="Live code or captured graphs could disagree with the edit",
        rewrite=(
            "Limit changes to observed forward bodies" if category == "REWRITE" else ""
        ),
        rewrite_allowed=category == "REWRITE",
        fallback=None,
    )
    return Plan(
        level=Level.SWAP_ONLY,
        functions=functions,
        refused=(message,),
        stale=(message,) if category == "REFRESH" else (),
        diagnostics=(diagnostic,),
    )


def _binding_error(path: str, diff: FileDiff) -> Plan | None:
    if diff.issues:
        code, detail = diff.issues[0]
        if code in ("LU_INVALID_SOURCE", "LU_LAYOUT_CHANGED"):
            return _refuse(code, detail, path)
        return _refuse(
            code, code.removeprefix("LU_").replace("_", " ").lower(), path, detail
        )
    if diff.added or diff.removed or diff.constants:
        return _refuse("LU_LAYOUT_CHANGED", "Definitions or constants changed", path)
    if diff.imports:
        return _refuse(
            "LU_IMPORT_NOT_READY", "Imports changed", path, diff.imports[0].bound_name
        )
    if diff.defaults:
        return _refuse(
            "LU_SIGNATURE_CHANGED", "Defaults changed", path, next(iter(diff.defaults))
        )
    return None


_EXCLUDED = (
    "__init__.py",
    "launch_server.py",
    "cli/",
    "rust_server/",
    "srt/rust_server/",
    "srt/live_update/",
    "srt/server_args.py",
    "srt/arg_groups/",
    "srt/environ.py",
    "kernels/aot/",
    "srt/multimodal/",
    "srt/managers/multimodal_",
    "srt/managers/mm_utils.py",
    "kernels/ops/mm/",
)


def _classify(
    changes: Sequence[FileChange], record: StageRecord, kernels: Sequence[KernelFamily]
) -> Plan:
    functions = []
    paths = set()
    families = set()
    pinned = {key.partition(".<locals>.")[0] for key in record.pinned}
    bindings = {
        key.partition(".<locals>.")[0]
        for key in (*record.registered, *record.code_as_data)
    }
    # Replacing a body also replaces its nested code on the next call.
    nested: dict[str, set[Stage]] = {}
    for key, observations in record.functions.items():
        owner, sep, _ = key.partition(".<locals>.")
        if sep:
            nested.setdefault(owner, set()).update(observations)
    for change in changes:
        path = change.path
        if path.startswith(_EXCLUDED):
            return _refuse("LU_STARTUP_ONLY", "Outside the rank forward boundary", path)
        diff = diff_source(change.old, change.new)
        if error := _binding_error(path, diff):
            return error
        if diff.symbols and record.loaded_files and path not in record.loaded_files:
            return _refuse("LU_PROVENANCE_GAP", "File absent from loaded modules", path)
        for name, family in diff.kernel_functions:
            if (
                family != "triton.jit"
                or "." in name
                or not any(k.family == family and k.owns(path) for k in kernels)
            ):
                return _refuse(
                    "LU_KERNEL_UNCERTIFIED", f"No owner for {family}", path, name
                )
            families.add((path, family))

        for name in diff.symbols:
            key = f"{path}::{name}"
            stages = record.functions.get(key, {})
            if key in pinned:
                return _refuse("LU_PINNED", "Active frame", path, name)
            if key in bindings:
                return _refuse(
                    "LU_OPAQUE_TARGET",
                    "Binding retained outside the function",
                    path,
                    name,
                )
            if name.rsplit(".", 1)[-1] in INITIALIZERS:
                return _refuse("LU_STARTUP_ONLY", "Initialization method", path, name)
            unsupported = (stages.keys() | nested.get(key, set())) - {
                Stage.FWD,
                Stage.GRAPHS,
            }
            function = FunctionPlan(
                function=key,
                level=Level.MODEL_FORWARD,
                stages=stages,
                swappable=bool(stages) and not unsupported,
                inferred_stage=None if stages else unobserved_stage(path, name),
            )
            if not stages:
                return _refuse(
                    "LU_PROVENANCE_GAP",
                    "Unobserved function",
                    path,
                    name,
                    functions=(function,),
                )
            if unsupported:
                return _refuse(
                    (
                        "LU_RESTART_REQUIRED"
                        if Stage.SERVE in unsupported
                        else "LU_STARTUP_ONLY"
                    ),
                    f"Unsupported stages: {', '.join(sorted(unsupported))}",
                    path,
                    name,
                    functions=(function,),
                )
            if name in diff.changed:
                functions.append(function)
            paths.add(path)

    if not paths:
        return _refuse("LU_INVALID_SOURCE", "No changed function bodies")
    files = tuple(sorted(paths))
    return Plan(
        level=Level.MODEL_FORWARD,
        rerun=(Stage.GRAPHS,),
        functions=tuple(functions),
        kernel_paths=tuple(sorted({path for path, _ in families})),
        kernel_families=tuple(sorted(families)),
        target_roles=(ProcessRole.RANK,),
        role_files={ProcessRole.RANK: files},
        semantic_files=files,
        invalidate_graph_archive=True,
        rebuild_graphs=True,
        live_eligible=True,
    )
