"""Stage-driven, multi-role Live Update planner.

Prefer observations, then explicit file and directory defaults.
Snapshot refresh is an independent caller request.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Sequence

import msgspec
from sglang_live_update import package_root
from sglang_live_update.contracts import (
    DEVELOPMENT_PREFIXES,
    FORWARD_STAGES,
    INITIALIZERS,
    STARTUP_STAGES,
    default_stage,
    is_multimodal_pool_module,
    is_startup_only,
    unobserved_stage,
)
from sglang_live_update.diagnostics import REFUSAL_CODES, Diagnostic, diagnostic
from sglang_live_update.differ import diff_source
from sglang_live_update.kernels import KernelAdapter
from sglang_live_update.source_tree import (
    InvalidSourcePathError,
    SourceTree,
    StaleTreeError,
    _module,
    validate_rel_path,
)

from sglang.srt.live_update.lifecycle import STAGE_LEVEL as STAGE_LEVEL
from sglang.srt.live_update.lifecycle import STAGE_MARKERS
from sglang.srt.live_update.lifecycle import Level as Level
from sglang.srt.live_update.lifecycle import ProcessRole, Stage
from sglang.srt.live_update.plan import FileChange as FileChange
from sglang.srt.live_update.plan import FunctionPlan
from sglang.srt.live_update.plan import Plan as Plan
from sglang.srt.live_update.recorder import StageRecord, has_complete_coverage

RESTARTS = (Level.WARM_RESTART, Level.FULL_RESTART)


def startup_use(stages):
    # LOAD_OTHER is the generic loader scope, not evidence of persistent state
    # when we also saw the helper execute in ordinary serving.
    startup = stages.keys() & STARTUP_STAGES
    if Stage.SERVE in stages:
        startup.discard(Stage.LOAD_OTHER)
    return bool(startup)


def _restart_level(role: ProcessRole) -> Level:
    return Level.FULL_RESTART if role == ProcessRole.HTTP else Level.WARM_RESTART


class ApplyDecision(msgspec.Struct, frozen=True):
    allowed: bool
    action: str
    fallback_level: Level | None
    diagnostics: tuple[Diagnostic, ...]


def evaluate_apply_policy(plan: Plan, allow_fallback: bool = False) -> ApplyDecision:
    action = "reject"
    restart = plan.level in RESTARTS
    categories = {d.category for d in plan.diagnostics}
    if "INVALID" in categories:
        action = "fix_source"
    elif plan.stale or "REFRESH" in categories:
        action = "refresh"
    elif plan.full_restart or plan.level == Level.FULL_RESTART:
        action = "external_cold_start"
    elif (
        plan.worker_restart != restart
        or (plan.reload_weights and not restart)
        or (not restart and plan.rebuild_graphs != (plan.level == Level.MODEL_FORWARD))
    ):
        action = "reject"
    elif plan.live_eligible and not (categories or plan.refused or restart):
        action = "live"
    elif (
        allow_fallback is True
        and restart
        and not plan.live_eligible
        and plan.fallback_level == plan.level
    ):
        action = "restart"
    return ApplyDecision(
        action in ("live", "restart"), action, plan.fallback_level, plan.diagnostics
    )


def _epoch(records, digest, backend, runtime, expected) -> str:
    roster = sorted(records, key=lambda r: (r.role, r.rank, r.pid))
    value = [digest, backend, runtime, expected, roster]
    return hashlib.sha256(
        msgspec.json.Encoder(order="sorted").encode(value)
    ).hexdigest()


class Evidence:
    """Aggregated process records across HTTP, DETOKENIZER, RANK, and WEIGHT_DAEMON."""

    def __init__(self, records, expected, backend: bool, runtime: bool):
        self.records = records
        self.backend, self.runtime = backend, runtime
        self.ranks = [r for r in records if r.is_rank]
        self.errors = []
        self.role_stages = defaultdict(lambda: defaultdict(dict))
        self.rank_stages = self.role_stages[ProcessRole.RANK]
        self.loaded_by_role = defaultdict(set)
        self.pinned = defaultdict(set)
        self.graph_files = set()
        self.local_hits = set()
        self.inferred = {}
        roster = {}
        for r in records:
            key = (r.role, r.rank)
            if key in roster or not has_complete_coverage(r):
                self.errors.append((*key, "duplicate process or incomplete coverage"))
            roster[key] = r
            if r.role == ProcessRole.WEIGHT_DAEMON:
                continue
            self.loaded_by_role[r.role].update(r.loaded_files)
            if r.is_rank:
                self.local_hits.update(r.local_hits)
            for name in r.pinned:
                self.pinned[name].add(r.role)
                self.loaded_by_role[r.role].add(name.partition("::")[0])
            by_name = self.role_stages[r.role]
            for name, stages in r.functions.items():
                by_name[name.partition(".<locals>.")[0]].update(stages)
                if r.is_rank and Stage.GRAPHS in stages:
                    path, _, qualname = name.partition("::")
                    if (path, qualname) not in STAGE_MARKERS:
                        self.graph_files.add(path)
        for spec in expected:
            r = roster.get(spec[:2])
            if not r or (r.pid, r.generation)[: len(spec) - 2] != spec[2:]:
                self.errors.append((*spec[:2], "missing or replaced process"))
        if any(t[0] == ProcessRole.WEIGHT_DAEMON for t in expected):
            for r in self.ranks:
                daemon = roster.get((ProcessRole.WEIGHT_DAEMON, r.rank))
                if (
                    not daemon
                    or daemon.generation > r.generation
                    or (
                        r.weight_manifest_version
                        and daemon.weight_manifest_version != r.weight_manifest_version
                    )
                ):
                    self.errors.append((r.role, r.rank, "unverified weight daemon"))

    def infer(self, tree: SourceTree, role: ProcessRole):
        from sglang_live_update.dependencies import infer_stages

        if role not in self.inferred:
            paths = {p for p in self.loaded_by_role[role] if p.endswith(".py")}
            self.inferred[role] = infer_stages(
                tree, paths, self.role_stages[role], rank=role == ProcessRole.RANK
            )
        return self.inferred[role]

    def loaded_roles(self, path):
        return {role for role, files in self.loaded_by_role.items() if path in files}


def _import_ready(
    item, target_roles: set[ProcessRole], records: Sequence[StageRecord]
) -> bool:
    module = item.module
    if module.startswith("sglang."):
        rel = module[7:].replace(".", "/")
        candidates = {rel + ".py", rel + "/__init__.py"}
        # A local import binds at call time. It need not be loaded by HTTP.
        if item.local:
            package = package_root()
            return any((package / p).is_file() for p in candidates)
        for r in records:
            if r.role in target_roles and not candidates.intersection(r.loaded_files):
                return False
        return True
    loaded = sys.modules.get(module)
    return loaded is not None and (
        not item.imported_name or item.imported_name in vars(loaded)
    )


class _Planner:
    def __init__(
        self,
        evidence: Evidence,
        kernels: Sequence[KernelAdapter],
        tree: SourceTree | None,
    ):
        self.e = evidence
        self.kernels = kernels
        self.tree = tree
        self.required = set()
        self.reload_weights = self.invalidate_graph_archive = self.backends = False
        self.issues: dict[tuple[str, str, str, str], None] = {}
        self.functions: list[FunctionPlan] = []
        self.families: set[tuple[str, str]] = set()
        self.role_files: dict[ProcessRole, set[str]] = defaultdict(set)
        self.semantic_files: set[str] = set()
        self.added_exports = {}
        self.helpers = {}
        for role, rank, error in evidence.errors:
            self.reject(
                "LU_PROVENANCE_GAP",
                level=_restart_level(role),
                detail=f"{role.value}[{rank}] {error}",
            )

    def reject(
        self,
        code: str,
        path: str = "",
        symbol: str = "",
        level: Level = Level.WARM_RESTART,
        detail: str = "",
    ) -> None:
        self.required.add(level)
        self.issues[code, path, symbol, detail] = None

    def _native(self, change: FileChange) -> None:
        p = change.path
        if p.endswith(".json"):
            if change.new is not None:
                try:
                    json.loads(change.new)
                except ValueError as exc:
                    self.reject("LU_INVALID_SOURCE", p, detail=str(exc))
                    return
            if p == "srt/utils/auth_levels.json":
                self.reject("LU_STARTUP_ONLY", p, level=Level.FULL_RESTART)
            else:
                self.reject("LU_RESTART_REQUIRED", p)
            return
        if p.endswith((".cu", ".cuh", ".h", ".hpp")) and p.startswith("kernels/jit/"):
            if change.old is None or change.new is None:
                self.reject("LU_FILE_ADDED_DELETED", p)
                return
            families = {
                (p, a.family)
                for a in self.kernels
                if a.family and a.owns(p) and p.endswith((".cu", ".cuh"))
            }
            if families and self.tree and self.tree.read_bytes(p) is not None:
                self.families.update(families)
                self.required.add(Level.MODEL_FORWARD)
                self.required.add(Level.RUNTIME)
                self.role_files[ProcessRole.RANK].add(p)
            else:
                self.reject("LU_KERNEL_UNCERTIFIED", p)
            return
        self.reject("LU_KERNEL_UNCERTIFIED", p, level=Level.FULL_RESTART)

    def file(self, change: FileChange, *, text_only: bool = False) -> None:
        path = change.path
        loaded_roles = self.e.loaded_roles(path)

        if is_startup_only(path):
            self.reject("LU_STARTUP_ONLY", path, level=Level.FULL_RESTART)
            return

        if not path.endswith(".py"):
            if path.startswith(DEVELOPMENT_PREFIXES) or path.endswith((".md", ".rst")):
                return
            self._native(change)
            return

        if path in self.helpers:
            diff = self.helpers[path]
            loaded_roles = {ProcessRole.RANK}
        else:
            diff = diff_source(change.old, change.new)
        if any(code == "LU_INVALID_SOURCE" for code, _ in diff.issues):
            self.reject("LU_INVALID_SOURCE", path, detail="; ".join(diff.refused))
            return
        if not (diff.symbols or diff.issues or diff.imports or diff.constants):
            return
        self.semantic_files.add(path)
        if not loaded_roles:
            if (change.old is None or change.new is None) and not path.startswith(
                DEVELOPMENT_PREFIXES
            ):
                self.reject("LU_FILE_ADDED_DELETED", path)
            return
        owner = (
            Level.FULL_RESTART
            if ProcessRole.HTTP in loaded_roles
            else Level.WARM_RESTART
        )
        if is_multimodal_pool_module(path) and not (
            text_only and path.startswith("srt/multimodal/processors/")
        ):
            self.reject(
                "LU_STARTUP_ONLY",
                path,
                level=Level.FULL_RESTART,
                detail="multimodal worker pool",
            )
            return
        if diff.issues:
            for code, name in diff.issues:
                self.reject(code, path, name, owner)
            return
        for item in diff.imports:
            added = self.added_exports.get((item.module, item.imported_name))
            if added in self.helpers and path not in self.helpers:
                for role in loaded_roles:
                    self.role_files[role].add(added)
            elif item.local and added:
                self.reject("LU_IMPORT_NOT_READY", path, item.bound_name)
            elif not _import_ready(item, loaded_roles, self.e.records):
                self.reject("LU_IMPORT_NOT_READY", path, item.bound_name, owner)

        for name, family in diff.kernel_functions:
            if not any(a.family == family and a.owns(path) for a in self.kernels):
                self.reject("LU_KERNEL_UNCERTIFIED", path, name, detail=family)
            else:
                self.families.add((path, family))
                self.required.update((Level.MODEL_FORWARD, Level.RUNTIME))
                self.role_files[ProcessRole.RANK].add(path)

        # All loaded owners must see the same module bindings, including HTTP
        # when a worker-only restart will be used for another edited file.
        if not (
            diff.changed or diff.added or diff.removed or diff.constants or diff.imports
        ):
            return
        for role in loaded_roles:
            self.role_files[role].add(path)
        self.required.add(Level.RUNTIME)
        if diff.constants and not diff.symbols and ProcessRole.HTTP in loaded_roles:
            # Parent startup settings commonly feed persistent pools on import.
            self.reject("LU_STARTUP_ONLY", path, level=owner)
        if diff.constants and path in self.e.graph_files:
            self.required.add(Level.MODEL_FORWARD)
        for name in (*diff.changed, *diff.added, *diff.removed):
            self._function(path, name, loaded_roles, owner)

    def _function(self, path, name, roles, owner):
        key = f"{path}::{name}"
        rank = self.e.rank_stages.get(key, {})
        level, fallback = Level.RUNTIME, None
        if name.rsplit(".", 1)[-1] in INITIALIZERS:
            level = owner
            self.reject("LU_STARTUP_ONLY", path, name, level, "initialization")
        seen = False
        inferred = set()
        for role in sorted(roles):
            stages = self.e.role_stages[role].get(key, {})
            seen |= bool(stages)
            if self.infer_dormant and self.tree and path not in self.helpers:
                possible = self.e.infer(self.tree, role).get(key, set())
                if role == ProcessRole.RANK:
                    inferred.update(possible.difference(rank))
                stages = stages | dict.fromkeys(possible, ())
            if role in self.e.pinned.get(key, ()):
                self.reject("LU_PINNED", path, name, _restart_level(role), role.value)
            elif startup_use(stages):
                self.reject(
                    "LU_STARTUP_ONLY", path, name, _restart_level(role), role.value
                )
            else:
                continue
            if level != Level.FULL_RESTART:
                level = _restart_level(role)

        if not seen and level not in RESTARTS:
            fallback = unobserved_stage(path, name)
            if fallback is None and not inferred:
                level = owner
                self.reject("LU_RESTART_REQUIRED", path, name, level, "Unknown stage")
            elif fallback in STARTUP_STAGES:
                level = owner
                self.reject("LU_STARTUP_ONLY", path, name, level, fallback.value)

        # A first request can miss a different branch already in a captured graph.
        graph_file = path in self.e.graph_files and (
            not rank or key in self.e.local_hits
        )
        if level not in RESTARTS and (
            (rank.keys() | inferred) & FORWARD_STAGES
            or graph_file
            or (fallback in FORWARD_STAGES and ProcessRole.RANK in roles)
        ):
            self.backends |= (
                Stage.BACKENDS in rank
                or Stage.BACKENDS in inferred
                or fallback == Stage.BACKENDS
            )
            level = Level.MODEL_FORWARD
            self.required.add(level)
        self.functions.append(
            FunctionPlan(
                function=key,
                stages=rank,
                level=level,
                swappable=level not in RESTARTS,
                inferred_stage=fallback,
                inferred_stages=tuple(sorted(inferred)),
            )
        )

    def valid_inputs(self, changes: Sequence[FileChange]) -> dict[str, FileChange]:
        valid: dict[str, FileChange] = {}
        for change in changes:
            try:
                path = validate_rel_path(change.path)
            except InvalidSourcePathError as exc:
                self.reject("LU_INVALID_SOURCE", detail=str(exc))
                continue
            if path in valid or (change.old is None and change.new is None):
                self.reject("LU_INVALID_SOURCE", path)
            elif change.old != change.new:
                valid[path] = change
                if change.old is None and path.endswith(".py"):
                    self._new_module(path, change.new)
        return valid

    def _new_module(self, path: str, source: str) -> None:
        # Diff against an empty namespace so helpers use the ordinary swap checks.
        diff = diff_source("", source)
        name = _module(path)
        if any(code == "LU_INVALID_SOURCE" for code, _ in diff.issues):
            self.reject("LU_INVALID_SOURCE", path, detail=diff.refused[0])
        if (
            name in sys.modules
            or path.endswith("/__init__.py")
            or self.e.loaded_roles(path)
        ):
            return
        for fn in diff.added:
            self.added_exports[name, fn] = path
        if (
            diff.added
            and not diff.issues
            and not diff.kernel_functions
            and STAGE_LEVEL.get(default_stage(path))
            in (Level.MODEL_FORWARD, Level.RUNTIME)
            and all(part.isidentifier() for part in path[:-3].split("/"))
        ):
            self.helpers[path] = diff
            self.added_exports[name, None] = path

    def finish(self) -> Plan:
        graph = Level.MODEL_FORWARD in self.required
        runtime = Level.RUNTIME in self.required
        if (runtime and not self.e.runtime) or (graph and not self.e.backend):
            self.reject(
                "LU_RESTART_REQUIRED",
                detail="runtime re-entry or graph rebuild unavailable",
            )
        level = next(
            (lv for lv in reversed(Level) if lv in self.required), Level.SWAP_ONLY
        )
        invalid = any(
            REFUSAL_CODES[k[0]]["category"] in ("INVALID", "REFRESH")
            for k in self.issues
        )
        fallback = level if level in RESTARTS and not invalid else None
        diagnostics = tuple(diagnostic(*k, fallback) for k in self.issues)
        rerun: tuple[Stage, ...] = ()
        if level == Level.MODEL_FORWARD:
            rerun = (Stage.BACKENDS, Stage.GRAPHS) if self.backends else (Stage.GRAPHS,)
        role_files = {
            role: tuple(sorted(paths))
            for role, paths in self.role_files.items()
            if paths
        }
        target_roles = tuple(
            role
            for role in (ProcessRole.RANK, ProcessRole.DETOKENIZER, ProcessRole.HTTP)
            if role in role_files
        )
        return Plan(
            level=level,
            rerun=rerun,
            functions=tuple(self.functions),
            kernel_paths=tuple(sorted({p for p, _ in self.families})),
            kernel_families=tuple(sorted(self.families)),
            target_roles=target_roles,
            role_files=role_files,
            semantic_files=tuple(sorted(self.semantic_files)),
            full_restart=level == Level.FULL_RESTART,
            worker_restart=level in RESTARTS,
            reload_weights=self.reload_weights,
            rebuild_backends=self.backends,
            rebuild_graphs=graph,
            invalidate_graph_archive=self.invalidate_graph_archive or graph,
            reenter_event_loop=runtime,
            diagnostics=diagnostics,
            fallback_level=fallback,
            live_eligible=not diagnostics and level not in RESTARTS,
            rewrite_limit=2
            if diagnostics and all(d.rewrite_allowed for d in diagnostics)
            else 0,
            refused=tuple(d.reason for d in diagnostics),
            stale=tuple(d.reason for d in diagnostics if d.category == "REFRESH"),
        )


def plan(
    changes: Sequence[FileChange],
    records: Sequence[StageRecord],
    source_tree: SourceTree | None = None,
    kernels: Sequence[KernelAdapter] = (),
    expected_processes: Sequence[
        tuple[ProcessRole, int] | tuple[ProcessRole, int, int, int]
    ] = (),
    weight_changed: bool = False,
    forward_changed: bool = False,
    backend_certified: bool = False,
    allow_live_runtime: bool = False,
    *,
    base_digest: str | None = None,
    capability_epoch: str | None = None,
    text_only: bool = False,
    infer_dormant: bool = False,
) -> Plan:
    """Classify a set of file changes against live process StageRecords."""
    flags = backend_certified, allow_live_runtime
    evidence = Evidence(records, expected_processes, *flags)
    planner = _Planner(evidence, kernels, source_tree)
    planner.infer_dormant = infer_dormant
    if weight_changed:
        planner.reload_weights = True
        planner.invalidate_graph_archive = True
        planner.reject("LU_RESTART_REQUIRED", detail="explicit weight refresh")
    planner.invalidate_graph_archive |= forward_changed
    try:
        if source_tree:
            source_tree.verify_staged()
        pinned = base_digest is not None or capability_epoch is not None
        if pinned:
            digest = source_tree.active_digest() if source_tree else ""
            stale_epoch = capability_epoch is not None and capability_epoch != _epoch(
                records, digest, *flags, expected_processes
            )
            if base_digest not in (None, digest) or stale_epoch:
                planner.reject(
                    "LU_STALE_CAPABILITY", detail="Digest or capability epoch changed"
                )
        valid = planner.valid_inputs(changes)
        if source_tree:
            source_tree.verify_changes(valid, pinned=pinned)
        if valid:
            if not evidence.ranks:
                planner.reject(
                    "LU_PROVENANCE_GAP",
                    detail="missing rank records",
                )
            for change in valid.values():
                planner.file(change, text_only=text_only)
        if source_tree:
            source_tree.verify_staged()
    except StaleTreeError as exc:
        planner.reject("LU_STALE_CAPABILITY", detail=str(exc))
    except (InvalidSourcePathError, UnicodeError, OSError) as exc:
        planner.reject("LU_INVALID_SOURCE", detail=str(exc))
    return planner.finish()


def undo_covered(
    previous_plan: Plan,
    paths: dict[str, str | None],
    records: Sequence[StageRecord],
    roster,
    baseline_loaded: dict[str, frozenset[ProcessRole]] | None = None,
    *,
    restarting=False,
) -> bool:
    """Only the original owners and processes with journaled bindings can undo."""
    evidence = Evidence(records, roster, True, True)
    if evidence.errors:
        return False
    for path in previous_plan.semantic_files:
        current = evidence.loaded_roles(path)
        if restarting:
            current.intersection_update({ProcessRole.HTTP})
        if baseline_loaded is not None:
            current.difference_update(baseline_loaded.get(path, ()))
        if any(path not in previous_plan.role_files.get(role, ()) for role in current):
            return False
    if restarting:
        # Restart drops worker frames but must leave suspended HTTP requests intact.
        return not any(
            ProcessRole.HTTP in roles and name.partition("::")[0] in paths
            for name, roles in evidence.pinned.items()
        )
    for fn in previous_plan.functions:
        if fn.function in evidence.pinned:
            return False
        observed = evidence.rank_stages.get(fn.function, {})
        if startup_use(observed):
            return False
        if (
            Stage.GRAPHS in observed or Stage.FWD in observed
        ) and not previous_plan.rebuild_graphs:
            return False
        if Stage.BACKENDS in observed and not previous_plan.rebuild_backends:
            return False
    return True
