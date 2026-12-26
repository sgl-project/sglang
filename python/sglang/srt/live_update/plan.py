"""Plan all process and artifact obligations before projecting to one restart level."""

from __future__ import annotations

import enum
import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from itertools import chain

import msgspec

from sglang.srt.live_update.contracts import (
    FORWARD_STAGES,
    HTTP_ROOTS,
    STARTUP,
    Ownership,
    frozen_entries,
    ownership,
    worker_region,
)
from sglang.srt.live_update.dependencies import (
    INIT,
    SCHEDULE_CACHES,
    Dependencies,
    producer,
)
from sglang.srt.live_update.diagnostics import REFUSAL_CODES, Diagnostic, diagnostic
from sglang.srt.live_update.differ import diff_source, graph_output_diff
from sglang.srt.live_update.edit_guard import CONSTRUCTORS
from sglang.srt.live_update.kernels import KernelAdapter
from sglang.srt.live_update.recorder import (
    STAGE_MARKERS,
    ProcessRole,
    Stage,
    StageRecord,
    has_complete_coverage,
)
from sglang.srt.live_update.source_tree import (
    InvalidSourcePathError,
    SourceTree,
    StaleTreeError,
    validate_rel_path,
)


class Level(str, enum.Enum):
    """What applying an edit takes, lightest first."""

    # Swap the code objects; nothing was built from them and no serving state must reset.
    SWAP_ONLY = "swap only"
    # Swap, flush KV and lazy metadata-glue state, re-enter the event loop.
    RUNTIME = "Runtime"
    # Release all CUDA graphs, swap code, flush KV and lazy metadata-glue state, then re-run Plan.rerun.
    MODEL_FORWARD = "Model Forward"
    # Restart the ranks and detokenizer from the new tree; the weight cache keeps the weights.
    WARM_RESTART = "warm restart"
    # A warm restart that loads the weights again.
    WEIGHT = "Weight"
    # Restart the whole engine.
    FULL_RESTART = "full restart"


# The level a stage asks for of each function that ran in it.
STAGE_LEVEL: dict[Stage, Level] = {
    Stage.BOOT: Level.WARM_RESTART,
    Stage.LOAD_OTHER: Level.WARM_RESTART,
    Stage.CONSTRUCT: Level.WARM_RESTART,
    Stage.WEIGHTS: Level.WEIGHT,
    Stage.POOLS: Level.WARM_RESTART,
    Stage.BACKENDS: Level.MODEL_FORWARD,
    Stage.GRAPHS: Level.MODEL_FORWARD,
    Stage.WORKER_STATE: Level.WARM_RESTART,
    Stage.POST_CAPTURE: Level.WARM_RESTART,
    Stage.SCHED_INIT: Level.WARM_RESTART,
    Stage.SERVE: Level.RUNTIME,
    Stage.FWD: Level.MODEL_FORWARD,
}


class FileChange(msgspec.Struct, frozen=True, kw_only=True):
    path: str  # relative to the sglang package
    old: str | None  # None for an added file
    new: str | None  # None for a deleted file


class FunctionPlan(msgspec.Struct, frozen=True, kw_only=True):
    function: str  # "<file>::<qualname>"
    level: Level
    # The stages it ran in on a rank, each with the first chain of callers seen.
    stages: dict[Stage, tuple[str, ...]] = {}
    swappable: bool = True  # False for a function that a refusal covers


class Plan(msgspec.Struct, frozen=True, kw_only=True):
    level: Level
    # MODEL_FORWARD only: GRAPHS, preceded by BACKENDS when a function ran there.
    rerun: tuple[Stage, ...] = ()
    functions: tuple[FunctionPlan, ...] = ()
    # Kernel source paths and selected (path, adapter.family) pairs.
    kernel_paths: tuple[str, ...] = ()
    kernel_families: tuple[tuple[str, str], ...] = ()
    # Orthogonal action & invalidation flags computed as a union across all changed
    # definitions: a shared SERVE+GRAPHS helper sets both MODEL_FORWARD and
    # reenter_event_loop=True; reload_weights and invalidate_graph_archive survive
    # escalation to WARM_RESTART or FULL_RESTART.
    reload_weights: bool = False
    invalidate_graph_archive: bool = False
    reenter_event_loop: bool = False
    # Differ refusals, and why the stage table does not describe the records;
    # either makes the level at least WARM_RESTART.
    refused: tuple[str, ...] = ()
    stale: tuple[str, ...] = ()
    full_restart: bool = False
    worker_restart: bool = False
    rebuild_backends: bool = False
    rebuild_graphs: bool = False
    diagnostics: tuple[Diagnostic, ...] = ()
    live_eligible: bool = False
    fallback_level: Level | None = None
    reset_slots: tuple[str, ...] = ()
    requires_graph_mapping: bool = False


class Obligations(msgspec.Struct):
    """Monotone requirements. Project to the legacy Level only after the union."""

    full_restart: bool = False
    worker_restart: bool = False
    reload_weights: bool = False
    rebuild_backends: bool = False
    rebuild_graphs: bool = False
    invalidate_graph_archive: bool = False
    reenter_event_loop: bool = False

    def require(self, level):
        if level == Level.FULL_RESTART:
            self.full_restart = True
        if level == Level.WEIGHT:
            self.reload_weights = self.invalidate_graph_archive = True
        if level in RESTARTS:
            self.worker_restart = True
        if level == Level.MODEL_FORWARD:
            self.rebuild_graphs = self.invalidate_graph_archive = True
        if level == Level.RUNTIME:
            self.reenter_event_loop = True

    def observe(self, stages):
        self.rebuild_backends |= Stage.BACKENDS in stages
        for stage in stages:
            self.require(STAGE_LEVEL[stage])

    def merge(self, other):
        for field in self.__struct_fields__:
            if getattr(other, field):
                setattr(self, field, True)

    @property
    def level(self):
        for flag, level in (
            (self.full_restart, Level.FULL_RESTART),
            (self.reload_weights, Level.WEIGHT),
            (self.worker_restart, Level.WARM_RESTART),
            (self.rebuild_graphs, Level.MODEL_FORWARD),
            (self.reenter_event_loop, Level.RUNTIME),
        ):
            if flag:
                return level
        return Level.SWAP_ONLY


RESTARTS = (Level.WARM_RESTART, Level.WEIGHT, Level.FULL_RESTART)
_GAP_LEVEL = {
    ProcessRole.HTTP: Level.FULL_RESTART,
    ProcessRole.DETOKENIZER: Level.WARM_RESTART,
    ProcessRole.WEIGHT_DAEMON: Level.WEIGHT,
    ProcessRole.RANK: Level.WEIGHT,
}


class ApplyDecision(msgspec.Struct, frozen=True):
    allowed: bool
    action: str
    fallback_level: Level | None
    diagnostics: tuple[Diagnostic, ...]


def _inconsistent(plan, restart):
    return (
        plan.reload_weights != (plan.level == Level.WEIGHT)
        or plan.worker_restart != restart
        or not restart
        and plan.rebuild_graphs != (plan.level == Level.MODEL_FORWARD)
        or plan.rebuild_backends
        and not plan.rebuild_graphs
    )


def evaluate_apply_policy(plan: Plan, allow_fallback: bool = False) -> ApplyDecision:
    """An opt-in permits worker restarts only. Never execute invalid/stale source."""
    action = "reject"
    restart = plan.level in RESTARTS
    categories = {d.category for d in plan.diagnostics}
    if "INVALID" in categories:
        action = "fix_source"
    elif plan.stale or "REFRESH" in categories:
        action = "refresh"
    elif plan.full_restart or plan.level == Level.FULL_RESTART:
        action = "external_cold_start"
    elif _inconsistent(plan, restart):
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


def _epoch(records, digest, backend, runtime, expected):
    roster = sorted(records, key=lambda r: (r.role, r.rank, r.pid))
    value = [digest, backend, runtime, expected, roster]
    return hashlib.sha256(
        msgspec.json.Encoder(order="sorted").encode(value)
    ).hexdigest()


_PROCESSORS = ("srt/multimodal/processors/", "kernels/ops/mm/process/")
_TOKENIZER_INIT = (
    "srt/managers/tokenizer_manager.py::TokenizerManager.init_tokenizer_and_processor"
)
_MM_INIT = "srt/managers/multimodal_processor.py::import_processors"
_GRAPH_RPC = "srt/live_update/cuda_graph/rpc.py"


def _observed_keys(record):
    callers = (c for stages in record.functions.values() for c in stages.values())
    return chain(
        record.functions,
        record.registered,
        record.code_as_data,
        chain.from_iterable(callers),
    )


def _dormant_graph_rpc(records):
    # Direct RPC is disabled by the Scheduler. Also check load, grant and caller evidence.
    if not any(r.role == ProcessRole.HTTP for r in records):
        return False
    for r in records:
        if not r.loaded_files or _GRAPH_RPC in r.loaded_files:
            return False
        if any(
            k.partition("::")[0] == _GRAPH_RPC
            for k in chain(_observed_keys(r), r.live_entries or ())
        ):
            return False
    return True


def _inactive_processors(tree, changes, records):
    """Only unobserved processors on a positively identified text server."""
    if not any(path.startswith(_PROCESSORS) for path in changes):
        return set()
    if not any(
        r.role == ProcessRole.HTTP and r.functions.get(_TOKENIZER_INIT) for r in records
    ):
        return set()
    # Unchanged imports may also be dormant. Keep package and file-set edits strict.
    paths = {
        p
        for p in tree.active_paths()
        if p.startswith(_PROCESSORS) and p.endswith(".py")
    }
    for c in changes.values():
        if c.old is None or c.new is None or c.path.endswith("/__init__.py"):
            paths.discard(c.path)
    for r in records:
        if not r.loaded_files or _MM_INIT in r.functions:
            return set()
        paths.difference_update(r.loaded_files)
        paths.difference_update(
            k.partition("::")[0] for k in _observed_keys(r) if k.startswith(_PROCESSORS)
        )
    return paths


class _Evidence:
    """Shared by capabilities and check. Never take a majority vote over ranks."""

    def __init__(self, records, expected, backend, runtime, paths=None):
        self.records = records
        self.native_only = bool(paths) and all(
            p.endswith((".cu", ".cuh")) for p in paths
        )
        self.backend = backend
        self.runtime = runtime
        self.ranks = [r for r in records if r.is_rank]
        sources = {src for r in self.ranks for src in r.worker_sources}
        self.worker_files = sources
        self.worker_dirs = tuple(src for src in sources if src.endswith("/"))
        self.http_files = set()
        self.http_classes = set()
        self.inactive = set()
        self.http_registered = set()
        self.errors = []
        self.stages = {}
        self.consumers = defaultdict(set)
        self.data = defaultdict(set)
        roster = set()
        daemons = {}
        for r in records:
            self._record(r, roster, daemons)
        self.grants = frozen_entries(records, self.stages, paths)
        for spec in expected:
            if not any(actual[: len(spec)] == spec for actual in roster):
                self.errors.append((*spec[:2], "missing or replaced process"))
        self._verify_daemons(daemons)

    def _record(self, r, roster, daemons):
        if r.role == ProcessRole.HTTP:
            self.http_files.update(r.loaded_files)
            self.http_registered.update(k.partition("::")[0] for k in r.registered)
            # An instance survives worker replacement even if its method
            # has never run. A class definition or import alone is not enough.
            for key in r.functions:
                cls, dot, method = key.rpartition(".")
                if dot and method in CONSTRUCTORS and "::" in cls:
                    self.http_classes.add(cls)

        identity = (r.role, r.rank, r.pid, r.generation)
        if any(e[:2] == identity[:2] for e in roster):
            self.errors.append((r.role, r.rank, "duplicate process"))
        roster.add(identity)
        if not has_complete_coverage(r):
            self.errors.append((r.role, r.rank, "coverage gap or missing stage"))
        rank, daemon = r.is_rank, r.role == ProcessRole.WEIGHT_DAEMON
        for key, stages in r.functions.items():
            if ".<locals>." in key:
                key = key.partition(".<locals>.")[0]
            if rank:
                self.stages[key] = (
                    self.stages[key] | stages if key in self.stages else stages
                )
            else:
                self.consumers[r.role].add(key)
            if daemon and Stage.WEIGHTS in stages:
                daemons[r.rank] = r
        for key in r.registered:
            self.consumers[r.role].add(key.split(".<locals>.")[0])
        for key in r.code_as_data:
            self.data[key.split("::")[0]].add(r.role)

    def _verify_daemons(self, daemons):
        for r in self.ranks:
            ipc = any(
                k.startswith("srt/weight_cache/") and k.endswith(".load_model")
                for k in r.functions
            )
            if ipc or r.weight_manifest_version:
                daemon = daemons.get(r.rank)
                if (
                    not daemon
                    or daemon.generation > r.generation
                    or (
                        not r.weight_manifest_version
                        and daemon.generation != r.generation
                    )
                    or daemon.weight_manifest_version != r.weight_manifest_version
                ):
                    self.errors.append((r.role, r.rank, "unverified weight daemon"))

    def costs(self, path, name, local=True):
        key = f"{path}::{name}"
        consumers = self.consumers
        ob, reasons = Obligations(), []
        stages = self.stages.get(key, {})
        if stages:
            ob.observe(stages)
        if (
            producer(path, name)
            or key in consumers[ProcessRole.WEIGHT_DAEMON]
            or path.startswith("srt/model_loader/")
        ):
            ob.require(Level.WEIGHT)
        if ob.reload_weights:
            reasons.append("LU_WEIGHT_DEPENDENCY")
        parent = (
            ownership(path) == Ownership.PARENT_OWNED
            if local
            else path.startswith(HTTP_ROOTS)
        )
        if path in self.inactive:
            parent = False
            ob.require(Level.WARM_RESTART)
        if (
            parent
            or key in consumers[ProcessRole.HTTP]
            or key.rpartition(".")[0] in self.http_classes
            or key in self.http_classes
            or "BootstrapServer" in name
        ):
            ob.require(Level.FULL_RESTART)
            reasons.append("LU_PARENT_CONSUMER")
        init = name == INIT
        if (
            init
            and not local
            and path == _GRAPH_RPC
            and self.native_only
            and not self.errors
        ):
            # Retain the edge in the impact set so undo rechecks fresh records.
            init = not _dormant_graph_rpc(self.records)
        # A graph replay cannot rebuild a worker-owned product. Apply the
        # same floor to direct edits, transitive inputs and inverse checks.
        if (
            init
            or local
            and name.split(".")[-1] in CONSTRUCTORS
            or STAGE_MARKERS.get((path, name)) == Stage.WORKER_STATE
            or Stage.WORKER_STATE in stages
            or path in self.worker_files
            or path.startswith(self.worker_dirs)
        ):
            ob.require(Level.WARM_RESTART)
            reasons.append("LU_DERIVED_STATE")
        if (
            key in consumers[ProcessRole.DETOKENIZER]
            or key in consumers[ProcessRole.RANK]
        ):
            ob.require(Level.WARM_RESTART)
        if ob.worker_restart and not reasons:
            reasons.append("LU_RESTART_REQUIRED")
        return ob, reasons

    def unavailable(self, ob):
        return (
            ob.reenter_event_loop
            and not self.runtime
            or ob.rebuild_graphs
            and not self.backend
        )

    def entry(self, key, kernel=False):
        """Eligibility is the same for discovery and actual planning."""
        path, symbol = key.split("::", 1)
        ob, reasons = self.costs(path, symbol)
        grant = self.grants.get(key)
        stages = self.stages.get(key, {})
        if kernel:
            ob.require(Level.RUNTIME)
            ob.require(Level.MODEL_FORWARD)
        elif not grant or not worker_region(path, symbol):
            reasons.append("LU_NOT_ALLOWLISTED")
        elif grant.mode != "observed":
            ob.require(Level.RUNTIME if grant.mode == "serve" else Level.MODEL_FORWARD)
        elif not stages.keys() & FORWARD_STAGES and not reasons:
            reasons.append("LU_RESTART_REQUIRED")
        if producer(path):
            ob.require(Level.WEIGHT)
            reasons.append("LU_WEIGHT_DEPENDENCY")
        if path.endswith(STARTUP):
            reasons.append("LU_RESTART_REQUIRED")
        if (kernel or grant and grant.mode == "observed") and not stages:
            reasons.append("LU_NOT_OBSERVED")
        if self.unavailable(ob):
            reasons.append("LU_RESTART_REQUIRED")
        if reasons:
            ob.require(Level.WARM_RESTART)
        return ob, reasons


def _import_ready(item, ranks):
    module = item.module
    if module.startswith("sglang."):
        path = module[7:].replace(".", "/")
        files = {path + ".py", path + "/__init__.py"}
        return all(files.intersection(r.loaded_files) for r in ranks)
    # Swap repeats the binding check in every interpreter before touching live code.
    loaded = sys.modules.get(module)
    return loaded is not None and (
        not item.imported_name or item.imported_name in vars(loaded)
    )


class _Planner:
    def __init__(self, evidence, kernels):
        self.e = evidence
        self.kernels = kernels
        self.ob = Obligations()
        self.issues = {}
        self.refused = []
        self.functions = []
        self.families = set()
        self.slots = set()
        self.requires_graph_mapping = False
        self.resolved = {}
        for role, rank, error in evidence.errors:
            self.reject(
                "LU_PROVENANCE_GAP",
                level=_GAP_LEVEL[role],
                detail=f"{role.value}[{rank}] {error}",
            )

    def reject(self, code, path="", symbol="", level=Level.WARM_RESTART, detail=""):
        self.ob.require(level)
        self.issues[code, path, symbol, detail] = None

    def consumers(self, deps, keys, *, inactive=False):
        blocked = False
        for key in keys:
            path, name, local = key
            if (
                inactive
                and not local
                and path not in self.e.inactive
                and ownership(path) == Ownership.PARENT_OWNED
            ):
                self.reject("LU_PARENT_CONSUMER", path, name, level=Level.FULL_RESTART)
            # Two headers can reach the same launcher. Merge once but block both.
            if key not in self.resolved:
                self.slots.update(deps.state_slots(path, name))
                # Native-only edits switch proxies in place. A Python dependency
                # can instead change the value stored by the cache itself.
                if not self.e.native_only and any(
                    name in f.cache_once for f in deps.facts(path)
                ):
                    if name in SCHEDULE_CACHES.get(path, ()):
                        self.ob.require(Level.MODEL_FORWARD)
                    else:
                        self.reject(
                            "LU_DERIVED_STATE",
                            path,
                            name,
                            detail="unmanaged cache_once",
                        )
                ob, reasons = self.e.costs(*key)
                self.resolved[key] = ob.worker_restart
                if ob.worker_restart or ob.rebuild_graphs or ob.reenter_event_loop:
                    self.ob.merge(ob)
                for reason in reasons:
                    self.reject(reason, key[0], key[1])
            blocked |= self.resolved[key]
        return blocked

    def native(self, change, deps):
        p = change.path
        if p.endswith(".json"):
            if change.new is not None:
                try:
                    json.loads(change.new)
                except ValueError as exc:
                    self.reject("LU_INVALID_SOURCE", p, detail=str(exc))
            self.reject("LU_RESTART_REQUIRED", p)
        elif p.endswith((".cu", ".cuh", ".h", ".hpp")) and p.startswith("kernels/jit/"):
            blocked = self.consumers(deps, deps.affected(p))
            if change.old is None or change.new is None:
                self.reject("LU_FILE_ADDED_DELETED", p)
            elif not blocked and not self.e.data[p]:
                families = {
                    (p, a.family)
                    for a in self.kernels
                    if a.family and a.owns(p) and p.endswith((".cu", ".cuh"))
                }
                if families and deps.tree and deps.tree.read_bytes(p) is not None:
                    self.families.update(families)
                    self.ob.require(Level.MODEL_FORWARD)
                    self.ob.require(Level.RUNTIME)
                else:
                    self.reject("LU_KERNEL_UNCERTIFIED", p)
        else:
            self.reject("LU_KERNEL_UNCERTIFIED", p, level=Level.FULL_RESTART)

    def file(self, change, deps):
        path, e = change.path, self.e
        owner = ownership(path)
        for role in e.data[path]:
            self.reject(
                "LU_DERIVED_STATE",
                path,
                level=_GAP_LEVEL[role],
                detail="source consumed as data",
            )
        if path.endswith((".md", ".rst")) or path.rpartition("/")[2] in {
            "LICENSE",
            "AUTHORS",
            "README",
        }:
            self.reject("LU_RESTART_REQUIRED", path)
            return
        diff = diff_source(change.old, change.new) if path.endswith(".py") else None
        if diff and diff.refused:
            checked = graph_output_diff(path, change.old, change.new, diff)
            if checked is not diff:
                self.requires_graph_mapping = True
                self.ob.require(Level.MODEL_FORWARD)
                diff = checked
        if diff and not (
            diff.symbols
            or diff.issues
            or diff.imports
            or path.startswith("srt/entrypoints/")
        ):
            return
        self.ob.invalidate_graph_archive = True
        added_file = change.old is None or change.new is None
        if diff:
            self.refused.extend(f"{path}::{reason}" for reason in diff.refused)
            for code, symbol in diff.issues:
                self.reject(
                    code,
                    path,
                    symbol,
                    Level.FULL_RESTART
                    if code == "LU_POLICY_CHANGED"
                    else Level.WARM_RESTART,
                )
        if self._restart_floor(owner, change, diff, deps, added_file):
            return
        if not diff:
            return self.native(change, deps)
        if diff.structural and deps.http_layout(path):
            self.reject("LU_PARENT_CONSUMER", path, level=Level.FULL_RESTART)
        self._bindings(path, diff, owner, added_file)
        self.consumers(
            deps, deps.affected(path, diff.symbols), inactive=path in e.inactive
        )
        self._functions(path, diff)

    def _restart_floor(self, owner, change, diff, deps, added_file):
        path = change.path
        if owner == Ownership.INDEPENDENT or path.startswith("srt/live_update/"):
            self.reject("LU_PARENT_CONSUMER", path, level=Level.FULL_RESTART)
            return True
        if path in self.e.inactive:
            self.reject(
                "LU_RESTART_REQUIRED",
                path,
                detail="Inactive processor on a text-only server",
            )
        elif owner == Ownership.PARENT_OWNED:
            if (
                path == "srt/environ.py"
                and not added_file
                and not any(c == "LU_INVALID_SOURCE" for c, _ in diff.issues)
                and deps.worker_env(change)
            ):
                self.reject("LU_RESTART_REQUIRED", path)
                return True
            self.reject("LU_PARENT_CONSUMER", path, level=Level.FULL_RESTART)
        if owner == Ownership.UNKNOWN:
            self.reject("LU_UNKNOWN_OWNER", path, level=Level.FULL_RESTART)
            if path.startswith(("srt/", "kernels/")):
                self.reject("LU_WEIGHT_DEPENDENCY", path, level=Level.WEIGHT)
        if owner in (Ownership.DETOK_PRIVATE, Ownership.DEVELOPMENT):
            self.reject("LU_RESTART_REQUIRED", path)
        if producer(path, file_change=added_file):
            self.reject("LU_WEIGHT_DEPENDENCY", path, level=Level.WEIGHT)
        return False

    def _bindings(self, path, diff, owner, added_file):
        e = self.e
        if path.startswith("srt/models/") and diff.added:
            self.reject("LU_NEW_HELPER", path)
        if (
            owner == Ownership.SHARED_MODULE
            and path in e.http_files
            and (
                added_file
                or any("." in s and not worker_region(path, s) for s in diff.symbols)
            )
        ):
            self.reject("LU_PARENT_CONSUMER", path, level=Level.FULL_RESTART)
        for item in diff.imports:
            if not _import_ready(item, e.ranks):
                self.reject("LU_IMPORT_NOT_READY", path, item.bound_name)
        if (diff.structural or diff.imports) and path in e.http_registered:
            self.reject("LU_PARENT_CONSUMER", path, level=Level.FULL_RESTART)

    def _functions(self, path, diff):
        e = self.e
        helpers = {f.qualname for f in diff.added}
        families = dict(diff.kernel_functions)
        for name in diff.symbols:
            if name in helpers:
                continue
            key = f"{path}::{name}"
            family = families.get(name)
            local, reasons = e.entry(key, name in diff.kernel_symbols)
            if family:
                if not any(a.family == family and a.owns(path) for a in self.kernels):
                    reasons.append("LU_KERNEL_UNCERTIFIED")
                elif not reasons:
                    self.families.add((path, family))
            for reason in reasons:
                self.reject(reason, path, name)
            self.ob.merge(local)
            if name not in diff.kernel_symbols:
                self.functions.append(
                    FunctionPlan(
                        function=key,
                        stages=e.stages.get(key, {}),
                        level=local.level,
                        swappable=name in diff.changed and not reasons,
                    )
                )

    def valid_inputs(self, changes):
        valid = {}
        for change in changes:
            try:
                path = validate_rel_path(change.path)
            except InvalidSourcePathError as exc:
                self.reject("LU_INVALID_SOURCE", detail=str(exc))
                continue
            if path in valid or change.old is change.new is None:
                self.reject("LU_INVALID_SOURCE", path)
                if ownership(path) in (Ownership.PARENT_OWNED, Ownership.INDEPENDENT):
                    self.reject("LU_PARENT_CONSUMER", path, level=Level.FULL_RESTART)
                if producer(path):
                    self.reject("LU_WEIGHT_DEPENDENCY", path, level=Level.WEIGHT)
            elif change.old != change.new:
                valid[path] = change
        return valid

    def finish(self, impact=None):
        # Keep names only for undo. Never pin a staging tree or an old record.
        if impact is not None:
            impact.update(self.resolved)
        ob = self.ob
        if self.e.unavailable(ob):
            self.reject(
                "LU_RESTART_REQUIRED",
                detail="runtime re-entry or graph rebuild unavailable",
            )
        slots = tuple(sorted(self.slots))
        for slot in slots:
            if not all(slot in rank.managed_slots for rank in self.e.ranks):
                self.reject(
                    "LU_DERIVED_STATE",
                    *slot.split("::", 1),
                    detail="unmanaged lazy field",
                )
        if ob.worker_restart and not self.issues:
            self.reject("LU_RESTART_REQUIRED", detail="dependent startup state")
        invalid = any(
            REFUSAL_CODES[k[0]]["category"] in ("INVALID", "REFRESH")
            for k in self.issues
        )
        level = ob.level
        fallback = level if level in RESTARTS and not invalid else None
        diagnostics = tuple(diagnostic(*k, fallback) for k in self.issues)
        rerun = ()
        if level == Level.MODEL_FORWARD:
            rerun = (
                (Stage.BACKENDS, Stage.GRAPHS)
                if ob.rebuild_backends
                else (Stage.GRAPHS,)
            )
        return Plan(
            level=level,
            reset_slots=slots,
            requires_graph_mapping=self.requires_graph_mapping,
            rerun=rerun,
            functions=tuple(self.functions),
            kernel_paths=tuple(sorted({p for p, _ in self.families})),
            kernel_families=tuple(sorted(self.families)),
            **msgspec.to_builtins(ob),
            diagnostics=diagnostics,
            fallback_level=fallback,
            live_eligible=not diagnostics and level not in RESTARTS,
            refused=tuple(self.refused),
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
    _impact: set | None = None,
) -> Plan:
    """Check trusted active/candidate pairs. Re-run against fresh evidence before commit."""
    flags = backend_certified, allow_live_runtime
    evidence = _Evidence(
        records, expected_processes, *flags, paths={c.path for c in changes}
    )
    planner = _Planner(evidence, kernels)
    if weight_changed:
        planner.reject("LU_WEIGHT_DEPENDENCY", level=Level.WEIGHT)
    planner.ob.invalidate_graph_archive |= forward_changed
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
                    level=Level.WEIGHT,
                    detail="missing rank records",
                )
            elif text_only is True and source_tree and not evidence.errors:
                evidence.inactive = _inactive_processors(source_tree, valid, records)
            deps = Dependencies.for_patch(source_tree, tuple(valid.values()))
            for change in valid.values():
                planner.file(change, deps)
        if source_tree:
            source_tree.verify_staged()
    except StaleTreeError as exc:
        planner.reject("LU_STALE_CAPABILITY", detail=str(exc))
    except (InvalidSourcePathError, UnicodeError, OSError) as exc:
        planner.reject("LU_INVALID_SOURCE", detail=str(exc))
    return planner.finish(_impact)


def undo_covered(plan, paths, impact, records, roster):
    """Recheck just the recorded consumers, without re-parsing or re-planning."""
    evidence = _Evidence(records, roster, True, True, set(paths))
    if evidence.errors or evidence.data.keys() & paths.keys():
        return False
    if any(not set(plan.reset_slots).issubset(r.managed_slots) for r in evidence.ranks):
        return False
    needs = Obligations()
    for key in impact:
        needs.merge(evidence.costs(*key)[0])
    return all(
        not getattr(needs, f) or getattr(plan, f) for f in needs.__struct_fields__
    )
