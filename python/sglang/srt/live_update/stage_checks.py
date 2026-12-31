"""Static CI checks for live-update stage markers and startup boundaries.

Check the marker targets, the order of scheduler stages, and the weight-loading
paths that straddle graph capture. Ordinary helpers within a stage need no
separate registration here.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterator, Mapping, Optional, Sequence

from sglang.srt.live_update.lifecycle import STAGE_LEVEL, STAGE_MARKERS, Level, Stage

_SGLANG_ROOT = Path(__file__).resolve().parents[2]

_WORKER_STAGES = {
    "init_tp_model_worker": Stage.LOAD_OTHER,
    "init_memory_pools": Stage.POOLS,
    "init_all_attention_backends": Stage.BACKENDS,
    "init_all_cuda_graphs": Stage.GRAPHS,
}
INIT_MODEL_WORKER_CALLS = tuple(_WORKER_STAGES)

# Direct worker calls in init_model_worker would be skipped when live update
# replays only the corresponding scheduler stage.
_REPLAY_ENTRY_POINTS = {
    "init_attention_backends": "init_all_attention_backends",
    "init_cuda_graphs": "init_all_cuda_graphs",
}

_OVERLAP_START = "start_startup_weight_load"
_OVERLAP_FINALIZE = "finalize_startup_weight_load"
_OVERLAP_BOUNDARIES = (
    ("tp_worker", _OVERLAP_START),
    ("self", "init_all_cuda_graphs"),
    ("tp_worker", _OVERLAP_FINALIZE),
)

# Independent of the import-time registry so deleting a marker fails CI.
# Loader overrides are checked by inheritance below.
_REQUIRED_STAGES = {
    "_dispatch_event_loop_once": Stage.SERVE,
    "Scheduler.init_model_worker": Stage.POST_CAPTURE,
    "Scheduler.__init__": Stage.SCHED_INIT,
    "Scheduler.run_event_loop": Stage.SCHED_INIT,
    "ModelRunner.forward": Stage.FWD,
    **{f"Scheduler.{name}": stage for name, stage in _WORKER_STAGES.items()},
    "_initialize_model": Stage.CONSTRUCT,
    "init_cp_strategy": Stage.CONSTRUCT,
    "_ensure_flashinfer_megamoe_layer": Stage.CONSTRUCT,
    "StandardDispatcher._build_local_expert_mapping": Stage.CONSTRUCT,
    "get_jit_cache": Stage.WORKER_STATE,
    "MultimemAllGatherer.prebuild": Stage.WORKER_STATE,
    "MultimemAllGatherer._build": Stage.WORKER_STATE,
    "BaseRunner._warmup": Stage.WORKER_STATE,
    "BaseRunner._dummy_run": Stage.GRAPHS,
    "ModelRunner.init_decode_cuda_graph": Stage.GRAPHS,
    "ModelRunner.init_prefill_cuda_graph": Stage.GRAPHS,
    "DecodeCudaGraphRunner.capture": Stage.GRAPHS,
    "PrefillCudaGraphRunner.capture": Stage.GRAPHS,
    "RowBucketGraphRunner._capture": Stage.GRAPHS,
    "build_attention_backends": Stage.BACKENDS,
    "WeightCacheDaemon.load": Stage.WEIGHTS,
    "TopKConfig.correction_bias_for_dtype": Stage.WEIGHTS,
    "WeightUpdater.update_weights_from_disk": Stage.WEIGHTS,
    "WeightUpdater.begin_weight_update": Stage.WEIGHTS,
    "WeightUpdater.end_weight_update": Stage.WEIGHTS,
    "WeightUpdater.load_weights_from_distributed": Stage.WEIGHTS,
    "WeightUpdater.update_weights_from_tensor": Stage.WEIGHTS,
    "WeightUpdater.update_weights_from_ipc": Stage.WEIGHTS,
    "SchedulerWeightUpdaterManager._refresh_draft_weight_copies": Stage.WEIGHTS,
    "SchedulerWeightUpdaterManager.plugin_weight_update": Stage.WEIGHTS,
    "load_model_with_memory_saver": Stage.WEIGHTS,
    f"ModelRunner.{_OVERLAP_START}": Stage.WEIGHTS,
    f"ModelRunner.{_OVERLAP_FINALIZE}": Stage.WEIGHTS,
}
_LOADER_METHODS = ("load_model", "load_weights_and_postprocess")


def _collect_qualnames(tree: ast.Module) -> dict[str, ast.AST]:
    found: dict[str, ast.AST] = {}

    def visit(body: Sequence[ast.stmt], prefix: str) -> None:
        for stmt in body:
            if isinstance(stmt, ast.ClassDef):
                cls_name = f"{prefix}.{stmt.name}" if prefix else stmt.name
                found[cls_name] = stmt
                visit(stmt.body, cls_name)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_name = f"{prefix}.{stmt.name}" if prefix else stmt.name
                found[fn_name] = stmt

    visit(tree.body, "")
    return found


def _iter_immediate_calls(
    stmts: Sequence[ast.AST], include_generators: bool = False
) -> Iterator[ast.Call]:
    stack: list[ast.AST] = list(reversed(stmts))
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Call):
            yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            def_time: list[ast.AST] = list(node.decorator_list)
            def_time.extend(node.args.defaults)
            def_time.extend(d for d in node.args.kw_defaults if d is not None)
            stack.extend(reversed(def_time))
            continue
        if isinstance(node, ast.Lambda):
            lam_defs: list[ast.AST] = list(node.args.defaults)
            lam_defs.extend(d for d in node.args.kw_defaults if d is not None)
            stack.extend(reversed(lam_defs))
            continue
        if isinstance(node, ast.AnnAssign):
            if node.value is not None:
                stack.append(node.value)
            stack.append(node.target)
            continue
        if isinstance(node, ast.GeneratorExp) and not include_generators:
            if node.generators:
                stack.append(node.generators[0].iter)
            continue
        for child in reversed(list(ast.iter_child_nodes(node))):
            stack.append(child)


def _call_receiver_and_name(func: ast.expr) -> tuple[str, str]:
    if isinstance(func, ast.Name):
        return ("", func.id)
    if isinstance(func, ast.Attribute):
        val = func.value
        if isinstance(val, ast.Name):
            return (val.id, func.attr)
        if (
            isinstance(val, ast.Attribute)
            and isinstance(val.value, ast.Name)
            and val.value.id == "self"
        ):
            return (val.attr, func.attr)
        return ("<expr>", func.attr)
    return ("<indirect>", f"line {func.lineno}:{ast.unparse(func)}")


def _matches_sync_qualname(defs: Mapping[str, ast.AST], pattern: str) -> bool:
    if pattern.startswith("*."):
        suffix = pattern[1:]
        matched = [
            v
            for k, v in defs.items()
            if k.endswith(suffix)
            and "." in k[: -len(suffix) + 1]
            and isinstance(v, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        return bool(matched) and all(isinstance(v, ast.FunctionDef) for v in matched)
    return isinstance(defs.get(pattern), ast.FunctionDef)


def _check_init_model_worker(
    fn_node: ast.FunctionDef, require_overlap: bool = False
) -> list[str]:
    errors: list[str] = []
    top_stages: list[str] = []
    all_stages: list[str] = []
    for stmt in fn_node.body:
        after_capture = "init_all_cuda_graphs" in top_stages
        for call in _iter_immediate_calls((stmt,), include_generators=True):
            receiver, name = _call_receiver_and_name(call.func)
            if receiver == "self" and name in _WORKER_STAGES:
                all_stages.append(name)
                if isinstance(stmt, ast.Expr) and stmt.value is call:
                    top_stages.append(name)
            elif (
                receiver in ("tp_worker", "spec_worker")
                and name in _REPLAY_ENTRY_POINTS
            ):
                errors.append(
                    f"Scheduler.init_model_worker calls {receiver}.{name}() directly; "
                    f"it must run inside Scheduler.{_REPLAY_ENTRY_POINTS[name]}()"
                )
            elif after_capture and receiver == "<indirect>":
                # Opaque dispatch (e.g. self.hooks[i]()) has no identifiable target.
                errors.append(
                    f"Indirect post-capture call in Scheduler.init_model_worker: {name}"
                )

    for expected in INIT_MODEL_WORKER_CALLS:
        total_count = all_stages.count(expected)
        if expected not in top_stages:
            errors.append(
                f"Scheduler.init_model_worker no longer calls self.{expected}() as a standalone top-level statement"
            )
        elif total_count > 1:
            errors.append(
                f"Scheduler.init_model_worker calls self.{expected}() {total_count} times; expected once"
            )

    saw = tuple(top_stages)
    if len(saw) == len(INIT_MODEL_WORKER_CALLS) and saw != INIT_MODEL_WORKER_CALLS:
        errors.append(
            "Scheduler.init_model_worker stage order changed: "
            f"expected {INIT_MODEL_WORKER_CALLS}, saw {saw}"
        )

    # Both overlap hooks are conditional. Ignore unrelated calls and don't
    # count a deferred generator body as invoking a required hook.
    boundaries = tuple(
        pair
        for call in _iter_immediate_calls(fn_node.body)
        if (pair := _call_receiver_and_name(call.func)) in _OVERLAP_BOUNDARIES
    )
    if (require_overlap or len(boundaries) > 1) and boundaries != _OVERLAP_BOUNDARIES:
        errors.append(
            "Scheduler.init_model_worker startup weight overlap must bracket "
            f"graph capture: expected {_OVERLAP_BOUNDARIES}, saw {boundaries}"
        )
    return errors


def _source_paths(root: Path) -> Iterator[str]:
    # Only the source check scans files. The recorder uses the live registry.
    for fp in root.rglob("*.py"):
        source = fp.read_bytes()
        if any(
            key in source
            for key in (
                b"mark_stage",
                b"Loader",
                b"def load_model(",
                b"def load_weights_and_postprocess(",
            )
        ):
            yield fp.relative_to(root).as_posix()


def _loader_classes(modules):
    # Follow indirect subclasses across files, including ShardedStateLoader.
    children = {}
    for defs in modules.values():
        for name, cls in defs.items():
            if isinstance(cls, ast.ClassDef):
                for base in cls.bases:
                    parent = ast.unparse(base).rsplit(".", 1)[-1]
                    children.setdefault(parent, set()).add(name)
    loaders = {"BaseModelLoader"}
    pending = list(loaders)
    while pending:
        for child in children.get(pending.pop(), ()):
            if child not in loaders:
                loaders.add(child)
                pending.append(child)
    return loaders


def _check_declarations(path, defs, registered, loaders, missing, errors):
    for name, fn in defs.items():
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        stage = _REQUIRED_STAGES.get(name)
        if stage is not None:
            missing.discard(name)
        owner, _, method = name.rpartition(".")
        if method in _LOADER_METHODS and owner in loaders:
            stage = Stage.WEIGHTS
            missing.discard(method)
        stage = stage or registered.get((path, name))
        if stage is not None:
            expected = f"mark_stage(Stage.{stage.name})"
            if not fn.decorator_list or ast.unparse(fn.decorator_list[-1]) != expected:
                errors.append(
                    f"{path}::{name} must declare @{expected} closest to the definition"
                )
        if isinstance(fn, ast.AsyncFunctionDef) and (
            stage
            or any(ast.unparse(d).startswith("mark_stage(") for d in fn.decorator_list)
        ):
            errors.append(f"{path}::{name} must be synchronous")


def check_stage_markers(
    sglang_root: Optional[Path] = None,
    markers: Optional[Mapping[tuple[str, str], Stage]] = None,
    extra_markers: Sequence[tuple[str, str]] = (),
) -> tuple[str, ...]:
    """Check startup and decorator boundaries. Explicit markers select a subset."""
    root = sglang_root if sglang_root is not None else _SGLANG_ROOT
    errors: list[str] = []
    full = markers is None
    registered = dict(markers) if markers is not None else STAGE_MARKERS.copy()
    files = {path for path, _ in (*registered, *extra_markers)}
    missing = set(_REQUIRED_STAGES) | set(_LOADER_METHODS)
    if full:
        files.update(_source_paths(root))
        if STAGE_LEVEL.get(Stage.WEIGHTS) != Level.WARM_RESTART:
            errors.append("Stage.WEIGHTS must require Level.WARM_RESTART")

    modules = {}
    for path in sorted(files):
        fp = root / path
        if not fp.is_file():
            errors.append(f"Marker file missing: {path}")
            continue
        modules[path] = _collect_qualnames(ast.parse(fp.read_bytes(), filename=path))

    loaders = _loader_classes(modules) if full else set()
    for path, defs in modules.items():
        if full:
            _check_declarations(path, defs, registered, loaders, missing, errors)
        for src_path, pattern in (*registered, *extra_markers):
            if src_path != path:
                continue
            if not _matches_sync_qualname(defs, pattern):
                errors.append(
                    f"Synchronous marker callable not found: {path}::{pattern}"
                )
            expected = _REQUIRED_STAGES.get(pattern)
            if (
                expected is not None
                and registered.get((path, pattern), expected) != expected
            ):
                errors.append(f"{path}::{pattern} must be marked {expected}")

        worker = defs.get("Scheduler.init_model_worker")
        if isinstance(worker, ast.FunctionDef):
            errors.extend(_check_init_model_worker(worker, require_overlap=full))
        load = defs.get("load_model_with_memory_saver")
        if isinstance(load, ast.FunctionDef) and not any(
            _call_receiver_and_name(c.func) == ("loader", "load_model")
            for c in _iter_immediate_calls(load.body)
        ):
            errors.append(
                "load_model_with_memory_saver no longer calls loader.load_model(...)"
            )

    if full:
        errors.extend(f"Missing stage entry: {name}" for name in sorted(missing))
    return tuple(errors)
