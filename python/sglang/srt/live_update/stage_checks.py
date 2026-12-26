"""Static CI checks for live-update stage markers and startup boundaries.

Check the marker targets, the order of scheduler stages, and the weight-loading
paths that straddle graph capture. Ordinary helpers within a stage need no
separate registration here.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from sglang.srt.live_update.bindings import bind
from sglang.srt.live_update.plan import STAGE_LEVEL, Level
from sglang.srt.live_update.recorder import (
    FORWARD_MARKER,
    LOAD_MODEL_UTILS,
    LOADER,
    RUNNER,
    SCHED,
    STAGE_MARKERS,
    WORKER_MARKER,
    Stage,
)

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

# Independent expectations for the boundaries checked below. Iterating just
# STAGE_MARKERS would miss a deleted marker or one assigned to the wrong stage.
_REQUIRED_MARKERS = {
    **STAGE_MARKERS,
    **{(SCHED, f"Scheduler.{name}"): stage for name, stage in _WORKER_STAGES.items()},
    (LOAD_MODEL_UTILS, "load_model_with_memory_saver"): Stage.WEIGHTS,
    (LOADER, "*.load_model"): Stage.WEIGHTS,
    (RUNNER, f"ModelRunner.{_OVERLAP_START}"): Stage.WEIGHTS,
    (RUNNER, f"ModelRunner.{_OVERLAP_FINALIZE}"): Stage.WEIGHTS,
}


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
        stack.extend(reversed(list(ast.iter_child_nodes(node))))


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
                receiver in ("tp_worker", "draft_worker")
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
            f"Scheduler.init_model_worker stage order changed: expected {INIT_MODEL_WORKER_CALLS}, saw {saw}"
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


def _decorator_errors(defs, rel_path, pattern, stage):
    expected = f"record_stage(Stage.{stage.name})"
    for name, fn in defs.items():
        if name == pattern or (pattern.startswith("*.") and name.endswith(pattern[1:])):
            decorators = [
                ast.unparse(d)
                for d in fn.decorator_list
                if isinstance(d, ast.Call) and ast.unparse(d.func) == "record_stage"
            ]
            if decorators != [expected]:
                yield f"{rel_path}::{name} requires @{expected}"


def check_stage_markers(
    sglang_root: Path | None = None,
    markers: Mapping[tuple[str, str], Stage] = STAGE_MARKERS,
    extra_markers: Sequence[tuple[str, str]] = (WORKER_MARKER, FORWARD_MARKER),
) -> tuple[str, ...]:
    """Return all marker and startup boundary errors (empty when valid)."""
    root = sglang_root if sglang_root is not None else _SGLANG_ROOT
    errors: list[str] = []
    parsed: dict[Path, dict[str, ast.AST]] = {}

    all_specs = dict.fromkeys((*markers, *extra_markers))
    # A caller can validate a subset of markers. A full worker check also
    # requires the boundaries themselves to be present.
    check_worker = WORKER_MARKER in all_specs
    for key, expected in _REQUIRED_MARKERS.items():
        if not check_worker and key not in markers:
            continue
        actual = markers.get(key)
        if actual != expected:
            errors.append(
                f"{key[0]}::{key[1]} must be marked {expected}, "
                f"got {actual if actual is not None else 'no marker'}"
            )
    if check_worker and STAGE_LEVEL.get(Stage.WEIGHTS) != Level.WEIGHT:
        errors.append("Stage.WEIGHTS must require Level.WEIGHT")

    for rel_path, pattern in all_specs:
        fp = root / rel_path
        if not fp.is_file():
            errors.append(f"Marker file missing: {rel_path} ({pattern})")
            continue
        if fp not in parsed:
            tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
            try:
                parsed[fp] = bind(tree, rel_path)
            except ImportError as exc:
                errors.append(str(exc))
                # Report call-order drift even if another marker was removed.
                parsed[fp] = _collect_qualnames(tree)
        if not _matches_sync_qualname(parsed[fp], pattern):
            errors.append(
                f"Synchronous marker callable not found: {rel_path}::{pattern}"
            )
        if stage := markers.get((rel_path, pattern)):
            errors.extend(_decorator_errors(parsed[fp], rel_path, pattern, stage))

    errors.extend(_check_calls(root, parsed, check_worker))
    return tuple(errors)


def _check_calls(root, parsed, check_worker):
    errors = []
    lmu_fp = root / LOAD_MODEL_UTILS
    if lmu_fp in parsed:
        lm_fn = parsed[lmu_fp].get("load_model_with_memory_saver")
        if isinstance(lm_fn, ast.FunctionDef):
            calls = [
                _call_receiver_and_name(c.func)
                for c in _iter_immediate_calls(lm_fn.body)
            ]
            if ("loader", "load_model") not in calls:
                errors.append(
                    "load_model_with_memory_saver no longer calls loader.load_model(...)"
                )

    sched_fp = root / SCHED
    if sched_fp in parsed:
        init_mw = parsed[sched_fp].get("Scheduler.init_model_worker")
        if not isinstance(init_mw, ast.FunctionDef):
            errors.append(
                f"Synchronous Scheduler.init_model_worker not found in {SCHED}"
            )
        else:
            errors.extend(
                _check_init_model_worker(init_mw, require_overlap=check_worker)
            )

    return errors
