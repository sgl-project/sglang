"""Static CI check that STAGE_MARKERS and post-capture steps match the source tree (Part 1.5).

Fails when a marker file or synchronous function is renamed or removed, when
the standalone top-level stage calls inside ``Scheduler.init_model_worker`` are
reordered or duplicated, or when any new direct or indirect call is added after
``self.init_all_cuda_graphs()`` without being classified.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterator, Mapping, Optional, Sequence

from sglang.srt.live_update.recorder import (
    FORWARD_MARKER,
    LOAD_MODEL_UTILS,
    SCHED,
    STAGE_MARKERS,
    WORKER_MARKER,
    Stage,
)

_SGLANG_ROOT = Path(__file__).resolve().parents[2]

INIT_MODEL_WORKER_CALLS: tuple[str, ...] = (
    "init_tp_model_worker",
    "init_memory_pools",
    "init_all_attention_backends",
    "init_all_cuda_graphs",
)

# Attributed (receiver, func) calls permitted after self.init_all_cuda_graphs()
# inside Scheduler.init_model_worker. Any new call fails CI until classified.
POST_CAPTURE_CALLS: frozenset[tuple[str, str]] = frozenset(
    {
        ("", "MinFreeSlotsDelayer"),
        ("", "get_available_gpu_memory"),
        ("", "get_context"),
        ("", "get_device"),
        ("", "get_dp_tp_group"),
        ("", "get_exec"),
        ("", "get_model"),
        ("", "get_parallel"),
        ("", "get_schedule"),
        ("", "max"),
        ("", "prewarm_graph_pool_borrow"),
        ("", "refresh_deep_gemm_layout_memory_budget"),
        ("", "resolve_min_free_slots"),
        ("", "set_random_seed"),
        ("device_module", "stream"),
        ("draft_worker", "_draft_model_runners"),
        ("draft_worker", "prewarm_sampling"),
        ("get_context()", "override"),
        ("kv_cache_builder", "agree_on_stage_request_capacity"),
        ("kv_cache_builder", "prepare_hicache_staging"),
        ("logger", "info"),
        ("model_runner", "post_capture_elastic_ep_recover"),
        ("model_runner", "post_capture_resize_kv_pool"),
        ("model_runner", "prewarm_sampling"),
        ("self", "init_streams"),
        ("spec_algorithm", "is_dflash_family"),
        ("spec_algorithm", "is_none"),
        ("time", "perf_counter"),
        ("torch", "get_device_module"),
        ("tp_worker", "finalize_startup_weight_load"),
        ("tp_worker", "get_pad_input_ids_func"),
        ("tp_worker", "get_worker_info"),
    }
)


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
    stmts: Sequence[ast.AST], *, include_generators: bool = False
) -> Iterator[ast.Call]:
    """Yield calls in ``stmts``, excluding annotations and deferred function bodies."""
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
        if isinstance(val, ast.Call) and isinstance(val.func, ast.Name):
            return (f"{val.func.id}()", func.attr)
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


def _check_init_model_worker(fn_node: ast.FunctionDef) -> list[str]:
    """Require standalone top-level stage calls in order, with no nested duplicates."""
    errors: list[str] = []
    top_self_calls: list[tuple[int, str]] = []
    for idx, stmt in enumerate(fn_node.body):
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and isinstance(stmt.value.func.value, ast.Name)
            and stmt.value.func.value.id == "self"
        ):
            top_self_calls.append((idx, stmt.value.func.attr))

    all_self_calls = [
        call.func.attr
        for call in _iter_immediate_calls(fn_node.body, include_generators=True)
        if isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "self"
    ]

    top_names = [name for _, name in top_self_calls]
    positions: list[int] = []
    for expected in INIT_MODEL_WORKER_CALLS:
        top_count = top_names.count(expected)
        total_count = all_self_calls.count(expected)
        if top_count == 0:
            errors.append(
                f"Scheduler.init_model_worker no longer calls self.{expected}() as a standalone top-level statement"
            )
        elif total_count > 1:
            errors.append(
                f"Scheduler.init_model_worker calls self.{expected}() {total_count} times; expected once"
            )
        else:
            positions.append(top_names.index(expected))

    if len(positions) == len(INIT_MODEL_WORKER_CALLS) and positions != sorted(
        positions
    ):
        saw = tuple(top_names[p] for p in sorted(positions))
        errors.append(
            "Scheduler.init_model_worker stage order changed: "
            f"expected {INIT_MODEL_WORKER_CALLS}, saw {saw}"
        )

    capture_indices = [
        idx for idx, name in top_self_calls if name == "init_all_cuda_graphs"
    ]
    if capture_indices:
        unattributed: set[str] = set()
        for call in _iter_immediate_calls(
            fn_node.body[capture_indices[-1] + 1 :], include_generators=True
        ):
            pair = _call_receiver_and_name(call.func)
            if pair not in POST_CAPTURE_CALLS:
                recv, attr = pair
                unattributed.add(f"{recv}.{attr}" if recv else attr)
        if unattributed:
            errors.append(
                "Unattributed post-capture call(s) in Scheduler.init_model_worker: "
                + ", ".join(sorted(unattributed))
            )
    return errors


def check_stage_markers(
    sglang_root: Optional[Path] = None,
    *,
    markers: Mapping[tuple[str, str], Stage] = STAGE_MARKERS,
    extra_markers: Sequence[tuple[str, str]] = (WORKER_MARKER, FORWARD_MARKER),
) -> tuple[str, ...]:
    """Return all stale-marker or post-capture drift errors (empty when valid)."""
    root = sglang_root if sglang_root is not None else _SGLANG_ROOT
    errors: list[str] = []
    parsed: dict[Path, dict[str, ast.AST]] = {}

    all_specs = list(markers.keys()) + list(extra_markers)
    for rel_path, pattern in all_specs:
        fp = root / rel_path
        if not fp.is_file():
            errors.append(f"Marker file missing: {rel_path} ({pattern})")
            continue
        if fp not in parsed:
            tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
            parsed[fp] = _collect_qualnames(tree)
        if not _matches_sync_qualname(parsed[fp], pattern):
            errors.append(
                f"Synchronous marker callable not found: {rel_path}::{pattern}"
            )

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
            errors.extend(_check_init_model_worker(init_mw))

    errors.extend(_check_loader_subclasses(root, markers))
    return tuple(errors)


def _check_loader_subclasses(
    root: Path, markers: Mapping[tuple[str, str], Stage]
) -> list[str]:
    """Verify every synchronous ``BaseModelLoader`` subclass ``load_model`` opens ``Stage.WEIGHTS``."""
    errors: list[str] = []
    loader_classes: set[str] = {"BaseModelLoader"}
    candidates: list[tuple[str, str, list[str], bool]] = []
    for py_fp in sorted(root.rglob("*.py")):
        rel = py_fp.relative_to(root).as_posix()
        if rel.startswith(("test/", "tests/", "srt/live_update/")):
            continue
        try:
            raw = py_fp.read_text(encoding="utf-8")
            tree = ast.parse(raw)
        except Exception:
            continue
        imp_alias: dict[str, set[str]] = {}
        for sub in ast.walk(tree):
            if isinstance(sub, ast.ImportFrom):
                for al in sub.names:
                    if al.asname:
                        imp_alias.setdefault(al.asname, set()).add(al.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases: list[str] = []
                for b in node.bases:
                    raw_b = (
                        b.id
                        if isinstance(b, ast.Name)
                        else b.attr
                        if isinstance(b, ast.Attribute)
                        else ""
                    )
                    if raw_b:
                        bases.append(raw_b)
                        bases.extend(sorted(imp_alias.get(raw_b, ())))
                has_sync_lm = any(
                    isinstance(m, ast.FunctionDef) and m.name == "load_model"
                    for m in node.body
                )
                candidates.append((rel, node.name, bases, has_sync_lm))

    changed = True
    while changed:
        changed = False
        for _, cname, bases, _ in candidates:
            if cname not in loader_classes and any(b in loader_classes for b in bases):
                loader_classes.add(cname)
                changed = True

    for rel, cname, _, has_sync_lm in candidates:
        if cname == "BaseModelLoader" or cname not in loader_classes or not has_sync_lm:
            continue
        explicit_key = (rel, f"{cname}.load_model")
        wild_key = (rel, "*.load_model")
        if explicit_key in markers:
            if markers[explicit_key] != Stage.WEIGHTS:
                errors.append(
                    f"BaseModelLoader subclass {rel}::{cname}.load_model mapped to {markers[explicit_key]} != Stage.WEIGHTS"
                )
        elif wild_key in markers:
            if markers[wild_key] != Stage.WEIGHTS:
                errors.append(
                    f"BaseModelLoader wildcard {rel}::*.load_model mapped to {markers[wild_key]} != Stage.WEIGHTS"
                )
        elif not rel.startswith(("srt/model_loader/", "srt/weight_cache/")):
            errors.append(
                f"BaseModelLoader subclass {rel}::{cname}.load_model is not covered by Stage.WEIGHTS"
            )
    return errors
