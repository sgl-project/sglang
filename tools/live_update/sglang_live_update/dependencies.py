"""Discover lifecycle stages on call paths missed during warmup."""

import ast
from collections import defaultdict
from fnmatch import fnmatchcase
from functools import cache, lru_cache
from importlib.util import resolve_name

from sglang_live_update.differ import _functions
from sglang_live_update.source_tree import SourceTree, _module, import_bindings

from sglang.srt.live_update.lifecycle import RESOURCE_OWNERS, STAGE_MARKERS, Stage


def _module_name(path):
    return "sglang" if path == "__init__.py" else _module(path)


def _module_imports(root):
    # Include imports guarded by platform checks or optional dependency probes.
    for node in ast.iter_child_nodes(root):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        elif not isinstance(
            node, (ast.expr, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            yield from _module_imports(node)


def _imports(nodes, package):
    for node in nodes:
        for bound, module, name in import_bindings(node):
            if name:
                yield bound, f"{resolve_name(module, package)}.{name}"
            elif module.startswith(bound + "."):
                yield bound, bound
            else:
                yield bound, module


def _target(expr, bindings):
    attrs = []
    while isinstance(expr, ast.Attribute):
        attrs.append(expr.attr)
        expr = expr.value
    if isinstance(expr, ast.Name) and expr.id in bindings:
        return ".".join([bindings[expr.id], *reversed(attrs)])


@lru_cache(maxsize=2048)
def _summary(path: str, source: bytes):
    module = _module_name(path)
    package = ("sglang/" + path).rpartition("/")[0].replace("/", ".")
    root = ast.parse(source, filename=path)
    imports = dict(_imports(_module_imports(root), package))
    bindings = imports.copy()
    for node in root.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bindings[node.name] = f"{module}.{node.name}"

    calls = {}
    for name, fn in _functions(root):
        scope = bindings.copy()
        for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
            scope.pop(arg.arg, None)
        if owner := name.rpartition(".")[0]:
            scope["self"] = scope["cls"] = f"{module}.{owner}"
        nodes = [node for stmt in fn.body for node in ast.walk(stmt)]
        scope.update(_imports(nodes, package))
        calls[name] = {
            target
            for node in nodes
            if isinstance(node, ast.Call) and (target := _target(node.func, scope))
        }
    return imports, calls


def _resolve(target, modules, summary):
    # A package can re-export a function or class through several imports.
    seen = set()
    while True:
        module = target.rpartition(".")[0]
        while module and module not in modules:
            module = module.rpartition(".")[0]
        if not module:
            return None
        path = modules[module]
        name = target[len(module) + 1 :]
        imports, calls = summary(path)
        if name in calls:
            return f"{path}::{name}"
        if name + ".__init__" in calls:
            return f"{path}::{name}.__init__"
        head, dot, tail = name.partition(".")
        if head not in imports or (path, head) in seen:
            return None
        seen.add((path, head))
        target = imports[head] + dot + tail


def infer_stages(
    tree: SourceTree,
    paths: set[str],
    observed: dict[str, dict[Stage, tuple]],
    *,
    rank: bool,
) -> dict[str, set[Stage]]:
    """Follow known calls in one role's active source, before any staged edits."""
    baseline = tree._origin or tree
    modules = {_module_name(p): p for p in paths}

    @cache
    def summary(path):
        return _summary(path, baseline.read_bytes(path) or b"")

    markers = {}
    if rank:
        for (path, pattern), stage in STAGE_MARKERS.items():
            if path in paths:
                for name in summary(path)[1]:
                    if fnmatchcase(name, pattern):
                        markers[f"{path}::{name}"] = stage

    pending = list(markers.items())
    for key, stages in observed.items():
        path, _, name = key.partition("::")
        if path in paths and "<" not in name:
            pending.extend((key, stage) for stage in stages)

    # The recorder keeps these outer resource owners across nested markers.
    reached = defaultdict(set)
    while pending:
        key, stage = pending.pop()
        if stage in reached[key]:
            continue
        reached[key].add(stage)
        path, _, name = key.partition("::")
        for target in summary(path)[1].get(name, ()):
            callee = _resolve(target, modules, summary)
            if callee and (callee not in markers or stage in RESOURCE_OWNERS):
                pending.append((callee, stage))
    return dict(reached)
