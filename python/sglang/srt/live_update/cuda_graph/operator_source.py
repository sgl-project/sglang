"""Resolve edits to trusted Python boundaries; never execute a module initializer."""

from __future__ import annotations

import ast
import copy
import hashlib
import linecache
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType

from sglang.srt.live_update.cuda_graph.spec import GraphUpdateRefused


def _definitions(tree):
    result = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if node.name in result:
                raise GraphUpdateRefused("duplicate function")
            result[node.name] = node
    return result


def _reads(node):
    return {
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }


def changed_operators(path, old, new, registered):
    """Return all enclosing operators, including every caller of a shared helper.

    Only direct, same-file, module-level Python functions are eligible. Do
    not claim a dependency that escapes an enrolled call tree.
    """
    trees = [ast.parse(text) for text in (old, new)]
    before, after = map(_definitions, trees)
    if before.keys() != after.keys():
        raise GraphUpdateRefused("changed operator definitions")
    changed = {k for k in before if ast.dump(before[k]) != ast.dump(after[k])}
    projected = copy.deepcopy(trees[1])
    defs = _definitions(projected)
    for key in changed:
        defs[key].body = before[key].body
    if not changed or ast.dump(trees[0]) != ast.dump(projected):
        raise GraphUpdateRefused("uncovered module or signature edit")
    boundaries = {k for k in before if f"{path}::{k}" in registered}
    reads = {k: _reads(before[k]) | _reads(after[k]) for k in before}
    affected = set(changed)
    while True:
        callers = {k for k, deps in reads.items() if deps & affected}
        if callers <= affected:
            break
        affected.update(callers)
    helpers = affected - boundaries
    if any(not k.startswith("_") for k in helpers):
        raise GraphUpdateRefused("public unobserved operator consumer")
    # Reject any load outside a direct call, including aliases and uses
    # in decorators, defaults and unregistered terminal consumers.
    for tree in trees:
        direct = {
            id(n.func)
            for fn in _definitions(tree).values()
            for stmt in fn.body
            for n in ast.walk(stmt)
            if isinstance(n, ast.Call)
        }
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and n.id in helpers and id(n) not in direct:
                raise GraphUpdateRefused("indirect operator dependency")
    covered = set(affected & boundaries)
    while True:
        deps = {d for k in covered for d in reads[k] if d in affected}
        if deps <= covered:
            break
        covered.update(deps)
    if covered != affected:
        raise GraphUpdateRefused("unobserved operator consumer")
    return tuple(f"{path}::{k}" for k in sorted(affected & boundaries))


@dataclass(frozen=True)
class DispatchEdit:
    host: str
    output: int
    kernels: tuple[str, ...]
    added: tuple[str, ...]
    removed: tuple[str, ...]


def _require(ok):
    if not ok:
        raise GraphUpdateRefused("outside the local dispatch contract")


def _jit(fn):
    """Only @jit, optionally with bounded warp-only autotuning. No hooks."""
    decorators = fn.decorator_list
    _require(len(decorators) in (1, 2) and ast.unparse(decorators[-1]) == "triton.jit")
    if len(decorators) == 1:
        return
    tune = decorators[0]
    _require(
        isinstance(tune, ast.Call)
        and ast.unparse(tune.func) == "triton.autotune"
        and not tune.args
    )
    opts = {kw.arg: kw.value for kw in tune.keywords}
    _require(len(tune.keywords) == 2 and set(opts) == {"configs", "key"})
    _require(isinstance(opts["key"], ast.List) and opts["key"].elts)
    names = {a.arg for a in fn.args.args}
    _require(
        all(isinstance(n, ast.Constant) and n.value in names for n in opts["key"].elts)
    )
    configs = opts["configs"]
    _require(isinstance(configs, ast.List) and 1 <= len(configs.elts) <= 8)
    for config in configs.elts:
        _require(
            isinstance(config, ast.Call)
            and ast.unparse(config.func) == "triton.Config"
            and len(config.args) == 1
            and isinstance(config.args[0], ast.Dict)
            and not config.args[0].keys
            and len(config.keywords) == 1
            and config.keywords[0].arg == "num_warps"
            and isinstance(config.keywords[0].value, ast.Constant)
            and config.keywords[0].value.value in (1, 2, 4, 8, 16, 32)
        )


def _kernel_shape(fn):
    """Permit a private specialization of an existing audited kernel, not new math."""
    _jit(fn)
    normalized = copy.deepcopy(fn)
    normalized.name = "_kernel"
    normalized.decorator_list = []
    for arg in normalized.args.args:
        if arg.annotation and ast.unparse(arg.annotation) == "int":
            arg.annotation = ast.Attribute(
                value=ast.Name(id="tl", ctx=ast.Load()),
                attr="constexpr",
                ctx=ast.Load(),
            )
    for call in ast.walk(normalized):
        if isinstance(call, ast.Call) and ast.unparse(call.func) in (
            "tl.range",
            "tl.static_range",
        ):
            _require(
                all(
                    kw.arg == "num_stages" and isinstance(kw.value, ast.Name)
                    for kw in call.keywords
                )
            )
            call.func = ast.Name(id="range", ctx=ast.Load())
            call.keywords = []
    return ast.dump(normalized)


def _choice(expr, names, *, kernels=False):
    if isinstance(expr, ast.IfExp):
        test = expr.test
        _require(
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], (ast.Eq, ast.Lt, ast.LtE, ast.Gt, ast.GtE))
            and isinstance(test.left, ast.Name)
            and test.left.id in names
            and isinstance(test.comparators[0], ast.Constant)
            and type(test.comparators[0].value) is int
        )
        choices = [expr.body, expr.orelse]
    else:
        choices = [expr]
    if kernels:
        _require(all(isinstance(n, ast.Name) for n in choices))
        return {n.id for n in choices}
    _require(
        all(
            isinstance(n, ast.Constant)
            and type(n.value) is int
            and 0 < n.value <= 65536
            and not n.value & (n.value - 1)
            for n in choices
        )
    )


def _host_shape(fn):
    """Normalize only tile/warp literals and the selected JIT symbol."""
    _require(not fn.decorator_list)
    fn = copy.deepcopy(fn)
    calls = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript)
    ]
    _require(len(calls) == 1 and isinstance(calls[0].func.value, ast.Name))
    call = calls[0]
    symbol = call.func.value.id
    shapes = set()
    kernels = {symbol}
    body = []
    for stmt in fn.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            if (
                isinstance(target, ast.Tuple)
                and isinstance(stmt.value, ast.Attribute)
                and stmt.value.attr == "shape"
            ):
                shapes.update(x.id for x in target.elts if isinstance(x, ast.Name))
            if isinstance(target, ast.Name):
                if target.id == symbol:
                    _require(isinstance(stmt.value, ast.IfExp))
                    kernels = _choice(stmt.value, shapes, kernels=True)
                    continue
                if target.id.startswith("BLOCK_") or target.id == "num_warps":
                    _choice(stmt.value, shapes)
                    if target.id == "num_warps":
                        continue
                    stmt.value = ast.Constant(1)
        body.append(stmt)
    fn.body = body
    call.func.value.id = "_chosen"
    for kw in call.keywords:
        if kw.arg == "num_warps":
            _require(isinstance(kw.value, ast.Name) and kw.value.id == "num_warps")
    call.keywords = [kw for kw in call.keywords if kw.arg != "num_warps"]
    return ast.dump(fn), kernels


def dispatch_edit(old, new, host, output):
    """Validate both directions, including removal of a private variant on undo."""
    trees = [ast.parse(text) for text in (old, new)]
    before, after = map(_definitions, trees)
    _require(host in before and host in after)
    left, old_names = _host_shape(before[host])
    right, new_names = _host_shape(after[host])
    _require(left == right and old_names <= before.keys() and new_names <= after.keys())
    names = old_names | new_names
    _require(all(k.startswith("_") for k in names))
    _require(before.keys() & names == old_names and after.keys() & names == new_names)
    _require(
        all(
            not _reads(defs[host]).intersection(names - symbols)
            for defs, symbols in ((before, old_names), (after, new_names))
        )
    )
    _require(
        len(
            {
                _kernel_shape(defs[k])
                for defs in (before, after)
                for k in names
                if k in defs
            }
        )
        == 1
    )
    for tree in trees:
        tree.body = [
            n
            for n in tree.body
            if not (isinstance(n, ast.FunctionDef) and n.name in names | {host})
        ]
        _require(not _reads(tree).intersection(names))
    _require(ast.dump(trees[0]) == ast.dump(trees[1]))
    _require(
        any(
            k not in before
            or k not in after
            or ast.dump(before[k]) != ast.dump(after[k])
            for k in names | {host}
        )
    )
    return DispatchEdit(
        host,
        output,
        tuple(sorted(names)),
        tuple(sorted(after.keys() - before.keys())),
        tuple(sorted(before.keys() - after.keys())),
    )


@contextmanager
def staged_definitions(module, source, tree, *, name, path, kernels, inherit=False):
    """Execute an already filtered AST. Restore inspection state even on JIT failure."""
    if name in sys.modules:
        raise GraphUpdateRefused("private JIT module already running")
    candidate = ModuleType(name)
    candidate.__dict__.update(vars(module))
    candidate.__name__ = name
    candidate.__file__ = path
    lines = source.decode().splitlines(True)
    previous = linecache.cache.get(path)
    registry = getattr(
        sys.modules.get("triton.runtime.jit"), "_triton_jit_function_registry", None
    )
    keys = tuple(f"{name}:{symbol}" for symbol in kernels)
    if registry is not None and any(key in registry for key in keys):
        raise GraphUpdateRefused("private JIT name already registered")
    sys.modules[name] = candidate
    linecache.cache[path] = (len(source), None, lines, path)
    try:
        exec(compile(tree, path, "exec", dont_inherit=not inherit), vars(candidate))
        yield candidate
    finally:
        sys.modules.pop(name, None)
        if previous is None:
            linecache.cache.pop(path, None)
        else:
            linecache.cache[path] = previous
        if registry is not None:
            for key in keys:
                registry.pop(key, None)


@contextmanager
def staged_dispatch(module, source, edit):
    """Load only the verified launcher and its JIT definitions in private globals."""
    if isinstance(source, str):
        source = source.encode()
    name = "_sglang_dispatch_" + hashlib.sha256(source).hexdigest()
    tree = ast.parse(source)
    # Preserve compiler directives, not arbitrary imports or initializers.
    tree.body = [
        fn
        for fn in tree.body
        if (isinstance(fn, ast.ImportFrom) and fn.module == "__future__")
        or (isinstance(fn, ast.FunctionDef) and fn.name in (*edit.kernels, edit.host))
    ]
    with staged_definitions(
        module, source, tree, name=name, path=f"{name}.py", kernels=edit.kernels
    ) as candidate:
        yield getattr(candidate, edit.host)
