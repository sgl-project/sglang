"""Compare Python definitions without importing or executing the candidate."""

from __future__ import annotations

import ast
import io
import tokenize
from collections import defaultdict
from functools import lru_cache

import msgspec

from .source_tree import import_bindings, strip_docstrings

_KERNELS = {"triton.jit", "cute.kernel", "cute.jit", "flydsl.kernel", "flydsl.jit"}
_BLOCKED_DECORATORS = {
    "torch.compile",
    "torch.jit.script",
    "numba.njit",
    "numba.jit",
}
_IMMUTABLE_LITERALS = (type(None), bool, int, float, str, bytes)


class ImportChange(msgspec.Struct, frozen=True, kw_only=True):
    """For 'from m import x as y', module=m, imported_name=x and bound_name=y."""

    module: str
    bound_name: str
    imported_name: str | None  # None for a plain import
    aliased: bool
    local: bool


class FileDiff(msgspec.Struct, frozen=True, kw_only=True):
    """Names are qualified within the file, as in a code object's co_qualname."""

    changed: tuple[str, ...] = ()
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    imports: tuple[ImportChange, ...] = ()
    constants: dict[str, object] = {}  # name -> (existed, old value, new value)
    defaults: dict[str, object] = {}  # qualname -> (positional, keyword, decorator)
    kernel_functions: tuple[tuple[str, str], ...] = ()  # (qualname, kernel family)
    issues: tuple[tuple[str, str], ...] = ()  # (diagnostic code, name or detail)

    @property
    def symbols(self) -> tuple[str, ...]:
        """Include kernel names. Inspect imports, constants and issues separately."""
        return (*self.changed, *self.added, *self.removed, *dict(self.kernel_functions))

    @property
    def refused(self) -> tuple[str, ...]:
        """Format issues for display. Use the structured codes for planning."""
        return tuple(f"{code}: {detail}" for code, detail in self.issues)


def parse_source(source: str | bytes) -> ast.Module:
    """Check UTF-8 Python syntax and omit docstrings from definition comparisons."""
    raw = source.encode() if isinstance(source, str) else source
    encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
    if encoding not in ("utf-8", "utf-8-sig"):
        raise ValueError(f"Unsupported source encoding {encoding}")
    tree = ast.parse(raw)
    # ast.parse alone accepts invalid scopes such as a top-level return.
    compile(tree, "<live_update>", "exec", dont_inherit=True)
    strip_docstrings(tree)
    return tree


def _functions(root: ast.AST, prefix: str = ""):
    for n in root.body:
        if isinstance(n, ast.ClassDef):
            yield from _functions(n, prefix + n.name + ".")
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield prefix + n.name, n


def _decorators(fn: ast.FunctionDef | ast.AsyncFunctionDef):
    for d in fn.decorator_list:
        name = ast.unparse(d.func if isinstance(d, ast.Call) else d)
        if name.startswith(("flyc.", "flydsl.compiler.")):
            name = "flydsl." + name.split(".")[-1]
        if ".triton." in name:
            name = "triton." + name.rsplit(".triton.", 1)[1]
        yield name


def _buffer_targets(fn):
    """Direct indexed stores and in-place calls on an owner's buffers only."""
    targets = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Subscript) and isinstance(
            node.ctx, (ast.Store, ast.Del)
        ):
            dest = node.value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if not node.func.attr.endswith("_") or node.func.attr.startswith("_"):
                continue
            dest = node.func.value
        else:
            continue
        root = dest
        while isinstance(root, (ast.Attribute, ast.Subscript)):
            root = root.value
        if isinstance(root, ast.Name) and root.id in ("self", "cls"):
            targets.add(ast.dump(dest))
    return targets


def _field(node):
    if isinstance(node, ast.Subscript):
        node = node.value
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in ("self", "cls")
    ):
        return node.attr


def _unchanged_calls(before, after):
    # Stop at the first changed statement. Even an identical call below it
    # can now receive different arguments through a local variable.
    for a, b in zip(before.body, after.body):
        if ast.dump(a) != ast.dump(b):
            break
        if isinstance(a, (ast.Assign, ast.AnnAssign, ast.Expr)) and isinstance(
            a.value, ast.Call
        ):
            yield a.value
            yield b.value


def _lazy_fields(functions, roots, unchanged):
    """Inspect direct same-class calls reachable from edited methods only."""
    pending, seen = list(roots), set()
    while pending:
        name = pending.pop()
        owner = name.rpartition(".")[0]
        if not owner or name in seen or name not in functions:
            continue
        seen.add(name)
        for n in ast.walk(functions[name]):
            if (
                isinstance(n, ast.Call)
                and n not in unchanged
                and (method := _field(n.func))
            ):
                pending.append(f"{owner}.{method}")
            if not isinstance(n, ast.If):
                continue
            match n.test:
                case ast.Compare(ops=[ast.NotIn()], comparators=[cache]):
                    body = n.body
                case ast.Compare(
                    left=cache, ops=[ast.Is()], comparators=[ast.Constant(value=None)]
                ):
                    body = n.body
                case ast.Compare(
                    left=cache,
                    ops=[ast.IsNot()],
                    comparators=[ast.Constant(value=None)],
                ) if isinstance(n.body[0], ast.Return):
                    body = [s for s in functions[name].body if s.lineno > n.lineno]
                case _:
                    continue
            field = _field(cache)
            if field and any(
                isinstance(t, (ast.Attribute, ast.Subscript))
                and isinstance(t.ctx, ast.Store)
                and _field(t) == field
                for stmt in body
                for t in ast.walk(stmt)
            ):
                yield f"{owner}.{field}"


def _header(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    return ast.dump(
        type(fn)(**{k: v if k != "body" else [] for k, v in ast.iter_fields(fn)})
    )


def _fn_kind(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[bool, bool]:
    is_async = isinstance(fn, ast.AsyncFunctionDef)
    has_yield = False
    stack = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            has_yield = True
            break
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return is_async, has_yield


def _is_immutable_literal(val) -> bool:
    if isinstance(val, _IMMUTABLE_LITERALS):
        return True
    if isinstance(val, tuple):
        return all(_is_immutable_literal(v) for v in val)
    return False


def _defaults(fn):
    args = fn.args
    pos = tuple(ast.literal_eval(n) for n in args.defaults)
    kw = {
        k.arg: ast.literal_eval(v)
        for k, v in zip(args.kwonlyargs, args.kw_defaults)
        if v is not None
    }
    if not _is_immutable_literal(pos + tuple(kw.values())):
        raise ValueError("mutable default")
    return pos or None, kw or None


def _compatible(old, new):
    """Existing required arguments stay fixed. The developer updates optional callers together."""
    a, b = old.args, new.args

    def names(args):
        return [n.arg for n in args]

    def required(args):
        return {k.arg for k, v in zip(args.kwonlyargs, args.kw_defaults) if v is None}

    def prefix(left, right):
        n = min(len(left), len(right))
        return names(left[:n]) == names(right[:n])

    return (
        not old.decorator_list
        and not new.decorator_list
        and names(a.posonlyargs) == names(b.posonlyargs)
        and prefix(a.args, b.args)
        and prefix(a.kwonlyargs, b.kwonlyargs)
        and not (a.vararg or b.vararg or a.kwarg or b.kwarg)
        and required(a) == required(b)
        and len(a.args) - len(a.defaults) == len(b.args) - len(b.defaults)
    )


def _imports(nodes, local=False):
    return {
        ImportChange(
            module=mod,
            bound_name=name,
            imported_name=attr,
            aliased=alias.asname is not None,
            local=local,
        )
        for n in nodes
        if isinstance(n, (ast.ImportFrom, ast.Import))
        for (name, mod, attr), alias in zip(import_bindings(n), n.names)
    }


def _index(tree):
    """Separate editable bindings from the module and class initialization code."""
    defs = defaultdict(list)
    for name, node in _functions(tree):
        defs[name].append(node)
    constants = {}
    imports = _imports(tree.body)
    for parent in [tree, *(n for n in tree.body if isinstance(n, ast.ClassDef))]:
        body = []
        for n in parent.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if parent is tree:
                if isinstance(n, ast.Import) or (
                    isinstance(n, ast.ImportFrom) and n.module != "__future__"
                ):
                    continue
                if (
                    isinstance(n, ast.Assign)
                    and len(n.targets) == 1
                    and isinstance(n.targets[0], ast.Name)
                ):
                    key = n.targets[0].id
                    if (
                        key.isupper()
                        and isinstance(n.value, ast.Constant)
                        and key not in constants
                    ):
                        constants[key] = n.value.value
                        continue
            body.append(n)
        parent.body = body
    return defs, imports, constants, ast.dump(tree)


def _compare_functions(old, new, imports):
    issues, changed, added, removed, kernels = [], [], [], [], []
    defaults = {}
    for name in sorted(old.keys() | new.keys()):
        left, right = old.get(name, ()), new.get(name, ())
        if len(left) == len(right) and all(
            ast.dump(x) == ast.dump(y) for x, y in zip(left, right)
        ):
            continue
        if len(left) > 1 or len(right) > 1:
            issues.append(("LU_LAYOUT_CHANGED", name))
            continue
        if not right:
            if (
                "." in name
                and name.split(".")[-1].startswith("_")
                and set(_decorators(left[0])) <= {"staticmethod", "classmethod"}
            ):
                removed.append(name)
            else:
                issues.append(("LU_LAYOUT_CHANGED", name))
            continue
        fn = right[0]
        prior = left[0] if left else None
        decorators = set(_decorators(fn))
        header_changed = prior is None or _header(prior) != _header(fn)
        if fam := decorators & _KERNELS:
            if not header_changed:
                kernels.append((name, min(fam)))
            else:
                issues.append(("LU_KERNEL_SIGNATURE_CHANGED", name))
            continue
        if decorators & _BLOCKED_DECORATORS:
            issues.append(("LU_OPAQUE_TARGET", name))
            continue
        if prior and (
            _fn_kind(fn) != _fn_kind(prior)
            or (header_changed and not _compatible(prior, fn))
        ):
            issues.append(("LU_SIGNATURE_CHANGED", name))
            continue
        if not prior and (
            len(fn.decorator_list) > 1
            or decorators - {"staticmethod", "classmethod"}
            or name.rsplit(".", 1)[-1].startswith("__")
        ):
            issues.append(("LU_NEW_HELPER", name))
            continue
        if header_changed:
            try:
                defaults[name] = (*_defaults(fn), next(iter(decorators), None))
            except (ValueError, TypeError):
                issues.append(("LU_SIGNATURE_CHANGED", name))
                continue
        if _buffer_targets(fn) - (_buffer_targets(prior) if prior else set()):
            issues.append(("LU_BUFFER_TARGET", name))
        local = _imports(ast.walk(fn), True)
        if prior:
            local -= _imports(ast.walk(prior), True)
        if local:
            globals_written = {
                name
                for n in ast.walk(fn)
                if isinstance(n, ast.Global)
                for name in n.names
            }
            if globals_written.intersection(i.bound_name for i in local):
                issues.append(("LU_IMPORT_NOT_READY", name))
            imports.update(local)
        (changed if prior else added).append(name)
    return issues, changed, added, removed, kernels, defaults


@lru_cache(maxsize=64)
def diff_source(old_src: str | None, new_src: str | None) -> FileDiff:
    """Compare Python bindings without executing either revision. None means absent."""
    if old_src == new_src:
        return FileDiff()
    if old_src is None or new_src is None:
        return FileDiff(issues=(("LU_FILE_ADDED_DELETED", ""),))
    try:
        before, after = parse_source(old_src), parse_source(new_src)
    except (SyntaxError, ValueError, LookupError) as exc:
        return FileDiff(issues=(("LU_INVALID_SOURCE", str(exc)),))
    old, prev, values, layout = _index(before)
    new, current, literals, other = _index(after)
    if layout != other or prev - current or values.keys() - literals.keys():
        return FileDiff(
            issues=(("LU_LAYOUT_CHANGED", "module or class initialization"),)
        )
    imports = current - prev

    constants = {
        k: (k in values, values.get(k), v)
        for k, v in literals.items()
        if k not in values or repr(v) != repr(values[k])
    }
    issues, changed, added, removed, kernels, defaults = _compare_functions(
        old, new, imports
    )
    if changed and not issues:
        unchanged = set()
        if (
            len(changed) == 1
            and "." in changed[0]
            and not (added or removed or imports or constants or defaults or kernels)
        ):
            name = changed[0]
            unchanged.update(_unchanged_calls(old[name][0], new[name][0]))
        for defs in old, new:
            functions = {k: seq[0] for k, seq in defs.items() if len(seq) == 1}
            issues.extend(
                ("LU_DERIVED_STATE", k)
                for k in _lazy_fields(functions, changed, unchanged)
            )
    for item in sorted(imports, key=repr):
        if (
            item.bound_name == "*"
            or item.module.startswith(".")
            or item.module == "__future__"
        ):
            issues.append(("LU_IMPORT_NOT_READY", item.bound_name))
    return FileDiff(
        changed=tuple(changed),
        added=tuple(added),
        removed=tuple(removed),
        imports=tuple(sorted(imports, key=repr)),
        constants=constants,
        defaults=defaults,
        kernel_functions=tuple(kernels),
        issues=tuple(dict.fromkeys(issues)),
    )
