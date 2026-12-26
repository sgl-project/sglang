"""Validate against live bytecode, then publish only code objects and new bindings."""

from __future__ import annotations

import ast
import inspect
import sys
from types import CodeType, FunctionType, ModuleType

import msgspec

from sglang.srt.live_update import differ


class Refused(RuntimeError):
    """Cannot safely express this edit in a loaded module."""


class FunctionUndo(msgspec.Struct, frozen=True, kw_only=True):
    func: FunctionType
    code: CodeType
    defaults: tuple | None = None
    kwdefaults: dict | None = None
    installed: CodeType | None = None


class SwapReport(msgspec.Struct, frozen=True, kw_only=True):
    functions: tuple[str, ...]
    undo: tuple[FunctionUndo, ...] = ()
    added_attrs: tuple[tuple[ModuleType, str, object], ...] = ()
    replaced_attrs: tuple[tuple[ModuleType, str, object], ...] = ()


def _code_fingerprint(code):
    # Code equality includes line tables. A comment-only update leaves these stale.
    constants = tuple(
        _code_fingerprint(v) if isinstance(v, CodeType) else v for v in code.co_consts
    )
    if constants and type(constants[0]) is str and not code.co_name.startswith("<"):
        constants = (None, *constants[1:])
    return code.replace(
        co_consts=constants, co_filename="", co_firstlineno=1, co_linetable=b""
    )


def _codes(module, source):
    found = {}
    stack = [compile(source, module.__file__, "exec", dont_inherit=True)]
    while stack:
        code = stack.pop()
        key = code.co_qualname
        found[key] = None if key in found else code
        stack.extend(v for v in code.co_consts if isinstance(v, CodeType))
    return found


def _live(module, name):
    obj = module
    for part in name.split("."):
        obj = vars(obj).get(part)
        if obj is None:
            raise Refused(f"Missing live definition {name}")
    if isinstance(obj, (classmethod, staticmethod)):
        obj = obj.__func__
    if isinstance(obj, property):
        obj = obj.fget
    fn = inspect.unwrap(obj)
    if (
        not isinstance(fn, FunctionType)
        or fn.__globals__ is not vars(module)
        or fn.__code__.co_qualname != name
    ):
        raise Refused(f"Unexpected callable identity for {name}")
    return fn


def loaded_binding(item):
    """Resolve with the interpreter's dotted import semantics without importing."""
    modules = item.module.split(".")
    current = None
    for i, part in enumerate(modules, 1):
        target = sys.modules.get(".".join(modules[:i]))
        if not isinstance(target, ModuleType) or getattr(
            vars(target).get("__spec__"), "_initializing", False
        ):
            raise Refused(f"Module {item.module} is not fully loaded")
        if current is not None and vars(current).get(part) is not target:
            raise Refused(f"Stale package binding {item.module}")
        current = target
    if item.imported_name:
        if item.imported_name not in vars(current):
            raise Refused(f"Missing {item.module}.{item.imported_name}")
        return vars(current)[item.imported_name]
    return current if item.aliased else sys.modules[modules[0]]


def _validate(fn, old, new):
    if not old or not new or _code_fingerprint(fn.__code__) != _code_fingerprint(old):
        raise Refused(f"{fn.__qualname__}: live code fingerprint differs from baseline")
    if old.co_freevars != new.co_freevars or old.co_cellvars != new.co_cellvars:
        raise Refused("Closure layout changed")
    if old.co_freevars not in ((), ("__class__",)):
        raise Refused("Stateful closure")
    defaults = fn.__defaults__ or ()
    for value in (*defaults, *(fn.__kwdefaults__ or {}).values()):
        if isinstance(value, (list, dict, set, bytearray)):
            raise Refused("Mutable default")


def apply(
    module: ModuleType, old_src: str, new_src: str, *, verified_path=None
) -> SwapReport:
    diff = differ.diff_source(old_src, new_src)
    if verified_path and diff.refused:
        diff = differ.graph_output_diff(verified_path, old_src, new_src, diff)
    if diff.refused:
        raise Refused(diff.refused)
    before, after = _codes(module, old_src), _codes(module, new_src)
    additions, undo = {}, []
    for item in diff.imports:
        value = loaded_binding(item)
        if not item.local:
            additions[item.bound_name] = value
    for helper in diff.added:
        name = helper.qualname
        additions[name] = FunctionType(after[name], vars(module), name)
    if additions.keys() & vars(module).keys():
        raise Refused("New binding would overwrite live state")
    for name in diff.changed:
        fn = _live(module, name)
        _validate(fn, before.get(name), after.get(name))
        undo.append(
            FunctionUndo(
                func=fn,
                code=fn.__code__,
                defaults=fn.__defaults__,
                kwdefaults=fn.__kwdefaults__,
                installed=after[name],
            )
        )
    report = SwapReport(
        functions=diff.changed,
        undo=tuple(undo),
        added_attrs=tuple((module, k, v) for k, v in additions.items()),
    )
    try:
        vars(module).update(additions)
        for change in undo:
            change.func.__code__ = change.installed
        _verify_codes(module, after, (*diff.changed, *(a.qualname for a in diff.added)))
        for item in diff.imports:
            if not item.local and vars(module)[item.bound_name] is not loaded_binding(
                item
            ):
                raise Refused(f"Binding drift: {item.bound_name}")
    except BaseException:
        rollback(report)
        raise
    return report


def verify(module: ModuleType, expected_src: str, targets=None) -> None:
    codes = _codes(module, expected_src)
    if targets is None:
        targets = (
            q
            for q, fn in differ._functions(ast.parse(expected_src))
            if set(differ._decorators(fn)) <= differ._TRANSPARENT
        )
    _verify_codes(module, codes, targets)


def _verify_codes(module, codes, targets):
    # Re-resolve the installed callables, using the same compiled candidate for every target.
    for name in targets:
        code = codes.get(name)
        if code is None or _code_fingerprint(
            _live(module, name).__code__
        ) != _code_fingerprint(code):
            raise Refused(f"Verification failed for {name}")


def verify_installed(module, report):
    """Check the current lookup, not just the function held by the journal."""
    for name, change in zip(report.functions, report.undo, strict=True):
        if (
            _live(module, name) is not change.func
            or change.func.__code__ is not change.installed
        ):
            raise Refused(f"Binding drift: {name}")
    for owner, name, value in report.added_attrs:
        if (
            owner is not module
            or name not in vars(owner)
            or vars(owner)[name] is not value
        ):
            raise Refused(f"Binding drift: {name}")


def rollback(report: SwapReport) -> None:
    for change in report.undo:
        if (
            change.func.__code__ is not change.installed
            and change.func.__code__ is not change.code
        ):
            raise Refused("Cannot undo over a newer live binding")
    for change in reversed(report.undo):
        change.func.__code__ = change.code
        change.func.__defaults__ = change.defaults
        change.func.__kwdefaults__ = change.kwdefaults
    for module, name, previous in reversed(report.replaced_attrs):
        vars(module)[name] = previous
    for module, name, _ in reversed(report.added_attrs):
        vars(module).pop(name, None)
