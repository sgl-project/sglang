"""Validate against live bytecode, then atomically publish code objects and new bindings."""

from __future__ import annotations

import ast
import inspect
import sys
from importlib.util import module_from_spec, spec_from_file_location
from types import CellType, CodeType, FunctionType, ModuleType

import msgspec
from sglang_live_update import differ, package_root, recorder
from sglang_live_update.source_tree import _module

_CO_KIND_MASK = (
    inspect.CO_GENERATOR
    | inspect.CO_COROUTINE
    | inspect.CO_ITERABLE_COROUTINE
    | inspect.CO_ASYNC_GENERATOR
)


class Refused(RuntimeError):
    """Cannot safely express this edit in a loaded module."""


class SwapReport(msgspec.Struct, frozen=True, kw_only=True):
    functions: tuple[str, ...]
    live: tuple = ()
    writes: tuple = ()
    clears: tuple = ()
    probes: tuple = ()


_MISSING = object()


def _assign(owner, attr, value):
    if owner is sys.modules:
        if value is _MISSING:
            del sys.modules[attr]
        else:
            sys.modules[attr] = value
    elif value is _MISSING:
        delattr(owner, attr)
    else:
        setattr(owner, attr, value)


def _code_fingerprint(code: CodeType) -> CodeType:
    constants = tuple(
        _code_fingerprint(v) if isinstance(v, CodeType) else v for v in code.co_consts
    )
    if constants and type(constants[0]) is str and not code.co_name.startswith("<"):
        constants = (None, *constants[1:])
    return code.replace(
        co_consts=constants, co_filename="", co_firstlineno=1, co_linetable=b""
    )


def _codes(module: ModuleType, source: str) -> dict[str, CodeType | None]:
    found: dict[str, CodeType | None] = {}
    stack = [compile(source, module.__file__, "exec", dont_inherit=True)]
    while stack:
        code = stack.pop()
        key = code.co_qualname
        found[key] = None if key in found else code
        stack.extend(v for v in code.co_consts if isinstance(v, CodeType))
    return found


def _cache_clear_for(obj):
    # Check concrete types/instance dicts directly so lazy proxies never fire __getattr__.
    if type(obj).__name__ == "_lru_cache_wrapper":
        return obj.cache_clear
    if isinstance(obj, FunctionType) and callable(
        fn := vars(obj).get("_sglang_cache_clear")
    ):
        return fn
    return None


def _module_schedule_cache_clears(module: ModuleType) -> tuple[object, ...]:
    """Find @cache_once schedule caches defined directly inside ``module`` (never JIT factories)."""
    clears = []
    for val in vars(module).values():
        if not isinstance(val, FunctionType) or val.__module__ != module.__name__:
            continue
        clear_fn = vars(val).get("_sglang_cache_clear")
        if callable(clear_fn):
            # Do not clear JIT module loader factories (load_jit wrappers).
            inner = inspect.unwrap(val)
            names = getattr(getattr(inner, "__code__", None), "co_names", ())
            if "load_jit" not in names and "make_cpp_args" not in names:
                clears.append(clear_fn)
    return tuple(clears)


def _lookup_live(module: ModuleType, name: str) -> tuple[FunctionType, object | None]:
    obj: object = module
    for part in name.split("."):
        obj = vars(obj).get(part)
        if obj is None:
            raise Refused(f"Missing live definition {name}")
    raw = obj
    if isinstance(obj, (classmethod, staticmethod)):
        obj = obj.__func__
    if isinstance(obj, property):
        obj = obj.fget
    clear_fn = _cache_clear_for(obj)
    fn = inspect.unwrap(obj)
    if (
        not isinstance(fn, FunctionType)
        or fn.__globals__ is not vars(module)
        or fn.__code__.co_qualname != name
    ):
        raise Refused(
            f"Unexpected callable identity for {name} (raw={type(raw).__name__})"
        )
    return fn, clear_fn


def _live(module: ModuleType, name: str) -> FunctionType:
    return _lookup_live(module, name)[0]


def loaded_binding(item: differ.ImportChange):
    """Resolve an import binding from already-loaded modules without importing."""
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


def _validate(fn: FunctionType, old: CodeType | None, new: CodeType | None) -> None:
    if not old or not new or _code_fingerprint(fn.__code__) != _code_fingerprint(old):
        raise Refused(f"{fn.__qualname__}: live code fingerprint differs from baseline")
    if old.co_freevars != new.co_freevars:
        raise Refused(f"{fn.__qualname__}: closure freevars changed")
    if old.co_freevars not in ((), ("__class__",)):
        raise Refused(f"{fn.__qualname__}: stateful closure")
    if (old.co_flags & _CO_KIND_MASK) != (new.co_flags & _CO_KIND_MASK):
        raise Refused(f"{fn.__qualname__}: coroutine/generator kind changed")


def _owner(module, name):
    *parents, attr = name.split(".")
    for parent in parents:
        module = vars(module)[parent]
    return module, attr


def apply(module: ModuleType, old_src: str, new_src: str, *, bindings=()) -> SwapReport:
    diff = differ.diff_source(old_src, new_src)
    if diff.issues:
        raise Refused(diff.refused)
    before, after = _codes(module, old_src), _codes(module, new_src)
    writes, live = [], []
    clears = list(_module_schedule_cache_clears(module))

    def install(name, value, *, replace=False):
        owner, attr = _owner(module, name)
        previous = vars(owner).get(attr, _MISSING)
        if replace == (previous is _MISSING):
            raise Refused(f"Unexpected binding for {name}")
        writes.append((owner, attr, previous, value))

    for item in diff.imports:
        if item.local and item.module.startswith("sglang."):
            continue
        value = loaded_binding(item)
        if not item.local:
            install(item.bound_name, value)
    for name, (exists, previous, value) in diff.constants.items():
        if exists and repr(vars(module).get(name, _MISSING)) != repr(previous):
            raise Refused(f"Constant changed since startup: {name}")
        install(name, value, replace=exists)
    for name in diff.added:
        owner, attr = _owner(module, name)
        code = after[name]
        pos, kw, wrapper = diff.defaults[name]
        if code is None or code.co_freevars not in ((), ("__class__",)):
            raise Refused(f"Unsupported helper closure {name}")
        closure = (CellType(owner),) if code.co_freevars else None
        fn = FunctionType(code, vars(module), attr, pos, closure)
        fn.__kwdefaults__ = kw
        wrap = {
            "staticmethod": staticmethod,
            "classmethod": classmethod,
            None: lambda f: f,
        }
        install(name, wrap[wrapper](fn))
    for name in diff.removed:
        fn, _ = _lookup_live(module, name)
        _validate(fn, before[name], before[name])
        install(name, _MISSING, replace=True)
    for name in diff.changed:
        fn, clear = _lookup_live(module, name)
        _validate(fn, before.get(name), after.get(name))
        live.append((name, fn))
        writes.append((fn, "__code__", fn.__code__, after[name]))
        if name in diff.defaults:
            pos, kw, _ = diff.defaults[name]
            writes.append((fn, "__defaults__", fn.__defaults__, pos))
            writes.append((fn, "__kwdefaults__", fn.__kwdefaults__, kw))
        if clear:
            clears.append(clear)
    writes.extend(bindings)
    report = SwapReport(
        functions=diff.symbols,
        live=tuple(live),
        writes=tuple(writes),
        clears=tuple(clears),
    )
    applied = []
    try:
        for write in writes:
            owner, attr, _, value = write
            _assign(owner, attr, value)
            applied.append(write)
        for clear in clears:
            clear()
        verify_installed(module, report)
        probes = recorder.watch_edits(
            (after.get(name) or before[name], after.get(name))
            for name in (*diff.changed, *diff.added, *diff.removed)
        )
        if probes:
            report = msgspec.structs.replace(report, probes=probes)
    except BaseException:
        _restore(applied, clears)
        raise
    return report


def verify(
    module: ModuleType, expected_src: str, targets=None, *, _compiled=None
) -> None:
    codes = _compiled if _compiled is not None else _codes(module, expected_src)
    if targets is None:
        targets = (q for q, _ in differ._functions(ast.parse(expected_src)))
    for name in targets:
        code = codes.get(name)
        if code is None or _code_fingerprint(
            _live(module, name).__code__
        ) != _code_fingerprint(code):
            raise Refused(f"Verification failed for {name}")


def _check(writes):
    for owner, attr, _, value in writes:
        if isinstance(owner, FunctionType):
            current = getattr(owner, attr)
        else:
            bindings = owner if owner is sys.modules else vars(owner)
            current = bindings.get(attr, _MISSING)
        if current is not value:
            raise Refused(f"Binding drift: {attr}")


def verify_installed(module: ModuleType, report: SwapReport) -> None:
    for name, fn in report.live:
        if _live(module, name) is not fn:
            raise Refused(f"Binding drift: {name}")
    _check(report.writes)


def _restore(writes, clears, probes=()):
    for owner, attr, old, _ in reversed(writes):
        _assign(owner, attr, old)
    for clear in clears:
        clear()
    return recorder.watch_edits(probes, restore=True)


def rollback(report: SwapReport) -> None:
    _check(report.writes)
    _restore(report.writes, report.clears, report.probes)


def _install_helper(path, source):
    name = _module(path)
    package, _, attr = name.rpartition(".")
    parent = sys.modules.get(package)
    if parent is None or name in sys.modules or attr in vars(parent):
        raise Refused(f"Unavailable or conflicting package binding: {name}")
    module = module_from_spec(spec_from_file_location(name, package_root() / path))
    bindings = ((sys.modules, name, _MISSING, module), (parent, attr, _MISSING, module))
    return apply(module, "", source, bindings=bindings)


def apply_files(paths, old, new, resolve):
    """Install a batch on one process. Leave no partial batch on failure."""
    paths = set(paths)
    if paths.difference(old) or paths.difference(new):
        raise Refused("Incomplete source batch")
    reports = []
    try:
        for path in sorted(paths, key=lambda p: (old[p] is not None, p)):
            if old[path] is None:
                reports.append((path, _install_helper(path, new[path])))
                continue
            module = resolve(path)
            if module is None:
                raise Refused(f"Missing live module: {path}")
            reports.append((path, apply(module, old[path], new[path])))
    except Exception:
        revert(reports)
        raise
    return reports


def revert(reports):
    """Reverse a batch and return its inverse in case another process aborts."""
    for _, report in reports:
        _check(report.writes)
    inverse = []
    for path, report in reversed(reports):
        probes = _restore(report.writes, report.clears, report.probes)
        writes = tuple(
            (owner, attr, new, old) for owner, attr, old, new in reversed(report.writes)
        )
        inverse.append(
            (path, msgspec.structs.replace(report, writes=writes, probes=probes))
        )
    return inverse
