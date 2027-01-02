"""Swap existing function bodies on a quiescent rank without executing a module."""

from __future__ import annotations

import inspect
from types import CodeType, FunctionType, ModuleType

import msgspec

from . import differ, kernels

_CO_KIND_MASK = (
    inspect.CO_GENERATOR
    | inspect.CO_COROUTINE
    | inspect.CO_ITERABLE_COROUTINE
    | inspect.CO_ASYNC_GENERATOR
)


class Refused(RuntimeError):
    """The source edit does not match a supported live binding."""


class _Edit(msgspec.Struct, frozen=True):
    name: str
    binding: object
    fn: FunctionType
    before: CodeType
    after: CodeType
    old_jit: dict | None
    new_jit: dict | None

    def inverse(self) -> _Edit:
        # Launches can populate the hash and globals after installation.
        current = kernels.jit_state(self.binding) if self.new_jit is not None else None
        return _Edit(
            self.name,
            self.binding,
            self.fn,
            self.after,
            self.before,
            current,
            self.old_jit,
        )


class SwapReport(msgspec.Struct, frozen=True):
    module: ModuleType
    edits: tuple[_Edit, ...]

    @property
    def functions(self) -> tuple[str, ...]:
        return tuple(edit.name for edit in self.edits)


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
    filename = vars(module).get("__file__") or module.__name__
    stack = [compile(source, filename, "exec", dont_inherit=True)]
    while stack:
        code = stack.pop()
        key = code.co_qualname
        found[key] = None if key in found else code
        stack.extend(v for v in code.co_consts if isinstance(v, CodeType))
    return found


def _lookup_live(module: ModuleType, name: str, *, jit: bool):
    obj = module
    for part in name.split("."):
        if not isinstance(obj, (ModuleType, type)) or part not in vars(obj):
            raise Refused(f"Missing live definition: {name}")
        obj = vars(obj)[part]
    binding = obj
    if jit:
        try:
            obj = kernels.jit_function(binding)
        except ValueError as exc:
            raise Refused(f"{name}: {exc}") from exc
    else:
        if isinstance(obj, (classmethod, staticmethod)):
            obj = obj.__func__
        elif isinstance(obj, property):
            obj = obj.fget
        # Follow functools.wraps without invoking arbitrary descriptor hooks.
        seen = set()
        while isinstance(obj, FunctionType) and "__wrapped__" in vars(obj):
            if id(obj) in seen:
                raise Refused(f"Wrapper cycle: {name}")
            seen.add(id(obj))
            obj = vars(obj)["__wrapped__"]
    if (
        not isinstance(obj, FunctionType)
        or obj.__globals__ is not vars(module)
        or obj.__code__.co_qualname != name
    ):
        raise Refused(f"Unexpected callable identity: {name}")
    return binding, obj


def _prepare(module: ModuleType, old: str, new: str) -> SwapReport:
    diff = differ.diff_source(old, new)
    if diff.issues:
        raise Refused(", ".join(diff.refused))
    if diff.added or diff.removed or diff.defaults or diff.constants or diff.imports:
        raise Refused("Only existing function bodies can change")
    families = dict(diff.kernel_functions)
    if any(family != "triton.jit" for family in families.values()):
        raise Refused("Unsupported kernel family")
    before, after = _codes(module, old), _codes(module, new)
    edits = []
    for name in diff.symbols:
        binding, fn = _lookup_live(module, name, jit=name in families)
        prior, code = before.get(name), after.get(name)
        if (
            not prior
            or not code
            or _code_fingerprint(fn.__code__) != _code_fingerprint(prior)
        ):
            raise Refused(f"{name}: live code fingerprint differs from baseline")
        if prior.co_freevars != code.co_freevars or code.co_freevars not in (
            (),
            ("__class__",),
        ):
            raise Refused(f"{name}: unsupported closure change")
        if (prior.co_flags ^ code.co_flags) & _CO_KIND_MASK:
            raise Refused(f"{name}: coroutine/generator kind changed")
        old_jit = new_jit = None
        if name in families:
            try:
                kernels.check_jit_callers(binding)
                old_jit = kernels.jit_state(binding)
                new_jit = kernels.replacement_state(old_jit, name, old, new)
            except (TypeError, ValueError, SyntaxError) as exc:
                raise Refused(str(exc)) from exc
        edits.append(_Edit(name, binding, fn, fn.__code__, code, old_jit, new_jit))
    return SwapReport(module, tuple(edits))


def verify_installed(module: ModuleType, report: SwapReport) -> None:
    if module is not report.module:
        raise Refused("Live module changed")
    for edit in report.edits:
        state = edit.new_jit
        binding, fn = _lookup_live(module, edit.name, jit=state is not None)
        if (
            binding is not edit.binding
            or fn is not edit.fn
            or fn.__code__ is not edit.after
        ):
            raise Refused(f"Binding drift: {edit.name}")
        if state is not None and any(
            vars(binding).get(key) is not state[key]
            for key in ("_src", "device_caches")
        ):
            raise Refused(f"Triton binding drift: {edit.name}")


def verify_entries(entries, resolve=None) -> None:
    for path, report in entries:
        verify_installed(report.module if resolve is None else resolve(path), report)


def _publish(entries, resolve=None):
    applied = []
    try:
        for _, report in entries:
            for edit in report.edits:
                edit.fn.__code__ = edit.after
                applied.append(edit)
                if edit.new_jit is not None:
                    vars(edit.binding).update(edit.new_jit)
        verify_entries(entries, resolve)
    except BaseException:
        for edit in reversed(applied):
            edit.fn.__code__ = edit.before
            if edit.old_jit is not None:
                vars(edit.binding).update(edit.old_jit)
        raise
    return entries


def apply_files(paths, old, files, resolve):
    """Validate the whole rank batch before publishing. Return local undo entries."""
    entries = []
    for path in sorted(set(paths)):
        if not isinstance(old.get(path), str) or not isinstance(files.get(path), str):
            raise Refused(f"Expected existing source and replacement: {path}")
        module = resolve(path)
        if not isinstance(module, ModuleType):
            raise Refused(f"Missing live module: {path}")
        entries.append((path, _prepare(module, old[path], files[path])))
    return _publish(entries, resolve)


def revert(entries):
    """Restore a verified batch and return the inverse in case undo is aborted."""
    verify_entries(entries)
    inverse = [
        (
            path,
            SwapReport(
                report.module, tuple(e.inverse() for e in reversed(report.edits))
            ),
        )
        for path, report in reversed(entries)
    ]
    return _publish(inverse)
