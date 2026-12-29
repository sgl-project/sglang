# SPDX-License-Identifier: Apache-2.0
"""Enforce the same reference and write restrictions in preflight and replay."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from torch import nn

from .format import (
    MODULE_FIELDS,
    SnapshotError,
    decode_path,
    path_str,
    rebuildable_namedtuple,
    step_into,
    vars_of,
)


def _protected_ids(modules: Dict[str, nn.Module]) -> Set[int]:
    """Object ids of every module's internal PyTorch bookkeeping dicts
    (_parameters, _buffers, _modules, and hook tables) so no operation can
    alias and mutate them indirectly."""
    ids: Set[int] = set()
    for mod in modules.values():
        fields = vars_of(mod)
        for key in MODULE_FIELDS:
            obj = fields.get(key)
            if obj is not None and isinstance(obj, (dict, list, set)):
                ids.add(id(obj))
    return ids


def _reference_targets(encoded: Any, kind: str) -> Iterable[Any]:
    """Visit reference payloads in encoded values, skipping keys and factories."""
    if type(encoded) is not list or not encoded:
        return
    tag = encoded[0]
    if tag == kind:
        yield encoded[1]
    elif tag == "ntuple":
        for item in encoded[3]:
            yield from _reference_targets(item, kind)
    elif tag in ("list", "tuple"):
        for item in encoded[1]:
            yield from _reference_targets(item, kind)
    elif tag in ("dict", "odict", "ddict"):
        for _, value in encoded[-1]:
            yield from _reference_targets(value, kind)


def _iter_ntuples(encoded: Any) -> Iterable[Tuple[str, str, list]]:
    """Yield every ``(module, qualname, items)`` from ``["ntuple", ...]`` in ``encoded``."""
    if type(encoded) is not list or not encoded:
        return
    tag = encoded[0]
    if tag == "ntuple":
        yield (encoded[1], encoded[2], encoded[3])
        for item in encoded[3]:
            yield from _iter_ntuples(item)
    elif tag in ("list", "tuple"):
        for item in encoded[1]:
            yield from _iter_ntuples(item)
    elif tag in ("dict", "odict", "ddict"):
        for _, value in encoded[-1]:
            yield from _iter_ntuples(value)


def _check_ntuples(encoded: Any, path: tuple) -> List[str]:
    """Validate every allowlisted ``["ntuple", mod, qual, items]`` in ``encoded``."""
    problems: List[str] = []
    for mod_name, qualname, items in _iter_ntuples(encoded):
        try:
            cls = rebuildable_namedtuple(mod_name, qualname)
        except KeyError as e:
            problems.append(f"{path_str(path)}: KeyError: {e}")
        else:
            if len(items) != len(cls._fields):
                problems.append(
                    f"{path_str(path)}: wrong field count for {mod_name}.{qualname}"
                )
    return problems


def _iter_refs(encoded: Any) -> Iterable[tuple]:
    for path in _reference_targets(encoded, "ref"):
        yield decode_path(path)


def _iter_modules(encoded: Any) -> Iterable[str]:
    return _reference_targets(encoded, "module")


def _valid_ref_path(
    modules: Dict[str, nn.Module],
    path: tuple,
    boundaries: Set[tuple],
    is_global: Optional[Callable[[Any], bool]] = None,
    protected: Optional[Set[int]] = None,
) -> None:
    """Refuse a ``["ref", path]`` source that traverses a module's internal
    bookkeeping (e.g. ``_forward_hooks``, ``_parameters``), a boundary, or a
    module-level global object — closing alias bypasses of ``_writable``."""
    steps = path[1:]
    if not steps or any(path[:n] in boundaries for n in range(2, len(path) + 1)):
        raise SnapshotError(
            "cannot install", [f"{path_str(path)}: forbidden reference source"]
        )
    holder = modules.get(path[0])
    if holder is None:
        return
    for n, (kind, key) in enumerate(steps):
        if kind == "a" and issubclass(type(holder), nn.Module):
            if key in MODULE_FIELDS or any(
                key in d for d in (holder._parameters, holder._buffers, holder._modules)
            ):
                raise SnapshotError(
                    "cannot install",
                    [f"{path_str(path)}: forbidden reference source"],
                )
        try:
            holder = step_into(holder, kind, key)
        except (KeyError, IndexError, TypeError, AttributeError):
            # Target may be created by an earlier op during real install; the
            # prefix checked so far is valid.
            return
        if (protected is not None and id(holder) in protected) or (
            is_global is not None and is_global(holder)
        ):
            raise SnapshotError(
                "cannot install",
                [f"{path_str(path)}: forbidden reference source"],
            )


def _writable(
    modules: Dict[str, nn.Module],
    path: tuple,
    boundaries: Set[tuple],
    is_global: Optional[Callable[[Any], bool]] = None,
    in_place: bool = False,
    protected: Optional[Set[int]] = None,
    dry_run: bool = False,
    kept_regs: Optional[Set[Tuple[str, str]]] = None,
    removed_mods: Optional[Set[str]] = None,
) -> None:
    """Refuse an operation that would write a module's own bookkeeping, a
    registration, a protected internal dict (even via alias), or into a
    module-level object: one the owner's walk stopped at (``boundaries``) or
    one this process's walk would stop at (``is_global``)."""
    steps = path[1:]
    last = len(path) + 1 if in_place else len(path)
    bad = (
        not steps
        or steps[-1][0] == "p"  # a registration: installed as one
        or any(kind == "p" for kind, _ in steps[1:])
        or any(path[:n] in boundaries for n in range(2, last))
    )
    holder = modules[path[0]]
    for n, (kind, key) in enumerate(steps):
        if bad:
            break
        if kind == "a" and issubclass(type(holder), nn.Module):
            in_reg = key in holder._parameters or key in holder._buffers
            in_mod = key in holder._modules
            if dry_run and n == 0:
                # A registration removed by m.registered or child removed by
                # m.removed_modules will be cleared before ops replay.
                if in_reg and kept_regs is not None and (path[0], key) not in kept_regs:
                    in_reg = False
                child_full = f"{path[0]}.{key}" if path[0] else key
                if in_mod and removed_mods is not None and child_full in removed_mods:
                    in_mod = False
            bad = key in MODULE_FIELDS or in_reg or in_mod
        if not bad and n + 1 < len(steps):
            try:
                holder = step_into(holder, kind, key)
            except (KeyError, IndexError, TypeError, AttributeError):
                if dry_run:
                    # Intermediate container created by an earlier op.
                    return
                raise
            bad = (is_global is not None and is_global(holder)) or (
                protected is not None and id(holder) in protected
            )
    if not bad and in_place and (is_global is not None or protected is not None):
        try:
            target = step_into(holder, *steps[-1])
            bad = (is_global is not None and is_global(target)) or (
                protected is not None and id(target) in protected
            )
        except (KeyError, IndexError, TypeError):
            pass  # the operation itself reports what is missing
    if bad:
        raise SnapshotError(
            "cannot install", [f"{path_str(path)}: not a place to write"]
        )
