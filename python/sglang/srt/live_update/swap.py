"""Replace code objects and literal defaults of changed functions in place.

Modules, classes and function objects keep their identity; ``__code__`` (and,
for compatible trailing optional literal parameters, ``__defaults__`` /
``__kwdefaults__``) are updated atomically. A bound method saved in a dispatch
table, a closure made earlier and a caller in another file run the new body on
their next call. A frame that is already running keeps its old code.
"""

from __future__ import annotations

import types
from typing import Any, Optional, Sequence

import msgspec


class Refused(Exception):
    """The edit cannot be expressed as a code swap."""


class FunctionUndo(msgspec.Struct, frozen=True, kw_only=True):
    func: types.FunctionType
    code: types.CodeType
    defaults: Optional[tuple[object, ...]] = None
    kwdefaults: Optional[dict[str, object]] = None
    cache_wrappers: tuple[Any, ...] = ()


class SwapReport(msgspec.Struct, frozen=True, kw_only=True):
    functions: tuple[str, ...]  # qualified names whose code or defaults changed
    undo: tuple[FunctionUndo, ...] = ()
    # Module attributes installed by added helpers or imports: rollback restores/deletes them.
    added_attrs: tuple[tuple[types.ModuleType, str], ...] = ()
    replaced_attrs: tuple[tuple[types.ModuleType, str, object], ...] = ()


def apply(*, module: types.ModuleType, old_src: str, new_src: str) -> SwapReport:
    """Swap the functions of ``module`` whose body or literal defaults differ.

    Updates ``__code__``, ``__defaults__``, and ``__kwdefaults__`` together and
    records all three in ``FunctionUndo`` so ``rollback`` restores them cleanly.
    ``old_src`` must be the source the module was loaded from. Raises Refused
    for a change the differ refuses, for code objects or closure freevars that
    do not pair one to one, and when a frame that never returns is running a
    changed function.
    """
    raise NotImplementedError


def verify(
    *,
    module: types.ModuleType,
    expected_src: str,
    targets: Optional[Sequence[str]] = None,
) -> None:
    """Raise if live callables in ``module`` (or ``targets`` when given) do not match ``expected_src``."""
    raise NotImplementedError


def rollback(report: SwapReport) -> None:
    """Put back the code objects and module attributes that ``report`` changed."""
    raise NotImplementedError
