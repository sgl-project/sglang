"""Diff two versions of a Python file by definition, not by line.

Names are qualified names: the ``co_qualname`` of a function's code object,
which is also the key the stage record files it under. Comments, blank lines
and line numbers do not count.
"""

from __future__ import annotations

from typing import Optional

import msgspec


class AddedFunction(msgspec.Struct, frozen=True, kw_only=True):
    """A new module-private helper whose stage obligation derives from its callers."""

    qualname: str
    callers: tuple[str, ...] = ()
    has_unknown_callers: bool = False


class ImportChange(msgspec.Struct, frozen=True, kw_only=True):
    """An added or updated absolute import binding in a Python module."""

    module: str
    bound_name: str
    # Attribute imported from ``module`` (``from module import imported_name as bound_name``),
    # or None for a plain ``import module as bound_name``.
    imported_name: Optional[str] = None
    # Empty when referenced at module/class scope rather than only inside swapped functions.
    used_only_by: tuple[str, ...] = ()


class FileDiff(msgspec.Struct, frozen=True, kw_only=True):
    """What an edit of one file changes, and what it refuses."""

    # The outermost functions whose body or literal defaults changed; a code swap applies these.
    changed: tuple[str, ...] = ()
    # Newly added module-private helpers installed alongside changed functions.
    added: tuple[AddedFunction, ...] = ()
    # Added or updated import bindings.
    imports: tuple[ImportChange, ...] = ()
    # "(<qualname>, <family>)" for Python kernel definitions (e.g. "triton.jit", "cute.kernel")
    # delegated to a matching ``KernelAdapter.family`` rather than ``swap.apply``.
    kernel_functions: tuple[tuple[str, str], ...] = ()
    # "<where>: <reason>" for each change a code swap cannot express.
    refused: tuple[str, ...] = ()
    # The functions a refusal covers. They are not swapped, but their stage
    # records still say how heavy the restart is.
    refused_functions: tuple[str, ...] = ()


def diff_source(old_src: Optional[str], new_src: Optional[str]) -> FileDiff:
    """Compare two versions of one file; None stands for an absent file.

    Refuses incompatible signature changes, opaque decorators, generator/coroutine
    flag transitions, class-body or module-level structural edits, statement
    reordering, and removed definitions. Admits compatible body edits (including
    under verified transparent wrappers), trailing optional literal-default
    parameters, added module-private helpers (``added``), and scoped import
    bindings (``imports``).
    """
    raise NotImplementedError
