"""Diff two versions of a Python file by definition, not by line.

Names are qualified names: the ``co_qualname`` of a function's code object,
which is also the key the stage record files it under. Comments, blank lines
and line numbers do not count.
"""

from __future__ import annotations

from typing import Optional

import msgspec


class FileDiff(msgspec.Struct, frozen=True, kw_only=True):
    """What an edit of one file changes, and what it refuses."""

    # The outermost functions whose body changed; a code swap applies these.
    changed: tuple[str, ...] = ()
    # "<where>: <reason>" for each change a code swap cannot express.
    refused: tuple[str, ...] = ()
    # The functions a refusal covers. They are not swapped, but their stage
    # records still say how heavy the restart is.
    refused_functions: tuple[str, ...] = ()


def diff_source(old_src: Optional[str], new_src: Optional[str]) -> FileDiff:
    """Compare two versions of one file; None stands for an absent file.

    A changed signature, decorator, class body or module-level statement is
    refused, and so is an added or removed definition.
    """
    raise NotImplementedError
