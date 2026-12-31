"""A preview reads the active package and a private view of the proposed edit."""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .plan import FileChange


class SourceTree(Protocol):
    def active_digest(self) -> str:
        """Identify the running revision even when called on a staged view."""
        ...

    def read(self, path: str) -> str | None:
        """Decode a package-relative file as UTF-8. Return None for an absent path."""
        ...

    def read_bytes(self, path: str) -> bytes | None:
        """Read this view without decoding. Preserve empty files as b"" and deletions as None."""
        ...

    def stage_for_plan(
        self, files: Mapping[str, bytes | None], base_digest: str
    ) -> SourceTree:
        """Return a private view over base_digest, using None for deleted paths.

        Reject a missing or stale base before staging. Do not publish files.
        """
        ...

    def verify_changes(
        self,
        changes: Mapping[str, FileChange],
        pinned: bool = False,
    ) -> None:
        """Check a staged or pinned edit against its active source.

        Reject mismatched old contents or a staged patch that differs from
        the complete set of replacements and deletions.
        """
        ...

    def verify_staged(self) -> None:
        """Raise if the base or staged contents changed since staging."""
        ...

    def digest(self) -> str:
        """Identify this view, including staged changes."""
        ...

    def forward_digest(self) -> str:
        """Identify the source inputs that can invalidate archived graphs."""
        ...


_IGNORED = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "build",
    "dist",
}
_BYTECODE = (".pyc", ".pyo")


class InvalidSourcePathError(ValueError):
    """Not a canonical package file."""


def _ignored(name: str) -> bool:
    return (
        name in _IGNORED or name.startswith(".live_update_") or name.endswith(_BYTECODE)
    )


def validate_rel_path(path: str) -> str:
    if (
        not isinstance(path, str)
        or any(c in path for c in ("\0", "\\", ":"))
        or any(p in ("", ".", "..") or _ignored(p) for p in path.split("/"))
    ):
        raise InvalidSourcePathError(f"Invalid source path {path!r}")
    return path


def import_bindings(
    node: ast.ImportFrom | ast.Import,
) -> Iterator[tuple[str, str, str | None]]:
    if isinstance(node, ast.ImportFrom):
        module = "." * node.level + (node.module or "")
        for a in node.names:
            yield a.asname or a.name, module, a.name
    elif isinstance(node, ast.Import):
        for a in node.names:
            yield a.asname or a.name.partition(".")[0], a.name, None


_DOCSTRING_NODES = (
    ast.Module,
    ast.ClassDef,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
)


def strip_docstrings(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if (
            isinstance(node, _DOCSTRING_NODES)
            and ast.get_docstring(node, clean=False) is not None
        ):
            del node.body[0]
