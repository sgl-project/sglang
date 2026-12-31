"""A preview reads the active package and a private view of the proposed edit."""

from __future__ import annotations

from collections.abc import Mapping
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
