"""Read-only preview of an edit against a running engine."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .transactions import LiveUpdateReply


class Checker(Protocol):
    """Preview edits on behalf of a trial driver without changing the engine."""

    def check(
        self,
        files: Mapping[str, str | None],
        *,
        deadline_s: float = 30.0,
        capability_epoch: str = "",
    ) -> LiveUpdateReply:
        """Preview a complete edit against the running revision and process records.

        Map package-relative paths to replacement text or None for deletion.
        Reject a stale capability epoch when supplied. Return the plan or failure
        diagnostics without publishing files or rebuilding engine resources.
        """
        ...
