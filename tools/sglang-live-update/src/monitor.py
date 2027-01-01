"""Process-local observation hooks. Importing them must leave monitoring disarmed."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from types import CodeType

    from sglang.srt.live_update.lifecycle import ProcessRole, Stage

    from .records import StageRecord

    EditWatch = tuple[CodeType, CodeType | Stage | None]


class Monitor(Protocol):
    """Record one process from startup through warmup, then scope later probes."""

    def arm(self, out_dir: str) -> None:
        """Start before lifecycle modules load. An empty out_dir keeps records in memory."""
        ...

    def bind_process(self, role: ProcessRole, rank: int = 0) -> None:
        """Bind the armed recorder to its role and rank before sealing warmup."""
        ...

    def enter_serving(self) -> None:
        """Switch HTTP and detokenizer processes from BOOT to SERVE before warmup."""
        ...

    def finish_warmup(self) -> bool:
        """Seal and flush startup evidence. Return False if coverage is incomplete."""
        ...

    def capture_scope(self, stage: Stage | None = None) -> AbstractContextManager[None]:
        """Record a rebuild under the given stage, defaulting to graph capture when None.

        Keep enclosing resource owners visible to nested calls and restore the
        previous scope even if the rebuild raises.
        """
        ...

    def watch_edits(
        self,
        changes: Iterable[EditWatch],
        restore: bool = False,
    ) -> tuple[EditWatch, ...]:
        """Watch the first call to previously unobserved code after warmup.

        Each pair identifies a symbol by its code object and supplies a probe
        target, a recorded stage or None to clear it. Pass the returned pairs
        back with restore=True to undo the subscriptions.
        """
        ...

    def snapshot(self) -> StageRecord | None:
        """Read current evidence without sealing warmup. Return None before arm()."""
        ...

    def serving_snapshot(self) -> StageRecord:
        """Seal warmup if needed and include symbols pinned by suspended frames.

        Call on the owner thread after draining requests. Requires an armed monitor.
        """
        ...

    def coverage_lost(self) -> bool:
        """Report a monitoring gap or an outstanding scope that can still add evidence."""
        ...

    def disarm(self) -> None:
        """Remove probes and flush the record with a gap because observation stopped."""
        ...
