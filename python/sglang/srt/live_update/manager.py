"""The live-update transaction on one TP rank.

The scheduler's request dispatcher calls one method per phase, on every TP rank
in the same step. The ranks agree through ``all_gather`` before anything
changes, so they commit together or not at all. ``files`` maps a path relative
to the sglang package to its new text, or to None to delete it. RESTART never
reaches the ranks: the HTTP process writes the files into the engine tree and
restarts the ranks from it (Part 2).
"""

from __future__ import annotations

import enum
from typing import Any, Callable, Mapping, Optional, Sequence

import msgspec

from sglang.srt.live_update.kernels import KernelAdapter
from sglang.srt.live_update.plan import Plan
from sglang.srt.live_update.scheduler import RankScheduler
from sglang.srt.live_update.source_tree import SourceTree


class Phase(str, enum.Enum):
    CHECK = "check"
    PREPARE = "prepare"
    COMMIT = "commit"
    ROLLBACK = "rollback"
    RESTART = "restart"


class LiveUpdateReply(msgspec.Struct, frozen=True, kw_only=True):
    success: bool
    message: str = ""
    tree_digest: str = ""  # of the tree the ranks run after the phase
    plan: Optional[Plan] = None


class LiveUpdateStatus(msgspec.Struct, frozen=True, kw_only=True):
    tree_digest: str
    # Live updates since the ranks started; 0 means they run as after a cold start.
    updates: int = 0


class LiveUpdateManager:
    def __init__(
        self,
        *,
        scheduler: RankScheduler,
        source_tree: SourceTree,
        all_gather: Callable[[Any], list[Any]],
        kernels: Sequence[KernelAdapter] = (),
    ):
        self._scheduler = scheduler
        self._source_tree = source_tree
        # One object per TP rank, in rank order: control_request_all_gather_object.
        self._all_gather = all_gather
        self._kernels = kernels

    def check(self, *, files: Mapping[str, Optional[str]]) -> LiveUpdateReply:
        """Plan ``files`` against every process's stage records; changes nothing."""
        raise NotImplementedError

    def prepare(self, *, files: Mapping[str, Optional[str]]) -> LiveUpdateReply:
        """Build the kernels that ``files`` change while the engine serves (Part 4)."""
        raise NotImplementedError

    def commit(
        self, *, files: Mapping[str, Optional[str]], base_digest: str
    ) -> LiveUpdateReply:
        """Apply a live plan on an idle engine: swap the code, switch to the
        prepared kernels, do what the level asks for, and write ``files`` into the
        engine tree.

        Refuses a plan that needs a restart, an engine that is not idle, and a
        ``base_digest`` other than that of the tree the engine runs.
        """
        raise NotImplementedError

    def rollback(self) -> LiveUpdateReply:
        """Return to the tree before the last commit, or drop what prepare built."""
        raise NotImplementedError

    def status(self) -> LiveUpdateStatus:
        """Reported in ``/server_info``."""
        raise NotImplementedError
