"""Bounds how far the first PP stage of a PD prefill server launches ahead of its GPU."""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional

import torch


class PPLaunchWindow:
    """Forwards the first stage launched and has not seen finish, oldest first.

    Only the first stage chooses batches; a later one launches what it receives. So
    the wait here decides how many forwards a request that arrives next is behind.
    """

    def __init__(self, limit: int):
        self.limit = limit
        self._unfinished: Deque[torch.Event] = deque()

    @classmethod
    def create(cls, limit: int, *, is_first_stage: bool) -> Optional[PPLaunchWindow]:
        return cls(limit) if limit > 0 and is_first_stage else None

    def add(self, forward_done: torch.Event) -> None:
        self._unfinished.append(forward_done)

    def wait(self) -> None:
        """Return once at most ``limit`` launched forwards are unfinished."""
        while len(self._unfinished) > self.limit:
            self._unfinished.popleft().synchronize()
