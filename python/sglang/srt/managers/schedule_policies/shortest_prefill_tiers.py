from __future__ import annotations

import math
import time
from typing import Optional, Sequence

import msgspec
import torch
import torch.distributed as dist

# Admission classes of shortest-prefill-first with age caps, first to last.
HARD_AGED = 0
SMALL = 1
SOFT_AGED = 2
REST = 3


class ShortestPrefillTiers(msgspec.Struct, frozen=True, kw_only=True):
    small_tokens: int = 0
    soft_age_s: float = 0.0
    hard_age_s: float = math.inf

    @classmethod
    def from_args(
        cls,
        *,
        small_tokens: int,
        soft_age_s: Optional[float],
        hard_age_s: Optional[float],
    ) -> Optional[ShortestPrefillTiers]:
        soft_age_s = soft_age_s or 0.0
        if not small_tokens and not soft_age_s:
            return None
        if not soft_age_s:
            hard_age_s = math.inf
        elif hard_age_s is None:
            hard_age_s = 2 * soft_age_s
        return cls(
            small_tokens=small_tokens, soft_age_s=soft_age_s, hard_age_s=hard_age_s
        )

    @property
    def uses_clock(self) -> bool:
        return self.soft_age_s > 0

    def is_small(self, work: int) -> bool:
        return work <= self.small_tokens

    def rank(
        self, *, work: int, entered: Optional[float], now: Optional[float]
    ) -> tuple[int, float]:
        waited = 0.0
        if self.uses_clock and entered is not None and now is not None:
            waited = now - entered
        if waited >= self.hard_age_s:
            return (HARD_AGED, entered)
        if self.is_small(work):
            return (SMALL, work)
        if self.uses_clock and waited >= self.soft_age_s:
            return (SOFT_AGED, entered)
        return (REST, work)


def consensus_wall_time(groups: Sequence[Optional[dist.ProcessGroup]]) -> float:
    """Max wall clock across groups; every rank must call in the same scheduling pass."""
    now = torch.tensor([time.time()], dtype=torch.float64)
    for group in groups:
        if group is not None and dist.get_world_size(group) > 1:
            dist.all_reduce(now, op=dist.ReduceOp.MAX, group=group)
    return float(now.item())
