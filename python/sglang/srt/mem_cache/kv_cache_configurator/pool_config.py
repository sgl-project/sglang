from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class MemoryPoolConfig:
    """Resolved memory pool config, shared between target and draft workers."""

    max_total_num_tokens: int
    max_running_requests: Optional[int] = None
    full_max_total_num_tokens: Optional[int] = None
    swa_max_total_num_tokens: Optional[int] = None
    unified_memory_pool_bytes: Optional[int] = None

    # DSV4 compressed-attention pool sizes (target only; draft workers leave at 0).
    c4_max_total_num_tokens: int = 0
    c128_max_total_num_tokens: int = 0
    c4_state_pool_size: int = 0
    c128_state_pool_size: int = 0

    mem_fraction_static: Optional[float] = None

    # Unified pool only: the profiled byte budget the buffer is sized from,
    # instead of re-summing token counts; None when a user token cap is the budget.
    unified_total_bytes: Optional[int] = None

    # The target priced a compact DFLASH draft pool per sliding-window token: the
    # draft pool holds swa_max_total_num_tokens rows indexed by the target's SWA ids.
    dflash_draft_follows_swa: bool = False
    # Live owner-token ceiling (user or PP), distinct from the arena's share.
    # None allows token KV to borrow unused state/window capacity.
    unified_full_cap_tokens: Optional[int] = None

    def __post_init__(self):
        if self.max_total_num_tokens <= 0:
            msg = "Not enough memory. Please try to increase --mem-fraction-static."
            if self.mem_fraction_static is not None:
                msg += f" Current value: mem_fraction_static={self.mem_fraction_static}"
            raise RuntimeError(msg)
