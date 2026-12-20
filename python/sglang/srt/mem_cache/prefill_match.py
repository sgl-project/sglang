"""Prefix matches made while building a prefill batch."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from enum import Enum, auto
from typing import TYPE_CHECKING

import msgspec
import torch

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req, ReqKvInfo
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


class PrefixMatchMode(Enum):
    PROBE = auto()  # Refresh the hit without staging a working copy.
    PREFILL = auto()
    PREFILL_DEFERRED_SLOT = auto()  # Stage the copy, bind its destination with the row.

    def flags(self, tree_cache: BasePrefixCache) -> dict[str, bool]:
        return {
            "cow_mamba": self is not PrefixMatchMode.PROBE
            and tree_cache.supports_mamba(),
            "defer_cow_slot": self is PrefixMatchMode.PREFILL_DEFERRED_SLOT,
        }


class MatchScope(msgspec.Struct, kw_only=True):
    """A candidate keeps its provisional state only when admitted."""

    previous_kv: ReqKvInfo | None
    had_state_slot: bool
    retained: bool = False

    def keep(self) -> None:
        self.retained = True


PrefillMatcher = Callable[["Req"], AbstractContextManager[MatchScope]]


def take_pending_state_init(
    reqs: list[Req],
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None:
    """Consume copy sources, bound destinations and clear targets for the forward stream."""
    if not any(req.kv.holds_mamba for req in reqs):
        return None
    sources, destinations, clears = [], [], []
    for req in reqs:
        kv = req.kv
        if kv.mamba_cow_src_index is not None:
            sources.append(kv.mamba_cow_src_index)
            destinations.append(kv.mamba_pool_idx.unsqueeze(0))
            kv.mamba_cow_src_index = None
            kv.mamba_needs_clear = False
        elif kv.mamba_needs_clear:
            clears.append(kv.mamba_pool_idx.unsqueeze(0))
            kv.mamba_needs_clear = False
    return (
        torch.cat(sources) if sources else None,
        torch.cat(destinations) if destinations else None,
        torch.cat(clears) if clears else None,
    )
