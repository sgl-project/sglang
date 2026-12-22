"""Prefix matches made while building a prefill batch."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum, auto
from typing import TYPE_CHECKING

import msgspec
import torch

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req, ReqKvInfo
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.prefill_budget import PrefillBudget
    from sglang.srt.session.streaming_session import SessionOffer


class PrefixMatchMode(Enum):
    PROBE = auto()  # Inspect the hit without staging a working copy.
    PREFILL = auto()
    PREFILL_DEFERRED_SLOT = auto()  # Bind the destination with the request row.


class MatchScope(msgspec.Struct, kw_only=True):
    """A candidate keeps its provisional state only when admitted."""

    previous_kv: ReqKvInfo | None
    had_state_slot: bool
    retained: bool = False
    offer: SessionOffer | None = None

    def keep(self) -> None:
        if self.offer is not None:
            self.offer.accept()
        self.retained = True


class PrefillScan(msgspec.Struct, frozen=True, kw_only=True):
    """Match candidates under the allocation policy of one prefill pass."""

    cache: BasePrefixCache
    budget: PrefillBudget
    mode: PrefixMatchMode
    track_state: bool

    @contextmanager
    def match(self, req: Req) -> Iterator[MatchScope]:
        session = self.cache.session
        slot = session.find_parked_slot(req) if session is not None else None
        previous_kv = req.kv if self.track_state or slot is not None else None
        scope = MatchScope(
            previous_kv=previous_kv,
            had_state_slot=self.track_state and previous_kv.holds_mamba,
        )
        try:
            if slot is not None:
                req.kv = previous_kv.for_admission()
                # A host load can bind a temporary working slot in this
                # record even when the original session matched no prefix.
                scope.previous_kv = req.kv
            # A tree miss can still reuse the parked working destination.
            mode = (
                PrefixMatchMode.PREFILL_DEFERRED_SLOT if slot is not None else self.mode
            )
            req.init_next_round_input(self.cache, match_mode=mode)
            if slot is not None:
                scope.offer = session.offer(req, slot)
                self.budget.replacement = scope.offer
            yield scope
        finally:
            if scope.offer is not None:
                self.budget.replacement = None
                if not scope.retained:
                    req.shares_history = scope.offer.shares_history
            if not scope.retained:
                try:
                    if self.track_state and not (
                        scope.offer and scope.offer.retained_state
                    ):
                        self.cache.discard_prefill_match(req, scope)
                finally:
                    if slot is not None:
                        req.kv = previous_kv


class PendingStateInit(msgspec.Struct, frozen=True, kw_only=True):
    """State copies and clears to run together on the forward stream."""

    cow_sources: torch.Tensor | None = None
    cow_destinations: torch.Tensor | None = None
    cow_rows: tuple[int, ...] = ()
    clear_indices: torch.Tensor | None = None


def take_pending_state_init(
    reqs: list[Req], *, previous: PendingStateInit
) -> PendingStateInit:
    """Keep prior work for a stateless batch. Bound rows replace it, even with no ops."""
    if not any(req.kv.holds_mamba for req in reqs):
        return previous
    cow_sources, cow_destinations, cow_rows, clear_indices = [], [], [], []
    for req in reqs:
        kv = req.kv
        if kv.mamba_cow_src_index is not None:
            cow_rows.append(kv.req_pool_idx)
            cow_sources.append(kv.mamba_cow_src_index)
            cow_destinations.append(kv.mamba_pool_idx.unsqueeze(0))
            kv.mamba_cow_src_index = None
            kv.mamba_needs_clear = False
        elif kv.mamba_needs_clear:
            clear_indices.append(kv.mamba_pool_idx.unsqueeze(0))
            kv.mamba_needs_clear = False
    return PendingStateInit(
        cow_rows=tuple(cow_rows),
        cow_sources=torch.cat(cow_sources) if cow_sources else None,
        cow_destinations=torch.cat(cow_destinations) if cow_destinations else None,
        clear_indices=torch.cat(clear_indices) if clear_indices else None,
    )
