"""Prefix matches made while building a prefill batch."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum, auto
from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.srt.mem_cache.kv.advance import TrackingAdvance
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.runtime_context import get_exec

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req, ReqKvInfo
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.mem_cache.prefill_budget import PrefillBudget
    from sglang.srt.session.streaming_session import SessionMatch


class PrefixMatchMode(Enum):
    PROBE = auto()  # Inspect the hit without staging a working copy.
    PREFILL = auto()
    PREFILL_DEFERRED_SLOT = auto()  # Bind the destination with the request row.


class MatchScope(msgspec.Struct, kw_only=True):
    """A candidate keeps its provisional state only when admitted."""

    previous_kv: ReqKvInfo | None
    had_state_slot: bool
    retained: bool = False
    session_match: SessionMatch | None = None

    def keep(self) -> None:
        if self.retained:
            raise RuntimeError("Prefill match already kept")
        if self.session_match is not None:
            self.session_match.consume()
        self.retained = True


class PrefillScan(msgspec.Struct, frozen=True, kw_only=True):
    """Match candidates under the allocation policy of one prefill pass."""

    cache: BasePrefixCache
    mode: PrefixMatchMode
    track_state: bool
    budget: PrefillBudget

    @contextmanager
    def match(self, req: Req) -> Iterator[MatchScope]:
        previous_kv = req.kv if self.track_state else None
        scope = MatchScope(
            previous_kv=previous_kv,
            had_state_slot=previous_kv is not None and previous_kv.holds_mamba,
        )
        try:
            req.init_next_round_input(
                self.cache, match_mode=self.mode, match_scope=scope
            )
            if scope.session_match is None:
                yield scope
            else:
                # A block may need to preempt a running request before the
                # adder selects its cut. Both decisions see the same tail.
                with self.budget.pricing_match(scope):
                    yield scope
        finally:
            if not scope.retained:
                if scope.session_match is not None:
                    scope.session_match.discard()
                elif self.track_state:
                    self.cache.discard_prefill_match(req, scope)


class PendingStateInit(msgspec.Struct, frozen=True, kw_only=True):
    """State copies and clears to run together on the forward stream."""

    cow_sources: torch.Tensor | None = None
    cow_destinations: torch.Tensor | None = None
    cow_rows: tuple[int, ...] = ()
    readonly_ssm_indices: torch.Tensor | None = None
    clear_indices: torch.Tensor | None = None

    def without_readonly_ssm(self) -> PendingStateInit:
        if self.readonly_ssm_indices is None:
            return self
        return PendingStateInit(
            cow_sources=self.cow_sources,
            cow_destinations=self.cow_destinations,
            cow_rows=self.cow_rows,
            clear_indices=self.clear_indices,
        )


def reused_cow_rows(reqs: list[Req]) -> tuple[int, ...]:
    """Only a row held before allocation can carry replay deltas across a copy."""
    return tuple(
        req.kv.req_pool_idx
        for req in reqs
        if req.kv.holds_kv and req.kv.mamba_cow_src_index is not None
    )


def take_pending_state_init(
    reqs: list[Req],
    *,
    previous: PendingStateInit,
    cow_rows: tuple[int, ...] = (),
    allow_readonly_ssm: bool = False,
    pool: ReqToTokenPool | None = None,
    allocator: BaseTokenToKVPoolAllocator | None = None,
) -> PendingStateInit:
    """Keep prior work for a stateless batch. Bound rows replace it, even with no ops."""
    if not any(req.kv.holds_mamba for req in reqs):
        return previous
    cow_sources, cow_destinations, clear_indices = [], [], []
    all_readonly_ssm = allow_readonly_ssm and len(reqs) > 0
    for req in reqs:
        kv = req.kv
        if kv.mamba_cow_src_index is not None:
            if all_readonly_ssm:
                max_new_tokens = (
                    0
                    if req.is_prefill_only
                    else getattr(
                        getattr(req, "sampling_params", None),
                        "max_new_tokens",
                        None,
                    )
                )
                if not (
                    req.bidir_prefix_len > 0
                    and len(req.origin_input_ids) > req.bidir_prefix_len
                    and not req.output_ids
                    and max_new_tokens is not None
                    and max_new_tokens <= 1
                    and getattr(req, "beam_group", None) is None
                    and getattr(req, "session", None) is None
                    and req.prefix_len == req.bidir_prefix_len
                ):
                    all_readonly_ssm = False
            cow_sources.append(kv.mamba_cow_src_index)
            cow_destinations.append(kv.mamba_pool_idx.unsqueeze(0))
            kv.mamba_cow_src_index = None
            kv.mamba_needs_clear = False
            kv.mamba_linker_prefix_len = 0
        else:
            all_readonly_ssm = False
            if kv.mamba_needs_clear:
                clear_indices.append(kv.mamba_pool_idx.unsqueeze(0))
                kv.mamba_needs_clear = False
                kv.mamba_linker_prefix_len = 0
            elif kv.mamba_linker_prefix_len:
                restored = kv.mamba_linker_prefix_len
                kv.mamba_linker_prefix_len = 0
                if (
                    req.skip_radix_cache_insert
                    or kv.mamba_last_track_seqlen is not None
                ):
                    continue
                assert pool is not None and allocator is not None
                # Back up the restored state before the first extend overwrites its slot.
                pos = kv.mamba_next_track_idx
                cow_sources.append(kv.mamba_pool_idx.unsqueeze(0))
                cow_destinations.append(kv.mamba_ping_pong_track_buffer[pos : pos + 1])
                kv_storage_of(pool, allocator).advance(
                    req,
                    tracking=TrackingAdvance(
                        boundary=restored,
                        last_position=pos,
                        next_position=(
                            pos
                            if get_exec().mamba.enable_mamba_extra_buffer_lazy
                            else pool.get_mamba_ping_pong_other_idx(pos)
                        ),
                    ),
                )
                kv.linker_loaded_prefix_len = restored
    cow_sources_tensor = torch.cat(cow_sources) if cow_sources else None
    return PendingStateInit(
        cow_rows=cow_rows,
        cow_sources=cow_sources_tensor,
        cow_destinations=torch.cat(cow_destinations) if cow_destinations else None,
        readonly_ssm_indices=cow_sources_tensor if all_readonly_ssm else None,
        clear_indices=torch.cat(clear_indices) if clear_indices else None,
    )
