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


class PrefixMatchMode(Enum):
    PROBE = auto()  # Inspect the hit without staging a working copy.
    PREFILL = auto()
    PREFILL_DEFERRED_SLOT = auto()  # Bind the destination with the request row.


class MatchScope(msgspec.Struct, kw_only=True):
    """A candidate keeps its provisional state only when admitted."""

    previous_kv: ReqKvInfo | None
    had_state_slot: bool
    retained: bool = False

    def keep(self) -> None:
        self.retained = True


class PrefillScan(msgspec.Struct, frozen=True, kw_only=True):
    """Match candidates under the allocation policy of one prefill pass."""

    cache: BasePrefixCache
    mode: PrefixMatchMode
    track_state: bool

    @contextmanager
    def match(self, req: Req) -> Iterator[MatchScope]:
        previous_kv = req.kv if self.track_state else None
        scope = MatchScope(
            previous_kv=previous_kv,
            had_state_slot=previous_kv is not None and previous_kv.holds_mamba,
        )
        try:
            req.init_next_round_input(self.cache, match_mode=self.mode)
            yield scope
        finally:
            if self.track_state and not scope.retained:
                self.cache.discard_prefill_match(req, scope)


class PendingStateInit(msgspec.Struct, frozen=True, kw_only=True):
    """State copies and clears to run together on the forward stream."""

    cow_sources: torch.Tensor | None = None
    cow_destinations: torch.Tensor | None = None
    readonly_ssm_indices: torch.Tensor | None = None
    clear_indices: torch.Tensor | None = None

    def without_readonly_ssm(self) -> PendingStateInit:
        if self.readonly_ssm_indices is None:
            return self
        return PendingStateInit(
            cow_sources=self.cow_sources,
            cow_destinations=self.cow_destinations,
            clear_indices=self.clear_indices,
        )


def take_pending_state_init(
    reqs: list[Req],
    *,
    previous: PendingStateInit,
    allow_readonly_ssm: bool = False,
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
        else:
            all_readonly_ssm = False
            if kv.mamba_needs_clear:
                clear_indices.append(kv.mamba_pool_idx.unsqueeze(0))
                kv.mamba_needs_clear = False
    cow_sources_tensor = torch.cat(cow_sources) if cow_sources else None
    return PendingStateInit(
        cow_sources=cow_sources_tensor,
        cow_destinations=torch.cat(cow_destinations) if cow_destinations else None,
        readonly_ssm_indices=cow_sources_tensor if all_readonly_ssm else None,
        clear_indices=torch.cat(clear_indices) if clear_indices else None,
    )
