# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Memory reservations for one prefill pass.

The scheduler supplies token demand and its chunk/decode limits. These objects
account for admitted but not yet allocated work and query live cache capacity:
locking a prefix or preempting a request must affect the next admission check.
Selection checks do not mutate cache state. Shared-pool load preparation
realizes the selected reservation before a host transfer pins device rows.
"""

import math
from contextlib import nullcontext
from types import MappingProxyType
from typing import (
    Dict,
    Hashable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import msgspec

from sglang.srt.environ import envs
from sglang.srt.layers.cp.base import get_cp_strategy, is_cp_sharded_padded
from sglang.srt.layers.cp.utils import (
    from_cp_sharded,
    get_cp_sharded_padded_allocation_tokens,
    get_cp_sharded_padded_available_tokens,
    get_cp_sharded_padded_chunk_tokens,
)
from sglang.srt.mem_cache.allocator.swa import is_swa_req_ring
from sglang.srt.mem_cache.base_prefix_cache import evictable_by_sub_pool
from sglang.srt.mem_cache.capacity import reclaim_for_load_back
from sglang.srt.mem_cache.kv.alloc.demand import (
    DemandPurpose,
    KVDemand,
    RunningWindowPricing,
    chunk_granule,
    decode_estimate_tokens,
    demand_inputs,
    largest_fitting_chunk,
    running_window_pricing,
    window_retirement,
)
from sglang.srt.mem_cache.kv.state_storage import StateStorage
from sglang.srt.runtime_context import get_spec


def estimate_swa_kv_tokens(
    extend_input_len: int,
    max_new_tokens: int,
    *,
    sliding_window_size: Optional[int],
    page_size: int,
    allocation_limit: Optional[int] = None,
    host_hit_length: int = 0,
) -> int:
    """Peak SWA reservation for one prefill/decode request."""
    if sliding_window_size is None or sliding_window_size <= 0:
        reserved = extend_input_len + max_new_tokens + page_size
    else:
        allocated = (
            extend_input_len
            if allocation_limit is None
            else min(extend_input_len, allocation_limit)
        )
        allocated_tail = max(allocated - sliding_window_size, 0)
        # With a roughly two-window SWA pool, a cached prefix can already lock
        # one window. Charging another whole window for a short resume can then
        # block admission forever on an idle pool. Reserve only its uncached
        # tail plus decode headroom, capped at the window.
        # Including the extension also keeps the reservation large enough for
        # this pass's prefill allocation.
        reserved = (
            allocated_tail
            + min(extend_input_len + max_new_tokens, sliding_window_size)
            + page_size
        )
    if host_hit_length > 0:
        reserved += -(-host_hit_length // page_size) * page_size
    return reserved


# Rows each exact-length decode keeps to spare in a `DecodeProjection`.
IGNORE_EOS_RESERVE_TOKENS = 1


def decodes_exact_length(req) -> bool:
    """Whether ``req`` decodes exactly its ``max_new_tokens``, one token a
    step: a beam group's rows grow and finish as a group."""
    return req.sampling_params.ignore_eos and req.beam_group is None


class DecodingRequest(NamedTuple):
    # Tokens it still decodes, exactly. One at or below zero (done, or not
    # projected) is left out of the projection and frees nothing.
    tokens_left: float
    # Tokens only it holds, freed when it finishes: its prompt past
    # ``prefix_path`` and its output so far.
    private_tokens: int
    # The tree nodes its lock holds, (node, tokens), root first. A node several
    # requests hold is counted once and freed when its last user finishes.
    prefix_path: Tuple[Tuple[Hashable, int], ...] = ()
    # Whether it decodes now, a token a step beside the others. One that may
    # start later (a chunked prefill) may finish later too: it
    # grows as the others do and keeps those rows, freeing nothing here.
    decoding: bool = True


class DecodeProjection(NamedTuple):
    """Every request in ``requests`` with tokens left, the candidate included,
    decodes to its end with ``reserve_tokens`` to spare, beside
    ``paged_input``; ``upfront_tokens`` (decodes not projected) are charged
    from the start. The peak is scaled by ``headroom``.

    Tokens only grow until a request finishes, so memory peaks just before a
    finish: checking each finish is exact. A request that may start late
    (`DecodingRequest.decoding` False) frees nothing, so the end is checked too.
    State slots stay constant while a request decodes; `state_slots_fit`
    covers them."""

    requests: Sequence[DecodingRequest]
    paged_input: int
    reserve_tokens: int
    upfront_tokens: float = 0
    headroom: float = 1.0

    @classmethod
    def at_once(
        cls,
        decode_tokens: float,
        *,
        paged_input: int,
        reserve_tokens: int,
        headroom: float = 1.0,
    ) -> "DecodeProjection":
        """Every decode charged upfront: ``decode_tokens`` sums each exact
        request's tokens left and reserve, and the upfront tokens. No
        projection of those requests at the same headroom peaks higher."""
        return cls([], paged_input, reserve_tokens, decode_tokens, headroom)

    def peak_tokens(self) -> float:
        """The most tokens the decodes add beyond what is held now, reserve
        included, times ``headroom``; requests finish fewest tokens left
        first."""
        finishes = sorted(
            (r for r in self.requests if r.tokens_left > 0),
            key=lambda r: r.tokens_left,
        )
        # A node a request that does not decode holds is never freed here.
        held = {
            node
            for r in self.requests
            if r.tokens_left <= 0 or not r.decoding
            for node, _ in r.prefix_path
        }
        last_user: Dict[Hashable, Tuple[int, int]] = {}
        for i, r in enumerate(finishes):
            for node, tokens in r.prefix_path:
                if node not in held:
                    last_user[node] = (i, tokens)
        released = [0] * len(finishes)
        for i, tokens in last_user.values():
            released[i] += tokens
        peak, freed = 0, 0
        for i, r in enumerate(finishes):
            # tokens_left is conservative: the last token is never stored.
            num_decoding = len(finishes) - i
            stage = (r.tokens_left + self.reserve_tokens) * num_decoding - freed
            peak = max(peak, stage)
            if r.decoding:
                freed += r.private_tokens + released[i]
            else:
                freed -= r.tokens_left + self.reserve_tokens
        # Past the last finish only what late starters keep remains.
        peak = max(peak, -freed)
        return self.headroom * (self.upfront_tokens + peak)


def _single_window_hit(
    window_host_hit_lengths: Optional[Mapping[str, int]],
) -> int:
    """Host hit tokens of a pool keeping one window, whatever its name."""
    return max((window_host_hit_lengths or {}).values(), default=0)


class PrefillBudget:
    """Fixed token pool. Offsets include pending allocations and decode headroom."""

    # When False, admission skips the FULL spec and passes the host hit length.
    load_back_needs_full_tokens = False
    # FULL-token conversion for fixed/split policies; joint admission preserves
    # the slot count. State capability is independent of this conversion.
    state_slot_cost = 0
    has_state_slots = False
    # Request rows the admitted requests bind (`ChainPrefillBudget`); none here.
    has_request_rows = False
    pending_request_rows = 0
    requires_final_shape_check = False
    # Admission prices the whole request and selects the chunk limit it fits
    # at (`check_prefill`); every admission path runs and commits that limit.
    admits_whole_requests = False
    # Set when `check_prefill` refuses a request no wait can admit;
    # the scheduler aborts it instead of keeping it queued.
    unschedulable = False
    # True when admission prices each demand on the allocator rather than
    # against a remaining token count; such a budget has no `remaining_total`.
    prices_by_demand = False
    # Whether `check_prefill` takes a `DecodeProjection` for a request that
    # decodes an exact length; without one, every decode is charged at once.
    projects_decodes = True

    def __init__(self, allocator, tree_cache, *, num_mixed_decode_tokens: int = 0):
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        self.allocator = allocator
        self.tree_cache = tree_cache
        self._state = allocator.state
        # Fixed pools only need admission-time state-slot accounting when an
        # external linker can pin and defer releasing evicted state slots.
        self.has_state_slots = (
            isinstance(self._state, StateStorage)
            and isinstance(tree_cache, UnifiedRadixCache)
            and tree_cache.has_pinned_device_slots
        )
        self.pending_state_slots = 0
        # Logical token alignment width: one allocator page, or a full CP group.
        self.page_size = allocator.page_size
        if is_cp_sharded_padded():
            self.page_size *= get_cp_strategy().cp_size
        self.total_offset = num_mixed_decode_tokens
        self.current_offset = num_mixed_decode_tokens
        self.swa_offset = 0

    def ceil_paged_tokens(self, tokens: int) -> int:
        return -(-tokens // self.page_size) * self.page_size

    def prepare_load_back(
        self,
        *,
        full_tokens: int,
        extend_input_len: int,
        max_new_tokens: int,
        chunk_limit: int | None,
        window_host_hit_lengths: Optional[Mapping[str, int]] = None,
        state_slots: int = 0,
        request_rows: int = 0,
    ) -> bool:
        """Prepare pools whose admission depends on movable shared space."""
        return True

    def load_back_scope(self, **kwargs):
        return nullcontext()

    def _available_and_evictable(self):
        evictable = (
            self.tree_cache.full_evictable_size()
            if self.tree_cache.supports_mamba()
            else self.tree_cache.evictable_size()
        )
        global_available_size = self.allocator.available_size()
        if is_cp_sharded_padded():
            global_available_size = from_cp_sharded(global_available_size)
        return global_available_size + evictable

    @property
    def remaining_total(self):
        return self._available_and_evictable() - self.total_offset

    @property
    def remaining_current(self):
        return self._available_and_evictable() - self.current_offset

    @property
    def remaining_window_tokens(self):
        return 0

    def has_capacity(self) -> bool:
        if is_cp_sharded_padded():
            # CP can reuse padding in already reserved pages when fresh capacity is zero.
            return self.remaining_total >= 0 and self.remaining_current >= 0
        return self.remaining_total > 0 and self.remaining_current > 0

    def request_state_slots(self, req) -> int:
        if not self.has_state_slots:
            return 0
        return self._state.pending_request_slots(self.tree_cache.req_to_token_pool, req)

    def request_held_state_slots(self, req) -> int:
        return 0

    def request_rows(self, req) -> int:
        return 0

    def state_slots_exhausted(self) -> bool:
        return not self.state_slots_fit(1)

    def admits_more(self) -> bool:
        """Whether the pass may admit another request: capacity remains
        (`has_capacity`) and a state slot is left (`state_slots_exhausted`)."""
        return self.has_capacity() and not self.state_slots_exhausted()

    def state_slots_fit(self, state_slots: int) -> bool:
        if not self.has_state_slots:
            return True
        available = self._state.slots.schedulable_available_size()
        if self.tree_cache.supports_mamba() and not self.tree_cache.request_mamba_only:
            available += self.tree_cache.mamba_evictable_size(include_pinned=False)
        return self.pending_state_slots + state_slots <= available

    def prepare_state_slots(self, state_slots: int) -> bool:
        """Make fixed-pool state budget available before committing admission."""
        if not self.has_state_slots or self.prices_by_demand:
            return True
        needed = self.pending_state_slots + state_slots
        slots = self._state.slots
        if slots.slots_fit(needed):
            return True
        if self.tree_cache.supports_mamba() and not self.tree_cache.request_mamba_only:
            self.tree_cache.evict_for_alloc(KVDemand(state_slots=needed))
        return slots.slots_fit(needed)

    def check_prefill(
        self,
        *,
        extend_input_len: int,
        total_tokens: int,
        max_new_tokens: int,
        input_tokens: int,
        chunk_limit: int | None,
        window_host_hit_lengths: Optional[Mapping[str, int]] = None,
        state_slots: int = 0,
        request_rows: int = 0,
        chunk_align: int | None = None,
        host_hit_tokens: int = 0,
        held_state_slots: int = 0,
        decode_projection: Optional[DecodeProjection] = None,
        credited_window_tokens: Optional[Mapping[str, int]] = None,
        req=None,
    ) -> tuple[bool, int | None]:
        """Return admission feasibility and a memory bound on the requested
        chunk. ``host_hit_tokens`` are the prompt tokens a host hit restores,
        which ``total_tokens`` charges and ``extend_input_len`` leaves out.
        ``decode_projection`` is given, under `projects_decodes`, for a
        request that decodes an exact length (`_future_fits`)."""
        return (
            (True, chunk_limit)
            if self._future_fits(total_tokens, state_slots, decode_projection)
            and self.state_slots_fit(state_slots)
            else (False, None)
        )

    def _future_fits(
        self,
        total_tokens: int,
        state_slots: int,
        decode_projection: Optional[DecodeProjection],
    ) -> bool:
        """Whether ``total_tokens`` fit beside every decode: all charged at
        once, or, with ``decode_projection``, finishing one after another."""
        if decode_projection is None:
            return (
                total_tokens + state_slots * self.state_slot_cost < self.remaining_total
            )
        return (
            decode_projection.paged_input + decode_projection.peak_tokens()
            < self.remaining_current
        )

    def can_allocate_prefill(
        self,
        *,
        paged_input: int,
        extend_input_len: int,
        max_new_tokens: int,
        chunk_limit: int | None,
        state_slots: int = 0,
        request_rows: int = 0,
        window_host_hit_lengths: Optional[Mapping[str, int]] = None,
        admitted_chunk_limit: int | None = None,
        cached_tokens: int = 0,
        credited_window_tokens: Optional[Mapping[str, int]] = None,
        req=None,
        is_chunked: bool = False,
    ) -> bool:
        """Whether the selected shape fits. ``admitted_chunk_limit`` (the
        chunk limit admission chose) and ``cached_tokens`` are for budgets
        that price a request's chunking; a fixed pool charges tokens."""
        return paged_input + state_slots * self.state_slot_cost <= min(
            self.remaining_current, self.remaining_total
        ) and self.state_slots_fit(state_slots)

    def available_chunk_tokens(self, chunk_limit: int) -> int | None:
        available_tokens = int(self.remaining_total)
        if is_cp_sharded_padded():
            available_tokens = get_cp_sharded_padded_available_tokens(available_tokens)
        available = min(
            chunk_limit,
            available_tokens,
        )
        # Park the continuation rather than take running decodes' headroom.
        return available if available > 0 else None

    def fit_chunk(
        self,
        req,
        *,
        extend_input_len: int,
        max_new_tokens: int,
        chunk_limit: int,
        state_slots: int = 0,
        request_rows: int = 0,
        chunk_align: int | None = None,
    ) -> int | None:
        return chunk_limit

    def reserve(
        self,
        extend_input_len: int,
        max_new_tokens: int,
        *,
        extra_tokens: int = 0,
        state_slots: int = 0,
        request_rows: int = 0,
        chunk_limit: int | None = None,
        is_chunked_continuation: bool = False,
        unfinished_input_len: int = 0,
        deferred_max_new_tokens: int = 0,
        admitted_chunk_limit: int | None = None,
        cached_tokens: int = 0,
        credited_window_tokens: Optional[Mapping[str, int]] = None,
        commit_unfinished: bool = False,
        raw_extend_input_len: int | None = None,
        req=None,
    ) -> None:
        """Charge one admitted chunk or request. ``unfinished_input_len`` and
        ``deferred_max_new_tokens`` describe the rest of a request this chunk
        does not finish; a budget that commits whole requests always charges
        them, at the chunk limit admission chose (``admitted_chunk_limit``),
        and this one charges them only with ``commit_unfinished``.
        ``raw_extend_input_len`` is the chunk's length before page rounding."""
        extend_input_len = self.ceil_paged_tokens(extend_input_len)
        immediate = (
            extend_input_len
            + self.page_size
            + extra_tokens
            + state_slots * self.state_slot_cost
        )
        self.total_offset += immediate + max_new_tokens
        self.current_offset += immediate
        self.pending_state_slots += state_slots
        if commit_unfinished:
            # Later passes allocate the rest, so only the total carries it.
            self.total_offset += (
                self.ceil_paged_tokens(unfinished_input_len) + deferred_max_new_tokens
            )

    def reserve_running(self, reqs, max_new_tokens: Sequence[float]) -> None:
        """Commit what the running requests ``reqs`` may still add as they
        decode ``max_new_tokens`` more each: their token rows and window rows."""
        self.total_offset += sum(max_new_tokens)
        self.reserve_running_windows(reqs, max_new_tokens)

    def reserve_running_windows(self, reqs, max_new_tokens: Sequence[float]) -> None:
        """Commit the window rows the running requests ``reqs`` may still add
        as they decode ``max_new_tokens`` more each; pools of their own commit
        only their token rows, which `total_offset` charges."""


class SWAPrefillBudget(PrefillBudget):
    """Separate FULL/SWA partitions, including per-request SWA rings."""

    def __init__(self, *args, all_swa=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.all_swa = all_swa
        # The projection prices a pool that holds the whole prompt: the FULL
        # pool here, but a pure-SWA pool's total is its window.
        self.projects_decodes = not all_swa
        self.req_ring = is_swa_req_ring(self.allocator)

    def _window_evictable(self) -> int:
        """Evictable tokens of the static pools' one window."""
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool

        return self.tree_cache.window_evictable_size(BaseSWAKVPool.WINDOW_SUB_POOL)

    def _available_and_evictable(self):
        if self.all_swa:
            global_swa_available_size = self.allocator.swa_available_size()
            if is_cp_sharded_padded():
                global_swa_available_size = from_cp_sharded(global_swa_available_size)
            return global_swa_available_size + self._window_evictable()
        global_full_available_size = self.allocator.full_available_size()
        if is_cp_sharded_padded():
            global_full_available_size = from_cp_sharded(global_full_available_size)
        return global_full_available_size + self.tree_cache.full_evictable_size()

    @property
    def remaining_window_tokens(self):
        evictable = 0 if self.req_ring else self._window_evictable()
        global_swa_available_size = self.allocator.swa_available_size()
        if is_cp_sharded_padded():
            global_swa_available_size = from_cp_sharded(global_swa_available_size)
        return global_swa_available_size + evictable - self.swa_offset

    def swa_tokens(
        self,
        extend_input_len,
        max_new_tokens,
        *,
        chunk_limit=None,
        window_host_hit_lengths=None,
    ):
        if self.req_ring:
            return self.allocator.swa_ring_cost_tokens
        return estimate_swa_kv_tokens(
            extend_input_len,
            max_new_tokens,
            sliding_window_size=self.tree_cache.sliding_window_size,
            page_size=self.page_size,
            allocation_limit=chunk_limit,
            host_hit_length=_single_window_hit(window_host_hit_lengths),
        )

    def swa_never_fits(self, extend_input_len, max_new_tokens, **kwargs):
        needed = self.swa_tokens(extend_input_len, max_new_tokens, **kwargs)
        size_swa = self.allocator.size_swa
        if is_cp_sharded_padded():
            size_swa = from_cp_sharded(size_swa)
        return needed > size_swa if self.req_ring else needed >= size_swa

    def _chunk_cap(
        self,
        max_new_tokens,
        window_host_hit_lengths=None,
        *,
        prefix_tokens=None,
    ):
        # Only the sliding window stays locked between chunks, so a smaller
        # chunk can bound the transient SWA footprint of a longer prompt.
        headroom = self.swa_tokens(
            0, max_new_tokens, window_host_hit_lengths=window_host_hit_lengths
        )
        cap = int(self.remaining_window_tokens) - headroom
        cap = max(0, cap // self.page_size * self.page_size)
        if is_cp_sharded_padded() and cap > 0:
            # Keep SWA availability at the caller; the helper only aligns tokens.
            cap = get_cp_sharded_padded_chunk_tokens(
                cap + self.page_size - 1,
                prefix_tokens=prefix_tokens,
            )
        return cap

    def check_prefill(
        self,
        *,
        extend_input_len: int,
        total_tokens: int,
        max_new_tokens: int,
        input_tokens: int,
        chunk_limit: int | None,
        window_host_hit_lengths: Optional[Mapping[str, int]] = None,
        state_slots: int = 0,
        request_rows: int = 0,
        chunk_align: int | None = None,
        host_hit_tokens: int = 0,
        held_state_slots: int = 0,
        decode_projection: Optional[DecodeProjection] = None,
        credited_window_tokens: Optional[Mapping[str, int]] = None,
        req=None,
    ) -> tuple[bool, int | None]:
        if not self._future_fits(total_tokens, state_slots, decode_projection):
            return False, None
        prefix_tokens = input_tokens - extend_input_len
        if is_cp_sharded_padded():
            extend_input_len = get_cp_sharded_padded_allocation_tokens(
                extend_input_len, prefix_tokens=prefix_tokens
            )
        extend_input_len = self.ceil_paged_tokens(extend_input_len)
        needed = self.swa_tokens(
            extend_input_len,
            max_new_tokens,
            chunk_limit=chunk_limit,
            window_host_hit_lengths=window_host_hit_lengths,
        )
        fits = (
            needed <= self.remaining_window_tokens
            if self.req_ring
            else needed < self.remaining_window_tokens
        )
        if fits:
            return True, chunk_limit
        # Only permanent shortfalls may shrink a chunk. Transient pressure waits
        # so a new prefill does not consume running decodes' window headroom.
        cap = 0
        if self.swa_never_fits(
            extend_input_len,
            max_new_tokens,
            chunk_limit=chunk_limit,
            window_host_hit_lengths=window_host_hit_lengths,
        ):
            cap = self._chunk_cap(
                max_new_tokens,
                window_host_hit_lengths,
                prefix_tokens=prefix_tokens,
            )
            if chunk_align:
                # A cap below the truncation alignment would cut the chunk
                # to nothing: such a request waits instead.
                granule = chunk_granule(self.page_size, chunk_align)
                cap = cap // granule * granule
        if chunk_limit is None or cap <= 0:
            return False, None
        return True, min(chunk_limit, cap)

    def has_capacity(self) -> bool:
        if is_cp_sharded_padded():
            # CP can reuse padding in already reserved SWA pages with zero fresh capacity.
            return super().has_capacity() and self.remaining_window_tokens >= 0
        return super().has_capacity() and self.remaining_window_tokens > 0

    def available_chunk_tokens(self, chunk_limit: int) -> int | None:
        available_tokens = int(self.remaining_total)
        if is_cp_sharded_padded():
            available_tokens = get_cp_sharded_padded_available_tokens(available_tokens)
        available = min(
            chunk_limit,
            available_tokens,
        )
        if not self.req_ring:
            available_tokens = int(self.remaining_window_tokens)
            if is_cp_sharded_padded():
                available_tokens = get_cp_sharded_padded_available_tokens(
                    available_tokens, reserved_tokens=self.page_size
                )
            available = min(
                available,
                available_tokens - self.page_size,
            )
        return available if available > 0 else None

    def can_allocate_prefill(
        self,
        *,
        paged_input: int,
        extend_input_len: int,
        max_new_tokens: int,
        chunk_limit: int | None,
        state_slots: int = 0,
        request_rows: int = 0,
        window_host_hit_lengths: Optional[Mapping[str, int]] = None,
        admitted_chunk_limit: int | None = None,
        cached_tokens: int = 0,
        credited_window_tokens: Optional[Mapping[str, int]] = None,
        req=None,
        is_chunked: bool = False,
    ) -> bool:
        # The window estimate reads the limit only through min(extend, limit),
        # and the extend is already cut to the admitted limit: keep ``chunk_limit``.
        return (
            super().can_allocate_prefill(
                paged_input=paged_input,
                extend_input_len=extend_input_len,
                max_new_tokens=max_new_tokens,
                chunk_limit=chunk_limit,
                state_slots=state_slots,
            )
            and self.swa_tokens(
                extend_input_len,
                max_new_tokens,
                chunk_limit=chunk_limit,
                window_host_hit_lengths=window_host_hit_lengths,
            )
            <= self.remaining_window_tokens
        )

    def reserve(
        self,
        extend_input_len: int,
        max_new_tokens: int,
        *,
        extra_tokens: int = 0,
        state_slots: int = 0,
        request_rows: int = 0,
        chunk_limit: int | None = None,
        is_chunked_continuation: bool = False,
        unfinished_input_len: int = 0,
        deferred_max_new_tokens: int = 0,
        admitted_chunk_limit: int | None = None,
        cached_tokens: int = 0,
        credited_window_tokens: Optional[Mapping[str, int]] = None,
        commit_unfinished: bool = False,
        raw_extend_input_len: int | None = None,
        req=None,
    ) -> None:
        # Charges only this chunk, already cut to the admitted limit; the
        # static estimate keeps ``chunk_limit`` (see `can_allocate_prefill`).
        # A committed rest goes whole to the FULL pool; a window pool, and the
        # total of a pure-SWA pool, take one more chunk's peak (`swa_tokens`).
        super().reserve(
            extend_input_len,
            max_new_tokens,
            extra_tokens=extra_tokens,
            state_slots=state_slots,
            unfinished_input_len=unfinished_input_len,
            deferred_max_new_tokens=deferred_max_new_tokens,
            commit_unfinished=commit_unfinished and not self.all_swa,
        )
        # A continuation already owns its ring slot.
        if not (self.req_ring and is_chunked_continuation):
            self.swa_offset += self.swa_tokens(
                self.ceil_paged_tokens(extend_input_len),
                max_new_tokens,
                chunk_limit=chunk_limit,
            )
        if commit_unfinished and not self.req_ring:
            window_rest = self.swa_tokens(
                self.ceil_paged_tokens(unfinished_input_len),
                deferred_max_new_tokens,
                chunk_limit=chunk_limit,
            )
            self.swa_offset += window_rest
            if self.all_swa:
                self.total_offset += window_rest


class ChainPrefillBudget(PrefillBudget):
    """The prefill budget of every unified chain: one admission rule.

    A request is charged its FULL tokens, each window's retained tail and its
    state slots (`request_demand`, shared with the memory clip), and admitted when
    the allocator's `admits` finds a layout for it plus the pending work.
    A chunked request is admitted whole and recommits its rest before other
    requests of the pass, so each chunk needs only the rows it writes now.
    """

    load_back_needs_full_tokens = True
    requires_final_shape_check = True
    admits_whole_requests = True
    prices_by_demand = True
    # While one decision asks several questions of memory that does not change
    # between them (`_one_memory_state`), and the evictable credit it read.
    _one_state = False
    _held_evictable: Optional[Dict[str, int]] = None
    reprefill_tail_tokens: int = 0

    def __init__(self, allocator, tree_cache, *, num_mixed_decode_tokens: int = 0):
        super().__init__(
            allocator, tree_cache, num_mixed_decode_tokens=num_mixed_decode_tokens
        )
        self.has_state_slots = allocator.mamba_allocator is not None
        self.pending_state_slots = 0
        # The budget owns the projection. Shared rows can outlive a
        # request, and speculative decodes can finish out of order.
        self.projects_decodes = False
        self._projects = (
            not tree_cache.supports_prefix_sharing()
            and get_spec().speculative_algorithm is None
        )
        # Replace the exact decodes' share of total_offset with their peak.
        self._decodes: List[DecodingRequest] = []
        self._decode_charge = 0.0
        # Every runner can cross a page boundary on the same step.
        self._decode_reserve = IGNORE_EOS_RESERVE_TOKENS + self.page_size - 1
        self._pd_slack: Optional[int] = None
        self._decode_rows = 0
        self._decode_headroom = max(1.0, envs.SGLANG_DECODE_PROJECTION_HEADROOM.get())
        # Requests mixed into this pass's prefill decode while its chunk runs,
        # so a request admitted now starts a token behind them.
        self._mixes_decodes = num_mixed_decode_tokens > 0
        self._peaks: Dict[tuple, float] = {}
        # Rows the admitted requests bind, each a unit of every request sub-pool.
        self.has_request_rows = bool(allocator.request_allocators)
        self.pending_request_rows = 0
        # (sub-pool, retained window) per window sub-pool.
        self.windows = tuple(
            (name, tree_cache.window_retain_size(name))
            for name in allocator.window_pool_names()
        )
        # When the scheduler retires window rows (`window_retirement`).
        self.retirement = window_retirement(
            shares_prefixes=tree_cache.supports_prefix_sharing()
        )
        # The window decode keeps behind the latest state checkpoint.
        self.checkpoint_interval = tree_cache.window_checkpoint_interval()
        # Trailing tokens excluded from prefix matching that retirement keeps
        # a full window behind (`retire_window_rows`).
        self.reprefill_tail_tokens = tree_cache.window_reprefill_tail_tokens()
        # A mixed decode token writes one row in every window too.
        self.window_offsets = {
            name: num_mixed_decode_tokens for name, _ in self.windows
        }
        # The rows this pass's forward writes, without the commitments and
        # decode that come later (`current_offset` is the token sub-pool's).
        self.window_current_offsets = dict(self.window_offsets)
        # Request demands built in this pass, by `request_demand`'s arguments.
        self._demands: Dict[tuple, KVDemand] = {}
        # The allocator's answers in this pass, by question and memory state.
        self._answers: Dict[tuple, bool] = {}

    def _available_and_evictable(self):
        # Sub-pools share bytes, so no token count says whether a demand fits;
        # every question this budget answers prices a demand (`_fits`).
        raise TypeError(
            "a budget over a shared memory has no remaining token count; ask "
            "it whether a demand fits"
        )

    def request_demand(
        self,
        extend_input_len,
        max_new_tokens,
        *,
        purpose: DemandPurpose = DemandPurpose.ADMIT,
        decode=None,
        chunk_limit=None,
        host_hit_lengths: Optional[Mapping[str, int]] = None,
        state_slots=0,
        request_rows=0,
        extra_tokens=0,
        cached_tokens=0,
        held_window_tokens: Optional[Mapping[str, int]] = None,
        credited_window_tokens: Optional[Mapping[str, int]] = None,
    ) -> KVDemand:
        """What one request still needs over this pool's windows, built for
        ``purpose`` as every site builds it (`demand.demand_inputs`).

        A pass asks one request's demand at several checks (admission, its
        shape check, the chunk-limit searches of a request that waits); each
        distinct demand is built once per budget, which lives for one pass.
        A demand depends only on these arguments and the pool parameters fixed
        at construction, and its window map is read-only, so it is shared."""
        if decode is not None:
            purpose = DemandPurpose.ADMIT_EXACT
            max_new_tokens = decode[0].tokens_left
        key = (
            purpose,
            extend_input_len,
            max_new_tokens,
            chunk_limit,
            tuple(sorted(host_hit_lengths.items())) if host_hit_lengths else (),
            state_slots,
            request_rows if self.has_request_rows else 0,
            extra_tokens,
            cached_tokens,
            tuple(sorted(held_window_tokens.items())) if held_window_tokens else (),
            (
                None
                if credited_window_tokens is None
                else tuple(sorted(credited_window_tokens.items()))
            ),
        )
        demand = self._demands.get(key)
        if demand is None:
            demand = demand_inputs(
                purpose,
                extend_input_len,
                max_new_tokens,
                windows=dict(self.windows),
                page_size=self.page_size,
                chunk_limit=chunk_limit,
                prefill_retire_lag=self.retirement.prefill_retire_lag,
                decode_retire_lag=self.retirement.decode_retire_lag,
                eviction_interval=self.retirement.eviction_interval,
                checkpoint_interval=self.checkpoint_interval,
                reprefill_tail_tokens=self.reprefill_tail_tokens,
                state_slots=state_slots,
                request_rows=request_rows if self.has_request_rows else 0,
                cached_tokens=cached_tokens,
                host_hit_lengths=host_hit_lengths,
                extra_tokens=extra_tokens,
                held_window_tokens=held_window_tokens,
                credited_window_tokens=credited_window_tokens,
                shares_prefixes=self.retirement.shares_prefixes,
            ).demand()
            demand = msgspec.structs.replace(
                demand, window_tokens=MappingProxyType(demand.window_tokens)
            )
            self._demands[key] = demand
        return demand

    def window_tokens(
        self,
        extend_input_len,
        max_new_tokens,
        *,
        purpose: DemandPurpose = DemandPurpose.ADMIT,
        chunk_limit=None,
        host_hit_lengths: Optional[Mapping[str, int]] = None,
        cached_tokens=0,
    ):
        """The tokens one request reserves in each window sub-pool; host hits
        are given per window sub-pool."""
        return dict(
            self.request_demand(
                extend_input_len,
                max_new_tokens,
                purpose=purpose,
                chunk_limit=chunk_limit,
                host_hit_lengths=host_hit_lengths,
                cached_tokens=cached_tokens,
            ).window_tokens
        )

    def request_state_slots(self, req) -> int:
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

        # A chain is unified memory: its storage is the pool's own.
        return kv_storage_of(None, self.allocator).pending_state_slots(req)

    def request_held_state_slots(self, req) -> int:
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

        return kv_storage_of(None, self.allocator).held_state_slots(req)

    def request_rows(self, req) -> int:
        """Request rows ``req`` binds when admitted: one unless it holds one."""
        return int(self.has_request_rows and req.kv.req_pool_idx is None)

    def _others_hold_memory(self, req) -> bool:
        """Whether anything but ``req`` holds memory it gives back when it ends;
        asked of memory, since the running batch misses PD sends and microbatches."""
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

        return kv_storage_of(None, self.allocator).others_hold_rows(req)

    def _waiting_frees_memory(self) -> bool:
        """Whether memory comes back to a request that waits: admitted work, a
        forward or host copy in flight, or a row other work holds (not a parked row)."""
        if (
            self.total_offset > 0
            or self.pending_state_slots > 0
            or self.pending_request_rows > 0
        ):
            return True
        steps = self.allocator.forward_steps
        if steps is not None and steps.in_flight():
            return True
        if self.tree_cache.transfers_in_flight():
            return True
        return self._others_hold_memory(None)

    def _refuse(self) -> tuple[bool, None]:
        """Refuse a request no chunk of which fits now: it waits while waiting
        frees memory, and is unschedulable when nothing will."""
        self.unschedulable = not self._waiting_frees_memory()
        return False, None

    def _no_window_tokens(self) -> Dict[str, int]:
        return {name: 0 for name, _ in self.windows}

    def _fits(
        self,
        full_tokens,
        window_tokens,
        state_slots=0,
        request_rows=0,
        *,
        empty_pool=False,
        now=False,
        decode=None,
    ):
        """Whether the pending work plus this demand is admitted (the demand alone
        with ``empty_pool``); with ``now``, pending is only this pass's forward rows.
        Otherwise the exact-length decodes held, and ``decode`` (`_candidate`) when
        the demand's request decodes an exact length, are projected
        (`_pending_full`)."""
        if empty_pool:
            full_pendings = (0,)
            window_pending, state_pending, rows_pending = None, 0, 0
        elif now:
            full_pendings = (self.current_offset,)
            window_pending = self.window_current_offsets
            state_pending = self.pending_state_slots
            rows_pending = self.pending_request_rows
        else:
            # Charging every exact-length decode at once bounds the projection
            # from above: what the bound admits, the projection admits.
            full_pendings = (
                (self._pending_full(decode, exact=exact) for exact in (False, True))
                if decode is not None or self._decodes
                else (self.total_offset,)
            )
            window_pending = self.window_offsets
            state_pending = self.pending_state_slots
            rows_pending = self.pending_request_rows
        evictable = None if empty_pool else self._evictable()
        for full_pending in full_pendings:
            demand = KVDemand(
                full_tokens + full_pending,
                {
                    name: window_tokens[name]
                    + (window_pending[name] if window_pending else 0)
                    for name, _ in self.windows
                },
                state_slots + state_pending,
                request_rows + rows_pending,
            )
            # The allocator's answer depends only on the question and its pricing
            # key (`ChainAllocator.pricing_key`), so it is priced once per memory
            # state.
            key = (
                demand.full_tokens,
                tuple(demand.window_tokens.values()),
                demand.state_slots,
                demand.request_rows,
                # None for the empty pool.
                None if evictable is None else tuple(evictable.items()),
                self.allocator.pricing_key(),
            )
            fits = self._answers.get(key)
            if fits is None:
                fits = self.allocator.admits(
                    demand, evictable=evictable, empty_pool=empty_pool
                )
                self._answers[key] = fits
            if fits:
                return True
        return False

    def _evictable(self) -> Dict[str, int]:
        if not self._one_state:
            return evictable_by_sub_pool(self.tree_cache, self.allocator)
        if self._held_evictable is None:
            self._held_evictable = evictable_by_sub_pool(
                self.tree_cache, self.allocator
            )
        return self._held_evictable

    def _one_memory_state(self, decide, *args, **kwargs):
        """``decide(*args, **kwargs)``, whose questions all see one memory
        state: the evictable credit is read once for them."""
        if self._one_state:
            return decide(*args, **kwargs)
        self._one_state = True
        try:
            return decide(*args, **kwargs)
        finally:
            self._one_state = False
            self._held_evictable = None

    def admits(self, demand: KVDemand, *, req=None) -> bool:
        # A pending hold could mask a negative candidate after addition.
        demand.checked(self.allocator.window_pool_names())
        return self._admits(demand, decode=self._pending_decode(req, demand))

    def _pending_decode(self, req, demand: KVDemand):
        """A handoff or resume may start late. Keep the entire take upfront."""
        if not self._decodes or req is None:
            return None
        fill = len(req.origin_input_ids) + max(0, len(req.output_ids) - 1)
        charge = max(0, demand.full_tokens - self.ceil_paged_tokens(fill))
        return self._candidate(req, decoding=False, held_rows=0, charge=charge)

    def _admits(self, demand: KVDemand, **kwargs) -> bool:
        return self._fits(
            demand.full_tokens,
            demand.window_tokens,
            demand.state_slots,
            demand.request_rows,
            **kwargs,
        )

    def _candidate(
        self, req, *, decoding: bool, partial=False, held_rows=None, charge=None
    ) -> Optional[Tuple[DecodingRequest, float]]:
        """Pair a projected decode with the rows already in its demand."""
        if req is None or not (self._projects and decodes_exact_length(req)):
            return None
        tokens_left = req.sampling_params.max_new_tokens - len(req.output_ids)
        if tokens_left <= 0 or req.finished():
            return None
        if held_rows is None:
            held_rows = len(req.origin_input_ids) + len(req.output_ids)
        request = DecodingRequest(
            tokens_left,
            held_rows,
            # A session may keep a finished turn's rows.
            decoding=decoding and req.session is None,
        )
        if charge is None:
            # Prefill's rounding page covers both the allocation lead and
            # the padding. A partial chunk's shape excludes future decode.
            charge = (0 if partial else tokens_left) + self.page_size
        return request, charge

    def _hold_decode(self, req, *, decoding: bool, **pricing) -> None:
        """Record the decode of ``req`` that `total_offset` holds (`_candidate`)."""
        decode = self._candidate(req, decoding=decoding, **pricing)
        self._record_decode(decode)

    def _record_decode(self, decode) -> None:
        if decode is None:
            return
        request, charge = decode
        # Reuse the candidate's peak after committing it.
        peak = self._peaks.get((request, len(self._decodes)))
        self._decodes.append(request)
        self._decode_charge += charge
        self._decode_rows += request.tokens_left + self._decode_reserve
        if peak is not None:
            self._peaks[(None, len(self._decodes))] = peak

    def _pending_full(self, decode, *, exact: bool) -> float:
        """Replace the held and candidate decode charges with their peak.

        The simultaneous bound avoids sorting when everything fits. The
        exact peak can exceed clipped running estimates. Window rows keep
        their full retirement bounds because they can peak between finishes.
        """
        if not self._projects or (decode is None and not self._decodes):
            return self.total_offset
        charge, rows = self._decode_charge, self._decode_rows
        if decode is not None:
            request, own = decode
            charge += own
            rows += request.tokens_left + self._decode_reserve
        if exact:
            key = (None if decode is None else request, len(self._decodes))
            peak = self._peaks.get(key)
            if peak is None:
                requests = (
                    self._decodes if decode is None else [*self._decodes, request]
                )
                peak = DecodeProjection(
                    requests,
                    paged_input=0,
                    reserve_tokens=self._decode_reserve,
                ).peak_tokens()
                self._peaks[key] = peak
            rows = peak
        if self._pd_slack is not None:
            # Only PD holds uncapped, page-rounded endpoints. They also
            # bound the peak. Keep the survivor floor and all later takes.
            rows = min(rows, charge)
            saving = min(self._pd_slack, charge - self._decode_headroom * rows)
            return self.total_offset - saving
        # Headroom protects concurrent work. A lone prefill must be able
        # to run up to the physical limit returned by the memory ceiling.
        headroom = self._decode_headroom if self._decodes or self.total_offset else 1.0
        return self.total_offset - charge + headroom * rows

    @property
    def remaining_window_tokens(self):
        return self._available_and_evictable()

    def largest_chunk_tokens(
        self, max_tokens: int, *, now: bool = False, granule: int = 1
    ) -> int:
        """The most tokens, up to ``max_tokens`` and on ``granule``, a chunk with no
        cached prefix or decode can run beside pending work (and this pass's
        writes, with ``now``)."""
        return self._chunk_cap(
            max_chunk_tokens=max_tokens,
            chunk_limit=None,
            host_hit_lengths=None,
            state_slots=0,
            now=now,
            granule=granule,
        )

    def largest_block_tokens(
        self,
        max_tokens: int,
        *,
        prefix_tokens: int,
        extra_tokens: int = 0,
        now: bool = False,
        granule: int = 1,
    ) -> int:
        """The most tokens, up to ``max_tokens`` and on ``granule``, a block that
        extends ``prefix_tokens`` held rows can run beside pending work (and
        this pass's writes, with ``now``): it takes exactly the pages past those
        the prefix fills, in the token sub-pool and every window."""
        page = self.page_size

        def fits(tokens):
            pages_end = -(-(prefix_tokens + tokens) // page) * page
            rows = pages_end - -(-prefix_tokens // page) * page + extra_tokens
            return self._admits(KVDemand.same_tokens(self.allocator, rows), now=now)

        return largest_fitting_chunk(fits, max_tokens, granule)

    def has_capacity(self) -> bool:
        return self._fits(0, self._no_window_tokens())

    def state_slots_fit(self, state_slots: int) -> bool:
        return not self.has_state_slots or self._fits(
            0, self._no_window_tokens(), state_slots
        )

    def state_slots_exhausted(self) -> bool:
        return not self.state_slots_fit(1)

    def admits_more(self) -> bool:
        return self._one_memory_state(super().admits_more)

    def check_prefill(self, **request) -> tuple[bool, int | None]:
        return self._one_memory_state(self._check_prefill, **request)

    def _check_prefill(
        self,
        *,
        extend_input_len: int,
        total_tokens: int,
        max_new_tokens: int,
        input_tokens: int,
        chunk_limit: int | None,
        window_host_hit_lengths: Optional[Mapping[str, int]] = None,
        state_slots: int = 0,
        request_rows: int = 0,
        chunk_align: int | None = None,
        host_hit_tokens: int = 0,
        held_state_slots: int = 0,
        decode_projection: Optional[DecodeProjection] = None,
        credited_window_tokens: Optional[Mapping[str, int]] = None,
        req=None,
    ) -> tuple[bool, int | None]:
        """Admit the whole request if it fits; otherwise, with chunking, at the
        largest chunk limit at which all of it fits an empty pool, if it fits now.

        Transient pressure waits (a chunk cut to what is free now starves running
        decodes); when nothing will give memory back, the largest limit that fits
        now is taken, or the request is refused as `unschedulable`. The returned
        limit is what `can_allocate_prefill` and `reserve` price at, and lies on
        the truncation grid (``chunk_align``), so it never cuts an empty chunk.
        The empty-pool check counts the ``held_state_slots`` the request already
        holds, or it would wait on its own memory forever. An exact-length
        ``req`` is admitted on the projection of the exact-length decodes
        (`_pending_full`); ``decode_projection`` is the static budgets' and is
        never given here (`projects_decodes`)."""
        self.unschedulable = False
        host_hits = dict(window_host_hit_lengths or {})
        granule = chunk_granule(self.page_size, chunk_align)
        # Host-hit rows are charged page-ceiled with the extend, as the shape
        # check's ``paged_input`` charges them, so whatever is admitted passes it.
        host_rows = self.ceil_paged_tokens(
            extend_input_len + host_hit_tokens
        ) - self.ceil_paged_tokens(extend_input_len)
        extra_tokens = (
            total_tokens
            - extend_input_len
            - host_hit_tokens
            + host_rows
            - max_new_tokens
            - self.page_size
        )
        cached_tokens = input_tokens - extend_input_len

        def demand_at(limit, decode):
            return self.request_demand(
                extend_input_len,
                max_new_tokens,
                decode=decode,
                chunk_limit=limit,
                host_hit_lengths=host_hits,
                state_slots=state_slots,
                request_rows=request_rows,
                extra_tokens=extra_tokens,
                cached_tokens=cached_tokens,
                credited_window_tokens=credited_window_tokens,
            )

        def decode_at(limit):
            # A request cut into chunks starts decoding passes later.
            return self._candidate(
                req,
                decoding=not self._mixes_decodes
                and (
                    limit is None or self.ceil_paged_tokens(extend_input_len) <= limit
                ),
            )

        def admits_at(limit):
            decode = decode_at(limit)
            return self._admits(demand_at(limit, decode), decode=decode)

        def whole_request_at(limit):
            # The rows a host hit restores are prompt rows here.
            return self.request_demand(
                input_tokens,
                max_new_tokens,
                decode=decode_at(limit),
                chunk_limit=limit,
                state_slots=state_slots + held_state_slots,
                request_rows=request_rows,
                extra_tokens=extra_tokens - host_rows,
            )

        if admits_at(chunk_limit):
            return True, chunk_limit
        if chunk_limit is None:
            return self._refuse()
        ceiling = (
            chunk_limit
            if self._admits(whole_request_at(chunk_limit), empty_pool=True)
            else self._whole_request_chunk_limit(
                whole_request_at, chunk_limit, empty_pool=True, granule=granule
            )
        )
        if ceiling:
            if ceiling < chunk_limit and admits_at(ceiling):
                return True, ceiling
            # Transient pressure waits while something will give memory back;
            # otherwise take the largest limit at which all of it fits now.
            if self._waiting_frees_memory():
                return False, None
            limit = largest_fitting_chunk(admits_at, ceiling, granule)
            return (True, limit) if limit else self._refuse()
        # No chunk lets all of it fit an empty pool (the clip prices no host
        # hit): take the largest chunk that fits now, at the caller's charge.
        cap = self._chunk_cap(
            max_chunk_tokens=min(chunk_limit, max(0, extend_input_len - 1)),
            chunk_limit=chunk_limit,
            host_hit_lengths=host_hits,
            state_slots=state_slots,
            request_rows=request_rows,
            extra_tokens=extra_tokens,
            granule=granule,
        )
        return (True, min(chunk_limit, cap)) if cap > 0 else self._refuse()

    def _whole_request_chunk_limit(
        self, demand_at, chunk_limit, *, empty_pool=False, granule=None
    ):
        """The largest chunk limit on ``granule`` (a page by default), at
        most ``chunk_limit``, at which the whole request
        (``demand_at(limit)``) is admitted now (or in an empty pool)."""
        return largest_fitting_chunk(
            lambda limit: self._admits(demand_at(limit), empty_pool=empty_pool),
            chunk_limit,
            granule or self.page_size,
        )

    def _chunk_fits(
        self,
        tokens,
        headroom,
        *,
        chunk_limit,
        host_hit_lengths,
        state_slots,
        request_rows=0,
        extra_tokens=0,
        empty_pool=False,
        now=False,
    ):
        # A chunk alone: it spans no more than its chunk, so it keeps no
        # window beside the next one.
        return self._admits(
            self.request_demand(
                tokens,
                headroom,
                chunk_limit=chunk_limit,
                host_hit_lengths=host_hit_lengths,
                state_slots=state_slots,
                request_rows=request_rows,
                extra_tokens=extra_tokens,
            ),
            empty_pool=empty_pool,
            now=now,
        )

    def _chunk_cap(
        self,
        *,
        max_chunk_tokens,
        chunk_limit,
        host_hit_lengths,
        state_slots,
        request_rows=0,
        extra_tokens=0,
        now=False,
        granule=None,
    ):
        """The largest chunk on ``granule`` (a page by default), without
        decode headroom, the budget admits (with ``now``, whose rows are
        there now)."""
        return largest_fitting_chunk(
            lambda tokens: self._chunk_fits(
                tokens,
                0,
                chunk_limit=chunk_limit,
                host_hit_lengths=host_hit_lengths,
                state_slots=state_slots,
                request_rows=request_rows,
                extra_tokens=extra_tokens,
                now=now,
            ),
            max_chunk_tokens,
            granule or self.page_size,
        )

    def available_chunk_tokens(self, chunk_limit: int) -> int | None:
        return chunk_limit if chunk_limit > 0 else None

    def fit_chunk(self, req, **chunk) -> int | None:
        return self._one_memory_state(self._fit_chunk, req, **chunk)

    def _fit_chunk(
        self,
        req,
        *,
        extend_input_len: int,
        max_new_tokens: int,
        chunk_limit: int,
        state_slots: int = 0,
        request_rows: int = 0,
        chunk_align: int | None = None,
    ) -> int | None:
        """The next chunk of the admitted chunked request ``req``: it needs only
        the rows it writes now. Without them it waits while others hold rows,
        else shrinks onto the truncation grid, so a lone request always finishes."""
        candidate = min(extend_input_len, chunk_limit)
        fits = dict(
            chunk_limit=chunk_limit,
            host_hit_lengths=None,
            state_slots=state_slots,
            request_rows=request_rows,
            now=True,
        )
        if self._chunk_fits(candidate, 0, **fits):
            return chunk_limit
        if self._others_hold_memory(req):
            return None
        cap = self._chunk_cap(
            max_chunk_tokens=candidate,
            granule=chunk_granule(self.page_size, chunk_align),
            **fits,
        )
        return min(chunk_limit, cap) if cap else None

    def can_allocate_prefill(
        self,
        *,
        paged_input: int,
        extend_input_len: int,
        max_new_tokens: int,
        chunk_limit: int | None,
        state_slots: int = 0,
        request_rows: int = 0,
        window_host_hit_lengths: Optional[Mapping[str, int]] = None,
        admitted_chunk_limit: int | None = None,
        cached_tokens: int = 0,
        credited_window_tokens: Optional[Mapping[str, int]] = None,
        req=None,
        is_chunked: bool = False,
    ) -> bool:
        """Whether the selected shape fits, priced at ``admitted_chunk_limit`` as
        admission priced it, with ``paged_input`` as the token sub-pool's charge;
        an exact-length ``req`` on the projection, as `check_prefill` admitted it.
        Only a partial chunk excludes decode from its shape. A whole
        prefill can have a zero estimate and still decode to a fixed length."""
        decode = self._candidate(
            req,
            decoding=not self._mixes_decodes and not is_chunked,
            partial=is_chunked,
        )
        return self._admits(
            self.request_demand(
                extend_input_len,
                max_new_tokens,
                decode=None if is_chunked else decode,
                chunk_limit=(
                    chunk_limit
                    if admitted_chunk_limit is None
                    else admitted_chunk_limit
                ),
                host_hit_lengths=dict(window_host_hit_lengths or {}),
                state_slots=state_slots,
                request_rows=request_rows,
                extra_tokens=paged_input
                - self.ceil_paged_tokens(extend_input_len)
                - self.page_size,
                cached_tokens=cached_tokens,
                credited_window_tokens=credited_window_tokens,
            ),
            decode=decode,
        )

    def reserve(
        self,
        extend_input_len: int,
        max_new_tokens: int,
        *,
        extra_tokens: int = 0,
        state_slots: int = 0,
        request_rows: int = 0,
        chunk_limit: int | None = None,
        is_chunked_continuation: bool = False,
        unfinished_input_len: int = 0,
        deferred_max_new_tokens: int = 0,
        admitted_chunk_limit: int | None = None,
        cached_tokens: int = 0,
        credited_window_tokens: Optional[Mapping[str, int]] = None,
        commit_unfinished: bool = False,
        raw_extend_input_len: int | None = None,
        req=None,
    ) -> None:
        """Charge an admitted chunk now and commit its whole request (the rest of
        the prompt and its decode stay pending), priced as admission priced it;
        ``commit_unfinished`` changes nothing here. The decode of an
        exact-length ``req`` is projected in later checks (`_pending_full`)."""
        if admitted_chunk_limit is not None:
            chunk_limit = admitted_chunk_limit
        extend_input_len = self.ceil_paged_tokens(extend_input_len)
        if raw_extend_input_len is None:
            raw_extend_input_len = extend_input_len
        # Price on admission's unrounded length: a rounded one counts a prompt
        # page the tree never locks. `extra_tokens` keeps the page-ceiled charge.
        prompt_tokens = raw_extend_input_len + unfinished_input_len
        decode = self._candidate(
            req,
            decoding=not self._mixes_decodes and not unfinished_input_len,
        )
        committed = self.request_demand(
            prompt_tokens,
            max_new_tokens + deferred_max_new_tokens,
            decode=decode,
            chunk_limit=chunk_limit,
            extra_tokens=extra_tokens
            + extend_input_len
            + self.ceil_paged_tokens(unfinished_input_len)
            - self.ceil_paged_tokens(prompt_tokens),
            cached_tokens=cached_tokens,
            credited_window_tokens=credited_window_tokens,
        )
        now = self.request_demand(
            extend_input_len,
            0,
            chunk_limit=chunk_limit,
            extra_tokens=extra_tokens,
        )
        self.total_offset += committed.full_tokens
        self._record_decode(decode)
        self.current_offset += now.full_tokens
        self.pending_state_slots += state_slots
        self.pending_request_rows += request_rows if self.has_request_rows else 0
        for name, _ in self.windows:
            self.window_offsets[name] += committed.window_tokens[name]
            self.window_current_offsets[name] += now.window_tokens[name]

    def _decode_target(self, req, limit: int) -> KVDemand:
        return self.request_demand(
            len(req.origin_input_ids), limit, purpose=DemandPurpose.DECODE_PREALLOC
        )

    def decode_reservation(self, req, take: KVDemand, prefix_len: int = 0) -> KVDemand:
        """The take and future decode together. Only the device prefix is paid."""
        limit = req.sampling_params.max_new_tokens
        if limit <= max(1, len(req.output_ids)):
            return take
        target = self._decode_target(req, limit)
        return KVDemand(
            target.full_tokens - prefix_len,
            target.window_tokens,
            take.state_slots,
            take.request_rows,
        )

    def reserve_decode(self, req) -> None:
        """A transfer, waiting or just admitted request already owns its take."""
        limit = req.sampling_params.max_new_tokens
        if limit <= max(1, len(req.output_ids)):
            return
        target = self._decode_target(req, limit)
        allocated = self.ceil_paged_tokens(req.kv.kv_allocated_len)
        growth = max(0, target.full_tokens - allocated)
        self.total_offset += growth
        if self._decodes:
            self._hold_decode(req, decoding=False, held_rows=0, charge=growth)
        for name, tokens in target.window_tokens.items():
            held = allocated - req.kv.get_evicted_seqlen(name)
            self.window_offsets[name] += max(0, tokens - held)

    def reserve_running_decode(self, reqs, ratio: Optional[float]) -> None:
        """Estimate retractable growth and keep enough for any one survivor."""
        floor = 0
        window_floor = self._no_window_tokens()
        released = 0
        released_windows = self._no_window_tokens()
        for req in reqs:
            params = req.sampling_params
            limit = params.max_new_tokens
            produced = max(1, len(req.output_ids))
            if limit <= produced:
                continue
            target = self._decode_target(req, limit)
            estimate = target
            if ratio is not None and not params.ignore_eos:
                remaining = decode_estimate_tokens(limit - produced)
                predicted = max(
                    params.min_new_tokens, produced + math.ceil(remaining * ratio)
                )
                if predicted < limit:
                    estimate = self._decode_target(req, predicted)

            kv = req.kv
            allocated = self.ceil_paged_tokens(kv.kv_allocated_len)
            private = max(0, allocated - kv.cache_protected_len)
            released += private
            floor = max(floor, target.full_tokens - allocated + private)
            growth = max(0, estimate.full_tokens - allocated)
            self.total_offset += growth
            self._hold_decode(req, decoding=True, held_rows=private, charge=growth)
            for name, tokens in target.window_tokens.items():
                # Only unshared tails use this pricing. Retired pages are gone.
                held = allocated - kv.get_evicted_seqlen(name)
                released_windows[name] += held
                window_floor[name] = max(window_floor[name], tokens)
                self.window_offsets[name] += max(0, estimate.window_tokens[name] - held)
        self._pd_slack = max(0, self.total_offset - max(0, floor - released))
        self.hold_at_least(
            floor - released,
            {
                name: tokens - released_windows[name]
                for name, tokens in window_floor.items()
            },
        )

    def reserve_restore(self, full_tokens: int) -> None:
        # The preallocated length includes the gap a host restore still owes.
        self.total_offset += full_tokens

    def reserve_retracted(self, req, demand: KVDemand) -> None:
        self._record_decode(self._pending_decode(req, demand))
        self.total_offset += demand.full_tokens
        for name, tokens in demand.window_tokens.items():
            self.window_offsets[name] += tokens
        self.pending_state_slots += demand.state_slots
        self.pending_request_rows += demand.request_rows

    def hold_at_least(self, full_tokens: int, window_tokens: Mapping[str, int]) -> None:
        for name in window_tokens:
            if name not in self.window_offsets:
                raise KeyError(name)
        self.total_offset = max(self.total_offset, full_tokens)
        for name, tokens in window_tokens.items():
            self.window_offsets[name] = max(self.window_offsets[name], tokens)

    def reserve_running(self, reqs, max_new_tokens: Sequence[float]) -> None:
        """Commit what the running requests ``reqs`` may still add as they
        decode ``max_new_tokens`` more each, and project the exact-length ones
        (`_pending_full`)."""
        super().reserve_running(reqs, max_new_tokens)
        for req, tokens in zip(reqs, max_new_tokens):
            self._hold_decode(
                req,
                decoding=True,
                charge=tokens,
                held_rows=req.kv.kv_allocated_len,
            )

    def reserve_running_windows(self, reqs, max_new_tokens: Sequence[float]) -> None:
        """Commit to each window what the running requests ``reqs`` may still
        add to it, decoding ``max_new_tokens`` more each (`DemandPurpose.RUNNING`);
        this pass's forward rows are unchanged."""
        if not self.windows:
            return
        pricing = self.running_window_pricing()
        clip = envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.get()
        # With mixed chunked prefill, `__init__` already counts the row this
        # request decodes in this pass (`num_mixed_decode_tokens`), and the
        # growth counts it again: one row per mixed decode in each window.
        # Accepted, as the token sub-pool counts it twice alike: `total_offset`
        # takes both the mixed decode tokens and each running request's
        # estimated decode.
        for req, new_tokens in zip(reqs, max_new_tokens):
            if new_tokens >= clip:
                new_tokens = (
                    req.sampling_params.max_new_tokens - len(req.output_ids)
                    if self._projects and decodes_exact_length(req)
                    else clip
                )
            pricing.add_window_tokens(
                self.window_offsets,
                new_tokens,
                self._retiring_window_rows(req),
            )

    def running_window_pricing(self) -> RunningWindowPricing:
        """The window bound of a running request in this pool
        (`DemandPurpose.RUNNING`), with its request-independent terms."""
        return running_window_pricing(
            self.windows,
            page_size=self.page_size,
            eviction_interval=self.retirement.eviction_interval,
            checkpoint_interval=self.checkpoint_interval,
            decode_retire_lag=self.retirement.decode_retire_lag,
            reprefill_tail_tokens=self.reprefill_tail_tokens,
            shares_prefixes=self.retirement.shares_prefixes,
        )

    def _retiring_window_rows(self, req) -> Dict[str, int]:
        """The rows running request ``req`` holds in each window that its
        decode's retirement slides over: past those it may not free
        (`window_dead_lo`) and those the window retired (its own cursor)."""
        # None before its first decode step, which retires nothing
        # (`ScheduleBatch.maybe_evict_swa`); under overlap its prefill may still
        # run, and a prefix-sharing tree takes that prompt once it is done.
        if req.decode_batch_idx == 0:
            return {}
        kv = req.kv
        dead_lo = kv.window_dead_lo(self.page_size)
        return {
            name: max(
                0, kv.kv_allocated_len - max(dead_lo, kv.get_evicted_seqlen(name))
            )
            for name, _ in self.windows
        }

    def _load_back_demand(
        self,
        *,
        full_tokens: int,
        extend_input_len: int,
        max_new_tokens: int,
        chunk_limit: int | None,
        window_host_hit_lengths: Optional[Mapping[str, int]] = None,
        state_slots: int = 0,
        request_rows: int = 0,
    ):
        # H2D pins the restored rows. Realize the selected budget while the
        # chain can still be compacted, including pending prefill/decode demand.
        full_tokens = int(self.ceil_paged_tokens(full_tokens + self.total_offset))
        windows = {
            name: int(self.ceil_paged_tokens(tokens + self.window_offsets[name]))
            for name, tokens in self.window_tokens(
                extend_input_len,
                max_new_tokens,
                purpose=DemandPurpose.LOAD_BACK,
                chunk_limit=chunk_limit,
                host_hit_lengths=dict(window_host_hit_lengths or {}),
            ).items()
        }
        return KVDemand(
            full_tokens,
            windows,
            state_slots + self.pending_state_slots if self.has_state_slots else 0,
            request_rows + self.pending_request_rows if self.has_request_rows else 0,
        )

    def prepare_load_back(self, **kwargs) -> bool:
        return (
            reclaim_for_load_back(
                self.tree_cache, self.allocator, self._load_back_demand(**kwargs)
            )
            is None
        )

    def load_back_scope(self, **kwargs):
        return self.allocator.scoped_physical_takes(self._load_back_demand(**kwargs))
