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

from contextlib import contextmanager, nullcontext
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Dict,
    Hashable,
    Iterable,
    Iterator,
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
from sglang.srt.mem_cache.allocation import retire_window
from sglang.srt.mem_cache.allocator.swa import is_swa_req_ring
from sglang.srt.mem_cache.base_prefix_cache import evictable_by_sub_pool
from sglang.srt.mem_cache.capacity import reclaim_for_load_back
from sglang.srt.mem_cache.kv.alloc.demand import (
    DemandPurpose,
    KVDemand,
    PrefillCost,
    PrefillWrite,
    RunningWindowPricing,
    chunk_granule,
    demand_inputs,
    largest_fitting_chunk,
    running_window_pricing,
    window_retirement,
)
from sglang.srt.mem_cache.kv.state_storage import StateStorage

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.prefill_match import MatchScope
    from sglang.srt.session.streaming_session import SessionMatch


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


class RunningRelease(msgspec.Struct, frozen=True):
    """What preempting running requests gives back to a prefill pass: their
    reserved decode and window growth, state slots and request rows. KV rows
    are not counted: another request may still lock them."""

    tokens: float = 0
    window_tokens: Mapping[str, int] = msgspec.field(default_factory=dict)
    state_slots: int = 0
    request_rows: int = 0

    def __add__(self, other: "RunningRelease") -> "RunningRelease":
        window_tokens = dict(self.window_tokens)
        for name, tokens in other.window_tokens.items():
            window_tokens[name] = window_tokens.get(name, 0) + tokens
        return RunningRelease(
            tokens=self.tokens + other.tokens,
            window_tokens=window_tokens,
            state_slots=self.state_slots + other.state_slots,
            request_rows=self.request_rows + other.request_rows,
        )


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


class DecodeProjection(NamedTuple):
    """Every request in ``requests`` with tokens left, the candidate included,
    decodes to its end with ``reserve_tokens`` to spare, beside
    ``paged_input``; ``upfront_tokens`` (decodes not projected) are charged
    from the start. The peak is scaled by ``headroom``.

    Tokens only grow until a request finishes, so memory peaks just before a
    finish: checking each finish is exact. State slots stay constant while a
    request decodes; `state_slots_fit` covers them."""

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
            if r.tokens_left <= 0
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
            freed += r.private_tokens + released[i]
        return self.headroom * (self.upfront_tokens + peak)


def _single_window_tokens(
    window_host_hit_lengths: Optional[Mapping[str, int]],
) -> int:
    """Token count for a single window, independent of the pool name."""
    return max((window_host_hit_lengths or {}).values(), default=0)


_NO_WINDOWS = MappingProxyType({})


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
    # A fixed block reservation can leave no room for even the first page
    # of context. Only block admission treats this as a terminal refusal.
    block_unschedulable = False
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
        self._unified_cache = (
            tree_cache if isinstance(tree_cache, UnifiedRadixCache) else None
        )
        self._state = allocator.state
        # Fixed pools only need admission-time state-slot accounting when an
        # external linker can pin and defer releasing evicted state slots.
        self.has_state_slots = (
            isinstance(self._state, StateStorage)
            and self._unified_cache is not None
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
        # The running requests and their `reserve_running_requests` charges.
        self._running_reqs: Tuple[Sequence, Sequence[float]] = ((), ())
        self._running_tokens: Optional[Dict[int, float]] = None
        # Whether this pass released running requests (`release_running`).
        self._preempted = False

        self._pricing_match: Optional[MatchScope] = None
        self._total_window: Optional[str] = None

    @contextmanager
    def pricing_match(self, match: "MatchScope") -> Iterator[None]:
        """Price the candidate's tail through preemption and admission."""
        match.session_match.validate()
        previous, self._pricing_match = self._pricing_match, match
        try:
            yield
        finally:
            self._pricing_match = previous

    @property
    def _private_hit(self) -> Optional["SessionMatch"]:
        # A kept match has already returned its tail to the allocator.
        match = self._pricing_match
        return match.session_match if match is not None and not match.retained else None

    def remaining_for_preemption(self, req: "Req") -> float:
        """Price the row and its tail together, even before a retry rematches."""
        hit = self._private_hit
        assert hit is None or hit.req is req, "Cannot price a different request's tail"
        remaining = self.remaining_total
        kv = req.kv
        cut = req.session_cut
        if hit is None and cut is not None:
            slot = cut.resolve(self.tree_cache.session, req)
            if slot is not None:
                kv = slot.kv
                remaining += cut.returned_tokens(
                    slot, self.page_size, self._total_window
                )
        return remaining - self._slot_reserve(kv, len(req.full_untruncated_fill_ids))

    def _tail_credit(self, window: str | None = None) -> int:
        if self._private_hit is None:
            return 0
        return self._private_hit.returned_tokens(self.page_size, window)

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
        return global_available_size + evictable + self._tail_credit()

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

    def request_slot_reserve(
        self, req, *, extend_input_len: Optional[int] = None
    ) -> int:
        if extend_input_len is None:
            extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        return self._slot_reserve(req.kv, req.prefix_len + extend_input_len)

    def _slot_reserve(self, kv, prefill_tokens: int) -> int:
        return self.allocator.request_slot_reserve(
            has_req_pool_slot=kv.req_pool_idx is not None,
            prefill_tokens=prefill_tokens,
        )

    def state_slots_with_load_back(self, req) -> int:
        """Charge the request and its current restore. The cache allocates
        copy-on-write slots only when it saves a checkpoint."""
        if not self.has_state_slots:
            return 0
        slots = self.request_state_slots(req)
        if req.mamba_host_hit_length <= 0:
            return slots
        cache = self._unified_cache
        linker = cache.linker if cache is not None else None
        direct_hit = linker is not None and linker.has_hit(req.rid) is True
        # A direct linker load can write into the working slot already priced.
        shared = int(direct_hit and not req.kv.holds_mamba)
        return slots + req.mamba_host_hit_length - shared

    def defer_for_state_slots(self, req) -> None:
        cache = self._unified_cache
        if cache is not None and cache.buffer_pipeline is not None:
            cache.buffer_pipeline.defer_staged_admission(req, "mamba")

    def full_load_back_charge(self, req) -> int:
        """Price the actual FULL transfer while the selected match is pinned."""
        cache = self._unified_cache
        if (
            self.load_back_needs_full_tokens
            and cache is not None
            and cache.buffer_pipeline is None
            and not (cache.linker is not None and cache.linker.has_hit(req.rid))
        ):
            return cache.full_load_back_tokens(req.best_match_node)
        return req.host_hit_length

    def credited_window_tokens(self, req, prefix_len: int) -> Optional[Dict[str, int]]:
        """None credits the whole prefix in every window."""
        return None

    def prepare_block_for_pricing(self, req) -> None:
        """Apply any pre-allocation retirement before pricing a staged block."""

    def can_fit_block(self, req, *, width: int, check_current: bool = False) -> bool:
        """Whether a whole fresh write fits. Fixed pools check current rows
        directly. Shared pools can check them alongside committed demand."""
        return self._can_write_tokens(self.ceil_paged_tokens(width))

    def max_extend_tokens(self, req, *, limit: int) -> int:
        """Bound a splittable write. Fixed pools leave a page for continuation."""
        remaining = int(self.remaining_total)
        if remaining > 0:
            limit = min(limit, remaining)
        return max(0, min(limit, self._available_write_tokens() - self.page_size))

    def _can_write_tokens(self, need: int) -> bool:
        return self.remaining_current >= need

    def _available_write_tokens(self) -> int:
        return int(self.remaining_current)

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

    def _write_storage_tokens(self, write: PrefillWrite) -> int:
        if write.storage_tokens is not None:
            return write.storage_tokens
        return self.ceil_paged_tokens(write.extend_input_len)

    def price(self, write: PrefillWrite) -> PrefillCost:
        """Quote a fixed shape without changing the pass's reservations."""
        storage = self._write_storage_tokens(write)
        overhead = (
            self.page_size
            + write.extra_tokens
            + write.state_slots * self.state_slot_cost
        )
        step = KVDemand(storage + overhead, _NO_WINDOWS, write.state_slots)
        future = write.max_new_tokens
        if write.commit_unfinished:
            future += (
                self.ceil_paged_tokens(write.unfinished_input_len)
                + write.deferred_max_new_tokens
            )
        committed = (
            KVDemand(step.full_tokens + future, _NO_WINDOWS, write.state_slots)
            if future
            else step
        )
        required = step
        if write.checked_input_tokens is not None:
            required = KVDemand(
                write.checked_input_tokens + write.state_slots * self.state_slot_cost,
                _NO_WINDOWS,
                write.state_slots,
            )
        return PrefillCost(step=step, committed=committed, required=required)

    def can_allocate_prefill(self, cost: PrefillCost) -> bool:
        demand = cost.required
        return demand.full_tokens <= min(
            self.remaining_current, self.remaining_total
        ) and self.state_slots_fit(demand.state_slots)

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

    def reserve(self, cost: PrefillCost) -> None:
        """Apply the winning quote. No request or allocator reads here."""
        self.total_offset += cost.committed.full_tokens
        self.current_offset += cost.step.full_tokens
        self.pending_state_slots += cost.step.state_slots
        self.pending_request_rows += cost.step.request_rows

    def unreserve(self, cost: PrefillCost) -> None:
        self.total_offset -= cost.committed.full_tokens
        self.current_offset -= cost.step.full_tokens
        self.pending_state_slots -= cost.step.state_slots
        self.pending_request_rows -= cost.step.request_rows

    def _running_charges(self) -> Dict[int, float]:
        """The decode `reserve_running_requests` charged each running request, by id."""
        if self._running_tokens is None:
            reqs, max_new_tokens = self._running_reqs
            self._running_tokens = dict(zip(map(id, reqs), max_new_tokens))
        return self._running_tokens

    def block_release_pending(self) -> bool:
        """Whether a forward or cache transfer could release rows before a retry."""
        steps = self.allocator.forward_steps
        # A preemption's eviction can leave a host copy in flight that the check
        # before it did not see; its request does not wait for that.
        return (steps is not None and steps.in_flight()) or (
            not self._preempted and self.tree_cache.transfers_in_flight()
        )

    @contextmanager
    def reserve_decode_blocks(self, count: int, block_size: int):
        """Protect waiting decodes during admission, then let them use the space."""
        tokens = count * self.ceil_paged_tokens(block_size)
        self._adjust_decode_reserve(tokens)
        try:
            yield
        finally:
            self._adjust_decode_reserve(-tokens)

    def _adjust_decode_reserve(self, tokens: int) -> None:
        # A future block competes for total capacity but writes nothing now.
        self.total_offset += tokens

    def reserve_running_requests(self, reqs, max_new_tokens: Sequence[float]) -> None:
        """Commit what the running ``reqs`` may still add decoding ``max_new_tokens``
        more each, kept per request so a preemption gives back its charge."""
        self.total_offset += sum(max_new_tokens)
        self._running_reqs = (reqs, max_new_tokens)

    def release_running_requests(self, reqs, max_new_tokens: Sequence[float]) -> None:
        self.total_offset -= sum(max_new_tokens)

    def released_by(self, reqs: Iterable) -> RunningRelease:
        """What preempting the running ``reqs`` gives back; used by both the
        check (`crediting_release`) and the preemption (`release_running`)."""
        charges = self._running_charges()
        return RunningRelease(tokens=sum(charges.get(id(r), 0) for r in reqs))

    def release_running(self, reqs: Sequence) -> None:
        """Drop the charges of the preempted running ``reqs``."""
        self._drop_release(self.released_by(reqs))
        charges = self._running_charges()
        for req in reqs:
            charges.pop(id(req), None)

    def _drop_release(self, release: RunningRelease) -> None:
        # Releasing every charge must not leave float rounding below zero,
        # which `KVDemand` refuses.
        self.total_offset = max(0, self.total_offset - release.tokens)


class SWAPrefillBudget(PrefillBudget):
    """Separate FULL/SWA partitions, including per-request SWA rings."""

    def __init__(self, *args, all_swa=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.all_swa = all_swa
        if all_swa:
            from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool

            self._total_window = BaseSWAKVPool.WINDOW_SUB_POOL
        # The projection prices a pool that holds the whole prompt: the FULL
        # pool here, but a pure-SWA pool's total is its window.
        self.projects_decodes = not all_swa
        self.req_ring = is_swa_req_ring(self.allocator)
        self._locked_window_tokens = 0
        self._post_lock_window_evictable: int | None = None

    @contextmanager
    def lock_prefix(self, last_node):
        evictable_before = 0 if self.req_ring else self._window_evictable()
        prev_locked = self._locked_window_tokens
        prev_evictable = self._post_lock_window_evictable
        lock = self.tree_cache.lock(last_node)
        try:
            evictable_after = 0 if self.req_ring else self._window_evictable()
            self._locked_window_tokens = prev_locked + max(
                0, evictable_before - evictable_after
            )
            self._post_lock_window_evictable = (
                None if self.req_ring else evictable_after
            )
            yield
        finally:
            self._locked_window_tokens = prev_locked
            self._post_lock_window_evictable = prev_evictable
            self.tree_cache.unlock(lock)

    def _can_write_tokens(self, need: int) -> bool:
        return super()._can_write_tokens(need) and self.remaining_window_tokens >= need

    def _available_write_tokens(self) -> int:
        return min(super()._available_write_tokens(), int(self.remaining_window_tokens))

    def _adjust_decode_reserve(self, tokens: int) -> None:
        super()._adjust_decode_reserve(tokens)
        if not self.req_ring:
            self.swa_offset += tokens

    def _window_evictable(self) -> int:
        """Evictable tokens of the static pools' one window."""
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool

        name = BaseSWAKVPool.WINDOW_SUB_POOL
        return self.tree_cache.window_evictable_size(name) + self._tail_credit(name)

    def _available_and_evictable(self):
        if self.all_swa:
            global_swa_available_size = self.allocator.swa_available_size()
            if is_cp_sharded_padded():
                global_swa_available_size = from_cp_sharded(global_swa_available_size)
            return global_swa_available_size + self._window_evictable()
        global_full_available_size = self.allocator.full_available_size()
        if is_cp_sharded_padded():
            global_full_available_size = from_cp_sharded(global_full_available_size)
        return (
            global_full_available_size
            + self.tree_cache.full_evictable_size()
            + self._tail_credit()
        )

    def _remaining_window_tokens(self, evictable: int | None = None):
        if self.req_ring:
            evictable = 0
        elif evictable is None:
            evictable = self._window_evictable()
        global_swa_available_size = self.allocator.swa_available_size()
        if is_cp_sharded_padded():
            global_swa_available_size = from_cp_sharded(global_swa_available_size)
        return global_swa_available_size + evictable - self.swa_offset

    @property
    def remaining_window_tokens(self):
        return self._remaining_window_tokens()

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
            host_hit_length=_single_window_tokens(window_host_hit_lengths),
        )

    def _window_capacity(self) -> int:
        size = self.allocator.size_swa
        return from_cp_sharded(size) if is_cp_sharded_padded() else size

    def swa_never_fits(self, extend_input_len, max_new_tokens, **kwargs):
        needed = self.swa_tokens(extend_input_len, max_new_tokens, **kwargs)
        size_swa = self._window_capacity()
        if self.req_ring:
            return needed > size_swa
        return needed >= max(0, size_swa - self._locked_window_tokens)

    def _chunk_cap(
        self,
        max_new_tokens,
        window_host_hit_lengths=None,
        *,
        prefix_tokens=None,
        remaining_window_tokens=None,
    ):
        # Only the sliding window stays locked between chunks, so a smaller
        # chunk can bound the transient SWA footprint of a longer prompt.
        headroom = self.swa_tokens(
            0, max_new_tokens, window_host_hit_lengths=window_host_hit_lengths
        )
        if remaining_window_tokens is None:
            remaining_window_tokens = self.remaining_window_tokens
        cap = int(remaining_window_tokens) - headroom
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
    ) -> tuple[bool, int | None]:
        self.block_unschedulable = False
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
        post_lock_evictable = self._post_lock_window_evictable
        self._post_lock_window_evictable = None
        remaining = self._remaining_window_tokens(post_lock_evictable)
        fits = needed <= remaining if self.req_ring else needed < remaining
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
                remaining_window_tokens=remaining,
            )
            # A retry can change a match, release pages, or restore a
            # smaller host prefix. Only a fresh request at full capacity
            # has already seen the largest possible cut.
            self.block_unschedulable = (
                cap == 0
                and chunk_limit is not None
                and not self.req_ring
                and prefix_tokens == 0
                and not _single_window_tokens(window_host_hit_lengths)
                and remaining == self._window_capacity()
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

    def price(self, write: PrefillWrite) -> PrefillCost:
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool

        # A ring travels with the row. Other windows commit at most one
        # more chunk's peak, including in the total of a pure window pool.
        full = super().price(
            msgspec.structs.replace(write, commit_unfinished=False)
            if self.all_swa and write.commit_unfinished
            else write
        )
        storage = self._write_storage_tokens(write)
        window = (
            0
            if self.req_ring and write.is_chunked_continuation
            else self.swa_tokens(
                storage, write.max_new_tokens, chunk_limit=write.chunk_limit
            )
        )
        rest = 0
        if write.commit_unfinished and not self.req_ring:
            rest = self.swa_tokens(
                self.ceil_paged_tokens(write.unfinished_input_len),
                write.deferred_max_new_tokens,
                chunk_limit=write.chunk_limit,
            )
        check = self.swa_tokens(
            write.extend_input_len,
            write.max_new_tokens,
            chunk_limit=write.chunk_limit,
            window_host_hit_lengths=write.window_host_hit_lengths,
        )

        def with_window(demand, tokens, extra=0):
            return KVDemand(
                demand.full_tokens + extra,
                MappingProxyType({BaseSWAKVPool.WINDOW_SUB_POOL: tokens}),
                demand.state_slots,
            )

        return PrefillCost(
            step=with_window(full.step, window),
            committed=with_window(
                full.committed, window + rest, rest if self.all_swa else 0
            ),
            required=with_window(full.required, check),
        )

    def can_allocate_prefill(self, cost: PrefillCost) -> bool:
        return (
            super().can_allocate_prefill(cost)
            and _single_window_tokens(cost.required.window_tokens)
            <= self.remaining_window_tokens
        )

    def reserve(self, cost: PrefillCost) -> None:
        super().reserve(cost)
        self.swa_offset += _single_window_tokens(cost.committed.window_tokens)

    def unreserve(self, cost: PrefillCost) -> None:
        super().unreserve(cost)
        self.swa_offset -= _single_window_tokens(cost.committed.window_tokens)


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
    # What preemption counts as given back while it checks a release
    # (`crediting_release`): units per sub-pool, and the leaving request rows.
    _released_units: Mapping[str, int] = MappingProxyType({})
    _released_rows = 0
    _crediting = False
    reprefill_tail_tokens: int = 0

    def __init__(self, allocator, tree_cache, *, num_mixed_decode_tokens: int = 0):
        super().__init__(
            allocator, tree_cache, num_mixed_decode_tokens=num_mixed_decode_tokens
        )
        self.has_state_slots = allocator.mamba_allocator is not None
        self.pending_state_slots = 0
        # Shared prefixes and window pools are not projected yet.
        self.projects_decodes = (
            not tree_cache.supports_prefix_sharing() and not allocator.has_window_pool
        )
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

    def _adjust_decode_reserve(self, tokens: int) -> None:
        super()._adjust_decode_reserve(tokens)
        for name in self.window_offsets:
            self.window_offsets[name] += tokens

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

    def credited_window_tokens(self, req, prefix_len: int) -> Optional[Dict[str, int]]:
        # A borrowed record that checkpoints into the session only owns the
        # suffix past each eviction cursor. Its tree lock stays in the session.
        if not self.windows:
            return None
        session = self.tree_cache.session
        if self._private_hit is not None and self._private_hit.req is req:
            if self._private_hit.checkpoints_into_tree():
                return None
        elif (
            session is None
            or session.borrowed_slot(req) is None
            or session.checkpoints_into_tree(req)
        ):
            return None
        kv = req.kv
        dead_lo = kv.window_dead_lo(self.page_size)
        return {
            name: max(0, prefix_len - max(dead_lo, kv.get_evicted_seqlen(name)))
            for name, _ in self.windows
        }

    def prepare_block_for_pricing(self, req) -> None:
        if (
            self.tree_cache.supports_swa()
            and not self.tree_cache.supports_prefix_sharing()
        ):
            # Extend retires these rows before allocating. Price the same holdings.
            retire_window(req, req.prefix_len, self.tree_cache)

    def request_state_slots(self, req) -> int:
        if not self.has_state_slots:
            return 0
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

        # A chain is unified memory: its storage is the pool's own.
        return kv_storage_of(None, self.allocator).pending_state_slots(req)

    def request_held_state_slots(self, req) -> int:
        if not self.has_state_slots:
            return 0
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

        return kv_storage_of(None, self.allocator).held_state_slots(req)

    def request_rows(self, req) -> int:
        """Request rows ``req`` binds when admitted: one unless it holds one."""
        return int(self.has_request_rows and req.kv.req_pool_idx is None)

    def _others_hold_memory(self, req) -> bool:
        """Whether anything but ``req`` holds memory it gives back when it ends;
        asked of memory, since the running batch misses PD sends and microbatches."""
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

        return kv_storage_of(None, self.allocator).others_hold_rows(
            req, leaving=self._released_rows
        )

    def _waiting_frees_memory(self) -> bool:
        """Whether memory comes back to a request that waits: admitted work, a
        forward or host copy in flight, or a row other work holds (not a parked row)."""
        if (
            self.total_offset > 0
            or self.pending_state_slots > 0
            or self.pending_request_rows > 0
        ):
            return True
        return self.block_release_pending() or self._others_hold_memory(None)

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
    ):
        """Whether the pending work plus this demand is admitted (the demand alone
        with ``empty_pool``); with ``now``, pending is only this pass's forward rows."""
        if empty_pool:
            full_pending, window_pending, state_pending, rows_pending = 0, None, 0, 0
        elif now:
            full_pending = self.current_offset
            window_pending = self.window_current_offsets
            state_pending = self.pending_state_slots
            rows_pending = self.pending_request_rows
        else:
            full_pending = self.total_offset
            window_pending = self.window_offsets
            state_pending = self.pending_state_slots
            rows_pending = self.pending_request_rows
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

        evictable = None if empty_pool else self._evictable()
        released = None if empty_pool else self._released_units or None
        if evictable is not None and self._private_hit is not None:
            owner, windows, _ = self.allocator.sub_pool_roles()
            evictable = evictable.copy()
            evictable[owner] += self._tail_credit()
            for name in windows:
                evictable[name] += self._tail_credit(name)
        # The allocator's answer depends only on the question and its pricing
        # key (`ChainAllocator.pricing_key`), so it is priced once per memory state.
        key = (
            demand.full_tokens,
            tuple(demand.window_tokens.values()),
            demand.state_slots,
            demand.request_rows,
            # None for the empty pool.
            None if evictable is None else tuple(evictable.items()),
            None if released is None else tuple(released.items()),
            self.allocator.pricing_key(),
        )
        fits = self._answers.get(key)
        if fits is None:
            fits = self.allocator.admits(
                demand,
                evictable=evictable,
                empty_pool=empty_pool,
                released=released,
            )
            self._answers[key] = fits
        return fits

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

    def admits(self, demand: KVDemand) -> bool:
        # A pending hold could mask a negative candidate after addition.
        return self._admits(demand.checked(self.allocator.window_pool_names()))

    def _admits(self, demand: KVDemand, **kwargs) -> bool:
        return self._fits(
            demand.full_tokens,
            demand.window_tokens,
            demand.state_slots,
            demand.request_rows,
            **kwargs,
        )

    def released_by(self, reqs: Iterable) -> RunningRelease:
        charges = self._running_charges()
        reqs = list(reqs)
        charged = [r for r in reqs if id(r) in charges]
        return RunningRelease(
            tokens=sum(charges[id(r)] for r in charged),
            window_tokens=self._running_window_growth(charged, charges),
            # The cached checkpoint a working copy is made from stays the tree's.
            state_slots=(
                sum(
                    self.request_held_state_slots(r)
                    - int(r.kv.mamba_cow_src_index is not None)
                    for r in reqs
                )
                if self.has_state_slots
                else 0
            ),
            # Also what waiting for them would free (`_others_hold_memory`).
            request_rows=sum(r.kv.req_pool_idx is not None for r in reqs),
        )

    def _running_window_growth(self, reqs, charges) -> Dict[str, float]:
        """The window growth `reserve_running_requests` charged ``reqs``, priced again."""
        growth = {name: 0 for name, _ in self.windows}
        self._adjust_running_windows(
            growth, reqs, [charges[id(r)] for r in reqs], sign=1
        )
        return growth

    def release_running(self, reqs: Sequence) -> None:
        super().release_running(reqs)
        self._preempted = True

    def _drop_release(self, release: RunningRelease) -> None:
        super()._drop_release(release)
        for name, tokens in release.window_tokens.items():
            self.window_offsets[name] = max(0, self.window_offsets[name] - tokens)

    @contextmanager
    def crediting_release(self, release: RunningRelease) -> Iterator[None]:
        """Answer as if the requests behind ``release`` had left; not nested."""
        assert not self._crediting, "crediting_release does not nest"
        released = {
            name: release.request_rows for name in self.allocator.request_allocators
        }
        if self.has_state_slots:
            released[self.allocator.mamba_allocator.sub_pool_name] = release.state_slots
        total_offset, window_offsets = self.total_offset, dict(self.window_offsets)
        self._drop_release(release)
        self._released_units = released
        self._released_rows = release.request_rows
        self._crediting = True
        try:
            yield
        finally:
            self.total_offset, self.window_offsets = total_offset, window_offsets
            self._released_units = MappingProxyType({})
            self._released_rows = 0
            self._crediting = False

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

    def _block_demand(
        self, prefix_tokens: int, tokens: int, extra_tokens: int
    ) -> KVDemand:
        # The prefix can already own part of the last page.
        rows = self.ceil_paged_tokens(prefix_tokens + tokens) - self.ceil_paged_tokens(
            prefix_tokens
        )
        return KVDemand.same_tokens(self.allocator, rows + extra_tokens)

    def can_fit_block(self, req, *, width: int, check_current: bool = False) -> bool:
        demand = self._block_demand(
            req.prefix_len, width, self.request_slot_reserve(req)
        )
        return self._admits(demand) and (
            not check_current or self._admits(demand, now=True)
        )

    def max_extend_tokens(self, req, *, limit: int) -> int:
        """Find the largest extend that fits both committed and current demand."""
        extra = self.request_slot_reserve(req)

        def fits(tokens):
            demand = self._block_demand(req.prefix_len, tokens, extra)
            return self._admits(demand) and self._admits(demand, now=True)

        return largest_fitting_chunk(fits, limit, granule=1)

    def _decode_peak_fits(
        self,
        decode_projection: DecodeProjection,
        *,
        extend_input_len: int,
        max_new_tokens: int,
        chunk_limit: Optional[int],
        state_slots: int,
        request_rows: int,
        cached_tokens: int,
        credited_window_tokens: Optional[Mapping[str, int]] = None,
    ) -> bool:
        """The projection's peak as one demand, beside the prompt rows, windows
        and state slots (admission is monotone)."""
        request = self.request_demand(
            extend_input_len,
            max_new_tokens,
            chunk_limit=chunk_limit,
            state_slots=state_slots,
            request_rows=request_rows,
            cached_tokens=cached_tokens,
            credited_window_tokens=credited_window_tokens,
        )
        return self._fits(
            decode_projection.paged_input + decode_projection.peak_tokens(),
            request.window_tokens,
            request.state_slots,
            request.request_rows,
            now=True,
        )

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
    ) -> tuple[bool, int | None]:
        """Admit the whole request if it fits; otherwise, with chunking, at the
        largest chunk limit at which all of it fits an empty pool, if it fits now.

        Transient pressure waits (a chunk cut to what is free now starves running
        decodes); when nothing will give memory back, the largest limit that fits
        now is taken, or the request is refused as `unschedulable`. The returned
        limit is what `can_allocate_prefill` and `reserve` price at, and lies on
        the truncation grid (``chunk_align``), so it never cuts an empty chunk.
        The empty-pool check counts the ``held_state_slots`` the request already
        holds, or it would wait on its own memory forever. The demand also sizes
        the chunk, so a ``decode_projection``'s peak is checked beside it."""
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

        def demand_at(limit):
            return self.request_demand(
                extend_input_len,
                max_new_tokens,
                chunk_limit=limit,
                host_hit_lengths=host_hits,
                state_slots=state_slots,
                request_rows=request_rows,
                extra_tokens=extra_tokens,
                cached_tokens=cached_tokens,
                credited_window_tokens=credited_window_tokens,
            )

        def admit(limit):
            if decode_projection is not None and not self._decode_peak_fits(
                decode_projection,
                extend_input_len=extend_input_len,
                max_new_tokens=max_new_tokens,
                chunk_limit=limit,
                state_slots=state_slots,
                request_rows=request_rows,
                cached_tokens=cached_tokens,
                credited_window_tokens=credited_window_tokens,
            ):
                return False, None
            return True, limit

        def whole_request_at(limit):
            # The rows a host hit restores are prompt rows here.
            return self.request_demand(
                input_tokens,
                max_new_tokens,
                chunk_limit=limit,
                state_slots=state_slots + held_state_slots,
                request_rows=request_rows,
                extra_tokens=extra_tokens - host_rows,
            )

        demand = demand_at(chunk_limit)
        if self._admits(demand):
            return admit(chunk_limit)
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
            if ceiling < chunk_limit and self._admits(demand_at(ceiling)):
                return admit(ceiling)
            # Transient pressure waits while something will give memory back;
            # otherwise take the largest limit at which all of it fits now.
            if self._waiting_frees_memory():
                return False, None
            limit = self._whole_request_chunk_limit(demand_at, ceiling, granule=granule)
            return admit(limit) if limit else self._refuse()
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
        return admit(min(chunk_limit, cap)) if cap > 0 else self._refuse()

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

    def price(self, write: PrefillWrite) -> PrefillCost:
        limit = write.admitted_chunk_limit
        if limit is None:
            limit = write.chunk_limit
        raw = write.extend_input_len
        storage = self._write_storage_tokens(write)
        prompt = raw + write.unfinished_input_len
        # Only complete prompt pages lock. Two chunks can still consume
        # separate partial pages at their boundary.
        committed = self.request_demand(
            prompt,
            write.max_new_tokens + write.deferred_max_new_tokens,
            chunk_limit=limit,
            extra_tokens=write.extra_tokens
            + storage
            + self.ceil_paged_tokens(write.unfinished_input_len)
            - self.ceil_paged_tokens(prompt),
            cached_tokens=write.cached_tokens,
            credited_window_tokens=write.credited_window_tokens,
            state_slots=write.state_slots,
            request_rows=write.request_rows,
        )
        step = self.request_demand(
            storage,
            0,
            chunk_limit=limit,
            extra_tokens=write.extra_tokens,
            state_slots=write.state_slots,
            request_rows=write.request_rows,
        )
        required = committed
        if (
            write.unfinished_input_len
            or write.deferred_max_new_tokens
            or write.checked_input_tokens is not None
            or write.window_host_hit_lengths
            or write.storage_tokens is not None
        ):
            required = self.request_demand(
                raw,
                write.max_new_tokens,
                chunk_limit=limit,
                host_hit_lengths=write.window_host_hit_lengths,
                state_slots=write.state_slots,
                request_rows=write.request_rows,
                extra_tokens=(
                    write.extra_tokens
                    if write.checked_input_tokens is None
                    else write.checked_input_tokens
                    - self.ceil_paged_tokens(raw)
                    - self.page_size
                ),
                cached_tokens=write.cached_tokens,
                credited_window_tokens=write.credited_window_tokens,
            )
        return PrefillCost(step=step, committed=committed, required=required)

    def can_allocate_prefill(self, cost: PrefillCost) -> bool:
        return self._admits(cost.required)

    def reserve(self, cost: PrefillCost) -> None:
        super().reserve(cost)
        for name, _ in self.windows:
            self.window_offsets[name] += cost.committed.window_tokens[name]
            self.window_current_offsets[name] += cost.step.window_tokens[name]

    def unreserve(self, cost: PrefillCost) -> None:
        super().unreserve(cost)
        for name, _ in self.windows:
            self.window_offsets[name] -= cost.committed.window_tokens[name]
            self.window_current_offsets[name] -= cost.step.window_tokens[name]

    def hold_at_least(self, full_tokens: int, window_tokens: Mapping[str, int]) -> None:
        for name in window_tokens:
            if name not in self.window_offsets:
                raise KeyError(name)
        self.total_offset = max(self.total_offset, full_tokens)
        for name, tokens in window_tokens.items():
            self.window_offsets[name] = max(self.window_offsets[name], tokens)

    def _adjust_running_windows(
        self,
        offsets: Dict[str, float],
        reqs,
        max_new_tokens: Sequence[float],
        *,
        sign: int,
    ) -> None:
        """Apply (``sign=1``) or release (``sign=-1``) on ``offsets`` (by window)
        what the running ``reqs`` may still add, decoding ``max_new_tokens``
        more each (`DemandPurpose.RUNNING`)."""
        if not self.windows:
            return
        pricing = self.running_window_pricing()
        clip = envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.get()
        for req, new_tokens in zip(reqs, max_new_tokens, strict=True):
            pricing.adjust_window_tokens(
                offsets,
                min(new_tokens, clip),
                self._retiring_window_rows(req),
                sign=sign,
            )

    def reserve_running_requests(self, reqs, max_new_tokens: Sequence[float]) -> None:
        super().reserve_running_requests(reqs, max_new_tokens)
        # With mixed chunked prefill, `__init__` already counts the row this
        # request decodes in this pass (`num_mixed_decode_tokens`), and the
        # growth counts it again: one row per mixed decode in each window.
        # Accepted, as the token sub-pool counts it twice alike: `total_offset`
        # takes both the mixed decode tokens and each running request's
        # estimated decode.
        self._adjust_running_windows(self.window_offsets, reqs, max_new_tokens, sign=1)

    def release_running_requests(self, reqs, max_new_tokens: Sequence[float]) -> None:
        # Must run before retract_victim resets decode_batch_idx and KV cursors.
        super().release_running_requests(reqs, max_new_tokens)
        self._adjust_running_windows(self.window_offsets, reqs, max_new_tokens, sign=-1)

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
