"""Resource requirements for decode-side KV preallocation."""

from __future__ import annotations

from enum import Enum, auto
from typing import TYPE_CHECKING, Callable, Dict, Iterable, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components.pool_stats_observer import (
    kv_private_window_tokens,
)
from sglang.srt.mem_cache.allocation import ensure_mamba_capacity
from sglang.srt.mem_cache.allocation_sizing import get_spec_decode_headroom
from sglang.srt.mem_cache.allocator.swa import is_swa_req_ring
from sglang.srt.mem_cache.base_prefix_cache import evictable_by_sub_pool
from sglang.srt.mem_cache.capacity import (
    capacity_decision,
    create_prefill_budget,
    reclaim_for_prealloc,
    shares_memory,
    windows_share_owner_memory,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.kv.alloc.demand import (
    DEMAND_RULES,
    DemandPurpose,
    KVDemand,
    StateSlots,
    decode_window_cap,
    decode_window_peak_tokens,
    window_retirement,
)
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.utils import get_num_new_pages
from sglang.srt.runtime_context import get_disagg, get_memory
from sglang.srt.utils import ceil_align

if TYPE_CHECKING:
    from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.mem_cache.prefill_budget import ChainPrefillBudget


def pre_alloc_fill_len(req: Req) -> int:
    """The last output id is the pending decode input, so its KV is not written."""
    return len(req.origin_input_ids) + max(len(req.output_ids) - 1, 0)


def supports_paged_window_tail(allocator) -> bool:
    return allocator.page_size > 1 and hasattr(allocator, "alloc_extend_swa_tail")


def binds_window_tails(pool, allocator) -> bool:
    return (
        pool.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None
        or isinstance(pool, DeepSeekV4TokenToKVPool)
    ) and supports_paged_window_tail(allocator)


_DEFAULT_CLIP_MAX_NEW_TOKEN = envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.get()


class _WindowDecodeBounds(msgspec.Struct, frozen=True):
    """Pool-wide window retirement terms shared across a decode admission pass."""

    retained: Dict[str, int]
    page_size: int
    eviction_interval: int
    checkpoint_interval: int
    decode_retire_lag: int
    headroom: int
    shares_prefixes: bool
    reprefill_tail_tokens: int
    retire_by_forward: bool


class _SeparatePoolPreallocBudget(msgspec.Struct, frozen=True):
    allocator: BaseTokenToKVPoolAllocator
    tree_cache: BasePrefixCache
    full_tokens: int
    window_tokens: Optional[Dict[str, int]]

    def admits(self, demand: KVDemand) -> bool:
        return self.allocator.prealloc_fits(
            demand,
            evictable=evictable_by_sub_pool(self.tree_cache, self.allocator),
            full_budget_tokens=self.full_tokens,
            window_budget_tokens=self.window_tokens,
        )


if TYPE_CHECKING:
    PreallocBudget = ChainPrefillBudget | _SeparatePoolPreallocBudget


class ReceiveStatus(Enum):
    READY = auto()
    NO_ROOM = auto()


class ReclaimShortfall(msgspec.Struct, frozen=True):
    reason: str


class RunningCredit(msgspec.Struct, frozen=True):
    full: int
    windows: Optional[Dict[str, int]]
    single: Optional[int] = None
    single_windows: Optional[Dict[str, int]] = None
    window_growth: Optional[Dict[str, int]] = None
    clip: Optional[int] = None


class DecodeLoad(msgspec.Struct, kw_only=True):
    """Queue membership and stable request costs for a budget read.

    Receive scans and landed host transfers reuse this view while advancing
    their active count on each admission. Pool availability and eviction credit
    stay live.
    """

    active: int
    prebuilt: int
    running: Sequence[Req]
    in_flight: Sequence[Req] = ()
    prebuilt_reqs: Sequence[Req] = ()
    retracted: Iterable[Req]
    credit: Optional[RunningCredit]
    restore_tokens: int
    single: Optional[int] = None
    single_windows: Optional[Dict[str, int]] = None
    backlog: Optional[Tuple[int, Dict[str, int]]] = None
    active_window_growth: Optional[Dict[str, int]] = None
    prebuilt_window_growth: Optional[Dict[str, int]] = None
    attributed_active: Optional[int] = None
    attributed_prebuilt: Optional[int] = None
    growth_clip: Optional[int] = None


class DecodePreallocator:
    """Price a decode request against its own pools and retained windows."""

    def __init__(
        self,
        requests: ReqToTokenPool,
        allocator: BaseTokenToKVPoolAllocator,
        reserve: int,
        *,
        bind_window_tails: bool,
        tree_cache: Optional[BasePrefixCache] = None,
        full_counters: bool = False,
        hisparse: Optional[HiSparseCoordinator] = None,
        logical_capacity: Optional[Callable[[], int]] = None,
    ):
        self.requests = requests
        self.allocator = allocator
        self.reserve = reserve
        self.bind_window_tails = bind_window_tails
        self.tree_cache = tree_cache
        self.full_counters = full_counters
        self.hisparse = hisparse
        self.logical_capacity = logical_capacity

    def input_capacity(self, full: int, window: Optional[int]) -> int:
        # A window allocated for the entire prompt also limits the input.
        if window is not None and not self.bind_window_tails:
            return min(full, window)
        return full

    def prefix_limit(self, req: Req) -> Optional[int]:
        if not self.bind_window_tails:
            return None
        fill = pre_alloc_fill_len(req)
        # Every window, including the longest, is received afresh.
        return fill - max(self.window_tails(fill).values(), default=fill)

    def pending_state_slots(self, req: Req) -> int:
        """State slots the preallocation takes for ``req``: its working state
        unless it holds one, plus the extra buffer's tracking slots."""
        return self._state_slots(req, DemandPurpose.DECODE_PREALLOC)

    def _state_slots(self, req: Req, purpose: DemandPurpose) -> int:
        """The state slots ``purpose`` prices for ``req`` (`DEMAND_RULES`):
        what a fresh request acquires, or what ``req`` still lacks."""
        state = self.allocator.state
        if state is None or not self.requests.holds_state_slots:
            return 0
        if DEMAND_RULES[purpose].state_slots is StateSlots.FRESH:
            return state.fresh_request_slots(self.requests)
        return state.pending_request_slots(self.requests, req)

    def window_tails(self, seq_len: int) -> Dict[str, int]:
        """The tail every window pool keeps of ``seq_len`` tokens, by name (the
        storage's), or the whole sequence without tail preallocation."""
        names = self.allocator.window_pool_names()
        if not self.bind_window_tails:
            return {name: max(seq_len, 0) for name in names}
        tails = self.storage().window_tails(
            seq_len,
            keep_insert_boundary=get_disagg().disaggregation_decode_enable_radix_cache,
        )
        return {name: tails.get(name, max(seq_len, 0)) for name in names}

    def _keep_insert_boundary(self) -> bool:
        return bool(get_disagg().disaggregation_decode_enable_radix_cache)

    def _window_reprefill_tail_tokens(self, req: Optional[Req] = None) -> int:
        if not hasattr(self.tree_cache, "window_reprefill_tail_tokens"):
            return 0
        raw = self.tree_cache.window_reprefill_tail_tokens(req)
        return max(0, raw) if isinstance(raw, int) and not isinstance(raw, bool) else 0

    def _window_decode_bounds(self) -> _WindowDecodeBounds:
        page_size = self.allocator.page_size
        shares_prefixes = self._keep_insert_boundary()
        retirement = window_retirement(shares_prefixes=shares_prefixes)
        raw_checkpoint = (
            self.tree_cache.window_checkpoint_interval()
            if hasattr(self.tree_cache, "window_checkpoint_interval")
            else 0
        )
        checkpoint_interval = (
            raw_checkpoint
            if isinstance(raw_checkpoint, int) and not isinstance(raw_checkpoint, bool)
            else 0
        )
        return _WindowDecodeBounds(
            retained=self.storage().retained_window_lengths(),
            page_size=page_size,
            eviction_interval=retirement.eviction_interval,
            checkpoint_interval=checkpoint_interval,
            decode_retire_lag=retirement.decode_retire_lag,
            headroom=get_spec_decode_headroom(page_size),
            shares_prefixes=shares_prefixes,
            reprefill_tail_tokens=self._window_reprefill_tail_tokens(None),
            retire_by_forward=retirement.retire_by_forward,
        )

    def _window_per_req_peak_tokens(
        self, name: str, *, bounds: _WindowDecodeBounds
    ) -> int:
        allocator = self.allocator
        if is_swa_req_ring(allocator):
            return allocator._swa_ring_cost
        window = bounds.retained.get(name)
        if window is None or window <= 0:
            return 0
        return decode_window_cap(
            window,
            bounds.page_size,
            eviction_interval=bounds.eviction_interval,
            checkpoint_interval=bounds.checkpoint_interval,
            decode_retire_lag=bounds.decode_retire_lag,
            headroom=bounds.headroom,
            shares_prefixes=bounds.shares_prefixes,
            reprefill_tail_tokens=bounds.reprefill_tail_tokens,
            retire_by_forward=bounds.retire_by_forward,
        )

    def _window_decode_peak_tokens(
        self,
        name: str,
        tail: int,
        remaining_new_tokens: int,
        *,
        bounds: _WindowDecodeBounds,
        reprefill_tail_tokens: Optional[int] = None,
        clip: int = _DEFAULT_CLIP_MAX_NEW_TOKEN,
    ) -> int:
        allocator = self.allocator
        if is_swa_req_ring(allocator):
            return allocator._swa_ring_cost
        window = bounds.retained.get(name)
        # Finite sliding windows are already bounded by `decode_window_cap`; do
        # not truncate remaining decode tokens to the full-KV clip heuristic,
        # which can underprice windows near or above that clip.
        max_new_tokens = (
            max(0, remaining_new_tokens)
            if window is not None and window > 0
            else min(max(0, remaining_new_tokens), clip)
        )
        return decode_window_peak_tokens(
            tail,
            max_new_tokens,
            window=window,
            page_size=bounds.page_size,
            eviction_interval=bounds.eviction_interval,
            checkpoint_interval=bounds.checkpoint_interval,
            decode_retire_lag=bounds.decode_retire_lag,
            headroom=bounds.headroom,
            shares_prefixes=bounds.shares_prefixes,
            reprefill_tail_tokens=(
                bounds.reprefill_tail_tokens
                if reprefill_tail_tokens is None
                else reprefill_tail_tokens
            ),
            retire_by_forward=bounds.retire_by_forward,
        )

    def _window_admission_tokens(
        self,
        req: Req,
        retractable_window_tokens: Optional[Dict[str, int]],
        *,
        clip: int = _DEFAULT_CLIP_MAX_NEW_TOKEN,
    ) -> Dict[str, int]:
        """Per-window admission demand for ``req``: bounded decode peak over
        each finite sliding window, independent of the full-KV decode
        reservation heuristic."""
        _, window_required = self.required(req)
        window_lens = self.window_tails(pre_alloc_fill_len(req))
        remaining_new_tokens = max(
            0, req.sampling_params.max_new_tokens - len(req.output_ids)
        )
        bounds = self._window_decode_bounds()
        req_reprefill = self._window_reprefill_tail_tokens(req)
        retractable = retractable_window_tokens or {}
        is_ring = is_swa_req_ring(self.allocator)
        admission = {}
        for name, required in window_required.items():
            tail = window_lens.get(name, required)
            peak = self._window_decode_peak_tokens(
                name,
                tail,
                remaining_new_tokens,
                bounds=bounds,
                reprefill_tail_tokens=req_reprefill,
                clip=clip,
            )
            window = bounds.retained.get(name)
            if is_ring or (window is not None and window > 0):
                floor = peak
            else:
                floor = required
            admission[name] = max(floor, peak - retractable.get(name, 0))
        return admission

    def demand(
        self,
        req: Req,
        full_tokens: int,
        *,
        reserved: bool,
        state_slots: int = 0,
        window_tokens: Optional[Dict[str, int]] = None,
    ) -> KVDemand:
        """A preallocation's demand over every window, in whole pages: each window's
        kept tail (plus the decode reservation when ``reserved``) with tail
        preallocation, else the owner's tokens; ``window_tokens`` overrides."""
        allocator = self.allocator
        page_size = allocator.page_size
        if self.bind_window_tails:
            extra = 0
            if reserved and not get_memory().disable_radix_cache:
                extra = self.reserve
            windows = {
                name: ceil_align(tail, page_size) + extra
                for name, tail in self.window_tails(pre_alloc_fill_len(req)).items()
            }
        else:
            windows = dict.fromkeys(allocator.window_pool_names(), full_tokens)
        if window_tokens is not None:
            windows.update(window_tokens)
        # The preallocation binds a request row unless the request holds one.
        request_rows = int(
            bool(allocator.request_allocators) and req.kv.req_pool_idx is None
        )
        return KVDemand(full_tokens, windows, state_slots, request_rows)

    def required(self, req: Req) -> Tuple[int, Dict[str, int]]:
        """Tokens a preallocation of ``req`` needs, the owner's and each window's
        tail by name, in whole pages plus the decode reservation."""
        full_len = pre_alloc_fill_len(req)
        windows = self.window_tails(full_len)
        page_size = self.allocator.page_size
        if page_size > 1:
            # Match the allocator, which charges whole pages for every pool.
            full_len = ceil_align(full_len, page_size)
            windows = {name: ceil_align(t, page_size) for name, t in windows.items()}
        window_reserved = self.reserve
        if get_memory().disable_radix_cache:
            window_reserved = 0
        return (
            full_len + self.reserve,
            {name: tokens + window_reserved for name, tokens in windows.items()},
        )

    def ceiling_error(self, req: Req, *, capacity: int) -> Optional[str]:
        full, windows = self.required(req)
        if self.bind_window_tails:
            windows = self._window_admission_tokens(req, None)
        demand = self.demand(
            req,
            full,
            reserved=True,
            state_slots=self._state_slots(req, DemandPurpose.CEILING),
            window_tokens=windows if self.bind_window_tails else None,
        )
        fits = self.allocator.prealloc_ceiling_fits(demand)
        if fits is False:
            return (
                f"Request {req.rid} exceeds the unified KV byte budget: "
                f"full={full}, windows={dict(demand.window_tokens)}, "
                f"state_slots={demand.state_slots}"
            )
        if fits is None:
            # A host-backed logical pool can outgrow its device buffers.
            if self.logical_capacity is not None:
                capacity = self.logical_capacity()
            # Fixed pools compare raw input length, but charge reserved window pages.
            length = pre_alloc_fill_len(req)
            if length > capacity:
                return f"Request {req.rid} exceeds the maximum number of tokens: {length} > {capacity}"
            if self.bind_window_tails:
                limit = self.allocator.size_swa
                for name, required in windows.items():
                    if required > limit:
                        return (
                            f"Request {req.rid} requires too many {name} KV tokens "
                            f"for decode preallocation: {required} > {limit}"
                        )
        return None

    @property
    def prices_windows(self) -> bool:
        return self.bind_window_tails or windows_share_owner_memory(self.allocator)

    @property
    def price_after_lock(self) -> bool:
        # Shared non-tail budgets read live eviction credit when asked.
        return self.bind_window_tails or not shares_memory(self.allocator)

    def storage(self):
        return kv_storage_of(self.requests, self.allocator)

    def full_available(self) -> int:
        if self.full_counters:
            return self.allocator.full_available_size()
        return self.allocator.available_size()

    def full_evictable(self) -> int:
        if self.full_counters:
            return self.tree_cache.full_evictable_size()
        return self.tree_cache.evictable_size()

    def full_protected(self) -> int:
        if self.full_counters:
            return self.tree_cache.full_protected_size()
        return self.tree_cache.protected_size()

    def window_available_sizes(self) -> Dict[str, int]:
        """Each window pool's free tokens, by name."""
        allocator = self.allocator
        return {
            name: allocator.window_available_size(name)
            for name in allocator.window_pool_names()
        }

    def window_evictable_sizes(self) -> Dict[str, int]:
        """Each window pool's evictable tokens, by name."""
        return {
            name: self.tree_cache.window_evictable_size(name)
            for name in self.allocator.window_pool_names()
        }

    def _window_evictable_size(self, name: str) -> int:
        # Evicting cached prefixes frees no space in per-request rings.
        if is_swa_req_ring(self.allocator):
            return 0
        return self.tree_cache.window_evictable_size(name)

    def _separate_pool_full_capacity(self) -> int:
        allocator = self.allocator
        if self.hisparse is not None:
            logical = allocator.logical_attn_allocator
            if self.bind_window_tails and hasattr(logical, "full_available_size"):
                return logical.full_available_size()
            return logical.available_size()

        available = (
            allocator.full_available_size()
            if self.prices_windows
            else allocator.available_size()
        )
        if get_disagg().disaggregation_decode_enable_radix_cache:
            available += self.full_evictable()
        return available

    def _window_decode_reservations(
        self,
        per_req_peak: int,
        used: int,
        active_tokens: int,
        reserved_tokens: int,
        prebuilt_n: int,
        prebuilt_tokens: int,
    ) -> Tuple[int, int]:
        if not self.bind_window_tails:
            return (
                min(reserved_tokens, max(0, active_tokens - used)),
                min(
                    self.reserve * prebuilt_n,
                    max(0, prebuilt_tokens - used),
                ),
            )
        reserved = (
            active_tokens if per_req_peak > 0 else min(reserved_tokens, active_tokens)
        )
        if not prebuilt_n:
            return reserved, 0
        prebuilt_reserved = (
            prebuilt_tokens
            if per_req_peak > 0
            else min(self.reserve * prebuilt_n, prebuilt_tokens)
        )
        return reserved, prebuilt_reserved

    def _req_window_growth(
        self,
        req: Req,
        *,
        bounds: Optional[_WindowDecodeBounds],
        clip: int,
    ) -> Dict[str, int]:
        return self._req_window_state(
            req, bounds=bounds, clip=clip, need_private=False
        )[2]

    def _req_window_state(
        self,
        req: Req,
        *,
        bounds: Optional[_WindowDecodeBounds],
        clip: int,
        need_private: bool = True,
    ) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int]]:
        allocator = self.allocator
        names = allocator.window_pool_names()
        if is_swa_req_ring(allocator):
            cost = 0 if req.kv.kv_allocated_len > 0 else allocator._swa_ring_cost
            growth = dict.fromkeys(names, cost)
            if not need_private:
                return {}, {}, growth
            ring = dict.fromkeys(names, allocator._swa_ring_cost)
            return ring, dict(ring), growth
        if not self.bind_window_tails:
            if not need_private:
                return {}, {}, dict.fromkeys(names, 0)
            held = len(req.origin_input_ids) + len(req.output_ids)
            step_growth = min(req.sampling_params.max_new_tokens, clip)
            retractable = dict.fromkeys(names, held)
            private_peaks = {
                name: tail + step_growth
                for name, tail in self.window_tails(len(req.origin_input_ids)).items()
            }
            return retractable, private_peaks, dict.fromkeys(names, 0)

        assert bounds is not None
        remaining_new = max(0, req.sampling_params.max_new_tokens - len(req.output_ids))
        req_reprefill = self._window_reprefill_tail_tokens(req)
        committed = (
            req.kv.kv_committed_len
            if req.kv.kv_committed_len > 0
            else pre_alloc_fill_len(req)
        )
        if req.kv.kv_allocated_len > 0:
            page_size = bounds.page_size
            allocated = ceil_align(req.kv.kv_allocated_len, page_size)
            dead_lo = req.kv.window_dead_lo(page_size)
            pinned_priv = (
                max(0, dead_lo - req.kv.cache_protected_len) if need_private else 0
            )
            retractable = {}
            private_peaks = {}
            growth = {}
            for name in names:
                active_lo = max(dead_lo, req.kv.get_evicted_seqlen(name))
                live_held = max(0, allocated - active_lo)
                live_tail = max(0, committed - active_lo)
                live_peak = max(
                    live_held,
                    self._window_decode_peak_tokens(
                        name,
                        live_tail,
                        remaining_new,
                        bounds=bounds,
                        reprefill_tail_tokens=req_reprefill,
                        clip=clip,
                    ),
                )
                delta = live_peak - live_held
                growth[name] = delta
                if need_private:
                    held = pinned_priv + live_held
                    retractable[name] = held
                    private_peaks[name] = held + delta
            return retractable, private_peaks, growth

        current_tails = self.window_tails(committed)
        peaks = {
            name: self._window_decode_peak_tokens(
                name,
                current_tails[name],
                remaining_new,
                bounds=bounds,
                reprefill_tail_tokens=req_reprefill,
                clip=clip,
            )
            for name in names
        }
        if not need_private:
            return {}, {}, peaks
        prompt_tails = self.window_tails(len(req.origin_input_ids))
        retractable = {
            name: self._window_decode_peak_tokens(
                name,
                prompt_tails[name],
                len(req.output_ids),
                bounds=bounds,
                reprefill_tail_tokens=req_reprefill,
            )
            for name in names
        }
        return retractable, peaks, dict(peaks)

    def _window_retractable_lens(
        self, req: Req, *, bounds: Optional[_WindowDecodeBounds] = None
    ) -> Dict[str, int]:
        """What retracting ``req`` frees in each window sub-pool, by name."""
        allocator = self.allocator
        names = allocator.window_pool_names()
        if is_swa_req_ring(allocator):
            return dict.fromkeys(names, allocator._swa_ring_cost)
        if not self.bind_window_tails:
            return dict.fromkeys(names, len(req.origin_input_ids) + len(req.output_ids))
        if req.kv.kv_allocated_len > 0:
            page_size = bounds.page_size if bounds is not None else allocator.page_size
            return {
                name: max(0, kv_private_window_tokens(req.kv, page_size, name))
                for name in names
            }
        decode_bounds = bounds if bounds is not None else self._window_decode_bounds()
        req_reprefill = self._window_reprefill_tail_tokens(req)
        prompt_tails = self.window_tails(len(req.origin_input_ids))
        return {
            name: self._window_decode_peak_tokens(
                name,
                prompt_tails[name],
                len(req.output_ids),
                bounds=decode_bounds,
                reprefill_tail_tokens=req_reprefill,
            )
            for name in names
        }

    def _retracted_token_counts(
        self, retracted: Iterable[Req], *, clip: int = _DEFAULT_CLIP_MAX_NEW_TOKEN
    ) -> Tuple[int, Dict[str, int]]:
        """What the retracted requests' preallocations need: the owner's
        tokens, and each window sub-pool's by name."""
        full_tokens = 0
        window_tokens: Dict[str, int] = {}
        for req in retracted:
            full_required, window_required = self.required(req)
            full_tokens += full_required
            if self.bind_window_tails:
                window_required = self._window_admission_tokens(req, None, clip=clip)
            for name, tokens in window_required.items():
                window_tokens[name] = window_tokens.get(name, 0) + tokens
        return full_tokens, window_tokens

    def running_credit(
        self, running: Sequence[Req], *, clip: int = _DEFAULT_CLIP_MAX_NEW_TOKEN
    ) -> RunningCredit:
        full = 0
        max_full = 0
        for req in running:
            full += len(req.origin_input_ids) + len(req.output_ids)
            max_full = max(
                max_full,
                len(req.origin_input_ids)
                + min(req.sampling_params.max_new_tokens, clip),
            )
        single = (max_full - full) if running else 0
        windows = None
        single_windows = None
        window_growth = None
        if self.prices_windows:
            names = self.allocator.window_pool_names()
            windows = dict.fromkeys(names, 0)
            if self.bind_window_tails:
                window_growth = dict.fromkeys(names, 0)
            bounds = (
                self._window_decode_bounds()
                if self.bind_window_tails
                and running
                and not is_swa_req_ring(self.allocator)
                else None
            )
            largest: Dict[str, int] = {}
            for req in running:
                retractable, priv_peaks, req_growth = self._req_window_state(
                    req, bounds=bounds, clip=clip
                )
                for name in names:
                    windows[name] += retractable[name]
                    if window_growth is not None:
                        window_growth[name] += req_growth[name]
                    largest[name] = max(
                        largest.get(name, priv_peaks[name]), priv_peaks[name]
                    )
            single_windows = (
                {name: largest[name] - windows[name] for name in names}
                if running
                else dict.fromkeys(names, single)
            )
        return RunningCredit(
            full,
            windows,
            single=single,
            single_windows=single_windows,
            window_growth=window_growth,
            clip=clip,
        )

    def _single(self, load: DecodeLoad, clip: int) -> int:
        if load.credit is None or not load.running:
            return 0
        if load.credit.single is not None and load.credit.clip == clip:
            return load.credit.single
        return (
            max(
                len(r.origin_input_ids) + min(r.sampling_params.max_new_tokens, clip)
                for r in load.running
            )
            - load.credit.full
        )

    def _single_windows(self, load: DecodeLoad, clip: int) -> Dict[str, int]:
        names = self.allocator.window_pool_names()
        if load.credit is None or load.credit.windows is None or not load.running:
            return dict.fromkeys(names, load.single)
        if load.credit.single_windows is not None and load.credit.clip == clip:
            return dict(load.credit.single_windows)
        fresh = self.running_credit(load.running, clip=clip)
        assert fresh.single_windows is not None and fresh.windows is not None
        return {
            name: fresh.single_windows[name]
            + fresh.windows[name]
            - load.credit.windows[name]
            for name in names
        }

    def _ensure_window_load_growth(
        self,
        load: DecodeLoad,
        *,
        bounds: Optional[_WindowDecodeBounds],
        clip: int,
    ) -> None:
        if load.active_window_growth is not None and load.growth_clip == clip:
            return
        names = self.allocator.window_pool_names()
        if (
            load.credit is not None
            and load.credit.window_growth is not None
            and load.credit.clip == clip
        ):
            active_growth = dict(load.credit.window_growth)
        else:
            active_growth = dict.fromkeys(names, 0)
            for req in load.running:
                for name, delta in self._req_window_growth(
                    req, bounds=bounds, clip=clip
                ).items():
                    active_growth[name] += delta
        for req in load.in_flight:
            for name, delta in self._req_window_growth(
                req, bounds=bounds, clip=clip
            ).items():
                active_growth[name] += delta

        prebuilt_growth = dict.fromkeys(names, 0)
        for req in load.prebuilt_reqs:
            for name, delta in self._req_window_growth(
                req, bounds=bounds, clip=clip
            ).items():
                prebuilt_growth[name] += delta

        load.active_window_growth = active_growth
        load.prebuilt_window_growth = prebuilt_growth
        load.attributed_active = len(load.running) + len(load.in_flight)
        load.attributed_prebuilt = len(load.prebuilt_reqs)
        load.growth_clip = clip

    def note_admitted(
        self,
        load: DecodeLoad,
        req: Optional[Req],
        *,
        restore_tokens: int = 0,
        clip: int = _DEFAULT_CLIP_MAX_NEW_TOKEN,
    ) -> None:
        load.active += 1
        load.restore_tokens += restore_tokens
        if req is None or not self.bind_window_tails:
            return
        bounds = (
            self._window_decode_bounds()
            if not is_swa_req_ring(self.allocator)
            else None
        )
        self._ensure_window_load_growth(load, bounds=bounds, clip=clip)
        for name, delta in self._req_window_growth(
            req, bounds=bounds, clip=clip
        ).items():
            load.active_window_growth[name] = (
                load.active_window_growth.get(name, 0) + delta
            )
        load.attributed_active = (load.attributed_active or 0) + 1

    def _pending_reservations(
        self,
        used_windows: Dict[str, int],
        load: DecodeLoad,
        clip: int,
    ) -> Tuple[int, Dict[str, int]]:
        n_active, prebuilt_n = load.active, load.prebuilt
        active = self.reserve * n_active
        if load.single is None:
            load.single = self._single(load, clip)
        if load.backlog is None:
            load.backlog = self._retracted_token_counts(load.retracted, clip=clip)
        retracted, retracted_windows = load.backlog
        # Transfers cannot retract. Leave room for one running request to finish.
        pending = (
            max(active, load.single)
            + self.reserve * prebuilt_n
            + retracted
            + load.restore_tokens
        )
        pending_windows = {}
        if used_windows:
            if load.single_windows is None:
                load.single_windows = self._single_windows(load, clip)
            if not self.bind_window_tails:
                retained = self.storage().retained_window_lengths()
                for name, used in used_windows.items():
                    per_req = retained.get(name) or 0
                    reserved, prebuilt = self._window_decode_reservations(
                        per_req,
                        used,
                        n_active * per_req,
                        active,
                        prebuilt_n,
                        prebuilt_n * per_req,
                    )
                    pending_windows[name] = (
                        max(reserved, load.single_windows[name])
                        + prebuilt
                        + retracted_windows.get(name, 0)
                    )
            else:
                bounds = (
                    self._window_decode_bounds()
                    if not is_swa_req_ring(self.allocator)
                    else None
                )
                self._ensure_window_load_growth(load, bounds=bounds, clip=clip)
                unattributed_active = max(0, n_active - (load.attributed_active or 0))
                unattributed_prebuilt = max(
                    0, prebuilt_n - (load.attributed_prebuilt or 0)
                )
                for name, used in used_windows.items():
                    per_req = (
                        self._window_per_req_peak_tokens(name, bounds=bounds)
                        if bounds is not None
                        else self.allocator._swa_ring_cost
                    )
                    fallback = per_req if per_req > 0 else self.reserve
                    active_growth = (
                        load.active_window_growth.get(name, 0)
                        + unattributed_active * fallback
                    )
                    prebuilt_growth = (
                        load.prebuilt_window_growth.get(name, 0)
                        + unattributed_prebuilt * fallback
                    )
                    reserved, prebuilt = self._window_decode_reservations(
                        per_req,
                        used,
                        active_growth,
                        active,
                        prebuilt_n,
                        prebuilt_growth,
                    )
                    pending_windows[name] = (
                        max(reserved, load.single_windows[name])
                        + prebuilt
                        + retracted_windows.get(name, 0)
                    )
        return pending, pending_windows

    @capacity_decision
    def budget(self, load: DecodeLoad, *, clip: int) -> PreallocBudget:
        allocator = self.allocator
        shared = shares_memory(self.allocator)
        used_windows = {}
        available_windows = {}
        if self.prices_windows:
            for name in allocator.window_pool_names():
                evictable = self._window_evictable_size(name)
                if shared:
                    held = allocator.held_units(name)
                else:
                    total, available = allocator.window_capacity_and_available(name)
                    held = total - available
                    available_windows[name] = available + evictable
                used_windows[name] = held - evictable

        pending, pending_windows = self._pending_reservations(used_windows, load, clip)
        if shared:
            # Floor the sum so a negative hold cannot discount the next request.
            budget = create_prefill_budget(allocator, self.tree_cache)
            budget.hold_at_least(pending, pending_windows)
            return budget

        return _SeparatePoolPreallocBudget(
            allocator,
            self.tree_cache,
            self._separate_pool_full_capacity() - pending,
            {
                name: available - pending_windows[name]
                for name, available in available_windows.items()
            }
            or None,
        )

    def alloc_tokens(self, *, fill_len: int, prefix_len: int) -> int:
        page_size = self.allocator.page_size
        if page_size == 1:
            return fill_len - prefix_len

        num_new_pages = get_num_new_pages(
            seq_lens=torch.tensor([fill_len], dtype=torch.int64),
            prefix_lens=torch.tensor([prefix_len], dtype=torch.int64),
            page_size=page_size,
        )
        return num_new_pages * page_size

    def _admission_tokens(
        self,
        req: Req,
        allocated_tokens: int,
        prefix_len: int,
        retractable_tokens: int,
        clip: int,
    ) -> int:
        return max(
            allocated_tokens + self.reserve,
            pre_alloc_fill_len(req)
            - prefix_len
            + min(req.sampling_params.max_new_tokens, clip)
            - retractable_tokens,
        )

    def reclaim(self, demand: KVDemand, req_id: str) -> Optional[str]:
        shortfall = reclaim_for_prealloc(self.tree_cache, self.allocator, demand)
        return None if shortfall is None else f"{shortfall}, req={req_id}"

    def prepare_state(self, req: Req) -> bool:
        return ensure_mamba_capacity(
            self.requests, self.allocator.state, [req], self.tree_cache
        )

    def prepare_receive(self, req: Req, fill: int, resident: int) -> int:
        # Only the full-attention prefix is reused. Release the window
        # before pricing its eviction credit.
        if (
            self.bind_window_tails
            and resident > 0
            and hasattr(self.tree_cache, "release_swa")
        ):
            self.tree_cache.release_swa(req.lock)
        return self.alloc_tokens(fill_len=fill, prefix_len=resident)

    def device_limit(self) -> Optional[int]:
        coordinator = self.hisparse
        if coordinator is None:
            return None
        per_request = (
            coordinator.padded_buffer_size + coordinator.spec_swap.scratch_capacity
        )
        available = self.allocator.hisparse_attn_allocator.available_size()
        return available // per_request

    @capacity_decision
    def admit_receive(
        self,
        req: Req,
        *,
        allocated: int,
        resident: int,
        credit: RunningCredit,
        budget: PreallocBudget,
        clip: int,
    ) -> ReceiveStatus | ReclaimShortfall:
        full = self._admission_tokens(req, allocated, resident, credit.full, clip)
        windows = (
            self._window_admission_tokens(req, credit.windows, clip=clip)
            if self.bind_window_tails
            else None
        )
        slots = self.pending_state_slots(req)
        admission = self.demand(
            req, full, reserved=True, state_slots=slots, window_tokens=windows
        )
        if not budget.admits(admission):
            return ReceiveStatus.NO_ROOM
        if self.prices_windows or (
            get_disagg().disaggregation_decode_enable_radix_cache
            and self.hisparse is None
        ):
            take = self.demand(
                req,
                ceil_align(allocated, self.allocator.page_size),
                reserved=False,
                state_slots=slots,
            )
            error = self.reclaim(take, req.rid)
            if error is not None:
                return ReclaimShortfall(error)
        return ReceiveStatus.READY

    def admit_resume(
        self,
        req: Req,
        budget: PreallocBudget,
        *,
        clip: int = _DEFAULT_CLIP_MAX_NEW_TOKEN,
    ) -> bool:
        if not self.prepare_state(req):
            return False
        full, _ = self.required(req)
        windows = (
            self._window_admission_tokens(req, None, clip=clip)
            if self.bind_window_tails
            else None
        )
        return self._admit_restore(req, full, budget, window_tokens=windows)

    def admit_host_restore(self, req: Req, load: DecodeLoad, *, clip: int) -> bool:
        allocated = self.alloc_tokens(fill_len=len(req.origin_input_ids), prefix_len=0)
        full = self._admission_tokens(req, allocated, 0, load.credit.full, clip)
        windows = (
            self._window_admission_tokens(req, load.credit.windows, clip=clip)
            if self.bind_window_tails
            else None
        )
        return self._admit_restore(
            req, full, self.budget(load, clip=clip), window_tokens=windows
        )

    @capacity_decision
    def _admit_restore(
        self,
        req: Req,
        full: int,
        budget: PreallocBudget,
        *,
        window_tokens: Optional[Dict[str, int]] = None,
    ) -> bool:
        slots = self.pending_state_slots(req)
        if not budget.admits(
            self.demand(
                req, full, reserved=True, state_slots=slots, window_tokens=window_tokens
            )
        ):
            return False
        # State and request rows are acquired before the token pages.
        take = self.demand(
            req,
            ceil_align(pre_alloc_fill_len(req), self.allocator.page_size),
            reserved=False,
            state_slots=slots,
        )
        return reclaim_for_prealloc(self.tree_cache, self.allocator, take) is None
