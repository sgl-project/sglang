"""Resource requirements for decode-side KV preallocation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, Optional, Tuple

from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.kv.alloc.demand import (
    DEMAND_RULES,
    DemandPurpose,
    KVDemand,
    StateSlots,
)
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.runtime_context import get_disagg, get_memory
from sglang.srt.utils import ceil_align

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool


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


class DecodePreallocator:
    """Price a decode request against its own pools and retained windows."""

    def __init__(
        self,
        requests: ReqToTokenPool,
        allocator: BaseTokenToKVPoolAllocator,
        reserve: int,
        *,
        bind_window_tails: bool,
        logical_capacity: Optional[Callable[[], int]] = None,
    ):
        self.requests = requests
        self.allocator = allocator
        self.reserve = reserve
        self.bind_window_tails = bind_window_tails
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
        tails = kv_storage_of(self.requests, self.allocator).window_tails(
            seq_len,
            keep_insert_boundary=get_disagg().disaggregation_decode_enable_radix_cache,
        )
        return {name: tails.get(name, max(seq_len, 0)) for name in names}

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
        demand = self.demand(
            req,
            full,
            reserved=True,
            state_slots=self._state_slots(req, DemandPurpose.CEILING),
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
