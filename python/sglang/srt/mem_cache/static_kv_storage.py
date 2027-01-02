"""The pools built without unified memory, as a request's lifecycle and a PD
peer see them.

A request's rows and token ids are taken and given back, and a PD peer
registers device memory, through one storage interface, the unified pool's
`kv/storage.py::KVStorage`. Pools built without unified memory answer the same
calls through `StaticKVStorage`, which also holds what only they need: the NPU
DeepSeek-V4 c128 pages, the rotation bases of KV page interleave, and the state
entries each static pool family registers. All of it goes when those pools do.
"""

from __future__ import annotations

import enum
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Tuple

import msgspec
import torch

from sglang.srt.mem_cache.allocator.hisparse import HiSparseTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.page_interleave import (
    PageInterleavePoolAllocator,
    new_chain_rotation_base,
    page_interleave_shard_size,
)
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.kv.advance import (
    TrackingAdvance,
    advance_tracking,
    retire_window_rows,
)
from sglang.srt.mem_cache.kv.decl import Region, window_sub_pool_name
from sglang.srt.mem_cache.kv.plan import (
    TREE_STATE,
    TREE_TOKEN,
    TREE_WINDOW,
    TreeSlot,
    WireEntry,
)
from sglang.srt.mem_cache.kv.requests import RowResets
from sglang.srt.mem_cache.kv.state_storage import StateSlotsExhausted
from sglang.srt.mem_cache.kv.storage import ResumeUnits, SubPoolUsage, window_tail_len
from sglang.srt.mem_cache.utils import get_num_new_pages
from sglang.srt.utils import is_npu

# The static pools' one window pool: `BaseSWAKVPool.WINDOW_SUB_POOL`.
_WINDOW = BaseSWAKVPool.WINDOW_SUB_POOL

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.kv.state_storage import StateStorage
    from sglang.srt.mem_cache.kv.storage import KVStorage
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool


class StaticPoolShape(msgspec.Struct, frozen=True, kw_only=True):
    """What the static pools' usage needs and only the scheduler knows: which
    pools the model has, and the token capacities they were sized to."""

    has_window: bool
    has_state: bool
    # The token pool's capacity without a window, in the allocator's units.
    token_capacity: int
    full_tokens_per_layer: Optional[int] = None
    swa_tokens_per_layer: Optional[int] = None
    # The prefix tree's numbers: the window layers' attention window, and the
    # token interval a cached recurrent state is valid at.
    window: Optional[int] = None
    checkpoint_interval: Optional[int] = None


def kv_storage_of(
    req_to_token_pool: ReqToTokenPool,
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
    *,
    shape: Optional[StaticPoolShape] = None,
    draft_token_to_kv_pool=None,
    num_hidden_layers: Optional[int] = None,
) -> KVStorage | StaticKVStorage:
    """What a request's lifecycle, the pool observers and a PD peer go through:
    a unified pool's own storage, else the static pools' one `StaticKVStorage`,
    built the first time it is asked for and kept by the pool. The keyword
    arguments describe the static pools once, for what only they need:
    ``shape`` their usage and prefix-tree slots, the draft pool and the
    target's layer count the state entries a PD peer registers."""
    storage = token_to_kv_pool_allocator.storage
    if storage is not None:
        return storage
    static = token_to_kv_pool_allocator.__dict__.get("_static_kv_storage")
    if static is None or static.requests is not req_to_token_pool:
        static = StaticKVStorage(req_to_token_pool, token_to_kv_pool_allocator)
        if "_static_kv_storage" in token_to_kv_pool_allocator.__dict__:
            static.adopt_bindings(token_to_kv_pool_allocator._static_kv_storage)
        token_to_kv_pool_allocator._static_kv_storage = static
    if shape is not None:
        static.bind_shape(shape)
    if draft_token_to_kv_pool is not None or num_hidden_layers is not None:
        static.bind_transfer_draft(draft_token_to_kv_pool, num_hidden_layers)
    return static


def acquire_rows(
    table: ReqToTokenPool,
    state: Optional[StateStorage],
    reqs: List[Req],
    *,
    row_resets: Optional[RowResets] = None,
) -> Optional[List[int]]:
    """Bind the requests' rows in a request table and, with recurrent state,
    their state and tracking slots; None when the table has too few free rows.
    A request already holding a row or a slot keeps it. A row a request did
    not hold before is marked in the storage's ``row_resets``: the next
    forward resets its request-scoped state. If the slots run out after the
    rows were bound, the rows and slots taken go back before
    `StateSlotsExhausted` surfaces."""
    fresh_rows = [req.kv.req_pool_idx is None for req in reqs]
    rows = table.alloc(reqs)
    if rows is None:
        return None
    if state is not None:
        try:
            state.acquire(table, reqs, rows)
        except StateSlotsExhausted:
            for req, fresh in zip(reqs, fresh_rows):
                if fresh:
                    table.free(req)
            raise
    if row_resets is not None:
        row_resets.mark([row for row, fresh in zip(rows, fresh_rows) if fresh])
    return rows


class StaticKVStorage:
    """The static request table, token allocator and KV pool behind
    `KVStorage`'s request lifecycle and PD transfer calls; see that class for
    what each call does."""

    # Static pools are not divided into sub-pools: the KV pool answers as the
    # owner, and each state entry it registers under a key of its own.
    owner = "kv"

    def __init__(
        self,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        *,
        shape: Optional[StaticPoolShape] = None,
        draft_token_to_kv_pool=None,
        num_hidden_layers: Optional[int] = None,
    ):
        self.requests = req_to_token_pool
        self._allocator = token_to_kv_pool_allocator
        self._shape = shape
        self._draft_token_to_kv_pool = draft_token_to_kv_pool
        self._num_hidden_layers = num_hidden_layers
        self._owner_region: Optional[Region] = None
        self._state_entries: Optional[_StaticStateEntries] = None
        self._label_entries: Tuple[LabelStateEntry, ...] = ()
        # A window pool's kept tail, by the window pool's name, bound once at
        # startup (`bind_window_retention`).
        self._window_retention: Optional[Dict[str, int]] = None
        self._row_resets = RowResets(self._reset_request_rows)

    def bind_shape(self, shape: StaticPoolShape) -> None:
        """Describe the static pools for their usage and prefix-tree slots.
        Each caller knows part of the description (the prefix tree its window
        and checkpoint interval, the scheduler the capacities), so a field
        ``shape`` leaves None keeps what an earlier binding set."""
        if self._shape is not None:
            given = {
                field: value
                for field in shape.__struct_fields__
                if (value := getattr(shape, field)) is not None
            }
            shape = msgspec.structs.replace(self._shape, **given)
        self._shape = shape

    def bind_transfer_draft(
        self, draft_token_to_kv_pool, num_hidden_layers: Optional[int]
    ) -> None:
        """The draft pool a PD peer registers with the target's, and the
        target's layer count; the state entries are rebuilt from them."""
        if (draft_token_to_kv_pool, num_hidden_layers) != (
            self._draft_token_to_kv_pool,
            self._num_hidden_layers,
        ):
            self._draft_token_to_kv_pool = draft_token_to_kv_pool
            self._num_hidden_layers = num_hidden_layers
            self._state_entries = None

    def bind_label_entries(self, entries: Tuple[LabelStateEntry, ...]) -> None:
        """Label rows a PD peer registers after the pools' own state entries:
        the KV canary's, one entry per band."""
        if entries != self._label_entries:
            self._label_entries = entries
            self._state_entries = None

    def label_entries(self) -> Tuple[LabelStateEntry, ...]:
        return self._label_entries

    def prompt_rows(self, req: Req) -> Tuple[torch.Tensor, Mapping[str, int]]:
        """Return the prompt's full slots and each window's first retained position."""
        slots = self.requests.req_to_token[
            req.kv.req_pool_idx, : len(req.origin_input_ids)
        ]
        return slots, req.kv.evicted_seqlens()

    def adopt_bindings(self, other: StaticKVStorage) -> None:
        """Keep what ``other``, the same pools' storage over another request
        table, was told at startup."""
        self._shape = other._shape
        self._window_retention = other._window_retention
        # The rows index the same allocator state: a pending reset survives the swap.
        self._row_resets = other._row_resets
        self.bind_transfer_draft(
            other._draft_token_to_kv_pool, other._num_hidden_layers
        )
        self.bind_label_entries(other._label_entries)

    def resume_units(
        self,
        sub_pool: str,
        req: Req,
        *,
        token_start: int,
        token_boundary: int,
    ) -> ResumeUnits:
        if not 0 <= token_start <= token_boundary:
            raise ValueError("invalid continuation token span")
        allocator = self._allocator
        state = allocator.state
        if state is not None and sub_pool == state.sub_pool:
            slots = self.requests.req_index_to_mamba_index_mapping[
                req.kv.req_pool_idx
            ].reshape(-1)
            return ResumeUnits(
                unit_ids=allocator.state_ids(sub_pool).ids(slots),
                token_start=token_boundary,
                token_boundary=token_boundary,
            )
        if sub_pool not in (self.owner, _WINDOW):
            raise KeyError(sub_pool)
        page_size = allocator.page_size
        pool = allocator.get_kvcache()
        request_window = pool.request_window if sub_pool == _WINDOW else None
        begin = token_start
        if sub_pool == _WINDOW:
            begin = max(begin, token_boundary - self.retained_window_lengths()[_WINDOW])
        begin = begin // page_size * page_size
        if request_window is not None:
            units = torch.as_tensor(
                request_window.page_indices(
                    int(req.kv.req_pool_idx), begin, token_boundary
                )
            )
        else:
            tokens = self.requests.req_to_token[
                req.kv.req_pool_idx, begin:token_boundary
            ]
            from sglang.srt.layers.cp.base import is_cp_sharded_padded

            if is_cp_sharded_padded():
                from sglang.srt.layers.cp.utils import (
                    get_cp_sharded_padded_cache_transfer_indices,
                )

                # Rank-local storage: the transfer reads this rank's padded rows.
                tokens = get_cp_sharded_padded_cache_transfer_indices(tokens)
            physical = (
                allocator.translate_swa_indices_for_transfer(tokens)
                if sub_pool == _WINDOW
                else allocator.translate_kv_indices_for_transfer(tokens)
            )
            units = physical[::page_size] // page_size
        return ResumeUnits(
            unit_ids=units, token_start=begin, token_boundary=token_boundary
        )

    def acquire(self, reqs: List[Req]) -> Optional[List[int]]:
        return acquire_rows(
            self.requests, self._allocator.state, reqs, row_resets=self._row_resets
        )

    def reset_new_rows(self) -> None:
        """Reset the request-scoped state of the rows handed out since the last
        call, the KV pool's included, on the current stream (`RowResets`)."""
        self._row_resets.apply()

    def _reset_request_rows(self, rows: List[int]) -> None:
        state = self._allocator.state
        if state is not None:
            state.reset_request_rows(rows, device=self.requests.device)
        self._allocator.get_kvcache().reset_request_rows(rows)

    def take_tokens(
        self,
        num_tokens: int,
        *,
        make_room: Callable[[int], Any],
        receive: bool = False,
    ) -> Optional[torch.Tensor]:
        # ``receive`` needs nothing here: static pages never move.
        make_room(num_tokens)
        return self._allocator.alloc(num_tokens)

    def take_extend(
        self,
        *,
        rows: Optional[torch.Tensor],
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        num_tokens: int,
        make_room: Callable[[int], Any],
        window_tails: Optional[Mapping[str, int]] = None,
        tree_cache: Optional[BasePrefixCache] = None,
        batch: Optional[ScheduleBatch] = None,
        receive: bool = False,
    ) -> Optional[torch.Tensor]:
        # ``receive`` needs nothing here: static pages never move.
        # Over estimate the number of tokens: assume each request needs a new
        # page (one page per CLASS per request under sharding — the min-class
        # availability floor must cover every request's ceil(K_i/N) rounding,
        # matching the N*ps per-request admission reserve).
        allocator = self._allocator
        page_size = allocator.page_size
        shard_size = page_interleave_shard_size(allocator)
        is_dsv4 = rows is not None and hasattr(allocator, "c128_attn_allocator")
        num_new_pages: Optional[int] = None
        if (
            tree_cache is not None
            and getattr(tree_cache, "buffer_pipeline", None) is not None
            and page_size > 1
            and shard_size == 1
            and window_tails is None
            and prefix_lens_cpu is not None
            and seq_lens_cpu is not None
            and not is_dsv4
            and (rows is not None or not hasattr(allocator, "c128_attn_allocator"))
            and not hasattr(allocator, "hisparse_attn_allocator")
        ):
            # Exact paged extend demand prevents over-requesting tokens (e.g.
            # EAGLE verify or aligned chunked prefill) that would trigger
            # unnecessary buffer-mode D2H syncs or anchor drops.
            num_new_pages = get_num_new_pages(
                seq_lens=seq_lens_cpu,
                page_size=page_size,
                prefix_lens=prefix_lens_cpu,
            )
            if num_new_pages > 0:
                make_room(num_new_pages * page_size)
        else:
            conservative_num_tokens = num_tokens + len(seq_lens_cpu) * (
                page_size * shard_size
            )
            make_room(
                allocator.get_extend_allocation_demand(
                    prefix_lens_cpu,
                    seq_lens_cpu,
                    conservative_num_tokens=conservative_num_tokens,
                    shard_size=shard_size,
                )
            )

        extra_alloc_kwargs = {}
        if num_new_pages is not None:
            extra_alloc_kwargs["num_new_pages"] = num_new_pages
        kv_shard_rotation_bases = None
        if shard_size > 1:
            kv_shard_rotation_bases = _kv_shard_rotation_bases(
                tree_cache=tree_cache,
                batch=batch,
                prefix_lens_cpu=prefix_lens_cpu,
            )
            extra_alloc_kwargs["rotation_bases"] = kv_shard_rotation_bases
        if is_dsv4:
            c128_num_pages = allocator.c128_num_pages_needed(
                prefix_lens_cpu, seq_lens_cpu
            )
            allocator.ensure_c128_capacity(tree_cache, c128_num_pages)
            extra_alloc_kwargs["req_pool_indices"] = rows
            # Per-call per-req table for the C128 KV last_loc lookup.
            if batch is not None:
                extra_alloc_kwargs["req_to_token_pool"] = batch.req_to_token_pool

        if window_tails is not None:
            # A static pool keeps one window.
            (window_tail,) = window_tails.values()
            out = allocator.alloc_extend_swa_tail(
                prefix_lens=prefix_lens,
                prefix_lens_cpu=prefix_lens_cpu,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens_cpu,
                last_loc=last_loc,
                extend_num_tokens=num_tokens,
                swa_tail_len=window_tail,
                **extra_alloc_kwargs,
            )
        else:
            out = allocator.alloc_extend(
                prefix_lens,
                prefix_lens_cpu,
                seq_lens,
                seq_lens_cpu,
                last_loc,
                num_tokens,
                **extra_alloc_kwargs,
            )
        if is_dsv4:
            bundle = out
            out = None if bundle is None else bundle.out_full_loc
            if batch is not None:
                batch.out_cache_loc_dsv4 = bundle

        if out is not None and kv_shard_rotation_bases is not None:
            # The allocator resolved None entries (new chains) in place from the
            # least-full class at each request's turn; record the bases for the
            # radix insert to stamp onto new tree nodes (UnifiedTreeNode.rotation_base).
            for req, base in zip(batch.reqs, kv_shard_rotation_bases):
                req.kv_rotation_base = base
        return out

    def take_decode(
        self,
        *,
        rows: Optional[torch.Tensor],
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: Optional[torch.Tensor],
        make_room: Callable[[int], Any],
        req_to_token_write: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        tree_cache: Optional[BasePrefixCache] = None,
        batch: Optional[ScheduleBatch] = None,
    ) -> Optional[torch.Tensor]:
        allocator = self._allocator
        page_size = allocator.page_size
        # DSV4-NPU allocator also needs req_pool_indices for C128 KV allocation and
        # returns a DSV4OutCacheLoc bundle; hasattr-gated so others stay unchanged.
        is_dsv4 = rows is not None and hasattr(allocator, "c128_attn_allocator")
        num_new_pages: Optional[int] = None
        if (
            tree_cache is not None
            and getattr(tree_cache, "buffer_pipeline", None) is not None
            and page_size > 1
            and seq_lens_cpu is not None
            and not is_dsv4
            and (rows is not None or not hasattr(allocator, "c128_attn_allocator"))
            and not hasattr(allocator, "hisparse_attn_allocator")
        ):
            # Paged decode allocates a page only when a sequence crosses a page
            # boundary. Exact page demand prevents over-requesting tokens that
            # would trigger unnecessary buffer-mode D2H syncs or anchor drops.
            num_new_pages = get_num_new_pages(
                seq_lens=seq_lens_cpu, page_size=page_size, decode=True
            )
            if num_new_pages > 0:
                make_room(num_new_pages * page_size)
        else:
            # Over estimate the number of tokens: assume each request needs a new page.
            make_room(len(seq_lens) * page_size)

        extra_alloc_kwargs = {}
        if num_new_pages is not None:
            extra_alloc_kwargs["num_new_pages"] = num_new_pages
        if req_to_token_write is not None:
            extra_alloc_kwargs["req_to_token_write"] = req_to_token_write
        if is_dsv4:
            c128_num_pages = allocator.c128_num_pages_needed(
                (seq_lens_cpu - 1).clamp(min=0), seq_lens_cpu
            )
            allocator.ensure_c128_capacity(tree_cache, c128_num_pages)
            extra_alloc_kwargs["req_pool_indices"] = rows
            # Per-call per-req C128 table for the last_loc lookup.
            if batch is not None:
                extra_alloc_kwargs["req_to_token_pool"] = batch.req_to_token_pool

        out = allocator.alloc_decode(
            seq_lens, seq_lens_cpu, last_loc, **extra_alloc_kwargs
        )
        if is_dsv4:
            bundle = out
            out = None if bundle is None else bundle.out_full_loc
            if batch is not None:
                batch.out_cache_loc_dsv4 = bundle
        return out

    def free_tokens(self, ids: torch.Tensor) -> None:
        self._allocator.free(ids)

    def advance(
        self,
        req: Req,
        frontier: Optional[int] = None,
        *,
        window: Optional[int] = None,
        retain_floor: Optional[int] = None,
        shares_prefixes: bool = False,
        eviction_interval: int = 1,
        tracking: Optional[TrackingAdvance] = None,
        window_sub_pool: Optional[str] = None,
        reprefill_tail_tokens: int = 0,
        retain_ranges: Optional[list[tuple[int, int]]] = None,
    ) -> None:
        if tracking is not None:
            advance_tracking(self, req, tracking)
        if window is None:
            return
        if frontier is None:
            raise ValueError("window retirement needs a token frontier")

        retire_window_rows(
            req,
            frontier,
            sliding_window_size=window,
            page_size=self._allocator.page_size,
            req_to_token_pool=self.requests,
            token_to_kv_pool_allocator=self._allocator,
            supports_prefix_sharing=shares_prefixes,
            retain_floor=retain_floor,
            eviction_interval=eviction_interval,
            reprefill_tail_tokens=reprefill_tail_tokens,
            window_sub_pool=window_sub_pool or _WINDOW,
            retain_ranges=retain_ranges,
        )

    def free_window_rows(
        self, sub_pool: str, ids: torch.Tensor, *, start_pos: int
    ) -> None:
        """See `KVStorage.free_window_rows`: a static pool has one window."""
        self._allocator.free_swa_segment(ids, start_pos=start_pos)

    def record_forward(
        self,
        forward_done,
        *,
        written_tokens,
        token_writes_unknown: bool,
        req_pool_indices,
        state_slots,
        state_writes_unknown: bool = False,
    ) -> None:
        """See `KVStorage.record_forward`: static pools never move a row, so
        nothing races a forward."""

    def move_epoch(self) -> int:
        """See `KVStorage.move_epoch`: static pools never move a row."""
        return 0

    def retire_forward(self, forward_done) -> None:
        """See `KVStorage.retire_forward`: nothing was recorded."""

    def record_host_transfer(self, signal, transfers, *, writes: bool) -> None:
        """See `KVStorage.record_host_transfer`: no row moves under a copy."""

    def record_network_transfer(
        self, req: Req, *, pages, page_size: int, states=(), writes: bool, peer=None
    ) -> None:
        """See `KVStorage.record_network_transfer`: no row moves under a
        transfer, so nothing ever waits for one."""

    def set_network_waiter(self, waiter) -> None:
        """See `KVStorage.set_network_waiter`: nothing ever waits."""

    def end_network_transfer(self, req: Req) -> None:
        """Rows of a static pool are not ordered against network transfers."""

    def hold_receive_rows(
        self, req: Req, *, token_start: int, token_end: int, signal
    ) -> None:
        """See `KVStorage.hold_receive_rows`: static rows never move."""

    def end_receive_hold(self, req: Req) -> None:
        """See `KVStorage.end_receive_hold`: nothing was held."""

    def release_row(self, req: Req) -> None:
        # The DSV4-NPU table's free() also releases the c4/c128 state pages.
        self.requests.free(req)

    def park_row(self, holder) -> None:
        """See `KVStorage.park_row`: no admission rule here reads rows."""

    def unpark_row(self, holder) -> None:
        """See `KVStorage.unpark_row`."""

    def hold_row(self, holder) -> None:
        """See `KVStorage.hold_row`."""

    def take_rows(self, num_rows: int) -> Optional[List[int]]:
        rows = self.requests.alloc_rows(num_rows)
        if rows is not None:
            self._row_resets.mark(rows)
        return rows

    def release_rows(self, rows: List[int]) -> None:
        self.requests.free_rows(rows)

    # -- what the prefix tree's effects reach --

    _TREE_SUB_POOLS = {
        "FULL": "kv",
        "SWA": BaseSWAKVPool.WINDOW_SUB_POOL,
        "MAMBA": "mamba",
    }

    def tree_sub_pool(self, slot: str, *, family: Optional[str] = None) -> str:
        """The sub-pool the tree's slot named ``slot`` holds values of. A window
        slot under another name (``family`` window) holds the one window's
        rows."""
        name = slot
        if name in self._TREE_SUB_POOLS:
            return self._TREE_SUB_POOLS[name]
        if family == "window":
            return _WINDOW
        raise KeyError(f"static storage keeps no sub-pool for tree component {name!r}")

    def _band(self, sub_pool: str):
        if sub_pool == _WINDOW:
            return self._allocator.swa_attn_allocator
        if self._allocator.has_window_pool:
            return self._allocator.full_attn_allocator
        return self._allocator

    def available_units(self, sub_pool: str) -> int:
        return self._band(sub_pool).available_size()

    def units_fit(self, sub_pool: str, count: int) -> bool:
        """Whether ``take_units`` can hand out ``count`` units now."""
        return self.available_units(sub_pool) >= count

    def take_units(self, sub_pool: str, count: int) -> Optional[torch.Tensor]:
        return self._band(sub_pool).alloc(count)

    def release_taken(self, sub_pool: str, ids: torch.Tensor) -> None:
        self._band(sub_pool).free(ids)

    def free_units(
        self, sub_pool: str, ids: torch.Tensor, *, rotation_base: Optional[int] = None
    ) -> None:
        # ``rotation_base``: the first page's rotation phase under logical-page
        # KV sharding; only the page-interleaved pool frees by it.
        if sub_pool == _WINDOW:
            self._allocator.free_swa_segment(ids, start_pos=0)
        elif rotation_base is not None and isinstance(
            self._allocator, PageInterleavePoolAllocator
        ):
            self._allocator.free_segment(ids, start_pos=0, rotation_base=rotation_base)
        else:
            self._band(sub_pool).free_segment(ids, start_pos=0)

    def free_token_rows(
        self, ids: torch.Tensor, *, rotation_base: Optional[int] = None
    ) -> None:
        if rotation_base is not None and isinstance(
            self._allocator, PageInterleavePoolAllocator
        ):
            self._allocator.free_segment(ids, start_pos=0, rotation_base=rotation_base)
        else:
            self._allocator.free_segment(ids, start_pos=0)

    def free_owner_rows(self, ids: torch.Tensor) -> None:
        self._allocator.free_full_segment(ids, start_pos=0)

    def window_ids(self, sub_pool: str, owner_ids: torch.Tensor) -> torch.Tensor:
        return self._allocator.translate_swa_indices_for_transfer(owner_ids).to(
            torch.int64
        )

    def bind_window(
        self, sub_pool: str, owner_ids: torch.Tensor, window_ids: torch.Tensor
    ) -> None:
        self._allocator.set_full_to_swa_mapping(owner_ids, window_ids)

    def rehome_window(
        self, sub_pool: str, kept_ids: torch.Tensor, incoming_ids: torch.Tensor
    ) -> torch.Tensor:
        # The static window is reached through a token -> window row mapping:
        # point the kept ids at the incoming rows and clear the incoming ids.
        window_ids = self.window_ids(sub_pool, incoming_ids)
        self._allocator.clear_full_to_swa_mapping(incoming_ids)
        self._allocator.set_full_to_swa_mapping(kept_ids, window_ids)
        return window_ids

    def release_rehomed_owner_rows(self, ids: torch.Tensor) -> None:
        self._allocator.free_full_segment(ids, start_pos=0)

    # -- a running request's state tracking: the scheduler decides when a
    # request crosses a tracking boundary; the storage hands out and takes back
    # the slots its ping-pong pair needs, and keeps the table's columns in step.

    def take_tracking_slot(self, req, position: int) -> bool:
        """Give ``req`` a tracking slot at ``position`` of its ping-pong pair;
        False when no state slot is free (the boundary then writes no snapshot)."""
        slot = self._allocator.state_slots.alloc(1)
        if slot is None:
            return False
        self.requests.set_mamba_ping_pong_slot(req, position, slot[0])
        return True

    def release_tracking_slot(self, req, position: int) -> None:
        """Give back the tracking slot at ``position`` of ``req``'s pair and
        empty that position."""
        self._allocator.state_slots.free(
            req.kv.mamba_ping_pong_track_buffer[position].unsqueeze(0)
        )
        self.requests.set_mamba_ping_pong_slot(req, position, -1)

    def release_state_slot(self, req) -> None:
        """Give back the state slot ``req`` took before its KV (a request that
        does not run after all)."""
        self._allocator.state_slots.free(req.kv.mamba_pool_idx.unsqueeze(-1))
        req.kv.mamba_pool_idx = None

    # -- the prefix tree's state effects: the tree decides, the storage executes --

    def take_state_slots(self, sub_pool: str, count: int) -> Optional[torch.Tensor]:
        """``count`` free state slots of ``sub_pool``; None when none are free."""
        return self._allocator.state_slots.alloc(count)

    def lease_state_slots(self, sub_pool: str, count: int):
        """A static pool's take is a free-list slice: nothing to lease."""
        return nullcontext()

    def free_state_slots(self, sub_pool: str, slots: torch.Tensor) -> None:
        self._allocator.state_slots.free(slots)

    def copy_state(self, sub_pool: str, src: torch.Tensor, dst: torch.Tensor) -> None:
        """Copy the state in slots ``src`` into slots ``dst``."""
        ids = self._allocator.state_ids(sub_pool)
        self._allocator.state.pool.copy_from(ids.ids(src), ids.ids(dst))

    def release_state(
        self, sub_pool: str, req: Req, *, keep: Optional[int] = None
    ) -> None:
        """Give back a finished request's state slots, keeping its tracking
        slot ``keep`` when the tree took that one."""
        self._allocator.state.release(
            self.requests, req, mamba_ping_pong_track_buffer_to_keep=keep
        )

    def donate_tracking_slot(
        self, sub_pool: str, req: Req, new_slot: torch.Tensor
    ) -> torch.Tensor:
        """Hand the tree the request's kept tracking slot, giving the request
        ``new_slot`` in its place."""
        return self.requests.donate_mamba_ping_pong_slot(req, new_slot)

    def quantizes_checkpoints(self, sub_pool: str) -> bool:
        """Whether the tree's state checkpoints live in a quantized pool of
        their own rather than in state slots."""
        return self._allocator.state.ckpt_pool is not None

    def take_checkpoint_slot(self, sub_pool: str) -> Optional[torch.Tensor]:
        return self._allocator.state.ckpt_pool.alloc(1)

    def store_checkpoint(
        self, sub_pool: str, active: torch.Tensor, checkpoint: torch.Tensor
    ) -> None:
        """Quantize the state in slots ``active`` into ``checkpoint``."""
        state = self._allocator.state
        state.ckpt_pool.store_from_active(state.pool, active.view(-1), checkpoint)

    def free_checkpoints(self, sub_pool: str, checkpoints: torch.Tensor) -> None:
        self._allocator.state.ckpt_pool.free(checkpoints)

    def settle_replay(self, sub_pool: str, slot: torch.Tensor) -> int:
        """At a request's finish: the tokens its slot's state lags behind the
        request (its replay ring's unflushed depth, 0 without one); the lag
        restarts at zero."""
        write_pos = self._allocator.state.pool.replayssm_write_pos
        if write_pos is None:
            return 0
        slot = self._allocator.state_ids(sub_pool).ids(slot)
        lag = int(write_pos[slot].item())
        write_pos[slot] = 0
        return lag

    def restart_replay(self, sub_pool: str, slots: torch.Tensor) -> None:
        """A loaded state is current: its replay lag restarts at zero."""
        write_pos = self._allocator.state.pool.replayssm_write_pos
        if write_pos is not None:
            write_pos[self._allocator.state_ids(sub_pool).ids(slots)] = 0

    def accounting_violations(self) -> List[str]:
        return self._allocator.verify_byte_accounting()

    def usage(self) -> Tuple[SubPoolUsage, ...]:
        shape, allocator = self._shape, self._allocator
        if shape.has_window:
            (full_capacity, full_available), (swa_capacity, swa_available) = (
                allocator.swa_capacity_and_available(
                    full_capacity=shape.full_tokens_per_layer,
                    swa_capacity=shape.swa_tokens_per_layer,
                )
            )
            usage = [
                SubPoolUsage(
                    name="full",
                    metrics="full",
                    label="full",
                    capacity=full_capacity,
                    available=full_available,
                ),
                # Published under the name a unified pool's window of this
                # length goes by.
                SubPoolUsage(
                    name=_WINDOW,
                    metrics="window",
                    label=window_sub_pool_name(shape.window),
                    capacity=swa_capacity,
                    available=swa_available,
                ),
            ]
        else:
            # Admission also checks the hot pool; occupancy counts logical KV.
            is_hisparse = isinstance(allocator, HiSparseTokenToKVPoolAllocator)
            token_allocator = (
                allocator.logical_attn_allocator if is_hisparse else allocator
            )
            # A state model's token capacity is what its requests can schedule.
            capacity = (
                self.requests.schedulable_token_capacity(token_allocator.size)
                if shape.has_state
                else (token_allocator.size if is_hisparse else shape.token_capacity)
            )
            usage = [
                SubPoolUsage(
                    name="full",
                    metrics="full",
                    label="full",
                    capacity=capacity,
                    available=token_allocator.available_size(),
                )
            ]
        if shape.has_state:
            usage.append(
                SubPoolUsage(
                    name="mamba",
                    metrics="mamba",
                    label="mamba",
                    capacity=allocator.state.pool.size,
                    available=allocator.state_slots.available_size(),
                )
            )
        return tuple(usage)

    def kv_bytes_usage(self, full_tokens: int, swa_tokens: int) -> None:
        # Static pools are sized one by one, not out of one byte budget.
        return None

    # -- what a PD peer registers --

    def view(self, sub_pool: str) -> Any:
        """For the owner, the KV pool whose layout a PD peer checks: the token
        KV view of a pool that wraps one beside recurrent state, else the pool
        itself. For a state entry, the view it registers, where it has one of
        its own (a window sub-pool's)."""
        states = self._states()
        if sub_pool == self.owner:
            return states.owner_view
        return states.views[sub_pool]()

    def regions(self, sub_pool: str, *, part: Optional[str] = None) -> Region:
        if sub_pool == self.owner:
            if self._owner_region is None:
                self._owner_region = _static_owner_region(self._allocator.get_kvcache())
            return self._owner_region
        return self._states().regions[sub_pool]

    def wire_entries(self) -> Tuple[WireEntry, ...]:
        return self._states().wire_entries

    def reject_untransferred_kv_scales(self, *, draft_token_to_kv_pool) -> None:
        """Raise before PD sends KV in the per token (FP4) or paged
        per-token, per-head (MLU int8) scale layout without
        its scales. MXFP8 and ModelSlim layouts are not checked."""
        from sglang.srt.disaggregation.base.conn import StateType
        from sglang.srt.mem_cache.kv.router import PlainPoolRouter

        def views_of(pool):
            # A plain pool is its own only view; another wraps at most one.
            router = pool.layer_router
            if isinstance(router, PlainPoolRouter):
                return [pool]
            wrapped = router.wrapped_view()
            return [pool] if wrapped is None else [pool, wrapped]

        if draft_token_to_kv_pool is not None and any(
            has_per_token_kv_scales(view) for view in views_of(draft_token_to_kv_pool)
        ):
            raise ValueError(
                "PD disaggregation does not transfer the FP4 or MLU int8 "
                "KV scales of a speculative draft pool. "
                "Set --speculative-draft-kv-cache-dtype "
                "to auto, bf16, fp8_e4m3 or fp8_e5m2."
            )
        states = self._states()
        registered = {
            ptr
            for entry in states.wire_entries
            if entry.state_type in (StateType.BLOCK_SCALE, StateType.BLOCK_SCALE_SWA)
            for ptr in states.regions[entry.sub_pool].ptrs
        }
        pool = self._allocator.get_kvcache()
        for view in views_of(pool):
            if has_per_token_kv_scales(view) and not registered.issuperset(
                view.get_kv_scale_buf_infos()[0]
            ):
                raise ValueError(
                    "PD disaggregation does not transfer the FP4 or MLU int8 "
                    f"KV scales of {type(pool).__name__}"
                    + ("" if view is pool else f" (its {type(view).__name__} layers)")
                    + "; the decode server would read the KV without them."
                )

    def entry_sub_pool(self, entry: WireEntry) -> Optional[str]:
        """See `KVStorage.entry_sub_pool`: a static pool's entries are slices
        of its pools, not sub-pools."""
        return None

    def entry_sub_pools(self) -> Tuple[Optional[str], ...]:
        """See `KVStorage.entry_sub_pools`: a static pool's entries are slices
        of its pools, none of them a sub-pool."""
        return ()

    def entry_wire_key(self, entry: WireEntry) -> Optional[str]:
        """See `KVStorage.entry_wire_key`: none for a static pool's own
        entries; a label entry's names the label format, so peers with
        another format refuse to pair."""
        label = self._states().labels.get(entry.sub_pool)
        return label.wire_key if label is not None else None

    def entry_page_scope(self, entry: WireEntry) -> Optional[LabelPageScope]:
        """See `KVStorage.entry_page_scope`: local page-selection rule for a
        registered label entry, or None to dispatch by state type."""
        label = self._states().labels.get(entry.sub_pool)
        return label.page_scope if label is not None else None

    def entry_page_sub_pool(self, entry: WireEntry) -> Optional[str]:
        """See `KVStorage.entry_page_sub_pool`: window sub-pool name for a
        window-scoped label entry, or None."""
        label = self._states().labels.get(entry.sub_pool)
        return label.window_sub_pool if label is not None else None

    def sub_pool_names(self) -> Tuple[str, ...]:
        return (self.owner,)

    def host_pool_name(self, sub_pool: str) -> str:
        """See `KVStorage.host_pool_name`: a window entry backs up to the
        window host pool."""
        from sglang.srt.mem_cache.hicache_storage import PoolName

        return PoolName.SWA if sub_pool == _WINDOW else PoolName.KV

    def bind_window_retention(
        self, sliding_window: Optional[int], reaches: Optional[Dict[str, int]]
    ) -> None:
        """See `KVStorage.bind_window_retention`."""
        names = self._allocator.window_pool_names()
        self._window_retention = (
            {}
            if sliding_window is None
            else {
                name: max(sliding_window, (reaches or {}).get(name, 0))
                for name in names
            }
        )

    def retained_window_lengths(self) -> Dict[str, int]:
        """See `KVStorage.retained_window_lengths`. A per-request window ring
        holds the window alone, and is asked first: under encoder replay the
        allocator is a plain paged one that keeps no window pool, while the
        pool's ring still holds the window."""
        pool = self._allocator.get_kvcache()
        if isinstance(pool, BaseSWAKVPool) and pool.request_window is not None:
            return {_WINDOW: pool.sliding_window}
        if not self._allocator.window_pool_names():
            return {}
        retention = self._window_retention
        if retention is None:
            raise ValueError("the window's retention was never bound")
        return dict(retention)

    def window_tails(
        self, seq_len: int, *, keep_insert_boundary: bool
    ) -> Dict[str, int]:
        """See `KVStorage.window_tails`."""
        page_size = self._allocator.page_size
        return {
            name: window_tail_len(
                seq_len, window, page_size, keep_insert_boundary=keep_insert_boundary
            )
            for name, window in self.retained_window_lengths().items()
        }

    def tree_slots(self) -> Tuple[TreeSlot, ...]:
        shape = self._shape
        window = None
        if shape.window is not None:
            window = (self._window_retention or {}).get(_WINDOW, shape.window)
        return (
            (TreeSlot(component="FULL", family=TREE_TOKEN),)
            + (
                (TreeSlot(component="SWA", family=TREE_WINDOW, window=window),)
                if shape.has_window
                else ()
            )
            + (
                (
                    TreeSlot(
                        component="MAMBA",
                        family=TREE_STATE,
                        checkpoint_interval=shape.checkpoint_interval,
                    ),
                )
                if shape.has_state
                else ()
            )
        )

    def _states(self) -> _StaticStateEntries:
        if self._state_entries is None:
            state = self._allocator.state
            self._state_entries = _static_state_entries(
                self._allocator.get_kvcache(),
                draft_token_to_kv_pool=self._draft_token_to_kv_pool,
                total_kv_layers=self._num_hidden_layers,
                state_pool=None if state is None else state.pool,
                label_entries=self._label_entries,
            )
        return self._state_entries


class LabelPageScope(str, enum.Enum):
    """Which logical KV pages a label entry's rows follow on PD transfer."""

    SUFFIX = "suffix"
    WINDOW = "window"


class LabelStateEntry(msgspec.Struct, frozen=True, kw_only=True):
    """One band's label rows, registered as a PD state entry."""

    state_type: Any  # disaggregation.base.conn.StateType
    region: Region
    # The label format and fingerprint recipe the rows are written in.
    wire_key: str
    # Which logical KV pages these label rows follow on PD transfer.
    page_scope: LabelPageScope = LabelPageScope.SUFFIX
    # Optional window sub-pool identity for window-scoped entries.
    window_sub_pool: Optional[str] = None


class _StaticStateEntries(msgspec.Struct, frozen=True, kw_only=True):
    owner_view: Any
    regions: Dict[str, Region]
    # A state entry's view, for the entries that have one, read when asked.
    views: Dict[str, Callable[[], Any]]
    wire_entries: Tuple[WireEntry, ...]
    labels: Dict[str, LabelStateEntry]


def _static_owner_region(token_to_kv_pool) -> Region:
    """The KV entries a static pool registers."""
    from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool
    from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool

    if isinstance(token_to_kv_pool, MiniMaxSparseKVPool):
        ptrs, lens, item_lens = token_to_kv_pool.get_sparse_kv_buf_infos()
    else:
        ptrs, lens, item_lens = token_to_kv_pool.get_contiguous_buf_infos()
    # Wrapped pools, MiniMax sparse pools, and NPU MLA/DSV4 pools report
    # per-entry layer ids for the peers to pair by.
    layer_ids = (
        token_to_kv_pool.get_kv_layer_ids()
        if token_to_kv_pool.layer_router.wrapped_view() is not None
        or isinstance(token_to_kv_pool, (MiniMaxSparseKVPool, NPUMLATokenToKVPool))
        or (is_npu() and _is_dsv4_npu(token_to_kv_pool))
        else ()
    )
    return Region(
        ptrs=tuple(ptrs),
        lens=tuple(lens),
        item_lens=tuple(item_lens),
        layer_ids=tuple(layer_ids),
    )


def _is_dsv4_npu(pool) -> bool:
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import (
        DSV4NPUTokenToKVPool,
    )

    return isinstance(pool, DSV4NPUTokenToKVPool)


def has_per_token_kv_scales(kv_cache) -> bool:
    """Whether an MHA pool keeps its KV scales in the per token (FP4) or
    paged per-token, per-head (MLU int8) layout."""
    from sglang.srt.mem_cache.device_pool_info import KVScaleLayout
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    if not isinstance(kv_cache, MHATokenToKVPool):
        return False
    # Read the layout the host pool validates; a subclass such as the NPU
    # ModelSlim pool reports it here, not in _mha_scale_buffers().
    scales = kv_cache._mha_buffer_info().scales
    return scales is not None and scales.layout in (
        KVScaleLayout.TOKEN,
        KVScaleLayout.PAGED_PER_TOKEN_HEAD,
    )


def registers_plain_block_scales(token_to_kv_pool) -> bool:
    """Whether a plain MHA pool registers its scales as one BLOCK_SCALE entry,
    sent and checksummed as the pages past the decode prefix."""
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MHATokenToKVPoolMXFP8

    return isinstance(token_to_kv_pool, MHATokenToKVPoolMXFP8) or (
        type(token_to_kv_pool) is MHATokenToKVPool
        and token_to_kv_pool.k_scale_buffer is not None
    )


def _dsa_index_layer_ids(pool, layer_ids, ptrs):
    # FP4 registers all key pages followed by all scale pages in the same order.
    groups = 2 if pool.index_k_fp4 else 1
    if pool.layer_shard_enabled:
        start = pool.layer_shard_start - pool.start_layer
        layer_ids = layer_ids[start : start + len(ptrs) // groups]
    return list(layer_ids) * groups


def _static_state_entries(
    token_to_kv_pool,
    *,
    draft_token_to_kv_pool,
    total_kv_layers: Optional[int],
    state_pool,
    label_entries: Tuple[LabelStateEntry, ...] = (),
) -> _StaticStateEntries:
    """A static pool's state entries in the order PD peers register them; a
    draft's state rides in the target's entries where the pool family shares
    them. Label entries come last."""
    from sglang.srt.disaggregation.base.conn import StateType
    from sglang.srt.disaggregation.utils import remap_draft_layer_ids
    from sglang.srt.hardware_backend.npu.memory_pool_npu import (
        NPUMHATokenToKVPool,
        NPUMLATokenToKVPool,
    )
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
    from sglang.srt.mem_cache.memory_pool import (
        DSATokenToKVPool,
        HybridLinearKVPool,
        MHATokenToKVPool,
        MHATokenToKVPoolMXFP8,
        MiniMaxSparseKVPool,
    )
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    entries: List[Tuple[Any, Region, Any]] = []
    types: List[Any] = []
    owner_view = token_to_kv_pool

    def add(
        state_type,
        data_ptrs,
        data_lens,
        item_lens,
        dim_per_tensor=None,
        conv_shard_groups=None,
        slice_outer_counts=None,
        layer_ids=None,
        *,
        kv_layout=None,
        view: Optional[Callable[[], Any]] = None,
    ) -> None:
        types.append(state_type)
        entries.append(
            (
                state_type,
                Region(
                    ptrs=tuple(data_ptrs),
                    lens=tuple(data_lens),
                    item_lens=tuple(item_lens),
                    dim_per_tensor=tuple(dim_per_tensor or ()),
                    conv_shard_groups=tuple(conv_shard_groups or ()),
                    slice_outer_counts=tuple(slice_outer_counts or ()),
                    layer_ids=tuple(layer_ids or ()),
                    kv_layout=kv_layout,
                ),
                view,
            )
        )

    if registers_plain_block_scales(token_to_kv_pool):
        # Block scales travel with the quantized payload they describe
        # (MXFP8 and the per-token FP4 recipes).
        add(
            StateType.BLOCK_SCALE,
            *token_to_kv_pool.get_kv_scale_buf_infos(),
        )

    if isinstance(token_to_kv_pool, MiniMaxSparseKVPool):
        if token_to_kv_pool.index_kv_pool is not None:
            raise NotImplementedError(
                "PD disaggregation for MiniMax sparse layers with index value "
                "(index_kv_pool) is not yet supported; only K-only sparse layers are."
            )
        # Both components hold only this PP stage's layers, so publish global
        # layer ids for the peers to pair entries by.
        if token_to_kv_pool.index_k_pool is not None:
            dp, dl, il = token_to_kv_pool.get_index_k_state_buf_infos()
            add(
                StateType.MINIMAX_INDEX_K,
                dp,
                dl,
                il,
                layer_ids=token_to_kv_pool.get_index_k_state_layer_ids(),
            )
        dense_ptrs, dense_lens, dense_item_lens = (
            token_to_kv_pool.get_dense_kv_state_buf_infos()
        )
        # An all-sparse pool has no dense layers; registering an empty component
        # would make every transfer carry a state with nothing to move.
        if dense_ptrs:
            add(
                StateType.MINIMAX_DENSE_KV,
                dense_ptrs,
                dense_lens,
                dense_item_lens,
                layer_ids=token_to_kv_pool.get_dense_kv_state_layer_ids(),
            )
    elif hasattr(token_to_kv_pool, "get_state_buf_infos"):
        data_ptrs, data_lens, item_lens = token_to_kv_pool.get_state_buf_infos()

        router = token_to_kv_pool.layer_router
        has_window_sub_pool = router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None
        # A pool with a sliding-window sub-pool describes its window state here,
        # and so does DeepSeek-V4's, its heterogeneous state list per entry.
        if has_window_sub_pool or isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool):
            swa_kv_layout = None
            if has_window_sub_pool and isinstance(
                router.view(IdSpaceKind.SLIDING_WINDOW), MHATokenToKVPool
            ):
                swa_kv_layout = router.view(IdSpaceKind.SLIDING_WINDOW).kv_cache_layout
            swa_layer_ids = None
            if is_npu() and _is_dsv4_npu(token_to_kv_pool):
                swa_layer_ids = token_to_kv_pool.get_swa_state_layer_ids()
            add(
                StateType.SWA,
                data_ptrs,
                data_lens,
                item_lens,
                layer_ids=swa_layer_ids,
                kv_layout=swa_kv_layout,
                # Read when asked, as the window's view was: not every pool
                # with window state keeps a window pool of its own.
                view=lambda: token_to_kv_pool.swa_kv_pool,
            )
            # MXFP8 KV: each sub-pool's block scales ride as their own component
            # so they inherit the index payload of the KV they describe.
            # Only a pool with a window sub-pool owns a full sub-pool here;
            # DeepSeek-V4 describes its state per entry.
            if has_window_sub_pool:
                # Global and SWA caches may use different dtypes.
                for pool, state_type in (
                    (token_to_kv_pool.full_kv_pool, StateType.BLOCK_SCALE),
                    (token_to_kv_pool.swa_kv_pool, StateType.BLOCK_SCALE_SWA),
                ):
                    if isinstance(pool, MHATokenToKVPoolMXFP8):
                        add(state_type, *pool.get_kv_scale_buf_infos())
            # unified_kv: the SWA ring lives in the unified buffers (no separate
            # swa_kv_pool) and is addressed per-row, so ship it as SWA_RING.
            if getattr(token_to_kv_pool, "_unified_kv", False) and hasattr(
                token_to_kv_pool, "get_unified_swa_ring_buf_infos"
            ):
                ring_ptrs, ring_lens, ring_item_lens = (
                    token_to_kv_pool.get_unified_swa_ring_buf_infos()
                )
                if ring_ptrs:
                    add(
                        StateType.SWA_RING,
                        ring_ptrs,
                        ring_lens,
                        ring_item_lens,
                    )
            if hasattr(token_to_kv_pool, "get_request_state_buf_infos"):
                c128_ptrs, c128_lens, c128_item_lens = (
                    token_to_kv_pool.get_request_state_buf_infos()
                )
                # Layer ids pair a split prefill's rings with the full decode
                # peer's; request rings are unsharded, so ptrs stay non-empty
                # for split ranks too.
                if c128_ptrs:
                    add(
                        StateType.DSV4_REQUEST_STATE,
                        c128_ptrs,
                        c128_lens,
                        c128_item_lens,
                        layer_ids=(
                            token_to_kv_pool.get_request_state_layer_ids()
                            if hasattr(token_to_kv_pool, "get_request_state_layer_ids")
                            else None
                        ),
                    )
        elif router.wrapped_view() is not None:
            dim = (
                token_to_kv_pool.get_state_dim_per_tensor()
                if hasattr(token_to_kv_pool, "get_state_dim_per_tensor")
                else None
            )
            # Peers read the token KV view's layout, not the wrapping pool's.
            owner_view = token_to_kv_pool.full_kv_pool
            conv_shard_groups = (
                token_to_kv_pool.get_state_conv_shard_groups()
                if hasattr(token_to_kv_pool, "get_state_conv_shard_groups")
                else None
            )
            slice_outer_counts = (
                token_to_kv_pool.get_state_slice_outer_counts()
                if hasattr(token_to_kv_pool, "get_state_slice_outer_counts")
                else None
            )
            # Global layer ids let the sender pair src/dst entries when the
            # prefill PP stage registers only its own subset of mamba layers.
            layer_ids = token_to_kv_pool.get_state_layer_ids()
            add(
                StateType.MAMBA,
                data_ptrs,
                data_lens,
                item_lens,
                dim,
                conv_shard_groups,
                slice_outer_counts,
                layer_ids,
            )
            # Hybrid DSA pools keep their index cache and kpool tail in the
            # full-attention sub-pool rather than in the Mamba state above.
            if getattr(token_to_kv_pool, "use_dsa", False):
                dsa_pool = token_to_kv_pool.full_kv_pool
                if isinstance(dsa_pool, NPUMLATokenToKVPool):
                    from sglang.srt.hardware_backend.npu.disaggregation import (
                        register_npu_indexer_state,
                    )

                    register_npu_indexer_state(
                        add,
                        dsa_pool,
                        draft_token_to_kv_pool,
                        total_kv_layers,
                    )
                else:
                    dsa_ptrs, dsa_lens, dsa_item_lens = dsa_pool.get_state_buf_infos()
                    ids = _dsa_index_layer_ids(
                        dsa_pool, token_to_kv_pool.get_kv_layer_ids(), dsa_ptrs
                    )
                    tail_ptrs, tail_lens, tail_item_lens = (
                        dsa_pool.get_compress_tail_buf_infos()
                    )
                    # The draft's index cache and tail follow the target's in the
                    # same components, as in the plain DSA branch below.
                    draft_dsa = draft_token_to_kv_pool
                    if isinstance(draft_dsa, HybridLinearKVPool):
                        draft_dsa = draft_dsa.full_kv_pool
                    if isinstance(draft_dsa, DSATokenToKVPool):
                        draft_ptrs, draft_lens, draft_item_lens = (
                            draft_dsa.get_state_buf_infos()
                        )
                        dsa_ptrs = list(dsa_ptrs) + list(draft_ptrs)
                        dsa_lens = list(dsa_lens) + list(draft_lens)
                        dsa_item_lens = list(dsa_item_lens) + list(draft_item_lens)
                        draft_tail_ptrs, draft_tail_lens, draft_tail_item_lens = (
                            draft_dsa.get_compress_tail_buf_infos()
                        )
                        tail_ptrs = list(tail_ptrs) + list(draft_tail_ptrs)
                        tail_lens = list(tail_lens) + list(draft_tail_lens)
                        tail_item_lens = list(tail_item_lens) + list(
                            draft_tail_item_lens
                        )
                        if total_kv_layers is None:
                            ids = []
                        else:
                            end = total_kv_layers + draft_dsa.layer_num
                            draft_ids = range(total_kv_layers, end)
                            ids += _dsa_index_layer_ids(
                                draft_dsa, draft_ids, draft_ptrs
                            )
                    add(StateType.DSA, dsa_ptrs, dsa_lens, dsa_item_lens, layer_ids=ids)
                    if tail_ptrs:
                        add(StateType.DSA_TAIL, tail_ptrs, tail_lens, tail_item_lens)
            if isinstance(token_to_kv_pool, QSATokenToKVPool):
                qsa_ptrs, qsa_lens, qsa_item_lens = (
                    token_to_kv_pool.get_qsa_pending_state_buf_infos()
                )
                qsa_layer_ids = token_to_kv_pool.get_qsa_pending_state_layer_ids()
                compressed_ptrs, compressed_lens, compressed_item_lens = (
                    token_to_kv_pool.get_qsa_compressed_state_buf_infos()
                )
                compressed_layer_ids = (
                    token_to_kv_pool.get_qsa_compressed_state_layer_ids()
                )
                if isinstance(draft_token_to_kv_pool, QSATokenToKVPool):
                    if total_kv_layers is None:
                        raise ValueError(
                            "QSA draft state transfer requires total_kv_layers"
                        )
                    draft_ptrs, draft_lens, draft_item_lens = (
                        draft_token_to_kv_pool.get_qsa_pending_state_buf_infos()
                    )
                    draft_layer_ids = remap_draft_layer_ids(
                        draft_token_to_kv_pool.get_qsa_pending_state_layer_ids(),
                        total_kv_layers,
                    )
                    qsa_ptrs += draft_ptrs
                    qsa_lens += draft_lens
                    qsa_item_lens += draft_item_lens
                    qsa_layer_ids += draft_layer_ids

                    (
                        draft_compressed_ptrs,
                        draft_compressed_lens,
                        draft_compressed_item_lens,
                    ) = draft_token_to_kv_pool.get_qsa_compressed_state_buf_infos()
                    draft_compressed_layer_ids = remap_draft_layer_ids(
                        draft_token_to_kv_pool.get_qsa_compressed_state_layer_ids(),
                        total_kv_layers,
                    )
                    compressed_ptrs += draft_compressed_ptrs
                    compressed_lens += draft_compressed_lens
                    compressed_item_lens += draft_compressed_item_lens
                    compressed_layer_ids += draft_compressed_layer_ids
                add(
                    StateType.QSA_PENDING,
                    qsa_ptrs,
                    qsa_lens,
                    qsa_item_lens,
                    layer_ids=qsa_layer_ids,
                )
                add(
                    StateType.QSA_COMPRESSED,
                    compressed_ptrs,
                    compressed_lens,
                    compressed_item_lens,
                    layer_ids=compressed_layer_ids,
                )
        elif isinstance(token_to_kv_pool, NPUMLATokenToKVPool):
            from sglang.srt.hardware_backend.npu.disaggregation import (
                register_npu_indexer_state,
            )

            register_npu_indexer_state(
                add, token_to_kv_pool, draft_token_to_kv_pool, total_kv_layers
            )
        elif isinstance(token_to_kv_pool, DSATokenToKVPool):
            tail_ptrs, tail_lens, tail_item_lens = (
                token_to_kv_pool.get_compress_tail_buf_infos()
            )
            if draft_token_to_kv_pool is not None and isinstance(
                draft_token_to_kv_pool, DSATokenToKVPool
            ):
                (
                    draft_data_ptrs,
                    draft_data_lens,
                    draft_item_lens,
                ) = draft_token_to_kv_pool.get_state_buf_infos()
                data_ptrs = data_ptrs + draft_data_ptrs
                data_lens = data_lens + draft_data_lens
                item_lens = item_lens + draft_item_lens
                draft_tail_ptrs, draft_tail_lens, draft_tail_item_lens = (
                    draft_token_to_kv_pool.get_compress_tail_buf_infos()
                )
                tail_ptrs = tail_ptrs + draft_tail_ptrs
                tail_lens = tail_lens + draft_tail_lens
                tail_item_lens = tail_item_lens + draft_tail_item_lens
            add(StateType.DSA, data_ptrs, data_lens, item_lens)
            if tail_ptrs:
                add(StateType.DSA_TAIL, tail_ptrs, tail_lens, tail_item_lens)
            req_row_ptrs, req_row_lens, req_row_item_lens = (
                token_to_kv_pool.get_request_row_buf_infos()
            )
            if req_row_ptrs:
                add(
                    StateType.REQUEST_ROW,
                    req_row_ptrs,
                    req_row_lens,
                    req_row_item_lens,
                )

    if (
        isinstance(owner_view, DSATokenToKVPool)
        and owner_view.request_tail_cache is not None
    ):
        ptrs, lens, item_lens, layer_ids = (
            owner_view.request_tail_cache.qsa_pending_state_entries()
        )
        if ptrs:
            add(StateType.QSA_PENDING, ptrs, lens, item_lens, layer_ids=layer_ids)

    if is_npu() and _is_dsv4_npu(token_to_kv_pool):
        # Register unconditionally: under layer split a rank may own no
        # ratio-128 layers, and the bootstrap requires every rank of one
        # pipeline stage to publish an identical state wire. The empty
        # component pairs with the peer's span by layer ids.
        c128_ptrs, c128_lens, c128_item_lens = token_to_kv_pool.get_c128_kv_buf_infos()
        add(
            StateType.DSV4_C128,
            c128_ptrs,
            c128_lens,
            c128_item_lens,
            layer_ids=token_to_kv_pool.get_c128_layer_ids(),
        )

    # DSV4 NextN shares the target allocator, so target and draft use the same
    # local SWA indices. Keep draft buffers in a separate positional component
    # to avoid mixing them into the target's heterogeneous state layout, while
    # reusing the existing SWA transport dispatch on both GPU and NPU.
    if isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool) and isinstance(
        draft_token_to_kv_pool, DeepSeekV4TokenToKVPool
    ):
        if not draft_token_to_kv_pool.compression_ratios or not all(
            ratio == 0 for ratio in draft_token_to_kv_pool.compression_ratios
        ):
            raise RuntimeError(
                "DSV4 draft state transfer expects SWA-only NextN layers"
            )
        if token_to_kv_pool._unified_kv != draft_token_to_kv_pool._unified_kv:
            raise RuntimeError(
                "DSV4 target and draft pools must use the same unified-KV mode"
            )

        if token_to_kv_pool._unified_kv:
            target_geometry = (
                token_to_kv_pool.unified_swa_window,
                token_to_kv_pool.unified_swa_ring_size,
                token_to_kv_pool.unified_swa_pages,
            )
            draft_geometry = (
                draft_token_to_kv_pool.unified_swa_window,
                draft_token_to_kv_pool.unified_swa_ring_size,
                draft_token_to_kv_pool.unified_swa_pages,
            )
            if target_geometry != draft_geometry:
                raise RuntimeError(
                    "DSV4 target and draft pools must share SWA ring geometry: "
                    f"target={target_geometry}, draft={draft_geometry}"
                )
            draft_ptrs, draft_lens, draft_item_lens = (
                draft_token_to_kv_pool.get_unified_swa_ring_buf_infos()
            )
            draft_state_type = StateType.SWA_RING
        else:
            if (
                token_to_kv_pool.full_to_swa_index_mapping
                is not draft_token_to_kv_pool.full_to_swa_index_mapping
            ):
                raise RuntimeError(
                    "DSV4 target and draft pools must share the SWA index mapping"
                )
            # Under encoder replay the target window and the draft ring address SWA
            # by request slot; equal rows per slot let them share one page list.
            request_window = token_to_kv_pool.request_window
            target_geometry = (
                token_to_kv_pool.page_size,
                token_to_kv_pool.sliding_window,
                request_window.capacity if request_window is not None else None,
            )
            draft_geometry = (
                draft_token_to_kv_pool.page_size,
                draft_token_to_kv_pool.sliding_window,
                draft_token_to_kv_pool.swa_req_ring_size,
            )
            if target_geometry != draft_geometry:
                raise RuntimeError(
                    "DSV4 target and draft pools must share SWA geometry: "
                    f"target={target_geometry}, draft={draft_geometry}"
                )
            draft_ptrs, draft_lens, draft_item_lens = (
                draft_token_to_kv_pool.get_state_buf_infos()
            )
            draft_state_type = StateType.SWA

        if draft_ptrs:
            add(
                draft_state_type,
                draft_ptrs,
                draft_lens,
                draft_item_lens,
            )
        row_ptrs, row_lens, row_item_lens = (
            draft_token_to_kv_pool.get_swa_valid_from_buf_infos()
        )
        if row_ptrs:
            add(StateType.REQUEST_ROW, row_ptrs, row_lens, row_item_lens)

    # The recurrent state pool, when the KV pool does not describe it (a
    # window KV pool beside a state sub-pool).
    if StateType.MAMBA not in types and state_pool is not None:
        data_ptrs, data_lens, item_lens = state_pool.get_contiguous_buf_infos()
        if data_ptrs:
            dim = state_pool.get_state_dim_per_tensor()
            conv_shard_groups = state_pool.get_state_conv_shard_groups()
            slice_outer_counts = state_pool.get_state_slice_outer_counts()
            add(
                StateType.MAMBA,
                data_ptrs,
                data_lens,
                item_lens,
                dim,
                conv_shard_groups,
                slice_outer_counts,
            )

    if isinstance(owner_view, NPUMHATokenToKVPool) and owner_view.is_modelslim_mxfp8:
        add(
            StateType.BLOCK_SCALE,
            *owner_view.get_kv_scale_buf_infos(),
            layer_ids=owner_view.model_layer_ids,
        )

    first_label = len(entries)
    labels = {}
    entries.extend((label.state_type, label.region, None) for label in label_entries)

    regions = {}
    views = {}
    wire_entries = []
    for i, (state_type, region, view) in enumerate(entries):
        key = f"state{i}"
        regions[key] = region
        if view is not None:
            views[key] = view
        if i >= first_label:
            labels[key] = label_entries[i - first_label]
        wire_entries.append(WireEntry(sub_pool=key, part="", state_type=state_type))
    return _StaticStateEntries(
        owner_view=owner_view,
        regions=regions,
        views=views,
        wire_entries=tuple(wire_entries),
        labels=labels,
    )


def _kv_shard_rotation_bases(
    tree_cache: BasePrefixCache, batch: ScheduleBatch, prefix_lens_cpu: torch.Tensor
) -> list:
    """Per-request rotation bases ``b_i`` of the batch's chains, host-only.

    The owner class of position-page P is ``(b_i + P) % shard_size``. Rules:

    - Read through ``req.last_node`` at alloc time, never a value cached on
      the request: a ``checkpoint`` can rebind a chunked request onto
      another chain's canonical locs between chunks, changing the base. The
      read goes through ``tree_cache.rotation_base_of`` because the node
      handle is tree-specific (a NodeId on the unified tree).
    - A request without a cached prefix starts a new chain: the registered
      rule's base (new_chain_rotation_base), else None here — the
      allocator draws from the least-full class at that request's turn (so
      the draw sees earlier requests' pops in the same batch) and resolves
      the entry in place.
    - A radix-disabled cache keeps no nodes past the root, which carries no
      base; its chunked continuations fall back to the base recorded on the
      request at the previous chunk's alloc (no cross-request reuse, no
      rebind there).
    """
    assert batch is not None and len(batch.reqs) == len(prefix_lens_cpu)
    bases = []
    for i, req in enumerate(batch.reqs):
        if int(prefix_lens_cpu[i]) == 0:
            bases.append(new_chain_rotation_base(req.origin_input_ids))
            continue
        node_base = tree_cache.rotation_base_of(req.last_node)
        if node_base is not None:
            bases.append(node_base)
        else:
            assert req.kv_rotation_base is not None, (
                "sharded extend with a cached prefix but no rotation base: "
                "req.last_node carries none and the request recorded none "
                "at a previous alloc"
            )
            bases.append(req.kv_rotation_base)
    return bases
