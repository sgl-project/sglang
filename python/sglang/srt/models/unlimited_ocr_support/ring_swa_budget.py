"""Prefill budget for Unlimited-OCR's per-request prompt+window ring."""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping, Optional

import msgspec

from sglang.srt.hardware_backend.npu.ring_swa import ring_regions_of
from sglang.srt.layers.cp.base import is_cp_sharded_padded
from sglang.srt.layers.cp.utils import from_cp_sharded
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand, PrefillCost, PrefillWrite
from sglang.srt.mem_cache.prefill_budget import PrefillBudget, SWAPrefillBudget


class UocrRingSWAPrefillBudget(SWAPrefillBudget):
    """SWA budget whose capacity is packed prompt+ring regions, not page rows."""

    def __init__(self, *args, all_swa=False, **kwargs):
        super().__init__(*args, all_swa=all_swa, **kwargs)
        self.uocr_ring_regions = ring_regions_of(self.allocator)
        if self.uocr_ring_regions is None:
            raise ValueError(
                "UocrRingSWAPrefillBudget requires the Unlimited-OCR ring allocator"
            )
        self._uocr_ring_pending_pages: list[int] = []

    @property
    def remaining_window_tokens(self):
        global_swa_available_size = self.allocator.swa_available_size()
        if is_cp_sharded_padded():
            global_swa_available_size = from_cp_sharded(global_swa_available_size)
        return global_swa_available_size - self.swa_offset

    @property
    def remaining_total(self):
        return self.remaining_window_tokens

    @property
    def remaining_current(self):
        return self.remaining_window_tokens

    def _uocr_ring_fits(self, prompt_len: int) -> bool:
        regions = self.uocr_ring_regions
        need_pages = regions.pages_for(prompt_len)
        return regions.can_fit_pages(need_pages, self._uocr_ring_pending_pages)

    def _uocr_region_tokens(self, prompt_len: int) -> int:
        regions = self.uocr_ring_regions
        return regions.pages_for(prompt_len) * regions.page_size

    def price(self, write: PrefillWrite) -> PrefillCost:
        # The ring pool is a pure-SWA pool: the full-pool offsets are unused,
        # while the window demand carries the whole packed prompt+window region.
        full = PrefillBudget.price(
            self,
            msgspec.structs.replace(write, commit_unfinished=False)
            if self.all_swa and write.commit_unfinished
            else write,
        )
        region_tokens = 0
        if not write.is_chunked_continuation:
            region_tokens = self._uocr_region_tokens(
                write.extend_input_len + write.unfinished_input_len
            )
        # A cached prefix already owns its region and only pays for its chunk.
        required_tokens = region_tokens if write.cached_tokens == 0 else 0
        window = BaseSWAKVPool.WINDOW_SUB_POOL

        def with_window(demand: KVDemand, tokens: int) -> KVDemand:
            return KVDemand(
                demand.full_tokens,
                MappingProxyType({window: tokens}),
                demand.state_slots,
                demand.request_rows,
            )

        return PrefillCost(
            step=with_window(full.step, region_tokens),
            committed=with_window(full.committed, region_tokens),
            required=with_window(full.required, required_tokens),
        )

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
        decode_projection=None,
        credited_window_tokens: Optional[Mapping[str, int]] = None,
    ) -> tuple[bool, int | None]:
        self.block_unschedulable = False
        if not self.state_slots_fit(state_slots):
            return False, None
        if not self._uocr_ring_fits(input_tokens):
            return False, None
        return True, chunk_limit

    def available_chunk_tokens(
        self, chunk_limit: int, *, decode_projection=None
    ) -> int | None:
        # The region is sized at admission; prefill chunks write into it.
        return chunk_limit if chunk_limit > 0 else None

    def can_allocate_prefill(
        self,
        cost: PrefillCost,
    ) -> bool:
        if not self.state_slots_fit(cost.required.state_slots):
            return False
        tokens = max(cost.required.window_tokens.values(), default=0)
        if tokens <= 0:
            # A continuation already owns its region.
            return True
        regions = self.uocr_ring_regions
        return regions.can_fit_pages(
            tokens // regions.page_size, self._uocr_ring_pending_pages
        )

    def reserve(self, cost: PrefillCost) -> None:
        PrefillBudget.reserve(self, cost)
        tokens = max(cost.committed.window_tokens.values(), default=0)
        if tokens > 0:
            self._uocr_ring_pending_pages.append(
                tokens // self.uocr_ring_regions.page_size
            )
            self.swa_offset += tokens
