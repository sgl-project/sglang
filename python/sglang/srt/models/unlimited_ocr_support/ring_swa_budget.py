"""Prefill budget for Unlimited-OCR's per-request prompt+window ring."""

from __future__ import annotations

from typing import Mapping, Optional

from sglang.srt.hardware_backend.npu.ring_swa import ring_regions_of
from sglang.srt.layers.cp.base import is_cp_sharded_padded
from sglang.srt.layers.cp.utils import from_cp_sharded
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

    def available_chunk_tokens(self, chunk_limit: int) -> int | None:
        # The region is sized at admission; prefill chunks write into it.
        return chunk_limit if chunk_limit > 0 else None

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
    ) -> bool:
        if not self.state_slots_fit(state_slots):
            return False
        if cached_tokens > 0:
            # A continuation already owns its region.
            return True
        return self._uocr_ring_fits(extend_input_len)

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
    ) -> None:
        PrefillBudget.reserve(
            self,
            extend_input_len,
            max_new_tokens,
            extra_tokens=extra_tokens,
            state_slots=state_slots,
            request_rows=request_rows,
            unfinished_input_len=unfinished_input_len,
            deferred_max_new_tokens=deferred_max_new_tokens,
            commit_unfinished=commit_unfinished and not self.all_swa,
        )
        if not is_chunked_continuation:
            prompt_len = (
                raw_extend_input_len
                if raw_extend_input_len is not None
                else extend_input_len
            ) + unfinished_input_len
            need_pages = self.uocr_ring_regions.pages_for(prompt_len)
            self._uocr_ring_pending_pages.append(need_pages)
            self.swa_offset += need_pages * self.uocr_ring_regions.page_size
