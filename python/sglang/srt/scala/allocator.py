# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Paged KV allocator that names every page by its host identity.

SCALA streams canonical rows of a page between pinned host memory and the HBM
arenas, so the engine has to know which physical page ids a request owns
without reading a device tensor back.  This allocator keeps a host shadow of
the native free list (same order, so the pages an allocation hands out are
known on the CPU), records the pages of each allocation for the membership
ledger, and accepts frees only by host page id.

Freed pages are not reusable at once: an immutable transfer program launched
before the free may still read or write them.  They wait in a two-epoch
quarantine that ``retire_scala_pages`` advances at step boundaries, and only
then return to the native free list.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Optional, Tuple

import torch

from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator


class ScalaPagedTokenToKVPoolAllocator(PagedTokenToKVPoolAllocator):
    _scala_host_shadow_enabled = True

    def clear(self):
        super().clear()
        self._scala_free_pages_cpu = list(range(1, self.num_pages + 1))
        self._scala_release_pages_cpu: list[int] = []
        self._scala_allocated_pages: tuple[int, ...] = ()
        self._scala_free_group_pages: set[int] = set()
        self._scala_pending_pages: set[int] = set()
        self._scala_retired_pages: set[int] = set()

    # -- allocation -----------------------------------------------------------

    def merge_and_sort_free(self):
        if self._scala_release_pages_cpu:
            self._scala_free_pages_cpu = sorted(
                self._scala_free_pages_cpu + self._scala_release_pages_cpu
            )
            self._scala_release_pages_cpu = []
        super().merge_and_sort_free()
        if self.debug_mode:
            self._debug_check_scala_shadow()

    def _scala_free_page_count(self) -> int:
        return len(self.free_pages) + self.num_staged_pages

    def _record_scala_allocated_pages(self, num_pages: int) -> None:
        if num_pages == 0:
            # Most decode steps open no page; re-slicing the free list below
            # is O(free pages) (about 3 ms at 1M pages), so skip it.
            return
        pages = tuple(self._scala_free_pages_cpu[:num_pages])
        if len(pages) != num_pages:
            raise RuntimeError("SCALA host page shadow ran out of pages")
        self._scala_free_pages_cpu = self._scala_free_pages_cpu[num_pages:]
        self._scala_allocated_pages += pages

    def alloc(self, need_size: int):
        before = self._scala_free_page_count()
        out_indices = super().alloc(need_size)
        if out_indices is not None:
            self._record_scala_allocated_pages(before - self._scala_free_page_count())
        return out_indices

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        num_new_pages: int = None,
    ):
        before = self._scala_free_page_count()
        out_indices = super().alloc_extend(
            prefix_lens,
            prefix_lens_cpu,
            seq_lens,
            seq_lens_cpu,
            last_loc,
            extend_num_tokens,
            num_new_pages,
        )
        if out_indices is not None:
            self._record_scala_allocated_pages(before - self._scala_free_page_count())
        return out_indices

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: Optional[torch.Tensor],
        req_to_token_write: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        swa: Optional[Tuple[PagedTokenToKVPoolAllocator, torch.Tensor]] = None,
    ):
        if req_to_token_write is not None or swa is not None:
            raise RuntimeError(
                "SCALA decode allocation supports neither the fused request-table "
                "write nor a sliding-window pool"
            )
        before = self._scala_free_page_count()
        out_indices = super().alloc_decode(seq_lens, seq_lens_cpu, last_loc)
        if out_indices is not None:
            self._record_scala_allocated_pages(before - self._scala_free_page_count())
        return out_indices

    def take_scala_allocated_pages(self) -> tuple[int, ...]:
        """Host ids of the pages handed out since the last call, in order."""
        pages = self._scala_allocated_pages
        self._scala_allocated_pages = ()
        return pages

    # -- frees ----------------------------------------------------------------

    def _checked_scala_pages(self, host_page_ids: Sequence[int]) -> tuple[int, ...]:
        pages = tuple(int(page_id) for page_id in host_page_ids)
        if not pages:
            raise RuntimeError("SCALA free has no host physical-page ids")
        seen: set[int] = set()
        duplicate: set[int] = set()
        for page in pages:
            if (
                page in seen
                or page in self._scala_free_group_pages
                or page in self._scala_pending_pages
                or page in self._scala_retired_pages
            ):
                duplicate.add(page)
            seen.add(page)
        if duplicate:
            raise RuntimeError(
                f"SCALA page retired more than once: {sorted(duplicate)}"
            )
        return pages

    def free(
        self,
        free_index: torch.Tensor,
        *,
        host_page_ids: Sequence[int] | None = None,
    ):
        """Quarantine the pages named by the immutable in-flight transfer plan;
        ``free_index`` only says whether there is anything to free."""
        if free_index.numel() == 0:
            return
        if host_page_ids is None:
            raise RuntimeError("SCALA frees require host physical-page ids")
        pages = self._checked_scala_pages(host_page_ids)
        if self.free_group is None:
            self._scala_pending_pages.update(pages)
        else:
            self._scala_free_group_pages.update(pages)

    def free_segment(self, free_index: torch.Tensor, *, start_pos: int):
        if free_index.numel() == 0:
            return
        # SCALA pages are quarantined by physical id; a segment free would
        # release them behind the host shadow's back.
        raise RuntimeError("SCALA frees require host physical-page ids (use free)")

    def free_page_ids(self, page_ids: torch.Tensor):
        if page_ids.numel() == 0:
            return
        raise RuntimeError("SCALA frees require host physical-page ids (use free)")

    def free_group_begin(self):
        super().free_group_begin()
        self._scala_free_group_pages = set()

    def free_group_end(self):
        super().free_group_end()
        self._scala_pending_pages.update(self._scala_free_group_pages)
        self._scala_free_group_pages = set()

    # -- quarantine -----------------------------------------------------------

    def _release_scala_pages(self, host_page_ids: Iterable[int]) -> None:
        pages = sorted(host_page_ids)
        self._release_page_ids(
            torch.tensor(pages, dtype=torch.int64, device=self.device)
        )
        if self.need_sort:
            self._scala_release_pages_cpu.extend(pages)
        else:
            self._scala_free_pages_cpu = pages + self._scala_free_pages_cpu
        if self.debug_mode:
            self._debug_check_scala_shadow()

    def retire_scala_pages(self, *, has_inflight_consumer: bool) -> None:
        """Advance the fixed two-epoch SCALA reclamation quarantine.

        With overlap, result processing for U-1 runs after U was launched. A
        page freed by U-1 is therefore held through U and released only when
        U's result is processed. Without a one-ahead consumer, both epochs are
        safe to release immediately.
        """
        if has_inflight_consumer:
            releasable = self._scala_retired_pages
            self._scala_retired_pages = self._scala_pending_pages
            self._scala_pending_pages = set()
        else:
            releasable = self._scala_retired_pages | self._scala_pending_pages
            self._scala_retired_pages = set()
            self._scala_pending_pages = set()
        if releasable:
            self._release_scala_pages(releasable)

    @property
    def scala_quarantined_page_count(self) -> int:
        return len(self._scala_pending_pages) + len(self._scala_retired_pages)

    @property
    def scala_quarantined_size(self) -> int:
        """Token capacity recoverable at the next safe scheduling boundary."""
        return self.scala_quarantined_page_count * self.page_size

    # -- capacity -------------------------------------------------------------

    def owner_available_size(self):
        # Quarantined pages are already logically free: eviction shortfalls
        # credit them, allocation checks (available_size) do not.
        return self.available_size() + self.scala_quarantined_size

    def create_prefill_budget(self, tree_cache, *, num_mixed_decode_tokens=0):
        from sglang.srt.scala.prefill_budget import ScalaPrefillBudget

        return ScalaPrefillBudget(
            self, tree_cache, num_mixed_decode_tokens=num_mixed_decode_tokens
        )

    def _debug_check_scala_shadow(self) -> None:
        assert self._scala_free_pages_cpu == self.free_pages.tolist()
        staged = [page for ids in self.staged_pages for page in ids.tolist()]
        assert self._scala_release_pages_cpu == staged
