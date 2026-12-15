# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prefill admission budget over the SCALA allocator's page quarantine.

Radix admission counts evictable pages, but a SCALA eviction only quarantines
physical pages until the preceding immutable transfer consumer retires.  The
budget therefore keeps quarantined pages as logical capacity and adds a
physical gate, ``reserve_pages``, that a prefill pass asks before it commits a
candidate.
"""

from __future__ import annotations

from sglang.srt.mem_cache.common import evict_from_tree_cache
from sglang.srt.mem_cache.prefill_budget import PrefillBudget


class ScalaPrefillBudget(PrefillBudget):
    # Gate state of one prefill pass (the adder builds one budget per pass).
    reserved_tokens = 0
    reclaim_pending = False

    def _available_and_evictable(self):
        return (
            super()._available_and_evictable() + self.allocator.scala_quarantined_size
        )

    def reserve_pages(self, *, prefix_len: int, seq_len: int) -> bool:
        """Reserve immediately allocatable pages for one prefill candidate.

        The first candidate that needs quarantined pages defers this prefill
        unit (``reclaim_pending``); the retirement boundary publishes them.
        Later candidates stop the current batch rather than over-committing it.
        """
        allocator = self.allocator
        # Round with the allocator's page, not the radix page: under DCP the
        # allocator charges page_size x dcp_size for every page a request opens.
        page_size = allocator.page_size
        pages_before = -(-prefix_len // page_size)
        pages_after = -(-seq_len // page_size)
        candidate_tokens = (pages_after - pages_before) * page_size
        required_tokens = self.reserved_tokens + candidate_tokens
        available_tokens = allocator.available_size()
        if available_tokens >= required_tokens:
            self.reserved_tokens = required_tokens
            return True

        # A non-empty candidate list is already safe to launch. Do not evict
        # for another request and then discard the batch's persistent locks.
        if self.reserved_tokens:
            return False

        quarantined_tokens = allocator.scala_quarantined_size
        if available_tokens + quarantined_tokens < required_tokens:
            evict_from_tree_cache(self.tree_cache, required_tokens)
            available_tokens = allocator.available_size()
            quarantined_tokens = allocator.scala_quarantined_size

        if available_tokens < required_tokens <= available_tokens + quarantined_tokens:
            self.reclaim_pending = True
        return False
