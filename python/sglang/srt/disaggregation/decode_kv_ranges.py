"""Page boundaries shared by decode admission and KV source selection."""

from __future__ import annotations

import msgspec


class DecodeRestoreLimits(msgspec.Struct, frozen=True, kw_only=True):
    l1_prefix_len: int
    available_l2: int
    available_l3: int
    page_size: int  # Physical storage page.
    align_size: int  # Logical transfer boundary, including DCP scaling.
    prefetch_threshold: int
    load_back_threshold: int

    def budget(
        self, *, fill_len: int | None, ratio: float, max_pages: int | None
    ) -> int:
        available = self.available_l2 + self.available_l3
        if fill_len is not None:
            available = min(available, max(0, fill_len - self.l1_prefix_len))
        if ratio < 1.0:  # NaN, like an unset ratio, keeps the full budget.
            available = int(available * max(0.0, ratio))
        if max_pages is not None:
            # The allocator already includes DCP scaling in the logical page.
            available = min(available, max(0, max_pages) * self.align_size)
        return available

    def _aligned_tokens(self, tokens: int) -> int:
        # Align the absolute handoff to prefill, even for a partial L1 page.
        end = self.l1_prefix_len + tokens
        return max(0, tokens - end % self.align_size)

    def split(self, target_tokens: int) -> tuple[int, int]:
        """A single cut keeps L3 contiguous with the full L2 hit."""
        total = self._aligned_tokens(
            min(target_tokens, self.available_l2 + self.available_l3)
        )
        l2 = min(total, self.available_l2)
        l3 = total - l2
        if l3 and (l3 < self.prefetch_threshold or l3 % self.page_size):
            l2 = self._aligned_tokens(l2)
            l3 = 0
        if l2 + l3 < self.load_back_threshold:
            return 0, 0
        return l2, l3
