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
"""Cross-stage KV quota guard for long uncached prefills.

Under long-context serving (e.g. 512K-1M context), a burst of concurrent cold
long prompts finishes prefill one by one and accumulates in ``DECODING`` while
holding large KV footprints locked. Because ``PrefillBudget`` treats evictable
radix-cache prefixes as free room, concurrent cold giants can evict warm
multi-turn sessions out of the radix cache, turning subsequent cached turns
into cold prefills (cache-thrashing collapse).

``LongPrefillKvQuotaGuard`` bounds the total logical KV footprint of active
cold-long requests across ``CHUNKED``, ``PREFILL_LAUNCHED``, and ``DECODING``
without manual lifetime counters:
- Active usage is derived once per prefill pass directly from the scheduler's
  live request owner lists (each request belongs to at most one ``ReqList``),
  so finishes, retractions, and aborts release quota automatically.
- Classification uses the post-match uncached suffix length
  (``total - prefix_len - host_hit_length``): short prompts and warm
  multi-turn conversations (even at 900K+ total context when mostly cached)
  are never throttled.
- When the cold-long quota is full, only excess cold-long candidates are
  skipped (candidate-local ``continue``), leaving subsequent short and warm
  requests free to admit and avoiding priority preemption of running decodes.
- Empty-quota progress guarantee: when active cold-long usage is 0, at least
  one cold-long request is always permitted even if its reservation exceeds
  ``quota_tokens``, preventing deadlock on tight ratios.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Iterable, Tuple

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req

logger = logging.getLogger(__name__)

# Matches PrefillAdder's decode reservation clip so cold-long logical pricing
# stays aligned with admission's own decode headroom bound.
_DEFAULT_CLIP_MAX_NEW_TOKENS = 4096


class LongPrefillPassTracker:
    """Per-pass quota tracker initialized from live KV-holding request owners."""

    def __init__(
        self,
        guard: LongPrefillKvQuotaGuard,
        active_tokens: int,
    ) -> None:
        self.guard = guard
        self.active_tokens = active_tokens
        self.deferred_in_pass = 0

    def may_exceed_quota(self, req: Req) -> bool:
        """Fast pre-match upper-bound check used before priority preemption."""
        if self.active_tokens <= 0:
            return False
        total_prompt = len(req.full_untruncated_fill_ids)
        if total_prompt < self.guard.token_threshold:
            return False
        reservation = self.guard.price_request(req)
        return self.active_tokens + reservation > self.guard.quota_tokens

    def can_admit(self, req: Req) -> Tuple[bool, int]:
        """Return ``(allowed, planned_reservation)`` for a freshly matched candidate."""
        reservation = self.guard.classify_and_price(req)
        if reservation <= 0:
            return True, 0
        # Empty-quota progress guarantee: always admit at least one cold-long
        # request when none is active so the queue can never deadlock.
        if self.active_tokens <= 0:
            return True, reservation
        if self.active_tokens + reservation <= self.guard.quota_tokens:
            return True, reservation
        self.deferred_in_pass += 1
        self.guard.deferred_admissions_total += 1
        return False, reservation

    def record_committed(self, req: Req, planned_reservation: int) -> None:
        """Stamp the frozen logical reservation on a newly admitted request.

        If a HiCache host-hit promise fell back to a smaller actual load during
        ``add_one_req``, re-check uncached work against the threshold so a
        request that became cold-long on fallback is still accounted for.
        """
        reservation = planned_reservation
        if reservation <= 0:
            actual_uncached = max(
                0, len(req.full_untruncated_fill_ids) - int(req.prefix_len)
            )
            if actual_uncached >= self.guard.token_threshold:
                reservation = self.guard.price_request(req)
        if reservation > 0:
            req.long_prefill_kv_reservation = reservation
            self.active_tokens += reservation


class LongPrefillKvQuotaGuard:
    """Bounds concurrent cold-long KV occupancy across prefill and decode stages."""

    def __init__(
        self,
        *,
        quota_ratio: float,
        token_threshold: int,
        max_total_num_tokens: int,
        context_len: int,
        clip_max_new_tokens: int = _DEFAULT_CLIP_MAX_NEW_TOKENS,
    ) -> None:
        if not (0.0 < quota_ratio <= 1.0):
            raise ValueError(f"quota_ratio must be in (0, 1], got {quota_ratio}")
        if token_threshold <= 0:
            raise ValueError(f"token_threshold must be positive, got {token_threshold}")
        if max_total_num_tokens <= 0:
            raise ValueError(
                f"max_total_num_tokens must be positive, got {max_total_num_tokens}"
            )
        self.quota_ratio = float(quota_ratio)
        self.token_threshold = int(token_threshold)
        self.max_total_num_tokens = int(max_total_num_tokens)
        self.context_len = int(context_len)
        self.clip_max_new_tokens = int(clip_max_new_tokens)
        self.quota_tokens = max(1, int(self.max_total_num_tokens * self.quota_ratio))
        self.deferred_admissions_total = 0

        if self.context_len > self.quota_tokens:
            logger.warning(
                "Long-prefill KV quota (%d tokens = %.2f * %d) is smaller than "
                "context_len (%d). At most one max-length cold request will be "
                "admitted at a time via the empty-quota progress guarantee.",
                self.quota_tokens,
                self.quota_ratio,
                self.max_total_num_tokens,
                self.context_len,
            )

    @staticmethod
    def active_reserved_tokens(owner_lists: Iterable[Iterable[Req]]) -> int:
        """Sum frozen cold-long KV reservations across live KV-holding owner lists."""
        total = 0
        for req_list in owner_lists:
            for req in req_list:
                reserved = int(getattr(req, "long_prefill_kv_reservation", 0) or 0)
                if reserved > 0:
                    total += reserved
        return total

    def price_request(self, req: Req) -> int:
        """Conservative logical KV footprint of a cold-long request."""
        total_prompt = len(req.full_untruncated_fill_ids)
        raw_max_new = getattr(req.sampling_params, "max_new_tokens", 0) or 0
        max_new = min(max(0, int(raw_max_new)), self.clip_max_new_tokens)
        return max(1, min(self.context_len, total_prompt + max_new))

    def classify_and_price(self, req: Req) -> int:
        """Return logical reservation if ``req`` is cold-long, else 0."""
        total_prompt = len(req.full_untruncated_fill_ids)
        prefix_len = int(getattr(req, "prefix_len", 0) or 0)
        host_hit = int(getattr(req, "host_hit_length", 0) or 0)
        uncached = max(0, total_prompt - prefix_len - host_hit)
        if uncached < self.token_threshold:
            return 0
        return self.price_request(req)

    def begin_pass(
        self,
        *owner_lists: Iterable[Req],
    ) -> LongPrefillPassTracker:
        """Snapshot active cold-long KV usage at the start of a prefill pass."""
        active = self.active_reserved_tokens(owner_lists)
        return LongPrefillPassTracker(self, active)
