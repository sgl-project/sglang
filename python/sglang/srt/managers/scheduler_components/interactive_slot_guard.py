# Copyright 2023-2026 SGLang Team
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
# ==============================================================================
"""Deterministic running-slot reservation for interactive requests.

Reserves the top ``reserved_slots`` entries of the scheduler's running-request
admission cap for short or high-prefix-reuse interactive requests so bulk
long-generation traffic cannot saturate every running slot and queue short
interactive turns behind long generations.

Every decision depends solely on integer request attributes (input/output
length, matched prefix length, and ``max_new_tokens``) so all TP/CP ranks
reach identical scheduling decisions without wall-clock or priority headers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req


# Minimum prefix reuse ratio (80% = 8/10, equivalently cached >= 4 * uncached)
# and minimum cached prefix length (1024 tokens) for a longer multi-turn
# request with unconstrained output length to qualify for a reserved
# interactive slot.
_WARM_REUSE_NUMERATOR = 8
_WARM_REUSE_DENOMINATOR = 10
_MIN_WARM_PREFIX_TOKENS = 1024


class InteractiveSlotGuard:
    """Partitions the running-request admission cap into ordinary and reserved slots."""

    def __init__(
        self,
        *,
        reserved_slots: int,
        max_uncached_tokens: int = 8192,
        max_new_tokens: int = 512,
    ) -> None:
        if reserved_slots <= 0:
            raise ValueError(f"reserved_slots must be positive, got {reserved_slots}")
        if max_uncached_tokens <= 0:
            raise ValueError(
                f"max_uncached_tokens must be positive, got {max_uncached_tokens}"
            )
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")
        self.reserved_slots = reserved_slots
        self.max_uncached_tokens = max_uncached_tokens
        self.max_new_tokens = max_new_tokens

    def ordinary_cap(self, admission_cap: int) -> int:
        """Maximum running requests ordinary (non-interactive) traffic may occupy.

        Always leaves at least one ordinary slot so bulk requests can never
        starve even if a runtime cap (``--max-running-requests-cap``) lowers
        ``admission_cap`` below ``reserved_slots + 1``.
        """
        if admission_cap <= 1:
            return admission_cap
        return max(1, admission_cap - self.reserved_slots)

    def in_reserved_zone(self, active_count: int, admission_cap: int) -> bool:
        """Whether ``active_count`` has reached or exceeded the ordinary cap."""
        return active_count >= self.ordinary_cap(admission_cap)

    @staticmethod
    def _req_max_new_tokens(req: Req) -> Optional[int]:
        sampling_params = getattr(req, "sampling_params", None)
        if sampling_params is None:
            return None
        return getattr(sampling_params, "max_new_tokens", None)

    @staticmethod
    def _req_total_tokens(req: Req) -> int:
        return len(req.origin_input_ids) + len(req.output_ids)

    @staticmethod
    def _req_cached_tokens(req: Req) -> int:
        prefix_len = int(getattr(req, "prefix_len", 0) or 0)
        host_hit_len = int(getattr(req, "host_hit_length", 0) or 0)
        return max(0, prefix_len + host_hit_len)

    def can_never_qualify(self, req: Req) -> bool:
        """Fast pre-match check for requests that cannot qualify regardless of cache hit.

        A short prompt (``total <= max_uncached_tokens``) qualifies only when
        its ``max_new_tokens`` is bounded within ``(0, max_new_tokens]``, so
        bulk short-prompt long-generation requests can be skipped before radix
        prefix matching. A longer prompt (``total > max_uncached_tokens``) can
        qualify only via warm prefix reuse, which requires at least
        ``_MIN_WARM_PREFIX_TOKENS`` cached tokens.
        """
        total = self._req_total_tokens(req)
        if total > self.max_uncached_tokens:
            return total < _MIN_WARM_PREFIX_TOKENS
        limit = self._req_max_new_tokens(req)
        return not (limit is not None and 0 < limit <= self.max_new_tokens)

    def is_interactive(self, req: Req) -> bool:
        """Post-match deterministic classification for reserved-slot eligibility.

        A candidate qualifies if either:
        1. Short interactive turn: ``total <= max_uncached_tokens`` and
           ``0 < max_new_tokens <= max_new_tokens``; or
        2. Warm multi-turn continuation: ``total > max_uncached_tokens`` with
           small uncached delta (``uncached <= max_uncached_tokens``), at least
           ``_MIN_WARM_PREFIX_TOKENS`` (1024) cached tokens, and high prefix
           reuse (``cached / total >= 0.8``, equivalently
           ``cached >= 4 * uncached``).
        """
        total = self._req_total_tokens(req)
        if total <= self.max_uncached_tokens:
            limit = self._req_max_new_tokens(req)
            return limit is not None and 0 < limit <= self.max_new_tokens

        cached = min(total, self._req_cached_tokens(req))
        uncached = total - cached
        return (
            uncached <= self.max_uncached_tokens
            and cached >= _MIN_WARM_PREFIX_TOKENS
            and cached * _WARM_REUSE_DENOMINATOR >= total * _WARM_REUSE_NUMERATOR
        )
