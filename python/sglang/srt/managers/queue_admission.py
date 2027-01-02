from __future__ import annotations

from collections.abc import Collection
from heapq import nlargest
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req


def select_queue_evictions(
    *,
    waiting_queue: Collection[Req],
    incoming: Req,
    max_requests: int | None,
    max_tokens: int | None,
    enable_priority: bool,
    low_priority_values_first: bool,
) -> list[Req] | None:
    # None rejects the incoming request. An empty list admits it without eviction.
    excess_requests = 0
    if max_requests is not None:
        if max_requests <= 0:
            return None
        excess_requests = len(waiting_queue) + 1 - max_requests
        if excess_requests > 0 and not enable_priority:
            return None
    excess_tokens = 0
    if max_tokens is not None:
        remaining = max_tokens - len(incoming.origin_input_ids)
        if remaining < 0:
            return None
        excess_tokens = (
            sum(len(req.origin_input_ids) for req in waiting_queue) - remaining
        )

    if excess_requests <= 0 and excess_tokens <= 0:
        return []
    if not enable_priority:
        return None

    sign = 1 if low_priority_values_first else -1
    priority = sign * incoming.priority
    eligible = (req for req in waiting_queue if sign * req.priority > priority)

    def eviction_key(req: Req) -> tuple[int, float]:
        return sign * req.priority, req.time_stats.wait_queue_entry_time

    if excess_tokens <= 0:
        victims = nlargest(excess_requests, eligible, key=eviction_key)
        return victims if len(victims) == excess_requests else None

    candidates = list(eligible)
    if (
        len(candidates) < excess_requests
        or sum(len(req.origin_input_ids) for req in candidates) < excess_tokens
    ):
        return None
    candidates.sort(key=eviction_key, reverse=True)
    for count, req in enumerate(candidates, start=1):
        excess_tokens -= len(req.origin_input_ids)
        if count >= excess_requests and excess_tokens <= 0:
            return candidates[:count]
    return None
