"""UniBoost decode time-slicing for first-token-starved waiters.

Under KV-memory pressure the queue-wait tail is set by memory, not by order:
the waiting head needs device KV that long-running decodes hold, and output
lengths are heavy-tailed, so the request that has decoded the most is expected
to hold its KV the longest. When a request still waiting for its first token
has queued for wait_s and the pool cannot fit it, the scheduler releases the
longest-attained decodes into the radix tree (the finished-request KV
lifecycle, so each resumes from its own cached KV) and puts the waiter at the
head of the next admission pass.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req


def is_preemptible(req: Req, *, quantum_tokens: int, max_per_req: int) -> bool:
    # retract_decode aborts beam groups instead of retracting them, and an
    # input_embeds request that has streamed output cannot re-prefill.
    if req.finished() or req.beam_group is not None or not req.resumable_by_reprefill:
        return False
    if req.num_preemptions >= max_per_req:
        return False
    # The quantum doubles per release, so every request keeps progressing.
    decoded = len(req.output_ids) - req.preempt_resume_output_len
    return decoded >= quantum_tokens << req.num_preemptions


def _token_prefix(req: Req, n: int):
    ids = req.origin_input_ids
    return ids[:n] if n <= len(ids) else [*ids, *req.output_ids][:n]


def _common_prefix_len(a: Req, b: Req, limit: int) -> int:
    pa, pb = _token_prefix(a, limit), _token_prefix(b, limit)
    # Block compares first; only the mismatching block is scanned per token.
    for lo in range(0, limit, 4096):
        hi = min(lo + 4096, limit)
        if list(pa[lo:hi]) != list(pb[lo:hi]):
            return lo + next(
                i for i, (x, y) in enumerate(zip(pa[lo:hi], pb[lo:hi])) if x != y
            )
    return limit


def released_tokens(victim: Req, lockers: Iterable[Req], page_size: int) -> int:
    """KV tokens that releasing victim makes free or evictable: its own KV plus
    the part of its tree prefix [0, cache_protected_len) that no locker (a
    request that stays) also locks. A locker locks its own protected prefix, so
    it shares the victim's lock up to their common token prefix."""
    protected = victim.kv.cache_protected_len
    still_locked = 0
    for other in lockers:
        limit = min(protected, other.kv.cache_protected_len)
        if other is not victim and limit > still_locked:
            still_locked = max(still_locked, _common_prefix_len(victim, other, limit))
    return victim.kv.kv_allocated_len - (still_locked - still_locked % page_size)
