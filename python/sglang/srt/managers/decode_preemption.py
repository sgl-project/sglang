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

import math
from typing import TYPE_CHECKING, Iterable, List, Optional, Sequence

import msgspec

from sglang.srt.layers.cp.base import is_cp_sharded_padded
from sglang.srt.layers.cp.utils import from_cp_sharded
from sglang.srt.managers.schedule_policy import (
    CLIP_MAX_NEW_TOKENS,
    running_request_token_reserve,
)

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


class DecodePreemptionPlan(msgspec.Struct, frozen=True, kw_only=True):
    target_rid: str
    target_wait_s: float
    need_tokens: int
    deficit_tokens: int
    # Indices into the running batch's reqs, in release order.
    victim_indices: tuple[int, ...]
    freed_tokens: int


def available_and_evictable_tokens(
    *, allocator: BaseTokenToKVPoolAllocator, tree_cache: BasePrefixCache
) -> int:
    """PrefillBudget's free pool for a full-attention tree: free plus evictable
    KV tokens, the allocator side in global (CP-unsharded) tokens."""
    available = allocator.available_size()
    if is_cp_sharded_padded():
        available = from_cp_sharded(available)
    return available + tree_cache.evictable_size()


def admission_need_tokens(req: Req, page_size: int) -> int:
    """The full-attention part of PrefillAdder._prefill_charge for a waiting
    request: everything past its device prefix (host hits load into fresh
    device slots), the clipped decode reservation and one page of alignment."""
    max_new = min(
        max(req.sampling_params.max_new_tokens - len(req.output_ids), 0),
        CLIP_MAX_NEW_TOKENS,
    )
    seq_len = len(req.origin_input_ids) + len(req.output_ids)
    return seq_len - req.prefix_len + max_new + page_size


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


def _starving_target(
    waiting_queue: Iterable[Req],
    *,
    now_s: float,
    wait_s: float,
    preferred_rid: Optional[str],
) -> Optional[Req]:
    def starving(req: Req) -> bool:
        # Generated output means the first token was delivered (a released or
        # retracted decode); only first-token waiters trigger a release.
        # wait_queue_entry_time is perf_counter-based; 0.0 means never queued.
        entered = req.time_stats.wait_queue_entry_time
        return not req.output_ids and entered > 0.0 and now_s - entered >= wait_s

    starving_reqs = [r for r in waiting_queue if starving(r)]
    preferred = [r for r in starving_reqs if r.rid == preferred_rid]
    return (preferred or starving_reqs or [None])[0]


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


def plan_decode_preemption(
    *,
    now_s: float,
    waiting_queue: Iterable[Req],
    running_reqs: Sequence[Req],
    have_tokens: int,
    new_token_ratio: float,
    page_size: int,
    wait_s: float,
    quantum_tokens: int,
    max_per_req: int,
    preferred_rid: Optional[str] = None,
    chunked_req: Optional[Req] = None,
) -> Optional[DecodePreemptionPlan]:
    """The fewest longest-attained decodes whose release lets the first
    starving waiter fit, or None when it already fits (its wait has another
    cause) or no eligible set covers the deficit. have_tokens is the pool's
    available plus evictable KV tokens; the in-flight chunked_req also locks a
    tree prefix."""
    target = _starving_target(
        waiting_queue, now_s=now_s, wait_s=wait_s, preferred_rid=preferred_rid
    )
    if target is None:
        return None
    reserves = [running_request_token_reserve(r, new_token_ratio) for r in running_reqs]
    need = admission_need_tokens(target, page_size)
    deficit = need - (have_tokens - sum(reserves))
    if deficit <= 0:
        return None

    # Least attained service first: the most decoded output; heavy-tailed
    # outputs make it the longest expected remaining hold.
    candidates = sorted(
        (
            i
            for i, r in enumerate(running_reqs)
            if is_preemptible(r, quantum_tokens=quantum_tokens, max_per_req=max_per_req)
        ),
        key=lambda i: (
            -len(running_reqs[i].output_ids),
            -len(running_reqs[i].origin_input_ids),
        ),
    )
    other_lockers = [] if chunked_req is None else [chunked_req]
    chosen: List[int] = []
    freed = 0.0
    for i in candidates:
        chosen.append(i)
        # Chosen victims no longer lock: a prefix only they share frees once,
        # credited to the last of them.
        stays = [r for j, r in enumerate(running_reqs) if j not in chosen]
        freed += reserves[i] + released_tokens(
            running_reqs[i], [*stays, *other_lockers], page_size
        )
        if freed >= deficit:
            return DecodePreemptionPlan(
                target_rid=target.rid,
                target_wait_s=now_s - target.time_stats.wait_queue_entry_time,
                need_tokens=need,
                deficit_tokens=int(math.ceil(deficit)),
                victim_indices=tuple(chosen),
                freed_tokens=int(freed),
            )
    return None
