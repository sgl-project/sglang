"""Decode time-slicing for first-token-starved waiters (--uniboost-preempt-wait-s).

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

import logging
import math
from typing import TYPE_CHECKING, Iterable, List, Optional, Sequence

import msgspec

from sglang.srt.layers.cp.base import is_cp_sharded_padded
from sglang.srt.layers.cp.utils import from_cp_sharded
from sglang.srt.managers.scheduler_components.prefill_admission import (
    CLIP_MAX_NEW_TOKENS,
    running_request_token_reserve,
)

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

logger = logging.getLogger(__name__)

# Arbitrary: one plan per second keeps a released decode's KV from being
# counted twice before the next admission pass has consumed it.
PREEMPT_COOLDOWN_S = 1.0
# Arbitrary bound on the waiter's head-of-queue slot (passes are tens of ms)
# when the released memory still does not fit it.
RESERVE_MAX_PASSES = 256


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
    # A streaming-session turn parks its KV row in the session slot on release,
    # so releasing it frees nothing.
    if req.session is not None and req.session.streaming:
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


class PrefixReleaseBudget:
    """Track virtual unlocks without changing the live tree."""

    def __init__(self, tree_cache: BasePrefixCache) -> None:
        self.tree_cache = tree_cache
        self.released_locks = {}
        self.retained_nodes = set()

    def retain_prefix(self, handle: object) -> int:
        """Keep a new match pinned and return its previously evictable tokens."""
        evictable = 0
        for node, tokens, refs in self.tree_cache.full_lock_path(handle):
            if node not in self.retained_nodes and refs == 0:
                evictable += tokens
            self.retained_nodes.add(node)
        return evictable

    def release(self, victim: Req) -> int:
        """Count the private tail and edges whose last lock this release drops."""
        freed = victim.kv.kv_allocated_len - victim.kv.cache_protected_len
        for node, tokens, refs in self.tree_cache.full_lock_path(victim.last_node):
            released = self.released_locks.get(node, 0) + 1
            self.released_locks[node] = released
            if released == refs and node not in self.retained_nodes:
                freed += tokens
        return freed


def plan_decode_preemption(
    *,
    now_s: float,
    waiting_queue: Iterable[Req],
    running_reqs: Sequence[Req],
    have_tokens: int,
    tree_cache: BasePrefixCache,
    new_token_ratio: float,
    page_size: int,
    wait_s: float,
    quantum_tokens: int,
    max_per_req: int,
    preferred_rid: Optional[str] = None,
    chunked_req: Optional[Req] = None,
    num_mixed_decode_tokens: int = 0,
) -> Optional[DecodePreemptionPlan]:
    """The fewest longest-attained decodes whose release lets the first
    starving waiter fit, or None when it already fits (its wait has another
    cause) or no eligible set covers the deficit. have_tokens is the pool's
    available plus evictable KV tokens before pinning the waiter's prefix."""
    target = _starving_target(
        waiting_queue, now_s=now_s, wait_s=wait_s, preferred_rid=preferred_rid
    )
    if target is None:
        return None
    reserves = [running_request_token_reserve(r, new_token_ratio) for r in running_reqs]
    # Admission re-matches against the live tree and pins the match before it
    # prices the remaining input. The match may have changed since ranking.
    target.init_next_round_input(tree_cache, cow_mamba=False)
    budget = PrefixReleaseBudget(tree_cache)
    have_tokens -= budget.retain_prefix(target.last_node)
    need = admission_need_tokens(target, page_size)
    chunked_charge = 0
    if chunked_req is not None:
        # The continuation gets the budget first. Allow for its entire
        # unprefilled tail and final decode reserve across chunk boundaries.
        remaining = len(chunked_req.full_untruncated_fill_ids) - chunked_req.extend_end
        paged_input = (max(remaining, 0) + page_size - 1) // page_size * page_size
        chunked_charge = (
            paged_input
            + min(chunked_req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS)
            + page_size
        )
    # With mixed chunks, PrefillBudget also charges one token per running
    # decode, so each released decode returns one more token.
    mixed_credit = 1 if num_mixed_decode_tokens > 0 else 0
    deficit = (
        need + chunked_charge + num_mixed_decode_tokens - (have_tokens - sum(reserves))
    )
    # PrefillBudget requires its charge to be strictly below the budget.
    if deficit < 0:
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
    if (
        sum(
            reserves[i] + running_reqs[i].kv.kv_allocated_len + mixed_credit
            for i in candidates
        )
        <= deficit
    ):
        return None

    chosen: List[int] = []
    freed = 0.0
    for i in candidates:
        chosen.append(i)
        freed += reserves[i] + budget.release(running_reqs[i]) + mixed_credit
        if freed > deficit:
            return DecodePreemptionPlan(
                target_rid=target.rid,
                target_wait_s=now_s - target.time_stats.wait_queue_entry_time,
                need_tokens=need,
                deficit_tokens=int(math.ceil(deficit)),
                victim_indices=tuple(chosen),
                freed_tokens=int(freed),
            )
    return None


class DecodePreemptor:
    """Per-scheduler state around plan_decode_preemption: the cooldown, the
    waiter's head-of-queue reservation and each request's release count and
    decode progress since its latest admission."""

    def __init__(
        self, *, wait_s: float, quantum_tokens: int, max_per_req: int, dp_rank: int
    ) -> None:
        self.wait_s = wait_s
        self.quantum_tokens = quantum_tokens
        self.max_per_req = max_per_req
        self.dp_rank = dp_rank
        self._last_plan_s = -math.inf
        self._target_rid: Optional[str] = None
        self._target_passes_left = 0

    @classmethod
    def maybe_create(
        cls,
        *,
        wait_s: float,
        quantum_tokens: int,
        max_per_req: int,
        dp_rank: int,
        attn_tp_size: int,
        attn_cp_size: int,
        pp_size: int,
        tree_supports_mamba: bool,
        tree_supports_swa: bool,
    ) -> Optional[DecodePreemptor]:
        if wait_s <= 0:
            return None
        # The trigger reads this rank's wall clock, so ranks that share one
        # waiting queue (attention TP, CP or PP > 1) could release different decodes.
        if attn_tp_size > 1 or attn_cp_size > 1 or pp_size > 1:
            raise ValueError(
                "--uniboost-preempt-wait-s requires attention TP size 1, attention CP size 1 and "
                "--pp-size 1 (use DP attention to run it with --tp-size > 1)"
            )
        # Releasing an unfinished request into the tree is a plain checkpoint
        # only for full attention; SWA and mamba keep per-request state outside it.
        if tree_supports_mamba or tree_supports_swa:
            raise ValueError(
                "--uniboost-preempt-wait-s requires a full-attention radix cache "
                "(no SWA or mamba components)"
            )
        return cls(
            wait_s=wait_s,
            quantum_tokens=quantum_tokens,
            max_per_req=max_per_req,
            dp_rank=dp_rank,
        )

    def maybe_plan(
        self,
        *,
        now_s: float,
        waiting_queue: Iterable[Req],
        running_reqs: Sequence[Req],
        have_tokens: int,
        tree_cache: BasePrefixCache,
        new_token_ratio: float,
        page_size: int,
        chunked_req: Optional[Req],
        num_mixed_decode_tokens: int = 0,
    ) -> Optional[DecodePreemptionPlan]:
        if now_s - self._last_plan_s < PREEMPT_COOLDOWN_S:
            return None
        # Attempts that form no plan are rate-limited too: the planner rescans
        # the queue and running decodes, and this runs on every decode step.
        self._last_plan_s = now_s
        return plan_decode_preemption(
            now_s=now_s,
            waiting_queue=waiting_queue,
            running_reqs=running_reqs,
            have_tokens=have_tokens,
            tree_cache=tree_cache,
            new_token_ratio=new_token_ratio,
            page_size=page_size,
            wait_s=self.wait_s,
            quantum_tokens=self.quantum_tokens,
            max_per_req=self.max_per_req,
            preferred_rid=self._target_rid,
            chunked_req=chunked_req,
            num_mixed_decode_tokens=num_mixed_decode_tokens,
        )

    def on_preempted(
        self, plan: DecodePreemptionPlan, preempted: Sequence[Req], now_s: float
    ) -> None:
        self._last_plan_s = now_s
        self._target_rid = plan.target_rid
        self._target_passes_left = RESERVE_MAX_PASSES
        for req in preempted:
            req.num_preemptions += 1
        logger.info(
            "decode preemption [dp %d]: waiter %s queued %.1f s needs %d tok "
            "(deficit %d); released %d decode(s) with output %s tok, ~%d tok freed",
            self.dp_rank,
            plan.target_rid,
            plan.target_wait_s,
            plan.need_tokens,
            plan.deficit_tokens,
            len(preempted),
            [len(r.output_ids) for r in preempted],
            plan.freed_tokens,
        )

    def promote_target(self, waiting_queue: Iterable[Req]) -> List[Req]:
        """The sorted queue with the reserved waiter moved to its head, so the
        released memory goes to it and the admission scan stops at it instead
        of letting later requests take that memory."""
        order = list(waiting_queue)
        if self._target_rid is None:
            return order
        idx = next((i for i, r in enumerate(order) if r.rid == self._target_rid), None)
        self._target_passes_left -= 1
        if idx is None or self._target_passes_left < 0:
            self._target_rid = None
            return order
        return [order[idx], *order[:idx], *order[idx + 1 :]]

    def on_admitted(self, reqs: Sequence[Req]) -> None:
        for req in reqs:
            req.preempt_resume_output_len = len(req.output_ids)
            if req.rid == self._target_rid:
                self._target_rid = None
