"""Main's PD-decode shared-memory admission, frozen verbatim at sglang
`f3b5548998` (the commit A1 is built on). A1 deleted these count-from-zero
branches and `ChainAllocator.prealloc_fits`; the equivalence test
(`test_pd_decode_admission_budget.py`) binds the copies here onto a decode
queue and checks that A1's `ChainPrefillBudget` gives the same offsets and the
same admission verdicts in every state.

Pasted from main and left otherwise untouched; only the `prealloc_fits` receiver
is renamed `self` -> `allocator`. The repo's ruff hook normalizes whitespace and
one redundant paren pair on commit, so the match is token- not byte-exact, but no
expression is changed (verified against `f3b5548998` when this was written).
`_budgets_count_from_zero` is bound to A1's `_admits_on_prefill_budget` by the
test, so the shared-memory branch is taken. Do not edit the logic here: drift in
this copy would hide drift in A1.
"""

from typing import Dict, Optional, Tuple

from sglang.srt.disaggregation.decode import CLIP_MAX_NEW_TOKEN
from sglang.srt.mem_cache.allocator.swa import is_swa_req_ring
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.runtime_context import get_disagg


def _window_aware_allocatable_token_budgets(
    self,
    retractable_tokens: Optional[int] = None,
    retractable_window_tokens: Optional[Dict[str, int]] = None,
    count_retracted: bool = True,
) -> Tuple[int, Dict[str, int]]:
    n_active = self._active_req_count()
    reserved_tokens = self._active_reserved_tokens(n_active)

    full_allocatable_tokens = self._allocatable_token_budgets(
        retractable_tokens=retractable_tokens,
        count_retracted=count_retracted,
        reserved_tokens=reserved_tokens,
    )

    return full_allocatable_tokens, self._window_allocatable_token_budgets(
        retractable_tokens=retractable_tokens,
        retractable_window_tokens=retractable_window_tokens,
        count_retracted=count_retracted,
        n_active=n_active,
        reserved_tokens=reserved_tokens,
    )


def _allocatable_token_budgets(
    self,
    retractable_tokens: Optional[int] = None,
    count_retracted: bool = True,
    extra_reserved_reqs: int = 0,
    reserved_tokens: Optional[int] = None,
    hicache_reserved_tokens: int = 0,
) -> int:
    need_space_for_single_req = self._need_space_for_single_req(retractable_tokens)
    if reserved_tokens is None:
        reserved_tokens = self._active_reserved_tokens(
            extra_reserved_reqs=extra_reserved_reqs
        )

    if self._budgets_count_from_zero():
        # The admission prices the reservation beside each request
        # (`ChainAllocator.prealloc_fits`): no scalar is read.
        available_size = 0
    elif self.scheduler.enable_hisparse:
        logical_allocator = self.token_to_kv_pool_allocator.logical_attn_allocator
        if self._uses_swa_tail_prealloc() and hasattr(
            logical_allocator, "full_available_size"
        ):
            available_size = logical_allocator.full_available_size()
        else:
            # HiSparse pre-alloc only allocates logical indices, so the
            # logical pool is the binding constraint for admission control.
            available_size = logical_allocator.available_size()
    elif self._uses_swa_reservation():
        available_size = self.token_to_kv_pool_allocator.full_available_size()
        if get_disagg().disaggregation_decode_enable_radix_cache:
            available_size += self._radix_full_evictable()
    else:
        available_size = self.token_to_kv_pool_allocator.available_size()
        # Include evictable decode-radix cache entries in the budget -- they
        # can be freed on demand before allocation.
        if get_disagg().disaggregation_decode_enable_radix_cache:
            available_size += self._radix_full_evictable()
    allocatable_tokens = available_size - max(
        reserved_tokens, need_space_for_single_req
    )

    # Note: if the last prebuilt extend just finishes, and we enter `move_preallocated` immediately in the next iteration
    #       the extend batch is not in any queue, so we need to explicitly add the tokens slots here
    if (
        self.scheduler.last_batch
        and self.scheduler.last_batch.forward_mode.is_prebuilt()
    ):
        allocatable_tokens -= self.num_reserved_decode_tokens * len(
            self.scheduler.last_batch.reqs
        )

    if count_retracted:
        full_required, _ = self._retracted_token_counts()
        allocatable_tokens -= full_required

    allocatable_tokens -= hicache_reserved_tokens
    return allocatable_tokens


def _window_allocatable_token_budgets(
    self,
    retractable_tokens: Optional[int] = None,
    retractable_window_tokens: Optional[Dict[str, int]] = None,
    count_retracted: bool = True,
    n_active: Optional[int] = None,
    reserved_tokens: Optional[int] = None,
    extra_reserved_reqs: int = 0,
) -> Dict[str, int]:
    """What each window sub-pool has left for preallocations, by name, once
    decode headroom and retraction are reserved."""
    if n_active is None:
        n_active = self._active_req_count(extra_reserved_reqs)
    if reserved_tokens is None:
        reserved_tokens = self._active_reserved_tokens(n_active)
    allocator = self.token_to_kv_pool_allocator
    retained = self._storage().retained_window_lengths()
    running = self.scheduler.running_batch.reqs
    prebuilt_n = (
        len(self.scheduler.last_batch.reqs)
        if self.scheduler.last_batch
        and self.scheduler.last_batch.forward_mode.is_prebuilt()
        else 0
    )
    retracted_required = self._retracted_token_counts()[1] if count_retracted else {}
    max_window_req_tokens = None
    if retractable_window_tokens is not None and running:
        stats = self._host_staged_admission_stats
        if stats is None or stats.max_window_req_tokens is None:
            max_window_req_tokens = {}
            for x in running:
                max_new = min(x.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKEN)
                tails = self._window_tails(len(x.origin_input_ids))
                for name, tail in tails.items():
                    max_window_req_tokens[name] = max(
                        max_window_req_tokens.get(name, tail + max_new),
                        tail + max_new,
                    )
            if stats is not None:
                stats.max_window_req_tokens = max_window_req_tokens
        else:
            max_window_req_tokens = stats.max_window_req_tokens
    count_from_zero = self._budgets_count_from_zero()
    budgets = {}
    for name in allocator.window_pool_names():
        need_single_req = self._need_space_for_single_req(retractable_tokens)
        if max_window_req_tokens is not None:
            need_single_req = (
                max_window_req_tokens[name] - retractable_window_tokens[name]
            )
        # A window stops growing once a request's footprint reaches its
        # retained length: cap the linear reservation by that headroom.
        window_size = retained.get(name) or 0
        # Per-request window ring: cached prefixes still report evictable
        # window tokens, but evicting them frees no ring space.
        evictable = (
            0
            if is_swa_req_ring(allocator)
            else self.tree_cache.window_evictable_size(name)
        )
        if count_from_zero:
            held, reach = allocator.held_units(name), 0
        else:
            total, available = allocator.window_capacity_and_available(name)
            held, reach = total - available, available + evictable
        used = held - evictable
        growth_potential = max(0, n_active * window_size - used)
        budget = reach - max(min(reserved_tokens, growth_potential), need_single_req)
        # If the last prebuilt extend just finished and `move_preallocated`
        # runs next, that batch is in no queue: count its slots here.
        if prebuilt_n:
            budget -= min(
                self.num_reserved_decode_tokens * prebuilt_n,
                max(0, prebuilt_n * window_size - used),
            )
        budget -= retracted_required.get(name, 0)
        budgets[name] = budget
    return budgets


def prealloc_fits(
    allocator,
    demand: KVDemand,
    *,
    evictable: Dict[str, int],
    full_budget_tokens: int,
    window_budget_tokens: Optional[Dict[str, int]] = None,
) -> bool:
    """`ChainAllocator.prealloc_fits`, frozen verbatim (receiver renamed)."""
    demand = demand.checked(allocator.window_pool_names())
    windows = dict(demand.window_tokens)
    for name, budget in (window_budget_tokens or {}).items():
        windows[name] += max(0, -budget)
    return allocator.admits(
        KVDemand(
            demand.full_tokens + max(0, -full_budget_tokens),
            windows,
            demand.state_slots,
            demand.request_rows,
        ),
        evictable=evictable,
    )
