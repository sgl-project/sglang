"""Whole-input admission for local time sharing, without copying core scheduling.

A started P request cannot free its FULL KV until D, so it must have room to
finish. A checkpointing split-SWA cache can retire/evict old windows while FULL
and non-owner carry stay alive. Reserve its future chunk peak instead of the
whole input; unverified layouts and uncached paths retain the whole-input check.
Normal chunk budgets and core allocator shape checks still apply.
"""

from sglang.srt.disaggregation.role_switch.local.role_switch_control import (
    prefill_quiesced,
)
from sglang.srt.layers.cp.base import is_cp_sharded_padded
from sglang.srt.layers.cp.utils import (
    from_cp_sharded,
    get_cp_sharded_padded_allocation_tokens,
)
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillOutcome,
)


def _swa_reservation(scheduler, adder, req, storage, growth, required):
    """Bound one request's future peak only on the verified replicated path.

    The live budget already excludes other requests' locked tails and charges
    carry decode growth. A future chunk can coexist with this request's retained
    window; keep output/spec growth, allocation rounding and an EAGLE bigram's
    extra page too. The current pass's leftover chunk budget is NOT a future cap.
    """
    from sglang.srt.mem_cache.kv.plan import TREE_WINDOW
    from sglang.srt.mem_cache.prefill_budget import SWAPrefillBudget
    from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    cache = getattr(scheduler, "tree_cache", None)
    budget = adder.memory_budget
    allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
    chunk = getattr(scheduler, "chunked_prefill_size", None)
    current_chunk = getattr(adder, "rem_chunk_tokens", None)
    if (
        not getattr(allocator, "has_window_pool", False)
        or is_cp_sharded_padded()
        or type(budget) is not SWAPrefillBudget
        or budget.all_swa
        or budget.req_ring
        or type(cache) is not UnifiedRadixCache
        or cache.disable
        or req.skip_radix_cache_insert
        or cache.linker is not None
        or cache.supports_mamba()
        or len(cache.window_slots()) != 1
        or chunk is None
        or chunk <= 0
        or current_chunk is None
    ):
        return required, None
    component = cache.component_of(TREE_WINDOW)
    if type(component) is not SWAComponent or component.sliding_window_size <= 0:
        return required, None
    chunk = max(chunk, current_chunk)
    peak = (
        adder.ceil_paged_tokens(
            min(storage, chunk) + component.sliding_window_size + growth
        )
        + adder.per_req_token_overhead
        + budget.page_size
    )
    return min(required, peak), chunk


_FAIL_NO_TOKEN = 1
_FAIL_CAPACITY = 2


def _cp_consensus(scheduler, mask):
    """Strictest admission failure across the CP peers of one forward.

    The peers build a single batch together: a rank that refuses while others
    admit leaves half the group in the next request broadcast and half in the
    CP forward, which deadlocks. Every peer must therefore take the strictest
    local decision. Only the failure mask crosses ranks, never the batch.
    """
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    try:
        cp_size = parallel.attn_cp_size
    except RuntimeError:
        # CPU-only callers never build the parallel groups.
        return mask
    if cp_size <= 1:
        return mask
    try:
        group = parallel.attn_cp_group
    except RuntimeError:
        # Namespace-only callers publish the width but never build groups.
        return mask
    if group is None:
        return mask
    import torch
    import torch.distributed as dist

    tensor = torch.tensor([mask], dtype=torch.int64)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX, group=group.cpu_group)
    return int(tensor.item())


def admit_whole_prefill(original, scheduler, adder, req, *args, **kwargs):
    if prefill_quiesced(scheduler) or getattr(adder, "_pd_continuation_pass", False):
        # Finish the existing reservation before lending rows to a new request.
        return PrefillOutcome(admitted=False, scan_verdict=AddReqResult.OTHER)
    # Carry count is a result of physical admission, not a configured ceiling.
    # Core still checks request slots and chunk shape; this wrapper reserves the
    # complete input plus decode growth before starting a new continuation.
    remaining = len(req.full_untruncated_fill_ids) - req.prefix_len
    growth = max(0, req.sampling_params.max_new_tokens - len(req.output_ids))
    from sglang.srt.disaggregation.role_switch.local.role_switch_speculative import (
        decode_extra_tokens,
    )

    growth += decode_extra_tokens(scheduler)
    storage = remaining
    if is_cp_sharded_padded():
        storage = get_cp_sharded_padded_allocation_tokens(
            remaining, prefix_tokens=req.prefix_len
        )
    required = adder.ceil_paged_tokens(storage + growth) + adder.per_req_token_overhead
    budget = adder.memory_budget
    allocator = scheduler.token_to_kv_pool_allocator
    has_window_pool = bool(getattr(allocator, "has_window_pool", False))
    swa_required, chunk_limit = _swa_reservation(
        scheduler, adder, req, storage, growth, required
    )
    capacities = [(required, getattr(allocator, "size_full", None))]
    if has_window_pool:
        capacities.append((swa_required, getattr(allocator, "size_swa", None)))
    capacities = [(needed, n) for needed, n in capacities if n is not None]
    if is_cp_sharded_padded():
        capacities = [(needed, from_cp_sharded(n)) for needed, n in capacities]
    cap_fail = any(needed > n for needed, n in capacities)
    can_alloc = False
    swa_over = False
    if not cap_fail:
        from sglang.srt.mem_cache.kv.alloc.demand import PrefillWrite

        cost = budget.price(
            PrefillWrite(
                extend_input_len=storage,
                max_new_tokens=growth,
                checked_input_tokens=required,
                chunk_limit=chunk_limit,
                cached_tokens=req.prefix_len,
                state_slots=budget.request_state_slots(req),
                request_rows=budget.request_rows(req),
            )
        )
        can_alloc = bool(budget.can_allocate_prefill(cost))
        swa_over = bool(
            chunk_limit is not None and swa_required > budget.remaining_window_tokens
        )
    mask = 0
    if cap_fail:
        mask |= _FAIL_CAPACITY
    elif not can_alloc or swa_over:
        mask |= _FAIL_NO_TOKEN
    mask = _cp_consensus(scheduler, mask)
    if mask & _FAIL_CAPACITY:
        scheduler._abort_unavailable(
            req,
            message="Prompt and output budget exceed the fixed local role KV capacity",
        )
        return PrefillOutcome(admitted=False, scan_verdict=AddReqResult.OTHER)
    if mask & _FAIL_NO_TOKEN:
        scheduler.prefill_admission_no_token = True
        return PrefillOutcome(admitted=False, scan_verdict=AddReqResult.NO_TOKEN)
    before_total, before_current, before_swa = (
        budget.total_offset,
        budget.current_offset,
        budget.swa_offset,
    )
    result = original(adder, req, *args, **kwargs)
    if any(item is req for item in adder.can_run_list):
        # A partial first chunk must not lend its future rows to later admissions
        # in this pass. Next pass runs the continuation first, against live pools.
        budget.total_offset = max(budget.total_offset, before_total + required)
        budget.current_offset = max(budget.current_offset, before_current + required)
        if has_window_pool:
            budget.swa_offset = max(budget.swa_offset, before_swa + swa_required)
    return result
