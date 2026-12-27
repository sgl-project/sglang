"""The unified buffer's byte budget and its bs=1 floor, from a plan."""

from typing import Optional, Sequence, Tuple

import msgspec

from sglang.srt.mem_cache.kv.decl import (
    RequestLifetime,
    StateLifetime,
    WindowLifetime,
)
from sglang.srt.mem_cache.kv.plan import KVStoragePlan
from sglang.srt.mem_cache.kv.state_policy import StateSlotStrategy


def check_bs1_floor(
    *, total_bytes: int, floor_terms: Sequence[Tuple[str, int]], where: str
) -> None:
    """Reject pools that cannot hold one worst-case request at boot.

    Retraction cannot make progress below that floor, even at batch size one.
    """
    floor = sum(b for _, b in floor_terms)
    if total_bytes >= floor:
        return
    detail = " + ".join(f"{name}={b}" for name, b in floor_terms)
    raise RuntimeError(
        f"[unified-memory-pool] {where}: byte budget {total_bytes} cannot fit "
        f"ONE worst-case request (bs=1 floor {floor} = {detail}). A pool this "
        f"size retract-livelocks at runtime. Raise --mem-fraction-static, lower "
        f"the model context length, or reduce reserved memory."
    )


class KVSizingInputs(msgspec.Struct, frozen=True, kw_only=True):
    budget_bytes: Optional[int] = None
    # Token capacities are physical rows per rank; state capacities are slots.
    # Explicit capacities are useful to construct deterministic small pools.
    full_tokens: Optional[int] = None
    window_tokens: Optional[int] = None
    state_slots: Optional[int] = None
    state_share: float = 0.1
    state_strategy: Optional[StateSlotStrategy] = None
    radix_cache: bool = True
    context_len: Optional[int] = None
    floor_window: Optional[int] = None
    window_ratio: float = 1.0
    window_request_cap: bool = False
    max_running_requests: Optional[int] = None
    # The concurrency pipeline stages agree on; unlike max_running_requests
    # it keeps the state targets of an estimated concurrency.
    running_cap: Optional[int] = None
    max_total_tokens: Optional[int] = None
    pre_alloc_rows: int = 0
    # The request table's req_to_token row width.
    req_to_token_row_width: int
    alignment: int = 4096


class FixedAllocation(msgspec.Struct, frozen=True, kw_only=True):
    name: str
    bytes: int


class SizedKVStorage(msgspec.Struct, frozen=True, kw_only=True):
    total_bytes: int
    budget_bytes: int
    full_tokens: int
    window_tokens: int
    state_units: Tuple[Tuple[str, int], ...]
    max_running_requests: int
    request_rows: int
    # The request table's req_to_token row width.
    req_to_token_row_width: int
    fixed: Tuple[FixedAllocation, ...]
    full_cap_tokens: Optional[int] = None
    bs1_floor_terms: Tuple[Tuple[str, int], ...] = ()
    state_strategy: StateSlotStrategy = StateSlotStrategy()

    @property
    def fixed_bytes(self):
        return sum(term.bytes for term in self.fixed)

    def units(self, name):
        return dict(self.state_units)[name]


DEFAULT_MAX_RUNNING_REQUESTS_FLOOR = 2048
DEFAULT_MAX_RUNNING_REQUESTS_CEIL = 4096
DEFAULT_REQ_TO_TOKEN_BUDGET_BYTES = 2 << 30
DEFAULT_REQ_TO_TOKEN_CONTEXT_THRESHOLD = 262_144


def _resolve_default_row_width(context_len: int, fallback_page_size: int = 1) -> int:
    try:
        from sglang.srt.mem_cache.allocation_sizing import get_req_to_token_row_width

        return max(context_len, get_req_to_token_row_width(context_len))
    except (TypeError, ValueError, RuntimeError):
        return context_len + max(1, fallback_page_size)


def estimate_default_max_running_requests(
    token_capacity: int,
    context_len: int,
    *,
    req_to_token_row_width: Optional[int] = None,
    pre_alloc_rows: int = 0,
    rows_per_request: int = 1,
    fallback_page_size: int = 1,
) -> int:
    """Estimate default max_running_requests per DP worker.

    Preserves the historic [2048, 4096] range up to 256K context; above 256K,
    scales the default cap from the allocated int32 row width and physical row
    count (including the index-0 padding row and PD extra slots) so req_to_token
    stays within 2 GiB down to one running request unless --max-running-requests
    is passed explicitly.
    """
    ctx = max(1, context_len)
    estimated = int(token_capacity / ctx * 512)
    if ctx <= DEFAULT_REQ_TO_TOKEN_CONTEXT_THRESHOLD:
        return max(
            min(estimated, DEFAULT_MAX_RUNNING_REQUESTS_CEIL),
            DEFAULT_MAX_RUNNING_REQUESTS_FLOOR,
        )
    if req_to_token_row_width is None:
        row_width = _resolve_default_row_width(ctx, fallback_page_size)
    else:
        row_width = max(ctx, req_to_token_row_width)
    max_physical_rows = DEFAULT_REQ_TO_TOKEN_BUDGET_BYTES // (4 * row_width)
    budget_cap = max(
        1,
        (max_physical_rows - max(0, pre_alloc_rows) - 1) // max(1, rows_per_request),
    )
    floor = min(DEFAULT_MAX_RUNNING_REQUESTS_FLOOR, budget_cap)
    ceil = min(DEFAULT_MAX_RUNNING_REQUESTS_CEIL, budget_cap)
    return max(min(estimated, ceil), floor)


def _request_estimate(plan, inp):
    if inp.max_running_requests is not None:
        running = inp.max_running_requests
    else:
        if inp.full_tokens is not None:
            tokens = inp.full_tokens
        else:
            tokens = inp.budget_bytes // plan.owner().spec.entry_bytes()
        estimated = estimate_default_max_running_requests(
            tokens,
            inp.context_len or 1,
            req_to_token_row_width=inp.req_to_token_row_width,
            pre_alloc_rows=inp.pre_alloc_rows,
        )
        running = max(1, min(tokens // 2, estimated))
    return running if inp.running_cap is None else min(running, inp.running_cap)


def _fixed_terms(plan, inp, running, strategy):
    request_rows = running + 1 + inp.pre_alloc_rows
    row_bytes = 4 * inp.req_to_token_row_width
    row_bytes += sum(
        4 + 8 * strategy.tracking_slots
        for s in plan.sub_pools
        if isinstance(s.lifetime, StateLifetime)
    )
    return (FixedAllocation(name="request_table", bytes=row_bytes * request_rows),)


def _chain_budget(budget, fixed, alignment):
    return max(0, budget - sum(t.bytes for t in fixed)) // alignment * alignment


def _window_units(sub_pool, full, inp, running, page):
    if inp.window_request_cap:
        window = sub_pool.lifetime.window
        return (
            running
            * -(
                -(
                    min(inp.context_len, window + page)
                    if window is not None
                    else inp.context_len
                )
                // page
            )
            * page
        )
    if inp.window_tokens is not None and inp.full_tokens is not None:
        return int(full * inp.window_tokens / max(1, inp.full_tokens)) // page * page
    return int(full * inp.window_ratio) // page * page


def _bs1_floor_terms(plan, context_len, floor_window, strategy):
    terms = []
    for sub_pool in plan.sub_pools:
        if isinstance(sub_pool.lifetime, WindowLifetime):
            window = (
                floor_window
                if floor_window is not None and sub_pool is plan.primary_window()
                else sub_pool.lifetime.window
            )
            tokens = (
                context_len
                if window is None
                else min(context_len, window + sub_pool.unit)
            )
            tokens = -(-tokens // sub_pool.unit) * sub_pool.unit
            terms.append(
                (f"{sub_pool.name}_window_kv", tokens * sub_pool.spec.entry_bytes())
            )
        elif isinstance(sub_pool.lifetime, StateLifetime):
            terms.append(
                (
                    f"{sub_pool.name}_bs1_state_slots",
                    strategy.slots_per_request() * sub_pool.spec.entry_bytes(),
                )
            )
        elif isinstance(sub_pool.lifetime, RequestLifetime):
            terms.append((f"{sub_pool.name}_bs1_unit", sub_pool.spec.entry_bytes()))
    terms.append(("sink", plan.sink_bytes()))
    return tuple(terms)


def _state_targets(plan, inp, chain, running, states, frozen, strategy):
    units = {}
    state_budget = int(chain * inp.state_share)
    for sub_pool in states:
        count = inp.state_slots
        if count is None:
            count = (
                running * strategy.slots_per_request()
                if not inp.radix_cache
                else state_budget // sub_pool.spec.entry_bytes()
            )
            if not inp.radix_cache and inp.max_running_requests is None:
                # Without a radix cache state serves running requests only,
                # but an estimated concurrency gets no more than the state
                # share, as a cache's slots do: the rest of the arena is
                # FULL's, not traded for more requests than FULL can hold.
                count = min(count, state_budget // sub_pool.spec.entry_bytes())
        if frozen is not None:
            count = min(count, frozen.units(sub_pool.name))
        units[sub_pool.name] = count
    # A request sub-pool holds a unit per running request.
    for sub_pool in plan.requests():
        count = running
        if frozen is not None:
            count = min(count, frozen.units(sub_pool.name))
        units[sub_pool.name] = count
    return units


def _token_targets(
    plan, inp, chain, running, states, windows, units, frozen, reserve=0
):
    tokens_budget = (
        chain
        - plan.sink_bytes()
        - sum(units[s.name] * s.spec.entry_bytes() for s in (*states, *plan.requests()))
        - reserve
    )
    owner = plan.owner()
    page = plan.page_size
    low, high = 0, max(0, tokens_budget) // (page * owner.spec.entry_bytes())
    while low < high:
        mid = (low + high + 1) // 2
        full = mid * page
        cost = full * owner.spec.entry_bytes() + sum(
            _window_units(s, full, inp, running, page) * s.spec.entry_bytes()
            for s in windows
        )
        if cost <= tokens_budget:
            low = mid
        else:
            high = mid - 1
    full = low * page
    caps = [
        x
        for x in (
            inp.max_total_tokens,
            inp.full_tokens,
            frozen.full_tokens if frozen else None,
        )
        if x is not None
    ]
    if caps:
        full = min(full, *caps) // page * page
    window = max(
        (_window_units(s, full, inp, running, page) for s in windows), default=0
    )
    return full, window


def _share_remainder(inp, chain, units, states, frozen):
    """The bytes of the state share that whole state slots leave unused.

    The slot count steps down as the chain shrinks, so FULL steps back up as
    requests grow; charging the remainder makes FULL fall monotonically."""
    if frozen is not None or inp.state_slots is not None:
        return 0
    share = int(chain * inp.state_share)
    return sum(
        max(0, share - units[s.name] * s.spec.entry_bytes())
        for s in states
        if units[s.name] >= share // s.spec.entry_bytes()
    )


def _targets_for_running(
    plan, inp, budget, running, strategy, states, windows, explicit_chain, frozen
):
    fixed = (
        _fixed_terms(plan, inp, running, strategy) if frozen is None else frozen.fixed
    )
    if frozen is None:
        chain = (
            _chain_budget(budget, fixed, inp.alignment)
            if explicit_chain is None
            else explicit_chain
        )
    else:
        chain = min(
            frozen.total_bytes,
            max(0, budget - frozen.fixed_bytes) // inp.alignment * inp.alignment,
        )
    units = _state_targets(plan, inp, chain, running, states, frozen, strategy)
    full, window = _token_targets(
        plan, inp, chain, running, states, windows, units, frozen
    )
    return chain, fixed, units, full, window


def size_plan(
    plan: KVStoragePlan, inp: KVSizingInputs, *, frozen: Optional[SizedKVStorage] = None
) -> SizedKVStorage:
    """Solve all declared storage against one unsubtracted byte budget.

    State and request units are boot targets. The arena may give state more
    slots at runtime, and FULL may grow into the whole arena:
    ``max_total_tokens`` sizes the FULL target, it does not cap allocation.
    Captured fixed extents never grow.
    """
    if inp.alignment <= 0 or not 0 <= inp.state_share < 1:
        raise ValueError("invalid sizing alignment or state share")
    running = _request_estimate(plan, inp)
    strategy = inp.state_strategy or StateSlotStrategy(radix_cache=inp.radix_cache)
    fixed = _fixed_terms(plan, inp, running, strategy)
    states = [s for s in plan.sub_pools if isinstance(s.lifetime, StateLifetime)]
    windows = [s for s in plan.sub_pools if isinstance(s.lifetime, WindowLifetime)]
    budget = inp.budget_bytes
    explicit_chain = None
    if budget is None:
        if inp.full_tokens is None:
            raise ValueError("sizing needs the total byte budget")
        chain = inp.full_tokens * plan.owner().spec.entry_bytes() + plan.sink_bytes()
        chain += sum((inp.window_tokens or 0) * s.spec.entry_bytes() for s in windows)
        chain += sum((inp.state_slots or 0) * s.spec.entry_bytes() for s in states)
        chain += sum(running * s.spec.entry_bytes() for s in plan.requests())
        explicit_chain = chain // inp.alignment * inp.alignment
        budget = chain + sum(t.bytes for t in fixed)
    terms = (
        ()
        if inp.context_len is None
        else _bs1_floor_terms(plan, inp.context_len, inp.floor_window, strategy)
    )
    if frozen is not None:
        running = min(running, frozen.max_running_requests)
    # FULL bounds concurrency as for a plan without state: admission prices
    # state slots by demand, so only an explicit state slot count caps it.
    # Verify scratch is priced per running request, so an estimated
    # concurrency may not shrink FULL below min(context, one request's FULL);
    # an explicit running limit is served as asked.
    # Capture freezes addresses/extents, not the number of active requests.
    longest = None
    if (
        inp.context_len is not None
        and inp.max_running_requests is None
        and plan.requests()
    ):
        one = _targets_for_running(
            plan, inp, budget, 1, strategy, states, windows, explicit_chain, frozen
        )[3]
        longest = min(inp.context_len, one)
    low, high = 0, running
    floor = sum(cost for _, cost in terms)
    while low < high:
        candidate = (low + high + 1) // 2
        chain, fixed, units, full, window = _targets_for_running(
            plan,
            inp,
            budget,
            candidate,
            strategy,
            states,
            windows,
            explicit_chain,
            frozen,
        )
        # Judge FULL with the state share's whole bytes, not its rounding to
        # slots, so feasibility is monotone for the search.
        remainder = _share_remainder(inp, chain, units, states, frozen)
        if remainder:
            full = _token_targets(
                plan, inp, chain, candidate, states, windows, units, frozen, remainder
            )[0]
        capacity = min(
            [full // 2]
            + [
                units[s.name] // strategy.slots_per_request()
                for s in states
                if inp.state_slots is not None
            ]
        )
        if (
            candidate <= capacity
            and chain >= floor
            and (longest is None or candidate == 1 or full >= longest)
        ):
            low = candidate
        else:
            high = candidate - 1
    running = low
    chain, fixed, units, full, window = _targets_for_running(
        plan,
        inp,
        budget,
        max(1, running),
        strategy,
        states,
        windows,
        explicit_chain,
        frozen,
    )
    if frozen is None:
        if explicit_chain is not None:
            budget = chain + sum(t.bytes for t in fixed)
        request_rows = running + inp.pre_alloc_rows + 1
        req_to_token_row_width = inp.req_to_token_row_width
    else:
        request_rows = frozen.request_rows
        req_to_token_row_width = frozen.req_to_token_row_width
    check_bs1_floor(total_bytes=chain, floor_terms=terms, where="size_plan")
    if full <= 0 or running <= 0:
        raise RuntimeError("the declared storage budget cannot serve one request")
    return SizedKVStorage(
        total_bytes=chain,
        budget_bytes=budget,
        full_tokens=full,
        window_tokens=window,
        state_units=tuple(units.items()),
        max_running_requests=running,
        request_rows=request_rows,
        req_to_token_row_width=req_to_token_row_width,
        fixed=fixed,
        bs1_floor_terms=terms,
        state_strategy=strategy,
    )
