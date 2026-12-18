from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional, Protocol, TypeVar

from sglang.kernels.ops.kv_canary.verify import (
    CANARY_SLOT_BYTES,
    CanaryLaunchTag,
    VerifyPlan,
)
from sglang.srt.kv_canary.runner.swa_divergence import (
    SwaDivergenceReporter,
)
from sglang.srt.kv_canary.single_forward_manager.data import ForwardWorkspace
from sglang.srt.kv_canary.single_forward_manager.manager import SingleForwardManager
from sglang.srt.kv_canary.state import CanaryDeviceState
from sglang.srt.kv_canary.sweep_plan_builder import SweepWorkspace
from sglang.srt.runtime_context import (
    get_exec,
    get_schedule,
    get_spec,
)

if TYPE_CHECKING:
    from sglang.srt.kv_canary.config import CanaryConfig


class _PoolSizes(Protocol):
    max_total_num_tokens: int
    swa_max_total_num_tokens: Optional[int]


_Config = TypeVar("_Config", bound=_PoolSizes)


def size_pool_beside_canary(
    config_from_budget: Callable[[int], _Config],
    *,
    available_bytes: int,
    num_draft_pools: int,
    page_size: int,
    fixed_bytes: Callable[[_Config], int],
) -> _Config:
    """Size the KV pool so that it and what the canary allocates beside it fit
    in ``available_bytes``.

    ``fixed_bytes(c)`` does not grow with a pool ``c``'s slots; taken at the
    whole budget's pool, it bounds every smaller one's. Of the budget A left,
    with f = config_from_budget and R(c) the bytes that grow with ``c``'s
    slots, the pool is f(min(S, A - R(f(S)))) for S = A * A // (A + R(f(A))).
    Either that is f(S), which fits by the second bound, or it has no more
    slots than f(S), so no more R and a pool within A - R(f(S)); uncapped and
    without fixed costs, it is the exact share A / (A + R)."""

    def grows(config: _Config) -> int:
        return pool_proportional_bytes(
            full_slots=config.max_total_num_tokens,
            window_slots=config.swa_max_total_num_tokens or 0,
            num_draft_pools=num_draft_pools,
            page_size=page_size,
        )

    fixed = fixed_bytes(config_from_budget(available_bytes))
    budget = available_bytes - fixed
    if budget <= 0:
        raise _budget_exhausted(fixed=fixed, available_bytes=available_bytes)
    share = budget * budget // (budget + grows(config_from_budget(budget)))
    # Even a pool of no slots has label rows (its padding page): what is left
    # beside them must still fund a pool with a slot.
    remainder = min(share, budget - grows(config_from_budget(share)))
    if remainder <= 0:
        raise _budget_exhausted(fixed=fixed, available_bytes=available_bytes)
    config = config_from_budget(remainder)
    if config.max_total_num_tokens <= 0:
        raise _budget_exhausted(fixed=fixed, available_bytes=available_bytes)
    return config


def _budget_exhausted(*, fixed: int, available_bytes: int) -> ValueError:
    return ValueError(
        f"kv-canary: its fixed allocations ({fixed} bytes, sized by the request "
        f"count) and the label rows of any pool leave nothing of the "
        f"{available_bytes}-byte KV budget for a pool; raise --mem-fraction-static "
        "or lower --max-running-requests, or run without --kv-canary"
    )


def pool_proportional_bytes(
    *, full_slots: int, window_slots: int, num_draft_pools: int, page_size: int
) -> int:
    """Only the labels grow with physical slots, including the padding page."""
    band_slots = [
        full_slots,
        *([window_slots] if window_slots else []),
        *[full_slots] * num_draft_pools,
    ]
    return sum(CANARY_SLOT_BYTES * (slots + page_size) for slots in band_slots)


def result_bytes(*, lanes: int, bands: int, depth: int, draft_width: int) -> int:
    """One owned target result per step. Pinned host copies cost the same
    again in host memory. Speculation also saves H(P)..H(P+width-1)."""
    return 8 * (2 + draft_width) * lanes * bands * depth


def fixed_canary_bytes(
    *,
    config: CanaryConfig,
    num_target_bands: int,
    num_draft_pools: int,
    req_pool_size: int,
    req_to_token_rows: int,
    req_to_token_row_width: int,
    forward_managers_per_runner: int,
    swa_divergence_report: bool,
    window_size: int = 0,
    inflight_depth: int = 0,
) -> int:
    """Persistent device allocations plus the caller's in-flight results.
    Only the target needs the sweep workspace and returns observations.
    Exclusive eager and graph paths share one preallocated workspace.
    """
    capacities = CanaryLaunchCapacities.from_args(
        req_to_token_pool_size=req_pool_size,
        max_seq_len_per_req=req_to_token_row_width,
        # Physical slots do not bound shared-prefix references.
        pool_slot_count=1,
    )

    # Every manager has its own optional exact history staging. Each
    # multi-layer EAGLE step keeps the token check.
    device_state = CanaryDeviceState.allocation_bytes(
        config=config,
        num_tags=len(CanaryLaunchTag),
        req_to_token_alloc_size=req_to_token_rows,
        req_to_token_row_width=req_to_token_row_width,
    )
    bands_per_manager = [num_target_bands] + [1] * num_draft_pools
    per_runner = forward_managers_per_runner * SingleForwardManager.allocation_bytes()
    if swa_divergence_report:
        per_runner += SwaDivergenceReporter.allocation_bytes()
    sweep = (
        SweepWorkspace.allocation_bytes(
            num_bands=num_target_bands, chunk_rows=_SWEEP_CHUNK_ROWS
        )
        if config.sweep_interval > 0
        else 0
    )
    draft_width = int(get_spec().speculative_num_draft_tokens or 0)
    results = result_bytes(
        lanes=req_pool_size,
        bands=num_target_bands,
        depth=inflight_depth,
        draft_width=draft_width,
    )
    # The candidate gather clamps its indices and gathers one band at a time.
    if inflight_depth and draft_width:
        results += 3 * 8 * draft_width * req_pool_size
    return (
        sweep
        + results
        + sum(
            capacities.per_forward_workspace_bytes(
                num_bands=num_bands,
                window_rows=window_size * req_pool_size if num_bands > 1 else 0,
            )
            + device_state
            + per_runner
            for num_bands in bands_per_manager
        )
    )


# Arbitrary; the rows one sweep step resolves and verifies before its forward.
_SWEEP_CHUNK_ROWS = 1 << 16


def _sweep_chunk_rows(pool_slot_count: int) -> int:
    # The tree holds each slot at most once, so a pool's whole tree fits.
    return min(_SWEEP_CHUNK_ROWS, pool_slot_count)


@dataclass(frozen=True, slots=True, kw_only=True)
class CanaryLaunchCapacities:
    """Sizes of the forward workspace a canary manager allocates at install. Computed
    once at install_canary from ServerArgs + ModelRunner metadata; all fields are upper
    bounds - actual per-step usage may be smaller but never larger.

    Fields:
        per_forward_verify_capacity: maximum logical prefix references.
            Many requests can share even a single slot. Padding lanes do
            not count. Each window band can use a tighter bound.
        per_forward_write_req_capacity: WritePlan row capacity for per-forward writes, also used
            to size the static PlanInput buffers (= max batch size under cuda graph).
        per_forward_write_entry_capacity: Capacity for the expected_input_* placeholder tensors,
            one entry per token written in a single forward.
        sweep_chunk_rows: The sweep's own budget: cached rows one sweep step checks, in the
            workspace the sweep allocates when the radix cache is attached. A larger tree
            takes several sweep steps per pass.
    """

    per_forward_verify_capacity: int
    per_forward_write_req_capacity: int
    per_forward_write_entry_capacity: int
    sweep_chunk_rows: int

    def __post_init__(self) -> None:
        for name, value in (
            ("per_forward_verify_capacity", self.per_forward_verify_capacity),
            ("per_forward_write_req_capacity", self.per_forward_write_req_capacity),
            ("per_forward_write_entry_capacity", self.per_forward_write_entry_capacity),
            ("sweep_chunk_rows", self.sweep_chunk_rows),
        ):
            if value <= 0:
                raise ValueError(f"kv-canary: {name} must be positive, got {value}")

    @classmethod
    def from_args(
        cls,
        *,
        req_to_token_pool_size: int,
        max_seq_len_per_req: int,
        pool_slot_count: int,
    ) -> CanaryLaunchCapacities:
        if req_to_token_pool_size <= 0:
            raise ValueError(
                "kv-canary: req_to_token_pool_size must be positive, "
                f"got {req_to_token_pool_size}"
            )
        if max_seq_len_per_req <= 0:
            raise ValueError(
                "kv-canary: max_seq_len_per_req must be positive, "
                f"got {max_seq_len_per_req}"
            )
        if pool_slot_count <= 0:
            raise ValueError(
                f"kv-canary: pool_slot_count must be positive, got {pool_slot_count}"
            )

        cuda_graph_config = get_exec().graph.cuda_graph_config
        cuda_graph_max_bs = (
            cuda_graph_config.decode.max_bs if cuda_graph_config is not None else 0
        ) or 0
        if cuda_graph_max_bs < 0:
            raise ValueError(
                f"kv-canary: cuda_graph_max_bs must be non-negative, got {cuda_graph_max_bs}"
            )

        spec_num_draft_tokens = get_spec().speculative_num_draft_tokens
        if spec_num_draft_tokens is None:
            spec_num_draft_tokens = 0
        if spec_num_draft_tokens < 0:
            raise ValueError(
                "kv-canary: speculative_num_draft_tokens must be non-negative, "
                f"got {spec_num_draft_tokens}"
            )

        max_prefill_tokens = get_schedule().max_prefill_tokens
        if max_prefill_tokens <= 0:
            raise ValueError(
                f"kv-canary: max_prefill_tokens must be positive, got {max_prefill_tokens}"
            )

        num_tokens_per_req = 1
        if spec_num_draft_tokens:
            num_tokens_per_req = max(num_tokens_per_req, spec_num_draft_tokens)

        max_bs = max(cuda_graph_max_bs, req_to_token_pool_size)
        references = req_to_token_pool_size * max_seq_len_per_req
        if references > 2**31 - 1 or max_bs > 4096:
            raise ValueError(
                f"kv-canary: {references} prefix references across {max_bs} lanes exceed the plan bounds, reduce --max-running-requests or --context-length"
            )

        chunked_prefill_size = get_schedule().chunked_prefill_size
        chunked_limit = (
            chunked_prefill_size
            if chunked_prefill_size is not None and chunked_prefill_size >= 0
            else math.inf
        )
        max_extend_tokens_per_forward = min(max_prefill_tokens, chunked_limit)

        write_entry_capacity = max(
            max_bs * num_tokens_per_req, max_extend_tokens_per_forward
        )

        return cls(
            per_forward_verify_capacity=references,
            per_forward_write_req_capacity=max_bs,
            per_forward_write_entry_capacity=write_entry_capacity,
            sweep_chunk_rows=_sweep_chunk_rows(pool_slot_count),
        )

    def capacity_for_band(self, window_rows: int = 0) -> int:
        full = self.per_forward_verify_capacity
        return min(full, window_rows) if window_rows > 0 else full

    def per_forward_workspace_bytes(
        self, *, num_bands: int, window_rows: int = 0
    ) -> int:
        # At most one window band in the static pool.
        return sum(
            VerifyPlan.forward_bytes(
                self.capacity_for_band(window_rows if i == 1 else 0),
                self.per_forward_write_req_capacity,
            )
            for i in range(num_bands)
        ) + ForwardWorkspace.request_bytes(
            num_bands=num_bands,
            write_req_capacity=self.per_forward_write_req_capacity,
            write_entry_capacity=self.per_forward_write_entry_capacity,
        )
