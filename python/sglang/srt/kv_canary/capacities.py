from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from sglang.kernels.ops.kv_canary.verify import (
    CANARY_SLOT_BYTES,
    CanaryLaunchTag,
)
from sglang.srt.kv_canary.runner.swa_divergence import (
    SwaDivergenceReporter,
)
from sglang.srt.kv_canary.single_forward_manager.data import ForwardWorkspace
from sglang.srt.kv_canary.single_forward_manager.manager import SingleForwardManager
from sglang.srt.kv_canary.state import CanaryDeviceState
from sglang.srt.runtime_context import (
    get_exec,
    get_schedule,
    get_spec,
)

if TYPE_CHECKING:
    from sglang.srt.kv_canary.config import CanaryConfig
    from sglang.srt.mem_cache.kv_cache_configurator import MemoryPoolConfig


def size_pool_beside_canary(
    config_from_budget: Callable[[int], MemoryPoolConfig],
    *,
    available_bytes: int,
    num_draft_pools: int,
    page_size: int,
    fixed_bytes: Callable[[MemoryPoolConfig], int],
    draft_has_window: bool | None = None,
) -> MemoryPoolConfig:
    """Size the KV pool so that it and what the canary allocates beside it fit
    in ``available_bytes``.

    ``fixed_bytes(c)`` does not grow with a pool ``c``'s slots; taken at the
    whole budget's pool, it bounds every smaller one's. Of the budget A left,
    with f = config_from_budget and R(c) the bytes that grow with ``c``'s
    slots, the pool is f(min(S, A - R(f(S)))) for S = A * A // (A + R(f(A))).
    Either that is f(S), which fits by the second bound, or it has no more
    slots than f(S), so no more R and a pool within A - R(f(S)); uncapped and
    without fixed costs, it is the exact share A / (A + R)."""

    def grows(config: MemoryPoolConfig) -> int:
        # None is an ordinary full pool. Zero explicitly means window-only.
        full = config.full_max_total_num_tokens
        return pool_proportional_bytes(
            full_slots=config.max_total_num_tokens if full is None else full,
            window_slots=config.swa_max_total_num_tokens or 0,
            num_draft_pools=num_draft_pools,
            page_size=page_size,
            draft_has_window=draft_has_window,
        )

    fixed = fixed_bytes(config_from_budget(available_bytes))
    budget = available_bytes - fixed
    if budget <= 0:
        raise _budget_exhausted(fixed=fixed, available_bytes=available_bytes)
    share = budget * budget // (budget + grows(config_from_budget(budget)))
    # After reserving labels and padding, at least one KV slot must fit.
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
    *,
    full_slots: int,
    window_slots: int,
    num_draft_pools: int,
    page_size: int,
    draft_has_window: bool | None = None,
) -> int:
    """Only the labels grow with physical slots, including the padding page."""

    def rows(slots):
        return slots + page_size if slots else 0

    # A window-only target uses its window as the token space. Drafts still
    # reserve a full band until routing is known, plus any draft window.
    draft_slots = full_slots or window_slots
    draft_window = (
        window_slots
        if draft_has_window is None
        else (draft_slots if draft_has_window else 0)
    )
    return CANARY_SLOT_BYTES * (
        rows(full_slots)
        + rows(window_slots)
        + num_draft_pools * (rows(draft_slots) + rows(draft_window))
    )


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
    inflight_depth: int = 0,
    draft_has_window: bool | None = None,
) -> int:
    """Persistent device allocations plus the caller's in-flight results.
    Only the target returns observations and retains the last sampled rows.
    Exclusive eager and graph paths share one preallocated workspace.
    """
    capacities = CanaryLaunchCapacities.from_args(
        req_to_token_pool_size=req_pool_size,
        max_seq_len_per_req=req_to_token_row_width,
    )

    device_state = CanaryDeviceState.allocation_bytes(
        config=config, num_tags=len(CanaryLaunchTag)
    )
    draft_bands = (
        num_target_bands if draft_has_window is None else 1 + int(draft_has_window)
    )
    per_runner = device_state
    if swa_divergence_report:
        per_runner += SwaDivergenceReporter.allocation_bytes()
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

    def runner_bytes(bands, forwards, *, target=False):
        return (
            capacities.per_forward_workspace_bytes(
                num_bands=bands,
                history_capacity=req_to_token_rows * req_to_token_row_width
                if config.enable_verify_token_assert
                else 0,
                enable_write_input_assert=target and config.enable_write_input_assert,
                enable_info=config.enable_info and target,
                observe_prefix=target,
            )
            + per_runner
            + forwards * SingleForwardManager.allocation_bytes()
        )

    return (
        results
        + runner_bytes(num_target_bands, 1, target=True)
        + num_draft_pools * runner_bytes(draft_bands, forward_managers_per_runner)
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class CanaryLaunchCapacities:
    """Sizes of the forward workspace a canary manager allocates at install. Computed
    once at install_canary from ServerArgs + ModelRunner metadata; all fields are upper
    bounds - actual per-step usage may be smaller but never larger.

    Fields:
        per_forward_verify_capacity: maximum logical prefix references.
            Many requests can share even a single slot. Padding lanes do
            not count.
        per_forward_write_req_capacity: WritePlan row capacity for per-forward writes, also used
            to size the static PlanInput buffers (= max batch size under cuda graph).
        per_forward_write_entry_capacity: Capacity for saved input tokens, positions and physical write rows,
            one entry per token written in a single forward.
    """

    per_forward_verify_capacity: int
    per_forward_write_req_capacity: int
    per_forward_write_entry_capacity: int

    def __post_init__(self) -> None:
        for name, value in (
            ("per_forward_verify_capacity", self.per_forward_verify_capacity),
            ("per_forward_write_req_capacity", self.per_forward_write_req_capacity),
            ("per_forward_write_entry_capacity", self.per_forward_write_entry_capacity),
        ):
            if value <= 0:
                raise ValueError(f"kv-canary: {name} must be positive, got {value}")

    @classmethod
    def from_args(
        cls,
        *,
        req_to_token_pool_size: int,
        max_seq_len_per_req: int,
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

        from sglang.srt.layers.dp_attention import get_eager_max_batch_size

        prefill = cuda_graph_config.prefill if cuda_graph_config is not None else None
        prefill_lanes = (prefill.full_prefill_max_req or 0) if prefill else 0
        max_bs = get_eager_max_batch_size(
            max(cuda_graph_max_bs, req_to_token_pool_size, prefill_lanes)
        )
        if max_bs > 4096:
            raise ValueError(
                f"kv-canary: {max_bs} lanes exceed the plan bounds, reduce --max-running-requests or graph batch size"
            )
        # The scans count live references in int64 and disable verification
        # on overflow of the int32 result. Table capacity alone is not a launch.
        references = min(req_to_token_pool_size * max_seq_len_per_req, 2**31 - 1)

        # A prefill graph can pad past the chunk size. A single long prompt,
        # indivisible input or dynamic PP chunk can exceed the normal budget.
        schedule = get_schedule()
        decode_tokens = max_bs * num_tokens_per_req
        eager_tokens = max(
            max_prefill_tokens, schedule.chunked_prefill_size or 0, max_seq_len_per_req
        )
        if schedule.enable_mixed_chunk:
            eager_tokens += decode_tokens
        eager_tokens = get_eager_max_batch_size(eager_tokens)
        graph_tokens = max(prefill.bs or [0]) if prefill else 0
        write_entry_capacity = max(decode_tokens, eager_tokens, graph_tokens)

        return cls(
            per_forward_verify_capacity=references,
            per_forward_write_req_capacity=max_bs,
            per_forward_write_entry_capacity=write_entry_capacity,
        )

    def per_forward_workspace_bytes(
        self,
        *,
        num_bands: int,
        history_capacity: int = 0,
        enable_write_input_assert: bool = False,
        enable_info: bool = False,
        observe_prefix: bool = True,
    ) -> int:
        return ForwardWorkspace.allocation_bytes(
            history_capacity=history_capacity,
            enable_write_input_assert=enable_write_input_assert,
            enable_info=enable_info,
            observe_prefix=observe_prefix,
            num_bands=num_bands,
            write_req_capacity=self.per_forward_write_req_capacity,
            write_entry_capacity=self.per_forward_write_entry_capacity,
        )
