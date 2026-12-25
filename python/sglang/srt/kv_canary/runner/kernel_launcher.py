from __future__ import annotations

from typing import Callable

import torch

from sglang.kernels.ops.kv_canary.consts import (
    RealKvHashMode,
)
from sglang.kernels.ops.kv_canary.plan.offsets_kernel import (
    launch_plan_offsets_kernel,
    snapshot_stores,
)
from sglang.kernels.ops.kv_canary.verify import (
    CanaryLaunchTag,
    ForwardChecks,
    VerifyPlan,
)
from sglang.kernels.ops.kv_canary.write import WritePlan
from sglang.srt.kv_canary.endpoint import CanaryEndpoint, is_sweep_tag, launches_for
from sglang.srt.kv_canary.expected_inputs import ExpectedInputs
from sglang.srt.kv_canary.plan_input import PlanInput
from sglang.srt.kv_canary.state import ViolationLog
from sglang.srt.kv_canary.storage.api import CanaryBand


def invoke_plan(
    *,
    plan_input: PlanInput,
    verify_plan: ForwardChecks,
    write_plan: WritePlan,
    write_rows: torch.Tensor,
    num_label_rows: int,
    table_shape: tuple[int, int],
    swa_window_size: int,
) -> None:
    """Borrow the active attention IDs and snapshot only this step's writes."""
    rows, first_slot = verify_plan.rows, verify_plan.first
    out_cache_loc = plan_input.out_cache_loc
    if swa_window_size and out_cache_loc.numel() and rows.stores is None:
        raise ValueError("Missing physical window write slice")
    stores = rows.stores if rows.stores is not None else out_cache_loc
    snapshot_stores(
        stores, write_rows, first_slot, num_label_rows, out_cache_loc.numel()
    )
    launch_plan_offsets_kernel(
        req_pool_indices=plan_input.req_pool_indices,
        prefix_lens=plan_input.prefix_lens,
        extend_seq_lens=plan_input.extend_seq_lens,
        table_shape=table_shape,
        out_verify_offsets_scratch=verify_plan.offsets,
        out_write_offsets=write_plan.write_offsets,
        out_write_seed_slot_indices=write_plan.write_seed_slot_indices,
        out_verify_num_valid=verify_plan.verify_num_valid,
        out_verify_enable=verify_plan.enable,
        out_write_num_valid_reqs=write_plan.write_num_valid_reqs,
        observations=write_plan.observations,
        num_tokens=out_cache_loc.numel(),
        require_exact_writes=plan_input.require_exact_writes,
        swa_window_size=swa_window_size,
        verify_capacity=verify_plan.reference_limit,
        rows=rows,
        row_layout=verify_plan.row_layout,
        first=first_slot,
        limit=num_label_rows,
    )


def launch_endpoints_per_forward(
    *,
    endpoints: tuple[CanaryEndpoint, ...],
    group: CanaryBand,
    tag_filter: Callable[[CanaryLaunchTag], bool],
    verify_plan: ForwardChecks,
    write_plan: WritePlan,
    write_rows: torch.Tensor,
    inputs: PlanInput,
    expected_inputs: ExpectedInputs | None,
    violation_log: ViolationLog,
    real_kv_hash_mode: RealKvHashMode,
    enable_verify_token_assert: bool,
    skip_unknown_stored_token: bool = False,
) -> None:
    if expected_inputs is not None and (
        expected_inputs.tokens.shape != inputs.input_ids.shape
        or expected_inputs.positions.shape != inputs.positions.shape
    ):
        raise RuntimeError(
            "kv-canary: write oracle must cover the current tokens and positions"
        )

    active_endpoints = [
        endpoint
        for endpoint in endpoints
        if launches_for(endpoint, group)
        and tag_filter(endpoint.kernel_kind)
        and not is_sweep_tag(endpoint.kernel_kind)
    ]
    assert len(active_endpoints) > 0

    for endpoint in active_endpoints:
        endpoint.launch_per_forward(
            verify_plan=verify_plan,
            write_plan=write_plan,
            input_ids=inputs.input_ids,
            positions=inputs.positions,
            write_rows=write_rows,
            enable_verify_token_assert=enable_verify_token_assert,
            expected_inputs=expected_inputs,
            violation_log=violation_log,
            real_kv_hash_mode=real_kv_hash_mode,
            skip_unknown_stored_token=skip_unknown_stored_token,
        )


def launch_endpoints_sweep(
    *,
    endpoints: tuple[CanaryEndpoint, ...],
    group: CanaryBand,
    verify_plan: VerifyPlan,
    violation_log: ViolationLog,
    real_kv_hash_mode: RealKvHashMode,
) -> None:
    active_endpoints = [
        endpoint
        for endpoint in endpoints
        if launches_for(endpoint, group) and is_sweep_tag(endpoint.kernel_kind)
    ]
    assert len(active_endpoints) > 0

    for endpoint in active_endpoints:
        endpoint.launch_sweep(
            verify_plan=verify_plan,
            violation_log=violation_log,
            real_kv_hash_mode=real_kv_hash_mode,
        )
