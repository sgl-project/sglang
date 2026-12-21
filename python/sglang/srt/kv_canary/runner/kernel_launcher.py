from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Callable

import msgspec
import torch

from sglang.kernels.ops.kv_canary.consts import (
    RealKvHashMode,
)
from sglang.kernels.ops.kv_canary.plan.offsets_kernel import launch_plan_offsets_kernel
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
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.mem_cache.kv.alloc.prepared_read import bind_forward_addresses

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


_BOUNDARY_INT_DTYPES = (torch.int32, torch.int64)
_INPUT_IDS = "forward_batch.input_ids"
_OUT_LOC = "forward_batch.out_cache_loc"
_POSITIONS = "forward_batch.positions"


class ForwardInputs(msgspec.Struct, frozen=True, kw_only=True):
    """A forward's token ids, positions and request-table ids of its new rows,
    as int64, taken before the forward so the tail reads what the head read."""

    input_ids: torch.Tensor
    positions: torch.Tensor
    out_cache_loc: torch.Tensor


def forward_inputs(forward_batch: ForwardBatch) -> ForwardInputs:
    return ForwardInputs(
        # Copies: a forward may rewrite them in place (multimodal placeholder
        # ids, Gemma's positions), and the tail checks what the head stamped.
        input_ids=_snapshot_int64(forward_batch.input_ids, _INPUT_IDS),
        positions=_snapshot_int64(forward_batch.positions, _POSITIONS),
        out_cache_loc=_canonicalize_boundary_int64(
            forward_batch.out_cache_loc, _OUT_LOC
        ),
    )


def invoke_plan(
    *,
    plan_input: PlanInput,
    verify_plan: ForwardChecks,
    write_plan: WritePlan,
    write_rows: torch.Tensor,
    group: CanaryBand,
    num_label_rows: int,
    req_to_token: torch.Tensor,
    out_cache_loc: torch.Tensor,
    swa_window_size: int,
    reader,
    binding,
) -> ForwardChecks:
    """Bind a checked physical source and the actual stores for both passes."""
    window = swa_window_size if group.kind is PoolKind.SWA else 0
    requests = plan_input.req_pool_indices
    ends = plan_input.prefix_lens
    source = group.addresses
    if source.bounds.limit != num_label_rows:
        raise ValueError("Physical address range does not match this band's labels")
    read = bind_forward_addresses(
        reader=reader,
        key=group.sub_pool or ("swa" if group.kind is PoolKind.SWA else "full"),
        source=source,
        binding=binding,
        table=req_to_token,
        requests=requests,
        ends=ends,
        window=window,
        starts=verify_plan.verify_expected_positions,
        previous=verify_plan.verify_prev_slot_indices,
        seeds=write_plan.write_seed_slot_indices,
        status=verify_plan.address_lanes,
        writes=out_cache_loc,
        destinations=write_rows,
    )
    launch_plan_offsets_kernel(
        req_pool_indices=requests,
        prefix_lens=ends,
        extend_seq_lens=plan_input.extend_seq_lens,
        table_shape=req_to_token.shape,
        out_verify_offsets_scratch=verify_plan.offsets,
        out_write_offsets=write_plan.write_offsets,
        out_write_seed_slot_indices=write_plan.write_seed_slot_indices,
        out_verify_num_valid=verify_plan.verify_num_valid,
        out_verify_enable=verify_plan.enable,
        out_write_num_valid_reqs=write_plan.write_num_valid_reqs,
        observations=write_plan.observations,
        num_tokens=out_cache_loc.numel(),
        swa_window_size=window,
        verify_capacity=verify_plan.reference_limit,
        address_lanes=read.lanes,
    )
    return replace(verify_plan, prepared=read)


def launch_endpoints_per_forward(
    *,
    endpoints: tuple[CanaryEndpoint, ...],
    group: CanaryBand,
    tag_filter: Callable[[CanaryLaunchTag], bool],
    verify_plan: VerifyPlan | ForwardChecks,
    write_plan: WritePlan,
    write_rows: torch.Tensor,
    inputs: ForwardInputs,
    expected_inputs: ExpectedInputs,
    violation_log: ViolationLog,
    real_kv_hash_mode: RealKvHashMode,
    enable_write_input_assert: bool,
    enable_verify_token_assert: bool,
    skip_unknown_stored_token: bool = False,
) -> None:
    num_tokens = int(inputs.positions.shape[0])
    if expected_inputs.tokens.shape[0] != num_tokens:
        raise RuntimeError(
            f"kv-canary: expected_inputs.tokens shape {expected_inputs.tokens.shape[0]} "
            f"!= num_tokens {num_tokens}; caller must slice before invoking"
        )
    if expected_inputs.positions.shape[0] != num_tokens:
        raise RuntimeError(
            f"kv-canary: expected_inputs.positions shape {expected_inputs.positions.shape[0]} "
            f"!= num_tokens {num_tokens}; caller must slice before invoking"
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
            enable_write_input_assert=enable_write_input_assert,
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
    verify_plan: VerifyPlan | ForwardChecks,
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


def _snapshot_int64(tensor: torch.Tensor | None, name: str) -> torch.Tensor | None:
    if tensor is None:
        return None
    _require_boundary_int_dtype(tensor, name)
    return tensor.to(
        dtype=torch.int64, memory_format=torch.contiguous_format, copy=True
    )


def _canonicalize_boundary_int64(
    tensor: torch.Tensor | None, name: str
) -> torch.Tensor | None:
    if tensor is None:
        return None
    _require_boundary_int_dtype(tensor, name)
    return tensor.to(torch.int64).contiguous()


def _require_boundary_int_dtype(tensor: torch.Tensor, name: str) -> None:
    if tensor.dtype not in _BOUNDARY_INT_DTYPES:
        raise TypeError(
            f"kv-canary: {name} must have dtype torch.int32 or torch.int64, got {tensor.dtype}"
        )
