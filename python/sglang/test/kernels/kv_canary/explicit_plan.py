from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.ops.kv_canary._dispatch import use_torch_reference
from sglang.kernels.ops.kv_canary.plan.offsets_kernel import (
    _PLAN_BS_BLOCK_SIZE,
    launch_plan_offsets_kernel,
)
from sglang.kernels.ops.kv_canary.verify import VerifyPlan
from sglang.kernels.ops.kv_canary.write import WritePlan


def launch_canary_plan_kernels(
    *,
    verify_plan_out: VerifyPlan,
    write_plan_out: WritePlan,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    out_cache_loc: torch.Tensor,
    write_rows_out: torch.Tensor,
    swa_window_size: int,
    id_table: Optional[torch.Tensor],
    id_table_unit: int,
    num_label_rows: int,
    verify_capacity: int,
    req_to_verify_expected_tokens: Optional[torch.Tensor],
    req_to_verify_expected_tokens_valid_lens: Optional[torch.Tensor],
    kv_token_id_vs_position_offset: int,
) -> None:
    """Run the physical producer into fixture-owned CSR, expanding it only
    for comparisons against the original scalar oracle. Never used in serving.
    """
    from sglang.kernels.ops.kvcache.checked_read import (
        bind_physical_stores,
        prepare_physical_read,
    )
    from sglang.kernels.ops.kvcache.physical_ids import (
        AddressSource,
        PhysicalRows,
        ReadBinding,
    )

    if swa_window_size > 0 and id_table is None:
        raise ValueError(
            "kv-canary: launch_canary_plan_kernels requires id_table when swa_window_size > 0"
        )
    if int(write_rows_out.shape[0]) < int(out_cache_loc.shape[0]):
        raise ValueError(
            f"kv-canary: write_rows_out holds {int(write_rows_out.shape[0])} rows for "
            f"{int(out_cache_loc.shape[0])} tokens"
        )

    if use_torch_reference(verify_plan_out.verify_slot_indices.device):
        from sglang.kernels.ops.kv_canary.plan_ref import (
            launch_canary_plan_kernels_torch_reference,
        )

        launch_canary_plan_kernels_torch_reference(
            verify_plan_out=verify_plan_out,
            write_plan_out=write_plan_out,
            req_pool_indices=req_pool_indices,
            prefix_lens=prefix_lens,
            extend_seq_lens=extend_seq_lens,
            req_to_token=req_to_token,
            out_cache_loc=out_cache_loc,
            write_rows_out=write_rows_out,
            swa_window_size=swa_window_size,
            id_table=id_table,
            id_table_unit=id_table_unit,
            num_label_rows=num_label_rows,
            verify_capacity=verify_capacity,
            req_to_verify_expected_tokens=req_to_verify_expected_tokens,
            req_to_verify_expected_tokens_valid_lens=req_to_verify_expected_tokens_valid_lens,
            kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
        )
        return

    bs = int(req_pool_indices.shape[0])
    if bs > _PLAN_BS_BLOCK_SIZE:
        raise ValueError(
            f"kv-canary: launch_canary_plan_kernels supports at most bs={_PLAN_BS_BLOCK_SIZE} reqs per launch, "
            f"got bs={bs}. Bump _PLAN_BS_BLOCK_SIZE if real workloads need this."
        )
    device = verify_plan_out.verify_slot_indices.device
    verify_offsets_scratch = verify_plan_out.offsets
    if verify_offsets_scratch is None:
        verify_offsets_scratch = torch.empty(bs + 1, dtype=torch.int64, device=device)

    plan_verify_capacity = int(verify_plan_out.verify_slot_indices.shape[0])
    if verify_capacity != plan_verify_capacity:
        raise ValueError(
            f"kv-canary: launch_canary_plan_kernels verify_capacity={verify_capacity} does not match "
            f"verify_plan_out.verify_slot_indices.shape[0]={plan_verify_capacity}"
        )

    if write_plan_out.write_offsets.shape[0] > bs + 1:
        write_plan_out.write_offsets[bs + 1 :].zero_()

    # An empty map has no bound entries.
    if id_table is not None and not id_table.numel():
        id_table = torch.zeros(1, dtype=torch.int64, device=device)
    source = AddressSource.for_slots(num_label_rows, id_table, id_table_unit)
    starts = torch.empty_like(prefix_lens)
    previous = torch.empty_like(starts)
    rows = torch.empty_like(write_rows_out)
    bind_physical_stores(
        source=source,
        table=req_to_token,
        requests=req_pool_indices,
        ends=prefix_lens,
        window=swa_window_size,
        starts=starts,
        previous=previous,
        seeds=write_plan_out.write_seed_slot_indices,
        writes=out_cache_loc,
        actual=None,
        destinations=rows,
    )
    launch_plan_offsets_kernel(
        req_pool_indices=req_pool_indices,
        prefix_lens=prefix_lens,
        extend_seq_lens=extend_seq_lens,
        table_shape=req_to_token.shape,
        out_verify_offsets_scratch=verify_offsets_scratch,
        out_write_offsets=write_plan_out.write_offsets,
        out_write_seed_slot_indices=write_plan_out.write_seed_slot_indices,
        out_verify_num_valid=verify_plan_out.verify_num_valid,
        out_verify_enable=verify_plan_out.enable,
        out_write_num_valid_reqs=write_plan_out.write_num_valid_reqs,
        observations=write_plan_out.observations,
        num_tokens=out_cache_loc.numel(),
        swa_window_size=swa_window_size,
        verify_capacity=verify_capacity,
    )
    nwrite = int(write_plan_out.write_offsets[bs])
    write_rows_out[:nwrite].copy_(rows[:nwrite])
    n = int(verify_plan_out.verify_num_valid)
    if not n or not int(verify_plan_out.enable):
        return
    slots = verify_plan_out.verify_slot_indices[:n].zero_()
    physical = PhysicalRows(slots, verify_offsets_scratch, origin=starts)
    status = torch.empty((bs, 8), device=device, dtype=torch.int64)
    prepare_physical_read(
        source=source,
        binding=ReadBinding(physical),
        status=status,
        table=req_to_token,
        requests=req_pool_indices,
        ends=prefix_lens,
        window=swa_window_size,
        build=True,
    )
    slots.masked_fill_(slots == 0, -2)
    index = torch.arange(n, device=device)
    lane = torch.searchsorted(verify_offsets_scratch[1:], index, right=True)
    local = index - verify_offsets_scratch[lane]
    pos = local + starts[lane]
    verify_plan_out.verify_expected_positions[:n].copy_(pos)
    verify_plan_out.verify_prev_slot_indices[:n].copy_(
        torch.where(local == 0, previous[lane], slots[index - 1].clamp_min(0))
    )
    tokens = verify_plan_out.verify_expected_tokens[:n]
    tokens.fill_(-1)
    if req_to_verify_expected_tokens is not None:
        shifted = pos + kv_token_id_vs_position_offset
        valid = (shifted >= 0) & (
            shifted < req_to_verify_expected_tokens_valid_lens[lane]
        )
        tokens[valid] = req_to_verify_expected_tokens[
            req_pool_indices[lane[valid]], shifted[valid]
        ].long()
