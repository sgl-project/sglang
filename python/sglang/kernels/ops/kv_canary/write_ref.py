from __future__ import annotations

import torch

from sglang.kernels.ops.kv_canary import consts
from sglang.kernels.ops.kv_canary.consts import (
    canary_chain_extend_hash,
    to_signed_int64,
)
from sglang.kernels.ops.kv_canary.label_rows import (
    label_rows_on_host,
    store_label_rows_from_host,
)
from sglang.kernels.ops.kv_canary.verify import (
    VerifyOrWriteContext,
)
from sglang.kernels.ops.kv_canary.verify_ref import (
    _compute_real_kv_hash_scalar,
    compute_slot_hash,
    materialize_real_kv_sources,
)
from sglang.kernels.ops.kv_canary.write import WritePlan


def launch_canary_write_kernel_torch_reference(
    *,
    context: VerifyOrWriteContext,
    plan: WritePlan,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    enable_write_input_assert: bool,
    expected_input_tokens: torch.Tensor | None,
    expected_input_positions: torch.Tensor | None,
    seal: bool = False,
) -> None:
    canary_buf = context.canary_buf
    kernel_kind = context.kernel_kind
    violation_ring = context.violation_ring
    violation_write_index = context.violation_write_index
    slot_run_counter = context.slot_run_counter
    kernel_run_counter = context.kernel_run_counter
    real_kv_sources = context.real_kv_sources
    real_kv_hash_mode = context.real_kv_hash_mode
    enable_chain_position_assert_value = int(
        context.enable_chain_position_assert.detach().to("cpu").item()
    )

    work_device = torch.device("cpu")

    kernel_run_counter.add_(1)

    num_valid_reqs = int(plan.write_num_valid_reqs.detach().to("cpu").item())
    req_capacity = int(plan.write_seed_slot_indices.shape[0])
    active_reqs = max(0, min(num_valid_reqs, req_capacity))
    if active_reqs <= 0:
        return

    write_offsets_host = plan.write_offsets.detach().to(
        device=work_device, dtype=torch.int64
    )
    seed_slot_indices_host = plan.write_seed_slot_indices[:active_reqs].to(
        device=work_device, dtype=torch.int64
    )
    input_ids_host = input_ids.detach().to(device=work_device, dtype=torch.int64)
    positions_host = positions.detach().to(device=work_device, dtype=torch.int64)
    out_cache_loc_host = out_cache_loc.detach().to(
        device=work_device, dtype=torch.int64
    )

    total_entries = int(write_offsets_host[active_reqs].item())
    if total_entries <= 0 and plan.observations is None:
        return

    buf_i64 = label_rows_on_host(canary_buf)

    if enable_write_input_assert:
        if expected_input_tokens is None or expected_input_positions is None:
            raise ValueError(
                "kv-canary: expected input tensors are required when enable_write_input_assert=True"
            )
        expected_input_tokens_host = expected_input_tokens.detach().to(
            device=work_device, dtype=torch.int64
        )
        expected_input_positions_host = expected_input_positions.detach().to(
            device=work_device, dtype=torch.int64
        )
    else:
        if expected_input_tokens is not None or expected_input_positions is not None:
            raise ValueError(
                "kv-canary: expected input tensors must be None when enable_write_input_assert=False"
            )
        expected_input_tokens_host = None
        expected_input_positions_host = None

    # A superset of the slots the loop below folds: the per-req entry ranges all lie
    # inside [0, total_entries), and gathering a spare row is harmless.
    write_slot_indices = [
        slot for slot in out_cache_loc_host[:total_entries].tolist() if slot >= 0
    ]
    host_real_kv_sources = materialize_real_kv_sources(
        real_kv_sources=real_kv_sources,
        real_kv_hash_mode=real_kv_hash_mode,
        slot_indices=write_slot_indices,
        work_device=work_device,
    )

    violation_rows: list[list[int]] = []
    total_slots_written = 0

    for r in range(active_reqs):
        entry_start = int(write_offsets_host[r].item())
        entry_end = int(write_offsets_host[r + 1].item())
        entry_count = entry_end - entry_start
        if entry_count <= 0 and plan.observations is None:
            continue

        seed_slot = int(seed_slot_indices_host[r].item())
        running_prev_hash = compute_slot_hash(buf_i64, seed_slot)
        obs = None if plan.observations is None else plan.observations[r]
        before = total_slots_written
        if obs is not None and int(obs[0]) not in (
            consts.OBS_PADDING,
            consts.OBS_INCOMPLETE,
        ):
            if seed_slot == consts.UNBOUND_ROW or int(plan.prefix_lens[r]) < 0:
                obs[1] = 0
                obs[0] = consts.OBS_INCOMPLETE
            elif seal:
                if int(obs[0]) == consts.OBS_STAMPED and int(obs[1]) != to_signed_int64(
                    running_prev_hash
                ):
                    obs[1] = 0
                    obs[0] = consts.OBS_INCOMPLETE
            elif int(obs[0]) == consts.OBS_PLANNED:
                obs[1] = to_signed_int64(running_prev_hash)
                obs[0] = consts.OBS_STAMPED
        if not seal and seed_slot == consts.UNBOUND_ROW and entry_count > 0:
            violation_rows.append(
                _unbound_row(
                    kernel_kind=int(kernel_kind),
                    position=int(positions_host[entry_start].item()) - 1,
                    token=-1,
                    prev_hash=running_prev_hash,
                )
            )

        do_chain_position_assert = (seed_slot >= 0) and (
            enable_chain_position_assert_value != 0
        )
        if do_chain_position_assert:
            running_prev_position = int(
                buf_i64[seed_slot, consts.CANARY_FIELD_POSITION].item()
            )
        else:
            running_prev_position = 0

        for entry_offset in range(entry_count):
            entry_idx = entry_start + entry_offset
            slot = int(out_cache_loc_host[entry_idx].item())
            token = int(input_ids_host[entry_idx].item())
            position = int(positions_host[entry_idx].item())
            if slot < 0:
                if not seal and slot == consts.UNBOUND_ROW:
                    violation_rows.append(
                        _unbound_row(
                            kernel_kind=int(kernel_kind),
                            position=position,
                            token=token,
                            prev_hash=running_prev_hash,
                        )
                    )
                continue

            if seal:
                violation_rows += _seal_row(
                    buf_i64,
                    slot=slot,
                    token=token,
                    position=position,
                    expected_chain_hash=to_signed_int64(running_prev_hash),
                    kernel_kind=int(kernel_kind),
                )
                buf_i64[slot, consts.CANARY_FIELD_REAL_KV_HASH] = to_signed_int64(
                    _compute_real_kv_hash_scalar(
                        slot_idx=slot, host_sources=host_real_kv_sources
                    )
                )
                running_prev_hash = canary_chain_extend_hash(
                    running_prev_hash, token, position
                )
                total_slots_written += 1
                continue

            real_kv_hash_u64 = _compute_real_kv_hash_scalar(
                slot_idx=slot,
                host_sources=host_real_kv_sources,
            )

            if enable_write_input_assert:
                assert expected_input_tokens_host is not None
                assert expected_input_positions_host is not None
                mismatch_bits = consts.FailReason(0)
                expected_token = int(expected_input_tokens_host[entry_idx].item())
                expected_position = int(expected_input_positions_host[entry_idx].item())
                if token != expected_token:
                    mismatch_bits |= consts.FailReason.WRITE_TOKEN_MISMATCH
                if position != expected_position:
                    mismatch_bits |= consts.FailReason.WRITE_POSITION_MISMATCH
                if mismatch_bits != consts.FailReason(0):
                    row = [0] * consts.VIOLATION_FIELDS
                    row[consts.VIOLATION_FIELD_KERNEL_KIND] = int(kernel_kind)
                    row[consts.VIOLATION_FIELD_SLOT_IDX] = slot
                    row[consts.VIOLATION_FIELD_POSITION] = position
                    row[consts.VIOLATION_FIELD_STORED_TOKEN] = token
                    row[consts.VIOLATION_FIELD_EXPECTED_TOKEN] = expected_token
                    row[consts.VIOLATION_FIELD_STORED_CHAIN_HASH] = to_signed_int64(
                        running_prev_hash
                    )
                    row[consts.VIOLATION_FIELD_EXPECTED_AUX] = expected_position
                    row[consts.VIOLATION_FIELD_FAIL_REASON_BITS] = int(mismatch_bits)
                    violation_rows.append(row)

            if do_chain_position_assert:
                expected_position_chain = running_prev_position + 1
                if position != expected_position_chain:
                    row = [0] * consts.VIOLATION_FIELDS
                    row[consts.VIOLATION_FIELD_KERNEL_KIND] = int(kernel_kind)
                    row[consts.VIOLATION_FIELD_SLOT_IDX] = slot
                    row[consts.VIOLATION_FIELD_POSITION] = position
                    row[consts.VIOLATION_FIELD_STORED_TOKEN] = token
                    row[consts.VIOLATION_FIELD_EXPECTED_TOKEN] = token
                    row[consts.VIOLATION_FIELD_STORED_CHAIN_HASH] = to_signed_int64(
                        running_prev_hash
                    )
                    row[consts.VIOLATION_FIELD_EXPECTED_AUX] = expected_position_chain
                    row[consts.VIOLATION_FIELD_FAIL_REASON_BITS] = int(
                        consts.FailReason.WRITE_POSITION_MISMATCH
                    )
                    violation_rows.append(row)
                running_prev_position = position

            buf_i64[slot, consts.CANARY_FIELD_TOKEN] = token
            buf_i64[slot, consts.CANARY_FIELD_POSITION] = position
            buf_i64[slot, consts.CANARY_FIELD_PREV_HASH] = to_signed_int64(
                running_prev_hash
            )
            buf_i64[slot, consts.CANARY_FIELD_REAL_KV_HASH] = to_signed_int64(
                real_kv_hash_u64
            )

            running_prev_hash = canary_chain_extend_hash(
                running_prev_hash, token, position
            )

            total_slots_written += 1

        if obs is not None and int(obs[0]) == consts.OBS_STAMPED:
            if total_slots_written - before != entry_count:
                obs[1] = 0
                obs[0] = consts.OBS_INCOMPLETE
            elif seal:
                if entry_count:
                    obs[1] = to_signed_int64(
                        compute_slot_hash(
                            buf_i64, int(out_cache_loc_host[entry_end - 1])
                        )
                    )
                obs[0] = int(plan.prefix_lens[r]) + entry_count
    store_label_rows_from_host(canary_buf, buf_i64)

    slot_run_counter.add_(total_slots_written)

    if len(violation_rows) == 0:
        return

    base_idx = int(violation_write_index.detach().to("cpu").item())
    int32_max = (1 << 31) - 1
    if base_idx < 0 or base_idx >= int32_max:
        return
    ring_capacity = int(violation_ring.shape[0])
    new_rows = torch.tensor(violation_rows, dtype=torch.int64, device=work_device)
    write_count_in_ring = max(0, min(len(violation_rows), ring_capacity - base_idx))
    if write_count_in_ring > 0:
        ring_host = violation_ring.detach().to(device=work_device)
        ring_host[base_idx : base_idx + write_count_in_ring, :] = new_rows[
            :write_count_in_ring, :
        ]
        violation_ring.copy_(ring_host.to(violation_ring.device))

    violation_write_index[0] = min(int32_max, base_idx + len(violation_rows))


def _seal_row(
    buf_i64: torch.Tensor,
    *,
    slot: int,
    token: int,
    position: int,
    expected_chain_hash: int,
    kernel_kind: int,
) -> list[list[int]]:
    stored_token = int(buf_i64[slot, consts.CANARY_FIELD_TOKEN].item())
    stored_position = int(buf_i64[slot, consts.CANARY_FIELD_POSITION].item())
    stored_chain_hash = int(buf_i64[slot, consts.CANARY_FIELD_PREV_HASH].item())
    fail_reason = consts.FailReason(0)
    if stored_token != token:
        fail_reason |= consts.FailReason.VERIFY_TOKEN_MISMATCH
    if stored_position != position:
        fail_reason |= consts.FailReason.VERIFY_POSITION_MISMATCH
    if stored_chain_hash != expected_chain_hash:
        fail_reason |= consts.FailReason.VERIFY_CHAIN_HASH_MISMATCH
    if fail_reason == consts.FailReason(0):
        return []
    row = [0] * consts.VIOLATION_FIELDS
    row[consts.VIOLATION_FIELD_KERNEL_KIND] = kernel_kind
    row[consts.VIOLATION_FIELD_SLOT_IDX] = slot
    row[consts.VIOLATION_FIELD_POSITION] = stored_position
    row[consts.VIOLATION_FIELD_STORED_TOKEN] = stored_token
    row[consts.VIOLATION_FIELD_EXPECTED_TOKEN] = token
    row[consts.VIOLATION_FIELD_STORED_CHAIN_HASH] = stored_chain_hash
    row[consts.VIOLATION_FIELD_EXPECTED_AUX] = expected_chain_hash
    row[consts.VIOLATION_FIELD_FAIL_REASON_BITS] = int(fail_reason)
    return [row]


def _unbound_row(
    *, kernel_kind: int, position: int, token: int, prev_hash: int
) -> list[int]:
    row = [0] * consts.VIOLATION_FIELDS
    row[consts.VIOLATION_FIELD_KERNEL_KIND] = kernel_kind
    row[consts.VIOLATION_FIELD_SLOT_IDX] = consts.UNBOUND_ROW
    row[consts.VIOLATION_FIELD_POSITION] = position
    row[consts.VIOLATION_FIELD_STORED_TOKEN] = token
    row[consts.VIOLATION_FIELD_EXPECTED_TOKEN] = token
    row[consts.VIOLATION_FIELD_STORED_CHAIN_HASH] = to_signed_int64(prev_hash)
    row[consts.VIOLATION_FIELD_FAIL_REASON_BITS] = int(
        consts.FailReason.WRITE_ROW_UNBOUND
    )
    return row
