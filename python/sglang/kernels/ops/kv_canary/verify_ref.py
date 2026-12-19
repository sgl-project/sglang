from __future__ import annotations

from typing import NamedTuple, Sequence

import torch

from sglang.kernels.ops.kv_canary import consts
from sglang.kernels.ops.kv_canary.consts import (
    U64_MASK,
    canary_chain_extend_hash,
    canary_chain_initial_hash,
    splitmix64,
    to_signed_int64,
)
from sglang.kernels.ops.kv_canary.label_rows import label_rows_on_host
from sglang.kernels.ops.kv_canary.verify import (
    RealKvSource,
    VerifyOrWriteContext,
    VerifyPlan,
)


def launch_canary_verify_kernel_torch_reference(
    *,
    context: VerifyOrWriteContext,
    plan: VerifyPlan,
    check_verify_expected_token: bool,
    check_fingerprint: bool = True,
    skip_unknown_stored_token: bool = False,
) -> None:
    canary_buf = context.canary_buf
    kernel_kind = context.kernel_kind
    violation_ring = context.violation_ring
    violation_write_index = context.violation_write_index
    slot_run_counter = context.slot_run_counter
    kernel_run_counter = context.kernel_run_counter
    real_kv_sources = context.real_kv_sources
    real_kv_hash_mode = context.real_kv_hash_mode

    work_device = torch.device("cpu")

    kernel_run_counter.add_(1)

    enable = int(plan.enable.detach().to("cpu").item())
    if enable == 0:
        return

    num_valid = int(
        plan.verify_slot_indices.new_empty(()).copy_(plan.verify_num_valid[0]).item()
    )
    capacity = (
        plan.reference_limit
        if plan.offsets is not None
        else plan.verify_slot_indices.numel()
    )
    active = max(0, min(num_valid, capacity))
    if active <= 0:
        return

    if plan.offsets is not None:
        offsets = plan.offsets.to(work_device)
        ids = torch.arange(active, device=work_device)
        lanes = torch.searchsorted(offsets[1:], ids, right=True)
        local = ids - offsets[lanes]
        expected_positions_host = (
            plan.verify_expected_positions.to(work_device)[lanes] + local
        )
        storage = plan.verify_slot_indices.to(work_device, torch.int64)
        records = plan.address_lanes.to(work_device)[lanes]
        base, origin, stop, issue, count = records[:, :5].unbind(1)
        sampled = records[:, 5:] >> 8
        failed = (
            (sampled == expected_positions_host[:, None])
            & (torch.arange(3, device=work_device) < count[:, None])
        ).any(1)
        overflow = count > 3
        relative = expected_positions_host - origin
        col = base + relative // plan.page_size
        valid = (
            ~overflow
            & ~failed
            & (relative >= 0)
            & (base >= 0)
            & (col >= base)
            & (col < stop)
            & (stop <= storage.numel())
            & (issue >= 0)
            & ((issue >> 8) != expected_positions_host)
        )
        slot_indices_host = torch.full_like(ids, consts.UNBOUND_ROW)
        slot_indices_host[valid] = (
            storage[col[valid]] * plan.page_size + relative[valid] % plan.page_size
        )
        limit = plan.prepared.bounds.limit
        slot_indices_host.masked_fill_(
            (slot_indices_host <= 0) | (slot_indices_host >= limit), consts.UNBOUND_ROW
        )
        prev_slot_indices_host = torch.where(
            local == 0,
            plan.verify_prev_slot_indices.to(work_device)[lanes],
            slot_indices_host[ids - 1],
        )
        prev_slot_indices_host.masked_fill_(
            prev_slot_indices_host == consts.UNBOUND_ROW, 0
        )
        expected_input_ids_host = torch.full_like(ids, -1)
        if check_verify_expected_token:
            bounds = plan.history_offsets.to(work_device)
            positions = expected_positions_host + plan.token_shift
            start = bounds[lanes]
            mask = (positions >= 0) & (positions < bounds[lanes + 1] - start)
            expected_input_ids_host[mask] = plan.verify_expected_tokens.to(work_device)[
                (start + positions)[mask]
            ]
    else:
        slot_indices_host = plan.verify_slot_indices[:active].to(
            device=work_device, dtype=torch.int64
        )
        if check_verify_expected_token:
            expected_input_ids_host = plan.verify_expected_tokens[:active].to(
                device=work_device, dtype=torch.int64
            )
        else:
            expected_input_ids_host = torch.full(
                (active,), -1, dtype=torch.int64, device=work_device
            )
        expected_positions_host = plan.verify_expected_positions[:active].to(
            device=work_device, dtype=torch.int64
        )
        prev_slot_indices_host = plan.verify_prev_slot_indices[:active].to(
            device=work_device, dtype=torch.int64
        )

    slot_run_counter.add_(active)

    kept_slots: list[int] = []
    kept_expected_positions: list[int] = []
    kept_expected_input_ids: list[int] = []
    kept_prev_slots: list[int] = []
    for k in range(active):
        s = int(slot_indices_host[k].item())
        # Skip SGLang's padded-token dummy KV slot so unfilled req_to_token entries (zero-initialized) do not
        # produce spurious chain_hash / position violations.
        if s != consts.TOKEN_TO_KV_SLOT_PADDING:
            kept_slots.append(s)
            kept_expected_positions.append(int(expected_positions_host[k].item()))
            kept_expected_input_ids.append(int(expected_input_ids_host[k].item()))
            kept_prev_slots.append(int(prev_slot_indices_host[k].item()))
    active = len(kept_slots)
    if active <= 0:
        return
    slot_indices_list: list[int] = kept_slots
    expected_positions_list: list[int] = kept_expected_positions
    expected_input_ids_list: list[int] = kept_expected_input_ids
    prev_slot_indices_list: list[int] = kept_prev_slots

    buf_i64 = label_rows_on_host(canary_buf)

    host_real_kv_sources = materialize_real_kv_sources(
        real_kv_sources=real_kv_sources,
        real_kv_hash_mode=real_kv_hash_mode,
        slot_indices=[s for s in slot_indices_list if s != consts.UNBOUND_ROW],
        work_device=work_device,
    )

    violation_rows: list[list[int]] = []

    for k in range(active):
        slot_idx = slot_indices_list[k]
        expected_position = expected_positions_list[k]
        expected_input_id = expected_input_ids_list[k]
        prev_slot = prev_slot_indices_list[k]

        if plan.offsets is not None and overflow[k]:
            rank = int(local[k])
            if rank >= int(count[k]):
                continue
            expected_position = int(sampled[k, rank]) if rank < 3 else -1
            expected_input_id, prev_slot = -1, int(lanes[k])
        if slot_idx == consts.UNBOUND_ROW:
            row = [0] * consts.VIOLATION_FIELDS
            row[consts.VIOLATION_FIELD_KERNEL_KIND] = int(kernel_kind)
            row[consts.VIOLATION_FIELD_SLOT_IDX] = slot_idx
            row[consts.VIOLATION_FIELD_POSITION] = expected_position
            row[consts.VIOLATION_FIELD_STORED_TOKEN] = -1
            row[consts.VIOLATION_FIELD_EXPECTED_TOKEN] = expected_input_id
            row[consts.VIOLATION_FIELD_EXPECTED_AUX] = prev_slot
            row[consts.VIOLATION_FIELD_FAIL_REASON_BITS] = int(
                consts.FailReason.VERIFY_ROW_UNBOUND
            )
            violation_rows.append(row)
            continue

        stored_token = int(buf_i64[slot_idx, consts.CANARY_FIELD_TOKEN].item())
        stored_position = int(buf_i64[slot_idx, consts.CANARY_FIELD_POSITION].item())
        stored_chain_hash = int(
            buf_i64[slot_idx, consts.CANARY_FIELD_PREFIX_HASH].item()
        )
        stored_real_kv_hash = int(
            buf_i64[slot_idx, consts.CANARY_FIELD_REAL_KV_HASH].item()
        )

        prev_reachable = prev_slot != consts.TOKEN_TO_KV_SLOT_PADDING
        if prev_reachable:
            expected_chain_hash = to_signed_int64(compute_slot_hash(buf_i64, prev_slot))
        else:
            expected_chain_hash = stored_chain_hash

        expected_real_kv_hash_u64 = _compute_real_kv_hash_scalar(
            slot_idx=slot_idx,
            host_sources=host_real_kv_sources,
        )
        expected_real_kv_hash = to_signed_int64(expected_real_kv_hash_u64)

        fail_reason = consts.FailReason(0)
        if prev_reachable and stored_chain_hash != expected_chain_hash:
            fail_reason |= consts.FailReason.VERIFY_CHAIN_HASH_MISMATCH
        if check_verify_expected_token:
            guessed = skip_unknown_stored_token and stored_token == consts.UNKNOWN_TOKEN
            if (
                expected_input_id != consts.UNKNOWN_TOKEN
                and not guessed
                and stored_token != expected_input_id
            ):
                fail_reason |= consts.FailReason.VERIFY_TOKEN_MISMATCH
        if stored_position != expected_position:
            fail_reason |= consts.FailReason.VERIFY_POSITION_MISMATCH
        if check_fingerprint and stored_real_kv_hash != expected_real_kv_hash:
            fail_reason |= consts.FailReason.VERIFY_REAL_KV_HASH_MISMATCH

        if fail_reason != consts.FailReason(0):
            row = [0] * consts.VIOLATION_FIELDS
            row[consts.VIOLATION_FIELD_KERNEL_KIND] = int(kernel_kind)
            row[consts.VIOLATION_FIELD_SLOT_IDX] = slot_idx
            row[consts.VIOLATION_FIELD_POSITION] = stored_position
            row[consts.VIOLATION_FIELD_STORED_TOKEN] = stored_token
            row[consts.VIOLATION_FIELD_EXPECTED_TOKEN] = expected_input_id
            row[consts.VIOLATION_FIELD_STORED_CHAIN_HASH] = stored_chain_hash
            row[consts.VIOLATION_FIELD_EXPECTED_AUX] = expected_chain_hash
            row[consts.VIOLATION_FIELD_FAIL_REASON_BITS] = int(fail_reason)
            violation_rows.append(row)

    if len(violation_rows) == 0:
        return

    num_new_violations = len(violation_rows)
    base_idx = int(
        violation_write_index.new_empty(()).copy_(violation_write_index[0]).item()
    )
    ring_capacity = int(violation_ring.shape[0])

    new_rows = torch.zeros(
        (num_new_violations, consts.VIOLATION_FIELDS), dtype=torch.int64
    )
    for v, row in enumerate(violation_rows):
        for f in range(consts.VIOLATION_FIELDS):
            new_rows[v, f] = row[f]

    write_count_in_ring = max(0, min(num_new_violations, ring_capacity - base_idx))
    if write_count_in_ring > 0:
        ring_host = violation_ring.detach().to(device=work_device)
        ring_host[base_idx : base_idx + write_count_in_ring, :] = new_rows[
            :write_count_in_ring, :
        ]
        violation_ring.copy_(ring_host.to(violation_ring.device))

    violation_write_index[0] = violation_write_index[0] + num_new_violations


def compute_slot_hash(buf_i64: torch.Tensor, source_slot_idx: int) -> int:
    if source_slot_idx < 0:
        return canary_chain_initial_hash()
    token = int(buf_i64[source_slot_idx, consts.CANARY_FIELD_TOKEN].item())
    position = int(buf_i64[source_slot_idx, consts.CANARY_FIELD_POSITION].item())
    prefix_hash = int(buf_i64[source_slot_idx, consts.CANARY_FIELD_PREFIX_HASH].item())
    return canary_chain_extend_hash(prefix_hash, token, position)


class _MaterializedRealKvSource(NamedTuple):
    """A ``RealKvSource`` narrowed to the rows one launch reads, on ``work_device``.

    ``row_lookup`` maps a source row (``slot_idx // page_size``) to its index in
    ``tensor_u8``, which holds only the gathered rows. The ``effective_*`` fields
    are what the launch's hash mode reads of each slot.
    """

    tensor_u8: torch.Tensor
    row_lookup: dict[int, int]
    page_size: int
    token_stride_bytes: int
    effective_read_bytes: int
    effective_num_segments: int
    segment_stride_bytes: int


def materialize_real_kv_sources(
    *,
    real_kv_sources: tuple[RealKvSource, ...],
    real_kv_hash_mode: consts.RealKvHashMode,
    slot_indices: Sequence[int],
    work_device: torch.device,
) -> tuple[_MaterializedRealKvSource, ...]:
    """Gather each source's read rows onto ``work_device`` once per launch.

    An empty tuple means nothing to hash; callers skip the per-slot fold."""
    mode = int(real_kv_hash_mode)
    if (
        mode == int(consts.RealKvHashMode.NONE)
        or len(real_kv_sources) == 0
        or len(slot_indices) == 0
    ):
        return ()

    materialized: list[_MaterializedRealKvSource] = []
    for source in real_kv_sources:
        # Gather on device first: copying the whole source is a KV-layer-sized transfer
        # (one row per token of the pool) on every launch.
        rows = sorted({slot_idx // source.page_size for slot_idx in slot_indices})
        row_index = torch.tensor(rows, dtype=torch.int64, device=source.tensor.device)
        tensor_u8 = (
            source.tensor.detach()
            .index_select(0, row_index)
            .to(device=work_device)
            .contiguous()
            .view(torch.uint8)
        )
        # PARTIAL mode reads the first 16 bytes of a slot's first segment.
        partial = mode == int(consts.RealKvHashMode.PARTIAL)
        materialized.append(
            _MaterializedRealKvSource(
                tensor_u8=tensor_u8,
                row_lookup={row: i for i, row in enumerate(rows)},
                page_size=source.page_size,
                token_stride_bytes=source.token_stride_bytes,
                effective_read_bytes=16 if partial else source.read_bytes_per_segment,
                effective_num_segments=1 if partial else source.num_segments,
                segment_stride_bytes=source.segment_stride_bytes,
            )
        )
    return tuple(materialized)


def _compute_real_kv_hash_scalar(
    *,
    slot_idx: int,
    host_sources: tuple[_MaterializedRealKvSource, ...],
) -> int:
    if len(host_sources) == 0:
        return 0

    acc: int = 0

    for source in host_sources:
        row = source.row_lookup[slot_idx // source.page_size]
        col_within_page = slot_idx % source.page_size
        col_start = col_within_page * source.token_stride_bytes

        # A slot's segments fold as one run of bytes: each is a multiple of 16
        # bytes, so no 8-byte word straddles two of them.
        raw_bytes: list[int] = []
        for segment in range(source.effective_num_segments):
            start = segment * source.segment_stride_bytes + col_start
            raw_bytes += source.tensor_u8[
                row, start : start + source.effective_read_bytes
            ].tolist()

        source_hash = _splitmix64_fold_bytes_scalar(raw_bytes=raw_bytes)

        combined = acc ^ source_hash
        acc = splitmix64(combined)

    return acc


def _splitmix64_fold_bytes_scalar(*, raw_bytes: list[int]) -> int:
    read_bytes = len(raw_bytes)
    pad = (8 - read_bytes % 8) % 8
    padded = raw_bytes + [0] * pad
    num_words = len(padded) // 8

    acc: int = 0
    for w in range(num_words):
        word: int = 0
        for k in range(8):
            word |= padded[w * 8 + k] << (8 * k)
        word &= U64_MASK
        acc = splitmix64(acc ^ word)

    return acc
