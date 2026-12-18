from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kv_canary.consts import (
    REQ_POOL_IDX_PADDING,
    TOKEN_TO_KV_SLOT_PADDING,
    UNBOUND_ROW,
)
from sglang.kernels.ops.kv_canary.plan.utils import (
    _compute_window_start,
    _require_1d,
    _require_2d,
    _require_dtype,
    _require_len,
    _require_min_len,
    _require_same_device,
    _resolve_id_table,
    _resolve_rows_tile,
)
from sglang.kernels.ops.kv_canary.verify import _assert_contiguous

# Upper bound on bs for _plan_offsets_kernel's block-level cumsum. Reqs larger than this exceed Triton's
# single-program tl.cumsum reach. Increase if real workloads ever push past it; the cap is intentionally
# generous so the wrapper never silently truncates.
_PLAN_BS_BLOCK_SIZE: int = 4096


def launch_plan_offsets_kernel(
    *,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    id_table: Optional[torch.Tensor],
    id_table_unit: int,
    num_label_rows: int,
    out_verify_offsets_scratch: torch.Tensor,
    out_write_offsets: torch.Tensor,
    out_write_seed_slot_indices: torch.Tensor,
    out_verify_num_valid: torch.Tensor,
    out_verify_enable: torch.Tensor,
    out_write_num_valid_reqs: torch.Tensor,
    swa_window_size: int,
    verify_capacity: int,
    observations: Optional[torch.Tensor] = None,
    num_tokens: int = 2**31 - 1,
) -> None:
    bs = int(req_pool_indices.shape[0])
    table_tensor, table_len, has_id_table = _resolve_id_table(
        id_table, out_verify_offsets_scratch.device
    )
    req_to_token_stride0 = int(req_to_token.stride(0))
    write_offsets_len = int(out_write_offsets.shape[0])
    write_req_capacity = int(out_write_seed_slot_indices.shape[0])

    _validate_offsets_kernel_inputs(
        req_pool_indices=req_pool_indices,
        prefix_lens=prefix_lens,
        extend_seq_lens=extend_seq_lens,
        req_to_token=req_to_token,
        table_tensor=table_tensor,
        out_verify_offsets_scratch=out_verify_offsets_scratch,
        out_write_offsets=out_write_offsets,
        out_write_seed_slot_indices=out_write_seed_slot_indices,
        out_verify_num_valid=out_verify_num_valid,
        out_verify_enable=out_verify_enable,
        out_write_num_valid_reqs=out_write_num_valid_reqs,
        bs=bs,
        req_to_token_stride0=req_to_token_stride0,
        table_len=table_len,
        has_id_table=has_id_table,
        id_table_unit=id_table_unit,
        num_label_rows=num_label_rows,
        write_offsets_len=write_offsets_len,
        write_req_capacity=write_req_capacity,
        verify_capacity=verify_capacity,
    )

    if observations is not None:
        if (
            observations.shape != (write_req_capacity, 2)
            or observations.dtype != torch.int64
            or not observations.is_contiguous()
            or observations.device != req_pool_indices.device
        ):
            raise ValueError(
                "kv-canary: expected contiguous int64 observations [lanes, 2] on the plan device"
            )
    _plan_offsets_kernel[(1,)](
        req_pool_indices,
        prefix_lens,
        extend_seq_lens,
        req_to_token,
        table_tensor,
        out_verify_offsets_scratch,
        out_write_offsets,
        out_write_seed_slot_indices,
        out_verify_num_valid,
        out_verify_enable,
        out_write_num_valid_reqs,
        observations,
        int(req_to_token.shape[0]),
        int(req_to_token.shape[1]),
        num_tokens,
        bs,
        req_to_token_stride0,
        table_len,
        int(id_table_unit),
        int(num_label_rows),
        BS_BLOCK=triton.next_power_of_2(max(1, bs)),
        SWA_WINDOW=int(swa_window_size),
        HAS_ID_TABLE=has_id_table,
        WRITE_OFFSETS_LEN=write_offsets_len,
        WRITE_REQ_CAPACITY=write_req_capacity,
        VERIFY_CAPACITY=verify_capacity,
        REQ_POOL_IDX_PADDING=REQ_POOL_IDX_PADDING,
        TOKEN_TO_KV_SLOT_PADDING=TOKEN_TO_KV_SLOT_PADDING,
        UNBOUND_ROW=UNBOUND_ROW,
    )


def _validate_offsets_kernel_inputs(
    *,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    table_tensor: torch.Tensor,
    out_verify_offsets_scratch: torch.Tensor,
    out_write_offsets: torch.Tensor,
    out_write_seed_slot_indices: torch.Tensor,
    out_verify_num_valid: torch.Tensor,
    out_verify_enable: torch.Tensor,
    out_write_num_valid_reqs: torch.Tensor,
    bs: int,
    req_to_token_stride0: int,
    table_len: int,
    has_id_table: bool,
    id_table_unit: int,
    num_label_rows: int,
    write_offsets_len: int,
    write_req_capacity: int,
    verify_capacity: int,
) -> None:
    _assert_contiguous(req_pool_indices, "req_pool_indices")
    _assert_contiguous(prefix_lens, "prefix_lens")
    _assert_contiguous(extend_seq_lens, "extend_seq_lens")
    _assert_contiguous(req_to_token, "req_to_token")
    _assert_contiguous(table_tensor, "id_table")
    _assert_contiguous(out_verify_offsets_scratch, "out_verify_offsets_scratch")
    _assert_contiguous(out_write_offsets, "out_write_offsets")
    _assert_contiguous(out_write_seed_slot_indices, "out_write_seed_slot_indices")
    _assert_contiguous(out_verify_num_valid, "out_verify_num_valid")
    _assert_contiguous(out_verify_enable, "out_verify_enable")
    _assert_contiguous(out_write_num_valid_reqs, "out_write_num_valid_reqs")

    _require_dtype(req_pool_indices, "req_pool_indices", torch.int64)
    _require_dtype(prefix_lens, "prefix_lens", torch.int64)
    _require_dtype(extend_seq_lens, "extend_seq_lens", torch.int64)
    _require_dtype(req_to_token, "req_to_token", torch.int32)
    _require_dtype(table_tensor, "id_table", torch.int64)
    _require_dtype(
        out_verify_offsets_scratch, "out_verify_offsets_scratch", torch.int64
    )
    _require_dtype(out_write_offsets, "out_write_offsets", torch.int64)
    _require_dtype(
        out_write_seed_slot_indices, "out_write_seed_slot_indices", torch.int64
    )
    _require_dtype(out_verify_num_valid, "out_verify_num_valid", torch.int32)
    _require_dtype(out_verify_enable, "out_verify_enable", torch.int32)
    _require_dtype(out_write_num_valid_reqs, "out_write_num_valid_reqs", torch.int32)

    if bs < 0 or bs > _PLAN_BS_BLOCK_SIZE:
        raise ValueError(
            f"kv-canary: offsets kernel bs must be in [0, {_PLAN_BS_BLOCK_SIZE}], got {bs}"
        )
    if write_offsets_len <= 0:
        raise ValueError(
            f"kv-canary: write_offsets_len must be positive, got {write_offsets_len}"
        )
    if write_req_capacity < 0:
        raise ValueError(
            f"kv-canary: write_req_capacity must be non-negative, got {write_req_capacity}"
        )
    if verify_capacity < 0:
        raise ValueError(
            f"kv-canary: verify_capacity must be non-negative, got {verify_capacity}"
        )
    if req_to_token_stride0 <= 0:
        raise ValueError(
            f"kv-canary: req_to_token_stride0 must be positive, got {req_to_token_stride0}"
        )
    if id_table_unit < 1:
        raise ValueError(
            f"kv-canary: id_table_unit must be positive, got {id_table_unit}"
        )
    if num_label_rows < 1:
        raise ValueError(
            f"kv-canary: num_label_rows must be positive, got {num_label_rows}"
        )

    _require_len(req_pool_indices, "req_pool_indices", bs)
    _require_len(prefix_lens, "prefix_lens", bs)
    _require_len(extend_seq_lens, "extend_seq_lens", bs)
    _require_2d(req_to_token, "req_to_token")
    _require_min_len(table_tensor, "id_table", max(table_len, 1))
    _require_min_len(
        out_verify_offsets_scratch,
        "out_verify_offsets_scratch",
        bs + 1,
    )
    _require_len(out_write_offsets, "out_write_offsets", write_offsets_len)
    _require_len(
        out_write_seed_slot_indices,
        "out_write_seed_slot_indices",
        write_req_capacity,
    )
    _require_len(out_verify_num_valid, "out_verify_num_valid", 1)
    _require_len(out_verify_enable, "out_verify_enable", 1)
    _require_len(out_write_num_valid_reqs, "out_write_num_valid_reqs", 1)
    _require_1d(table_tensor, "id_table")

    if write_offsets_len != write_req_capacity + 1:
        raise ValueError(
            f"kv-canary: write_offsets_len must equal write_req_capacity + 1, got "
            f"{write_offsets_len} and {write_req_capacity}"
        )
    if bs > write_req_capacity:
        raise ValueError(
            f"kv-canary: bs={bs} exceeds write_req_capacity={write_req_capacity}"
        )
    if req_to_token_stride0 != int(req_to_token.stride(0)):
        raise ValueError(
            f"kv-canary: req_to_token_stride0={req_to_token_stride0} does not match "
            f"req_to_token.stride(0)={int(req_to_token.stride(0))}"
        )

    _require_same_device(
        out_verify_offsets_scratch,
        "out_verify_offsets_scratch",
        (
            (req_pool_indices, "req_pool_indices"),
            (prefix_lens, "prefix_lens"),
            (extend_seq_lens, "extend_seq_lens"),
            (req_to_token, "req_to_token"),
            (table_tensor, "id_table"),
            (out_write_offsets, "out_write_offsets"),
            (out_write_seed_slot_indices, "out_write_seed_slot_indices"),
            (out_verify_num_valid, "out_verify_num_valid"),
            (out_verify_enable, "out_verify_enable"),
            (out_write_num_valid_reqs, "out_write_num_valid_reqs"),
        ),
    )


@triton.jit
def _plan_offsets_kernel(
    # Input pointers.
    req_pool_indices_ptr,
    prefix_lens_ptr,
    extend_seq_lens_ptr,
    req_to_token_ptr,
    id_table_ptr,
    # Output pointers.
    out_verify_offsets_ptr,
    out_write_offsets_ptr,
    out_write_seed_slot_indices_ptr,
    out_verify_num_valid_ptr,
    out_verify_enable_ptr,
    out_write_num_valid_reqs_ptr,
    observations,
    num_reqs,
    row_width,
    num_tokens,
    # Runtime sizes.
    bs,
    req_to_token_stride0,
    id_table_len,
    id_table_unit,
    num_label_rows,
    # Compile-time constants.
    BS_BLOCK: tl.constexpr,
    SWA_WINDOW: tl.constexpr,
    HAS_ID_TABLE: tl.constexpr,
    WRITE_OFFSETS_LEN: tl.constexpr,
    WRITE_REQ_CAPACITY: tl.constexpr,
    VERIFY_CAPACITY: tl.constexpr,
    REQ_POOL_IDX_PADDING: tl.constexpr,
    TOKEN_TO_KV_SLOT_PADDING: tl.constexpr,
    UNBOUND_ROW: tl.constexpr,
):
    bs_offs = tl.arange(0, BS_BLOCK)  # [BS_BLOCK]
    bs_mask = bs_offs < bs  # [BS_BLOCK] bool

    # Per-req inputs (int64 for canary-owned metadata; req_to_token keeps its pool dtype).
    rpi = tl.load(
        req_pool_indices_ptr + bs_offs, mask=bs_mask, other=REQ_POOL_IDX_PADDING
    )  # [BS_BLOCK]
    prefix_lens = tl.load(
        prefix_lens_ptr + bs_offs, mask=bs_mask, other=0
    )  # [BS_BLOCK]
    extend_lens = tl.load(
        extend_seq_lens_ptr + bs_offs, mask=bs_mask, other=0
    )  # [BS_BLOCK]

    is_active = (rpi != REQ_POOL_IDX_PADDING) & bs_mask  # [BS_BLOCK] bool
    # Neither pass may index an invalid request or read past the input.
    # Do the range check before the scans, even on corrupt int64 metadata.
    malformed = is_active & (
        (rpi < 0)
        | (rpi >= num_reqs)
        | (prefix_lens < 0)
        | (prefix_lens > row_width)
        | (extend_lens < 0)
        | (extend_lens > num_tokens)
    )
    prefix_lens = tl.where(malformed, 0, prefix_lens)
    extend_lens = tl.where(malformed, 0, extend_lens)
    has_prefix = is_active & (prefix_lens > 0)  # [BS_BLOCK] bool

    window_starts = _compute_window_start(prefix_lens, SWA_WINDOW)  # [BS_BLOCK]

    verify_lens = prefix_lens - window_starts  # [BS_BLOCK]
    verify_lens = tl.where(verify_lens > 0, verify_lens, 0)
    verify_lens = tl.where(is_active, verify_lens, 0)
    verify_exclusive, total_verify = _exclusive_offsets_and_total(verify_lens)

    write_lens = tl.where(extend_lens > 0, extend_lens, 0)  # [BS_BLOCK]
    write_lens = tl.where(is_active, write_lens, 0)
    write_exclusive, total_write = _exclusive_offsets_and_total(write_lens)

    invalid = (tl.sum(malformed.to(tl.int32), 0) > 0) | (total_write > num_tokens)
    # A malformed lane can shift all later writes. Do not stamp a partial plan.
    total_write = tl.where(invalid, 0, total_write)
    write_exclusive = tl.where(invalid, 0, write_exclusive)
    _plan_verify_offsets(
        verify_exclusive,
        total_verify,
        bs_offs,
        bs_mask,
        out_verify_offsets_ptr,
        out_verify_num_valid_ptr,
        out_verify_enable_ptr,
        bs,
        VERIFY_CAPACITY,
    )
    if observations is not None:
        # Fresh on every replay, even if HEAD or TAIL never runs. A plan
        # overflow disables the cached checks, so it cannot certify a lane.
        state = tl.where(invalid | (total_verify > VERIFY_CAPACITY), -3, -2)
        tl.store(
            observations + 2 * bs_offs, tl.where(is_active, state, -1), mask=bs_mask
        )
        tl.store(observations + 2 * bs_offs + 1, 0, mask=bs_mask)
    _plan_write_offsets(
        rpi,
        prefix_lens,
        has_prefix & (write_lens > 0) if observations is None else has_prefix,
        write_exclusive,
        total_write,
        has_prefix,
        bs_offs,
        bs_mask,
        req_to_token_ptr,
        id_table_ptr,
        out_write_offsets_ptr,
        out_write_seed_slot_indices_ptr,
        out_write_num_valid_reqs_ptr,
        bs,
        req_to_token_stride0,
        id_table_len,
        id_table_unit,
        num_label_rows,
        BS_BLOCK,
        HAS_ID_TABLE,
        WRITE_OFFSETS_LEN,
        WRITE_REQ_CAPACITY,
        TOKEN_TO_KV_SLOT_PADDING,
        UNBOUND_ROW,
    )


@triton.jit
def _exclusive_offsets_and_total(lens):
    inclusive = tl.cumsum(lens, axis=0)
    return inclusive - lens, tl.sum(lens, axis=0)


@triton.jit
def _plan_verify_offsets(
    verify_exclusive,
    total_verify,
    bs_offs,
    bs_mask,
    out_verify_offsets_ptr,
    out_verify_num_valid_ptr,
    out_verify_enable_ptr,
    bs,
    VERIFY_CAPACITY: tl.constexpr,
):
    tl.store(
        out_verify_offsets_ptr + bs_offs,
        verify_exclusive.to(tl.int64),
        mask=bs_mask,
    )
    tl.store(out_verify_offsets_ptr + bs, total_verify.to(tl.int64))

    # Scalar writes: out_verify_num_valid is clamped to the verify_capacity tensor extent so the verify kernel
    # never indexes past the buffer; enable carries the overflow bit (0 when total_verify > capacity) so the
    # verify kernel skips the whole launch and the host can warn-log this step.
    overflow = total_verify > VERIFY_CAPACITY  # scalar bool
    enable = tl.where(overflow, 0, 1)  # scalar
    clamped = tl.where(overflow, VERIFY_CAPACITY, total_verify)  # scalar
    tl.store(out_verify_num_valid_ptr, clamped.to(tl.int32))
    tl.store(out_verify_enable_ptr, tl.full((), enable, tl.int32))


@triton.jit
def _plan_write_offsets(
    rpi,
    prefix_lens,
    needs_seed,
    write_exclusive,
    total_write,
    has_prefix,
    bs_offs,
    bs_mask,
    req_to_token_ptr,
    id_table_ptr,
    out_write_offsets_ptr,
    out_write_seed_slot_indices_ptr,
    out_write_num_valid_reqs_ptr,
    bs,
    req_to_token_stride0,
    id_table_len,
    id_table_unit,
    num_label_rows,
    BS_BLOCK: tl.constexpr,
    HAS_ID_TABLE: tl.constexpr,
    WRITE_OFFSETS_LEN: tl.constexpr,
    WRITE_REQ_CAPACITY: tl.constexpr,
    TOKEN_TO_KV_SLOT_PADDING: tl.constexpr,
    UNBOUND_ROW: tl.constexpr,
):

    # Seed row per req: the label row of the last prefix token, UNBOUND_ROW when it resolves to none.
    # prefix_lens == 0 means no prefix → -1 sentinel. Padding row → no write contribution
    # → -1 sentinel either way.
    safe_prefix_pos = tl.where(prefix_lens > 0, prefix_lens - 1, 0)  # [BS_BLOCK]
    stride_i64 = req_to_token_stride0  # scalar
    seed_full = tl.load(  # [BS_BLOCK]
        req_to_token_ptr + rpi.to(tl.int64) * stride_i64 + safe_prefix_pos.to(tl.int64),
        mask=has_prefix,
        other=TOKEN_TO_KV_SLOT_PADDING,
    )

    seed_translated = _resolve_rows_tile(  # [BS_BLOCK]
        seed_full,
        has_prefix,
        id_table_ptr,
        id_table_len,
        id_table_unit,
        num_label_rows,
        HAS_ID_TABLE,
        UNBOUND_ROW,
    )

    # A read-only lane still needs its cached boundary for the result.
    minus_one = tl.full((BS_BLOCK,), -1, dtype=seed_translated.dtype)  # [BS_BLOCK]
    seed_slot = tl.where(needs_seed, seed_translated, minus_one)  # [BS_BLOCK]

    write_offsets_mask = bs_offs < WRITE_OFFSETS_LEN  # [BS_BLOCK] bool
    tl.store(
        out_write_offsets_ptr + bs_offs,
        write_exclusive.to(tl.int64),
        mask=write_offsets_mask & bs_mask,
    )

    # Store the [bs] slot of out_write_offsets (one element past the last per-req entry).
    # out_write_offsets has length WRITE_OFFSETS_LEN = write_req_capacity + 1; only store if in range.
    write_tail_in_range = bs < WRITE_OFFSETS_LEN  # scalar bool
    tl.store(
        out_write_offsets_ptr + bs,
        total_write.to(tl.int64),
        mask=write_tail_in_range,
    )

    # Scatter seed slots (capped to write_req_capacity).
    seed_mask = bs_mask & (bs_offs < WRITE_REQ_CAPACITY)  # [BS_BLOCK] bool
    tl.store(
        out_write_seed_slot_indices_ptr + bs_offs,
        seed_slot.to(tl.int64),
        mask=seed_mask,
    )

    tl.store(out_write_num_valid_reqs_ptr, tl.full((), bs, tl.int32))


@triton.jit
def _snapshot_decode_kernel(
    req,
    ids,
    positions,
    plan_req,
    prefix,
    extend,
    saved_ids,
    saved_pos,
    bs,
    capacity,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < bs
    row = tl.load(req + i, mask=live, other=0)
    pos = tl.load(positions + i, mask=live, other=0)
    token = tl.load(ids + i, mask=live, other=0)
    tl.store(plan_req + i, row, mask=i < capacity)
    tl.store(prefix + i, pos, mask=i < capacity)
    tl.store(extend + i, live.to(tl.int64), mask=i < capacity)
    tl.store(saved_ids + i, token, mask=live)
    tl.store(saved_pos + i, pos, mask=live)


def snapshot_decode(
    req, ids, positions, plan_req, prefix, extend, saved_ids, saved_pos
):
    """Copy a dense decode batch once. Position doubles as the prefix length."""
    capacity = plan_req.numel()
    _snapshot_decode_kernel[(triton.cdiv(capacity, 256),)](
        req,
        ids,
        positions,
        plan_req,
        prefix,
        extend,
        saved_ids,
        saved_pos,
        req.numel(),
        capacity,
        BLOCK=256,
    )
