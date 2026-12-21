from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kv_canary.consts import (
    REQ_POOL_IDX_PADDING,
)
from sglang.kernels.ops.kv_canary.plan.utils import (
    _compute_window_start,
    _require_dtype,
    _require_len,
    _require_min_len,
    _require_same_device,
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
    table_shape: tuple[int, int],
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
    address_lanes: Optional[torch.Tensor] = None,
) -> None:
    bs = int(req_pool_indices.shape[0])
    write_offsets_len = int(out_write_offsets.shape[0])
    write_req_capacity = int(out_write_seed_slot_indices.shape[0])

    _validate_offsets_kernel_inputs(
        req_pool_indices=req_pool_indices,
        prefix_lens=prefix_lens,
        extend_seq_lens=extend_seq_lens,
        out_verify_offsets_scratch=out_verify_offsets_scratch,
        out_write_offsets=out_write_offsets,
        out_write_seed_slot_indices=out_write_seed_slot_indices,
        out_verify_num_valid=out_verify_num_valid,
        out_verify_enable=out_verify_enable,
        out_write_num_valid_reqs=out_write_num_valid_reqs,
        bs=bs,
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
    if address_lanes is not None and (
        address_lanes.shape != (bs, 8)
        or address_lanes.dtype != torch.int64
        or address_lanes.device != req_pool_indices.device
        or not address_lanes.is_contiguous()
    ):
        raise ValueError("Invalid prepared read descriptors")
    _plan_offsets_kernel[(1,)](
        req_pool_indices,
        prefix_lens,
        extend_seq_lens,
        out_verify_offsets_scratch,
        out_write_offsets,
        out_write_seed_slot_indices,
        out_verify_num_valid,
        out_verify_enable,
        out_write_num_valid_reqs,
        observations,
        address_lanes,
        int(table_shape[0]),
        int(table_shape[1]),
        num_tokens,
        bs,
        BS_BLOCK=triton.next_power_of_2(max(1, bs)),
        SWA_WINDOW=int(swa_window_size),
        VERIFY_CAPACITY=verify_capacity,
        REQ_POOL_IDX_PADDING=REQ_POOL_IDX_PADDING,
    )


def _validate_offsets_kernel_inputs(
    *,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    out_verify_offsets_scratch: torch.Tensor,
    out_write_offsets: torch.Tensor,
    out_write_seed_slot_indices: torch.Tensor,
    out_verify_num_valid: torch.Tensor,
    out_verify_enable: torch.Tensor,
    out_write_num_valid_reqs: torch.Tensor,
    bs: int,
    write_offsets_len: int,
    write_req_capacity: int,
    verify_capacity: int,
) -> None:
    _assert_contiguous(req_pool_indices, "req_pool_indices")
    _assert_contiguous(prefix_lens, "prefix_lens")
    _assert_contiguous(extend_seq_lens, "extend_seq_lens")
    _assert_contiguous(out_verify_offsets_scratch, "out_verify_offsets_scratch")
    _assert_contiguous(out_write_offsets, "out_write_offsets")
    _assert_contiguous(out_write_seed_slot_indices, "out_write_seed_slot_indices")
    _assert_contiguous(out_verify_num_valid, "out_verify_num_valid")
    _assert_contiguous(out_verify_enable, "out_verify_enable")
    _assert_contiguous(out_write_num_valid_reqs, "out_write_num_valid_reqs")

    _require_dtype(req_pool_indices, "req_pool_indices", torch.int64)
    _require_dtype(prefix_lens, "prefix_lens", torch.int64)
    _require_dtype(extend_seq_lens, "extend_seq_lens", torch.int64)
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
    _require_len(req_pool_indices, "req_pool_indices", bs)
    _require_len(prefix_lens, "prefix_lens", bs)
    _require_len(extend_seq_lens, "extend_seq_lens", bs)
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

    if write_offsets_len != write_req_capacity + 1:
        raise ValueError(
            f"kv-canary: write_offsets_len must equal write_req_capacity + 1, got "
            f"{write_offsets_len} and {write_req_capacity}"
        )
    if bs > write_req_capacity:
        raise ValueError(
            f"kv-canary: bs={bs} exceeds write_req_capacity={write_req_capacity}"
        )
    _require_same_device(
        out_verify_offsets_scratch,
        "out_verify_offsets_scratch",
        (
            (req_pool_indices, "req_pool_indices"),
            (prefix_lens, "prefix_lens"),
            (extend_seq_lens, "extend_seq_lens"),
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
    # Output pointers.
    out_verify_offsets_ptr,
    out_write_offsets_ptr,
    out_write_seed_slot_indices_ptr,
    out_verify_num_valid_ptr,
    out_verify_enable_ptr,
    out_write_num_valid_reqs_ptr,
    observations,
    address_lanes,
    num_reqs,
    row_width,
    num_tokens,
    # Runtime sizes.
    bs,
    # Compile-time constants.
    BS_BLOCK: tl.constexpr,
    SWA_WINDOW: tl.constexpr,
    VERIFY_CAPACITY: tl.constexpr,
    REQ_POOL_IDX_PADDING: tl.constexpr,
):
    bs_offs = tl.arange(0, BS_BLOCK)  # [BS_BLOCK]
    bs_mask = bs_offs < bs  # [BS_BLOCK] bool

    # All scan inputs use int64.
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
    if address_lanes is not None:
        failure = tl.load(address_lanes + 8 * bs_offs + 3, bs_mask, -1)
        # PENDING or STORE means the binding and validation did not
        # complete together. Never stamp rows left by an older replay.
        malformed = malformed | (is_active & ((failure < 0) | (failure == 7)))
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
        # A rejected lane may have no verify rows. Only an incomplete
        # result can carry its first address error in place of a hash.
        detail = 0
        if address_lanes is not None:
            failed = failure != 9223372036854775807
            state = tl.where(failed, -3, state)
            detail = tl.where(is_active & failed & (failure > 0), failure & 255, 0)
        tl.store(
            observations + 2 * bs_offs, tl.where(is_active, state, -1), mask=bs_mask
        )
        tl.store(observations + 2 * bs_offs + 1, detail, mask=bs_mask)
    # The memory producer has resolved seed rows before this scan. A
    # write-only caller does not consume seeds on empty lanes.
    seeds = tl.load(out_write_seed_slot_indices_ptr + bs_offs, bs_mask, -1)
    use_seed = (
        has_prefix
        if observations is not None
        else has_prefix & (write_lens > 0) & ~invalid
    )
    tl.store(
        out_write_seed_slot_indices_ptr + bs_offs,
        tl.where(use_seed, seeds, -1),
        bs_mask,
    )
    tl.store(out_write_offsets_ptr + bs_offs, write_exclusive.to(tl.int64), bs_mask)
    tl.store(out_write_offsets_ptr + bs, total_write.to(tl.int64))
    tl.store(out_write_num_valid_reqs_ptr, tl.full((), bs, tl.int32))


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
