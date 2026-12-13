"""Scatter DSV4 SWA K rows into the unified_kv pool (``unified_kv_triton``).

unified_kv[L] rows ``[0, swa_pages)`` are the SWA ring
(``state_slot * win + pos % win``).
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.layout import (
    check_two_pool_pair,
)


def _validate_2d_row_major(tensor: torch.Tensor, name: str) -> None:
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {tuple(tensor.shape)}")
    if tensor.shape[1] > 0 and tensor.stride(1) != 1:
        raise ValueError(
            f"{name} must have unit inner stride (stride(1) == 1), got strides {tensor.stride()}"
        )


def _validate_1d_indices(
    tensor: torch.Tensor, name: str, n_rows: int, device: torch.device
) -> None:
    if tensor.ndim != 1 or tensor.shape[0] != n_rows:
        raise ValueError(
            f"{name} must have shape ({n_rows},), got {tuple(tensor.shape)}"
        )
    if tensor.is_floating_point() or tensor.dtype == torch.bool:
        raise ValueError(f"{name} must be an integer tensor, got dtype {tensor.dtype}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on device {device}, got {tensor.device}")


@triton.jit(do_not_specialize=["n_rows", "n_pool_rows", "max_state_slot"])
def _swa_scatter_kernel(
    kv_ptr,  # [T, D] bf16 / uint8
    state_slot_ptr,  # [T] int
    positions_ptr,  # [T] int
    final_pos_ptr,  # [T] int
    unified_ptr,  # [pages, D] bf16 / uint8
    n_rows,
    n_pool_rows,
    ring_stride,  # SWA ring per-slot stride
    max_state_slot,
    src_stride_0,
    dst_stride_0,
    state_slot_stride,
    positions_stride,
    final_pos_stride,
    win: tl.constexpr,
    D: tl.constexpr,
    HAS_FINAL: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    pos = tl.load(positions_ptr + row * positions_stride)
    if HAS_FINAL:
        fp = tl.load(final_pos_ptr + row * final_pos_stride).to(tl.int64)
        if (pos < 0) | (pos.to(tl.int64) <= fp - win):
            return
    s = tl.load(state_slot_ptr + row * state_slot_stride).to(tl.int64)
    loc = s * ring_stride + (pos % ring_stride).to(tl.int64)
    if not (
        (pos >= 0) & (s >= 0) & (s <= max_state_slot) & (loc >= 0) & (loc < n_pool_rows)
    ):
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    src_row_ptr = kv_ptr + row * src_stride_0
    dst_row_ptr = unified_ptr + loc * dst_stride_0
    vals = tl.load(src_row_ptr + offs, mask=mask, other=0)
    tl.store(dst_row_ptr + offs, vals, mask=mask)


def store_swa_into_unified(
    *,
    kv: torch.Tensor,  # [T, head_dim] bf16, or [T, nope_row_bytes] packed fp8
    state_slot: torch.Tensor,  # [T] int
    positions: torch.Tensor,  # [T] int
    unified_kv: torch.Tensor,  # [pages, ...] same dtype and row width as kv
    win: int,  # SWA attention window length
    ring_stride: int,  # SWA ring stride
    final_pos: Optional[torch.Tensor] = None,  # [T] req's last position
    kv_rope: Optional[torch.Tensor] = None,  # [T, rope_dim] bf16, fp8 layout only
    unified_kv_rope: Optional[torch.Tensor] = None,  # [pages, rope_dim] bf16
) -> None:
    """Scatter SWA K into ring row ``state_slot * ring_stride + pos % ring_stride``.

    Under the fp8 layout the latent is split over two pools, so ``kv`` carries the
    already-packed nope row (DSV4_FP8_NOPE_ROW_BYTES wide: values + E8M0 scales +
    pad; nothing is quantized here) and ``kv_rope`` the bf16 rope half. That width
    is a byte count that happens to equal the bf16 head_dim in elements -- the two
    are not the same thing. The scatter itself takes the row width off the tensor;
    only the pair check reads the constant.

    Both scatters recompute the row index from the same ``state_slot`` /
    ``positions``, so the two pools stay in lockstep with each other and with the
    bf16 layout. What a caller can still get wrong is passing two pools that aren't
    a pair, so the pair goes through ``check_two_pool_pair`` before the first launch
    -- shared with the fused store, which has the same coupling.
    """
    if ring_stride <= 0:
        raise ValueError(f"ring_stride must be > 0, got {ring_stride}")

    _validate_2d_row_major(kv, "kv")
    _validate_2d_row_major(unified_kv, "unified_kv")
    n_rows, D = kv.shape
    if unified_kv.device != kv.device:
        raise ValueError(
            f"unified_kv must be on device {kv.device}, got {unified_kv.device}"
        )
    assert kv.dtype == unified_kv.dtype, (
        f"kv dtype {kv.dtype} does not match unified_kv dtype {unified_kv.dtype}"
    )
    if unified_kv.shape[1] != D:
        raise ValueError(
            f"row width {D} does not match pool width {unified_kv.shape[1]}"
        )

    _validate_1d_indices(state_slot, "state_slot", n_rows, kv.device)
    _validate_1d_indices(positions, "positions", n_rows, kv.device)
    has_final = final_pos is not None
    if has_final:
        _validate_1d_indices(final_pos, "final_pos", n_rows, kv.device)
    fp_arg = final_pos if has_final else positions

    two_pool = kv_rope is not None
    assert two_pool == (unified_kv_rope is not None), (
        "kv_rope and unified_kv_rope come together"
    )
    if two_pool:
        _validate_2d_row_major(kv_rope, "kv_rope")
        _validate_2d_row_major(unified_kv_rope, "unified_kv_rope")
        if kv_rope.device != kv.device:
            raise ValueError(
                f"kv_rope must be on device {kv.device}, got {kv_rope.device}"
            )
        if unified_kv_rope.device != kv.device:
            raise ValueError(
                f"unified_kv_rope must be on device {kv.device}, got {unified_kv_rope.device}"
            )
        assert kv_rope.shape[0] == n_rows, (
            f"kv_rope holds {kv_rope.shape[0]} rows, kv holds {n_rows}"
        )
        check_two_pool_pair(
            unified_kv,
            unified_kv_rope,
            rope_width=kv_rope.shape[1],
            rope_dtype=kv_rope.dtype,
        )

    if n_rows == 0 or unified_kv.shape[0] == 0:
        return

    def _scatter(src: torch.Tensor, dst: torch.Tensor) -> None:
        row_width = src.shape[1]
        if row_width == 0:
            return
        n_pool_rows = dst.shape[0]
        max_state_slot = (n_pool_rows - 1) // ring_stride
        _swa_scatter_kernel[(n_rows,)](
            src,
            state_slot,
            positions,
            fp_arg,
            dst,
            n_rows,
            n_pool_rows,
            ring_stride,
            max_state_slot,
            src.stride(0),
            dst.stride(0),
            state_slot.stride(0),
            positions.stride(0),
            fp_arg.stride(0),
            win=win,
            D=row_width,
            HAS_FINAL=has_final,
            BLOCK_D=triton.next_power_of_2(row_width),
            num_warps=8,
        )

    if kv.element_size() == 1:
        # single-byte rows (any fp8 variant) are a pure byte move, and the E8M0
        # scale bytes aren't floats -- uint8 avoids a triton convert for `other=`
        _scatter(kv.view(torch.uint8), unified_kv.view(torch.uint8))
    else:
        _scatter(kv, unified_kv)

    if two_pool:
        _scatter(kv_rope, unified_kv_rope)


@triton.jit(do_not_specialize=["n_rows", "n_pool_rows"])
def _scatter_loc_kernel(
    kv_ptr,  # [T, D] bf16 / uint8
    loc_ptr,  # [T] int (unified row index; <0 or >=n_pool_rows => skip)
    unified_ptr,  # [pages, D] bf16 / uint8
    n_rows,
    n_pool_rows,
    src_stride_0,
    dst_stride_0,
    loc_stride,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    loc = tl.load(loc_ptr + row * loc_stride).to(tl.int64)
    if loc < 0 or loc >= n_pool_rows:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    src_row_ptr = kv_ptr + row * src_stride_0
    dst_row_ptr = unified_ptr + loc * dst_stride_0
    vals = tl.load(src_row_ptr + offs, mask=mask, other=0)
    tl.store(dst_row_ptr + offs, vals, mask=mask)


def scatter_bf16_into_unified(
    *,
    kv: torch.Tensor,  # [T, head_dim] bf16 (already norm+rope'd)
    loc: torch.Tensor,  # [T] int32/int64 unified ring row; <0 => skip
    unified_kv: torch.Tensor,  # [pages, head_dim] bf16
) -> None:
    """Scatter already-norm+rope'd bf16 K into ``unified_kv[loc]`` (skip loc < 0).

    Companion to ``store_swa_into_unified`` for callers that already hold the
    precomputed ring row index (the DSpark draft: ``get_unified_swa_loc`` for the
    draft forward, or the commit-inject layout for target-hidden injection) and
    need per-row commit masking expressed as ``loc == -1``.
    """
    _validate_2d_row_major(kv, "kv")
    _validate_2d_row_major(unified_kv, "unified_kv")
    n_rows, D = kv.shape
    if unified_kv.device != kv.device:
        raise ValueError(
            f"unified_kv must be on device {kv.device}, got {unified_kv.device}"
        )
    assert kv.dtype == unified_kv.dtype, (
        f"kv dtype {kv.dtype} does not match unified_kv dtype {unified_kv.dtype}"
    )
    if unified_kv.shape[1] != D:
        raise ValueError(
            f"row width {D} does not match pool width {unified_kv.shape[1]}"
        )
    _validate_1d_indices(loc, "loc", n_rows, kv.device)

    if n_rows == 0 or D == 0 or unified_kv.shape[0] == 0:
        return

    src = kv.view(torch.uint8) if kv.element_size() == 1 else kv
    dst = unified_kv.view(torch.uint8) if unified_kv.element_size() == 1 else unified_kv
    _scatter_loc_kernel[(n_rows,)](
        src,
        loc,
        dst,
        n_rows,
        dst.shape[0],
        src.stride(0),
        dst.stride(0),
        loc.stride(0),
        D=D,
        BLOCK_D=triton.next_power_of_2(D),
        num_warps=8,
    )
