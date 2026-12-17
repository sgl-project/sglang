"""Triton kernel resolving per-slot draft sampling parameters from SamplingParamsTable."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.dispatch import inputs_on_triton_device


@triton.jit
def _resolve_draft_params_by_slot_kernel(
    table_vals_ptr,
    slots_ptr,
    force_greedy_ptr,
    temperatures_out_ptr,
    greedy_mask_out_ptr,
    step_temperatures_out_ptr,
    table_stride,
    num_slots,
    n,
    TEMP_ROW: tl.constexpr,
    TOPK_ROW: tl.constexpr,
    WRITE_STEP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    slot = tl.load(slots_ptr + offs, mask=mask, other=0).to(tl.int64)
    slot = tl.where(slot < 0, slot + num_slots, slot)
    valid_slot = mask & (slot >= 0) & (slot < num_slots)
    fg = tl.load(force_greedy_ptr) != 0
    row_stride = tl.cast(table_stride, tl.int64)
    temp_i32 = tl.load(
        table_vals_ptr + TEMP_ROW * row_stride + slot, mask=valid_slot, other=0
    )
    temp = temp_i32.to(tl.float32, bitcast=True)
    temp = tl.where(temp < 1e-5, 1e-5, temp)
    temp = tl.where(fg, 1.0, temp)
    topk = tl.load(
        table_vals_ptr + TOPK_ROW * row_stride + slot, mask=valid_slot, other=0
    )
    gmask = (topk <= 1) | fg
    tl.store(temperatures_out_ptr + offs, temp, mask=mask)
    tl.store(greedy_mask_out_ptr + offs, gmask, mask=mask)
    if WRITE_STEP:
        step_temp = tl.where(gmask, 0.0, temp)
        tl.store(step_temperatures_out_ptr + offs, step_temp, mask=mask)


def resolve_draft_params_by_slot_triton(
    table_values: torch.Tensor,
    slots: torch.Tensor,
    *,
    force_greedy: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
    step_temperatures: Optional[torch.Tensor],
    temp_row: int,
    topk_row: int,
) -> None:
    """Resolve clamped temperatures, greedy mask, and optional step temperatures by slot."""
    dev = table_values.device
    shape = slots.shape
    assert inputs_on_triton_device(table_values) and table_values.ndim == 2
    assert table_values.dtype == torch.int32 and table_values.stride(1) == 1
    assert 0 <= temp_row < table_values.shape[0]
    assert 0 <= topk_row < table_values.shape[0]
    assert (
        slots.device == dev
        and slots.ndim == 1
        and slots.dtype in (torch.int32, torch.int64)
        and slots.is_contiguous()
    )
    assert (
        force_greedy.device == dev
        and force_greedy.dtype == torch.bool
        and force_greedy.numel() == 1
    )
    assert (
        temperatures.device == dev
        and temperatures.dtype == torch.float32
        and temperatures.shape == shape
        and temperatures.is_contiguous()
    )
    assert (
        greedy_mask.device == dev
        and greedy_mask.dtype == torch.bool
        and greedy_mask.shape == shape
        and greedy_mask.is_contiguous()
    )
    if step_temperatures is not None:
        assert (
            step_temperatures.device == dev
            and step_temperatures.dtype == torch.float32
            and step_temperatures.shape == shape
            and step_temperatures.is_contiguous()
        )
    n = slots.numel()
    if n == 0:
        return
    block = 256
    _resolve_draft_params_by_slot_kernel[(triton.cdiv(n, block),)](
        table_values,
        slots,
        force_greedy,
        temperatures,
        greedy_mask,
        step_temperatures if step_temperatures is not None else temperatures,
        table_values.stride(0),
        table_values.shape[1],
        n,
        TEMP_ROW=temp_row,
        TOPK_ROW=topk_row,
        WRITE_STEP=step_temperatures is not None,
        BLOCK=block,
        num_warps=4,
    )
