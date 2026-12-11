# SPDX-License-Identifier: Apache-2.0
"""Ergo's blend of a branch into the fp32 residual stream, fused with the norms
on both sides of it."""

from typing import Optional, Sequence, Union

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_hip

# A program holds one row; AMD GPUs launch at most 16 wavefronts per block.
_MAX_WARPS = 16 if is_hip() else 32
_WAVE_SIZE = 64 if is_hip() else 32


def _num_warps(hidden_dim: int) -> int:
    return max(min(triton.next_power_of_2(triton.cdiv(hidden_dim, 256)), _MAX_WARPS), 4)


def row_launch(
    hidden_dim: int, parts_dtype: torch.dtype, out_dtype: torch.dtype
) -> dict:
    """The constexprs and warps of a program running `_norm_residual_norm_row` or
    `_moe_out_norm_residual_norm_row` on one row whose parts (the MoE's shared and
    routed rows) are `parts_dtype` and whose next input is `out_dtype`."""
    block_size, num_warps = triton.next_power_of_2(hidden_dim), _num_warps(hidden_dim)
    threads = num_warps * _WAVE_SIZE
    parts_size = torch.finfo(parts_dtype).bits // 8
    parts_vec = 16 // parts_size
    kernel_vec = 16 // min(parts_size, torch.finfo(out_dtype).bits // 8)
    if parts_vec != kernel_vec and block_size % (threads * kernel_vec):
        raise ValueError(
            f"hidden size {hidden_dim} does not fill whole 16-byte loads of every thread"
        )
    return dict(
        BLOCK_SIZE=block_size,
        THREADS=threads,
        PARTS_VEC=parts_vec,
        KERNEL_VEC=kernel_vec,
        num_warps=num_warps,
    )


# x * rsqrt(mean(x^2) + eps) * weight, the order F.rms_norm rounds in.
@triton.jit
def _norm_residual_norm_row(
    row_start,
    residual_output_ptr,
    next_input_ptr,
    branch,
    residual_ptr,
    branch_norm_weight_ptr,
    branch_coefficient_ptr,
    residual_coefficient_ptr,
    next_norm_weight_ptr,
    eps: tl.constexpr,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """One row of `ergo_norm_residual_norm`: `branch` holds the row's
    BLOCK_SIZE branch values in fp32 (zero past hidden_dim), as a load of the
    branch's dtype lays them out; the residual and both outputs are read and
    written at element `row_start`."""
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim

    branch_norm_weight = tl.load(branch_norm_weight_ptr + offsets, mask=mask, other=0.0)
    normed_branch = (
        branch
        * tl.rsqrt(tl.sum(branch * branch, axis=0) / hidden_dim + eps)
        * branch_norm_weight
    )

    residual = tl.load(residual_ptr + row_start + offsets, mask=mask, other=0.0)
    branch_coefficient = tl.load(branch_coefficient_ptr + offsets, mask=mask, other=0.0)
    residual_coefficient = tl.load(
        residual_coefficient_ptr + offsets, mask=mask, other=0.0
    )
    residual = branch_coefficient * normed_branch + residual_coefficient * residual
    tl.store(residual_output_ptr + row_start + offsets, residual, mask=mask)

    next_norm_weight = tl.load(next_norm_weight_ptr + offsets, mask=mask, other=0.0)
    tl.store(
        next_input_ptr + row_start + offsets,
        # Rounded to the next sublayer's dtype by the store.
        residual
        * tl.rsqrt(tl.sum(residual * residual, axis=0) / hidden_dim + eps)
        * next_norm_weight,
        mask=mask,
    )


@triton.jit
def _ergo_norm_residual_norm_kernel(
    residual_output_ptr,
    next_input_ptr,
    branch_ptr,
    residual_ptr,
    branch_norm_weight_ptr,
    branch_coefficient_ptr,
    residual_coefficient_ptr,
    next_norm_weight_ptr,
    branch1_ptr,
    branch2_ptr,
    branch3_ptr,
    eps: tl.constexpr,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_PARTS: tl.constexpr,
):
    """With NUM_PARTS == 4 the branch is the sum of four parts added in order in
    fp32 and rounded once to the parts' dtype, as the sequence exchange's
    rank-order sum."""
    row_start = tl.program_id(axis=0).to(tl.int64) * hidden_dim
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim
    branch_ = tl.load(branch_ptr + row_start + offsets, mask=mask, other=0.0)
    branch = branch_.to(tl.float32)
    if NUM_PARTS == 4:
        branch += tl.load(branch1_ptr + row_start + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        branch += tl.load(branch2_ptr + row_start + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        branch += tl.load(branch3_ptr + row_start + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        branch = branch.to(branch_.dtype).to(tl.float32)
    _norm_residual_norm_row(
        row_start,
        residual_output_ptr,
        next_input_ptr,
        branch,
        residual_ptr,
        branch_norm_weight_ptr,
        branch_coefficient_ptr,
        residual_coefficient_ptr,
        next_norm_weight_ptr,
        eps,
        hidden_dim,
        BLOCK_SIZE,
    )


def ergo_norm_residual_norm(
    branch: Union[torch.Tensor, Sequence[torch.Tensor]],
    residual: torch.Tensor,
    *,
    branch_norm_weight: torch.Tensor,
    branch_coefficient: torch.Tensor,
    residual_coefficient: torch.Tensor,
    next_norm_weight: torch.Tensor,
    eps: float,
    next_input: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RMS-normalize `branch` in fp32, blend it into the fp32 `residual`, and
    RMS-normalize the result for the next sublayer.

    Returns the new residual (fp32) and the next sublayer's input (the branch's
    dtype, written into `next_input` when given), both [num_rows, hidden].
    `branch` must have at least one row. It may be given as four parts, summed in
    order in fp32 and rounded once to their dtype first (the sequence exchange's
    reduce-scatter blocks).
    """
    parts = [branch] if isinstance(branch, torch.Tensor) else list(branch)
    if len(parts) not in (1, 4) or any(p.shape != parts[0].shape for p in parts):
        raise ValueError(f"need a branch or four equal-shaped parts, got {len(parts)}")
    branch = parts[0]
    if branch.shape != residual.shape or branch.dim() != 2:
        raise ValueError(
            f"branch and residual must be equal-shaped [num_rows, hidden]; "
            f"got {tuple(branch.shape)} and {tuple(residual.shape)}"
        )
    fp32_tensors = (
        residual,
        branch_norm_weight,
        branch_coefficient,
        residual_coefficient,
        next_norm_weight,
    )
    if any(tensor.dtype != torch.float32 for tensor in fp32_tensors):
        raise ValueError(
            "the residual, norm weights and coefficients must be fp32; got "
            f"{[tensor.dtype for tensor in fp32_tensors]}"
        )
    num_rows, hidden_dim = branch.shape
    if any(tensor.shape != (hidden_dim,) for tensor in fp32_tensors[1:]):
        raise ValueError(
            f"the norm weights and coefficients must be [{hidden_dim}]; got "
            f"{[tuple(tensor.shape) for tensor in fp32_tensors[1:]]}"
        )
    residual_output = torch.empty_like(residual)
    if next_input is None:
        next_input = torch.empty_like(branch)
    elif not (
        next_input.shape == branch.shape
        and next_input.dtype == branch.dtype
        and next_input.is_contiguous()
    ):
        raise ValueError(
            f"next_input must be a contiguous {branch.dtype} {tuple(branch.shape)}"
        )
    _ergo_norm_residual_norm_kernel[(num_rows,)](
        residual_output,
        next_input,
        branch.contiguous(),
        residual.contiguous(),
        branch_norm_weight,
        branch_coefficient,
        residual_coefficient,
        next_norm_weight,
        *(part.contiguous() for part in (parts[1:] or [branch] * 3)),
        eps=eps,
        hidden_dim=hidden_dim,
        BLOCK_SIZE=triton.next_power_of_2(hidden_dim),
        NUM_PARTS=len(parts),
        num_warps=_num_warps(hidden_dim),
    )
    return residual_output, next_input


# The MoE output norm (`fused_rmsnorm(shared, w, eps, residual=routed)`), its cast
# to the compute dtype, and `_ergo_norm_residual_norm_kernel` in one program per row;
# each part is op for op the kernel it replaces, with the same BLOCK_SIZE /
# num_warps and each sum of squares in the replaced kernel's reduction order, so
# every reduction and intermediate rounding (the norm output in the parts' dtype,
# the MoE output in the compute dtype) match.
@triton.jit
def _moe_out_norm_residual_norm_row(
    row_start,
    residual_output_ptr,
    next_input_ptr,
    shared_ptr,
    routed_ptr,
    residual_ptr,
    shared_norm_weight_ptr,
    branch_norm_weight_ptr,
    branch_coefficient_ptr,
    residual_coefficient_ptr,
    next_norm_weight_ptr,
    eps: tl.constexpr,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    THREADS: tl.constexpr,
    PARTS_VEC: tl.constexpr,
    KERNEL_VEC: tl.constexpr,
):
    """One row of `ergo_moe_out_norm_residual_norm`: the row at element
    `row_start` of shared, routed, the residual and both outputs."""
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim

    # A reduction adds each thread's values in register order, then across threads.
    # fused_rmsnorm_kernel holds PARTS_VEC consecutive values a thread per 16-byte
    # load; this kernel holds KERNEL_VEC (its narrowest dtype's). When they differ
    # (fp32 parts, bf16 output), the sum of squares reads the shared part permuted
    # so that each thread's registers hold the values, in the order, that
    # fused_rmsnorm_kernel's thread of the same index holds.
    if PARTS_VEC != KERNEL_VEC:
        thread = (offsets % (THREADS * KERNEL_VEC)) // KERNEL_VEC
        register = (
            offsets // (THREADS * KERNEL_VEC)
        ) * KERNEL_VEC + offsets % KERNEL_VEC
        square_offsets = (
            (register // PARTS_VEC) * (THREADS * PARTS_VEC)
            + thread * PARTS_VEC
            + register % PARTS_VEC
        )
        square_part = tl.load(
            shared_ptr + row_start + square_offsets,
            mask=square_offsets < hidden_dim,
            other=0.0,
        ).to(tl.float32)
    else:
        square_part = tl.load(
            shared_ptr + row_start + offsets, mask=mask, other=0.0
        ).to(tl.float32)
    rms = tl.sqrt(tl.sum(square_part * square_part, axis=0) / hidden_dim + eps)
    shared_ = tl.load(shared_ptr + row_start + offsets, mask=mask, other=0.0)
    shared = shared_.to(tl.float32)
    shared_norm_weight = tl.load(
        shared_norm_weight_ptr + offsets, mask=mask, other=0.0
    ).to(tl.float32)
    shared = (shared / rms * shared_norm_weight).to(shared_.dtype).to(tl.float32)
    # fp32 parts have no rounding between the weight multiply and the `+ routed`
    # below, so the compiler would contract them into one FMA; fused_rmsnorm adds
    # the residual in a separate launch for fp32 input. The select (not foldable
    # without no-NaN math) keeps the product rounded on its own.
    shared = tl.where(shared == shared, shared, 0.0)
    routed = tl.load(routed_ptr + row_start + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    branch = (routed + shared).to(next_input_ptr.dtype.element_ty).to(tl.float32)

    branch_norm_weight = tl.load(branch_norm_weight_ptr + offsets, mask=mask, other=0.0)
    normed_branch = (
        branch
        * tl.rsqrt(tl.sum(branch * branch, axis=0) / hidden_dim + eps)
        * branch_norm_weight
    )
    residual = tl.load(residual_ptr + row_start + offsets, mask=mask, other=0.0)
    branch_coefficient = tl.load(branch_coefficient_ptr + offsets, mask=mask, other=0.0)
    residual_coefficient = tl.load(
        residual_coefficient_ptr + offsets, mask=mask, other=0.0
    )
    residual = branch_coefficient * normed_branch + residual_coefficient * residual
    tl.store(residual_output_ptr + row_start + offsets, residual, mask=mask)

    next_norm_weight = tl.load(next_norm_weight_ptr + offsets, mask=mask, other=0.0)
    tl.store(
        next_input_ptr + row_start + offsets,
        residual
        * tl.rsqrt(tl.sum(residual * residual, axis=0) / hidden_dim + eps)
        * next_norm_weight,
        mask=mask,
    )


@triton.jit
def _ergo_moe_out_norm_residual_norm_kernel(
    residual_output_ptr,
    next_input_ptr,
    shared_ptr,
    routed_ptr,
    residual_ptr,
    shared_norm_weight_ptr,
    branch_norm_weight_ptr,
    branch_coefficient_ptr,
    residual_coefficient_ptr,
    next_norm_weight_ptr,
    eps: tl.constexpr,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    THREADS: tl.constexpr,
    PARTS_VEC: tl.constexpr,
    KERNEL_VEC: tl.constexpr,
):
    _moe_out_norm_residual_norm_row(
        tl.program_id(axis=0).to(tl.int64) * hidden_dim,
        residual_output_ptr,
        next_input_ptr,
        shared_ptr,
        routed_ptr,
        residual_ptr,
        shared_norm_weight_ptr,
        branch_norm_weight_ptr,
        branch_coefficient_ptr,
        residual_coefficient_ptr,
        next_norm_weight_ptr,
        eps,
        hidden_dim,
        BLOCK_SIZE,
        THREADS,
        PARTS_VEC,
        KERNEL_VEC,
    )


def ergo_moe_out_norm_residual_norm(
    shared: torch.Tensor,
    routed: torch.Tensor,
    residual: torch.Tensor,
    *,
    shared_norm_weight: torch.Tensor,
    branch_norm_weight: torch.Tensor,
    branch_coefficient: torch.Tensor,
    residual_coefficient: torch.Tensor,
    next_norm_weight: torch.Tensor,
    eps: float,
    compute_dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`ergo_norm_residual_norm(fused_rmsnorm(shared, shared_norm_weight, eps,
    residual=routed).to(compute_dtype), residual, ...)` in one launch, bit-identical
    to them. shared and routed: [num_rows, hidden], at least one row, both in the
    compute dtype or both in fp32 (summed partials); the next layer's input comes
    out in compute_dtype (default: shared's dtype)."""
    num_rows, hidden_dim = shared.shape
    if routed.shape != shared.shape or residual.shape != shared.shape:
        raise ValueError(
            f"shared, routed and residual must be equal-shaped; got {tuple(shared.shape)}, "
            f"{tuple(routed.shape)} and {tuple(residual.shape)}"
        )
    residual_output = torch.empty_like(residual)
    if routed.dtype != shared.dtype:
        raise ValueError(
            f"shared and routed must share a dtype; got {shared.dtype} and {routed.dtype}"
        )
    next_input = torch.empty_like(shared, dtype=compute_dtype or shared.dtype)
    _ergo_moe_out_norm_residual_norm_kernel[(num_rows,)](
        residual_output,
        next_input,
        shared.contiguous(),
        routed.contiguous(),
        residual.contiguous(),
        shared_norm_weight,
        branch_norm_weight,
        branch_coefficient,
        residual_coefficient,
        next_norm_weight,
        eps=eps,
        hidden_dim=hidden_dim,
        **row_launch(hidden_dim, shared.dtype, next_input.dtype),
    )
    return residual_output, next_input
