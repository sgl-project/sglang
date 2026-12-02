# SPDX-License-Identifier: Apache-2.0
"""Ergo's blend of a branch into the fp32 residual stream, fused with the norms
on both sides of it."""

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_hip

# A program holds one row; AMD GPUs launch at most 16 wavefronts per block.
_MAX_WARPS = 16 if is_hip() else 32


def _num_warps(hidden_dim: int) -> int:
    return max(min(triton.next_power_of_2(triton.cdiv(hidden_dim, 256)), _MAX_WARPS), 4)


# x * rsqrt(mean(x^2) + eps) * weight, the order F.rms_norm rounds in.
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
    eps: tl.constexpr,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_start = tl.program_id(axis=0).to(tl.int64) * hidden_dim
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim

    branch = tl.load(branch_ptr + row_start + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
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


def ergo_norm_residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    *,
    branch_norm_weight: torch.Tensor,
    branch_coefficient: torch.Tensor,
    residual_coefficient: torch.Tensor,
    next_norm_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RMS-normalize `branch` in fp32, blend it into the fp32 `residual`, and
    RMS-normalize the result for the next sublayer.

    Returns the new residual (fp32) and the next sublayer's input (the branch's
    dtype), both [num_rows, hidden]. `branch` must have at least one row.
    """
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
    next_input = torch.empty_like(branch)
    _ergo_norm_residual_norm_kernel[(num_rows,)](
        residual_output,
        next_input,
        branch.contiguous(),
        residual.contiguous(),
        branch_norm_weight,
        branch_coefficient,
        residual_coefficient,
        next_norm_weight,
        eps=eps,
        hidden_dim=hidden_dim,
        BLOCK_SIZE=triton.next_power_of_2(hidden_dim),
        num_warps=_num_warps(hidden_dim),
    )
    return residual_output, next_input


# The MoE output norm (`fused_rmsnorm(shared, w, eps, residual=routed)`) and
# `_ergo_norm_residual_norm_kernel` in one program per row; each part is op for op
# the kernel it replaces, with the same BLOCK_SIZE / num_warps, so the reduction
# trees and every intermediate rounding (bf16 norm output, bf16 MoE output) match.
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
):
    row_start = tl.program_id(axis=0).to(tl.int64) * hidden_dim
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim

    shared_ = tl.load(shared_ptr + row_start + offsets, mask=mask, other=0.0)
    shared = shared_.to(tl.float32)
    rms = tl.sqrt(tl.sum(shared * shared, axis=0) / hidden_dim + eps)
    shared_norm_weight = tl.load(
        shared_norm_weight_ptr + offsets, mask=mask, other=0.0
    ).to(tl.float32)
    shared = (shared / rms * shared_norm_weight).to(shared_.dtype).to(tl.float32)
    routed = tl.load(routed_ptr + row_start + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    branch = (routed + shared).to(shared_.dtype).to(tl.float32)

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
) -> tuple[torch.Tensor, torch.Tensor]:
    """`ergo_norm_residual_norm(fused_rmsnorm(shared, shared_norm_weight, eps,
    residual=routed), residual, ...)` in one launch, bit-identical to the two.
    shared and routed: [num_rows, hidden] in the compute dtype, at least one row."""
    num_rows, hidden_dim = shared.shape
    if routed.shape != shared.shape or residual.shape != shared.shape:
        raise ValueError(
            f"shared, routed and residual must be equal-shaped; got {tuple(shared.shape)}, "
            f"{tuple(routed.shape)} and {tuple(residual.shape)}"
        )
    residual_output = torch.empty_like(residual)
    next_input = torch.empty_like(shared)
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
        BLOCK_SIZE=triton.next_power_of_2(hidden_dim),
        num_warps=_num_warps(hidden_dim),
    )
    return residual_output, next_input
