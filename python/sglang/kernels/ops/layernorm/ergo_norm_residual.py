# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl


# x * rsqrt(mean(x^2) + eps) * weight matches F.rms_norm rounding order.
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
    branch_w = tl.load(branch_norm_weight_ptr + offsets, mask=mask, other=0.0)
    normed = (
        branch * tl.rsqrt(tl.sum(branch * branch, axis=0) / hidden_dim + eps) * branch_w
    )

    residual = tl.load(residual_ptr + row_start + offsets, mask=mask, other=0.0)
    branch_c = tl.load(branch_coefficient_ptr + offsets, mask=mask, other=0.0)
    res_c = tl.load(residual_coefficient_ptr + offsets, mask=mask, other=0.0)
    residual = branch_c * normed + res_c * residual
    tl.store(residual_output_ptr + row_start + offsets, residual, mask=mask)

    next_w = tl.load(next_norm_weight_ptr + offsets, mask=mask, other=0.0)
    tl.store(
        next_input_ptr + row_start + offsets,
        residual
        * tl.rsqrt(tl.sum(residual * residual, axis=0) / hidden_dim + eps)
        * next_w,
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
    if any(t.dtype != torch.float32 for t in fp32_tensors):
        raise ValueError(
            "the residual, norm weights and coefficients must be fp32; got "
            f"{[t.dtype for t in fp32_tensors]}"
        )
    num_rows, hidden_dim = branch.shape
    if any(t.shape != (hidden_dim,) for t in fp32_tensors[1:]):
        raise ValueError(
            f"the norm weights and coefficients must be [{hidden_dim}]; got "
            f"{[tuple(t.shape) for t in fp32_tensors[1:]]}"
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
        num_warps=max(min(triton.next_power_of_2(triton.cdiv(hidden_dim, 256)), 32), 4),
    )
    return residual_output, next_input
