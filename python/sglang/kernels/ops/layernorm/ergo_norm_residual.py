# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_hip

# A workgroup holds at most 1024 threads: 16 warps of 64 lanes on AMD, 32 warps of 32 on NVIDIA.
_MAX_WARPS = 16 if is_hip() else 32


# x * rsqrt(mean(x^2) + eps) * weight matches F.rms_norm rounding order.
@triton.jit
def _rms_norm_fp32(x, eps: tl.constexpr, H: tl.constexpr):
    ms = tl.sum(x * x, axis=0) / H
    if ms < float("inf"):
        out = x * tl.rsqrt(ms + eps)
    else:
        scale = tl.max(tl.abs(x), axis=0)
        xs = x / scale
        scaled_eps = (eps / scale) / scale
        out = xs * tl.rsqrt(tl.sum(xs * xs, axis=0) / H + scaled_eps)
    return out


@triton.jit
def _ergo_norm_residual_norm_kernel(
    ro, no, bp, rp, bw, bc, rc, nw, eps: tl.constexpr, H: tl.constexpr, B: tl.constexpr
):
    row, o = tl.program_id(0).to(tl.int64) * H, tl.arange(0, B)
    m = o < H
    br = tl.load(bp + row + o, mask=m, other=0.0).to(tl.float32)
    bwv = tl.load(bw + o, mask=m, other=0.0)
    bn = _rms_norm_fp32(br, eps, H) * bwv
    bcv = tl.load(bc + o, mask=m, other=0.0)
    rcv = tl.load(rc + o, mask=m, other=0.0)
    res = bcv * bn + rcv * tl.load(rp + row + o, mask=m, other=0.0)
    tl.store(ro + row + o, res, mask=m)
    nwv = tl.load(nw + o, mask=m, other=0.0)
    nxt = _rms_norm_fp32(res, eps, H) * nwv
    tl.store(no + row + o, nxt, mask=m)


def ergo_norm_residual_norm(branch, residual, bw, bc, rc, nw, *, eps: float):
    if branch.shape != residual.shape or branch.dim() != 2:
        raise ValueError(f"2D shape mismatch: {branch.shape}/{residual.shape}")
    w = (bw, bc, rc, nw)
    fp32 = (residual, *w)
    if any(t.dtype != torch.float32 for t in fp32):
        raise ValueError(f"residual/norm/coeff must be fp32: {[t.dtype for t in fp32]}")
    nr, h = branch.shape
    if any(t.shape != (h,) for t in w):
        raise ValueError(f"norm weights/coefficients must be [{h}]")
    r_out, n_in = torch.empty_like(residual), torch.empty_like(branch)
    bh = triton.next_power_of_2(h)
    nw_ = max(min(triton.next_power_of_2(triton.cdiv(h, 256)), _MAX_WARPS), 4)
    args = (r_out, n_in, branch.contiguous(), residual.contiguous(), *w)
    _ergo_norm_residual_norm_kernel[(nr,)](*args, eps, h, bh, num_warps=nw_)
    return r_out, n_in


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
        num_warps=max(min(triton.next_power_of_2(triton.cdiv(hidden_dim, 256)), 32), 4),
    )
    return residual_output, next_input
