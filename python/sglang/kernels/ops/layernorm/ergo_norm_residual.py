# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl


# x * rsqrt(mean(x^2) + eps) * weight matches F.rms_norm rounding order.
@triton.jit
def _ergo_norm_residual_norm_kernel(
    r_out,
    n_out,
    br_p,
    r_p,
    bn_w,
    bc_p,
    rc_p,
    nn_w,
    eps: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, o = tl.program_id(0).to(tl.int64) * H, tl.arange(0, BLOCK)
    m = o < H
    br = tl.load(br_p + row + o, mask=m, other=0.0).to(tl.float32)
    bn = (
        br
        * tl.rsqrt(tl.sum(br * br, axis=0) / H + eps)
        * tl.load(bn_w + o, mask=m, other=0.0)
    )
    bc, rc = tl.load(bc_p + o, mask=m, other=0.0), tl.load(rc_p + o, mask=m, other=0.0)
    res = bc * bn + rc * tl.load(r_p + row + o, mask=m, other=0.0)
    tl.store(r_out + row + o, res, mask=m)
    nxt = (
        res
        * tl.rsqrt(tl.sum(res * res, axis=0) / H + eps)
        * tl.load(nn_w + o, mask=m, other=0.0)
    )
    tl.store(n_out + row + o, nxt, mask=m)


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
            f"branch/residual must be equal 2D: {branch.shape} vs {residual.shape}"
        )
    fp32 = (
        residual,
        branch_norm_weight,
        branch_coefficient,
        residual_coefficient,
        next_norm_weight,
    )
    if any(t.dtype != torch.float32 for t in fp32):
        raise ValueError(
            f"residual/norm weights/coefficients must be fp32; got {[t.dtype for t in fp32]}"
        )
    nr, h = branch.shape
    if any(t.shape != (h,) for t in fp32[1:]):
        raise ValueError(f"norm weights/coefficients must be [{h}]")
    r_out, n_in = torch.empty_like(residual), torch.empty_like(branch)
    nw = max(min(triton.next_power_of_2(triton.cdiv(h, 256)), 32), 4)
    _ergo_norm_residual_norm_kernel[(nr,)](
        r_out,
        n_in,
        branch.contiguous(),
        residual.contiguous(),
        *fp32[1:],
        eps,
        h,
        triton.next_power_of_2(h),
        num_warps=nw,
    )
    return r_out, n_in
