# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl


def _pdl_kwargs() -> dict:
    """SGLANG_OPT_ERGO_TRITON_PDL: launch with PDL (USE_PDL, PDL_EARLY_TRIGGER,
    launch_pdl); empty when off."""
    from sglang.kernels.ops.layernorm import fused_rmsnorm

    return fused_rmsnorm._pdl_kwargs()


# x * rsqrt(mean(x^2) + eps) * weight matches F.rms_norm rounding order.
@triton.jit
def _ergo_norm_residual_norm_kernel(
    ro,
    no,
    bp,
    rp,
    bw,
    bc,
    rc,
    nw,
    eps: tl.constexpr,
    H: tl.constexpr,
    B: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    PDL_EARLY_TRIGGER: tl.constexpr = False,
):
    if USE_PDL:
        # launch_pdl (SGLANG_OPT_ERGO_TRITON_PDL): every read after the wait
        tl.extra.cuda.gdc_wait()
        if PDL_EARLY_TRIGGER:
            tl.extra.cuda.gdc_launch_dependents()
    row, o = tl.program_id(0).to(tl.int64) * H, tl.arange(0, B)
    m = o < H
    br = tl.load(bp + row + o, mask=m, other=0.0).to(tl.float32)
    bwv = tl.load(bw + o, mask=m, other=0.0)
    bn = br * tl.rsqrt(tl.sum(br * br, axis=0) / H + eps) * bwv
    bcv = tl.load(bc + o, mask=m, other=0.0)
    rcv = tl.load(rc + o, mask=m, other=0.0)
    res = bcv * bn + rcv * tl.load(rp + row + o, mask=m, other=0.0)
    tl.store(ro + row + o, res, mask=m)
    nwv = tl.load(nw + o, mask=m, other=0.0)
    nxt = res * tl.rsqrt(tl.sum(res * res, axis=0) / H + eps) * nwv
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
    nw_ = max(min(triton.next_power_of_2(triton.cdiv(h, 256)), 32), 4)
    args = (r_out, n_in, branch.contiguous(), residual.contiguous(), *w)
    _ergo_norm_residual_norm_kernel[(nr,)](
        *args, eps, h, bh, num_warps=nw_, **_pdl_kwargs()
    )
    return r_out, n_in


# The MoE output (bf16 round of routed + fused_rmsnorm(shared, sw, eps), as
# ErgoMoEFeedForward forms it) and the kernel above in one program per row. Each
# part is op for op the kernel it replaces, with the same BLOCK_SIZE / num_warps,
# so the reduction trees and every rounding (bf16 norm output, bf16 MoE output)
# match.
@triton.jit
def _ergo_moe_out_norm_residual_norm_kernel(
    ro,
    no,
    shp,
    rtp,
    rp,
    sw,
    bw,
    bc,
    rc,
    nw,
    eps: tl.constexpr,
    H: tl.constexpr,
    B: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    PDL_EARLY_TRIGGER: tl.constexpr = False,
):
    if USE_PDL:
        # launch_pdl (SGLANG_OPT_ERGO_TRITON_PDL): every read after the wait
        tl.extra.cuda.gdc_wait()
        if PDL_EARLY_TRIGGER:
            tl.extra.cuda.gdc_launch_dependents()
    row, o = tl.program_id(0).to(tl.int64) * H, tl.arange(0, B)
    m = o < H
    sh_ = tl.load(shp + row + o, mask=m, other=0.0)
    sh = sh_.to(tl.float32)
    rms = tl.sqrt(tl.sum(sh * sh, axis=0) / H + eps)
    swv = tl.load(sw + o, mask=m, other=0.0).to(tl.float32)
    sh = (sh / rms * swv).to(sh_.dtype).to(tl.float32)
    rt = tl.load(rtp + row + o, mask=m, other=0.0).to(tl.float32)
    br = (rt + sh).to(sh_.dtype).to(tl.float32)
    bwv = tl.load(bw + o, mask=m, other=0.0)
    bn = br * tl.rsqrt(tl.sum(br * br, axis=0) / H + eps) * bwv
    bcv = tl.load(bc + o, mask=m, other=0.0)
    rcv = tl.load(rc + o, mask=m, other=0.0)
    res = bcv * bn + rcv * tl.load(rp + row + o, mask=m, other=0.0)
    tl.store(ro + row + o, res, mask=m)
    nwv = tl.load(nw + o, mask=m, other=0.0)
    nxt = res * tl.rsqrt(tl.sum(res * res, axis=0) / H + eps) * nwv
    tl.store(no + row + o, nxt, mask=m)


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
    """`ergo_norm_residual_norm(moe_out, residual, ...)` with moe_out the bf16 round
    of `routed + fused_rmsnorm(shared, shared_norm_weight, eps)`, in one launch,
    bit-identical to the three. shared and routed: [num_rows, hidden] in the
    compute dtype, at least one row; residual fp32."""
    if routed.shape != shared.shape or residual.shape != shared.shape:
        raise ValueError(
            f"shared/routed/residual shapes: {shared.shape}/{routed.shape}/"
            f"{residual.shape}"
        )
    nr, h = shared.shape
    r_out, n_in = torch.empty_like(residual), torch.empty_like(shared)
    bh = triton.next_power_of_2(h)
    nw_ = max(min(triton.next_power_of_2(triton.cdiv(h, 256)), 32), 4)
    w = (
        shared_norm_weight,
        branch_norm_weight,
        branch_coefficient,
        residual_coefficient,
        next_norm_weight,
    )
    args = (r_out, n_in, shared.contiguous(), routed.contiguous())
    args += (residual.contiguous(), *w)
    _ergo_moe_out_norm_residual_norm_kernel[(nr,)](
        *args, eps, h, bh, num_warps=nw_, **_pdl_kwargs()
    )
    return r_out, n_in
