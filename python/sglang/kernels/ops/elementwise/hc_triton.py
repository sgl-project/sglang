"""Triton HC kernels that GatedResidual selects on HIP.

``hc_combine_norm``: the combine fused with the next sublayer's per-branch
norm. The CUDA decode specialization (``hc_combine_decode``) needs Blackwell
and 2560-wide branches; this kernel covers any power-of-two branch width. One
program per (row, branch): the branch's gate is its own dot product over the
whole normed row, so programs never exchange partial sums.

``hc_mix_prefill``: the low-rank mix at prefill sizes, a BLAS down projection
and one kernel for the up projection with the gate and the branch mean in its
epilogue, so the [rows, HC * HS] gate never reaches memory.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.srt.utils.device import use_gfx115_kernels


@triton.jit
def _hc_combine_norm_kernel(
    block,
    residual,
    normed,
    inject_weight,
    norm_weight,
    combined,
    normalized,
    s_block,
    s_residual,
    s_normed,
    s_combined,
    s_normalized,
    eps,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    branch = tl.program_id(1)
    offs = tl.arange(0, HS)
    logit = 0.0
    for b in tl.static_range(HC):
        x = tl.load(normed + row * s_normed + b * HS + offs).to(tl.float32)
        w = tl.load(inject_weight + branch * (HC * HS) + b * HS + offs).to(tl.float32)
        logit += tl.sum(x * w, axis=0)
    gate = 2.0 * tl.sigmoid(logit * inv_hc)
    y = tl.load(block + row * s_block + offs).to(tl.float32)
    r = tl.load(residual + row * s_residual + branch * HS + offs).to(tl.float32)
    # The combine's BF16 result is what the next sublayer reads; normalize that.
    mixed = (r + gate * y).to(combined.dtype.element_ty)
    tl.store(combined + row * s_combined + branch * HS + offs, mixed)
    mixed = mixed.to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(mixed * mixed, axis=0) / HS + eps)
    nw = tl.load(norm_weight + branch * HS + offs).to(tl.float32)
    tl.store(
        normalized + row * s_normalized + branch * HS + offs,
        (mixed * inv_rms * (1.0 + nw)).to(normalized.dtype.element_ty),
    )


def hc_combine_norm_supported(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    hidden_size: int,
) -> bool:
    return (
        hidden_size >= 64
        and hidden_size & (hidden_size - 1) == 0
        and block_output.dtype == residual.dtype == normed_residual.dtype
        and block_output.dtype in (torch.bfloat16, torch.float16)
        and block_output.ndim == 2
        and residual.ndim == 2
        and normed_residual.ndim == 2
        and block_output.stride(-1) == 1
        and residual.stride(-1) == 1
        and normed_residual.stride(-1) == 1
    )


def hc_combine_norm(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``combined = residual + 2 sigmoid(normed_residual @ inject_weight.T / hc)
    * block_output`` per branch, and that result's per-branch Gemma RMSNorm.

    Matches ``GatedResidual.combine`` followed by
    ``GroupedGemmaRMSNorm(group_size=hidden_size)``, both accumulated in fp32."""
    rows = residual.shape[0]
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    if rows == 0:
        return combined, normalized
    _hc_combine_norm_kernel[(rows, hc_count)](
        block_output,
        residual,
        normed_residual,
        inject_weight,
        norm_weight,
        combined,
        normalized,
        block_output.stride(0),
        residual.stride(0),
        normed_residual.stride(0),
        combined.stride(0),
        normalized.stride(0),
        eps,
        1.0 / hc_count,
        HC=hc_count,
        HS=hidden_size,
        num_warps=8 if hidden_size >= 2048 else 4,
    )
    return combined, normalized


@triton.jit
def _hc_mix_up_kernel(
    lowrank_act,
    w_up,
    x,
    out,
    n_rows,
    s_act,
    s_up,
    s_x,
    s_out,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
    LOWRANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """out[m, j] = mean_c sigmoid(lowrank_act[m] . w_up[c * HS + j]) * x[m, c * HS + j]"""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_J + tl.arange(0, BLOCK_J)
    row_mask = (rows < n_rows)[:, None]
    rows = rows.to(tl.int64)
    acc = tl.zeros([BLOCK_M, BLOCK_J], tl.float32)
    for c in tl.static_range(HC):
        logits = tl.zeros([BLOCK_M, BLOCK_J], tl.float32)
        for r0 in tl.static_range(0, LOWRANK, BLOCK_R):
            rr = r0 + tl.arange(0, BLOCK_R)
            a = tl.load(
                lowrank_act + rows[:, None] * s_act + rr[None, :],
                mask=row_mask,
                other=0.0,
            )
            b = tl.load(w_up + (c * HS + cols)[None, :] * s_up + rr[:, None])
            logits = tl.dot(a, b, logits)
        xx = tl.load(
            x + rows[:, None] * s_x + c * HS + cols[None, :], mask=row_mask, other=0.0
        )
        acc += tl.sigmoid(logits) * xx.to(tl.float32)
    tl.store(
        out + rows[:, None] * s_out + cols[None, :],
        (acc * inv_hc).to(out.dtype.element_ty),
        mask=row_mask,
    )


def hc_mix_prefill_supported(
    x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, hc: int, hs: int
) -> bool:
    lowrank = w_down.shape[0]
    return (
        x.ndim == 2
        and x.stride(-1) == 1
        and x.dtype in (torch.bfloat16, torch.float16)
        and w_down.dtype == w_up.dtype == x.dtype
        and w_up.shape == (hc * hs, lowrank)
        and w_up.stride(-1) == 1
        and hs % 64 == 0
        and lowrank % 128 == 0
    )


def _hc_prefill_up_tile(rows: int, hc: int, hs: int, lowrank: int, gfx115: bool):
    """Return BLOCK_M/BLOCK_J/BLOCK_R/num_warps/num_stages for the up GEMM."""
    if gfx115 and rows >= 1024 and hc == 4 and hs == 2048 and lowrank == 256:
        # Tuned on gfx1151; gfx1150 uses the same RDNA3.5 path but has not been
        # benchmarked separately. SGLANG_DISABLE_GFX115_KERNELS=1 restores the
        # generic tile selection through the caller's gfx115 argument.
        return 16, 128, 64, 8, 1
    return 64, 64, 128, 4, 1


def hc_mix_prefill(
    x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, hc: int, hs: int
) -> torch.Tensor:
    """``GatedResidual._mix_compute`` for prefill-sized row counts."""
    lowrank_act = F.silu(F.linear(x, w_down).mul_(1.0 / hc))
    rows = x.shape[0]
    out = torch.empty((rows, hs), dtype=x.dtype, device=x.device)
    block_m, block_j, block_r, num_warps, num_stages = _hc_prefill_up_tile(
        rows, hc, hs, w_down.shape[0], use_gfx115_kernels()
    )
    _hc_mix_up_kernel[(triton.cdiv(rows, block_m), hs // block_j)](
        lowrank_act,
        w_up,
        x,
        out,
        rows,
        lowrank_act.stride(0),
        w_up.stride(0),
        x.stride(0),
        out.stride(0),
        1.0 / hc,
        HC=hc,
        HS=hs,
        LOWRANK=w_down.shape[0],
        BLOCK_M=block_m,
        BLOCK_J=block_j,
        BLOCK_R=block_r,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
