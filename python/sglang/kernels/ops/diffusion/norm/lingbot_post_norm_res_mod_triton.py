# SPDX-License-Identifier: Apache-2.0
"""Fused ``post_norm + gated_residual (+ next_norm_modulate)`` Triton kernel.

Replaces up to three full-tensor memory passes per sub-layer in
``LingBotVideoBlock``:
  1. ``u_norm = rmsnorm(update, w_post, eps)``
  2. ``x_new = residual + gate * u_norm``
  3. (optional) ``mod_out = rmsnorm(x_new, w_next, next_eps) * (1 + scale) + shift``

Keeping ``u_norm`` and ``x_new`` in FP32 registers reduces memory traffic and
lowers rounding error vs the reference FP64 oracle while handling arbitrary
batch sizes ``B >= 1`` with per-sample ``(B, 1, D)`` modulation parameters.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.ops.diffusion.common.platform import is_cuda

MAX_FUSED_HIDDEN = 8192


@triton.jit
def _lingbot_post_norm_res_mod_kernel(
    res_ptr,
    upd_ptr,
    wp_ptr,
    gate_ptr,
    wn_ptr,
    scale_ptr,
    shift_ptr,
    res_out_ptr,
    mod_out_ptr,
    S,
    stride_gate_b,
    stride_scale_b,
    stride_shift_b,
    eps,
    next_eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_NEXT: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // S
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    off = row * D + cols

    u = tl.load(upd_ptr + off, mask=mask, other=0.0).to(tl.float32)
    u_var = tl.sum(u * u, axis=0) / D
    wp = tl.load(wp_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    u_norm = u * tl.rsqrt(u_var + eps) * wp

    r = tl.load(res_ptr + off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + b * stride_gate_b + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    xn = r + g * u_norm
    tl.store(res_out_ptr + off, xn.to(res_out_ptr.dtype.element_ty), mask=mask)

    if HAS_NEXT:
        x_var = tl.sum(xn * xn, axis=0) / D
        wn = tl.load(wn_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(scale_ptr + b * stride_scale_b + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        sh = tl.load(shift_ptr + b * stride_shift_b + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        mod = xn * tl.rsqrt(x_var + next_eps) * wn * (1.0 + sc) + sh
        tl.store(mod_out_ptr + off, mod.to(mod_out_ptr.dtype.element_ty), mask=mask)


def _is_valid_param_b1d(
    t: torch.Tensor, b: int, d: int, device: torch.device, dtype: torch.dtype
) -> bool:
    return (
        t.is_cuda
        and t.device == device
        and t.shape == (b, 1, d)
        and t.dtype in (dtype, torch.float32)
        and t.stride(-1) == 1
    )


def can_use_lingbot_post_norm_res_mod(
    residual: torch.Tensor,
    update: torch.Tensor,
    w_post: torch.Tensor,
    gate: torch.Tensor,
    w_next: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
) -> bool:
    if not (
        is_cuda()
        and residual.is_cuda
        and update.is_cuda
        and w_post.is_cuda
        and residual.device == update.device == w_post.device
        and residual.ndim == 3
        and update.shape == residual.shape
        and residual.dtype == update.dtype
        and residual.dtype in (torch.bfloat16, torch.float16)
        and w_post.dtype in (residual.dtype, torch.float32)
        and residual.is_contiguous()
        and update.is_contiguous()
        and w_post.is_contiguous()
    ):
        return False
    b, s, d = residual.shape
    if (
        b <= 0
        or s <= 0
        or d <= 0
        or d > MAX_FUSED_HIDDEN
        or w_post.shape != (d,)
        or not _is_valid_param_b1d(gate, b, d, residual.device, residual.dtype)
    ):
        return False
    if w_next is not None:
        if scale is None or shift is None:
            return False
        if not (
            w_next.is_cuda
            and w_next.device == residual.device
            and w_next.shape == (d,)
            and w_next.dtype in (residual.dtype, torch.float32)
            and w_next.is_contiguous()
            and _is_valid_param_b1d(scale, b, d, residual.device, residual.dtype)
            and _is_valid_param_b1d(shift, b, d, residual.device, residual.dtype)
        ):
            return False
    return True


def lingbot_post_norm_gated_residual_mod(
    residual: torch.Tensor,
    update: torch.Tensor,
    w_post: torch.Tensor,
    gate: torch.Tensor,
    eps: float,
    *,
    w_next: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    next_eps: float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    b, s, d = residual.shape
    m = b * s
    has_next = w_next is not None
    res_out = torch.empty_like(residual)
    mod_out = torch.empty_like(residual) if has_next else res_out

    block_d = triton.next_power_of_2(d)
    num_warps = 4 if block_d <= 2048 else 8
    _lingbot_post_norm_res_mod_kernel[(m,)](
        residual,
        update,
        w_post,
        gate,
        w_next if has_next else w_post,
        scale if has_next else gate,
        shift if has_next else gate,
        res_out,
        mod_out,
        s,
        gate.stride(0),
        scale.stride(0) if has_next else 0,
        shift.stride(0) if has_next else 0,
        float(eps),
        float(eps if next_eps is None else next_eps),
        D=d,
        BLOCK_D=block_d,
        HAS_NEXT=has_next,
        num_warps=num_warps,
    )
    if has_next:
        return res_out, mod_out
    return res_out
