"""Two-segment piecewise-constant AdaLN and fused RMSNorm-modulate Triton ops.

In multi-shot JoyEcho denoising, all ``split`` memory prefix tokens share
timestep ``0.0`` and all trailing target tokens share the step scalar sigma.
Evaluating the AdaLN MLPs on ``[B, 2]`` timesteps instead of ``[B, M + T]``
and selecting row ``0`` (``tok < split``) or row ``1`` (``tok >= split``)
inside fused Triton kernels avoids gigabytes of redundant per-token AdaLN
broadcast additions and HBM modulation reads per forward pass.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_PIECEWISE_HIDDEN = 8192


def expand_piecewise_mod(mod: torch.Tensor, split: int, total_len: int) -> torch.Tensor:
    """Expand a ``[B, 2, D]`` two-segment modulation tensor to ``[B, total_len, D]``."""
    prefix = mod[:, 0:1, :].expand(-1, split, -1)
    suffix = mod[:, 1:2, :].expand(-1, total_len - split, -1)
    return torch.cat([prefix, suffix], dim=1)


def can_use_piecewise_modulate(
    x: torch.Tensor,
    split: int | None,
    *mods: torch.Tensor | None,
) -> bool:
    if (
        split is None
        or torch.compiler.is_compiling()
        or not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float16)
        or x.ndim != 3
        or not x.is_contiguous()
    ):
        return False
    batch, tokens, hidden = x.shape
    if (
        batch <= 0
        or split <= 0
        or split >= tokens
        or hidden <= 0
        or hidden > _MAX_PIECEWISE_HIDDEN
    ):
        return False
    for m in mods:
        if m is None:
            continue
        if (
            not m.is_cuda
            or m.device != x.device
            or m.dtype != x.dtype
            or m.ndim != 3
            or m.shape != (batch, 2, hidden)
            or m.stride(-1) != 1
        ):
            return False
    return True


def _num_warps_for_block(block_d: int) -> int:
    if block_d >= 2048:
        return 8
    if block_d >= 512:
        return 4
    return 2


@triton.jit
def _pw_modulate_kernel(
    x_ptr,
    scale_ptr,
    shift_ptr,
    out_ptr,
    stride_x_b,
    stride_x_t,
    stride_sc_b,
    stride_sc_s,
    stride_sh_b,
    stride_sh_s,
    T,
    split,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // T
    t = pid - b * T
    seg = tl.where(t < split, 0, 1)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    x_off = b * stride_x_b + t * stride_x_t + offs
    sc_off = b * stride_sc_b + seg * stride_sc_s + offs
    sh_off = b * stride_sh_b + seg * stride_sh_s + offs

    x = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(scale_ptr + sc_off, mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(shift_ptr + sh_off, mask=mask, other=0.0).to(tl.float32)

    out = x * (1.0 + sc) + sh
    tl.store(out_ptr + x_off, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _pw_residual_gate_add_kernel(
    res_ptr,
    upd_ptr,
    gate_ptr,
    out_ptr,
    stride_r_b,
    stride_r_t,
    stride_g_b,
    stride_g_s,
    T,
    split,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // T
    t = pid - b * T
    seg = tl.where(t < split, 0, 1)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    r_off = b * stride_r_b + t * stride_r_t + offs
    g_off = b * stride_g_b + seg * stride_g_s + offs

    r = tl.load(res_ptr + r_off, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(upd_ptr + r_off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + g_off, mask=mask, other=0.0).to(tl.float32)

    out = r + u * g
    tl.store(out_ptr + r_off, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _pw_rms_norm_modulate_kernel(
    x_ptr,
    scale_ptr,
    shift_ptr,
    out_ptr,
    stride_x_b,
    stride_x_t,
    stride_sc_b,
    stride_sc_s,
    stride_sh_b,
    stride_sh_s,
    T,
    split,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // T
    t = pid - b * T
    seg = tl.where(t < split, 0, 1)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    x_off = b * stride_x_b + t * stride_x_t + offs
    sc_off = b * stride_sc_b + seg * stride_sc_s + offs
    sh_off = b * stride_sh_b + seg * stride_sh_s + offs

    x = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / D
    inv_rms = tl.rsqrt(mean_sq + eps)

    sc = tl.load(scale_ptr + sc_off, mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(shift_ptr + sh_off, mask=mask, other=0.0).to(tl.float32)

    out = (x * inv_rms) * (1.0 + sc) + sh
    tl.store(out_ptr + x_off, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _pw_gated_resnorm_kernel(
    res_ptr,
    upd_ptr,
    gate_ptr,
    res_out_ptr,
    norm_out_ptr,
    stride_r_b,
    stride_r_t,
    stride_g_b,
    stride_g_s,
    T,
    split,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // T
    t = pid - b * T
    seg = tl.where(t < split, 0, 1)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    r_off = b * stride_r_b + t * stride_r_t + offs
    g_off = b * stride_g_b + seg * stride_g_s + offs

    r = tl.load(res_ptr + r_off, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(upd_ptr + r_off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + g_off, mask=mask, other=0.0).to(tl.float32)

    res_new = r + u * g
    res_cast = res_new.to(res_out_ptr.dtype.element_ty)
    tl.store(res_out_ptr + r_off, res_cast, mask=mask)

    res_f = res_cast.to(tl.float32)
    mean_sq = tl.sum(res_f * res_f, axis=0) / D
    inv_rms = tl.rsqrt(mean_sq + eps)
    tl.store(
        norm_out_ptr + r_off,
        (res_f * inv_rms).to(norm_out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _pw_gated_resnorm_mod_kernel(
    res_ptr,
    upd_ptr,
    gate_ptr,
    scale_ptr,
    shift_ptr,
    res_out_ptr,
    mod_out_ptr,
    stride_r_b,
    stride_r_t,
    stride_g_b,
    stride_g_s,
    stride_sc_b,
    stride_sc_s,
    stride_sh_b,
    stride_sh_s,
    T,
    split,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // T
    t = pid - b * T
    seg = tl.where(t < split, 0, 1)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    r_off = b * stride_r_b + t * stride_r_t + offs
    g_off = b * stride_g_b + seg * stride_g_s + offs
    sc_off = b * stride_sc_b + seg * stride_sc_s + offs
    sh_off = b * stride_sh_b + seg * stride_sh_s + offs

    r = tl.load(res_ptr + r_off, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(upd_ptr + r_off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + g_off, mask=mask, other=0.0).to(tl.float32)

    res_new = r + u * g
    res_cast = res_new.to(res_out_ptr.dtype.element_ty)
    tl.store(res_out_ptr + r_off, res_cast, mask=mask)

    res_f = res_cast.to(tl.float32)
    mean_sq = tl.sum(res_f * res_f, axis=0) / D
    inv_rms = tl.rsqrt(mean_sq + eps)

    sc = tl.load(scale_ptr + sc_off, mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(shift_ptr + sh_off, mask=mask, other=0.0).to(tl.float32)
    mod = (res_f * inv_rms) * (1.0 + sc) + sh
    tl.store(mod_out_ptr + r_off, mod.to(mod_out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _pw_res_rmsnorm_dual_mod_kernel(
    res_ptr,
    upd_ptr,
    gate_ptr,
    s1_ptr,
    sh1_ptr,
    s2_ptr,
    sh2_ptr,
    res_out_ptr,
    mod1_out_ptr,
    mod2_out_ptr,
    stride_r_b,
    stride_r_t,
    stride_g_b,
    stride_g_s,
    stride_s1_b,
    stride_s1_s,
    stride_sh1_b,
    stride_sh1_s,
    stride_s2_b,
    stride_s2_s,
    stride_sh2_b,
    stride_sh2_s,
    T,
    split,
    eps,
    HAS_GATE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // T
    t = pid - b * T
    seg = tl.where(t < split, 0, 1)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    r_off = b * stride_r_b + t * stride_r_t + offs
    r = tl.load(res_ptr + r_off, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(upd_ptr + r_off, mask=mask, other=0.0).to(tl.float32)
    if HAS_GATE:
        g_off = b * stride_g_b + seg * stride_g_s + offs
        g = tl.load(gate_ptr + g_off, mask=mask, other=0.0).to(tl.float32)
        res_new = r + u * g
    else:
        res_new = r + u
    res_cast = res_new.to(res_out_ptr.dtype.element_ty)
    tl.store(res_out_ptr + r_off, res_cast, mask=mask)

    res_f = res_cast.to(tl.float32)
    mean_sq = tl.sum(res_f * res_f, axis=0) / D
    inv_rms = tl.rsqrt(mean_sq + eps)
    norm = res_f * inv_rms

    s1 = tl.load(
        s1_ptr + b * stride_s1_b + seg * stride_s1_s + offs, mask=mask, other=0.0
    ).to(tl.float32)
    sh1 = tl.load(
        sh1_ptr + b * stride_sh1_b + seg * stride_sh1_s + offs, mask=mask, other=0.0
    ).to(tl.float32)
    s2 = tl.load(
        s2_ptr + b * stride_s2_b + seg * stride_s2_s + offs, mask=mask, other=0.0
    ).to(tl.float32)
    sh2 = tl.load(
        sh2_ptr + b * stride_sh2_b + seg * stride_sh2_s + offs, mask=mask, other=0.0
    ).to(tl.float32)

    tl.store(
        mod1_out_ptr + r_off,
        (norm * (1.0 + s1) + sh1).to(mod1_out_ptr.dtype.element_ty),
        mask=mask,
    )
    tl.store(
        mod2_out_ptr + r_off,
        (norm * (1.0 + s2) + sh2).to(mod2_out_ptr.dtype.element_ty),
        mask=mask,
    )


def piecewise_modulate(
    x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, split: int
) -> torch.Tensor:
    if can_use_piecewise_modulate(x, split, scale, shift):
        batch, tokens, hidden = x.shape
        block_d = triton.next_power_of_2(hidden)
        out = torch.empty_like(x)
        _pw_modulate_kernel[(batch * tokens,)](
            x,
            scale,
            shift,
            out,
            x.stride(0),
            x.stride(1),
            scale.stride(0),
            scale.stride(1),
            shift.stride(0),
            shift.stride(1),
            tokens,
            split,
            D=hidden,
            BLOCK_D=block_d,
            num_warps=_num_warps_for_block(block_d),
        )
        return out
    sc = expand_piecewise_mod(scale, split, x.shape[1])
    sh = expand_piecewise_mod(shift, split, x.shape[1])
    return x * (1 + sc) + sh


def piecewise_residual_gate_add(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    split: int,
) -> torch.Tensor:
    if (
        update.shape == residual.shape
        and update.is_contiguous()
        and update.dtype == residual.dtype
        and update.device == residual.device
        and can_use_piecewise_modulate(residual, split, gate)
    ):
        batch, tokens, hidden = residual.shape
        block_d = triton.next_power_of_2(hidden)
        out = torch.empty_like(residual)
        _pw_residual_gate_add_kernel[(batch * tokens,)](
            residual,
            update,
            gate,
            out,
            residual.stride(0),
            residual.stride(1),
            gate.stride(0),
            gate.stride(1),
            tokens,
            split,
            D=hidden,
            BLOCK_D=block_d,
            num_warps=_num_warps_for_block(block_d),
        )
        return out
    g = expand_piecewise_mod(gate, split, residual.shape[1])
    return residual + update * g


def piecewise_rms_norm_modulate(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    split: int,
    eps: float,
) -> torch.Tensor:
    if can_use_piecewise_modulate(x, split, scale, shift):
        batch, tokens, hidden = x.shape
        block_d = triton.next_power_of_2(hidden)
        out = torch.empty_like(x)
        _pw_rms_norm_modulate_kernel[(batch * tokens,)](
            x,
            scale,
            shift,
            out,
            x.stride(0),
            x.stride(1),
            scale.stride(0),
            scale.stride(1),
            shift.stride(0),
            shift.stride(1),
            tokens,
            split,
            float(eps),
            D=hidden,
            BLOCK_D=block_d,
            num_warps=_num_warps_for_block(block_d),
        )
        return out
    norm = torch.nn.functional.rms_norm(x, (x.shape[-1],), eps=eps)
    return piecewise_modulate(norm, scale, shift, split)


def piecewise_gated_resnorm(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    split: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        update.shape == residual.shape
        and update.is_contiguous()
        and update.dtype == residual.dtype
        and update.device == residual.device
        and can_use_piecewise_modulate(residual, split, gate)
    ):
        batch, tokens, hidden = residual.shape
        block_d = triton.next_power_of_2(hidden)
        res_out = torch.empty_like(residual)
        norm_out = torch.empty_like(residual)
        _pw_gated_resnorm_kernel[(batch * tokens,)](
            residual,
            update,
            gate,
            res_out,
            norm_out,
            residual.stride(0),
            residual.stride(1),
            gate.stride(0),
            gate.stride(1),
            tokens,
            split,
            float(eps),
            D=hidden,
            BLOCK_D=block_d,
            num_warps=_num_warps_for_block(block_d),
        )
        return res_out, norm_out
    res = piecewise_residual_gate_add(residual, update, gate, split)
    norm = torch.nn.functional.rms_norm(res, (res.shape[-1],), eps=eps)
    return res, norm


def piecewise_gated_resnorm_modulate(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    split: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        update.shape == residual.shape
        and update.is_contiguous()
        and update.dtype == residual.dtype
        and update.device == residual.device
        and can_use_piecewise_modulate(residual, split, gate, scale, shift)
    ):
        batch, tokens, hidden = residual.shape
        block_d = triton.next_power_of_2(hidden)
        res_out = torch.empty_like(residual)
        mod_out = torch.empty_like(residual)
        _pw_gated_resnorm_mod_kernel[(batch * tokens,)](
            residual,
            update,
            gate,
            scale,
            shift,
            res_out,
            mod_out,
            residual.stride(0),
            residual.stride(1),
            gate.stride(0),
            gate.stride(1),
            scale.stride(0),
            scale.stride(1),
            shift.stride(0),
            shift.stride(1),
            tokens,
            split,
            float(eps),
            D=hidden,
            BLOCK_D=block_d,
            num_warps=_num_warps_for_block(block_d),
        )
        return res_out, mod_out
    res = piecewise_residual_gate_add(residual, update, gate, split)
    mod = piecewise_rms_norm_modulate(res, scale, shift, split, eps)
    return res, mod


def piecewise_res_rmsnorm_dual_modulate(
    residual: torch.Tensor,
    update: torch.Tensor,
    scale1: torch.Tensor,
    shift1: torch.Tensor,
    scale2: torch.Tensor,
    shift2: torch.Tensor,
    split: int,
    eps: float,
    *,
    gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        update.shape == residual.shape
        and update.is_contiguous()
        and update.dtype == residual.dtype
        and update.device == residual.device
        and can_use_piecewise_modulate(
            residual, split, scale1, shift1, scale2, shift2, gate
        )
    ):
        batch, tokens, hidden = residual.shape
        block_d = triton.next_power_of_2(hidden)
        res_out = torch.empty_like(residual)
        mod1_out = torch.empty_like(residual)
        mod2_out = torch.empty_like(residual)
        gate_arg = gate if gate is not None else scale1
        _pw_res_rmsnorm_dual_mod_kernel[(batch * tokens,)](
            residual,
            update,
            gate_arg,
            scale1,
            shift1,
            scale2,
            shift2,
            res_out,
            mod1_out,
            mod2_out,
            residual.stride(0),
            residual.stride(1),
            gate_arg.stride(0),
            gate_arg.stride(1),
            scale1.stride(0),
            scale1.stride(1),
            shift1.stride(0),
            shift1.stride(1),
            scale2.stride(0),
            scale2.stride(1),
            shift2.stride(0),
            shift2.stride(1),
            tokens,
            split,
            float(eps),
            HAS_GATE=gate is not None,
            D=hidden,
            BLOCK_D=block_d,
            num_warps=_num_warps_for_block(block_d),
        )
        return res_out, mod1_out, mod2_out
    res = (
        piecewise_residual_gate_add(residual, update, gate, split)
        if gate is not None
        else residual + update
    )
    norm = torch.nn.functional.rms_norm(res, (res.shape[-1],), eps=eps)
    return (
        res,
        piecewise_modulate(norm, scale1, shift1, split),
        piecewise_modulate(norm, scale2, shift2, split),
    )
