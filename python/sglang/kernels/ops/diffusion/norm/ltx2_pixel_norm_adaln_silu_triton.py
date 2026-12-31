# SPDX-License-Identifier: Apache-2.0
"""Fused Triton PerChannelRMSNorm + optional AdaLN(scale, shift) + SiLU kernel
for LTX-2 / LTX-2.3 Video VAE on CUDA (NDHWC / NCDHW) and Ascend NPU (NCDHW).

Numerics contract: fp32 per-pixel channel RMS reduction, optional fp32 AdaLN
modulation ``y * (1 + scale) + shift``, and fp32 SiLU, cast to the output dtype.
Because the fused reduction and sigmoid path are not bitwise-identical to the
unfused aten chain, callers must keep this kernel behind a quality gate.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

try:
    import torch_npu
except ImportError:
    torch_npu = None

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Plain NPU tensor formats safe for raw Triton pointer access (ND / NCHW / NCDHW).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_NPU_UB_BUDGET_CACHE: dict[int, tuple[int, int]] = {}
_MAX_NPU_GRID = 65535


def _is_plain_npu_format(x: torch.Tensor) -> bool:
    if torch_npu is None:
        return False
    return int(torch_npu.get_npu_format(x)) in _PLAIN_NPU_FORMATS


def _npu_ub_budget(device: torch.device) -> tuple[int, int]:
    idx = device.index if device.index is not None else 0
    cached = _NPU_UB_BUDGET_CACHE.get(idx)
    if cached is not None:
        return cached
    name = torch.npu.get_device_name(idx)
    budget = (32768, 32) if "950" in name else (8192, 16)
    _NPU_UB_BUDGET_CACHE[idx] = budget
    return budget


@triton.jit
def _ltx2_norm_adaln_silu_ndhwc_kernel(
    x_ptr,
    scale_ptr,
    shift_ptr,
    out_ptr,
    spatial_t,
    n_pixels,
    EPS: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_ADALN: tl.constexpr,
):
    zero64 = tl.full((), 0, tl.int64)
    pid = tl.program_id(0)
    p_offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    c_offs = tl.arange(0, BLOCK_C)
    p_mask = p_offs < n_pixels
    c_mask = c_offs < C
    mask = p_mask[:, None] & c_mask[None, :]
    offs = (zero64 + p_offs[:, None]) * C + c_offs[None, :]

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=1) / C
    inv_rms = tl.rsqrt(tl.maximum(mean_sq + EPS, 1e-24))
    y = x * inv_rms[:, None]

    if HAS_ADALN:
        b_idx = p_offs // spatial_t
        sc_offs = (zero64 + b_idx[:, None]) * C + c_offs[None, :]
        sc = tl.load(scale_ptr + sc_offs, mask=mask, other=0.0).to(tl.float32)
        sh = tl.load(shift_ptr + sc_offs, mask=mask, other=0.0).to(tl.float32)
        y = y * (1.0 + sc) + sh

    y = y * tl.sigmoid(y)
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _ltx2_norm_adaln_silu_ncdhw_1pass_kernel(
    x_ptr,
    scale_ptr,
    shift_ptr,
    out_ptr,
    t_dim,
    hw,
    p_offset,
    EPS: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_ADALN: tl.constexpr,
):
    zero64 = tl.full((), 0, tl.int64)
    pid_p = tl.program_id(0)
    pid_bt = tl.program_id(1)
    b = pid_bt // t_dim
    t = pid_bt % t_dim

    c_offs = tl.arange(0, BLOCK_C)
    p_offs = p_offset + pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    c_mask = c_offs < C
    p_mask = p_offs < hw
    mask = c_mask[:, None] & p_mask[None, :]

    t64 = zero64 + t_dim
    hw64 = zero64 + hw
    spatial_t64 = t64 * hw64
    bt_base = (zero64 + b) * C * spatial_t64 + (zero64 + t) * hw64
    offs = bt_base + (zero64 + c_offs[:, None]) * spatial_t64 + p_offs[None, :]

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / C
    inv_rms = tl.rsqrt(tl.maximum(mean_sq + EPS, 1e-24))
    y = x * inv_rms[None, :]

    if HAS_ADALN:
        sc_offs = (zero64 + b) * C + c_offs
        sc = tl.load(scale_ptr + sc_offs, mask=c_mask, other=0.0).to(tl.float32)
        sh = tl.load(shift_ptr + sc_offs, mask=c_mask, other=0.0).to(tl.float32)
        y = y * (1.0 + sc[:, None]) + sh[:, None]

    y = y * tl.sigmoid(y)
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _ltx2_norm_adaln_silu_ncdhw_2pass_kernel(
    x_ptr,
    scale_ptr,
    shift_ptr,
    out_ptr,
    t_dim,
    hw,
    p_offset,
    EPS: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_ADALN: tl.constexpr,
):
    zero64 = tl.full((), 0, tl.int64)
    pid_p = tl.program_id(0)
    pid_bt = tl.program_id(1)
    b = pid_bt // t_dim
    t = pid_bt % t_dim

    p_offs = p_offset + pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    p_mask = p_offs < hw

    t64 = zero64 + t_dim
    hw64 = zero64 + hw
    spatial_t64 = t64 * hw64
    bt_base = (zero64 + b) * C * spatial_t64 + (zero64 + t) * hw64

    sum_sq = tl.zeros((BLOCK_P,), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        c_offs = c0 + tl.arange(0, BLOCK_C)
        mask = (c_offs[:, None] < C) & p_mask[None, :]
        offs = bt_base + (zero64 + c_offs[:, None]) * spatial_t64 + p_offs[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sum_sq += tl.sum(x * x, axis=0)

    inv_rms = tl.rsqrt(tl.maximum(sum_sq / C + EPS, 1e-24))
    for c0 in range(0, C, BLOCK_C):
        c_offs = c0 + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        mask = c_mask[:, None] & p_mask[None, :]
        offs = bt_base + (zero64 + c_offs[:, None]) * spatial_t64 + p_offs[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = x * inv_rms[None, :]
        if HAS_ADALN:
            sc_offs = (zero64 + b) * C + c_offs
            sc = tl.load(scale_ptr + sc_offs, mask=c_mask, other=0.0).to(tl.float32)
            sh = tl.load(shift_ptr + sc_offs, mask=c_mask, other=0.0).to(tl.float32)
            y = y * (1.0 + sc[:, None]) + sh[:, None]
        y = y * tl.sigmoid(y)
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def _out_dtype(x: torch.Tensor, scale: torch.Tensor | None) -> torch.dtype | None:
    if torch.is_autocast_enabled(x.device.type):
        dtype = torch.get_autocast_dtype(x.device.type)
    elif scale is not None:
        dtype = torch.promote_types(x.dtype, scale.dtype)
    else:
        dtype = x.dtype
    return dtype if dtype in _SUPPORTED_DTYPES else None


def can_use_ltx2_pixel_norm_adaln_silu(
    x: torch.Tensor,
    scale: torch.Tensor | None = None,
) -> bool:
    """Fast runtime eligibility predicate (static module checks happen at install time)."""
    if (
        torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or x.ndim != 5
        or x.numel() == 0
        or x.dtype not in _SUPPORTED_DTYPES
    ):
        return False
    dev_type = x.device.type
    if dev_type == "cuda":
        if torch.version.hip is not None:
            return False
    elif dev_type == "npu":
        if not _is_plain_npu_format(x):
            return False
    else:
        return False
    return _out_dtype(x, scale) is not None


def ltx2_pixel_norm_adaln_silu(
    x: torch.Tensor,
    eps: float,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused ``SiLU(PerChannelRMSNorm(x) * (1 + scale) + shift)`` in Triton."""
    if x.ndim != 5:
        raise ValueError(f"Expected 5D NCDHW tensor, got {x.ndim}D")
    b, c, t, h, w = x.shape
    has_adaln = scale is not None or shift is not None
    if has_adaln:
        if scale is None or shift is None:
            raise ValueError("scale and shift must both be provided or both be None")
        expected_shape = (b, c, 1, 1, 1)
        if scale.shape != expected_shape or shift.shape != expected_shape:
            raise ValueError(
                f"Expected scale/shift shape {expected_shape}, "
                f"got {tuple(scale.shape)} and {tuple(shift.shape)}"
            )
        if scale.device != x.device or shift.device != x.device:
            raise ValueError(
                f"Expected scale/shift on {x.device}, "
                f"got {scale.device} and {shift.device}"
            )
        sc = scale.reshape(b, c).contiguous()
        sh = shift.reshape(b, c).contiguous()
    else:
        sc = sh = x

    out_dtype = _out_dtype(x, scale)
    if out_dtype is None:
        raise ValueError(f"Unsupported output dtype for x={x.dtype}, scale={scale}")

    is_cuda_nvidia = x.device.type == "cuda" and torch.version.hip is None
    if is_cuda_nvidia and x.is_contiguous(memory_format=torch.channels_last_3d):
        out = torch.empty_like(x, dtype=out_dtype)
        x_flat = x.permute(0, 2, 3, 4, 1)
        out_flat = out.permute(0, 2, 3, 4, 1)
        n_pixels = b * t * h * w
        bc = triton.next_power_of_2(c)
        bp = 8 if bc <= 256 else (4 if bc <= 512 else 2)
        _ltx2_norm_adaln_silu_ndhwc_kernel[(triton.cdiv(n_pixels, bp),)](
            x_flat,
            sc,
            sh,
            out_flat,
            t * h * w,
            n_pixels,
            EPS=float(eps),
            C=c,
            BLOCK_C=bc,
            BLOCK_P=bp,
            HAS_ADALN=has_adaln,
            num_warps=4 if bc <= 256 else 8,
        )
        return out

    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(x_c, dtype=out_dtype)
    hw = h * w
    bt = b * t
    if x.device.type == "npu":
        elem_budget, min_bp = _npu_ub_budget(x.device)
        if c <= 512:
            bc = triton.next_power_of_2(c)
            bp = max(min_bp, min(256, elem_budget // bc))
            bp = 1 << (bp.bit_length() - 1)
            kernel = _ltx2_norm_adaln_silu_ncdhw_1pass_kernel
        else:
            bc = 256
            bp = 32 if elem_budget >= 32768 else 16
            kernel = _ltx2_norm_adaln_silu_ncdhw_2pass_kernel
        max_blocks_x = max(1, _MAX_NPU_GRID // max(1, bt))
        max_p_chunk = max_blocks_x * bp
        for p_off in range(0, hw, max_p_chunk):
            rem = min(hw - p_off, max_p_chunk)
            kernel[(triton.cdiv(rem, bp), bt)](
                x_c,
                sc,
                sh,
                out,
                t,
                hw,
                p_off,
                EPS=float(eps),
                C=c,
                BLOCK_C=bc,
                BLOCK_P=bp,
                HAS_ADALN=has_adaln,
            )
    elif is_cuda_nvidia:
        bc = triton.next_power_of_2(c)
        bp = 32 if bc <= 256 else (16 if bc <= 512 else 8)
        _ltx2_norm_adaln_silu_ncdhw_1pass_kernel[(triton.cdiv(hw, bp), bt)](
            x_c,
            sc,
            sh,
            out,
            t,
            hw,
            0,
            EPS=float(eps),
            C=c,
            BLOCK_C=bc,
            BLOCK_P=bp,
            HAS_ADALN=has_adaln,
            num_warps=4 if bc <= 256 else 8,
        )
    else:
        raise ValueError(
            f"Unsupported device for ltx2_pixel_norm_adaln_silu: {x.device}"
        )
    return out


__all__ = [
    "can_use_ltx2_pixel_norm_adaln_silu",
    "ltx2_pixel_norm_adaln_silu",
]
