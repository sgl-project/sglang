# SPDX-License-Identifier: Apache-2.0
"""Fused Triton 5D NCDHW channel RMSNorm + SiLU kernel for Wan / Qwen-Image VAEs on Ascend NPU.

Uses zero-copy ``[B, C, T, H, W] -> [B, C, T*H*W]`` flattening with UB-budgeted
1-pass (``C <= 512``) and 2-pass tiled-C (``C > 512``) kernels, ``int64``
pointer offsets, and 65535 grid chunking. Supports optional norm ``bias`` and
optional preceding-convolution deferred ``conv_bias`` (used by
``WanResidualBlock``).

Because the fused fp32 reduction and sigmoid path are not bitwise-identical to
the unfused aten chain, callers must keep this kernel behind a quality gate.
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
_NPU_IS_950_CACHE: dict[int, bool] = {}
_MAX_NPU_GRID = 65535


def _is_plain_npu_format(x: torch.Tensor) -> bool:
    if torch_npu is None:
        return False
    return int(torch_npu.get_npu_format(x)) in _PLAIN_NPU_FORMATS


def wan_npu_prefer_expand_upsample(device: torch.device) -> bool:
    """Return True on Ascend 950 (A5) where 6D-expand beats native ``F.interpolate``."""
    idx = device.index if device.index is not None else 0
    cached = _NPU_IS_950_CACHE.get(idx)
    if cached is not None:
        return cached
    is_950 = "950" in torch.npu.get_device_name(idx)
    _NPU_IS_950_CACHE[idx] = is_950
    return is_950


def _npu_ub_budget(device: torch.device) -> tuple[int, int]:
    """Return ``(elem_budget, min_block_p)`` for the current Ascend NPU."""
    idx = device.index if device.index is not None else 0
    cached = _NPU_UB_BUDGET_CACHE.get(idx)
    if cached is not None:
        return cached
    # Ascend 950 (A5) provides larger UB (32K elems -> BP=64 at C=128..512);
    # Ascend 910B (A2, 192 KB UB) needs <=8K elems with BP>=16 to avoid 32B
    # inner-dim padding blowup in BiShengIR memory planning.
    budget = (32768, 32) if wan_npu_prefer_expand_upsample(device) else (8192, 16)
    _NPU_UB_BUDGET_CACHE[idx] = budget
    return budget


@triton.jit
def _npu_wan_rmsnorm_silu_1pass_kernel(
    x_ptr,
    g_ptr,
    b_ptr,
    cb_ptr,
    out_ptr,
    n_spatial,
    p_offset,
    SCALE: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_CONV_BIAS: tl.constexpr,
):
    zero64 = tl.full((), 0, tl.int64)
    pid_p = tl.program_id(0)
    pid_b = tl.program_id(1)
    c = tl.arange(0, BLOCK_C)
    p = p_offset + pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    c_mask = c < C
    p_mask = p < n_spatial
    mask = c_mask[:, None] & p_mask[None, :]
    sp64 = zero64 + n_spatial
    base = (zero64 + pid_b) * C * sp64
    offs = base + (zero64 + c[:, None]) * sp64 + p[None, :]

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_CONV_BIAS:
        cb = tl.load(cb_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
        x = x + cb[:, None]
    g = tl.load(g_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
    sum_sq = tl.sum(x * x, axis=0)
    inv_norm = tl.rsqrt(tl.maximum(sum_sq, 1e-24)) * SCALE
    y = x * inv_norm[None, :] * g[:, None]
    if HAS_BIAS:
        b = tl.load(b_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
        y = y + b[:, None]
    y = y * tl.sigmoid(y)
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _npu_wan_rmsnorm_silu_2pass_kernel(
    x_ptr,
    g_ptr,
    b_ptr,
    cb_ptr,
    out_ptr,
    n_spatial,
    p_offset,
    SCALE: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_CONV_BIAS: tl.constexpr,
):
    zero64 = tl.full((), 0, tl.int64)
    pid_p = tl.program_id(0)
    pid_b = tl.program_id(1)
    p = p_offset + pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    p_mask = p < n_spatial
    sp64 = zero64 + n_spatial
    base = (zero64 + pid_b) * C * sp64

    sum_sq = tl.zeros((BLOCK_P,), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        c_mask = c < C
        mask = c_mask[:, None] & p_mask[None, :]
        offs = base + (zero64 + c[:, None]) * sp64 + p[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_CONV_BIAS:
            cb = tl.load(cb_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
            x = x + cb[:, None]
        sum_sq += tl.sum(x * x, axis=0)

    inv_norm = tl.rsqrt(tl.maximum(sum_sq, 1e-24)) * SCALE
    for c0 in range(0, C, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        c_mask = c < C
        mask = c_mask[:, None] & p_mask[None, :]
        offs = base + (zero64 + c[:, None]) * sp64 + p[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_CONV_BIAS:
            cb = tl.load(cb_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
            x = x + cb[:, None]
        g = tl.load(g_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
        y = x * inv_norm[None, :] * g[:, None]
        if HAS_BIAS:
            b = tl.load(b_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
            y = y + b[:, None]
        y = y * tl.sigmoid(y)
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def can_use_wan_rmsnorm_silu_npu(
    x: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor | None = None,
    conv_bias: torch.Tensor | None = None,
) -> bool:
    """Fast runtime eligibility predicate (static checks happen at install time)."""
    if (
        torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("npu")
        or x.ndim != 5
        or x.shape[1] <= 0
        or x.numel() <= 0
        or x.dtype not in _SUPPORTED_DTYPES
        or x.device.type != "npu"
        or gamma.device != x.device
        or gamma.dtype != x.dtype
        or not _is_plain_npu_format(x)
    ):
        return False
    if bias is not None and (bias.device != x.device or bias.dtype != x.dtype):
        return False
    if conv_bias is not None and (
        conv_bias.device != x.device or conv_bias.dtype != x.dtype
    ):
        return False
    return True


def wan_rmsnorm_silu_npu(
    x: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    rms_scale: float,
    conv_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused 5D NCDHW ``SiLU(F.normalize(x + conv_bias, dim=1) * rms_scale * gamma + bias)`` on NPU."""
    if x.ndim != 5:
        raise ValueError(f"Expected 5D NCDHW tensor, got {x.ndim}D")
    b, c, t, h, w = x.shape
    if c <= 0 or x.numel() <= 0:
        raise ValueError(f"Expected non-empty tensor with C > 0, got shape {x.shape}")
    if gamma.device != x.device:
        raise ValueError(f"Expected gamma on {x.device}, got {gamma.device}")
    if gamma.numel() != c:
        raise ValueError(f"Expected gamma with {c} elements, got {gamma.numel()}")
    if bias is not None:
        if bias.device != x.device:
            raise ValueError(f"Expected bias on {x.device}, got {bias.device}")
        if bias.numel() != c:
            raise ValueError(f"Expected bias with {c} elements, got {bias.numel()}")
    if conv_bias is not None:
        if conv_bias.device != x.device:
            raise ValueError(
                f"Expected conv_bias on {x.device}, got {conv_bias.device}"
            )
        if conv_bias.numel() != c:
            raise ValueError(
                f"Expected conv_bias with {c} elements, got {conv_bias.numel()}"
            )

    x_c = x if x.is_contiguous() else x.contiguous()
    n_spatial = t * h * w
    # Zero-copy NCDHW flattening: (B, C, T, H, W) -> (B, C, T*H*W).
    x_flat = x_c.view(b, c, n_spatial)
    out_flat = torch.empty_like(x_flat)

    g_1d = gamma.reshape(-1)
    if not g_1d.is_contiguous():
        g_1d = g_1d.contiguous()
    b_1d = bias.reshape(-1).contiguous() if bias is not None else g_1d
    cb_1d = conv_bias.reshape(-1).contiguous() if conv_bias is not None else g_1d

    elem_budget, min_bp = _npu_ub_budget(x.device)
    if x.dtype == torch.float32:
        elem_budget //= 2
    if c <= 512:
        bc = triton.next_power_of_2(c)
        bp = max(min_bp, min(256, elem_budget // bc))
        bp = 1 << (bp.bit_length() - 1)
        kernel = _npu_wan_rmsnorm_silu_1pass_kernel
    else:
        bc = 256
        bp = 32 if elem_budget >= 32768 else 16
        kernel = _npu_wan_rmsnorm_silu_2pass_kernel

    max_blocks_x = max(1, _MAX_NPU_GRID // max(1, b))
    max_p_chunk = max_blocks_x * bp
    for p_off in range(0, n_spatial, max_p_chunk):
        rem = min(n_spatial - p_off, max_p_chunk)
        grid_x = triton.cdiv(rem, bp)
        kernel[(grid_x, b)](
            x_flat,
            g_1d,
            b_1d,
            cb_1d,
            out_flat,
            n_spatial,
            p_off,
            SCALE=float(rms_scale),
            C=c,
            BLOCK_C=bc,
            BLOCK_P=bp,
            HAS_BIAS=bias is not None,
            HAS_CONV_BIAS=conv_bias is not None,
        )

    return out_flat.view(b, c, t, h, w)


__all__ = [
    "can_use_wan_rmsnorm_silu_npu",
    "wan_npu_prefer_expand_upsample",
    "wan_rmsnorm_silu_npu",
]
