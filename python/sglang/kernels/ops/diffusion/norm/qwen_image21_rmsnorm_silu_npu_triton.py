# SPDX-License-Identifier: Apache-2.0
"""Fused Triton NCHW channel RMSNorm + SiLU kernel for Qwen-Image 2.1 VAE on Ascend NPU.

Uses UB-budgeted 1-pass (``C <= 512``) and 2-pass tiled-C (``C > 512``)
kernels with 65535 grid chunking and ``int64`` pointer offsets. Because the
fused fp32 reduction and sigmoid path are not bitwise-identical to the unfused
aten chain, callers must keep this kernel behind a quality gate.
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
    """Return ``(elem_budget, min_block_p)`` for the current Ascend NPU."""
    idx = device.index if device.index is not None else 0
    cached = _NPU_UB_BUDGET_CACHE.get(idx)
    if cached is not None:
        return cached
    name = torch.npu.get_device_name(idx)
    # Ascend 950 (A5) provides larger UB (32K elems -> BP=64 at C=144/288);
    # Ascend 910B (A2, 192 KB UB) needs <=8K elems with BP>=16 to avoid 32B
    # inner-dim padding blowup in BiShengIR memory planning.
    budget = (32768, 32) if "950" in name else (8192, 16)
    _NPU_UB_BUDGET_CACHE[idx] = budget
    return budget


@triton.jit
def _npu_nchw_rmsnorm_silu_1pass_kernel(
    x_ptr,
    g_ptr,
    out_ptr,
    hw,
    p_offset,
    SCALE: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    zero64 = tl.full((), 0, tl.int64)
    pid_p = tl.program_id(0)
    pid_bt = tl.program_id(1)
    c = tl.arange(0, BLOCK_C)
    p = p_offset + pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    c_mask = c < C
    p_mask = p < hw
    mask = c_mask[:, None] & p_mask[None, :]
    hw64 = zero64 + hw
    base = (zero64 + pid_bt) * C * hw64
    offs = base + (zero64 + c[:, None]) * hw64 + p[None, :]

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
    sum_sq = tl.sum(x * x, axis=0)
    inv_norm = tl.rsqrt(tl.maximum(sum_sq, 1e-24)) * SCALE
    y = x * inv_norm[None, :] * g[:, None]
    y = y * tl.sigmoid(y)
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _npu_nchw_rmsnorm_silu_2pass_kernel(
    x_ptr,
    g_ptr,
    out_ptr,
    hw,
    p_offset,
    SCALE: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    zero64 = tl.full((), 0, tl.int64)
    pid_p = tl.program_id(0)
    pid_bt = tl.program_id(1)
    p = p_offset + pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    p_mask = p < hw
    hw64 = zero64 + hw
    base = (zero64 + pid_bt) * C * hw64

    sum_sq = tl.zeros((BLOCK_P,), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        mask = (c[:, None] < C) & p_mask[None, :]
        offs = base + (zero64 + c[:, None]) * hw64 + p[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sum_sq += tl.sum(x * x, axis=0)

    inv_norm = tl.rsqrt(tl.maximum(sum_sq, 1e-24)) * SCALE
    for c0 in range(0, C, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        c_mask = c < C
        mask = c_mask[:, None] & p_mask[None, :]
        offs = base + (zero64 + c[:, None]) * hw64 + p[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
        y = x * inv_norm[None, :] * g[:, None]
        y = y * tl.sigmoid(y)
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def can_use_qwen21_rmsnorm_silu_npu(x: torch.Tensor, gamma: torch.Tensor) -> bool:
    """Fast runtime eligibility predicate (static norm checks happen at install time)."""
    return (
        not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not torch.is_autocast_enabled("npu")
        and x.ndim == 5
        and x.shape[1] > 0
        and x.numel() > 0
        and x.dtype in _SUPPORTED_DTYPES
        and x.device.type == "npu"
        and gamma.dtype == x.dtype
        and _is_plain_npu_format(x)
    )


def qwen21_rmsnorm_silu_npu(
    x: torch.Tensor, gamma: torch.Tensor, scale: float
) -> torch.Tensor:
    """Fused ``SiLU(F.normalize(x, dim=1) * scale * gamma)`` on Ascend NPU."""
    if x.ndim != 5:
        raise ValueError(f"Expected 5D NCDHW tensor, got {x.ndim}D")
    b, c, t, h, w = x.shape
    if gamma.device != x.device:
        raise ValueError(f"Expected gamma on {x.device}, got {gamma.device}")
    if gamma.numel() != c:
        raise ValueError(f"Expected gamma with {c} elements, got {gamma.numel()}")

    x_c = x if x.is_contiguous() else x.contiguous()
    if t == 1:
        x_flat = x_c.view(b, c, h * w)
        bt = b
    else:
        x_flat = x_c.permute(0, 2, 1, 3, 4).contiguous().view(b * t, c, h * w)
        bt = b * t
    out_flat = torch.empty_like(x_flat)
    hw = h * w
    gamma_1d = gamma.reshape(-1)
    if not gamma_1d.is_contiguous():
        gamma_1d = gamma_1d.contiguous()

    elem_budget, min_bp = _npu_ub_budget(x.device)
    if x.dtype == torch.float32:
        elem_budget //= 2
    if c <= 512:
        bc = triton.next_power_of_2(c)
        bp = max(min_bp, min(256, elem_budget // bc))
        bp = 1 << (bp.bit_length() - 1)
        kernel = _npu_nchw_rmsnorm_silu_1pass_kernel
    else:
        bc = 256
        bp = 32 if elem_budget >= 32768 else 16
        kernel = _npu_nchw_rmsnorm_silu_2pass_kernel

    max_blocks_x = max(1, _MAX_NPU_GRID // max(1, bt))
    max_p_chunk = max_blocks_x * bp
    for p_off in range(0, hw, max_p_chunk):
        rem = min(hw - p_off, max_p_chunk)
        grid_x = triton.cdiv(rem, bp)
        kernel[(grid_x, bt)](
            x_flat,
            gamma_1d,
            out_flat,
            hw,
            p_off,
            SCALE=scale,
            C=c,
            BLOCK_C=bc,
            BLOCK_P=bp,
        )

    if t == 1:
        return out_flat.view(b, c, 1, h, w)
    return out_flat.view(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()


__all__ = [
    "can_use_qwen21_rmsnorm_silu_npu",
    "qwen21_rmsnorm_silu_npu",
]
