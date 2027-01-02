# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernel for MAGI-2 contiguous-halves clamped SwiGLU7.

Computes ``g = clamp(gate, max=limit); u = clamp(up, -limit, limit);``
``out = (g * sigmoid(alpha * g) * (u + 1)).to(x.dtype)`` in FP32 in a single
pass over ``x [..., 2 * F]``, avoiding the full FP32 intermediate allocations of
eager ``_swiglu``. Portable across CUDA, ROCm (HIP), and Ascend NPU.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

if torch.version.cuda is not None or torch.version.hip is not None:
    from triton.language.extra.cuda import libdevice
else:
    libdevice = None

_NPU_VECTORCORE_CACHE: dict[int, int] = {}
_ACL_FORMAT_ND = 2


def _ensure_npu_nd(t: torch.Tensor) -> torch.Tensor:
    import torch_npu

    if int(torch_npu.get_npu_format(t)) != _ACL_FORMAT_ND:
        return torch_npu.npu_format_cast(t, _ACL_FORMAT_ND).contiguous()
    return t if t.is_contiguous() else t.contiguous()


def _npu_num_vectorcore(device_index: int) -> int:
    cached = _NPU_VECTORCORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        import triton.runtime.driver as driver

        props = driver.active.utils.get_device_properties(device_index)
        val = max(1, int(props.get("num_vectorcore", 48)))
        _NPU_VECTORCORE_CACHE[device_index] = val
        return val
    except Exception:
        return 48


@triton.jit(do_not_specialize=["rows", "F", "num_programs"])
def _magi2_swiglu7_contiguous_npu_kernel(
    x_ptr,
    out_ptr,
    rows,
    F,
    alpha,
    limit,
    num_programs,
    BLOCK_N: tl.constexpr,
    TILES_PER_ROW: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    total_tiles = rows.to(tl.int64) * TILES_PER_ROW
    F64 = F.to(tl.int64)
    col_step = tl.arange(0, BLOCK_N)
    tile_idx = pid
    while tile_idx < total_tiles:
        row = tile_idx // TILES_PER_ROW
        tile = (tile_idx % TILES_PER_ROW).to(tl.int32)
        cols = tile * BLOCK_N + col_step
        mask = cols < F
        base_x = x_ptr + row * (2 * F64)
        gate = tl.load(base_x + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(base_x + F64 + cols, mask=mask, other=0.0).to(tl.float32)
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
        sig = 1.0 / (1.0 + tl.exp(-(alpha * gate)))
        y = gate * sig * (up + 1.0)
        tl.store(out_ptr + row * F64 + cols, y.to(out_ptr.dtype.element_ty), mask=mask)
        tile_idx += num_programs


@triton.jit(do_not_specialize=["rows", "F"])
def _magi2_swiglu7_contiguous_kernel(
    x_ptr,
    out_ptr,
    rows,
    F,
    alpha,
    limit,
    BLOCK_N: tl.constexpr,
    CUDA: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_base = tl.program_id(1).to(tl.int64) * BLOCK_N
    col_offs = tl.arange(0, BLOCK_N)
    mask = (col_base + col_offs) < F
    F64 = F.to(tl.int64)

    base_x = x_ptr + row * (2 * F64) + col_base
    gate = tl.load(base_x + col_offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(base_x + F64 + col_offs, mask=mask, other=0.0).to(tl.float32)

    gate = tl.minimum(gate, limit)
    up = tl.minimum(tl.maximum(up, -limit), limit)
    if CUDA:
        one = tl.full((BLOCK_N,), 1.0, tl.float32)
        sig = tl.div_rn(one, one + libdevice.exp(-alpha * gate))
    else:
        sig = tl.fdiv(1.0, 1.0 + tl.exp(-(alpha * gate)), ieee_rounding=True)
    y = gate * sig * (up + 1.0)

    tl.store(
        out_ptr + row * F64 + col_base + col_offs,
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def magi2_swiglu7_contiguous(
    x: torch.Tensor,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
) -> torch.Tensor:
    """Clamped SwiGLU7 over contiguous halves ``[gate | up]`` on the last dimension."""
    if x.shape[-1] % 2 != 0:
        raise ValueError(f"Expected even last dimension, got {x.shape[-1]}")
    if not x.is_contiguous():
        x = x.contiguous()
    half = x.shape[-1] // 2
    out_shape = (*x.shape[:-1], half)
    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    rows = out.numel() // half if half > 0 else 0
    if rows == 0 or half == 0:
        return out

    if x.device.type == "npu":
        x = _ensure_npu_nd(x)
        if x.dtype == torch.float32:
            block_n = 2048 if half >= 2048 else max(16, triton.next_power_of_2(half))
        else:
            block_n = (
                4096
                if half >= 4096
                else max(16, min(2048, triton.next_power_of_2(half)))
            )
        tiles_per_row = triton.cdiv(half, block_n)
        total_tiles = rows * tiles_per_row
        dev_idx = (
            x.device.index if x.device.index is not None else torch.npu.current_device()
        )
        num_programs = min(_npu_num_vectorcore(dev_idx) * 8, total_tiles, 65535)
        with torch.npu.device(dev_idx):
            _magi2_swiglu7_contiguous_npu_kernel[(num_programs,)](
                x,
                out,
                rows,
                half,
                float(alpha),
                float(limit),
                num_programs,
                BLOCK_N=block_n,
                TILES_PER_ROW=tiles_per_row,
            )
        return out

    block_n = 2048 if half >= 2048 else min(1024, triton.next_power_of_2(half))
    _magi2_swiglu7_contiguous_kernel[(rows, triton.cdiv(half, block_n))](
        x,
        out,
        rows,
        half,
        float(alpha),
        float(limit),
        BLOCK_N=block_n,
        CUDA=torch.version.cuda is not None,
        num_warps=4 if block_n >= 512 else 2,
        enable_fp_fusion=False,
    )
    return out


@triton.jit(do_not_specialize=["rows", "F"])
def _magi2_swiglu7_contiguous_fp8_1pass_kernel(
    x_ptr,
    out_q_ptr,
    out_s_ptr,
    rows,
    F,
    alpha,
    limit,
    FP8_MAX: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CUDA: tl.constexpr,
):
    """Single-pass fused SwiGLU7 + per-token rowwise FP8 e4m3fn quantization.

    One CTA owns one token row ``[0, F)`` completely in registers, eliminating
    the BF16 intermediate write + read (1.8x less HBM traffic, 1 launch).
    """
    row = tl.program_id(0).to(tl.int64)
    col_offs = tl.arange(0, BLOCK_N)
    mask = col_offs < F
    F64 = F.to(tl.int64)

    base_x = x_ptr + row * (2 * F64)
    gate = tl.load(base_x + col_offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(base_x + F64 + col_offs, mask=mask, other=0.0).to(tl.float32)

    gate = tl.minimum(gate, limit)
    up = tl.minimum(tl.maximum(up, -limit), limit)
    if CUDA:
        one = tl.full((BLOCK_N,), 1.0, tl.float32)
        sig = tl.div_rn(one, one + libdevice.exp(-alpha * gate))
    else:
        sig = tl.fdiv(1.0, 1.0 + tl.exp(-(alpha * gate)), ieee_rounding=True)
    y = tl.where(
        mask,
        (gate * sig * (up + 1.0)).to(x_ptr.dtype.element_ty).to(tl.float32),
        0.0,
    )

    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax, 1e-12) / FP8_MAX
    inv_scale = 1.0 / scale
    q = tl.minimum(tl.maximum(y * inv_scale, -FP8_MAX), FP8_MAX).to(
        out_q_ptr.dtype.element_ty
    )

    tl.store(out_q_ptr + row * F64 + col_offs, q, mask=mask)
    tl.store(out_s_ptr + row, scale)


@triton.jit(do_not_specialize=["rows", "F"])
def _magi2_swiglu7_contiguous_fp8_2pass_kernel(
    x_ptr,
    out_q_ptr,
    out_s_ptr,
    rows,
    F,
    alpha,
    limit,
    FP8_MAX: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CUDA: tl.constexpr,
):
    """Two-pass fallback for ``F`` wider than the single-pass register budget."""
    row = tl.program_id(0).to(tl.int64)
    F64 = F.to(tl.int64)
    base_x = x_ptr + row * (2 * F64)
    col_step = tl.arange(0, BLOCK_N)
    one = tl.full((BLOCK_N,), 1.0, tl.float32)

    amax = 0.0
    for col_base in range(0, F, BLOCK_N):
        cols = col_base + col_step
        mask = cols < F
        gate = tl.load(base_x + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(base_x + F64 + cols, mask=mask, other=0.0).to(tl.float32)
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
        if CUDA:
            sig = tl.div_rn(one, one + libdevice.exp(-alpha * gate))
        else:
            sig = tl.fdiv(1.0, 1.0 + tl.exp(-(alpha * gate)), ieee_rounding=True)
        y = tl.where(
            mask,
            (gate * sig * (up + 1.0)).to(x_ptr.dtype.element_ty).to(tl.float32),
            0.0,
        )
        amax = tl.maximum(amax, tl.max(tl.abs(y), axis=0))

    scale = tl.maximum(amax, 1e-12) / FP8_MAX
    inv_scale = 1.0 / scale
    base_q = out_q_ptr + row * F64
    for col_base in range(0, F, BLOCK_N):
        cols = col_base + col_step
        mask = cols < F
        gate = tl.load(base_x + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(base_x + F64 + cols, mask=mask, other=0.0).to(tl.float32)
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
        if CUDA:
            sig = tl.div_rn(one, one + libdevice.exp(-alpha * gate))
        else:
            sig = tl.fdiv(1.0, 1.0 + tl.exp(-(alpha * gate)), ieee_rounding=True)
        y = (gate * sig * (up + 1.0)).to(x_ptr.dtype.element_ty).to(tl.float32)
        q = tl.minimum(tl.maximum(y * inv_scale, -FP8_MAX), FP8_MAX).to(
            out_q_ptr.dtype.element_ty
        )
        tl.store(base_q + cols, q, mask=mask)
    tl.store(out_s_ptr + row, scale)


_FP8_E4M3_DTYPE = torch.float8_e4m3fn
_FP8_E4M3_MAX = float(torch.finfo(_FP8_E4M3_DTYPE).max)


def magi2_swiglu7_contiguous_fp8(
    x: torch.Tensor,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused clamped SwiGLU7 over contiguous halves ``[gate | up]`` + per-token
    rowwise FP8 e4m3fn quantization.

    Returns ``(out_q, out_s)`` where ``out_q`` has shape ``(*x.shape[:-1], F)``
    in ``float8_e4m3fn`` and ``out_s`` has shape ``(M, 1)`` in ``float32``.
    """
    if x.shape[-1] % 2 != 0:
        raise ValueError(f"Expected even last dimension, got {x.shape[-1]}")
    if not x.is_contiguous():
        x = x.contiguous()
    half = x.shape[-1] // 2
    out_shape = (*x.shape[:-1], half)
    rows = x.numel() // x.shape[-1] if half > 0 else 0
    out_q = torch.empty(out_shape, dtype=_FP8_E4M3_DTYPE, device=x.device)
    out_s = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    if rows == 0 or half == 0:
        return out_q, out_s

    is_cuda = torch.version.cuda is not None
    max_1pass = 8192 if is_cuda else 16384
    if half <= max_1pass:
        block_n = triton.next_power_of_2(half)
        num_warps = 8 if block_n >= 4096 else (4 if block_n >= 512 else 2)
        _magi2_swiglu7_contiguous_fp8_1pass_kernel[(rows,)](
            x,
            out_q,
            out_s,
            rows,
            half,
            float(alpha),
            float(limit),
            FP8_MAX=_FP8_E4M3_MAX,
            BLOCK_N=block_n,
            CUDA=is_cuda,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
    else:
        _magi2_swiglu7_contiguous_fp8_2pass_kernel[(rows,)](
            x,
            out_q,
            out_s,
            rows,
            half,
            float(alpha),
            float(limit),
            FP8_MAX=_FP8_E4M3_MAX,
            BLOCK_N=2048,
            CUDA=is_cuda,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out_q, out_s


__all__ = ["magi2_swiglu7_contiguous", "magi2_swiglu7_contiguous_fp8"]
