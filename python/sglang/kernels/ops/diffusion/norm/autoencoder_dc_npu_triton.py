# SPDX-License-Identifier: Apache-2.0
"""Fused Triton NCHW kernels for ``AutoencoderDC`` (SANA / SANA 1.5) on Ascend NPU.

Provides:
- ``autoencoder_dc_rmsnorm_npu``: UB-budgeted 1-pass (``C <= 512``) and 2-pass
  tiled-C (``C > 512``) NCHW channel RMSNorm with optional affine weight/bias,
  fused SiLU/ReLU activation, and fused residual add, eliminating the
  ``movedim(1, -1) -> RMSNorm -> movedim(-1, 1)`` layout copies.
- ``autoencoder_dc_glu_silu_mul_npu``: Fused NCHW ``chunk(2, dim=1)`` +
  ``val * SiLU(gate)`` for ``GLUMBConv``.

Both kernels use ``int64`` pointer offsets and 65535 grid chunking. Because
fp32 reduction and fused sigmoid arithmetic are not bitwise-identical to the
unfused aten chain, callers must keep them behind a quality gate.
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
_GLU_BLOCK_N = 1024


def _is_plain_npu_format(x: torch.Tensor) -> bool:
    if torch_npu is None:
        return False
    return int(torch_npu.get_npu_format(x)) in _PLAIN_NPU_FORMATS


def is_ascend_950_device(device: torch.device) -> bool:
    """Return True when ``device`` is an Ascend 950 (A5) series NPU."""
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
    budget = (32768, 32) if is_ascend_950_device(device) else (8192, 16)
    _NPU_UB_BUDGET_CACHE[idx] = budget
    return budget


@triton.jit
def _npu_dc_rmsnorm_1pass_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    hw,
    p_offset,
    EPS: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RES: tl.constexpr,
    ACT_TYPE: tl.constexpr,  # 0=none, 1=silu, 2=relu
):
    zero64 = tl.full((), 0, tl.int64)
    pid_p = tl.program_id(0)
    pid_b = tl.program_id(1)
    c = tl.arange(0, BLOCK_C)
    p = p_offset + pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    c_mask = c < C
    p_mask = p < hw
    mask = c_mask[:, None] & p_mask[None, :]
    hw64 = zero64 + hw
    base = (zero64 + pid_b) * C * hw64
    offs = base + (zero64 + c[:, None]) * hw64 + p[None, :]

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / C
    inv_rms = tl.rsqrt(mean_sq + EPS)
    y = x * inv_rms[None, :]
    if HAS_WEIGHT:
        w = tl.load(w_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
        y = y * w[:, None]
    if HAS_BIAS:
        b = tl.load(b_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
        y = y + b[:, None]
    if ACT_TYPE == 1:
        y = y * tl.sigmoid(y)
    elif ACT_TYPE == 2:
        y = tl.maximum(y, 0.0)
    if HAS_RES:
        r = tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = y + r
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _npu_dc_rmsnorm_2pass_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    hw,
    p_offset,
    EPS: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RES: tl.constexpr,
    ACT_TYPE: tl.constexpr,  # 0=none, 1=silu, 2=relu
):
    zero64 = tl.full((), 0, tl.int64)
    pid_p = tl.program_id(0)
    pid_b = tl.program_id(1)
    p = p_offset + pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    p_mask = p < hw
    hw64 = zero64 + hw
    base = (zero64 + pid_b) * C * hw64

    sum_sq = tl.zeros((BLOCK_P,), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        mask = (c[:, None] < C) & p_mask[None, :]
        offs = base + (zero64 + c[:, None]) * hw64 + p[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sum_sq += tl.sum(x * x, axis=0)

    inv_rms = tl.rsqrt(sum_sq / C + EPS)
    for c0 in range(0, C, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        c_mask = c < C
        mask = c_mask[:, None] & p_mask[None, :]
        offs = base + (zero64 + c[:, None]) * hw64 + p[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = x * inv_rms[None, :]
        if HAS_WEIGHT:
            w = tl.load(w_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
            y = y * w[:, None]
        if HAS_BIAS:
            b = tl.load(b_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
            y = y + b[:, None]
        if ACT_TYPE == 1:
            y = y * tl.sigmoid(y)
        elif ACT_TYPE == 2:
            y = tl.maximum(y, 0.0)
        if HAS_RES:
            r = tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = y + r
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _npu_dc_glu_silu_mul_kernel(
    x_ptr,
    out_ptr,
    half_elems,
    elem_offset,
    BLOCK_N: tl.constexpr,
):
    zero64 = tl.full((), 0, tl.int64)
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)
    idx = elem_offset + pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < half_elems
    half64 = zero64 + half_elems
    in_base = (zero64 + pid_b) * (2 * half64)
    out_base = (zero64 + pid_b) * half64
    idx64 = zero64 + idx

    v = tl.load(x_ptr + in_base + idx64, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(x_ptr + in_base + half64 + idx64, mask=mask, other=0.0).to(tl.float32)
    y = v * (g * tl.sigmoid(g))
    tl.store(out_ptr + out_base + idx64, y.to(out_ptr.dtype.element_ty), mask=mask)


def can_use_autoencoder_dc_rmsnorm_npu(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> bool:
    """Fast runtime eligibility predicate for NCHW RMSNorm on Ascend NPU."""
    if (
        torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("npu")
        or x.ndim != 4
        or x.shape[1] <= 0
        or x.numel() <= 0
        or x.dtype not in _SUPPORTED_DTYPES
        or x.device.type != "npu"
        or not _is_plain_npu_format(x)
    ):
        return False
    if weight is not None and (weight.device != x.device or weight.dtype != x.dtype):
        return False
    if bias is not None and (bias.device != x.device or bias.dtype != x.dtype):
        return False
    if residual is not None and (
        residual.shape != x.shape
        or residual.device != x.device
        or residual.dtype != x.dtype
        or not _is_plain_npu_format(residual)
    ):
        return False
    return True


def autoencoder_dc_rmsnorm_npu(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    eps: float = 1e-5,
    residual: torch.Tensor | None = None,
    act_type: int = 0,
    inplace: bool = False,
) -> torch.Tensor:
    """Fused NCHW ``RMSNorm`` (+ optional SiLU/ReLU + residual) on Ascend NPU."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D NCHW tensor, got {x.ndim}D")
    if act_type not in (0, 1, 2):
        raise ValueError(f"Expected act_type in (0, 1, 2), got {act_type}")
    b, c, h, w = x.shape
    if c <= 0 or x.numel() <= 0:
        raise ValueError(f"Expected non-empty tensor with C > 0, got shape {x.shape}")
    if weight is not None:
        if weight.device != x.device:
            raise ValueError(f"Expected weight on {x.device}, got {weight.device}")
        if weight.numel() != c:
            raise ValueError(f"Expected weight with {c} elements, got {weight.numel()}")
    if bias is not None:
        if bias.device != x.device:
            raise ValueError(f"Expected bias on {x.device}, got {bias.device}")
        if bias.numel() != c:
            raise ValueError(f"Expected bias with {c} elements, got {bias.numel()}")
    if residual is not None:
        if residual.shape != x.shape:
            raise ValueError(f"Expected residual shape {x.shape}, got {residual.shape}")
        if residual.device != x.device:
            raise ValueError(f"Expected residual on {x.device}, got {residual.device}")

    x_c = x if x.is_contiguous() else x.contiguous()
    res_c = (
        (residual if residual.is_contiguous() else residual.contiguous())
        if residual is not None
        else x_c
    )
    out = x_c if (inplace and x_c.data_ptr() == x.data_ptr()) else torch.empty_like(x_c)
    hw = h * w
    w_1d = weight.reshape(-1).contiguous() if weight is not None else x_c
    b_1d = bias.reshape(-1).contiguous() if bias is not None else x_c

    elem_budget, min_bp = _npu_ub_budget(x.device)
    if x.dtype == torch.float32:
        elem_budget //= 2
    if c <= 512:
        bc = triton.next_power_of_2(c)
        bp = max(min_bp, min(256, elem_budget // bc))
        bp = 1 << (bp.bit_length() - 1)
        kernel = _npu_dc_rmsnorm_1pass_kernel
    else:
        bc = 256
        bp = 32 if elem_budget >= 32768 else 16
        kernel = _npu_dc_rmsnorm_2pass_kernel

    max_blocks_x = max(1, _MAX_NPU_GRID // max(1, b))
    max_p_chunk = max_blocks_x * bp
    for p_off in range(0, hw, max_p_chunk):
        rem = min(hw - p_off, max_p_chunk)
        grid_x = triton.cdiv(rem, bp)
        kernel[(grid_x, b)](
            x_c,
            res_c,
            w_1d,
            b_1d,
            out,
            hw,
            p_off,
            EPS=float(eps),
            C=c,
            BLOCK_C=bc,
            BLOCK_P=bp,
            HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None,
            HAS_RES=residual is not None,
            ACT_TYPE=act_type,
        )
    return out


def can_use_autoencoder_dc_glu_silu_mul_npu(x: torch.Tensor) -> bool:
    """Fast runtime eligibility predicate for NCHW ``chunk + SiLU * val`` on NPU."""
    return (
        not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not torch.is_autocast_enabled("npu")
        and x.ndim == 4
        and x.shape[1] > 0
        and x.shape[1] % 2 == 0
        and x.numel() > 0
        and x.dtype in _SUPPORTED_DTYPES
        and x.device.type == "npu"
        and _is_plain_npu_format(x)
    )


def autoencoder_dc_glu_silu_mul_npu(x: torch.Tensor) -> torch.Tensor:
    """Fused NCHW ``v, g = x.chunk(2, dim=1); return v * F.silu(g)`` on Ascend NPU."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D NCHW tensor, got {x.ndim}D")
    b, c2, h, w = x.shape
    if c2 <= 0 or c2 % 2 != 0:
        raise ValueError(f"Expected positive even channel count, got {c2}")
    if x.numel() <= 0:
        raise ValueError(f"Expected non-empty tensor, got shape {x.shape}")

    half_c = c2 // 2
    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty((b, half_c, h, w), dtype=x_c.dtype, device=x_c.device)
    half_elems = half_c * h * w

    max_blocks_x = max(1, _MAX_NPU_GRID // max(1, b))
    max_elem_chunk = max_blocks_x * _GLU_BLOCK_N
    for elem_off in range(0, half_elems, max_elem_chunk):
        rem = min(half_elems - elem_off, max_elem_chunk)
        grid_x = triton.cdiv(rem, _GLU_BLOCK_N)
        _npu_dc_glu_silu_mul_kernel[(grid_x, b)](
            x_c,
            out,
            half_elems,
            elem_off,
            BLOCK_N=_GLU_BLOCK_N,
        )
    return out


__all__ = [
    "autoencoder_dc_glu_silu_mul_npu",
    "autoencoder_dc_rmsnorm_npu",
    "can_use_autoencoder_dc_glu_silu_mul_npu",
    "can_use_autoencoder_dc_rmsnorm_npu",
    "is_ascend_950_device",
]
