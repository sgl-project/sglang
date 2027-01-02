# SPDX-License-Identifier: Apache-2.0
"""Persistent 2-pass Ascend NPU Triton kernel for width-4096 residual add + RMSNorm.

Used across all 36 layers (72 call sites per decode) of the Hy-Nomas 8B PixelUMM
decoder. Computes ``res = x + delta`` (bit-exact in ``x.dtype``) and Qwen3-style
cast-before-weight RMSNorm ``weight * (res.float() * rsqrt(mean(res^2) + eps)).to(dtype)``
in a single persistent 2-pass UB-tiled kernel (``BLOCK_C = 2048``), fitting inside
Ascend 910B4's 192 KiB UB while scaling to Ascend 950PR vector cores.

Because FP32 sum-of-squares reduction order on Ascend vector cores can differ
from ATen by up to 1 ULP, callers gate this op under the VAE lossless fast-path
gate and disable it when ``SGLANG_ENABLE_DETERMINISTIC_INFERENCE`` is set.
"""

from __future__ import annotations

import math

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

try:
    import torch_npu
except ImportError:  # pragma: no cover - optional on non-NPU hosts
    torch_npu = None

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional on non-Triton hosts
    triton = None
    tl = None

_ACL_PLAIN_ND_FORMATS = frozenset({0, 2, 30})
_PLAIN_TENSORS = (torch.Tensor, torch.nn.Parameter)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_DIM = 4096
_BLOCK_C = 2048
_MAX_GRID = 65535

_NPU_TRITON_READY = False
_NUM_VECTORCORE_CACHE: dict[int, int] = {}
_WARMED_SPECS: set[tuple] = set()


def _has_ascend_triton() -> bool:
    """Return True iff Triton's active driver targets Ascend NPU (positive-only cache)."""
    global _NPU_TRITON_READY
    if _NPU_TRITON_READY:
        return True
    if triton is None or torch_npu is None or not torch.npu.is_available():
        return False
    try:
        target = triton.runtime.driver.active.get_current_target()
        if target.backend == "npu":
            _NPU_TRITON_READY = True
            return True
    except Exception:
        return False
    return False


def _resolve_device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return int(torch.npu.current_device())


def _get_num_vectorcore(dev_idx: int) -> int:
    cached = _NUM_VECTORCORE_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(dev_idx)
        nvc = int(props["num_vectorcore"])
        if nvc > 0:
            _NUM_VECTORCORE_CACHE[dev_idx] = nvc
            return nvc
    except Exception:
        pass
    return 40


def _valid_eps(eps: float) -> bool:
    return (
        isinstance(eps, (int, float))
        and not isinstance(eps, bool)
        and math.isfinite(eps)
        and eps > 0.0
    )


def _is_plain_npu_tensor(
    t: torch.Tensor,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> bool:
    if type(t) not in _PLAIN_TENSORS:
        return False
    if t.device.type != "npu":
        return False
    if device is not None and t.device != device:
        return False
    if dtype is not None and t.dtype != dtype:
        return False
    if torch.is_grad_enabled() and t.requires_grad:
        return False
    if t.is_neg() or t.is_conj():
        return False
    if torch_npu is None or torch_npu.get_npu_format(t) not in _ACL_PLAIN_ND_FORMATS:
        return False
    return True


def _spec_key(
    dev_idx: int,
    x: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
) -> tuple:
    return (
        dev_idx,
        x.dtype,
        (x.data_ptr() % 16) == 0,
        (delta.data_ptr() % 16) == 0,
        (weight.data_ptr() % 16) == 0,
    )


if triton is not None:

    @triton.jit(do_not_specialize=["n_rows", "num_programs"])
    def _residual_add_rmsnorm_4096_npu_kernel(
        norm_out_ptr,
        res_out_ptr,
        x_ptr,
        delta_ptr,
        w_ptr,
        n_rows,
        eps,
        num_programs,
        DIM: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid = zero64 + tl.program_id(0)
        n_progs = zero64 + num_programs
        m64 = zero64 + n_rows
        act_dtype = x_ptr.dtype.element_ty
        offs_c = tl.arange(0, BLOCK_C)
        num_tiles: tl.constexpr = DIM // BLOCK_C
        inv_dim = 1.0 / DIM

        row = pid
        while row < m64:
            row_base = row * DIM
            sum_sq = 0.0
            for ti in tl.static_range(num_tiles):
                col = ti * BLOCK_C + offs_c
                x_val = tl.load(x_ptr + row_base + col).to(tl.float32)
                d_val = tl.load(delta_ptr + row_base + col).to(tl.float32)
                res = (x_val + d_val).to(act_dtype)
                tl.store(res_out_ptr + row_base + col, res)
                rf = res.to(tl.float32)
                sum_sq += tl.sum(rf * rf, axis=0)

            rstd = tl.rsqrt(sum_sq * inv_dim + eps)
            for ti in tl.static_range(num_tiles):
                col = ti * BLOCK_C + offs_c
                rf = tl.load(res_out_ptr + row_base + col).to(tl.float32)
                w = tl.load(w_ptr + col).to(tl.float32)
                normed = (rf * rstd).to(act_dtype).to(tl.float32)
                out = (normed * w).to(act_dtype)
                tl.store(norm_out_ptr + row_base + col, out)

            row += n_progs


def can_use_residual_add_rmsnorm_4096_npu(
    x: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> bool:
    if torch.compiler.is_compiling() or _get_current_dispatch_mode() is not None:
        return False
    if not _valid_eps(eps) or not _has_ascend_triton():
        return False
    if (
        type(x) not in _PLAIN_TENSORS
        or x.device.type != "npu"
        or x.dtype not in _SUPPORTED_DTYPES
        or x.ndim < 2
        or x.shape[-1] != _DIM
        or x.numel() == 0
        or not x.is_contiguous()
    ):
        return False
    if not _is_plain_npu_tensor(x):
        return False
    device, dtype = x.device, x.dtype
    if not (
        type(delta) in _PLAIN_TENSORS
        and delta.shape == x.shape
        and delta.is_contiguous()
        and _is_plain_npu_tensor(delta, device=device, dtype=dtype)
    ):
        return False
    if not (
        type(weight) in _PLAIN_TENSORS
        and weight.ndim == 1
        and weight.shape == (_DIM,)
        and weight.is_contiguous()
        and _is_plain_npu_tensor(weight, device=device, dtype=dtype)
    ):
        return False
    dev_idx = _resolve_device_index(device)
    key = _spec_key(dev_idx, x, delta, weight)
    if key not in _WARMED_SPECS:
        with torch.npu.device(dev_idx):
            if torch.npu.is_current_stream_capturing():
                return False
    return True


def residual_add_rmsnorm_4096_npu(
    x: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(x + delta, RMSNorm(x + delta))`` for width-4096 tensors on Ascend NPU."""
    if not can_use_residual_add_rmsnorm_4096_npu(x, delta, weight, eps=eps):
        raise ValueError(
            "Unsupported inputs for Ascend NPU residual_add_rmsnorm_4096_npu"
        )
    rows = x.numel() // _DIM
    dev_idx = _resolve_device_index(x.device)
    nvc = _get_num_vectorcore(dev_idx)
    grid = min(nvc, rows, _MAX_GRID)

    res_out = torch.empty_like(x)
    norm_out = torch.empty_like(x)
    with torch.npu.device(dev_idx):
        _residual_add_rmsnorm_4096_npu_kernel[(grid,)](
            norm_out,
            res_out,
            x,
            delta,
            weight,
            rows,
            float(eps),
            grid,
            DIM=_DIM,
            BLOCK_C=_BLOCK_C,
        )

    _WARMED_SPECS.add(_spec_key(dev_idx, x, delta, weight))
    return res_out, norm_out
