# SPDX-License-Identifier: Apache-2.0
"""Bit-exact CUDA JIT fused gated residual + LayerNorm + adaLN modulate (D=3072)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_HIDDEN = (3072,)
_ALIGNMENT = 16
_MODULE_READY: set[int] = set()


def _aligned(tensor: torch.Tensor) -> bool:
    return tensor.data_ptr() % _ALIGNMENT == 0


def _row_bf16(
    tensor: torch.Tensor, device: torch.device, hidden: int
) -> torch.Tensor | None:
    if not (
        isinstance(tensor, torch.Tensor)
        and tensor.dtype is torch.bfloat16
        and tensor.is_cuda
        and tensor.device == device
        and tensor.stride(-1) == 1
    ):
        return None
    if tensor.shape == (hidden,):
        row = tensor
    elif tensor.shape in ((1, hidden), (1, 1, hidden)):
        row = tensor.reshape(hidden)
    else:
        return None
    return row if _aligned(row) else None


@cache_once
def _module(hidden: int) -> Module:
    mod = load_jit(
        f"longcat_gated_resnorm_{hidden}",
        cuda_files=["diffusion/longcat_gated_resnorm.cuh"],
        cuda_wrappers=[("run", f"longcat_gated_resnorm::Kernel<{hidden}>::run")],
    )
    _MODULE_READY.add(hidden)
    return mod


def warmup_longcat_gated_resnorm(hidden: int = 3072) -> bool:
    """Compile and cache the JIT kernel ahead of CUDA Graph capture."""
    if (
        hidden not in _SUPPORTED_HIDDEN
        or not torch.cuda.is_available()
        or torch.version.hip is not None
        or not current_arch().is_sm_at_least(9)
    ):
        return False
    try:
        _module(hidden)
    except Exception:
        return False
    return hidden in _MODULE_READY


def can_use_longcat_gated_resnorm(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> bool:
    if not (
        not torch.compiler.is_compiling()
        and torch.version.hip is None
        and residual.is_cuda
        and residual.dtype is torch.bfloat16
        and residual.dim() == 3
        and residual.shape[0] == 1
        and residual.shape[-1] in _SUPPORTED_HIDDEN
        and residual.numel() > 0
        and residual.is_contiguous()
        and _aligned(residual)
        and update.dtype is residual.dtype
        and update.device == residual.device
        and update.shape == residual.shape
        and update.is_contiguous()
        and _aligned(update)
        and current_arch().is_sm_at_least(9)
    ):
        return False
    hidden = residual.shape[-1]
    if torch.cuda.is_current_stream_capturing() and hidden not in _MODULE_READY:
        return False
    return all(
        _row_bf16(t, residual.device, hidden) is not None for t in (gate, scale, shift)
    )


def longcat_gated_resnorm_raw(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
    *,
    write_residual: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    hidden = residual.shape[-1]
    rows = residual.shape[0] * residual.shape[1]
    out = torch.empty_like(residual)
    res_out = torch.empty_like(residual) if write_residual else out
    _module(hidden).run(
        out.view(rows, hidden),
        res_out.view(rows, hidden),
        residual.view(rows, hidden),
        update.view(rows, hidden),
        gate.reshape(hidden),
        scale.reshape(hidden),
        shift.reshape(hidden),
        float(eps),
        bool(write_residual),
    )
    return out, (res_out if write_residual else None)
