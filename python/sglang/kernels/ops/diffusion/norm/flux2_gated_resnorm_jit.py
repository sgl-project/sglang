from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


_HIDDEN = 6144
_ALIGNMENT = 32


def _aligned(tensor: torch.Tensor) -> bool:
    return tensor.data_ptr() % _ALIGNMENT == 0


def _row_bf16(
    tensor: torch.Tensor, device: torch.device, hidden: int
) -> torch.Tensor | None:
    if not (
        isinstance(tensor, torch.Tensor)
        and tensor.dtype == torch.bfloat16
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


def _can_defer_gated_residual(
    hidden: int,
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
) -> bool:
    if not (
        not torch.compiler.is_compiling()
        and residual.dtype == torch.bfloat16
        and residual.is_cuda
        and residual.dim() == 3
        and residual.shape[0] == 1
        and residual.shape[-1] == hidden
        and residual.numel() > 0
        and residual.is_contiguous()
        and _aligned(residual)
        and update.dtype == residual.dtype
        and update.device == residual.device
        and update.shape == residual.shape
        and update.is_contiguous()
        and _aligned(update)
        and current_arch().is_sm_at_least(10)
    ):
        return False
    return _row_bf16(gate, residual.device, hidden) is not None


def can_defer_flux2_gated_residual(
    residual: torch.Tensor, update: torch.Tensor, gate: torch.Tensor
) -> bool:
    return _can_defer_gated_residual(_HIDDEN, residual, update, gate)


def can_use_flux2_gated_resnorm(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    hidden: int = _HIDDEN,
) -> bool:
    return (
        hidden in (2048, _HIDDEN)
        and _can_defer_gated_residual(hidden, residual, update, gate)
        and all(
            _row_bf16(tensor, residual.device, hidden) is not None
            for tensor in (scale, shift)
        )
    )


@cache_once
def _module(hidden: int) -> Module:
    return load_jit(
        f"flux2_gated_resnorm_{hidden}",
        cuda_files=["diffusion/flux2_gated_resnorm.cuh"],
        cuda_wrappers=[("run", f"flux2_gated_resnorm::Kernel<{hidden}>::run")],
    )


def flux2_gated_resnorm_raw(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    hidden = residual.shape[-1]
    output = torch.empty_like(residual)
    residual_out = torch.empty_like(residual)
    _module(hidden).run(
        output.view(-1, hidden),
        residual_out.view(-1, hidden),
        residual.view(-1, hidden),
        update.view(-1, hidden),
        _row_bf16(gate, residual.device, hidden),
        _row_bf16(scale, residual.device, hidden),
        _row_bf16(shift, residual.device, hidden),
        float(eps),
    )
    return output, residual_out


__all__ = [
    "can_defer_flux2_gated_residual",
    "can_use_flux2_gated_resnorm",
    "flux2_gated_resnorm_raw",
]
