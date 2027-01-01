from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


_HIDDEN = 6144
_SUPPORTED_HIDDENS = (3072, 6144)
_ALIGNMENT = 32
_WARMED_HIDDENS: set[int] = set()


def _aligned(tensor: torch.Tensor) -> bool:
    return tensor.data_ptr() % _ALIGNMENT == 0


def _row_bf16(
    tensor: torch.Tensor, device: torch.device, hidden: int = _HIDDEN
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


def can_defer_flux2_gated_residual(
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
        and residual.shape[-1] in _SUPPORTED_HIDDENS
        and residual.numel() > 0
        and residual.is_contiguous()
        and _aligned(residual)
        and update.dtype == residual.dtype
        and update.device == residual.device
        and update.shape == residual.shape
        and update.is_contiguous()
        and _aligned(update)
        and current_arch().is_sm_at_least(9)
    ):
        return False
    hidden = residual.shape[-1]
    if torch.cuda.is_current_stream_capturing() and hidden not in _WARMED_HIDDENS:
        return False
    return _row_bf16(gate, residual.device, hidden) is not None


def can_use_flux2_gated_resnorm(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> bool:
    if not can_defer_flux2_gated_residual(residual, update, gate):
        return False
    hidden = residual.shape[-1]
    return all(
        _row_bf16(tensor, residual.device, hidden) is not None
        for tensor in (scale, shift)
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
    if not torch.cuda.is_current_stream_capturing():
        _WARMED_HIDDENS.add(hidden)
    return output, residual_out


def try_anima_gated_resnorm(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Check native BF16 tensor metadata and launch once for the 2048-wide Anima block."""
    if not (
        residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.ndim == 3
        and residual.shape[0] == 1
        and residual.shape[-1] == 2048
        and residual.shape[1] > 0
    ):
        return None
    output = torch.empty_like(residual)
    residual_out = torch.empty_like(residual)
    if _module(2048).run(
        output, residual_out, residual, update, gate, scale, shift, eps
    ):
        return output, residual_out
    return None


_QWEN21_HIDDEN = 4096
_VEC_ALIGNMENT = 8
_MAX_GRID_Y = 65535


def _is_scale_only_mod_tensor(
    tensor: torch.Tensor,
    batch: int,
    device: torch.device,
    hidden: int,
) -> bool:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.dtype == torch.bfloat16
        and tensor.is_cuda
        and tensor.device == device
        and tensor.ndim == 3
        and tensor.shape == (batch, 1, hidden)
        and tensor.stride(-1) == 1
        and tensor.data_ptr() % _VEC_ALIGNMENT == 0
        and (
            batch == 1
            or (tensor.stride(0) * tensor.element_size()) % _VEC_ALIGNMENT == 0
        )
    )


def can_defer_qwen21_gated_residual(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
) -> bool:
    return (
        not torch.compiler.is_compiling()
        and isinstance(residual, torch.Tensor)
        and isinstance(update, torch.Tensor)
        and residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.ndim == 3
        and residual.shape[-1] == _QWEN21_HIDDEN
        and 0 < residual.shape[0] <= _MAX_GRID_Y
        and residual.shape[1] > 0
        and residual.is_contiguous()
        and residual.data_ptr() % _VEC_ALIGNMENT == 0
        and update.dtype == residual.dtype
        and update.device == residual.device
        and update.shape == residual.shape
        and update.is_contiguous()
        and update.data_ptr() % _VEC_ALIGNMENT == 0
        and _is_scale_only_mod_tensor(
            gate, residual.shape[0], residual.device, _QWEN21_HIDDEN
        )
    )


def can_use_qwen21_gated_resnorm(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
) -> bool:
    return can_defer_qwen21_gated_residual(
        residual, update, gate
    ) and _is_scale_only_mod_tensor(
        scale, residual.shape[0], residual.device, _QWEN21_HIDDEN
    )


@cache_once
def _scale_only_module(hidden: int) -> Module:
    return load_jit(
        f"flux2_gated_resnorm_scale_only_{hidden}",
        cuda_files=["diffusion/flux2_gated_resnorm.cuh"],
        cuda_wrappers=[
            (
                "run_with_residual",
                f"flux2_gated_resnorm::ScaleOnlyKernel<{hidden}>::run_with_residual",
            ),
            (
                "run_output_only",
                f"flux2_gated_resnorm::ScaleOnlyKernel<{hidden}>::run_output_only",
            ),
        ],
    )


def qwen21_gated_resnorm_raw(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    output = torch.empty_like(residual)
    residual_out = torch.empty_like(residual)
    _scale_only_module(_QWEN21_HIDDEN).run_with_residual(
        output,
        residual_out,
        residual,
        update,
        gate,
        scale,
        float(eps),
    )
    return output, residual_out


def qwen21_gated_resnorm_output_only_raw(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    output = torch.empty_like(residual)
    _scale_only_module(_QWEN21_HIDDEN).run_output_only(
        output,
        residual,
        update,
        gate,
        scale,
        float(eps),
    )
    return output


__all__ = [
    "can_defer_flux2_gated_residual",
    "can_defer_qwen21_gated_residual",
    "can_use_flux2_gated_resnorm",
    "can_use_qwen21_gated_resnorm",
    "flux2_gated_resnorm_raw",
    "qwen21_gated_resnorm_output_only_raw",
    "qwen21_gated_resnorm_raw",
    "try_anima_gated_resnorm",
]
