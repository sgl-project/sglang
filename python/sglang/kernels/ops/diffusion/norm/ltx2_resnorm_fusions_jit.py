from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_HIDDEN = (2048, 4096)
_ALIGNMENT = 16
_VEC_ELEMS = 8


def _aligned(tensor: torch.Tensor) -> bool:
    return tensor.data_ptr() % _ALIGNMENT == 0


def _valid_activation(x: torch.Tensor) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and x.shape[0] > 0
        and x.shape[1] > 0
        and x.shape[2] in _SUPPORTED_HIDDEN
        and x.is_contiguous()
        and _aligned(x)
    )


def _valid_mod_row(
    tensor: torch.Tensor,
    batch: int,
    tokens: int,
    hidden: int,
    device: torch.device,
) -> bool:
    if not (
        isinstance(tensor, torch.Tensor)
        and tensor.is_cuda
        and tensor.device == device
        and tensor.dtype == torch.bfloat16
        and tensor.ndim == 3
        and tensor.shape[0] == batch
        and tensor.shape[1] in (1, tokens)
        and tensor.shape[2] == hidden
        and tensor.stride(-1) == 1
        and _aligned(tensor)
    ):
        return False
    b_stride = 0 if batch == 1 else tensor.stride(0)
    t_stride = 0 if tensor.shape[1] == 1 else tensor.stride(1)
    return (b_stride % _VEC_ELEMS) == 0 and (t_stride % _VEC_ELEMS) == 0


def _can_use_base(
    residual: torch.Tensor,
    update: torch.Tensor,
    *mod_tensors: torch.Tensor,
) -> bool:
    if torch.compiler.is_compiling() or current_arch().cuda is None:
        return False
    if not (
        _valid_activation(residual)
        and _valid_activation(update)
        and update.device == residual.device
        and update.shape == residual.shape
    ):
        return False
    batch, tokens, hidden = residual.shape
    device = residual.device
    return all(_valid_mod_row(t, batch, tokens, hidden, device) for t in mod_tensors)


def can_use_ltx2_gated_resnorm(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
) -> bool:
    return _can_use_base(residual, update, gate)


def can_use_ltx2_gated_resnorm_modulate(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> bool:
    return _can_use_base(residual, update, gate, scale, shift)


def can_use_ltx2_res_rmsnorm_dual_modulate(
    residual: torch.Tensor,
    update: torch.Tensor,
    scale1: torch.Tensor,
    shift1: torch.Tensor,
    scale2: torch.Tensor,
    shift2: torch.Tensor,
    gate: torch.Tensor | None = None,
) -> bool:
    if gate is None:
        return _can_use_base(residual, update, scale1, shift1, scale2, shift2)
    return _can_use_base(residual, update, gate, scale1, shift1, scale2, shift2)


@cache_once
def _module(hidden: int) -> Module:
    return load_jit(
        f"ltx2_resnorm_fusions_{hidden}",
        cuda_files=["diffusion/ltx2_resnorm_fusions.cuh"],
        cuda_wrappers=[
            (
                "run_gated_resnorm",
                f"ltx2_resnorm_fusions::Kernel<{hidden}>::run_gated_resnorm",
            ),
            (
                "run_gated_resnorm_mod",
                f"ltx2_resnorm_fusions::Kernel<{hidden}>::run_gated_resnorm_mod",
            ),
            (
                "run_add_resnorm_dual_mod",
                f"ltx2_resnorm_fusions::Kernel<{hidden}>::run_add_resnorm_dual_mod",
            ),
            (
                "run_gated_resnorm_dual_mod",
                f"ltx2_resnorm_fusions::Kernel<{hidden}>::run_gated_resnorm_dual_mod",
            ),
        ],
    )


def ltx2_gated_resnorm(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    res_out = torch.empty_like(residual)
    norm_out = torch.empty_like(residual)
    _module(int(residual.shape[-1])).run_gated_resnorm(
        res_out, norm_out, residual, update, gate, float(eps)
    )
    return res_out, norm_out


def ltx2_gated_resnorm_modulate(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    res_out = torch.empty_like(residual)
    mod_out = torch.empty_like(residual)
    _module(int(residual.shape[-1])).run_gated_resnorm_mod(
        res_out, mod_out, residual, update, gate, scale, shift, float(eps)
    )
    return res_out, mod_out


def ltx2_res_rmsnorm_dual_modulate(
    residual: torch.Tensor,
    update: torch.Tensor,
    scale1: torch.Tensor,
    shift1: torch.Tensor,
    scale2: torch.Tensor,
    shift2: torch.Tensor,
    eps: float,
    gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    res_out = torch.empty_like(residual)
    mod1_out = torch.empty_like(residual)
    mod2_out = torch.empty_like(residual)
    mod = _module(int(residual.shape[-1]))
    if gate is None:
        mod.run_add_resnorm_dual_mod(
            res_out,
            mod1_out,
            mod2_out,
            residual,
            update,
            scale1,
            shift1,
            scale2,
            shift2,
            float(eps),
        )
    else:
        mod.run_gated_resnorm_dual_mod(
            res_out,
            mod1_out,
            mod2_out,
            residual,
            update,
            gate,
            scale1,
            shift1,
            scale2,
            shift2,
            float(eps),
        )
    return res_out, mod1_out, mod2_out
