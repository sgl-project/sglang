from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_HIDDEN = (2048, 4096)


@cache_once
def _module(hidden: int) -> Module:
    if hidden not in _SUPPORTED_HIDDEN:
        raise ValueError(
            f"ltx2_resnorm_fusions supports hidden in {_SUPPORTED_HIDDEN}, got {hidden}"
        )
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
    mod = _module(residual.shape[-1])
    res_out = torch.empty_like(residual)
    norm_out = torch.empty_like(residual)
    mod.run_gated_resnorm(res_out, norm_out, residual, update, gate, eps)
    return res_out, norm_out


def ltx2_gated_resnorm_modulate(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    mod = _module(residual.shape[-1])
    res_out = torch.empty_like(residual)
    mod_out = torch.empty_like(residual)
    mod.run_gated_resnorm_mod(
        res_out, mod_out, residual, update, gate, scale, shift, eps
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
    mod = _module(residual.shape[-1])
    res_out = torch.empty_like(residual)
    mod1_out = torch.empty_like(residual)
    mod2_out = torch.empty_like(residual)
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
            eps,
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
            eps,
        )
    return res_out, mod1_out, mod2_out


__all__ = [
    "ltx2_gated_resnorm",
    "ltx2_gated_resnorm_modulate",
    "ltx2_res_rmsnorm_dual_modulate",
]
