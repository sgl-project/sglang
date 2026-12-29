from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


_ANIMA_HIDDEN = 2048
_QWEN21_HIDDEN = 4096
_FLUX2_HIDDEN = 6144


@cache_once
def _module(hidden: int) -> Module:
    if not current_arch().is_sm_at_least(8):
        raise RuntimeError("flux2_gated_resnorm requires CUDA SM80+")
    return load_jit(
        f"flux2_gated_resnorm_{hidden}",
        cuda_files=["diffusion/flux2_gated_resnorm.cuh"],
        cuda_wrappers=[("run", f"flux2_gated_resnorm::Kernel<{hidden}>::run")],
    )


@cache_once
def _scale_only_module(hidden: int) -> Module:
    if not current_arch().is_sm_at_least(8):
        raise RuntimeError("flux2_gated_resnorm requires CUDA SM80+")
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


def flux2_gated_resnorm_raw(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse BF16 gated residual + LayerNorm + adaLN modulation for D=6144 (B=1)."""
    output = torch.empty_like(residual)
    residual_out = torch.empty_like(residual)
    _module(_FLUX2_HIDDEN).run(
        output, residual_out, residual, update, gate, scale, shift, eps
    )
    return output, residual_out


def anima_gated_resnorm(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse BF16 gated residual + LayerNorm + adaLN modulation for D=2048 (B=1)."""
    output = torch.empty_like(residual)
    residual_out = torch.empty_like(residual)
    _module(_ANIMA_HIDDEN).run(
        output, residual_out, residual, update, gate, scale, shift, eps
    )
    return output, residual_out


def qwen21_gated_resnorm_raw(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse BF16 gated residual + LayerNorm + scale-only modulation for D=4096."""
    output = torch.empty_like(residual)
    residual_out = torch.empty_like(residual)
    _scale_only_module(_QWEN21_HIDDEN).run_with_residual(
        output, residual_out, residual, update, gate, scale, eps
    )
    return output, residual_out


def qwen21_gated_resnorm_output_only_raw(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fuse BF16 gated residual + LayerNorm + scale-only modulation (output only) for D=4096."""
    output = torch.empty_like(residual)
    _scale_only_module(_QWEN21_HIDDEN).run_output_only(
        output, residual, update, gate, scale, eps
    )
    return output


__all__ = [
    "anima_gated_resnorm",
    "flux2_gated_resnorm_raw",
    "qwen21_gated_resnorm_output_only_raw",
    "qwen21_gated_resnorm_raw",
]
