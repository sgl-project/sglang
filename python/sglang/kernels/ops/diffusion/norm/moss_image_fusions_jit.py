# SPDX-License-Identifier: Apache-2.0
"""Bit-exact CUDA JIT fusions for MOSSImage (D=3072 gated resnorm + head_dim=128 QK-RoPE)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HIDDEN = 3072


@cache_once
def _module() -> Module:
    return load_jit(
        "moss_image_fusions_3072",
        cuda_files=["diffusion/moss_image_fusions.cuh"],
        cuda_wrappers=[
            (
                "run_gated_resnorm",
                f"moss_image_fusions::ResnormKernel<{_HIDDEN}>::run_gated_resnorm",
            ),
            (
                "run_norm_modulate",
                f"moss_image_fusions::ResnormKernel<{_HIDDEN}>::run_norm_modulate",
            ),
            (
                "run_qk_rmsnorm_rope",
                "moss_image_fusions::QKRopeKernel::run_qk_rmsnorm_rope",
            ),
        ],
    )


def moss_gated_resnorm_modulate_raw(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    mod = _module()
    output = torch.empty_like(residual)
    residual_out = torch.empty_like(residual)
    mod.run_gated_resnorm(
        output,
        residual_out,
        residual,
        update,
        gate,
        weight,
        scale,
        shift,
        eps,
    )
    return output, residual_out


def moss_norm_modulate_raw(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    mod = _module()
    output = torch.empty_like(x)
    mod.run_norm_modulate(output, x, weight, scale, shift, eps)
    return output


def moss_qk_rmsnorm_rope_raw(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    mod = _module()
    q_out = torch.empty_like(q, memory_format=torch.contiguous_format)
    k_out = torch.empty_like(k, memory_format=torch.contiguous_format)
    mod.run_qk_rmsnorm_rope(q_out, k_out, q, k, q_weight, k_weight, cos, sin, eps)
    return q_out, k_out


__all__ = [
    "moss_gated_resnorm_modulate_raw",
    "moss_norm_modulate_raw",
    "moss_qk_rmsnorm_rope_raw",
]
