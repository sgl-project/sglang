# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_WEIGHT_DTYPES = (torch.bfloat16, torch.float32)


@cache_once
def _module(weight_dtype: torch.dtype) -> Module:
    if not current_arch().is_sm_at_least(8):
        raise RuntimeError("magi2_residual_rmsnorm requires CUDA SM80+")
    if weight_dtype not in _SUPPORTED_WEIGHT_DTYPES:
        raise ValueError(
            "magi2_residual_rmsnorm supports weight_dtype in "
            f"{_SUPPORTED_WEIGHT_DTYPES}, got {weight_dtype}"
        )
    args = make_cpp_args(weight_dtype)
    return load_jit(
        "magi2_residual_rmsnorm",
        *args,
        cuda_files=["diffusion/magi2_residual_rmsnorm.cuh"],
        cuda_wrappers=[("run", f"sglang::magi2_residual_rmsnorm<sglang::{args}>")],
        extra_cuda_cflags=["--fmad=false"],
    )


def magi2_residual_rmsnorm(
    x: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    modality_ids: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 residual add + modality-aware RMSNorm for width=4096 (bit-exact with ATen for rows >= 16)."""
    mod = _module(weight.dtype)
    residual = torch.empty_like(x)
    normalized = torch.empty_like(x)
    mod.run(residual, normalized, x, delta, weight, modality_ids, eps)
    return residual, normalized


__all__ = ["magi2_residual_rmsnorm"]
