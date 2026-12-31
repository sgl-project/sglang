# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.diffusion.common.magi2_cuda import (
    can_use_magi2_norm_weights,
    can_use_magi2_refiner_cuda,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module(weight_dtype: torch.dtype) -> Module:
    args = make_cpp_args(weight_dtype)
    return load_jit(
        "magi2_residual_rmsnorm",
        *args,
        cuda_files=["diffusion/magi2_residual_rmsnorm.cuh"],
        cuda_wrappers=[("run", f"sglang::magi2_residual_rmsnorm<sglang::{args}>")],
        extra_cuda_cflags=["--fmad=false"],
    )


def try_magi2_residual_rmsnorm(
    x: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    modality_ids: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not (
        can_use_magi2_refiner_cuda(x)
        and x.ndim == 2
        and x.shape[0] >= 16
        and x.shape[1] == 4096
        and x.is_contiguous()
        and x.data_ptr() % 8 == 0
        and type(delta) is torch.Tensor
        and delta.shape == x.shape
        and delta.device == x.device
        and delta.dtype == x.dtype
        and delta.is_contiguous()
        and delta.data_ptr() % 8 == 0
        and can_use_magi2_norm_weights(x, weight, modality_ids, x.shape[1])
    ):
        return None
    residual = torch.empty_like(x)
    normalized = torch.empty_like(x)
    _module(weight.dtype).run(residual, normalized, x, delta, weight, modality_ids, eps)
    return residual, normalized
