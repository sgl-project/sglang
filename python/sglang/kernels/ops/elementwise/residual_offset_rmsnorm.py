# SPDX-License-Identifier: Apache-2.0
"""FP32 residual add plus offset RMSNorm with BF16 output, one block per row."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_residual_offset_rmsnorm_module(hidden: int, has_delta: bool) -> Module:
    if hidden <= 0 or hidden % 256 != 0:
        raise ValueError(f"hidden must be a positive multiple of 256, got {hidden}")
    threads = next(t for t in range(512, 0, -32) if hidden % (8 * t) == 0)
    args = make_cpp_args(hidden, threads, has_delta, is_arch_support_pdl())
    return load_jit(
        "residual_offset_rmsnorm",
        *args,
        cuda_files=["elementwise/residual_offset_rmsnorm.cuh"],
        cuda_wrappers=[("run", f"ResidualOffsetRMSNormKernel<{args}>::run")],
    )


def residual_offset_rmsnorm(
    residual: torch.Tensor,
    delta: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Adds BF16 delta to FP32 residual[rows, H] in place, returns BF16 rmsnorm(residual) * (1 + weight)."""
    out = torch.empty_like(residual, dtype=torch.bfloat16)
    module = _jit_residual_offset_rmsnorm_module(residual.shape[1], delta is not None)
    module.run(residual, delta, weight, out, eps)
    return out
