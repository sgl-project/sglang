# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""JIT CUDA kernel for NVFP4 per-tensor activation global scale and alpha."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_nvfp4_scales_module() -> Module:
    return load_jit(
        "nvfp4_scales",
        cuda_files=["elementwise/nvfp4_scales.cuh"],
        cuda_wrappers=[
            ("compute", "sglang::nvfp4_scales::compute_nvfp4_scales"),
        ],
    )


def compute_nvfp4_scales(
    x: torch.Tensor,
    w_scale_2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(x_gscale, alpha)`` for NVFP4 quantization in a single CTA."""
    x_1d = x.contiguous().reshape(-1)
    x_gscale = torch.empty((1,), dtype=torch.float32, device=x_1d.device)
    alpha = torch.empty((1,), dtype=torch.float32, device=x_1d.device)
    _jit_nvfp4_scales_module().compute(x_1d, w_scale_2, x_gscale, alpha)
    return x_gscale, alpha


__all__ = ["compute_nvfp4_scales"]
