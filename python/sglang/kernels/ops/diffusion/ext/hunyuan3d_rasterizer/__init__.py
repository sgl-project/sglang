# SPDX-License-Identifier: Apache-2.0
"""
Custom CUDA rasterizer for Hunyuan3D texture generation.

This module provides JIT-compiled CUDA rasterization for fast mesh rendering.
Adapted from Hunyuan3D-2: https://github.com/Tencent/Hunyuan3D-2
"""

from __future__ import annotations

import os
from typing import Tuple

import torch

from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

_abs_path = os.path.dirname(os.path.abspath(__file__))
_custom_rasterizer_kernels: dict[bool, object] = {}


def _load_custom_rasterizer(
    is_cuda: bool = True,
):
    """JIT compile and load the custom rasterizer kernel."""
    cached = _custom_rasterizer_kernels.get(is_cuda)
    if cached is not None:
        return cached

    cuda_enabled_flag = ["-DCUDA_ENABLED"] if is_cuda else []
    ext_name = (
        "custom_rasterizer_kernel_cuda" if is_cuda else "custom_rasterizer_kernel_cpu"
    )

    kernel = load_extension_with_recovery(
        name=ext_name,
        sources=[
            f"{_abs_path}/rasterizer.cpp",
        ]
        + ([f"{_abs_path}/rasterizer_gpu.cu"] if is_cuda else []),
        extra_cflags=["-O3"] + cuda_enabled_flag,
        extra_cuda_cflags=["-O3", "--use_fast_math"] + cuda_enabled_flag,
        verbose=False,
    )
    _custom_rasterizer_kernels[is_cuda] = kernel
    return kernel


def rasterize(
    pos: torch.Tensor,
    tri: torch.Tensor,
    resolution: Tuple[int, int],
    clamp_depth: torch.Tensor = None,
    use_depth_prior: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rasterize mesh to get face indices and barycentric coordinates."""
    target_device = torch.device("cpu") if pos.device.type == "npu" else pos.device
    kernel = _load_custom_rasterizer(target_device.type == "cuda")

    if clamp_depth is None:
        clamp_depth = torch.zeros(0, device=target_device, dtype=torch.float32)

    # pos should be [N, 4], remove batch dim if present
    if pos.dim() == 3:
        pos = pos[0]

    findices, barycentric = kernel.rasterize_image(
        pos.to(device=target_device, dtype=torch.float32).contiguous(),
        tri.to(device=target_device, dtype=torch.int32).contiguous(),
        clamp_depth.to(device=target_device, dtype=torch.float32).contiguous(),
        resolution[1],
        resolution[0],
        1e-6,
        use_depth_prior,
    )

    findices = findices.to(pos.device)
    barycentric = barycentric.to(pos.device)

    return findices, barycentric


def interpolate(
    col: torch.Tensor,
    findices: torch.Tensor,
    barycentric: torch.Tensor,
    tri: torch.Tensor,
) -> torch.Tensor:
    """Interpolate vertex attributes using barycentric coordinates."""
    # Handle zero indices (background)
    f = findices - 1 + (findices == 0)
    vcol = col[0, tri.long()[f.long()]]
    result = barycentric.view(*barycentric.shape, 1) * vcol
    result = torch.sum(result, axis=-2)
    return result.view(1, *result.shape)


__all__ = ["rasterize", "interpolate"]
