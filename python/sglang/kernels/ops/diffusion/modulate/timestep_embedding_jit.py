from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_INPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@cache_once
def _jit_timestep_embedding_module(dtype: torch.dtype) -> Module:
    if dtype not in _SUPPORTED_INPUT_DTYPES:
        raise ValueError(
            f"timestep_embedding requires input dtype in {_SUPPORTED_INPUT_DTYPES}, got {dtype}"
        )
    args = make_cpp_args(dtype)
    return load_jit(
        "timestep_embedding",
        *args,
        cuda_files=["diffusion/timestep_embedding.cuh"],
        cuda_wrappers=[
            (
                "timestep_embedding",
                f"timestep_embedding::timestep_embedding<{args}>",
            )
        ],
    )


@debug_kernel_api
def timestep_embedding(
    t: torch.Tensor,
    dim: int,
    flip_sin_to_cos: bool = False,
    downscale_freq_shift: float = 0.0,
    scale: float = 1,
    max_period: int = 10000,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    (batch_size,) = t.shape
    if t.dtype not in _SUPPORTED_INPUT_DTYPES:
        t = t.to(dtype)
    module = _jit_timestep_embedding_module(t.dtype)
    output = torch.empty((batch_size, dim), dtype=torch.float32, device=t.device)
    module.timestep_embedding(
        t,
        output,
        flip_sin_to_cos,
        downscale_freq_shift,
        scale,
        max_period,
    )
    return output
