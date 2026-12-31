from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


def _as_2d(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 2:
        return x
    return x.view(math.prod(x.shape[:-1]), x.shape[-1])


@cache_once
def _jit_grouped_gemma_rmsnorm_module(group_size: int, dtype: torch.dtype) -> Module:
    """Compile and cache the JIT grouped Gemma RMSNorm module."""
    # Validation sits under `cache_once`: once per (group_size, dtype) specialisation,
    # not once per call.
    if dtype not in (torch.bfloat16, torch.float16):
        raise RuntimeError(f"Unsupported dtype {dtype}. Supported: bfloat16, float16")
    if group_size <= 0 or group_size > 16384 or group_size % 512 != 0:
        raise RuntimeError(
            f"Unsupported group_size {group_size}. Must be a multiple of 512 in [512, 16384]."
        )
    args = make_cpp_args(group_size, is_arch_support_pdl(), dtype)
    return load_jit(
        "grouped_gemma_rmsnorm",
        *args,
        cuda_files=["elementwise/grouped_gemma_rmsnorm.cuh"],
        cuda_wrappers=[
            ("grouped_gemma_rmsnorm", f"GroupedGemmaRMSNormKernel<{args}>::run")
        ],
    )


def grouped_gemma_rmsnorm(
    input: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Grouped Gemma-style RMSNorm: out = x * rsqrt(mean(x^2) + eps) * (1 + weight).

    The last dimension is split into groups of `group_size` elements; variance
    is computed per group. With group_size == input.size(-1) this reduces to a
    plain Gemma RMSNorm.

    Supported dtypes: torch.bfloat16, torch.float16.

    Parameters
    ----------
    input      : contiguous GPU tensor [..., hidden_size], hidden_size % group_size == 0
    weight     : contiguous GPU tensor [hidden_size]
    group_size : elements per variance group (multiple of 512 in [512, 16384])
    eps        : RMSNorm epsilon
    out        : optional pre-allocated contiguous output tensor (same shape/dtype as input)

    Returns
    -------
    Normalized tensor, same shape/dtype as input.
    """
    x = _as_2d(input)
    module = _jit_grouped_gemma_rmsnorm_module(group_size, input.dtype)
    if out is None:
        out = torch.empty(input.shape, dtype=input.dtype, device=input.device)
    module.grouped_gemma_rmsnorm(x, weight, _as_2d(out), eps)
    return out
