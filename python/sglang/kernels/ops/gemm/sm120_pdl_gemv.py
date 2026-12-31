# SPDX-License-Identifier: Apache-2.0
"""PDL-launched low-M BF16 GEMV for SM120 (M = 1..16, K in {512, 1024, 2048, 4096})."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_M = 16
_SUPPORTED_K = (512, 1024, 2048, 4096)


@cache_once
def _jit_sm120_pdl_gemv_module() -> Module:
    if not current_arch().is_sm(12, 0):
        raise RuntimeError("sm120_pdl_gemv requires CUDA SM120")
    return load_jit(
        "sm120_pdl_gemv",
        cuda_files=["gemm/sm120_pdl_gemv.cuh"],
        cuda_wrappers=[("pdl_gemv", "sglang::sm120_pdl_gemv::pdl_gemv")],
    )


def use_sm120_pdl_gemv(m: int, n: int, k: int) -> bool:
    """Whether sm120_pdl_gemv supports this (M, N, K) shape."""
    return 1 <= m <= MAX_M and n > 0 and k in _SUPPORTED_K


def sm120_pdl_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    pdl: bool = True,
) -> torch.Tensor:
    """x[..., K] @ weight[N, K]^T in BF16 with FP32 accumulation, into out (an
    [M, N] view with unit column stride) when given."""
    module = _jit_sm120_pdl_gemv_module()
    n = weight.shape[0]
    x2 = x if x.ndim == 2 else x.view(math.prod(x.shape[:-1]), x.shape[-1])
    if out is None:
        out = torch.empty((x2.shape[0], n), device=x.device, dtype=x.dtype)
    module.pdl_gemv(x2, weight, out, pdl)
    return out if x.ndim == 2 else out.view(*x.shape[:-1], n)
