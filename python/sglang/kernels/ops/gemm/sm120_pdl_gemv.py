# SPDX-License-Identifier: Apache-2.0
"""PDL-launched low-M BF16 GEMV for SM120 (M = 1..16, K in {512, 1024, 2048, 4096})."""

from __future__ import annotations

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
    return load_jit(
        "sm120_pdl_gemv",
        cuda_files=["gemm/sm120_pdl_gemv.cuh"],
        cuda_wrappers=[("pdl_gemv", "sglang::sm120_pdl_gemv::pdl_gemv")],
    )


def use_sm120_pdl_gemv(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None
) -> bool:
    """Whether sm120_pdl_gemv takes these operands: BF16 x[..., K] of 1..MAX_M rows
    (32-byte aligned rows), a contiguous BF16 weight[N, K] on x's device, no bias."""
    if not (
        bias is None
        and x.is_cuda
        and x.ndim >= 2
        and weight.dim() == 2
        and weight.device == x.device
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.shape[1] in _SUPPORTED_K
        and x.shape[-1] == weight.shape[1]
        and weight.is_contiguous()
        and weight.data_ptr() % 32 == 0
        and x.stride(-1) == 1
        and x.data_ptr() % 32 == 0
        and current_arch().is_sm(12, 0)
    ):
        return False
    m = x.numel() // x.shape[-1]
    if not 1 <= m <= MAX_M:
        return False
    if x.ndim == 2:
        return m == 1 or x.stride(0) % 16 == 0
    return x.is_contiguous()


def sm120_pdl_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    pdl: bool = True,
    variant: int = 0,
) -> torch.Tensor:
    """x[..., K] @ weight[N, K]^T in BF16 with FP32 accumulation, into out (an
    [M, N] view with unit column stride) when given."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    n = weight.shape[0]
    if x2.shape[0] == 1 and x2.stride(0) % 16:
        x2 = x2.as_strided(x2.shape, (x2.shape[1], 1))
    if out is None:
        out = torch.empty((x2.shape[0], n), device=x.device, dtype=x.dtype)
    _jit_sm120_pdl_gemv_module().pdl_gemv(x2, weight, out, int(pdl), int(variant))
    return out.view(*lead, n)
