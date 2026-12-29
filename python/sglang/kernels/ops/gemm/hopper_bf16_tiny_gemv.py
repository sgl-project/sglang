from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_MAX_M = 4  # x is re-read from global per token; past 4 tokens cuBLAS wins
_MAX_N = 64
_CHUNK_K = 1024
_MAX_K = 16384


@cache_once
def _jit_hopper_bf16_tiny_gemv_module(max_m: int) -> Module:
    if not current_arch().is_sm_at_least(8):
        raise RuntimeError("hopper_bf16_tiny_gemv requires CUDA SM80+")
    args = make_cpp_args(max_m)
    return load_jit(
        "hopper_bf16_tiny_gemv",
        *args,
        cuda_files=["gemm/hopper_bf16_tiny_gemv.cuh"],
        cuda_wrappers=[("run", f"sglang::HopperBf16TinyGemvKernel<{args}>::run")],
    )


def use_hopper_bf16_tiny_gemv(m: int, n: int, k: int) -> bool:
    return (
        1 <= m <= _MAX_M
        and 1 <= n <= _MAX_N
        and _CHUNK_K <= k <= _MAX_K
        and k % _CHUNK_K == 0
    )


def hopper_bf16_tiny_gemv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """out[M, N] = x[M, K] @ w[N, K]^T, all bf16, fp32 accumulation.

    Shapes must pass use_hopper_bf16_tiny_gemv."""
    module = _jit_hopper_bf16_tiny_gemv_module(_MAX_M)
    out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device)
    module.run(x, w, out)
    return out
