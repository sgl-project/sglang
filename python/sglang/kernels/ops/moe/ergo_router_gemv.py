"""CUDA JIT MoE router logits for few tokens: fp32 logits = bf16 x @ bf16 w^T in one launch.

Ergo's router weights are bf16-rounded, so bf16 storage is exact and every product is exact; the tensor cores
accumulate in fp32 and the partials are summed in a fixed order (deterministic). It replaces x.float(), the cuBLAS
TF32 split-K GEMM and its splitKreduce kernel, whose fp32 summation order differs.
"""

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

# One cluster of _CLUSTER_K CTAs (K slices) per 32 experts. Measured on VR200 at Ergo's shapes (K 8192, 256
# experts): 16 beats 8 by 1.5-2 us at 1-30 rows.
_TILE_E = 32
_CLUSTER_K = 16
MAX_TOKENS = 64


@cache_once
def _jit_router_gemv_module(k: int, cluster_k: int, max_tokens: int) -> Module:
    args = make_cpp_args(k, cluster_k, max_tokens, is_arch_support_pdl())
    return load_jit(
        "ergo_router_gemv",
        *args,
        cuda_files=["moe/ergo_router_gemv.cuh"],
        cuda_wrappers=[("run", f"ErgoRouterGemvKernel<{args}>::run")],
    )


def router_gemv_covered(num_tokens: int, hidden: int, num_experts: int) -> bool:
    return (
        0 < num_tokens <= MAX_TOKENS
        and hidden % (_CLUSTER_K * 8 * 16) == 0
        and num_experts % _TILE_E == 0
    )


def router_gemv(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    cluster_k: int = _CLUSTER_K,
) -> torch.Tensor:
    """fp32 [M, E] logits of bf16 x [M, K] and w [E, K]; M <= MAX_TOKENS (``router_gemv_covered``)."""
    out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.float32, device=x.device)
    _jit_router_gemv_module(x.shape[1], cluster_k, MAX_TOKENS).run(x, w, out)
    return out
