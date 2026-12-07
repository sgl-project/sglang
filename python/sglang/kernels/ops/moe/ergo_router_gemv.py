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
        and hidden > 0
        and num_experts > 0
        and hidden % (_CLUSTER_K * 8 * 16) == 0
        and num_experts % _TILE_E == 0
    )


def router_gemv(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    cluster_k: int = _CLUSTER_K,
) -> torch.Tensor:
    out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.float32, device=x.device)
    _jit_router_gemv_module(x.shape[1], cluster_k, MAX_TOKENS).run(x, w, out)
    return out
