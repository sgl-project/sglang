# SPDX-License-Identifier: Apache-2.0
"""SM120 zero-splitK warp-GEMV for small-M MoE router gates (M <= 4, K = 2048, N = 256)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_MAX_M = 4
_ROUTER_K = 2048
_ROUTER_N = 256


@cache_once
def _module() -> Module:
    return load_jit(
        "sm120_router_gemv",
        cuda_files=["gemm/sm120_router_gemv.cuh"],
        cuda_wrappers=[("router_gemv", "sglang::sm120_router_gemv::router_gemv")],
    )


def can_use_sm120_router_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    layer: Optional[torch.nn.Module] = None,
) -> bool:
    """Return True iff operands qualify for SM120 zero-splitK router warp-GEMV."""
    if not envs.SGLANG_SM120_ROUTER_NOSPLITK.get():
        return False
    if is_batch_invariant_mode_enabled():
        return False
    if not getattr(layer, "is_moe_router", False):
        return False
    if (
        bias is not None
        or not x.is_cuda
        or torch.compiler.is_compiling()
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.device != weight.device
        or x.ndim < 2
        or weight.ndim != 2
        or x.requires_grad
        or weight.requires_grad
    ):
        return False
    if not current_arch().is_sm(12, 0):
        return False
    m = x.numel() // x.shape[-1]
    n, k = weight.shape
    return (
        1 <= m <= _MAX_M
        and k == _ROUTER_K
        and n == _ROUTER_N
        and x.shape[-1] == k
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
    )


def sm120_router_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute x[..., 2048] @ weight[256, 2048]^T with zero-splitK warp-GEMV."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    n = weight.shape[0]
    if out is None:
        out = torch.empty((x2.shape[0], n), dtype=x.dtype, device=x.device)
    _module().router_gemv(x2, weight, out)
    return out.view(*lead, n)
