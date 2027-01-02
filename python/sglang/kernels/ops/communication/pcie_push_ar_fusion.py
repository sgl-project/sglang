# SPDX-License-Identifier: Apache-2.0
"""JIT wrapper for topology-adaptive PCIe P2P Push Fused AllReduce + Residual + RMSNorm."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

SUPPORTED_WORLD_SIZES = (2, 4, 8)
NUM_LAMPORT_PHASES = 4


def is_supported_pcie_push_hidden_size(hidden_size: int) -> bool:
    return 256 <= hidden_size <= 8192 and hidden_size % 256 == 0


@cache_once
def get_pcie_push_ar_fusion_module(
    world_size: int, island_size: int, hidden_size: int
) -> Module:
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(f"Unsupported world_size={world_size}")
    if not is_supported_pcie_push_hidden_size(hidden_size):
        raise ValueError(f"Unsupported hidden_size={hidden_size}")
    cpp_args = make_cpp_args(
        world_size, island_size, hidden_size, is_arch_support_pdl()
    )
    return load_jit(
        "pcie_push_ar_rmsnorm",
        *cpp_args,
        cuda_files=["distributed/pcie_push_ar_fusion.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"sglang::pcie_push_ar_fusion::launch_pcie_push_ar_rmsnorm<{cpp_args}>",
            )
        ],
    )


def pcie_push_all_reduce_residual_norm(
    partial: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    slab_ptrs_cpu: torch.Tensor,
    counter: torch.Tensor,
    *,
    rank: int,
    world_size: int,
    island_size: int,
    phase_bytes: int,
    slot_bytes: int,
    eps: float,
    max_ctas: Optional[int] = None,
    residual_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``residual_out = bf16(all_reduce(partial) + residual)`` and
    ``out = rmsnorm(residual_out, norm_weight, eps)`` over PCIe P2P Lamport push."""
    num_tokens, hidden_size = partial.shape
    out = torch.empty_like(partial)
    res_out = torch.empty_like(residual) if residual_out is None else residual_out
    if num_tokens == 0:
        return out, res_out
    if max_ctas is None:
        max_ctas = max(1, current_arch().num_sms - 8)
    get_pcie_push_ar_fusion_module(world_size, island_size, hidden_size).run(
        out,
        res_out,
        partial,
        residual,
        norm_weight,
        slab_ptrs_cpu,
        counter,
        int(rank),
        int(phase_bytes),
        int(slot_bytes),
        int(max_ctas),
        float(eps),
    )
    return out, res_out
