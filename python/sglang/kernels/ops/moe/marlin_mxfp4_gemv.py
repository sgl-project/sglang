"""CUDA JIT wrapper for the Hopper SM90 fused MXFP4 MoE decode GEMV pipeline."""

from __future__ import annotations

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


@cache_once
def _jit_marlin_mxfp4_gemv_module() -> Module:
    """Compile and cache the SM90 fused MXFP4 MoE decode GEMV module."""
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "marlin_mxfp4_gemv",
        *args,
        cuda_files=["gemm/marlin_moe/marlin_mxfp4_gemv.cuh"],
        cuda_wrappers=[
            ("run_route_i32", f"MarlinMxfp4GemvKernel<{args}>::run_route_i32"),
            ("run_route_i64", f"MarlinMxfp4GemvKernel<{args}>::run_route_i64"),
            ("run_gate_up_situ", f"MarlinMxfp4GemvKernel<{args}>::run_gate_up_situ"),
            ("run_down", f"MarlinMxfp4GemvKernel<{args}>::run_down"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def marlin_mxfp4_gemv_fused_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    situ_beta: float,
    linear_beta: Optional[float],
    output: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    """Run the fused SM90 MXFP4 decode MoE pipeline:
    route -> fused gate+up+SiTU -> down*topk_weights -> moe_topk_sum_masked.
    """
    from sglang.kernels.ops.moe.moe_topk_sum import moe_topk_sum_masked

    M, K = hidden_states.shape
    if M == 0:
        return output

    E = w1.shape[0]
    N = w2.shape[1] * 16
    topk = topk_ids.shape[1]
    num_routes = M * topk
    device = hidden_states.device

    expert_offsets = torch.empty((E + 1,), dtype=torch.int32, device=device)
    active_experts = torch.empty((E,), dtype=torch.int32, device=device)
    route_ids = torch.empty((num_routes,), dtype=torch.int32, device=device)
    num_active = torch.empty((1,), dtype=torch.int32, device=device)

    cache2 = torch.empty((num_routes, N), dtype=torch.bfloat16, device=device)
    cache3 = torch.empty((num_routes, K), dtype=torch.bfloat16, device=device)

    mod = _jit_marlin_mxfp4_gemv_module()
    topk_ids_flat = topk_ids.reshape(-1)
    if topk_ids.dtype == torch.int32:
        mod.run_route_i32(
            topk_ids_flat,
            expert_offsets,
            active_experts,
            route_ids,
            num_active,
            E,
        )
    else:
        mod.run_route_i64(
            topk_ids_flat,
            expert_offsets,
            active_experts,
            route_ids,
            num_active,
            E,
        )

    has_linear_beta = linear_beta is not None
    mod.run_gate_up_situ(
        hidden_states,
        w1,
        w1_scale.view(torch.uint8),
        expert_offsets,
        active_experts,
        route_ids,
        num_active,
        cache2,
        topk,
        float(situ_beta),
        float(linear_beta) if has_linear_beta else 0.0,
        has_linear_beta,
    )

    mod.run_down(
        cache2,
        w2,
        w2_scale.view(torch.uint8),
        topk_weights.reshape(-1),
        expert_offsets,
        active_experts,
        route_ids,
        num_active,
        cache3,
    )

    moe_topk_sum_masked(
        cache3.view(M, topk, K),
        topk_ids,
        output,
        scale=scale,
    )
    return output
