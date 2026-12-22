"""ROCm glue of DeepseekV2MoE: V4.1's split-K decode router and the fused all-reduce + mHC
post of the DeepSeek-V4 decode batches."""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

from sglang.srt.utils.aiter import use_aiter

_use_aiter = use_aiter()

if _use_aiter:
    from sglang.kernels.ops.moe.rocm_router_gate import rocm_router_max_tokens
    from sglang.srt.layers.rocm_linear_utils import rocm_dsv3_router_split_k


def router_max_tokens(gate, config, is_hash_moe: bool) -> int:
    """Rows up to which the split-K router serves gate (a MoEGate), -1 when it never does:
    V4.1 only, DSv4 keeps aiter's router GEMM and gate."""
    if not (
        _use_aiter
        and gate.is_deepseek_v4
        and getattr(config, "model_type", None) == "deepseek_v41"
        and not is_hash_moe
    ):
        return -1
    return rocm_router_max_tokens(
        num_experts=config.n_routed_experts,
        hidden_size=config.hidden_size,
        topk=config.num_experts_per_tok,
        weight_dtype=gate.weight.dtype,
    )


def batch_has_images(forward_batch) -> bool:
    """Whether a batch can carry image tokens: only extend batches with image inputs do, so
    every other batch takes the fused top-k instead of the vision one."""
    if forward_batch is None:
        return True
    return (
        forward_batch.forward_mode.is_extend() and forward_batch.contains_image_inputs()
    )


def forward_gate(
    moe, hidden_states: torch.Tensor, gemm_output_zero_allocator, *, fused_gate: bool
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The router logits of moe (a DeepseekV2MoE) and, on the split-K decode router, the
    partials moe.topk sums into them; fused_gate=False when anything else reads them."""
    if fused_gate and _use_aiter and not moe.is_hash:
        logits_and_partials = rocm_dsv3_router_split_k(moe.gate, hidden_states)
        if logits_and_partials is not None:
            return logits_and_partials
    return moe.gate(hidden_states, gemm_output_zero_allocator), None


def smallm_router_topk_output(moe, hidden_states: torch.Tensor):
    """The one-launch gate + top-k of moe (a DeepseekV2MoE) on gfx950 small batches, or None
    when the shape or config is not covered (GLM-5.x only)."""
    from sglang.kernels.ops.moe.smallm_router_gfx950 import glm_moe_topk_output

    return glm_moe_topk_output(moe, hidden_states)


# SGLANG_ROCM_DSR1_ROUTE_SORT=0 keeps the default routing, sorting and quantization chain.
_DSR1_ROUTE_SORT = os.environ.get("SGLANG_ROCM_DSR1_ROUTE_SORT", "1") != "0"


def dsr1_route_sort_output(moe, hidden_states: torch.Tensor) -> Optional[torch.Tensor]:
    """The MoE output of moe (a DeepseekV2MoE) on gfx942 DeepSeek-V3/R1 decode batches, with the
    routing, sorting and activation quantization done in one launch, or None when not covered."""
    if not (_DSR1_ROUTE_SORT and _use_aiter):
        return None
    from sglang.kernels.ops.moe import dsr1_route_sort_gfx942 as rs

    gate, experts, cfg = moe.gate, moe.experts, getattr(moe, "config", None)
    tc = getattr(moe.topk, "topk_config", None)
    w1, w2 = experts.w13_weight, experts.w2_weight
    w1_scale = getattr(experts, "w13_weight_scale_inv", None)
    w2_scale = getattr(experts, "w2_weight_scale_inv", None)
    bias = gate.e_score_correction_bias
    if (
        cfg is None
        or tc is None
        or (cfg.n_routed_experts, cfg.num_experts_per_tok) != (256, 8)
        or (cfg.n_group, cfg.topk_group, cfg.scoring_func) != (8, 4, "sigmoid")
        or not cfg.norm_topk_prob
        or getattr(moe, "num_fused_shared_experts", 0) != 1
        or not getattr(moe, "routed_scaling_factor_fused_in_topk", False)
        or not tc.use_grouped_topk
        or (tc.num_expert_group, tc.topk_group, tc.renormalize) != (8, 4, True)
        or tc.custom_routing_function is not None
        or tc.apply_routed_scaling_factor_on_output
        or tc.fused_shared_experts_scaling_factor not in (None, 1.0)
        or tc.routed_scaling_factor is None
        or not rs.supported(
            hidden_states, gate.weight, bias, w1, w2, w1_scale, w2_scale
        )
    ):
        return None
    logits = gate(hidden_states)
    if not rs.logits_ok(hidden_states, logits):
        return None
    return rs.dsr1_route_sort_moe(
        hidden_states,
        logits,
        bias,
        w1,
        w2,
        w1_scale,
        w2_scale,
        tc.routed_scaling_factor,
    )
