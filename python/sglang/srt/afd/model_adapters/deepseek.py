"""AFD orchestration for DeepSeek MoE and GLM models."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.afd.afd_config import is_afd_attn_moe_scattered
from sglang.srt.afd.layers import AFDDispatchHandle, afd_shared_expert_sm_budget

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.deepseek_v2 import DeepseekV2Model, DeepseekV2MoE
    from sglang.srt.utils import BumpAllocator


@dataclass(frozen=True)
class DeepseekAFDMoEPending:
    handle: AFDDispatchHandle
    shared_output: Optional[torch.Tensor]
    use_reduce_scatter: bool
    shared_input: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class _DeepseekV2AFDLayerPending:
    moe: DeepseekAFDMoEPending
    topk_indices: Optional[torch.Tensor]


def run_afd_shared_experts_after_launch(layer, pending):
    moe_pending = [item.moe for item in pending]
    completed = layer.mlp.run_afd_shared_experts_batch(moe_pending)
    if completed is moe_pending:
        return pending
    return [
        replace(item, moe=moe) for item, moe in zip(pending, completed, strict=True)
    ]


def launch_afd_experts(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    *,
    num_token_non_padded: Optional[torch.Tensor],
    use_reduce_scatter: bool = False,
    input_ids_global: Optional[torch.Tensor],
    skip_shared_experts: bool,
    gemm_output_zero_allocator: Optional[BumpAllocator] = None,
    defer_shared_experts: bool = False,
) -> DeepseekAFDMoEPending:
    """Dispatch routed work; deferred shared work must run before finish."""
    if defer_shared_experts:
        assert is_afd_attn_moe_scattered()
        assert gemm_output_zero_allocator is None
    router_logits = moe.gate(hidden_states, gemm_output_zero_allocator)
    topk_kwargs = (
        {"input_ids": input_ids_global} if getattr(moe, "is_hash", False) else {}
    )
    topk_output = moe.topk(
        hidden_states,
        router_logits,
        num_token_non_padded=num_token_non_padded,
        **topk_kwargs,
    )
    handle = moe.experts.dispatch_afd(hidden_states, topk_output)

    shared_output = None
    shared_input = None
    if (
        hasattr(moe, "shared_experts")
        and not moe._fuse_shared_experts_inside_sbo
        and not skip_shared_experts
    ):
        if defer_shared_experts:
            # Keep this child's norm output alive until all children have
            # launched their routed experts and shared inputs can be batched.
            shared_input = hidden_states
        else:
            # Shared GEMMs overlap the remote routed work after dispatch.
            with afd_shared_expert_sm_budget(handle):
                shared_output = moe._forward_shared_experts(
                    hidden_states, gemm_output_zero_allocator
                )

    return DeepseekAFDMoEPending(
        handle=handle,
        shared_output=shared_output,
        use_reduce_scatter=use_reduce_scatter,
        shared_input=shared_input,
    )


def forward_afd_microbatch(
    model: DeepseekV2Model,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
    zero_allocator: BumpAllocator,
    gemm_output_zero_allocator: Optional[BumpAllocator],
) -> torch.Tensor:
    from sglang.srt.afd.microbatch_overlap import (
        merge_afd_residual_streams,
        run_afd_microbatch_serial_layers,
        run_afd_microbatch_wavefront,
        split_afd_residual_stream,
    )

    child_states = [
        (hidden, None)
        for hidden in split_afd_residual_stream(hidden_states, forward_batch)
    ]

    def forward_child_layer(layer, child, state, _child_index):
        child_hidden_states, child_topk_indices = state
        return layer(
            child.positions,
            child_hidden_states,
            child,
            zero_allocator,
            gemm_output_zero_allocator,
            prev_topk_indices=child_topk_indices,
        )

    moe_start_layer = max(model.start_layer, model.first_k_dense_replace)
    child_states = run_afd_microbatch_serial_layers(
        layers=model.layers,
        start_layer=model.start_layer,
        end_layer=moe_start_layer,
        forward_batch=forward_batch,
        child_states=child_states,
        forward_child_layer=forward_child_layer,
    )

    def launch_child_layer(layer, child, state, _child_index):
        child_hidden_states, child_topk_indices = state
        return layer.forward_afd_microbatch_launch(
            child.positions,
            child_hidden_states,
            child,
            zero_allocator,
            gemm_output_zero_allocator,
            child_topk_indices,
        )

    def finish_child_layer(layer, child, pending, _child_index):
        return layer.forward_afd_microbatch_finish(pending, child)

    child_states = run_afd_microbatch_wavefront(
        layers=model.layers,
        start_layer=moe_start_layer,
        end_layer=model.end_layer,
        forward_batch=forward_batch,
        child_states=child_states,
        launch_child_layer=launch_child_layer,
        finish_child_layer=finish_child_layer,
        after_launch_layer=run_afd_shared_experts_after_launch,
    )
    return merge_afd_residual_streams(
        [state[0] for state in child_states], forward_batch
    )
