"""AFD orchestration for Qwen MoE and hybrid attention models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.afd.layers import AFDDispatchHandle, afd_shared_expert_sm_budget
from sglang.srt.afd.microbatch_overlap import (
    merge_afd_residual_streams,
    run_afd_microbatch_wavefront,
    split_afd_residual_stream,
)
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.logits_processor import get_in_autotune_dummy_run

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock
    from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM


@dataclass(frozen=True)
class QwenAFDMoEPending:
    handle: AFDDispatchHandle
    shared_output: Optional[torch.Tensor] = None
    shared_input: Optional[torch.Tensor] = None


def forward_afd_experts(
    moe: Qwen2MoeSparseMoeBlock,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
) -> torch.Tensor:
    if (
        forward_batch is not None
        and (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        )
        and hidden_states.shape[0] > 0
        and not get_in_autotune_dummy_run()
    ):
        return moe.finish_afd_experts(
            moe.launch_afd_experts(hidden_states, forward_batch)
        )

    topk_output = moe._route_afd_experts(hidden_states, forward_batch)
    shared_output = (
        moe._forward_shared_experts(hidden_states)
        if hidden_states.shape[0] > 0
        else None
    )
    routed_output = moe.experts(hidden_states, topk_output)
    return moe._merge_afd_experts(routed_output, shared_output)


def launch_afd_experts(
    moe: Qwen2MoeSparseMoeBlock,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
    *,
    defer_shared_experts: bool = False,
) -> QwenAFDMoEPending:
    topk_output = moe._route_afd_experts(hidden_states, forward_batch)
    handle = moe.experts.dispatch_afd(hidden_states, topk_output)
    shared_output = None
    shared_input = None
    if moe.shared_expert is not None:
        if defer_shared_experts:
            shared_input = hidden_states
        elif hidden_states.shape[0] > 0:
            with afd_shared_expert_sm_budget(handle):
                shared_output = moe._forward_shared_experts(hidden_states)
    return QwenAFDMoEPending(
        handle=handle, shared_output=shared_output, shared_input=shared_input
    )


def forward_afd_microbatch(
    model: Qwen3_5ForCausalLM,
    hidden_states,
    forward_batch,
    aux_hidden_states,
    input_deepstack_embeds,
):
    child_states = split_afd_residual_stream(hidden_states, forward_batch)
    child_captures = [AuxHiddenStateList() for _ in child_states]

    def launch_child_layer(layer, child, hidden, child_index):
        return layer.forward_afd_microbatch_launch(
            child.positions,
            hidden,
            child,
            captured_last_layer_outputs=(
                child_captures[child_index]
                if getattr(layer, "_is_layer_to_capture", False)
                else None
            ),
        )

    def finish_child_layer(layer, child, pending, _child_index):
        hidden = layer.forward_afd_microbatch_finish(pending, child)
        if (
            input_deepstack_embeds is not None
            and input_deepstack_embeds.numel() > 0
            and layer.layer_id < 3
        ):
            rows = slice(*child.tbo_parent_token_range)
            sep = model.hidden_size * layer.layer_id
            hidden = residual_batch.add_to_output(
                hidden,
                child,
                input_deepstack_embeds[rows, sep : sep + model.hidden_size],
            )
        return hidden

    def after_launch_layer(layer, pending):
        return layer.mlp.run_afd_shared_experts_batch(pending)

    child_states = run_afd_microbatch_wavefront(
        layers=model.layers,
        start_layer=model.start_layer,
        end_layer=model.end_layer,
        forward_batch=forward_batch,
        child_states=child_states,
        launch_child_layer=launch_child_layer,
        finish_child_layer=finish_child_layer,
        after_launch_layer=after_launch_layer,
    )
    aux_hidden_states.extend(
        torch.cat(captures) for captures in zip(*child_captures, strict=True)
    )
    return merge_afd_residual_streams(child_states, forward_batch)
