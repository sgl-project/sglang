"""AFD microbatch orchestration for DeepSeek-V4 and V4.1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional

import torch

from sglang.srt.afd.afd_config import is_afd_attn_moe_scattered
from sglang.srt.afd.model_adapters.deepseek import (
    DeepseekAFDMoEPending,
    run_afd_shared_experts_after_launch,
)
from sglang.srt.models import deepseek_v4_mhc as mhc

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.deepseek_v4 import DeepseekV4Model, _DeepseekV4MoEContext


@dataclass(frozen=True)
class _DeepseekV4AFDChildState:
    hidden_states: torch.Tensor
    prev_residual: Optional[torch.Tensor]
    prev_post: Optional[torch.Tensor]
    prev_comb: Optional[torch.Tensor]


@dataclass(frozen=True)
class _DeepseekV4AFDLayerPending:
    moe: DeepseekAFDMoEPending
    context: _DeepseekV4MoEContext
    residual: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor


@dataclass(frozen=True)
class _DeepseekV41AFDLayerPending:
    moe: DeepseekAFDMoEPending
    context: _DeepseekV4MoEContext
    residual: torch.Tensor
    stats_stream: Optional[torch.cuda.Stream]


def forward_afd_microbatch(
    model: DeepseekV4Model,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    input_ids_global: torch.Tensor,
    forward_batch: ForwardBatch,
) -> tuple[torch.Tensor, Optional[torch.Tensor], List[torch.Tensor]]:
    from sglang.srt.afd.microbatch_overlap import (
        run_afd_microbatch_wavefront,
    )

    children = forward_batch.afd_microbatch_children
    capture_layer_ids = set(model.dspark_layers_to_capture or ())
    captured_children = {
        layer_id: [None] * len(children) for layer_id in capture_layer_ids
    }
    if is_afd_attn_moe_scattered():
        child_input_ids_global = [
            input_ids_global[slice(*child.tbo_parent_token_range)] for child in children
        ]
    else:
        rank_input_ids = input_ids_global.split(forward_batch.global_num_tokens_cpu)
        rank_offsets = [0] * len(rank_input_ids)
        child_input_ids_global = []
        for child in children:
            child_parts = []
            for rank_index, (rank_ids, child_size) in enumerate(
                zip(rank_input_ids, child.global_num_tokens_cpu, strict=True)
            ):
                start = rank_offsets[rank_index]
                end = start + child_size
                child_parts.append(rank_ids[start:end])
                rank_offsets[rank_index] = end
            child_input_ids_global.append(torch.cat(child_parts))

    hash_ids = None
    if model.hc_pre_from_prev_sublayer:
        # Hash once per parent step; decode hashing also advances history.
        hash_ids = model._compute_engram_hash_ids(
            input_ids, forward_batch, hidden_states.shape[0]
        )
        child_states = [
            mhc.HcState(hidden_states[slice(*child.tbo_parent_token_range)])
            for child in children
        ]
    else:
        child_states = [
            _DeepseekV4AFDChildState(
                hidden_states=hidden_states[slice(*child.tbo_parent_token_range)],
                prev_residual=None,
                prev_post=None,
                prev_comb=None,
            )
            for child in children
        ]

    def launch_child_layer(layer, child, state, child_index):
        if model.hc_pre_from_prev_sublayer:
            child_hash_ids = (
                hash_ids[slice(*child.tbo_parent_token_range)]
                if hash_ids is not None
                else None
            )
            state = model._apply_engram(
                layer, state, child.input_ids, child_hash_ids, child
            )
            if layer.layer_id in captured_children:
                captured_children[layer.layer_id][child_index] = state.residual.mean(
                    dim=1
                )
        return layer.forward_afd_microbatch_launch(
            child,
            state,
            child_input_ids_global[child_index],
        )

    def finish_child_layer(layer, child, pending, child_index):
        state = layer.forward_afd_microbatch_finish(child, pending)
        if not model.hc_pre_from_prev_sublayer and layer.layer_id in captured_children:
            completed = (
                layer.hc_post(
                    state.hidden_states,
                    state.prev_residual,
                    state.prev_post,
                    state.prev_comb,
                )
                if model.use_fused_mhc_post_pre
                else state.hidden_states
            )
            captured_children[layer.layer_id][child_index] = completed.mean(dim=1)
        return state

    child_states = run_afd_microbatch_wavefront(
        layers=model.layers,
        start_layer=model.start_layer,
        end_layer=model.end_layer,
        forward_batch=forward_batch,
        child_states=child_states,
        launch_child_layer=launch_child_layer,
        finish_child_layer=finish_child_layer,
        after_launch_layer=run_afd_shared_experts_after_launch,
    )

    last_pre = None
    if model.hc_pre_from_prev_sublayer:
        child_hidden_states = [state.residual for state in child_states]
        last_pre = torch.cat([state.pre for state in child_states])
    elif model.use_fused_mhc_post_pre:
        last_layer = model.layers[model.end_layer - 1]
        child_hidden_states = [
            last_layer.hc_post(
                state.hidden_states,
                state.prev_residual,
                state.prev_post,
                state.prev_comb,
            )
            for state in child_states
        ]
    else:
        child_hidden_states = [state.hidden_states for state in child_states]

    aux_hidden_states = [
        torch.cat(captured_children[layer_id])
        for layer_id in model.dspark_layers_to_capture or ()
    ]
    return torch.cat(child_hidden_states), last_pre, aux_hidden_states
