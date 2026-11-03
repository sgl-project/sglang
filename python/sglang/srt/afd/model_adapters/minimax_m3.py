"""MiniMax-M3 AFD routing and microbatch execution over native layer boundaries."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.afd.dispatcher import get_afd_dispatcher_or_none
from sglang.srt.afd.layers import (
    AFDDispatchHandle,
    afd_shared_expert_sm_budget,
    run_afd_shared_experts_batch,
)
from sglang.srt.eplb.expert_distribution import (
    get_global_expert_distribution_recorder,
)
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.logits_processor import get_in_autotune_dummy_run
from sglang.srt.model_executor.forward_context import (
    forward_context,
    get_forward_context,
)
from sglang.srt.runtime_context import get_disagg, get_parallel, get_spec

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.minimax_m3 import MiniMaxM3Model, MiniMaxM3MoE


def select_parent_metadata_backend(primary, config):
    moe_freq = getattr(config, "moe_layer_freq", None)
    num_layers = getattr(config, "num_hidden_layers", None)
    sparse_layer_ids = getattr(primary, "sparse_layer_ids", None)
    if (
        not isinstance(moe_freq, (list, tuple))
        or len(moe_freq) != num_layers
        or sparse_layer_ids is None
    ):
        return primary
    prefix_end = next((i for i, sparse in enumerate(moe_freq) if sparse != 0), num_layers)
    if prefix_end == 0:
        return None
    # FFN sparsity determines the split, independently of attention sparsity.
    if any(layer_id < prefix_end for layer_id in sparse_layer_ids):
        return primary
    return primary.dense


def validate_afd_config(quant_config) -> None:
    """Keep the first M3 AFD lane limited to its validated transport contract."""
    disagg = get_disagg()
    if disagg.afd_role is None:
        return
    if disagg.afd_backend != "direct_megamoe":
        raise ValueError("MiniMax-M3 AFD requires --afd-backend direct_megamoe.")
    if quant_config is None or quant_config.get_name() != "mxfp8":
        raise ValueError("MiniMax-M3 AFD currently requires an MXFP8 checkpoint.")
    parallel = get_parallel()
    if parallel.pp_size != 1:
        raise ValueError("MiniMax-M3 AFD requires pipeline size one.")
    if get_spec().speculative_algorithm is not None:
        raise ValueError("MiniMax-M3 AFD does not support speculative decoding yet.")
    if disagg.afd_decode_num_microbatches not in (1, 2):
        raise ValueError("MiniMax-M3 AFD supports one or two decode microbatches.")
    if disagg.afd_role == "attn":
        shared_tp = parallel.shared_experts_tp_size
        if shared_tp is None and parallel.enable_shared_experts_attn_tp:
            shared_tp = parallel.attn_tp_size
        if shared_tp not in (None, 1):
            raise ValueError("MiniMax-M3 AFD requires replicated TP1 shared experts.")


@dataclass(frozen=True)
class MiniMaxM3MoEPending:
    handle: AFDDispatchHandle
    shared_output: Optional[torch.Tensor]
    shared_input: Optional[torch.Tensor] = None


def _route(moe: MiniMaxM3MoE, hidden_states, forward_batch: ForwardBatch):
    if hidden_states.shape[0] == 0:
        return moe.topk.empty_topk_output(hidden_states.device, layer_id=moe.layer_id)
    # Keep the native BF16/FP32 router choice and FP32 logits. TopK leaves
    # weights unscaled; M2N applies routed_scaling_factor to its output once.
    return moe.topk(
        hidden_states,
        moe._compute_router_logits(hidden_states),
        num_token_non_padded=forward_batch.moe_num_token_non_padded(),
    )


def launch_experts(
    moe: MiniMaxM3MoE,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
    *,
    defer_shared_experts: bool = False,
) -> MiniMaxM3MoEPending:
    handle = moe.experts.dispatch_afd(
        hidden_states, _route(moe, hidden_states, forward_batch)
    )
    shared_output = None
    shared_input = None
    if hidden_states.shape[0] and moe.shared_experts is not None:
        if defer_shared_experts:
            # Retain this child's FFN input until the shared batch is materialized.
            shared_input = hidden_states
        else:
            with afd_shared_expert_sm_budget(handle):
                shared_output = moe.shared_experts(hidden_states)
    return MiniMaxM3MoEPending(handle, shared_output, shared_input)


def finish_experts(moe: MiniMaxM3MoE, pending: MiniMaxM3MoEPending) -> torch.Tensor:
    assert pending.shared_input is None, "Run deferred shared experts before combine."
    routed = moe.experts.combine_afd(pending.handle)
    # M2N already returned the complete, scaled expert sum; shared is TP1.
    return routed if pending.shared_output is None else routed + pending.shared_output


def forward_experts(
    moe: MiniMaxM3MoE,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
) -> torch.Tensor:
    if (
        forward_batch.forward_mode.is_decode()
        and hidden_states.shape[0] > 0
        and not get_in_autotune_dummy_run()
        and get_afd_dispatcher_or_none() is not None
    ):
        return finish_experts(moe, launch_experts(moe, hidden_states, forward_batch))
    # The placeholder handles prefill, empty ranks and pre-handshake autotune.
    routed = moe.experts(hidden_states, _route(moe, hidden_states, forward_batch))
    if hidden_states.shape[0] and moe.shared_experts is not None:
        routed = routed + moe.shared_experts(hidden_states)
    return routed


def launch_layer(layer, positions, hidden_states, forward_batch, capture=None):
    hidden_states = layer.attn_boundary.prepare(
        hidden_states, forward_batch, capture_gathered=capture
    )
    if hidden_states.shape[0] != 0:
        hidden_states = layer.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )
    hidden_states = layer.attn_boundary.finish(hidden_states, forward_batch)
    hidden_states = layer.ffn_boundary.prepare(hidden_states, forward_batch)
    return launch_experts(
        layer.mlp, hidden_states, forward_batch, defer_shared_experts=True
    )


def forward_microbatch(
    model: MiniMaxM3Model,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
    aux_hidden_states: AuxHiddenStateList,
) -> torch.Tensor:
    from sglang.srt.afd.microbatch_overlap import (
        merge_afd_residual_streams,
        run_afd_microbatch_serial_layers,
        run_afd_microbatch_wavefront,
        split_afd_residual_stream,
    )

    if model.pp_group.world_size != 1:
        raise ValueError("MiniMax-M3 AFD microbatches require pipeline size one.")
    start = model.start_layer
    parent_context = get_forward_context()
    # Keep the dense FFN prefix at the parent batch size. The AFD backend
    # initializes primary metadata as well as children for this late split.
    with forward_context(
        replace(parent_context, attn_backend=parent_context.attn_backend.primary)
    ):
        while start < model.end_layer and not model.layers[start].is_layer_sparse:
            layer = model.layers[start]
            hidden_states = layer(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                captured_last_layer_outputs=(
                    aux_hidden_states
                    if getattr(layer, "_is_layer_to_capture", False)
                    else None
                ),
            )
            start += 1
    if start == model.end_layer:
        return hidden_states

    stream = residual_batch.stream_of(forward_batch)
    enters_stack = stream.residual is None and stream.pending is None
    child_states = split_afd_residual_stream(hidden_states, forward_batch)
    children = forward_batch.afd_microbatch_children
    if enters_stack:
        for child in children:
            residual_batch.start(child)
    child_captures = [AuxHiddenStateList() for _ in children]
    moe_layer_ids = [
        layer_id
        for layer_id in range(start, model.end_layer)
        if model.layers[layer_id].is_layer_sparse
    ]
    dense_ranges = {
        layer_id: range(layer_id + 1, next_layer_id)
        for layer_id, next_layer_id in zip(moe_layer_ids, moe_layer_ids[1:])
    }
    dense_start = moe_layer_ids[-1] + 1

    def capture_for(layer, index):
        return (
            child_captures[index]
            if getattr(layer, "_is_layer_to_capture", False)
            else None
        )

    def forward_child_layer(layer, child, hidden, index):
        return layer(
            positions=child.positions,
            hidden_states=hidden,
            forward_batch=child,
            captured_last_layer_outputs=capture_for(layer, index),
        )

    def launch_child_layer(layer, child, hidden, index):
        return layer.forward_afd_microbatch_launch(
            child.positions, hidden, child, capture_for(layer, index)
        )

    def finish_child_layer(layer, child, pending, index):
        hidden = layer.forward_afd_microbatch_finish(pending, child)
        # Refill this child's routed slot before combining the next child.
        # Draining a MoE span before its dense gap breaks the dispatch window.
        recorder = get_global_expert_distribution_recorder()
        for dense_layer_id in dense_ranges.get(layer.layer_id, ()):
            with recorder.with_current_layer(dense_layer_id):
                hidden = forward_child_layer(
                    model.layers[dense_layer_id], child, hidden, index
                )
        return hidden

    def after_launch_layer(layer, pending):
        return run_afd_shared_experts_batch(pending, layer.mlp.shared_experts)

    # The dispatcher orders all routed layers together, including capture.
    child_states = run_afd_microbatch_wavefront(
        layers=model.layers,
        start_layer=start,
        end_layer=model.end_layer,
        layer_ids=moe_layer_ids,
        forward_batch=forward_batch,
        child_states=child_states,
        launch_child_layer=launch_child_layer,
        finish_child_layer=finish_child_layer,
        after_launch_layer=after_launch_layer,
    )
    if dense_start < model.end_layer:
        child_states = run_afd_microbatch_serial_layers(
            layers=model.layers,
            start_layer=dense_start,
            end_layer=model.end_layer,
            forward_batch=forward_batch,
            child_states=child_states,
            forward_child_layer=forward_child_layer,
        )
    for captures in zip(*child_captures, strict=True):
        aux_hidden_states.capture(torch.cat(captures), owned=True)
    return merge_afd_residual_streams(child_states, forward_batch)
