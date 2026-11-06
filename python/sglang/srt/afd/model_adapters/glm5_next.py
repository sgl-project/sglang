"""GLM AFD microbatch orchestration over the model's decoder stage hooks."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.afd.microbatch_overlap import (
    merge_afd_residual_streams,
    run_afd_microbatch_serial_layers,
    run_afd_microbatch_wavefront,
    split_afd_residual_stream,
)
from sglang.srt.afd.model_adapters.deepseek import (
    DeepseekAFDMoEPending,
    run_afd_shared_experts_after_launch,
)
from sglang.srt.eplb.expert_distribution import (
    get_global_expert_distribution_recorder,
)
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.model_executor.forward_context import (
    forward_context,
    get_forward_context,
)
from sglang.srt.runtime_context import get_exec

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.glm5_next import Glm5NextModel
    from sglang.srt.utils.common import BumpAllocator


def select_parent_metadata_backend(primary, config):
    if config.first_k_dense_replace <= 0:
        return None
    # ReplaySSM keeps the child-only path: initializing both would advance
    # the shared per-request ring cursor twice.
    if get_exec().mamba.enable_linear_replayssm:
        return None
    full_attn_layers = getattr(primary, "full_attn_layers", None)
    if full_attn_layers is not None and not any(
        layer_id < config.first_k_dense_replace for layer_id in full_attn_layers
    ):
        # A KDA-only prefix does not consume parent DSA metadata. Keep the
        # hybrid primary intact for prefill and unsplit fallback batches.
        return primary.linear_attn_backend
    return primary


@dataclass(frozen=True)
class _Glm5NextAFDLayerPending:
    moe: DeepseekAFDMoEPending
    topk_indices: Optional[torch.Tensor]
    h_res: Optional[torch.Tensor]
    h_post: Optional[torch.Tensor]


def model_forward_afd_microbatch(
    model: Glm5NextModel,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
    zero_allocator: BumpAllocator,
    gemm_output_zero_allocator: Optional[BumpAllocator],
    aux_hidden_states: AuxHiddenStateList,
) -> torch.Tensor:
    children = forward_batch.afd_microbatch_children
    moe_start_layer = min(
        model.end_layer, max(model.start_layer, model.first_k_dense_replace)
    )

    def capture_for(layer, captures):
        if layer.layer_id not in model.layers_to_capture:
            return None

        def capture_output(hidden, *, owned=False):
            hidden = model._prepare_aux_hidden_state(hidden)
            captures.capture(
                hidden, owned=owned or (model.dflash_capture and model.config.mhc)
            )

        return capture_output

    start_layer = model.start_layer
    topk_indices = None
    if (
        len(children) > 1
        and start_layer < moe_start_layer
        and not get_exec().mamba.enable_linear_replayssm
    ):
        # No routed work can overlap the dense prefix. Keep its GEMMs at the
        # parent batch size and split the completed residual at the first MoE.
        parent_context = get_forward_context()
        with forward_context(
            replace(parent_context, attn_backend=parent_context.attn_backend.primary)
        ):
            for layer_id in range(start_layer, moe_start_layer):
                layer = model.layers[layer_id]
                with get_global_expert_distribution_recorder().with_current_layer(
                    layer_id
                ):
                    hidden_states, topk_indices = layer(
                        forward_batch.positions,
                        hidden_states,
                        forward_batch,
                        zero_allocator,
                        gemm_output_zero_allocator,
                        prev_topk_indices=topk_indices,
                        capture_output=capture_for(layer, aux_hidden_states),
                    )
        start_layer = moe_start_layer
        if start_layer == model.end_layer:
            return hidden_states

    stream = residual_batch.stream_of(forward_batch)
    enters_stack = stream.residual is None and stream.pending is None
    child_states = [
        (
            hidden,
            topk_indices[slice(*child.tbo_parent_token_range)]
            if topk_indices is not None
            else None,
        )
        for hidden, child in zip(
            split_afd_residual_stream(hidden_states, forward_batch),
            children,
            strict=True,
        )
    ]
    if enters_stack:
        # A handoff is normally an already-written residual. Embeddings are
        # instead an initial H-wide input: each child's first boundary must
        # still expand it to hc_mult streams.
        for child in children:
            residual_batch.start(child)
    child_captures = [AuxHiddenStateList() for _ in children]

    def forward_child_layer(layer, child, state, child_index):
        hidden, topk_indices = state
        return layer(
            child.positions,
            hidden,
            child,
            zero_allocator,
            gemm_output_zero_allocator,
            prev_topk_indices=topk_indices,
            capture_output=capture_for(layer, child_captures[child_index]),
        )

    child_states = run_afd_microbatch_serial_layers(
        layers=model.layers,
        start_layer=start_layer,
        end_layer=moe_start_layer,
        forward_batch=forward_batch,
        child_states=child_states,
        forward_child_layer=forward_child_layer,
    )

    def launch_child_layer(layer, child, state, child_index):
        hidden, topk_indices = state
        return layer.forward_afd_microbatch_launch(
            child.positions,
            hidden,
            child,
            zero_allocator,
            gemm_output_zero_allocator,
            topk_indices,
            capture_output=capture_for(layer, child_captures[child_index]),
        )

    def finish_child_layer(layer, child, pending, _child_index):
        return layer.forward_afd_microbatch_finish(pending, child)

    if moe_start_layer < model.end_layer:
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
    # Reassemble captures by layer, then by child token range. Keeping each
    # borrowed capture owned prevents later mHC updates from changing it.
    for captures in zip(*child_captures, strict=True):
        aux_hidden_states.capture(torch.cat(captures), owned=True)
    return merge_afd_residual_streams(
        [state[0] for state in child_states], forward_batch
    )
