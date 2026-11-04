"""AFD execution policy for K3's model-owned latent MoE and residual banks."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.afd.afd_config import is_afd_attn_moe_scattered
from sglang.srt.afd.layers import AFDDispatchHandle, afd_shared_expert_scope
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList, AuxHiddenStatePacker
from sglang.srt.layers.communication import k3_ar_fusion
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.logits_processor import get_in_autotune_dummy_run
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.runtime_context import get_disagg, get_platform
from sglang.srt.utils.common import BumpAllocator

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.kimi_k3 import KimiK3LinearModel, KimiK3MoE


_defer_shared_experts: ContextVar[bool] = ContextVar(
    "k3_afd_defer_shared_experts", default=False
)


@dataclass(frozen=True)
class KimiK3MoEPending:
    handle: AFDDispatchHandle
    shared_output: Optional[torch.Tensor]
    prefix_sum: Optional[torch.Tensor]
    shared_input: Optional[torch.Tensor] = None


@contextmanager
def _shared_expert_batch_scope(layer, child, num_microbatches):
    # Bank readouts own their normalized H rows, including attention-TP
    # shards. A DP-gather buffer must instead be consumed immediately.
    defer = (
        num_microbatches == 2
        and (child.forward_mode.is_decode() or child.forward_mode.is_target_verify())
        and not is_in_breakable_cuda_graph()
        and get_disagg().afd_backend == "direct_megamoe"
        and is_afd_attn_moe_scattered()
        and layer.use_attn_residuals
        and layer.mlp._shared_experts_tp1
    )
    if defer:
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        shared = layer.mlp.shared_experts
        # Quantized shared MLPs may derive tensor scales across batch rows.
        defer = shared is not None and all(
            isinstance(proj.quant_method, UnquantizedLinearMethod)
            for proj in (shared.gate_up_proj, shared.down_proj)
        )
    token = _defer_shared_experts.set(defer)
    try:
        yield
    finally:
        _defer_shared_experts.reset(token)


@contextmanager
def _child_streams(model, layer, hidden_states, child_index):
    """Keep native attention and MoE fork/join streams local to each child."""
    if not get_platform().is_cuda or hidden_states.device.type != "cuda":
        yield
        return

    attn = layer.self_attn
    if hasattr(attn, "_bfa_alt_stream"):
        stream_attr = "_bfa_alt_stream"
    elif hasattr(attn, "_gate_alt_stream"):
        stream_attr = "_gate_alt_stream"
    else:
        stream_attr = None

    streams = getattr(model, "_afd_child_streams", None)
    key = (hidden_states.device, child_index)
    child_streams = None if streams is None else streams.get(key)
    if child_streams is None:
        # Full-graph warmup runs in model capture mode before actual capture.
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("K3 AFD child streams were not initialized in warmup")
        child_streams = tuple(
            torch.cuda.Stream(device=hidden_states.device) for _ in range(2)
        )
        if streams is None:
            model._afd_child_streams = streams = {}
        streams[key] = child_streams

    if stream_attr is not None:
        previous_projection = getattr(attn, stream_attr)
        setattr(attn, stream_attr, child_streams[0])
    if layer._is_moe_layer:
        previous_moe = layer.mlp.alt_stream
        layer.mlp.alt_stream = child_streams[1]
    try:
        # Native operations join before returning; their next side-stream use
        # waits on current again, protecting side-allocated output lifetimes.
        yield
    finally:
        if stream_attr is not None:
            setattr(attn, stream_attr, previous_projection)
        if layer._is_moe_layer:
            layer.mlp.alt_stream = previous_moe


def launch_experts(
    moe: KimiK3MoE,
    hidden_states: torch.Tensor,
    *,
    num_token_non_padded: Optional[torch.Tensor] = None,
    prefix_sum: Optional[torch.Tensor] = None,
) -> KimiK3MoEPending:
    routed_input, topk_output = moe._prepare_afd_route(
        hidden_states, num_token_non_padded
    )
    handle = moe.experts.dispatch_afd(routed_input, topk_output)
    shared_output = None
    shared_input = None
    if moe.shared_experts is not None and hidden_states.shape[0]:
        if _defer_shared_experts.get():
            shared_input = hidden_states
        else:
            # Consume borrowed DP gather buffers before another child reuses
            # them. Shared experts always read H, never the routed D input.
            with afd_shared_expert_scope(handle):
                shared_output = moe.shared_experts(hidden_states)
    return KimiK3MoEPending(handle, shared_output, prefix_sum, shared_input)


def run_shared_experts_batch(layer, pending: list[KimiK3MoEPending]):
    """Run a single shared MLP after all routed children of this layer launch."""
    active = [i for i, item in enumerate(pending) if item.shared_input is not None]
    if not active:
        return pending
    inputs = [pending[i].shared_input for i in active]
    sizes = [rows.shape[0] for rows in inputs]
    # Keep all child AG lanes reserved; one shared GEMM does not mean one lane.
    inputs = torch.cat(inputs, dim=0)
    with afd_shared_expert_scope(pending[active[0]].handle):
        outputs = layer.mlp.shared_experts(inputs).split(sizes)
    result = list(pending)
    for i, output in zip(active, outputs, strict=True):
        # Views retain this layer's output allocation until each finish; no
        # shared scratch can be overwritten by the next layer's first child.
        result[i] = replace(pending[i], shared_output=output, shared_input=None)
    return result


def finish_experts(moe: KimiK3MoE, pending: KimiK3MoEPending) -> torch.Tensor:
    if pending.shared_input is not None:
        raise RuntimeError("K3 deferred shared experts must run before combine")
    return moe._finish_afd_output(
        moe.experts.combine_afd(pending.handle),
        pending.shared_output,
        pending.prefix_sum,
    )


def _own_collective_output(hidden_states: torch.Tensor) -> torch.Tensor:
    # Tuned TP gathers can return storage reused by the next child.
    if k3_ar_fusion.find_mc_ptr(hidden_states) is not None:
        return hidden_states.clone()
    return hidden_states


def forward_experts(
    moe: KimiK3MoE,
    hidden_states: torch.Tensor,
    prefix_sum: Optional[torch.Tensor],
    num_token_non_padded: Optional[torch.Tensor],
    forward_batch: Optional[ForwardBatch],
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
        return finish_experts(
            moe,
            launch_experts(
                moe,
                hidden_states,
                num_token_non_padded=num_token_non_padded,
                prefix_sum=prefix_sum,
            ),
        )
    routed_input, topk_output = moe._prepare_afd_route(
        hidden_states, num_token_non_padded
    )
    # The placeholder's synchronous path also handles empty ranks and
    # autotune dummy forwards before the A/F dispatcher exists.
    routed = moe.experts(routed_input, topk_output)
    shared_output = (
        moe.shared_experts(hidden_states)
        if moe.shared_experts is not None and hidden_states.shape[0]
        else None
    )
    return moe._finish_afd_output(routed, shared_output, prefix_sum)


def forward_microbatch(
    model: KimiK3LinearModel,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
):
    from sglang.srt.afd.microbatch_overlap import (
        run_afd_microbatch_serial_layers,
        run_afd_microbatch_wavefront,
        split_afd_residual_stream,
    )

    if model.pp_group.world_size != 1:
        raise ValueError("Kimi-K3 AFD microbatches require pipeline size one.")
    children = forward_batch.afd_microbatch_children
    child_states = split_afd_residual_stream(hidden_states, forward_batch)
    for child in children:
        # These are fresh embedding inputs, not a pipeline handoff.
        residual_batch.start(child)
    zero_allocator = BumpAllocator(
        buffer_size=(model.end_layer - model.start_layer) * 2 * len(children),
        dtype=torch.float32,
        device=hidden_states.device,
    )
    child_banks = [model._new_attn_bank(hidden) for hidden in child_states]
    child_captures = [AuxHiddenStateList() for _ in children]
    captures = model.dspark_layers_to_capture or ()
    captures_at_input = model.attn_bank is None

    def input_captures(layer, child_index):
        return (
            child_captures[child_index]
            if captures_at_input and layer.layer_idx - 1 in captures
            else None
        )

    def capture_output(layer, child, hidden, child_index):
        if not captures_at_input and layer.layer_idx in captures:
            # DSpark needs the next consumer's bank mixture, not the raw
            # layer output. Own it before another layer changes the bank.
            child_captures[child_index].capture(
                model._dspark_capture_stream(layer.layer_idx, hidden, child)
            )
        return hidden

    def forward_child_layer(layer, child, hidden, child_index):
        with (
            model._use_attn_bank(child_banks[child_index]),
            _child_streams(model, layer, hidden, child_index),
        ):
            hidden = layer(
                positions=child.positions,
                hidden_states=hidden,
                forward_batch=child,
                zero_allocator=zero_allocator,
                capture_gathered=input_captures(layer, child_index),
            )
            return capture_output(layer, child, hidden, child_index)

    def launch_child_layer(layer, child, hidden, child_index):
        with (
            model._use_attn_bank(child_banks[child_index]),
            _child_streams(model, layer, hidden, child_index),
            _shared_expert_batch_scope(layer, child, len(children)),
        ):
            return layer.forward_afd_microbatch_launch(
                hidden,
                child,
                zero_allocator,
                capture_gathered=input_captures(layer, child_index),
            )

    def finish_child_layer(layer, child, pending, child_index):
        with model._use_attn_bank(child_banks[child_index]):
            hidden = layer.forward_afd_microbatch_finish(pending, child)
            if layer.layer_idx == end - 1:
                owned = _own_collective_output(hidden)
                if owned is not hidden:
                    residual_batch.fold(hidden, child)
                    hidden = residual_batch.set_written(owned, child)
            return capture_output(layer, child, hidden, child_index)

    # Dense layers run locally. Each contiguous MoE span uses the existing
    # AFD wavefront, also preserving configs with an interleaved dense layer.
    start = model.start_layer
    while start < model.end_layer:
        moe = model.layers[start]._is_moe_layer
        end = start + 1
        while end < model.end_layer and model.layers[end]._is_moe_layer == moe:
            end += 1
        if moe:
            child_states = run_afd_microbatch_wavefront(
                layers=model.layers,
                start_layer=start,
                end_layer=end,
                forward_batch=forward_batch,
                child_states=child_states,
                launch_child_layer=launch_child_layer,
                finish_child_layer=finish_child_layer,
                after_launch_layer=run_shared_experts_batch,
            )
        else:
            child_states = run_afd_microbatch_serial_layers(
                layers=model.layers,
                start_layer=start,
                end_layer=end,
                forward_batch=forward_batch,
                child_states=child_states,
                forward_child_layer=forward_child_layer,
            )
        start = end

    outputs = []
    for index, (hidden, child) in enumerate(zip(child_states, children, strict=True)):
        with model._use_attn_bank(child_banks[index]):
            output = residual_batch.final_norm(
                hidden,
                child,
                model._final_read,
                capture=(
                    child_captures[index].capture
                    if captures_at_input and model.end_layer - 1 in captures
                    else None
                ),
                skip_empty=True,
            )
            outputs.append(_own_collective_output(output))
    hidden_states = torch.cat(outputs)
    # final_norm consumed each child's stream. The parent has no pending
    # residual update; its output is already the terminal bank read.
    forward_batch.residual_stream = None
    if model.dspark_layers_to_capture is None:
        return hidden_states
    aux_hidden_states = (
        AuxHiddenStatePacker.for_batch(forward_batch, len(captures))
        if model.packs_aux_hidden_states
        else AuxHiddenStateList()
    )
    # Merge by capture layer, then parent token range. Verify children
    # slice whole requests, so this also preserves request/draft-token order.
    for capture in zip(*child_captures, strict=True):
        aux_hidden_states.capture(torch.cat(capture), owned=True)
    return (
        hidden_states,
        (
            aux_hidden_states.finalize()
            if model.packs_aux_hidden_states
            else aux_hidden_states
        ),
    )
