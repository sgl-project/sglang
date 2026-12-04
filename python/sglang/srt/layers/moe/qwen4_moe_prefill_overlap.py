"""Graph-captured BF16 TP reduction for Qwen4's separate shared expert."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.srt.layers.moe.topk import StandardTopKOutput, TopKOutputFormat
from sglang.srt.layers.moe.utils import post_experts_sum_is_one_all_reduce
from sglang.srt.model_executor.runner.qwen4_prefill_overlap import SUPPORTED_TP_SIZE
from sglang.srt.utils import is_cuda

if TYPE_CHECKING:
    from sglang.srt.model_executor.runner.qwen4_prefill_overlap import (
        Qwen4PrefillOverlap,
    )
    from sglang.srt.models.qwen4_exp import Qwen4ExpLayerExtensionMixin

_is_cuda = is_cuda()


def supports_qwen4_moe_overlap(layer: Qwen4ExpLayerExtensionMixin) -> bool:
    """Check the loaded producer before admitting the distributed graph."""
    from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock

    mlp = layer.mlp
    return (
        _is_cuda
        and type(mlp) is Qwen2MoeSparseMoeBlock
        and mlp.tp_size == SUPPORTED_TP_SIZE
        and not mlp.reduce_results
        and not mlp._use_mega_moe
        and not mlp.enable_shared_expert_fusion
        and mlp.shared_expert is not None
        and mlp.shared_expert_gate is not None
        and mlp.topk.topk_config.output_format is TopKOutputFormat.STANDARD
        and mlp.experts.supports_modelopt_fp4_output()
        and post_experts_sum_is_one_all_reduce()
    )


def run_qwen4_moe_overlap(
    layer: Qwen4ExpLayerExtensionMixin,
    hidden_states: torch.Tensor,
    overlap: Qwen4PrefillOverlap,
) -> torch.Tensor:
    """Reduce disjoint, fully combined BF16 row ranges on the graph's stream."""
    from sglang.kernels.ops.elementwise.elementwise import fused_gate_sigmoid_mul_add

    chunk_rows = overlap.chunk_rows
    if (
        hidden_states.ndim != 2
        or not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or hidden_states.shape[0] != chunk_rows * len(overlap.ar2_events)
    ):
        raise ValueError("Qwen4 MoE overlap input does not match the BF16 chunk plan")

    mlp = layer.mlp
    compute = torch.cuda.current_stream(hidden_states.device)
    experts = overlap.ar2_compute
    comm = overlap.comm
    # Keep routed experts at the native size. Later shared expert chunks can
    # run while communication reduces the preceding chunks.
    output = torch.empty_like(hidden_states)
    experts.wait_stream(compute)
    if not torch.cuda.is_current_stream_capturing():
        hidden_states.record_stream(experts)
        output.record_stream(experts)
        output.record_stream(comm)

    with torch.cuda.stream(experts):
        router_logits, _ = mlp.gate(hidden_states)
        routes = mlp.topk(hidden_states, router_logits)
        if type(routes) is not StandardTopKOutput:
            raise RuntimeError("Qwen4 MoE overlap requires standard Top-K output")
        mlp.experts.forward_modelopt_fp4_into(hidden_states, routes, output)

    gate = mlp.shared_expert_gate.weight.squeeze()
    for index, (ready, done) in enumerate(overlap.ar2_events):
        part = slice(index * chunk_rows, (index + 1) * chunk_rows)
        hidden_piece = hidden_states[part]
        target = output[part]
        shared_output = mlp._forward_shared_experts(
            hidden_piece.clone(), apply_gate=False
        )
        if (
            shared_output is None
            or shared_output.shape != target.shape
            or shared_output.dtype != target.dtype
            or shared_output.device != target.device
            or not shared_output.is_contiguous()
        ):
            raise RuntimeError(
                "Qwen4 MoE overlap requires a separate BF16 shared output"
            )
        if index == 0:
            compute.wait_stream(experts)
        fused_gate_sigmoid_mul_add(hidden_piece, gate, shared_output, target)
        ready.record(compute)
        with torch.cuda.stream(comm):
            comm.wait_event(ready)
            overlap.reduce(target)
            done.record(comm)

    for _, done in overlap.ar2_events:
        compute.wait_event(done)
    return output
