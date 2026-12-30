"""Bound local NPU prefill MoE activations after routing has been computed."""

import torch

from sglang.srt.hardware_backend.npu.utils import is_npu_arch22
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.runtime_context import get_disagg, get_lora

# The 910B4 full-model comparison used 256-row tiles on 1,024-row forwards.
_TILE_TOKENS = 256
_MIN_PREFILL_TOKENS = 1024


def should_tile_prefill_moe(layer, inputs, routes) -> bool:
    if (
        torch.compiler.is_compiling()
        or inputs.device.type != "npu"
        or inputs.dtype != torch.bfloat16
        or inputs.shape[0] < _MIN_PREFILL_TOKENS
        or get_disagg().disaggregation_mode != "prefill"
        or not isinstance(routes, StandardTopKOutput)
        or not is_npu_arch22()
        or get_is_capture_mode()
        or is_in_tc_piecewise_cuda_graph()
        or get_lora().enable_lora
    ):
        return False

    experts = layer.experts
    dispatcher = experts.dispatcher
    if (
        not isinstance(dispatcher, StandardDispatcher)
        or not get_moe_a2a_backend().is_none()
        or dispatcher.fp4_allgather
        or dispatcher._original_dispatch_func is not None
        or dispatcher._original_combine_func is not None
        or experts.moe_ep_size != 1
        or experts.reduce_results
        or experts._dwdp_bound
        or layer._fuse_shared_experts_inside_sbo
        or routes.topk_ids.shape[0] != inputs.shape[0]
        or routes.topk_weights.shape != routes.topk_ids.shape
        or (
            routes.router_logits is not None
            and routes.router_logits.shape[0] != inputs.shape[0]
        )
        or torch.npu.is_current_stream_capturing()
    ):
        return False

    # Estimate a BF16 routed activation or gate/up projection. Reuse cached
    # allocator blocks before asking the driver how much free HBM remains.
    width = max(inputs.shape[1], 2 * experts.intermediate_size_per_partition)
    workspace_bytes = routes.topk_ids.numel() * width * inputs.element_size()
    # Active bytes include blocks awaiting completion on another stream.
    # Some pluggable allocators do not report native caching-allocator stats.
    try:
        stats = torch.npu.memory_stats(inputs.device)
    except RuntimeError:
        return False
    reserved = stats.get("reserved_bytes.all.current")
    active = stats.get("active_bytes.all.current")
    if reserved is None or active is None:
        return False
    reusable = reserved - active
    if workspace_bytes <= reusable:
        return False
    free_bytes, _ = torch.npu.mem_get_info(inputs.device)
    return workspace_bytes > free_bytes + reusable


def tiled_experts(experts, inputs, routes, tile_tokens: int):
    if tile_tokens <= 0:
        raise ValueError("MoE tile size must be positive")
    output = torch.empty_like(inputs)
    for start in range(0, inputs.shape[0], tile_tokens):
        rows = slice(start, start + tile_tokens)
        tile_routes = routes._replace(
            topk_weights=routes.topk_weights[rows],
            topk_ids=routes.topk_ids[rows],
            router_logits=(
                None if routes.router_logits is None else routes.router_logits[rows]
            ),
        )
        result = experts(inputs[rows], tile_routes)
        if result.shape != output[rows].shape or result.dtype != output.dtype:
            raise RuntimeError(
                "Local prefill MoE must preserve activation shape and dtype"
            )
        output[rows].copy_(result)
    return output


def run_prefill_experts(layer, inputs, routes):
    if should_tile_prefill_moe(layer, inputs, routes):
        return tiled_experts(layer.experts, inputs, routes, _TILE_TOKENS)
    return layer.experts(inputs, routes)
