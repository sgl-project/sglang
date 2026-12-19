"""Ascend DeepGEMM adapter for ModelSlim W4A8 MXFP4 experts."""

from __future__ import annotations

import logging
from functools import cache
from typing import TYPE_CHECKING

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.moe.moe_runner.base import register_fused_func
from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
from sglang.srt.layers.moe.topk import TopKOutputChecker
from sglang.srt.runtime_context import get_buffer, get_parallel, get_resources

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.ascend import AscendQuantInfo
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput

logger = logging.getLogger(__name__)
_BUFFER_NAME = "ascend_deepgemm_mega_moe"


@cache
def _deepgemm():
    requirement = (
        "ascend_deepgemm requires DeepGEMM-Ascend "
        "fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7 and CANN 9.3.0."
    )
    try:
        import deep_gemm
    except (ImportError, OSError) as exc:
        raise RuntimeError(requirement) from exc
    # The CUDA distribution also imports as deep_gemm.
    if not all(
        callable(getattr(deep_gemm, name, None))
        for name in (
            "get_npu_arch",
            "SymmBuffer",
            "transform_weights_for_mega_moe",
            "fp8_fp4_mega_moe",
        )
    ):
        raise RuntimeError(requirement)
    return deep_gemm


def validate_layer(layer: torch.nn.Module, config: MoeRunnerConfig) -> None:
    if not is_npu_arch35():
        raise ValueError("ascend_deepgemm requires an Ascend 950 device.")
    _deepgemm()
    ep_size = layer.moe_ep_size
    if (
        layer.moe_tp_size != 1
        or not 2 <= ep_size < 256
        or config.num_experts != ep_size * config.num_local_experts
        or not 1 <= config.num_experts <= 1024
        or not 1 <= config.num_local_experts <= 512
    ):
        raise ValueError("ascend_deepgemm requires an even split of whole EP experts.")
    if (
        layer.with_bias
        or layer.reduce_results
        or config.num_fused_shared_experts
        or config.activation != "silu"
        or not config.is_gated
        or config.apply_router_weight_on_input
        or config.no_combine
        or config.gemm1_alpha is not None
        or config.gemm1_beta is not None
        or config.swiglu_limit is not None
        or config.gemm1_clamp_limit is not None
    ):
        raise ValueError(
            "ascend_deepgemm requires bias-free SwiGLU, separate shared experts, "
            "and rank-local combined output."
        )
    capacity = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    if (
        config.hidden_size <= 0
        or config.hidden_size % 512
        or config.intermediate_size_per_partition < 512
        or config.intermediate_size_per_partition % 256
        or config.top_k is None
        or not 1 <= config.top_k <= 32
        or not 0 < ep_size * capacity * config.top_k < (1 << 24)
    ):
        raise ValueError(
            "ascend_deepgemm received unsupported expert or workspace geometry."
        )


def _weight_pair(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        weight.ndim != 3
        or weight.dtype not in (torch.uint8, torch.int8)
        or scale.dtype != torch.uint8
        or scale.shape != (*weight.shape[:-1], weight.shape[-1] // 16)
        or scale.shape[-1] % 2
    ):
        raise ValueError(
            "ascend_deepgemm expects packed FP4 weights and block-32 E8M0 scales."
        )
    return weight.contiguous().view(torch.int8), scale.contiguous().view(torch.int16)


def prepare_weights(layer: torch.nn.Module) -> None:
    if getattr(layer, "_ascend_deepgemm_weights_ready", False):
        return
    (w13, s13), (w2, s2) = _deepgemm().transform_weights_for_mega_moe(
        _weight_pair(layer.w13_weight, layer.w13_weight_scale),
        _weight_pair(layer.w2_weight, layer.w2_weight_scale),
    )
    layer.w13_weight.data = w13
    layer.w13_weight_scale.data = s13
    layer.w2_weight.data = w2
    layer.w2_weight_scale.data = s2
    layer._ascend_deepgemm_weights_ready = True


def _geometry(config: MoeRunnerConfig) -> tuple[int, int, int, int]:
    return (
        config.num_experts,
        config.top_k,
        config.hidden_size,
        config.intermediate_size_per_partition,
    )


def allocate_buffers(model: torch.nn.Module) -> None:
    layers = [
        layer
        for layer in model.modules()
        if getattr(layer, "use_ascend_deepgemm", False)
    ]
    if not layers:
        return
    geometries = {_geometry(layer.moe_runner_config) for layer in layers}
    if len(geometries) != 1 or not all(
        getattr(layer, "_ascend_deepgemm_weights_ready", False) for layer in layers
    ):
        raise ValueError(
            "ascend_deepgemm requires prepared layers with a common geometry."
        )

    group = get_parallel().moe_ep_group.device_group
    capacity = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    geometry = geometries.pop()
    buffers = get_buffer(_BUFFER_NAME, dict)
    if group not in buffers:
        experts, top_k, hidden, intermediate = geometry
        backend = group._get_backend(torch.device("npu"))
        if not backend.get_hccl_comm_name(group.rank(), init_comm=True):
            raise RuntimeError("Failed to initialize the ascend_deepgemm HCCL group.")
        buffer = _deepgemm().SymmBuffer(
            group,
            num_experts=experts,
            num_max_tokens_per_rank=capacity,
            num_topk=top_k,
            hidden=hidden,
            intermediate_hidden=intermediate,
        )
        buffers[group] = buffer
        logger.info("ascend_deepgemm workspace resident: %d bytes", buffer.num_bytes)
    buffer = buffers[group]
    if (
        buffer.num_experts,
        buffer.num_topk,
        buffer.hidden,
        buffer.intermediate_hidden,
        buffer.num_max_tokens_per_rank,
    ) != (*geometry, capacity):
        raise ValueError(
            "ascend_deepgemm requires one workspace geometry per EP group."
        )
    for layer in layers:
        layer._ascend_deepgemm_buffer = buffer


def destroy_buffers() -> None:
    buffers = get_resources().buffers.get(_BUFFER_NAME)
    if buffers:
        torch.npu.synchronize()
        for buffer in buffers.values():
            buffer.destroy()
        buffers.clear()


def _stage_inputs(x, topk, buffer) -> None:
    rows = x.size(0)
    if rows == 0:
        # Every EP rank must participate, including ranks with no routed rows.
        buffer.x[:1].view(torch.uint8).zero_()
        buffer.x_sf[:1].zero_()
        buffer.topk_idx[:1].fill_(-1)
        buffer.topk_weights[:1].zero_()
        return

    from sgl_kernel_npu.operators.quant import dynamic_mx_quant

    quantized, scale = dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
    buffer.x[:rows].copy_(quantized)
    packed_scale = scale.contiguous().view(torch.int16).reshape(rows, -1)
    buffer.x_sf[:rows].copy_(packed_scale)
    # The NPU router zeros padding weights using the replay-updated token count.
    # DeepGEMM counts routes by ID, so zero-weight rows must also drop their IDs.
    routing_weights = topk.topk_weights
    ids = buffer.topk_idx[:rows]
    ids.copy_(topk.topk_ids)
    ids.masked_fill_(routing_weights == 0, -1)
    buffer.topk_weights[:rows].copy_(routing_weights)


@register_fused_func("ascend_deepgemm", "ascend")
def fused_ascend_deepgemm(
    dispatch_output: StandardDispatchOutput,
    quant_info: AscendQuantInfo,
    config: MoeRunnerConfig,
) -> StandardCombineInput:
    x = dispatch_output.hidden_states
    if x.dtype != torch.bfloat16:
        raise ValueError("ascend_deepgemm requires BF16 hidden states.")
    topk = dispatch_output.topk_output
    if TopKOutputChecker.format_is_bypassed(topk):
        topk = topk.to_standard()
    buffer = config.layer._ascend_deepgemm_buffer
    rows = x.size(0)
    capacity = buffer.x.size(0)
    if max(rows, 1) > capacity:
        raise ValueError(
            f"ascend_deepgemm received {rows} rows with workspace capacity {capacity}."
        )
    _stage_inputs(x, topk, buffer)
    output = x.new_empty((max(rows, 1), x.size(1)))
    _deepgemm().fp8_fp4_mega_moe(
        output,
        (quant_info.w13_weight, quant_info.w13_weight_scale),
        (quant_info.w2_weight, quant_info.w2_weight_scale),
        buffer,
    )
    return StandardCombineInput(output[:rows])
