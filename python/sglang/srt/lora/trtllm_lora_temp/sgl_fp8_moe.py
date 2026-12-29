"""FP8 MoE dispatch using LoRA-capable block-scale wrappers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        FlashInferTrtllmFp8MoeQuantInfo,
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardCombineInput,
        StandardDispatchOutput,
    )


def fused_experts_fp8_sgl(
    dispatch_output: StandardDispatchOutput,
    quant_info: FlashInferTrtllmFp8MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    # Lazy (call-time) imports so this module never triggers the flashinfer_trtllm
    # <-> quantization import cycle at load time.
    from flashinfer.fused_moe import Fp8QuantizationType

    from sglang.kernels.ops.lora.moe.trtllm_lora_temp.topk_pack import fused_pack_topk
    from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        use_symmetric_memory,
    )
    from sglang.srt.layers.dp_attention import is_allocation_symmetric
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
    from sglang.srt.layers.moe.topk import TopKOutputChecker
    from sglang.srt.layers.moe.utils import RoutingMethodType
    from sglang.srt.lora.trtllm_lora_temp.experimental_sgl_trtllm_moe import (
        sgl_trtllm_fp8_block_scale_routed_moe_wrapper as trtllm_fp8_block_scale_routed_moe_wrapper,
    )
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.utils.triton_utils import next_power_of_2

    assert not runner_config.no_combine, "no_combine is not supported for flashinfer."

    hidden_states = dispatch_output.hidden_states
    topk_output = dispatch_output.topk_output

    routing_method_type = quant_info.routing_method_type
    assert quant_info.weight_block_k is not None
    assert quant_info.w13_weight_scale_inv is not None
    assert quant_info.w2_weight_scale_inv is not None

    a_q, a_sf = per_token_group_quant_fp8(hidden_states, quant_info.weight_block_k)
    a_sf_t = a_sf.t().contiguous()

    # Allocate output inside symmetric memory context
    with use_symmetric_memory(
        get_parallel().tp_group, disabled=not is_allocation_symmetric()
    ):
        symm_output = torch.empty(
            hidden_states.shape[0],
            hidden_states.shape[1],
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

    # Move kernel call outside context manager to avoid graph breaks
    # during torch.compile for piecewise cuda graph.
    # Use custom op wrapper for torch.compile compatibility.
    assert runner_config.top_k is not None, (
        "runner_config.top_k is required for flashinfer_trtllm_routed."
    )
    assert TopKOutputChecker.format_is_standard(topk_output)
    packed_topk_ids = fused_pack_topk(
        topk_ids=topk_output.topk_ids,
        topk_weights=topk_output.topk_weights,
    )

    output = trtllm_fp8_block_scale_routed_moe_wrapper(
        topk_ids=packed_topk_ids,
        routing_bias=None,
        hidden_states=a_q,
        hidden_states_scale=a_sf_t,
        gemm1_weights=quant_info.w13_weight,
        gemm1_weights_scale=quant_info.w13_weight_scale_inv,
        gemm2_weights=quant_info.w2_weight,
        gemm2_weights_scale=quant_info.w2_weight_scale_inv,
        num_experts=quant_info.global_num_experts,
        top_k=runner_config.top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=quant_info.intermediate_size,
        local_expert_offset=quant_info.local_expert_offset,
        local_num_experts=quant_info.local_num_experts,
        routed_scaling_factor=(
            runner_config.routed_scaling_factor
            if runner_config.routed_scaling_factor is not None
            else 1.0
        ),
        routing_method_type=(
            RoutingMethodType.TopK
            if routing_method_type == RoutingMethodType.DeepSeekV3
            else routing_method_type
        ),
        use_shuffled_weight=False,
        tune_max_num_tokens=next_power_of_2(a_q.shape[0]),
        fp8_quantization_type=int(Fp8QuantizationType.DeepSeekFp8),
        activation_type=quant_info.activation_type,
    )
    # TODO: Once https://github.com/flashinfer-ai/flashinfer/issues/2703 is fixed, pass output to moe kernel and remove this copy.
    symm_output.copy_(output)
    output = symm_output

    return StandardCombineInput(hidden_states=output)
