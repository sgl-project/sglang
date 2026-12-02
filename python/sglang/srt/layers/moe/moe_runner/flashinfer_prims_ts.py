from __future__ import annotations

from typing import Optional

import torch
from torch.nn import Module

from sglang.kernels.ops.moe.prims_ts_routes import prims_ts_token_routes
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    register_fused_func,
)
from sglang.srt.layers.moe.moe_runner.flashinfer_prims_ts_partition import (
    PARTITION_STRATEGY,
    PrimsTsPartition,
    PrimsTsPartitionShards,
    get_prims_ts_partition,
)
from sglang.srt.layers.moe.moe_runner.flashinfer_prims_ts_plans import (
    get_eager_plans,
    prims_ts_call_kwargs,
    prims_ts_untuned,
    untuned_default_tile_token_counts,
)
from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import get_activation_type
from sglang.srt.layers.moe.token_dispatcher.base import PermutedRoutes
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.runtime_context import get_buffer

_PREFILL_TUNE_MAX_TOKENS = 16384


class FlashInferPrimsTsMoeQuantInfo(MoeQuantInfo):
    def __init__(
        self,
        *,
        w13_weight: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_scale: torch.Tensor,
        num_experts: int,
        num_local_experts: int,
        intermediate_size: int,
        partition_shards: Optional[PrimsTsPartitionShards] = None,
        output_scales: Optional[torch.Tensor] = None,
    ) -> None:
        self.w13_weight = w13_weight
        self.w13_scale = w13_scale
        self.w2_weight = w2_weight
        self.w2_scale = w2_scale
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.intermediate_size = intermediate_size
        self.partition_shards = partition_shards
        self.output_scales = output_scales

    @property
    def is_mxfp4(self) -> bool:
        return self.output_scales is not None


@register_fused_func("none", "flashinfer_prims_ts")
def fused_experts_none_prims_ts(
    dispatch_output: StandardDispatchOutput,
    quant_info: FlashInferPrimsTsMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> PermutedRoutes:
    _check_supported(quant_info, runner_config, a2a="none")
    activation_type = get_activation_type(
        runner_config.activation, is_gated=runner_config.is_gated
    )
    hidden_states = dispatch_output.hidden_states
    if hidden_states.dtype != torch.bfloat16:
        raise ValueError(
            "flashinfer_prims_ts with --moe-a2a-backend none quantizes BF16 "
            f"activations itself; got {hidden_states.dtype}."
        )
    _maybe_run_untuned_tiles(
        hidden_states,
        quant_info,
        activation_type=activation_type,
        problems=((runner_config.top_k, _PREFILL_TUNE_MAX_TOKENS),),
    )
    x_q, x_scale = sglang_per_token_group_quant_fp8(
        hidden_states,
        32,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    topk_output = dispatch_output.topk_output
    return _run_token_routes(
        x_q,
        x_scale,
        topk_output.topk_ids,
        topk_output.topk_weights,
        quant_info,
        activation_type=activation_type,
    )


def _check_supported(
    quant_info: FlashInferPrimsTsMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    *,
    a2a: str,
) -> None:
    if not runner_config.no_combine:
        raise NotImplementedError(
            f"flashinfer_prims_ts with --moe-a2a-backend {a2a} returns unweighted "
            "routes for the model to finalize (no_combine); this model weights "
            "them in the runner."
        )
    if quant_info.num_experts < quant_info.num_local_experts + runner_config.top_k:
        raise ValueError(
            f"flashinfer_prims_ts with --moe-a2a-backend {a2a} needs at least "
            "top_k experts outside each rank (expert parallelism)."
        )


def _run_token_routes(
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    quant_info: FlashInferPrimsTsMoeQuantInfo,
    *,
    activation_type: int,
) -> PermutedRoutes:
    num_tokens = hidden_states.shape[0]
    scale_u8, packed_ids = prims_ts_token_routes(
        hidden_states_scale,
        topk_ids,
        num_local_experts=quant_info.num_local_experts,
        sentinel_expert=quant_info.num_local_experts,
    )
    if num_tokens == 0:
        rows = torch.empty(
            (0, hidden_states.shape[1]),
            dtype=torch.bfloat16,
            device=hidden_states.device,
        )
        route_rows = packed_ids.view(-1)
    else:
        rows, route_rows = _run_prims_ts(
            hidden_states,
            scale_u8,
            packed_ids,
            quant_info,
            activation_type=activation_type,
            tune_max_num_tokens=_PREFILL_TUNE_MAX_TOKENS,
        )
    return PermutedRoutes(
        hidden_states=rows,
        route_rows=route_rows.reshape(-1),
        route_experts=topk_ids.reshape(-1),
        route_weights=topk_weights.reshape(-1),
        top_k=topk_ids.shape[1],
        num_out_rows=num_tokens,
    )


def _run_prims_ts(
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    packed_ids: torch.Tensor,
    quant_info: FlashInferPrimsTsMoeQuantInfo,
    *,
    activation_type: int,
    tune_max_num_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    from flashinfer.autotuner import AutoTuner

    if quant_info.is_mxfp4:
        hidden_states_scale = hidden_states_scale.view(torch.float8_e4m3fn)
    plans = get_eager_plans()
    if AutoTuner.get().is_tuning_mode:
        plans.clear()
    elif not torch.cuda.is_current_stream_capturing() and plans.enabled:
        out = plans.run(
            hidden_states,
            hidden_states_scale,
            packed_ids,
            quant_info,
            activation_type=activation_type,
            tune_max_num_tokens=tune_max_num_tokens,
        )
        if out is not None:
            return out
    if quant_info.partition_shards is not None:
        return _run_prims_ts_partitioned(
            hidden_states,
            hidden_states_scale,
            packed_ids,
            quant_info,
            activation_type=activation_type,
            tune_max_num_tokens=tune_max_num_tokens,
        )
    if quant_info.is_mxfp4:
        from flashinfer.fused_moe import prims_ts_fp4_block_scale_routed_moe

        scales = quant_info.output_scales
        rows, _, route_rows = prims_ts_fp4_block_scale_routed_moe(
            packed_ids,
            None,
            hidden_states,
            hidden_states_scale,
            quant_info.w13_weight,
            quant_info.w13_scale,
            None,
            None,
            None,
            None,
            quant_info.w2_weight,
            quant_info.w2_scale,
            None,
            scales,
            scales,
            scales,
            tune_max_num_tokens=tune_max_num_tokens,
            **prims_ts_call_kwargs(
                quant_info, top_k=packed_ids.shape[1], activation_type=activation_type
            ),
        )
        return rows, route_rows
    from flashinfer.fused_moe import prims_ts_fp8_block_scale_routed_moe

    rows, _, route_rows = prims_ts_fp8_block_scale_routed_moe(
        packed_ids,
        None,
        hidden_states,
        hidden_states_scale,
        quant_info.w13_weight,
        quant_info.w13_scale,
        quant_info.w2_weight,
        quant_info.w2_scale,
        tune_max_num_tokens=tune_max_num_tokens,
        **prims_ts_call_kwargs(
            quant_info, top_k=packed_ids.shape[1], activation_type=activation_type
        ),
    )
    return rows, route_rows


def _run_prims_ts_partitioned(
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    packed_ids: torch.Tensor,
    quant_info: FlashInferPrimsTsMoeQuantInfo,
    *,
    activation_type: int,
    tune_max_num_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    shards = quant_info.partition_shards
    if quant_info.is_mxfp4:
        from flashinfer.fused_moe import prims_ts_fp4_block_scale_moe_partitioned

        scales = quant_info.output_scales
        rows, _, route_rows = prims_ts_fp4_block_scale_moe_partitioned(
            routing_logits=None,
            routing_bias=None,
            topk_ids=packed_ids,
            topk_weights=None,
            hidden_states=hidden_states,
            hidden_states_scale=hidden_states_scale,
            gemm1_weights=list(shards.fc1),
            gemm1_weights_scale=list(shards.fc1_scale),
            gemm2_weights=list(shards.fc2),
            gemm2_weights_scale=list(shards.fc2_scale),
            output1_scale_scalar=scales,
            output1_scale_gate_scalar=scales,
            output2_scale_scalar=scales,
            partition_resources=_partition(hidden_states).resources,
            partition_strategy=PARTITION_STRATEGY,
            tune_max_num_tokens=tune_max_num_tokens,
            **prims_ts_call_kwargs(
                quant_info, top_k=packed_ids.shape[1], activation_type=activation_type
            ),
        )
        return rows, route_rows
    from flashinfer.fused_moe import prims_ts_fp8_block_scale_moe_partitioned

    rows, _, route_rows = prims_ts_fp8_block_scale_moe_partitioned(
        routing_logits=None,
        routing_bias=None,
        topk_ids=packed_ids,
        expert_weights=None,
        hidden_states=hidden_states,
        hidden_states_scale=hidden_states_scale,
        gemm1_weights=list(shards.fc1),
        gemm1_weights_scale=list(shards.fc1_scale),
        gemm2_weights=list(shards.fc2),
        gemm2_weights_scale=list(shards.fc2_scale),
        partition_resources=_partition(hidden_states).resources,
        partition_strategy=PARTITION_STRATEGY,
        tune_max_num_tokens=tune_max_num_tokens,
        **prims_ts_call_kwargs(
            quant_info, top_k=packed_ids.shape[1], activation_type=activation_type
        ),
    )
    return rows, route_rows


def _partition(hidden_states: torch.Tensor) -> PrimsTsPartition:
    partition = get_prims_ts_partition(hidden_states.device.index)
    if not (partition is not None):
        raise ValueError("partition shards without a partition")
    return partition


def _maybe_run_untuned_tiles(
    hidden_states: torch.Tensor,
    quant_info: FlashInferPrimsTsMoeQuantInfo,
    *,
    activation_type: int,
    problems: tuple[tuple[int, int], ...],
) -> None:
    from flashinfer.autotuner import AutoTuner

    if not AutoTuner.get().is_tuning_mode or not prims_ts_untuned(quant_info):
        return
    partitioned = quant_info.partition_shards is not None
    for routes_per_token, max_num_tokens in problems:
        if (partitioned, routes_per_token) in get_buffer(
            "flashinfer_prims_ts_untuned_tiles", set
        ):
            continue
        get_buffer("flashinfer_prims_ts_untuned_tiles", set).add(
            (partitioned, routes_per_token)
        )
        for num_tokens in untuned_default_tile_token_counts(
            quant_info, top_k=routes_per_token, max_num_tokens=max_num_tokens
        ):
            _run_placeholder_routes(
                hidden_states,
                quant_info,
                num_tokens=num_tokens,
                top_k=routes_per_token,
                activation_type=activation_type,
                tune_max_num_tokens=max_num_tokens,
            )


def _run_placeholder_routes(
    hidden_states: torch.Tensor,
    quant_info: FlashInferPrimsTsMoeQuantInfo,
    *,
    num_tokens: int,
    top_k: int,
    activation_type: int,
    tune_max_num_tokens: int,
) -> None:
    device = hidden_states.device
    hidden_size = hidden_states.shape[1]
    experts = (
        torch.arange(num_tokens * top_k, dtype=torch.int32, device=device)
        % quant_info.num_local_experts
    )
    _run_prims_ts(
        torch.zeros(
            (num_tokens, hidden_size), dtype=torch.float8_e4m3fn, device=device
        ),
        torch.full(
            (num_tokens, hidden_size // 32), 127, dtype=torch.uint8, device=device
        ),
        (experts.view(num_tokens, top_k) << 16) | 0x3F80,
        quant_info,
        activation_type=activation_type,
        tune_max_num_tokens=tune_max_num_tokens,
    )


def shuffle_mxfp4_moe_weights_for_prims_ts(layer: Module) -> None:
    from flashinfer import block_scale_interleave
    from flashinfer.fused_moe.core import get_w2_permute_indices_with_cache

    epilogue_tile_m = 128
    for weight, scale in (
        (layer.w13_weight.data, layer.w13_weight_scale.data),
        (layer.w2_weight.data, layer.w2_weight_scale.data),
    ):
        num_experts, rows, packed_k = weight.shape
        if (
            weight.dtype != torch.uint8
            or scale.dtype != torch.uint8
            or scale.shape != (num_experts, rows, packed_k * 2 // 32)
        ):
            raise ValueError(
                "flashinfer_prims_ts expects MXFP4 experts as packed uint8 E2M1 "
                f"and uint8 UE8M0 scales per 32; got {weight.dtype} "
                f"{tuple(weight.shape)} and {scale.dtype} {tuple(scale.shape)}"
            )
        if rows % 128 or (packed_k * 2) % 128:
            raise ValueError(
                "flashinfer_prims_ts MXFP4 experts need hidden and intermediate "
                f"sizes divisible by 128; got rows {rows}, K {packed_k * 2}"
            )
        weight_rows = get_w2_permute_indices_with_cache(
            get_buffer("flashinfer_prims_ts_shuffle_indices", dict),
            weight[0],
            epilogue_tile_m,
        ).to(weight.device)
        scale_rows = get_w2_permute_indices_with_cache(
            get_buffer("flashinfer_prims_ts_shuffle_indices", dict),
            scale[0],
            epilogue_tile_m,
            num_elts_per_sf=16,
        ).to(scale.device)
        for e in range(num_experts):
            weight[e].copy_(weight[e].index_select(0, weight_rows))
            scale[e].copy_(
                block_scale_interleave(scale[e].index_select(0, scale_rows))
                .view(torch.uint8)
                .reshape(rows, -1)
            )
