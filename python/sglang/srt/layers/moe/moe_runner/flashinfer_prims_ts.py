"""FlashInfer Prims-TS MXFP8 or MXFP4 routed experts with MXFP8 activations
(SM100/SM103/SM107) under all-reduce EP (--moe-a2a-backend none).

Every token with its top-k local experts (-1: another rank's) becomes
Prims-TS's precomputed routing, with the activations quantized here. Prims-TS
runs both GEMMs (do_finalize=False) and returns one unweighted output row per
local route in its expert-grouped order, with each route's row index; the model
finalizes those routes into the combine input (PermutedRoutes).

Experts are MXFP8 (E4M3, UE8M0 per 32; FlashInfer's fp8_block_scale kind) or
MXFP4 (packed E2M1, UE8M0 per 32; its mxfp4_mxfp8 kind) in the shuffled MajorK
layout the TRT-LLM-gen MoE kernels read (align_mxfp8_moe_weights_for_flashinfer_trtllm,
shuffle_mxfp4_moe_weights_for_prims_ts).
"""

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
    EAGER_PLANS,
    prims_ts_call_kwargs,
    prims_ts_untuned,
    untuned_default_tile_token_counts,
)
from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import get_activation_type
from sglang.srt.layers.moe.token_dispatcher.base import PermutedRoutes
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput

# Autotune bucket ceiling. All-reduce EP rows: the batch's tokens, at most a
# 16384-token chunk.
_PREFILL_TUNE_MAX_TOKENS = 16384

# (partitioned, routes per token) whose untuned default tiles ran in this process.
_UNTUNED_TILES_RUN: set[tuple[bool, int]] = set()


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
        # With partition_shards the experts live only there (w13/w2 are empty).
        self.w13_weight = w13_weight
        self.w13_scale = w13_scale
        self.w2_weight = w2_weight
        self.w2_scale = w2_scale
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.intermediate_size = intermediate_size
        self.partition_shards = partition_shards
        # MXFP4 experts (mxfp4_mxfp8): FlashInfer's per-expert FC1 / FC2 output
        # scales, all ones ([num_local_experts] fp32; the block scales carry the
        # magnitudes). None: MXFP8 experts (fp8_block_scale).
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
    """All-reduce EP: every rank holds all tokens, runs the routes to its local
    experts and leaves the cross-rank sum to the model's all-reduce."""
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
    # MXFP8 activations as DeepGEMM's runner quantizes them (UE8M0 per 32,
    # packed four per int32); the route kernel unpacks the scales.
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
    # Routes to other ranks' experts are renamed to ids past the local ones.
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
    """Token rows (every token under all-reduce EP) with their top-k local
    experts, -1 for another rank's."""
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
    """Both expert GEMMs of every local route; returns the bf16 output rows in
    Prims-TS's expert-grouped order and each route's row there (-1: none)."""
    from flashinfer.autotuner import AutoTuner

    if quant_info.is_mxfp4:
        # The MXFP4 x MXFP8 ops take the UE8M0 activation scales as float8_e4m3fn.
        hidden_states_scale = hidden_states_scale.view(torch.float8_e4m3fn)
    if AutoTuner.get().is_tuning_mode:
        # Plans hold tactics; tuning may change them.
        EAGER_PLANS.clear()
    elif not torch.cuda.is_current_stream_capturing() and EAGER_PLANS.enabled:
        out = EAGER_PLANS.run(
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
    """_run_prims_ts on the two locality-domain halves; the same rows, bitwise."""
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
    assert partition is not None, "partition shards without a partition"
    return partition


def _maybe_run_untuned_tiles(
    hidden_states: torch.Tensor,
    quant_info: FlashInferPrimsTsMoeQuantInfo,
    *,
    activation_type: int,
    problems: tuple[tuple[int, int], ...],
) -> None:
    """In the autotune pass, with the Prims-TS ops left untuned, run every
    untuned default tile of each (routes per token, most rows) problem once:
    a tile's kernels compile on first use (seconds each with a cold JIT cache),
    which would otherwise stall the first requests that need it."""
    from flashinfer.autotuner import AutoTuner

    if not AutoTuner.get().is_tuning_mode or not prims_ts_untuned(quant_info):
        return
    partitioned = quant_info.partition_shards is not None
    for routes_per_token, max_num_tokens in problems:
        if (partitioned, routes_per_token) in _UNTUNED_TILES_RUN:
            continue
        _UNTUNED_TILES_RUN.add((partitioned, routes_per_token))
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
    """Zero tokens whose routes cycle over the local experts."""
    device = hidden_states.device
    hidden_size = hidden_states.shape[1]
    experts = (
        torch.arange(num_tokens * top_k, dtype=torch.int32, device=device)
        % quant_info.num_local_experts
    )
    _run_prims_ts(
        # MXFP8 zeros, whatever the caller's activations (BF16 under all-reduce EP).
        torch.zeros(
            (num_tokens, hidden_size), dtype=torch.float8_e4m3fn, device=device
        ),
        # UE8M0 127 is a scale of 1.
        torch.full(
            (num_tokens, hidden_size // 32), 127, dtype=torch.uint8, device=device
        ),
        (experts.view(num_tokens, top_k) << 16) | 0x3F80,
        quant_info,
        activation_type=activation_type,
        tune_max_num_tokens=tune_max_num_tokens,
    )


# Row permutations of the shuffled MajorK layout, by tensor shape (shared by all layers).
_MXFP4_SHUFFLE_INDICES: dict = {}


def shuffle_mxfp4_moe_weights_for_prims_ts(layer: Module) -> None:
    """Re-lay a layer's MXFP4 experts in place for FlashInfer's MXFP4 MoE
    (TRT-LLM-gen / Prims-TS shuffled MajorK).

    In: the checkpoint layout (python/sglang/quantize_ergo_checkpoint.py), packed
    E2M1 ``[E, rows, K / 2]`` uint8 (element 2j in the low nibble of byte j) and
    UE8M0 ``[E, rows, K / 32]`` uint8 scales, for w13 (rows = intermediate) and
    w2 (rows = hidden). Out, same shapes and dtypes: each expert's rows permuted
    per 128-row epilogue tile, its scale rows permuted the same way and then
    128x4 block-interleaved. Non-gated experts only: FC1 has no gate/up rows to
    reorder.
    """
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
            _MXFP4_SHUFFLE_INDICES, weight[0], epilogue_tile_m
        ).to(weight.device)
        scale_rows = get_w2_permute_indices_with_cache(
            _MXFP4_SHUFFLE_INDICES, scale[0], epilogue_tile_m, num_elts_per_sf=16
        ).to(scale.device)
        for e in range(num_experts):
            weight[e].copy_(weight[e].index_select(0, weight_rows))
            scale[e].copy_(
                block_scale_interleave(scale[e].index_select(0, scale_rows))
                .view(torch.uint8)
                .reshape(rows, -1)
            )
