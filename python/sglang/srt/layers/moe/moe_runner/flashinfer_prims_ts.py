# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""FlashInfer Prims-TS MXFP4 routed experts with MXFP8 activations
(SM100/SM103/SM107) under all-reduce EP (--moe-a2a-backend none).

Every token with its top-k local experts (-1: another rank's) becomes
Prims-TS's precomputed routing, with the activations quantized here. Prims-TS
runs both GEMMs (do_finalize=False) and returns one unweighted output row per
local route in its expert-grouped order, with each route's row index; the model
finalizes those routes into the combine input (PermutedRoutes).

Experts are MXFP4 (packed E2M1, UE8M0 per 32; FlashInfer's mxfp4_mxfp8 kind) in
the shuffled MajorK layout the TRT-LLM-gen MoE kernels read
(shuffle_mxfp4_moe_weights_for_prims_ts). Non-gated (ReLU2) experts only.
"""

from __future__ import annotations

import functools
import logging
import math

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
    PrimsTsPartitionShards,
    get_prims_ts_partition,
)
from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import get_activation_type
from sglang.srt.layers.moe.token_dispatcher.base import PermutedRoutes
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput

logger = logging.getLogger(__name__)

# Autotune bucket ceiling. All-reduce EP rows: the batch's tokens, at most a
# 16384-token chunk.
_PREFILL_TUNE_MAX_TOKENS = 16384

# FlashInfer's MXFP4 x MXFP8 Prims-TS ops. Startup autotune leaves them to
# their untuned default tile (on Ergo shapes within a few percent of the tuned
# tactics, and tuning costs minutes at startup); the untuned tiles are compiled
# in the autotune pass instead (_maybe_run_untuned_tiles).
PRIMS_TS_MXFP4_OPS = frozenset(
    (
        "flashinfer::prims_ts_fp4_block_scale_moe",
        "flashinfer::prims_ts_fp4_block_scale_moe_partitioned",
    )
)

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
        output_scales: torch.Tensor,
        partition_shards: PrimsTsPartitionShards | None = None,
    ) -> None:
        # With partition_shards (SGLANG_PRIMS_TS_PARTITIONED) the experts live only
        # there (w13/w2 are empty).
        self.w13_weight = w13_weight
        self.w13_scale = w13_scale
        self.w2_weight = w2_weight
        self.w2_scale = w2_scale
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.intermediate_size = intermediate_size
        # FlashInfer's per-expert FC1 / FC2 output scales, all ones
        # ([num_local_experts] fp32; the block scales carry the magnitudes).
        self.output_scales = output_scales
        self.partition_shards = partition_shards


@register_fused_func("none", "flashinfer_prims_ts")
def fused_experts_none_prims_ts(
    dispatch_output: StandardDispatchOutput,
    quant_info: FlashInferPrimsTsMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> PermutedRoutes:
    """All-reduce EP: every rank holds all tokens, runs the routes to its local
    experts and leaves the cross-rank sum to the model's all-reduce."""
    _check_supported(quant_info, runner_config)
    _install_ep_default_tile()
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
    quant_info: FlashInferPrimsTsMoeQuantInfo, runner_config: MoeRunnerConfig
) -> None:
    if not runner_config.no_combine:
        raise NotImplementedError(
            "flashinfer_prims_ts with --moe-a2a-backend none returns unweighted "
            "routes for the model to finalize (no_combine); this model weights "
            "them in the runner."
        )
    # Routes to other ranks' experts are renamed to ids past the local ones.
    if quant_info.num_experts < quant_info.num_local_experts + runner_config.top_k:
        raise ValueError(
            "flashinfer_prims_ts with --moe-a2a-backend none needs at least "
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


def _call_kwargs(
    quant_info: FlashInferPrimsTsMoeQuantInfo, *, top_k: int, activation_type: int
) -> dict:
    """Keyword arguments of the Prims-TS FP4 block-scale calls besides tensors."""
    from flashinfer.fused_moe import RoutingMethodType, WeightLayout

    return dict(
        num_experts=quant_info.num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=quant_info.intermediate_size,
        # Receiver-local ids: experts [0, local) are this rank's.
        local_expert_offset=0,
        local_num_experts=quant_info.num_local_experts,
        routed_scaling_factor=None,
        routing_method_type=int(RoutingMethodType.Renormalize),
        weight_layout=int(WeightLayout.MajorK),
        do_finalize=False,
        activation_type=activation_type,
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
    from flashinfer.fused_moe import prims_ts_fp4_block_scale_routed_moe

    # The MXFP4 x MXFP8 ops take the UE8M0 activation scales as float8_e4m3fn.
    hidden_states_scale = hidden_states_scale.view(torch.float8_e4m3fn)
    scales = quant_info.output_scales
    kwargs = _call_kwargs(
        quant_info, top_k=packed_ids.shape[1], activation_type=activation_type
    )
    shards = quant_info.partition_shards
    if shards is not None:
        # The two locality-domain halves: the same rows, bitwise.
        from flashinfer.fused_moe import prims_ts_fp4_block_scale_moe_partitioned

        partition = get_prims_ts_partition(hidden_states.device.index)
        assert partition is not None, "partition shards without a partition"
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
            partition_resources=partition.resources,
            partition_strategy=PARTITION_STRATEGY,
            tune_max_num_tokens=tune_max_num_tokens,
            **kwargs,
        )
        return rows, route_rows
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
        **kwargs,
    )
    return rows, route_rows


@functools.cache
def _install_ep_default_tile() -> None:
    """Under expert parallelism, make the untuned Prims-TS MoE default tile cover
    the busy experts, as docker/ergo/flashinfer patch 0002 does in FlashInfer.

    FlashInfer 0.7.7 picks the smallest tile that covers the average rows per
    local expert. Per-expert row counts are roughly Poisson(avg), so that tile
    still splits about half of the experts into two token tiles and reads their
    weights twice; the patched default covers avg + 3 * sqrt(avg) rows. Replaces
    config_mapper._default_tile_n (read only through the module's globals:
    _parse_tactic for untuned tactics) on FlashInfer 0.7.7 only; a FlashInfer
    that already carries the patch is left as is.
    """
    import flashinfer
    from flashinfer.prims_ts.moe import config_mapper
    from packaging.version import Version

    stock = config_mapper._default_tile_n
    if "sqrt" in stock.__code__.co_names:
        return  # Patch 0002 is in this FlashInfer.
    if Version(flashinfer.__version__).base_version != "0.7.7":
        logger.warning(
            "flashinfer_prims_ts: the EP default-tile override is written for "
            "FlashInfer 0.7.7, not %s; keeping FlashInfer's default tile.",
            flashinfer.__version__,
        )
        return

    def _default_tile_n(
        *,
        num_tokens,
        top_k,
        num_local_experts,
        num_experts=None,
        supported_tiles=config_mapper.SUPPORTED_BF16_TILE_N,
    ) -> int:
        expert_parallel = config_mapper._is_expert_parallel(
            num_local_experts, num_experts
        )
        if num_tokens is None or top_k is None or not expert_parallel:
            return stock(
                num_tokens=num_tokens,
                top_k=top_k,
                num_local_experts=num_local_experts,
                num_experts=num_experts,
                supported_tiles=supported_tiles,
            )
        selected = config_mapper._selected_tile_ns(
            num_tokens=num_tokens,
            top_k=top_k,
            num_local_experts=num_local_experts,
            num_experts=num_experts,
            supported_tiles=supported_tiles,
        )
        avg = config_mapper._avg_tokens_per_expert(
            num_tokens=num_tokens,
            top_k=top_k,
            num_local_experts=num_local_experts,
            num_experts=num_experts,
        )
        covered_rows = avg + 3.0 * math.sqrt(avg)
        for tile in selected:
            if tile >= covered_rows:
                return tile
        return selected[-1]

    config_mapper._default_tile_n = _default_tile_n


def _untuned_default_tile(num_tokens: int, top_k: int, quant_info) -> int:
    from flashinfer.prims_ts.moe import config_mapper

    return config_mapper._default_tile_n(
        num_tokens=num_tokens,
        top_k=top_k,
        num_local_experts=quant_info.num_local_experts,
        num_experts=quant_info.num_experts,
        supported_tiles=config_mapper.SUPPORTED_MXFP4_MXFP8_TILE_N,
    )


def untuned_default_tile_token_counts(
    quant_info: FlashInferPrimsTsMoeQuantInfo, *, top_k: int, max_num_tokens: int
) -> list[int]:
    """One token count per untuned default tile up to max_num_tokens (the tile
    grows with the token count, at most doubling per step)."""
    counts, tiles = [], set()
    num_tokens = 1
    while num_tokens <= max_num_tokens:
        tile = _untuned_default_tile(num_tokens, top_k, quant_info)
        if tile not in tiles:
            tiles.add(tile)
            counts.append(num_tokens)
        num_tokens += max(1, num_tokens // 8)
    return counts


def _maybe_run_untuned_tiles(
    hidden_states: torch.Tensor,
    quant_info: FlashInferPrimsTsMoeQuantInfo,
    *,
    activation_type: int,
    problems: tuple[tuple[int, int], ...],
) -> None:
    """In the autotune pass (the Prims-TS MXFP4 ops are left untuned), run every
    untuned default tile of each (routes per token, most rows) problem once:
    a tile's kernels compile on first use (seconds each with a cold JIT cache),
    which would otherwise stall the first requests that need it."""
    from flashinfer.autotuner import AutoTuner

    if not AutoTuner.get().is_tuning_mode:
        return
    partitioned = getattr(quant_info, "partition_shards", None) is not None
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

    In: the checkpoint layout, packed E2M1 ``[E, rows, K / 2]`` uint8 (element
    2j in the low nibble of byte j) and UE8M0 ``[E, rows, K / 32]`` uint8
    scales, for w13 (rows = intermediate) and w2 (rows = hidden). Out, same
    shapes and dtypes: each expert's rows permuted per 128-row epilogue tile,
    its scale rows permuted the same way and then 128x4 block-interleaved.
    Non-gated experts only: FC1 has no gate/up rows to reorder.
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
