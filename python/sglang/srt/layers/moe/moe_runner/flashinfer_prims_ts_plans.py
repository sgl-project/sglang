"""Cached launch plans for eager flashinfer_prims_ts calls (prefill).

FlashInfer 0.7.4's Prims-TS FP8 block-scale (MXFP8 experts) and FP4 block-scale
(MXFP4 x MXFP8) entry points re-derive the tactic,
both GEMM configs, their compile hashes, partition checks and kernels on every
call: about 0.8 ms of host time per MoE layer on Grace for the plain op, more
for the partitioned one. Extend under all-reduce EP runs eagerly, so that
host time can leave the GPU idle in every MoE layer.

Workaround until FlashInfer caches these per shape: replay the runner's launch
sequence (PrimsTsFp8BlockScaleMoERunner.forward or
PrimsTsMxfp4Mxfp8MoERunner.forward, and _run_partitioned for the partitioned
ops) with them cached. A tuned tactic belongs to a token bucket; the
untuned default resolves per call to the default tile of the exact token count.
Plans are shared by all MoE layers, so a launch takes its weights from the
caller's quant info, never from the plan.
Any failure here (another FlashInfer's internals) turns the cache off for the
process and the caller falls back to the public entry point.
"""

from __future__ import annotations

import functools
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.flashinfer_prims_ts_partition import (
    PARTITION_STRATEGY,
    PrimsTsPartition,
    PrimsTsPartitionShards,
    get_prims_ts_partition,
)

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.flashinfer_prims_ts import (
        FlashInferPrimsTsMoeQuantInfo,
    )

logger = logging.getLogger(__name__)

_PLAIN_OP = "flashinfer::prims_ts_fp8_block_scale_moe"
_PARTITIONED_OP = "flashinfer::prims_ts_fp8_block_scale_moe_partitioned"
_MXFP4_PLAIN_OP = "flashinfer::prims_ts_fp4_block_scale_moe"
_MXFP4_PARTITIONED_OP = "flashinfer::prims_ts_fp4_block_scale_moe_partitioned"
# Marks rows that FlashInfer's untuned default takes, measured best per tile on the
# Ergo config: their "_comment" in FlashInfer's SM107 MoE config carries this string.
_MEASURED_DEFAULT_MARK = "UntunedDefault"


@functools.cache
def prims_ts_autotune_skip_ops() -> frozenset[str]:
    """The Prims-TS ops startup autotune leaves to their untuned defaults.

    MXFP8 experts: tuned unless FlashInfer's SM107 config carries measured
    untuned defaults. MXFP4 experts: untuned unless SGLANG_PRIMS_TS_AUTOTUNE=1
    (on Ergo shapes the untuned default tile is within a few percent of the
    tuned tactics, and tuning costs minutes at startup)."""
    tune = envs.SGLANG_PRIMS_TS_AUTOTUNE.get()
    tune_mxfp8 = tune if tune is not None else not _config_has_measured_defaults()
    tune_mxfp4 = bool(tune)
    logger.info(
        "flashinfer_prims_ts: startup autotune %s for MXFP8 experts, %s for MXFP4.",
        "on" if tune_mxfp8 else "skipped",
        "on" if tune_mxfp4 else "skipped",
    )
    skip = set()
    if not tune_mxfp8:
        skip.update((_PLAIN_OP, _PARTITIONED_OP))
    if not tune_mxfp4:
        skip.update((_MXFP4_PLAIN_OP, _MXFP4_PARTITIONED_OP))
    return frozenset(skip)


def _op_names(quant_info) -> tuple[str, str]:
    """(plain, partitioned) FlashInfer op names of the experts' format."""
    if quant_info.is_mxfp4:
        return _MXFP4_PLAIN_OP, _MXFP4_PARTITIONED_OP
    return _PLAIN_OP, _PARTITIONED_OP


def prims_ts_untuned(quant_info) -> bool:
    """Whether startup autotune leaves this format's Prims-TS ops untuned."""
    plain, partitioned = _op_names(quant_info)
    op = partitioned if quant_info.partition_shards is not None else plain
    return op in prims_ts_autotune_skip_ops()


def _config_has_measured_defaults() -> bool:
    import flashinfer.prims_ts.moe as prims_ts_moe

    path = Path(prims_ts_moe.__file__).with_name("prims_ts_moe_configs_sm107.json")
    try:
        configs = json.loads(path.read_text())["configs"]
    except (OSError, ValueError, KeyError):
        return False
    return any(
        str(c.get("_comment", "")).startswith("MxFp8xMxFp8_")
        and _MEASURED_DEFAULT_MARK in str(c.get("_comment", ""))
        for c in configs
    )


def prims_ts_call_kwargs(
    quant_info: FlashInferPrimsTsMoeQuantInfo, *, top_k: int, activation_type: int
) -> dict:
    """Keyword arguments of the Prims-TS FP8 block-scale (MXFP8 experts) or
    FP4 block-scale (MXFP4 experts) calls besides tensors."""
    from flashinfer.fused_moe import (
        Fp8QuantizationType,
        RoutingMethodType,
        WeightLayout,
    )

    kwargs = dict(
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
    if quant_info.is_mxfp4:
        return kwargs
    return dict(
        kwargs,
        use_shuffled_weight=True,
        fp8_quantization_type=Fp8QuantizationType.MxFp8,
    )


class _Plan:
    def __init__(self, *, runner, kwargs: dict, pair, partition) -> None:
        self.runner = runner
        self.kwargs = kwargs
        self.resolved_tactic = [int(pair.tile_n), int(pair.moe_config_index)]
        self.fc_cfgs = {"fc1": pair.fc1.cfg.build(), "fc2": pair.fc2.cfg.build()}
        self.partition: Optional[PrimsTsPartition] = partition
        self.kernels: dict[tuple, Any] = {}
        self.local_fc1_width = 0
        self.full_fc1_pitch = 0
        if partition is not None:
            self._check_partition()

    def _check_partition(self) -> None:
        from flashinfer.prims_ts.moe import runner as prims_ts_runner

        fc1_cfg, fc2_cfg = self.fc_cfgs["fc1"], self.fc_cfgs["fc2"]
        if not fc1_cfg.is_swap_ab or not fc2_cfg.is_swap_ab:
            raise ValueError("MoE partitioning requires swapAB Prims-TS tactics")
        self.local_fc1_width = self.runner._check_partition_tactic(fc1_cfg, fc2_cfg)
        pitch = prims_ts_runner._fc1_out_hidden(
            self.runner.intermediate_size, int(self.runner.activation_type)
        )
        self.full_fc1_pitch = pitch // 2 if fc1_cfg.has_gated_epilogue else pitch


class EagerLaunchPlans:
    def __init__(self) -> None:
        self.enabled = True
        self._tactics: dict[tuple, Any] = {}
        self._plans: dict[tuple, _Plan] = {}

    def clear(self) -> None:
        self._tactics.clear()
        self._plans.clear()

    def run(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        packed_ids: torch.Tensor,
        quant_info: FlashInferPrimsTsMoeQuantInfo,
        *,
        activation_type: int,
        tune_max_num_tokens: int,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """The output rows and route rows, or None after turning itself off."""
        try:
            plan = self._plan(
                hidden_states,
                hidden_states_scale,
                packed_ids,
                quant_info,
                activation_type=activation_type,
                tune_max_num_tokens=tune_max_num_tokens,
            )
            return _launch(
                plan, hidden_states, hidden_states_scale, packed_ids, quant_info
            )
        except Exception:
            logger.exception(
                "Prims-TS eager launch plans failed; using FlashInfer's entry point."
            )
            self.enabled = False
            self.clear()
            return None

    def _plan(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        packed_ids: torch.Tensor,
        quant_info: FlashInferPrimsTsMoeQuantInfo,
        *,
        activation_type: int,
        tune_max_num_tokens: int,
    ) -> _Plan:
        from flashinfer.fused_moe.utils import map_to_hybrid_bucket

        num_tokens = hidden_states.shape[0]
        top_k = packed_ids.shape[1]
        partitioned = quant_info.partition_shards is not None
        bucket = (
            (quant_info.is_mxfp4, partitioned),
            top_k,
            map_to_hybrid_bucket(num_tokens, max_num_tokens=tune_max_num_tokens),
        )
        tactic = self._tactics.get(bucket)
        if tactic is None:
            tactic, plan = _make_plan(
                hidden_states,
                hidden_states_scale,
                packed_ids,
                quant_info,
                activation_type=activation_type,
                tune_max_num_tokens=tune_max_num_tokens,
            )
            self._tactics[bucket] = tactic
            key = self._plan_key(bucket, tactic, num_tokens, quant_info)
            return self._plans.setdefault(key, plan)
        key = self._plan_key(bucket, tactic, num_tokens, quant_info)
        plan = self._plans.get(key)
        if plan is None:
            _, plan = _make_plan(
                hidden_states,
                hidden_states_scale,
                packed_ids,
                quant_info,
                activation_type=activation_type,
                tune_max_num_tokens=tune_max_num_tokens,
                tactic=tactic,
            )
            self._plans[key] = plan
        return plan

    @staticmethod
    def _plan_key(bucket: tuple, tactic, num_tokens: int, quant_info) -> tuple:
        if tactic != -1:
            return (*bucket[:2], tuple(tactic))
        # Untuned: FlashInfer resolves the default pair from the default tile
        # of this exact token count.
        return (
            *bucket[:2],
            "default",
            _untuned_default_tile(num_tokens, bucket[1], quant_info),
        )


def _untuned_default_tile(num_tokens: int, top_k: int, quant_info) -> int:
    from flashinfer.prims_ts.moe.config_mapper import (
        SUPPORTED_MXFP4_MXFP8_TILE_N,
        SUPPORTED_MXFP8_MXFP8_TILE_N,
        _default_tile_n,
    )

    return _default_tile_n(
        num_tokens=num_tokens,
        top_k=top_k,
        num_local_experts=quant_info.num_local_experts,
        num_experts=quant_info.num_experts,
        supported_tiles=(
            SUPPORTED_MXFP4_MXFP8_TILE_N
            if quant_info.is_mxfp4
            else SUPPORTED_MXFP8_MXFP8_TILE_N
        ),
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


def _make_plan(
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    packed_ids: torch.Tensor,
    quant_info: FlashInferPrimsTsMoeQuantInfo,
    *,
    activation_type: int,
    tune_max_num_tokens: int,
    tactic=None,
) -> tuple[Any, _Plan]:
    """The tactic (unless given), configs and checks of FlashInfer's FP8
    block-scale (prims_ts_fp8_block_scale_moe) or FP4 block-scale
    (prims_ts_fp4_block_scale_moe, MXFP8 activations) op implementation."""
    from flashinfer.autotuner import AutoTuner
    from flashinfer.fused_moe.shared.inputs import RoutingInputMode
    from flashinfer.prims_ts.moe.support import (
        is_prims_ts_fp8_block_scale_supported,
        is_prims_ts_mxfp4_mxfp8_supported,
    )

    shards = quant_info.partition_shards
    partition = (
        None if shards is None else get_prims_ts_partition(hidden_states.device.index)
    )
    runner, moe_inputs, kwargs = _runner_and_inputs(
        hidden_states,
        hidden_states_scale,
        packed_ids,
        quant_info,
        activation_type=activation_type,
        partition=partition,
    )
    runner.set_cache_key_static_extras(**kwargs)
    if tactic is None:
        tuning_config = runner._make_tuning_config(
            moe_inputs,
            tune_max_num_tokens=tune_max_num_tokens,
            routing_input_mode=RoutingInputMode.PackedPrecomputed,
            use_cuda_graph=True,
            use_cold_l2_cache=partition is None,
        )
        plain_op, partitioned_op = _op_names(quant_info)
        _, tactic = AutoTuner.get().choose_one(
            plain_op if partition is None else partitioned_op,
            [runner],
            tuning_config,
            moe_inputs.to_list(),
            **kwargs,
        )
    requested = tactic
    if requested == -1 and partition is not None:
        # As the partitioned runner's forward: the first geometry-compatible tactic.
        requested = runner.get_valid_tactics(moe_inputs.to_list(), None)[0]
    pair = runner._map_tactic(
        [-1, -1] if requested == -1 else requested, moe_inputs, kwargs
    )
    resolved = [int(pair.tile_n), int(pair.moe_config_index)]
    supported = (
        is_prims_ts_mxfp4_mxfp8_supported
        if quant_info.is_mxfp4
        else is_prims_ts_fp8_block_scale_supported
    )
    ok, reason = supported(runner, moe_inputs, resolved, pair=pair, **kwargs)
    if not ok:
        raise RuntimeError(f"Prims-TS tactic {resolved} not supported: {reason}")
    return tactic, _Plan(runner=runner, kwargs=kwargs, pair=pair, partition=partition)


def _runner_and_inputs(
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    packed_ids: torch.Tensor,
    quant_info: FlashInferPrimsTsMoeQuantInfo,
    *,
    activation_type: int,
    partition: Optional[PrimsTsPartition],
):
    from flashinfer.fused_moe.backends.prims_ts.fp8_op import _get_moe_op
    from flashinfer.fused_moe.shared.inputs import (
        MoeRunnerInputs,
        RoutingInputMode,
        alloc_trtllm_moe_output,
    )
    from flashinfer.prims_ts.moe.partition import (
        prepared_block_major_k_bytes,
        prepared_weight_layouts,
    )
    from flashinfer.prims_ts.moe.runner import (
        PrimsTsFp8BlockScaleMoERunner,
        PrimsTsMxfp4Mxfp8MoERunner,
        PrimsTsPartitionedFp8BlockScaleMoERunner,
        PrimsTsPartitionedMxfp4Mxfp8MoERunner,
    )
    from flashinfer.utils import device_support_pdl

    mxfp4 = quant_info.is_mxfp4
    num_tokens, hidden_size = hidden_states.shape
    device = hidden_states.device
    call = prims_ts_call_kwargs(
        quant_info, top_k=packed_ids.shape[1], activation_type=activation_type
    )
    runner_kwargs = dict(
        top_k=packed_ids.shape[1],
        num_local_experts=quant_info.num_local_experts,
        hidden_size=hidden_size,
        intermediate_size=quant_info.intermediate_size,
        activation_type=activation_type,
        use_shuffled_weight=True,
        weight_layout=call["weight_layout"],
        num_experts=quant_info.num_experts,
    )
    if not mxfp4:
        runner_kwargs["fp8_quantization_type"] = call["fp8_quantization_type"]
    shards = quant_info.partition_shards
    if partition is None:
        runner_cls = (
            PrimsTsMxfp4Mxfp8MoERunner if mxfp4 else PrimsTsFp8BlockScaleMoERunner
        )
        runner = runner_cls(_get_moe_op(), **runner_kwargs)
        weights = dict(
            gemm1_weights=quant_info.w13_weight,
            gemm1_weights_scale=quant_info.w13_scale,
            gemm2_weights=quant_info.w2_weight,
            gemm2_weights_scale=quant_info.w2_scale,
        )
    else:
        # As the partitioned ops: packed FP4 is uint8 with float8_e4m3fn-typed
        # UE8M0 scales, MXFP8 is float8_e4m3fn with uint8 scales.
        fc1_layout, fc2_layout = prepared_weight_layouts(
            weight_dtype=torch.uint8 if mxfp4 else torch.float8_e4m3fn,
            weight_layout=call["weight_layout"],
            use_shuffled_weight=True,
            scale_k_group_size=32,
            scale_dtype=torch.float8_e4m3fn if mxfp4 else torch.uint8,
            fc1_block_major_k_bytes=prepared_block_major_k_bytes(
                shards.fc1[0], call["weight_layout"]
            ),
            fc2_block_major_k_bytes=prepared_block_major_k_bytes(
                shards.fc2[0], call["weight_layout"]
            ),
        )
        runner_cls = (
            PrimsTsPartitionedMxfp4Mxfp8MoERunner
            if mxfp4
            else PrimsTsPartitionedFp8BlockScaleMoERunner
        )
        runner = runner_cls(
            _get_moe_op(),
            **runner_kwargs,
            partition_strategy=PARTITION_STRATEGY,
            partition_fc1_layout=fc1_layout,
            partition_fc2_layout=fc2_layout,
            partition_resources=partition.resources,
        )
        # The op validates with shard 0 and launches each partition's shards.
        weights = dict(
            gemm1_weights=shards.fc1[0],
            gemm1_weights_scale=shards.fc1_scale[0],
            gemm2_weights=shards.fc2[0],
            gemm2_weights_scale=shards.fc2_scale[0],
            partition_resources=partition.resources,
            partition_fc1_weights=list(shards.fc1),
            partition_fc2_weights=list(shards.fc2),
            partition_fc1_scales=list(shards.fc1_scale),
            partition_fc2_scales=list(shards.fc2_scale),
        )
    moe_inputs = MoeRunnerInputs(
        output=alloc_trtllm_moe_output(num_tokens, hidden_size, False, device),
        routing_logits=None,
        topk_ids=packed_ids,
        expert_weights=torch.empty(0, dtype=torch.bfloat16, device=device),
        hidden_states=hidden_states,
        hidden_states_scale=hidden_states_scale,
        gemm1_lora_delta=None,
        per_token_scale=None,
    )
    kwargs = dict(
        routing_bias=None,
        **weights,
        gemm1_bias=None,
        gemm2_bias=None,
        num_experts=call["num_experts"],
        n_group=None,
        topk_group=None,
        local_expert_offset=call["local_expert_offset"],
        local_num_experts=call["local_num_experts"],
        routed_scaling_factor=None,
        routing_method_type=call["routing_method_type"],
        use_shuffled_weight=True,
        weight_layout=call["weight_layout"],
        do_finalize=False,
        enable_pdl=device_support_pdl(device),
        activation_type=activation_type,
        num_fused_shared_experts=0,
        norm_topk_prob=True,
        routing_replay_out=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        routing_input_mode=int(RoutingInputMode.PackedPrecomputed),
    )
    if mxfp4:
        scales = quant_info.output_scales
        kwargs.update(
            output1_scale_scalar=scales,
            output1_scale_gate_scalar=scales,
            output2_scale_scalar=scales,
            per_token_scale=None,
        )
    else:
        kwargs["fp8_quantization_type"] = call["fp8_quantization_type"]
    return runner, moe_inputs, kwargs


def _launch(
    plan: _Plan,
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    packed_ids: torch.Tensor,
    quant_info: FlashInferPrimsTsMoeQuantInfo,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The runner's forward (routing, then both GEMMs) without its config work."""
    from flashinfer.prims_ts.batched_gemm.batched_gemm_config import (
        compute_max_num_ctas_in_token_dim_for_moe,
    )
    from flashinfer.prims_ts.moe import runner as prims_ts_runner

    runner, kwargs = plan.runner, plan.kwargs
    mxfp4 = quant_info.is_mxfp4
    num_tokens, hidden_size = hidden_states.shape
    partitioned = plan.partition is not None
    shards = quant_info.partition_shards  # this layer's, not the plan's
    weights = (
        (shards.fc1[0], shards.fc1_scale[0], shards.fc2[0], shards.fc2_scale[0])
        if partitioned
        else (
            quant_info.w13_weight,
            quant_info.w13_scale,
            quant_info.w2_weight,
            quant_info.w2_scale,
        )
    )
    # A partitioned runner stages no monolithic weights into the routing op.
    staged_weights = (None,) * 4 if partitioned else weights
    empty_weights = hidden_states.new_empty((0,), dtype=torch.bfloat16)
    if mxfp4:
        scales = quant_info.output_scales
        routing_out = runner.moe_op.trtllm_moe_run_routing_fp4_mxfp4_mxfp8(
            None,
            None,
            packed_ids,
            empty_weights,
            hidden_states,
            hidden_states_scale,
            *staged_weights,
            scales,
            scales,
            scales,
            kwargs["num_experts"],
            runner.top_k,
            None,
            None,
            runner.intermediate_size,
            kwargs["local_expert_offset"],
            runner.num_local_experts,
            None,
            kwargs["routing_method_type"],
            kwargs["enable_pdl"],
            plan.resolved_tactic,
            kwargs["weight_layout"],
            int(runner.activation_type),
            True,
            None,
        )
        (
            _,
            expanded_idx_to_permuted_idx,
            permuted_idx_to_token_idx,
            tile_idx,
            mn_limit,
            num_non_exiting_ctas,
            total_num_padded_tokens,
            gemm1_output,
            gemm1_output_scale,
            gemm2_output,
        ) = prims_ts_runner._torch_views_of_ffi_tensors(routing_out)
    else:
        routing_out = runner.moe_op.trtllm_moe_run_routing_fp8_block_scale(
            None,
            None,
            packed_ids,
            empty_weights,
            hidden_states,
            hidden_states_scale,
            *staged_weights,
            kwargs["num_experts"],
            runner.top_k,
            None,
            None,
            runner.intermediate_size,
            kwargs["local_expert_offset"],
            runner.num_local_experts,
            None,
            kwargs["routing_method_type"],
            kwargs["enable_pdl"],
            plan.resolved_tactic,
            kwargs["weight_layout"],
            int(runner.activation_type),
            int(runner.fp8_quantization_type),
            True,
            None,
        )
        (
            _,
            expanded_idx_to_permuted_idx,
            permuted_idx_to_token_idx,
            tile_idx,
            mn_limit,
            num_non_exiting_ctas,
            total_num_padded_tokens,
            gemm1_output,
            gemm1_output_scale,
            _,
            _,
            gemm2_output,
        ) = prims_ts_runner._torch_views_of_ffi_tensors(routing_out)
    tile_n = plan.resolved_tactic[0]
    gemm_hidden_states_scale = prims_ts_runner._pad_mxfp8_linear_scale_for_prims(
        hidden_states_scale, num_tokens=num_tokens, hidden_size=hidden_size
    )
    io_kwargs = dict(
        hidden_states=hidden_states,
        hidden_states_scale=(
            gemm_hidden_states_scale.view(torch.float8_e4m3fn)
            if mxfp4
            else gemm_hidden_states_scale
        ),
        gemm1_weights=weights[0],
        gemm1_weights_scale=weights[1],
        gemm2_weights=weights[2],
        gemm2_weights_scale=weights[3],
        gemm1_bias=None,
        gemm2_bias=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        # MXFP8 activations: FC1's epilogue applies the activation and requantizes.
        gemm1_output=gemm1_output,
        gemm1_output_scale=gemm1_output_scale,
        gemm2_output=gemm2_output,
        tile_idx=tile_idx,
        mn_limit=mn_limit,
        route_map=permuted_idx_to_token_idx,
        num_non_exiting_ctas=num_non_exiting_ctas,
        total_num_padded_tokens=total_num_padded_tokens,
        routed_token_capacity=tile_n
        * compute_max_num_ctas_in_token_dim_for_moe(
            num_tokens=num_tokens,
            num_experts=runner.num_local_experts,
            top_k=runner.top_k,
            token_tile_size=tile_n,
            cluster_dim_in_token=1,
        ),
        activation_type=int(runner.activation_type),
        num_experts=runner.num_local_experts,
        num_tokens=num_tokens,
        top_k=runner.top_k,
        intermediate_size=runner.intermediate_size,
        hidden_size=hidden_size,
    )
    if mxfp4:
        scales = quant_info.output_scales
        io_kwargs.update(
            output1_scale_scalar=scales,
            output1_scale_gate_scalar=scales,
            output2_scale_scalar=scales,
        )
    else:
        io_kwargs.update(
            fp8_quantization_type=int(runner.fp8_quantization_type),
            activation_output=gemm1_output,
            activation_output_scale=gemm1_output_scale,
        )
    if partitioned:
        _launch_partitioned_gemms(
            plan,
            io_kwargs,
            shards,
            gemm1_output,
            gemm1_output_scale,
            gemm2_output,
            mxfp4=mxfp4,
        )
    else:
        _launch_plain_gemms(plan, io_kwargs, hidden_states, mxfp4=mxfp4)
    return gemm2_output, expanded_idx_to_permuted_idx


def _launch_io_builder(mxfp4: bool):
    from flashinfer.prims_ts.moe.tensor_adapter import (
        build_fp8_block_scale_launch_io,
        build_mxfp4_mxfp8_launch_io,
    )

    return build_mxfp4_mxfp8_launch_io if mxfp4 else build_fp8_block_scale_launch_io


def _launch_plain_gemms(
    plan: _Plan, io_kwargs: dict, hidden_states, *, mxfp4: bool
) -> None:
    from flashinfer.prims_ts.batched_gemm.batched_gemm_run import _launch_arg_tuple
    from flashinfer.prims_ts.moe import runner as prims_ts_runner

    build = _launch_io_builder(mxfp4)
    stream = prims_ts_runner.cuda_drv.CUstream(
        torch.cuda.current_stream(hidden_states.device).cuda_stream
    )
    for fc in ("fc1", "fc2"):
        io = build(fc=fc, cfg=plan.fc_cfgs[fc], **io_kwargs)
        kernel = plan.kernels.get((fc,))
        if kernel is None:
            kernel = plan.kernels[(fc,)] = _compiled(io, fc, stream, mxfp4=mxfp4)
        kernel(*_launch_arg_tuple(io, stream))


def _launch_partitioned_gemms(
    plan: _Plan,
    io_kwargs: dict,
    shards: PrimsTsPartitionShards,
    gemm1_output,
    gemm1_output_scale,
    gemm2_output,
    *,
    mxfp4: bool,
) -> None:
    """PrimsTsMoERunner._run_partitioned_gemm_pair after its one-time checks
    (FC1 / FC2 per partition on its green-context stream, fork/join on events)."""
    from flashinfer.prims_ts.batched_gemm.batched_gemm_run import _launch_arg_tuple

    build = _launch_io_builder(mxfp4)
    runner = plan.runner
    resources = plan.partition.resources
    fc1_cfg, fc2_cfg = plan.fc_cfgs["fc1"], plan.fc_cfgs["fc2"]
    execution = runner._materialize_partition_execution(
        partition=resources,
        fc1_cfg=fc1_cfg,
        fc2_cfg=fc2_cfg,
        gemm1_output=gemm1_output,
        gemm2_output=gemm2_output,
        gemm1_output_scale=gemm1_output_scale,
        local_fc1_width=plan.local_fc1_width,
        full_fc1_pitch=plan.full_fc1_pitch,
    )

    def with_activation_scale(common: dict, activation, scale) -> dict:
        # As the runner: the FP8 builder also takes the activation views.
        if scale is not None:
            common["gemm1_output_scale"] = scale
            if not mxfp4:
                common.update(
                    activation_output=activation, activation_output_scale=scale
                )
        return common

    ios = []
    for pid in range(2):
        weights = dict(
            gemm1_weights=shards.fc1[pid],
            gemm2_weights=shards.fc2[pid],
            gemm1_weights_scale=shards.fc1_scale[pid],
            gemm2_weights_scale=shards.fc2_scale[pid],
        )
        fc1_common = with_activation_scale(
            {
                **io_kwargs,
                **weights,
                "gemm1_output": execution.fc1_outputs[pid],
                "gemm2_output": gemm2_output,
            },
            execution.fc1_outputs[pid],
            execution.fc1_scales[pid],
        )
        fc1_io = build(
            fc="fc1",
            cfg=fc1_cfg,
            **{
                **fc1_common,
                "intermediate_size": runner.intermediate_size // 2,
                "hidden_size": runner.hidden_size,
                "c_row_stride": execution.fc1_row_stride,
                "sf_c_m_offset": execution.fc1_sf_offsets[pid],
            },
        )
        fc2_common = with_activation_scale(
            {
                **io_kwargs,
                **weights,
                "gemm1_output": execution.fc2_activations[pid],
                "gemm2_output": execution.fc2_outputs[pid],
            },
            execution.fc2_activations[pid],
            execution.fc2_activation_scales[pid],
        )
        fc2_io = build(
            fc="fc2",
            cfg=fc2_cfg,
            **{
                **fc2_common,
                "intermediate_size": execution.fc2_intermediate_size,
                "hidden_size": execution.local_fc2_width,
                "c_row_stride": execution.fc2_row_stride,
            },
        )
        ios.append((fc1_io, fc2_io))

    streams = []
    for pid, torch_stream in enumerate(resources.streams):
        stream = runner._cuda_driver_stream(torch_stream)
        streams.append((torch_stream, stream))
        for fc, io in zip(("fc1", "fc2"), ios[pid]):
            if (fc, pid) not in plan.kernels:
                plan.kernels[(fc, pid)] = _compiled(io, fc, stream, mxfp4=mxfp4)

    caller_stream = torch.cuda.current_stream(gemm2_output.device)
    fork_join = resources.fork_join
    with resources.launch_guard():
        fork_join.fork(caller_stream)
        try:
            for pid, (torch_stream, stream) in enumerate(streams):
                with torch.cuda.stream(torch_stream):
                    plan.kernels[("fc1", pid)](*_launch_arg_tuple(ios[pid][0], stream))
            if execution.rejoin_after_fc1:
                # TP-N/TP-N: each FC2 reads both FC1 halves.
                fork_join.join(caller_stream)
                fork_join.fork(caller_stream)
            for pid, (torch_stream, stream) in enumerate(streams):
                with torch.cuda.stream(torch_stream):
                    plan.kernels[("fc2", pid)](*_launch_arg_tuple(ios[pid][1], stream))
        finally:
            fork_join.join(caller_stream)


def _compiled(io: dict, fc: str, stream, *, mxfp4: bool):
    from flashinfer.prims_ts.moe.compile_cache import (
        get_compiled_gemm,
        stable_config_hash,
    )

    # The runners' labels: the persisted kernel's name includes it.
    label = f"mxfp4_mxfp8_{fc}" if mxfp4 else f"fp8_block_scale_{fc}"
    return get_compiled_gemm(stable_config_hash(io["cfg"]), label, io, stream)


EAGER_PLANS = EagerLaunchPlans()
