from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
from sglang.srt.eplb.lplb_solver import (
    LPLBSolver,
    assert_lplb_supported_model,
    clear_global_lplb_solvers,
    set_global_lplb_solver,
)
from sglang.srt.layers.moe.hash_topk import HashTopK
from sglang.srt.layers.moe.topk import (
    TopK,
    fused_shared_expert_weight,
    is_routed_scaling_factor_fused_in_topk,
)
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import is_npu, log_info_on_rank0
from sglang.srt.utils.aiter import use_aiter

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

logger = logging.getLogger(__name__)

_use_aiter = use_aiter()


def prepare_moe_topk(*, model, model_config: ModelConfig) -> None:
    parallel = get_parallel()
    balancer_cls = None
    num_prepared = 0
    num_routed_experts = None
    for module in model.modules():
        if not isinstance(module, (TopK, HashTopK)):
            continue
        if not module.enable_waterfill or module.waterfill_balancer is not None:
            continue
        if num_routed_experts is None:
            num_routed_experts = getattr(
                model_config.hf_config, "n_routed_experts", None
            )
            if num_routed_experts is None:
                raise ValueError("Waterfill requires model config n_routed_experts.")
        if balancer_cls is None:
            from sglang.srt.layers.moe.waterfill import WaterfillBalancer

            balancer_cls = WaterfillBalancer
        # Static EPLB remaps TopK ids to physical expert ids before Waterfill.
        # Redundant experts therefore need to be included in the per-rank
        # expert count used for Waterfill's shared-expert slot remapping.
        num_physical_routed_experts = (
            num_routed_experts + get_exec().moe.ep_num_redundant_experts
        )
        if isinstance(module, TopK):
            routed_scaling_factor = module.topk_config.routed_scaling_factor
            fused_in_topk = is_routed_scaling_factor_fused_in_topk(module.topk_config)
        else:
            routed_scaling_factor = module.routed_scaling_factor
            fused_in_topk = module.apply_routed_scaling_factor_on_output
        module.waterfill_balancer = balancer_cls(
            num_routed_experts=num_physical_routed_experts,
            world_size=parallel.moe_ep_size,
            rank=parallel.moe_ep_rank,
            layer_id=module.layer_id,
            shared_weight=fused_shared_expert_weight(
                routed_scaling_factor=routed_scaling_factor,
                fused_in_topk=fused_in_topk,
            ),
        )
        num_prepared += 1
    if num_prepared:
        log_info_on_rank0(logger, f"Prepared {num_prepared} Waterfill TopK modules.")


def prebuild_deepep_v2_buffer(*, model) -> None:
    """Build the deepep_v2 ElasticBuffer at deployment time.

    No-op unless the a2a backend is deepep_v2. The buffer is process-wide and
    shared by every MoE layer, so the first deepep_v2 dispatcher builds it. The
    per-rank cap is validated in validate_deepep_v2_dispatch_token_budget at
    server-args time.
    """
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import DeepEPv2Dispatcher
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    if not get_moe_a2a_backend().is_deepep_v2():
        return

    for module in model.modules():
        if isinstance(module, FusedMoE) and isinstance(
            module.dispatcher, DeepEPv2Dispatcher
        ):
            module.dispatcher.prebuild()
            log_info_on_rank0(
                logger, "Prebuilt the DeepEP-V2 ElasticBuffer at startup."
            )
            return


# Ascend NPU keeps a dedicated process group for LPLB's per-batch count
# all-reduce: DeepEP owns the moe_ep group's HCCL communication domain, so a
# collective on that group from another caller can hang the DeepEP path.
# Cached because init_lplb_solvers() also runs after every EPLB rebalance.
_lplb_allreduce_group: Optional[torch.distributed.ProcessGroup] = None
_lplb_allreduce_group_source: Optional[torch.distributed.ProcessGroup] = None


def _get_lplb_allreduce_group(ep_group) -> Optional[torch.distributed.ProcessGroup]:
    """Return LPLB's dedicated all-reduce group, or None off Ascend NPU.

    The group spans exactly the moe_ep ranks, so it yields the same global
    token counts as an all-reduce on ``ep_group`` while leaving DeepEP's
    communication domain untouched.
    """
    if not is_npu() or ep_group is None:
        return None

    # The source group's identity also invalidates the cache if model-parallel
    # state is rebuilt in this process with the same ranks but a new group.
    global _lplb_allreduce_group, _lplb_allreduce_group_source
    source = ep_group.device_group
    if _lplb_allreduce_group is None or _lplb_allreduce_group_source is not source:
        ranks = tuple(torch.distributed.get_process_group_ranks(source))
        if len(ranks) <= 1:
            return None
        from sglang.srt.distributed.parallel_state import create_custom_parallel_group

        _lplb_allreduce_group = create_custom_parallel_group(
            group_ranks=list(ranks),
            backend=torch.distributed.get_backend(source),
        )
        _lplb_allreduce_group_source = source
        assert _lplb_allreduce_group is not None
        log_info_on_rank0(
            logger,
            f"Initialized dedicated LPLB count all-reduce group over ranks {ranks}.",
        )
    return _lplb_allreduce_group


def init_lplb_solvers(*, model_config: ModelConfig) -> None:
    """Initialize per-layer LPLB solvers from current expert location metadata."""

    # Gate: refuse LP for non-DeepSeek MoE families whose empty-token paths
    # don't participate in the EP all-reduce (would deadlock under DP-
    # attention). Failure here happens before any forward pass.
    architectures = getattr(model_config.hf_config, "architectures", None)
    if architectures:
        assert_lplb_supported_model(architectures[0])

    rebuild_lplb_solvers()


def rebuild_lplb_solvers() -> None:
    """Build the per-layer LPLB solvers from the current expert location
    metadata, for a caller without a model config: init_lplb_solvers checked
    the model when it first built them."""
    metadata = get_global_expert_location_metadata()
    if metadata is None:
        return
    clear_global_lplb_solvers()
    ep_group = get_parallel().moe_ep_group
    allreduce_group = _get_lplb_allreduce_group(ep_group)
    for lid in range(metadata.num_layers):
        solver = LPLBSolver(
            phy2log=metadata.physical_to_logical_map[lid],
            log2phy=metadata.logical_to_all_physical_map[lid],
            num_gpus=metadata.ep_size,
            ep_group=ep_group,
            logical_to_all_physical_map_num_valid=(
                metadata.logical_to_all_physical_map_num_valid[lid]
            ),
            allreduce_group=allreduce_group,
        )
        set_global_lplb_solver(lid, solver)
    logger.info(f"Initialized LPLB solvers for {metadata.num_layers} layers")


def check_quantized_moe_compatibility(
    *,
    model_config: ModelConfig,
    tp_size: int,
    moe_ep_size: int,
    moe_dp_size: int,
) -> None:
    if (
        quantization_config := getattr(
            model_config.hf_config, "quantization_config", None
        )
    ) is not None and (
        weight_block_size := quantization_config.get("weight_block_size", None)
    ) is not None:
        weight_block_size_n = weight_block_size[0]

        if tp_size % moe_ep_size != 0:
            raise ValueError(
                f"tp_size {tp_size} must be divisible by ep_size {moe_ep_size}"
            )
        moe_tp_size = tp_size // moe_ep_size // moe_dp_size

        moe_intermediate_size = getattr(
            model_config.hf_text_config, "moe_intermediate_size", None
        )
        if moe_intermediate_size is None:
            return

        if moe_intermediate_size % moe_tp_size != 0:
            raise ValueError(
                f"moe_intermediate_size {moe_intermediate_size} must be divisible by moe_tp_size ({moe_tp_size}) which is tp_size ({tp_size}) divided by moe_ep_size ({moe_ep_size})."
            )

        if (
            not envs.SGLANG_SHARED_EXPERT_TP1.get()
            and (moe_intermediate_size // moe_tp_size) % weight_block_size_n != 0
            and not _use_aiter
            # Fp8MoEMethod refines such shards or rejects them at weight creation,
            # before any weight is loaded; this check only runs after loading.
            and quantization_config.get("quant_method") != "fp8"
        ):
            raise ValueError(
                f"For quantized MoE models, please make sure ({moe_intermediate_size=} / {moe_tp_size=}) % {weight_block_size_n=} == 0 "
                f"where moe_tp_size is equal to tp_size ({tp_size}) divided by ep_size ({moe_ep_size}). "
                f"You can fix this by setting arguments `--tp` and `--ep` correctly."
            )
