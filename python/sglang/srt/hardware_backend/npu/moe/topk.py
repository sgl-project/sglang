from typing import TYPE_CHECKING, Optional

import torch
from sgl_kernel_npu.operators.moe import moe_gating_top_k

from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location_dispatch import (
    solve_lplb_prob,
    topk_ids_logical_to_physical,
)
from sglang.srt.hardware_backend.npu.moe.routing_metadata import get_image_mask
from sglang.srt.layers.moe.topk import (
    StandardTopKOutput,
    _zero_topk_weights_padded_region,
    apply_routing_simulation,
    capture_routed_experts_if_allowed,
    fused_shared_expert_weight,
    is_routed_scaling_factor_fused_in_topk,
    remap_topk_for_per_rank_shared_slots,
    routing_simulation_enabled,
    select_experts,
)
from sglang.srt.layers.moe.utils import has_per_rank_fused_shared_slots
from sglang.srt.runtime_context import get_exec, get_forward

if TYPE_CHECKING:
    from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
    from sglang.srt.layers.moe.topk import TopKConfig, TopKOutput


def _use_visual_bias(moe, input_ids, forward_batch) -> bool:
    if moe.gate.e_score_correction_bias_vl is None or input_ids is None:
        return False
    # Match vision_topk: normalized image IDs select the visual bias per
    # row, regardless of batch composition or prefill graph capture.
    return (
        forward_batch is None
        or forward_batch.forward_mode.is_extend_without_speculative()
    )


def ascend_ops_topk(moe, hidden_states, logits, input_ids, forward_batch):
    """Select visual correction bias for image rows on AscendOps."""
    if not _use_visual_bias(moe, input_ids, forward_batch):
        return moe.topk(hidden_states, logits)

    image = get_image_mask(logits.shape[0], input_ids, moe.config.image_token_id)
    bound, dispatch_info = moe.topk.routing_inputs()
    get_forward().set("npu_moe_valid_topk_ids", True)
    return fused_topk_npu(
        hidden_states,
        logits,
        moe.topk.topk_config,
        num_token_non_padded=bound,
        expert_location_dispatch_info=dispatch_info,
        layer_id=moe.layer_id,
        image_mask=image,
        image_bias=moe.gate.e_score_correction_bias_vl,
    )


def fused_topk_npu(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    topk_config: "TopKConfig",
    num_token_non_padded: Optional[torch.Tensor] = None,
    expert_location_dispatch_info: Optional["ExpertLocationDispatchInfo"] = None,
    layer_id: Optional[int] = None,
    *,
    image_mask: Optional[torch.Tensor] = None,
    image_bias: Optional[torch.Tensor] = None,
) -> "TopKOutput":
    use_grouped_topk = topk_config.use_grouped_topk
    renormalize = topk_config.renormalize
    correction_bias = topk_config.correction_bias

    # The NPU gates select routed experts only; shared columns are appended in
    # _finalize_topk_npu according to the backend's shared-slot layout.
    num_shared = topk_config.num_shared_topk_slots
    k_routed = topk_config.top_k - num_shared

    # sqrtsoftplus (DSV4 noaux_tc): top-k over (scores + bias); weights from
    # un-biased scores. norm_type=2 fuses softplus/sqrt/topk/gather/norm/cast.
    if topk_config.scoring_func == "sqrtsoftplus":
        routed_scaling_factor = (
            float(topk_config.routed_scaling_factor)
            if topk_config.apply_routed_scaling_factor_on_output
            else 1.0
        )
        logits = router_logits.float()
        topk_weights, topk_ids, _ = moe_gating_top_k(
            x=logits,
            k=k_routed,
            bias=correction_bias.float() if correction_bias is not None else None,
            norm_type=2,
            routed_scaling_factor=routed_scaling_factor,
        )
        if image_mask is not None:
            # CANN accepts one bias vector per call, not one per token.
            image_weights, image_ids, _ = moe_gating_top_k(
                x=logits,
                k=k_routed,
                bias=image_bias,
                norm_type=2,
                routed_scaling_factor=routed_scaling_factor,
            )
            image_mask = image_mask[:, None]
            topk_weights = torch.where(image_mask, image_weights, topk_weights)
            topk_ids = torch.where(image_mask, image_ids, topk_ids)
        topk_weights = topk_weights.to(torch.float32)

    # Fast path: simple top-k without grouped routing and bias. The op applies
    # softmax scoring, so it must not match other scoring functions (e.g.
    # sigmoid without bias).
    elif (
        not use_grouped_topk
        and correction_bias is None
        and topk_config.scoring_func == "softmax"
    ):
        topk_weights, topk_ids, _ = torch.ops.npu.npu_moe_gating_top_k_softmax(
            router_logits,
            k=k_routed,
        )

        if renormalize:
            from sgl_kernel_npu.operators.norm import l1_norm

            topk_weights = l1_norm(topk_weights)
        topk_weights = topk_weights.to(torch.float32)

    # Support grouped top-k or correction bias or sigmoid or routed_scaling_factor
    elif (
        correction_bias is not None
        or topk_config.scoring_func == "sigmoid"
        or num_token_non_padded is not None
    ):
        topk_weights, topk_ids, _ = moe_gating_top_k(
            x=router_logits.to(torch.float32),
            k=k_routed,
            bias=(
                correction_bias.to(torch.float32)
                if correction_bias is not None
                else None
            ),
            # num_expert_group and topk_group in some topk_config without group is None, (not supported by this ops)
            k_group=topk_config.topk_group if use_grouped_topk else 1,
            group_count=topk_config.num_expert_group if use_grouped_topk else 1,
            group_select_mode=(1 if use_grouped_topk else 0),
            # Sigmoid already normalizes selected weights; CANN 9.1 only accepts 0.
            renorm=0 if topk_config.scoring_func == "sigmoid" else renormalize,
            # 1 for sigmoid, 0 for softmax
            norm_type=(0 if topk_config.scoring_func == "softmax" else 1),
            # MegaMoE adds the unscaled shared expert after the routed sum.
            # Apply the routed factor here exactly once, before that addition.
            routed_scaling_factor=(
                topk_config.routed_scaling_factor
                if topk_config.apply_routed_scaling_factor_on_output
                or get_forward().npu_mega_moe_shared_args is not None
                else 1
            ),
            eps=float(1e-20),
        )
        topk_weights = topk_weights.to(torch.float32)

    # torch native is not yet supported num_token_non_padded
    # Fallback to torch native implementation
    else:
        topk_config.torch_native = True
        return select_experts(
            hidden_states=hidden_states,
            layer_id=layer_id,
            router_logits=router_logits,
            topk_config=topk_config,
            num_token_non_padded=num_token_non_padded,
            expert_location_dispatch_info=expert_location_dispatch_info,
        )

    return _finalize_topk_npu(
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        router_logits=router_logits,
        topk_config=topk_config,
        num_token_non_padded=num_token_non_padded,
        expert_location_dispatch_info=expert_location_dispatch_info,
        layer_id=layer_id,
    )


def _finalize_topk_npu(
    *,
    topk_ids,
    topk_weights,
    router_logits,
    topk_config,
    num_token_non_padded,
    expert_location_dispatch_info,
    layer_id,
):
    # The gates returned routed-only columns; append shared columns here.
    num_shared = topk_config.num_shared_topk_slots
    if routing_simulation_enabled():
        # Benchmark-only override: rewrite the router's pick with a balanced
        # round-robin/uniform assignment before the logical->physical remap.
        # The gates emit routed-only columns here, so only those ids are
        # simulated and the shared columns appended below keep the weight this
        # computes. Keep valid ids on padded rows (NPU dispatch relies on them)
        # and only zero their weights below, so pass no padding mask here.
        apply_routing_simulation(
            topk_ids,
            topk_weights,
            router_logits.shape[1],
            num_routed_topk=topk_ids.shape[1],
            top_k=topk_ids.shape[1] + num_shared,
            layer_id=layer_id,
        )

    # 1) Recorder / capturer only see routed experts.
    capture_routed_experts_if_allowed(topk_config, layer_id, topk_ids)

    # 2) EPLB remaps routed experts only (shared ids live outside its table).
    # LPLB's solver also takes routed ids, without the shared columns.
    log2phy_prob = solve_lplb_prob(topk_ids, expert_location_dispatch_info, layer_id)
    routed_ids = topk_ids_logical_to_physical(
        topk_ids, expert_location_dispatch_info, log2phy_prob
    )

    # 3) Append shared columns according to the shared-slot layout.
    if num_shared:
        num_physical_routed = (
            expert_location_dispatch_info.num_physical_experts
            if expert_location_dispatch_info is not None
            else router_logits.shape[1]
        )
        if has_per_rank_fused_shared_slots(num_shared):
            # deepep / ascend_ops: each rank owns one shared slot at the end of
            # its local expert block. ascend_fuseep is not in this set.
            topk_ids, topk_weights = remap_topk_for_per_rank_shared_slots(
                routed_ids,
                topk_weights,
                num_shared,
                num_physical_routed,
                topk_config,
            )
        else:
            # Global shared slot (none + ep=1): shared id follows all routed ids.
            shared_ids = (
                num_physical_routed
                + torch.arange(
                    num_shared, dtype=routed_ids.dtype, device=routed_ids.device
                )
            ).expand(routed_ids.shape[0], -1)
            shared_weights = topk_weights.new_full(
                (topk_weights.shape[0], num_shared),
                fused_shared_expert_weight(
                    routed_scaling_factor=topk_config.routed_scaling_factor,
                    fused_in_topk=is_routed_scaling_factor_fused_in_topk(topk_config),
                ),
            )
            if topk_config.fused_shared_experts_scaling_factor is not None:
                shared_weights *= topk_config.fused_shared_experts_scaling_factor
            topk_ids = torch.cat([routed_ids, shared_ids], dim=-1)
            topk_weights = torch.cat([topk_weights, shared_weights], dim=-1)
    else:
        topk_ids = routed_ids
    # NPU dispatch retains valid IDs; duplicating a padded row's routes onto
    # expert zero can exceed per-expert capacity in fused dispatch backends.
    _zero_topk_weights_padded_region(topk_weights, num_token_non_padded)
    recorder_ids = routed_ids
    if (
        num_token_non_padded is not None
        and get_exec().moe.expert_distribution_recorder_mode is not None
    ):
        rows = torch.arange(topk_ids.shape[0], device=topk_ids.device)
        recorder_ids = routed_ids.masked_fill(
            (rows >= num_token_non_padded)[:, None], -1
        )
    get_global_expert_distribution_recorder().on_select_experts(topk_ids=recorder_ids)
    return StandardTopKOutput(topk_weights, topk_ids, router_logits)
