"""BF16 MegaGate routing for AscendOps."""

import logging

import torch

from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location_dispatch import topk_ids_logical_to_physical
from sglang.srt.hardware_backend.npu.moe.mega_moe import (
    _get_active_mask,
    get_padding_expert_ids,
)
from sglang.srt.layers.moe import mega_gate
from sglang.srt.layers.moe.topk import (
    StandardTopKOutput,
    capture_routed_experts_if_allowed,
    routing_simulation_enabled,
)
from sglang.srt.runtime_context import get_exec, get_forward, get_parallel

logger = logging.getLogger(__name__)

# Fused and regular prefill must agree on visual routing across the row limit.
try:
    from sglang.srt.hardware_backend.npu.moe.visual import get_image_mask
except ModuleNotFoundError as exc:
    if exc.name != "sglang.srt.hardware_backend.npu.moe.visual":
        raise
    get_image_mask = None


# The operator row limit is independent of the expert workspace size.
_MAX_GATE_ROWS = 1 << 20


def mega_gate_supported(moe) -> bool:
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    return is_npu_arch35() and mega_gate.mega_gate_config_supported(moe)


def _within_gate_row_limit(rows: int, provider) -> bool:
    limit = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
    if rows <= limit.get():
        return True
    # A scheduler-sized workspace can exceed the default, never an explicit limit.
    return provider is not None and not limit.is_set() and rows <= provider.capacity


def _direct_route_slots(moe, provider, rows, dispatch_info):
    """Write into provider slots only when routing needs no postprocessing."""
    if provider is None:
        return None
    if dispatch_info is not None and dispatch_info.ep_dispatch_algorithm != "static":
        return None
    if mega_gate.captures_routed_experts(moe):
        return None
    if get_exec().moe.expert_distribution_recorder_mode is not None:
        return None
    return provider.route_slots(moe.experts.is_draft, rows)


def _finalize_staged_ids(moe, ids, valid_mask, dispatch_info, provider):
    """Capture logical routes, record physical routes and pad only for dispatch."""
    ids = ids.to(torch.int32)
    if not moe.is_hash:
        capture_routed_experts_if_allowed(moe.topk.topk_config, moe.layer_id, ids)

    if dispatch_info is not None:
        # MegaGate marks padding with -1, which must not index the placement map.
        if valid_mask is not None:
            ids = torch.where(valid_mask[:, None], ids, 0)
        ids = topk_ids_logical_to_physical(ids, dispatch_info)
        # DeepGEMM and the recorder both skip -1. Restore it after mapping.
        if valid_mask is not None and (
            provider is not None
            or get_exec().moe.expert_distribution_recorder_mode is not None
        ):
            ids = torch.where(valid_mask[:, None], ids, -1)
    get_global_expert_distribution_recorder().on_select_experts(topk_ids=ids)

    if valid_mask is None or provider is not None:
        return ids

    dispatcher = moe.experts.dispatcher
    if getattr(dispatcher, "pads_expert_ids", False):
        # CANN MegaMoE assigns physical IDs while masking the activations.
        return ids
    # Other dispatchers count zero-weight routes. Spread them across EP ranks.
    padding_ids = get_padding_expert_ids(
        ids.shape[1],
        ids.device,
        expert_start=dispatcher.ep_rank * dispatcher.num_local_experts,
        num_experts=dispatcher.num_experts,
    )
    return torch.where(valid_mask[:, None], ids, padding_ids)


def _run_mega_gate(
    moe, hidden_states, input_ids, *, valid_mask, image_mask, dispatch_info, out
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (IDs, weights), mapping IDs in the kernel only for direct writes."""
    from sgl_kernel_npu.operators.moe import bf16_mega_gate

    to_physical_map = logical_count = None
    if out is not None and dispatch_info is not None:
        to_physical_map, logical_count = mega_gate.physical_dispatch_maps(dispatch_info)

    fix_routing_mask = hash_ids = None
    if moe.is_hash:
        rows = hidden_states.shape[0]
        hash_ids = mega_gate.hash_topk_ids(moe, input_ids, rows, valid_mask)
        fix_routing_mask = torch.ones(
            rows, dtype=torch.bool, device=hidden_states.device
        )

    image_bias = moe.gate.e_score_correction_bias_vl if image_mask is not None else None
    # Combine may own the routed scale even when the gate writes directly.
    scale = 1.0
    if moe.routed_scaling_factor_fused_in_topk:
        scale = float(moe.routed_scaling_factor)

    return bf16_mega_gate(
        hidden_states,
        moe.gate.weight,
        moe.config.num_experts_per_tok,
        routed_scaling_factor=scale,
        ep_rank=get_parallel().moe_ep_rank,
        bias=moe.gate.e_score_correction_bias,
        image_bias=image_bias,
        image_token_mask=image_mask,
        mask=valid_mask,
        fix_routing_mask=fix_routing_mask,
        unmapped_topk_idx=hash_ids,
        to_physical_map=to_physical_map,
        logical_count=logical_count,
        out=out,
    )


def try_mega_gate(
    moe, hidden_states, input_ids, forward_batch
) -> StandardTopKOutput | None:
    """Return fused Top-K output or None to use the regular AscendOps router."""
    if not mega_gate.should_use_mega_gate(
        moe, hidden_states, forward_batch, max_rows=_MAX_GATE_ROWS
    ):
        return None
    # The ordinary NPU router already applies the simulated expert assignment.
    if not moe.is_hash and routing_simulation_enabled():
        return None

    rows = hidden_states.shape[0]
    provider = getattr(moe.experts.dispatcher, "fused_experts", None)
    if not _within_gate_row_limit(rows, provider):
        return None

    routing_inputs = mega_gate.resolve_routing_inputs(moe, input_ids)
    if routing_inputs is None:
        return None
    num_token_non_padded, dispatch_info = routing_inputs

    image_mask = None
    if (
        not moe.is_hash
        and moe.gate.e_score_correction_bias_vl is not None
        and forward_batch.forward_mode.is_extend_without_speculative()
    ):
        if get_image_mask is None:
            return None
        if input_ids is not None:
            image_mask = get_image_mask(rows, input_ids, moe.config.image_token_id)

    valid_mask = None
    if num_token_non_padded is not None:
        valid_mask = _get_active_mask(
            rows, num_token_non_padded.flatten(), dtype=torch.bool
        )

    slots = _direct_route_slots(moe, provider, rows, dispatch_info)
    try:
        ids, weights = _run_mega_gate(
            moe,
            hidden_states,
            input_ids,
            valid_mask=valid_mask,
            image_mask=image_mask,
            dispatch_info=dispatch_info,
            out=slots,
        )
    except ImportError as exc:
        # Older wheels lack the operator. Its optional backend also loads lazily.
        moe.mega_gate_supported = False
        logger.warning_once("MegaGate unavailable, using regular routing: %s", str(exc))
        return None

    if slots is None:
        ids = _finalize_staged_ids(moe, ids, valid_mask, dispatch_info, provider)

    # Checkpoint hash routes may repeat expert IDs.
    get_forward().set("npu_moe_valid_topk_ids", not moe.is_hash)
    return StandardTopKOutput(
        topk_weights=weights,
        topk_ids=ids,
        # AscendOps only consumes the selected IDs and weights.
        router_logits=hidden_states.new_empty((0, moe.gate.weight.shape[0])),
    )
