"""DeepSeek-V4 router front for the gfx950 aiter MegaMoE path (SGLANG_HIP_DSV4_MEGA_MOE_ROUTER).

Replaces gate -> TopK / HashTopK -> int32/fp32 casts -> MegaMoE padded-row fill (and, on
the fixed-slot decode instance, MegaMoEV2's own MXFP8 quant) with one routing launch
(two for small decode batches, where the gate GEMM is a split-K kernel feeding it).
Ids, weights, the EPLB map and recorder counts equal the stock chain; any input the fused
launch does not cover returns None and the stock chain runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.kernels.ops.moe.rocm_dsv4_mega_route import (
    DSV4_NUM_ROUTED_EXPERTS,
    dsv4_mega_hash_route_quant,
    dsv4_mega_route_quant,
    gate_partials_supported,
)
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import (
    _ExpertDistributionRecorderNoop,
    get_global_expert_distribution_recorder,
)
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.hash_topk import HashTopK
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.runtime_context import get_exec
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

if TYPE_CHECKING:
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE


class MegaRoute(msgspec.Struct, frozen=True):
    # bf16/fp32 [M, 384]; int32 [M, topk] physical ids, padded rows = num_experts; fp32 [M, topk]
    router_logits: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    # MXFP8 of hidden_states in MegaMoEV2.quantize's layout, or None
    a1: Optional[torch.Tensor] = None
    a1_scale: Optional[torch.Tensor] = None


class _RoutingInputs(msgspec.Struct, frozen=True):
    num_token_non_padded: Optional[torch.Tensor]
    dispatch_map: Optional[torch.Tensor]
    # the stock fused EPLB map+record histogram, filled from the final ids
    load_buffer: Optional[torch.Tensor]


def dsv4_mega_route(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    input_ids_global: Optional[torch.Tensor],
    *,
    quantize: bool,
) -> Optional[MegaRoute]:
    """The fused router front for one MegaMoE call, or None for the stock chain. quantize:
    the call runs on the fixed-slot instance, so also hand it the quantized input."""
    if not _supported_moe(moe, hidden_states):
        return None
    quantize = quantize and _can_quantize(hidden_states)
    if moe.is_hash:
        return _hash_route(moe, hidden_states, input_ids_global, quantize=quantize)
    return _topk_route(moe, hidden_states, quantize=quantize)


def mega_takes_prequant(mega) -> bool:
    """Whether MegaMoEV2.forward_prequant equals forward(x) for this instance: only the
    fixed-slot fp8 instance quantizes x itself, with per_1x32_mx_quant."""
    return bool(mega._s1_fixed_slot) and mega._a_dtype == "fp8"


def mega_prequant_inputs(mega, route: MegaRoute, num_tokens: int):
    """(a1, a1_scale) of the route for forward_prequant (mega_takes_prequant)."""
    if route.a1 is None or not mega_takes_prequant(mega):
        return None
    assert route.a1.dtype == mega._a_torch_dtype
    assert route.a1.shape == (num_tokens, mega._a_view_dim)
    assert route.a1_scale.shape == (num_tokens, mega._s1_scale_dim)
    return route.a1, route.a1_scale


def _supported_moe(moe: DeepseekV2MoE, hidden_states: torch.Tensor) -> bool:
    return (
        moe.gate.is_deepseek_v4
        and moe.num_fused_shared_experts == 0
        and moe.experts.num_experts == DSV4_NUM_ROUTED_EXPERTS
        and moe.gate.weight.dtype == torch.bfloat16
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.dim() == 2
        and hidden_states.shape[0] > 0
    )


def _can_quantize(hidden_states: torch.Tensor) -> bool:
    # a8w4 is the only MegaMoE mode whose activation is MXFP8
    return (
        (envs.SGLANG_AMD_FLYDSL_MEGA_QUANT.get() or "a8w4") == "a8w4"
        and hidden_states.is_contiguous()
        and hidden_states.shape[1] % 32 == 0
    )


def _routing_inputs(topk, *, device) -> Optional[_RoutingInputs]:
    """The stock chain's padded-row count and static EPLB map, or None when it does
    something else (dynamic / LP / fake dispatch)."""
    num_token_non_padded, dispatch_info = topk.routing_inputs()
    if num_token_non_padded is not None and not (
        num_token_non_padded.numel() == 1
        and not num_token_non_padded.dtype.is_floating_point
        and num_token_non_padded.device == device
    ):
        return None
    dispatch_map = None
    if dispatch_info is not None:
        if dispatch_info.ep_dispatch_algorithm != "static":
            return None
        dispatch_map = dispatch_info.partial_logical_to_rank_dispatch_physical_map
        if not (
            dispatch_map is not None
            and dispatch_map.dim() == 1
            and dispatch_map.is_contiguous()
            and dispatch_map.numel() >= DSV4_NUM_ROUTED_EXPERTS
            and dispatch_map.device == device
        ):
            return None
    return _RoutingInputs(
        num_token_non_padded=num_token_non_padded,
        dispatch_map=dispatch_map,
        load_buffer=None,
    )


def _record_ids_needed(num_token_non_padded: Optional[torch.Tensor]) -> bool:
    # The recorder counts padded rows, which carry pad ids here: hand it the stock ids.
    return num_token_non_padded is not None and not isinstance(
        get_global_expert_distribution_recorder(), _ExpertDistributionRecorderNoop
    )


def _record(ids: torch.Tensor, recorder_ids: Optional[torch.Tensor]) -> None:
    get_global_expert_distribution_recorder().on_select_experts(
        topk_ids=recorder_ids if recorder_ids is not None else ids
    )


# ----------------------------- TopK (routed) layers -----------------------------


def _topk_supported(topk) -> bool:
    if not (isinstance(topk, TopK) and topk_module._use_aiter):
        return False
    cfg = topk.topk_config
    return (
        cfg.scoring_func == "sqrtsoftplus"
        and not cfg.use_grouped_topk
        and cfg.custom_routing_function is None
        and cfg.num_shared_topk_slots == 0
        and cfg.renormalize
        and cfg.routed_scaling_factor is not None
        and not cfg.sqrtsoftplus_log1p
        and not cfg.fused_gate_packed_ids
        and cfg.output_format == TopKOutputFormat.STANDARD
        and 0 < cfg.top_k <= 6
        and cfg.correction_bias is not None
        and cfg.correction_bias.dtype in (torch.bfloat16, torch.float32)
        and cfg.correction_bias.shape == (DSV4_NUM_ROUTED_EXPERTS,)
        and cfg.correction_bias.is_contiguous()
        and not topk.enable_waterfill
        and not envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
        and not envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
        and not (
            cfg.allow_routed_experts_capture
            and get_global_experts_capturer() is not None
        )
    )


def _topk_routing_inputs(topk, *, device) -> Optional[_RoutingInputs]:
    """_post_process_topk_ids's HIP branch: the static map only under EPLB remapping,
    except that the MegaMoE prefill fused map+record always applies it."""
    inputs = _routing_inputs(topk, device=device)
    if inputs is None:
        return None
    load_buffer = None
    if (
        envs.SGLANG_AITER_MEGA_EPLB_PREFILL_ONLY.get()
        and envs.SGLANG_AITER_MEGA_EPLB_FUSED_MAP_RECORD.get()
        and envs.SGLANG_AITER_MEGA_RANK_SYNC.get()
        and get_moe_a2a_backend().is_megamoe()
    ):
        load_buffer = (
            get_global_expert_distribution_recorder().get_current_pass_count_buffer()
        )
    if load_buffer is None and not topk_module.is_expert_remapping_enabled():
        return msgspec.structs.replace(inputs, dispatch_map=None)
    return msgspec.structs.replace(inputs, load_buffer=load_buffer)


def _use_gate_partials(moe: DeepseekV2MoE, hidden_states: torch.Tensor) -> bool:
    # The split-K gate pays off only for small batches; the stock gate keeps
    # deterministic inference on its fp32 GEMM.
    return (
        gate_partials_supported(
            num_tokens=hidden_states.shape[0], hidden=hidden_states.shape[1]
        )
        and hidden_states.shape[0] > moe.gate.tiny_router_gemm_max_tokens
        and hidden_states.is_contiguous()
        and moe.gate.weight.is_contiguous()
        and not get_exec().deterministic.enable_deterministic_inference
    )


def _topk_route(
    moe: DeepseekV2MoE, hidden_states: torch.Tensor, *, quantize: bool
) -> Optional[MegaRoute]:
    topk = moe.topk
    if not _topk_supported(topk):
        return None
    inputs = _topk_routing_inputs(topk, device=hidden_states.device)
    if inputs is None:
        return None
    # The fused gate GEMM is for decode, where the fused map+record never runs.
    fused_gate = inputs.load_buffer is None and _use_gate_partials(moe, hidden_states)
    router_logits = None
    if not fused_gate:
        router_logits = moe.gate(hidden_states)
        # RouterGate exposes the AITER gate's bf16 values in fp32. Keep genuine
        # deterministic fp32 GEMM logits on the stock path as before.
        if router_logits.stride(1) != 1 or router_logits.dtype not in (
            torch.bfloat16,
            torch.float32,
        ):
            return None
        if (
            router_logits.dtype == torch.float32
            and get_exec().deterministic.enable_deterministic_inference
        ):
            return None
    record_ids = inputs.load_buffer is None and _record_ids_needed(
        inputs.num_token_non_padded
    )
    cfg = topk.topk_config
    router_logits, weights, ids, a1, a1_scale, recorder_ids = dsv4_mega_route_quant(
        router_logits=router_logits,
        hidden_states=hidden_states if (fused_gate or quantize) else None,
        gate_weight=moe.gate.weight.detach() if fused_gate else None,
        correction_bias=cfg.correction_bias,
        topk=cfg.top_k,
        routed_scaling_factor=cfg.routed_scaling_factor,
        pad_id=moe.experts.num_experts,
        num_token_non_padded=inputs.num_token_non_padded,
        dispatch_map=inputs.dispatch_map,
        pad_weights=not topk_module._skip_hip_pad_mask,
        quantize=quantize,
        record_ids=record_ids,
    )
    if inputs.load_buffer is not None:
        # Padded rows hold pad ids, out of the buffer's range, so they are not counted.
        from sglang.kernels.ops.moe.eplb_map_record import record_physical_counts

        record_physical_counts(ids, inputs.load_buffer)
    else:
        _record(ids, recorder_ids)
    return MegaRoute(
        router_logits=router_logits,
        topk_ids=ids,
        topk_weights=weights,
        a1=a1,
        a1_scale=a1_scale,
    )


# ----------------------------- HashTopK layers -----------------------------


def _hash_supported(topk, input_ids: Optional[torch.Tensor], num_tokens: int) -> bool:
    return (
        type(topk) is HashTopK
        and envs.SGLANG_OPT_USE_FUSED_HASH_TOPK.get()
        and topk.score_func == "sqrtsoftplus"
        and topk.num_shared_topk_slots == 0
        and not topk.apply_routed_scaling_factor_on_output
        and not topk.enable_waterfill
        and topk.tid2eid.dtype == torch.int32
        and topk.tid2eid.is_contiguous()
        and 0 < topk.tid2eid.shape[1] <= 8
        and input_ids is not None
        and input_ids.shape == (num_tokens,)
        and input_ids.is_contiguous()
        and input_ids.dtype in (torch.int32, torch.int64)
    )


def _hash_route(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    input_ids: Optional[torch.Tensor],
    *,
    quantize: bool,
) -> Optional[MegaRoute]:
    topk = moe.topk
    if not _hash_supported(topk, input_ids, hidden_states.shape[0]):
        return None
    inputs = _routing_inputs(topk, device=hidden_states.device)
    if inputs is None:
        return None
    router_logits = moe.gate(hidden_states)
    if router_logits.stride(1) != 1:
        return None
    weights, ids, a1, a1_scale, recorder_ids = dsv4_mega_hash_route_quant(
        router_logits,
        input_ids,
        topk.tid2eid,
        pad_id=moe.experts.num_experts,
        hidden_states=hidden_states if quantize else None,
        num_token_non_padded=inputs.num_token_non_padded,
        dispatch_map=inputs.dispatch_map,
        quantize=quantize,
        record_ids=_record_ids_needed(inputs.num_token_non_padded),
    )
    _record(ids, recorder_ids)
    return MegaRoute(
        router_logits=router_logits,
        topk_ids=ids,
        topk_weights=weights,
        a1=a1,
        a1_scale=a1_scale,
    )
