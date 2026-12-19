from __future__ import annotations

import os
import re

import torch
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location_dispatch import transform_select_experts_inputs
from sglang.srt.layers.moe.topk import (
    _RENORMALIZE_SUM_EPSILON,
    StandardTopKOutput,
    StandardTopKOutputPacked,
    _mask_topk_ids_padded_region,
    _post_process_topk_ids,
    _zero_topk_weights_padded_region,
    apply_routing_simulation,
    routing_simulation_enabled,
)
from sglang.srt.layers.moe.utils import (
    get_moe_a2a_backend,
)
from sglang.srt.runtime_context import get_forward, get_model, get_serving
from sglang.srt.utils import is_cuda

# Non-BOS MoE router guard for DeepSeek-V4.1-Flash-1214.
# Masks the 22 BOS-spine massive-activation experts (0.143% of 15,360 routed
# experts across 19 layers in L15..L37; L0..L14, L17, L19, L32, L36, and L38..L39
# untouched) for all non-BOS tokens (input_ids != bos_token_id), while keeping
# BOS (pos 0, token_id == bos_token_id) 100% untouched so attention sinks remain
# intact. Excludes L36 E370 (high-reuse delimiter expert) to prevent delimiter->digit
# logprob spikes and long-context NLL drift.
_NON_BOS_MASK_PENALTY = -10000.0
_NON_BOS_GUARD_NUM_EXPERTS = 384
_NON_BOS_GUARD_NUM_LAYERS = 40
_DSV41_1214_NAME_RE = re.compile(r"(?:^|[^0-9])1214(?:$|[^0-9])")

_DSV41_1214_NON_BOS_EXPERT_MASK: dict[int, tuple[int, ...]] = {
    15: (355,),
    16: (3,),
    18: (147,),
    20: (180,),
    21: (320,),
    22: (121,),
    23: (268,),
    24: (339,),
    25: (244,),
    26: (170,),
    27: (223,),
    28: (7,),
    29: (18, 243),
    30: (50,),
    31: (370,),
    33: (332,),
    34: (344,),
    35: (282, 316, 364),
    37: (290,),
}


def _is_dsv41_1214_checkpoint(
    model_path: str | None, served_model_name: str | None
) -> bool:
    for candidate in (model_path, served_model_name):
        if not candidate:
            continue
        leaf = os.path.basename(candidate.rstrip("/\\"))
        if leaf and _DSV41_1214_NAME_RE.search(leaf):
            return True
    return False


def _resolve_non_bos_guard_enabled(gate) -> bool:
    mode = (envs.SGLANG_DSV41_NON_BOS_EXPERT_GUARD.get() or "").strip().lower()
    if mode in ("0", "false", "off", ""):
        return False
    if mode in ("1", "true", "on"):
        return True
    if mode != "auto":
        raise ValueError(
            "SGLANG_DSV41_NON_BOS_EXPERT_GUARD must be auto, 0/false/off, or 1/true/on; "
            f"got {mode!r}"
        )
    try:
        model_path = get_model().model_path
    except ValueError:
        model_path = None
    try:
        served_model_name = get_serving().served_model_name
    except ValueError:
        served_model_name = None
    auto_key = (model_path, served_model_name)
    cached = getattr(gate, "_dsv41_non_bos_auto_cache", None)
    if cached is not None and cached[0] == auto_key:
        return cached[1]
    enabled = _is_dsv41_1214_checkpoint(model_path, served_model_name)
    gate._dsv41_non_bos_auto_cache = (auto_key, enabled)
    return enabled


def non_bos_expert_guard_active(moe) -> bool:
    """Whether the DeepSeek-V4.1-Flash-1214 non-BOS MoE router guard applies to ``moe``."""
    if getattr(moe.config, "model_type", None) != "deepseek_v41":
        return False
    if getattr(moe, "is_nextn", False):
        return False
    if (
        getattr(moe.config, "num_hidden_layers", _NON_BOS_GUARD_NUM_LAYERS)
        != _NON_BOS_GUARD_NUM_LAYERS
    ):
        return False
    if moe.layer_id not in _DSV41_1214_NON_BOS_EXPERT_MASK:
        return False
    bias = getattr(moe.gate, "e_score_correction_bias", None)
    if bias is None or bias.shape != (_NON_BOS_GUARD_NUM_EXPERTS,):
        return False
    return _resolve_non_bos_guard_enabled(moe.gate)


def _get_non_bos_masked_biases(moe, correction_bias, correction_bias_vl):
    """Return cached (bias_non_bos, bias_vl_non_bos) if guard applies, else None."""
    if not non_bos_expert_guard_active(moe):
        return None
    if correction_bias.shape != (_NON_BOS_GUARD_NUM_EXPERTS,):
        return None
    masked_ids = _DSV41_1214_NON_BOS_EXPERT_MASK[moe.layer_id]
    cache_key = (
        correction_bias.data_ptr(),
        correction_bias._version,
        correction_bias_vl.data_ptr() if correction_bias_vl is not None else 0,
        correction_bias_vl._version if correction_bias_vl is not None else 0,
    )
    cached = getattr(moe.gate, "_dsv41_non_bos_bias_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1], cached[2]
    idx = torch.tensor(masked_ids, dtype=torch.long, device=correction_bias.device)
    bias_non_bos = correction_bias.clone().contiguous()
    bias_non_bos.index_fill_(0, idx, _NON_BOS_MASK_PENALTY)
    if correction_bias_vl is not None:
        bias_vl_non_bos = correction_bias_vl.clone().contiguous()
        bias_vl_non_bos.index_fill_(0, idx, _NON_BOS_MASK_PENALTY)
    else:
        bias_vl_non_bos = None
    moe.gate._dsv41_non_bos_bias_cache = (cache_key, bias_non_bos, bias_vl_non_bos)
    return bias_non_bos, bias_vl_non_bos


def _batch_has_vision_tokens() -> bool:
    fb = get_forward().forward_batch
    if fb is None:
        return False
    if not fb.forward_mode.is_extend():
        return False
    return bool(fb.contains_image_inputs() or fb.contains_video_inputs())


def _live_bos_row_indices(
    input_ids: torch.Tensor,
    bos_token_id: int,
    num_token_non_padded: torch.Tensor | None,
    dp_real_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    bos_mask = input_ids == bos_token_id
    if num_token_non_padded is not None:
        row_ids = torch.arange(input_ids.shape[0], device=input_ids.device)
        bos_mask = bos_mask & (row_ids < num_token_non_padded)
    if (
        dp_real_rows is not None
        and dp_real_rows.numel() > 0
        and input_ids.shape[0] % dp_real_rows.numel() == 0
    ):
        row_ids = torch.arange(input_ids.shape[0], device=input_ids.device)
        slot_rows = input_ids.shape[0] // dp_real_rows.numel()
        bos_mask = bos_mask & (
            (row_ids % slot_rows) < dp_real_rows[row_ids // slot_rows]
        )
    return bos_mask.nonzero(as_tuple=True)[0]


def vision_topk(
    moe,
    logits,
    input_ids,
    num_token_non_padded=None,
    expert_location_dispatch_info=None,
):
    bound, dispatch_info = moe.topk.routing_inputs()
    if num_token_non_padded is None:
        num_token_non_padded = bound
    if expert_location_dispatch_info is None:
        expert_location_dispatch_info = dispatch_info
    config = moe.topk.topk_config
    logits, correction_bias = transform_select_experts_inputs(
        logits, moe.gate.e_score_correction_bias, expert_location_dispatch_info
    )
    correction_bias_vl = moe.gate.e_score_correction_bias_vl
    is_fake_ep = (
        expert_location_dispatch_info is not None
        and expert_location_dispatch_info.ep_dispatch_algorithm == "fake"
    )
    if is_fake_ep and correction_bias_vl is not None:
        correction_bias_vl = torch.zeros_like(correction_bias_vl)

    masked_pair = (
        None
        if is_fake_ep
        else _get_non_bos_masked_biases(moe, correction_bias, correction_bias_vl)
    )
    bos_token_id = getattr(moe.config, "bos_token_id", 0)
    if bos_token_id is None:
        bos_token_id = 0

    num_shared_topk_slots = config.num_shared_topk_slots
    use_mega_moe = get_moe_a2a_backend().is_megamoe()
    if is_cuda():
        from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

        # Same admission as _fused_gate_emits_packed_ids: the shared-expert slots
        # rescaled below would rewrite weights after the router.
        packed_topk = None
        if (
            num_shared_topk_slots == 0
            and expert_location_dispatch_info is None
            and not use_mega_moe
            and not routing_simulation_enabled()
            and config.runner_backend is not None
            and config.runner_backend.is_flashinfer_mxfp4()
        ):
            packed_topk = torch.empty(
                (logits.shape[0], config.top_k), dtype=torch.int32, device=logits.device
            )

        if masked_pair is not None and input_ids is not None:
            bias_non_bos, bias_vl_non_bos = masked_pair
            if not _batch_has_vision_tokens() or bias_vl_non_bos is None:
                # Text-only prefill, decode, and target-verify (incl. all CUDA graphs):
                # single native moe_route_warp kernel with zero extra latency.
                # Non-BOS tokens use bias_non_bos; BOS (token_id == bos_token_id) uses
                # the original untouched correction_bias.
                weights, indices = moe_fused_gate(
                    logits,
                    bias_non_bos,
                    topk=config.top_k,
                    scoring_func="sqrtsoftplus",
                    num_fused_shared_experts=num_shared_topk_slots,
                    bias_alt=correction_bias,
                    input_ids=input_ids,
                    bias_alt_token_id=bos_token_id,
                    renormalize=config.renormalize and config.top_k > 1,
                    renormalize_epsilon=_RENORMALIZE_SUM_EPSILON,
                    routed_scaling_factor=config.routed_scaling_factor,
                    apply_routed_scaling_factor_on_output=config.apply_routed_scaling_factor_on_output,
                    num_token_non_padded=num_token_non_padded,
                    packed_out=packed_topk,
                    sqrtsoftplus_log1p=True,
                )
            else:
                # Multimodal prefill (eager): mask non-BOS on both text & vision biases,
                # then restore exact original bias on live (non-padded) BOS rows.
                weights, indices = moe_fused_gate(
                    logits,
                    bias_non_bos,
                    topk=config.top_k,
                    scoring_func="sqrtsoftplus",
                    num_fused_shared_experts=num_shared_topk_slots,
                    bias_alt=bias_vl_non_bos,
                    input_ids=input_ids,
                    bias_alt_token_id=moe.config.image_token_id,
                    renormalize=config.renormalize and config.top_k > 1,
                    renormalize_epsilon=_RENORMALIZE_SUM_EPSILON,
                    routed_scaling_factor=config.routed_scaling_factor,
                    apply_routed_scaling_factor_on_output=config.apply_routed_scaling_factor_on_output,
                    num_token_non_padded=num_token_non_padded,
                    packed_out=packed_topk,
                    sqrtsoftplus_log1p=True,
                )
                fb = get_forward().forward_batch
                get_dp_real_rows = (
                    getattr(fb, "moe_dp_real_rows", None) if fb is not None else None
                )
                dp_real_rows = (
                    get_dp_real_rows()
                    if callable(get_dp_real_rows)
                    else get_dp_real_rows
                )
                bos_idx = _live_bos_row_indices(
                    input_ids, bos_token_id, num_token_non_padded, dp_real_rows
                )
                if bos_idx.numel() > 0:
                    bos_packed = (
                        torch.empty(
                            (bos_idx.numel(), config.top_k),
                            dtype=torch.int32,
                            device=logits.device,
                        )
                        if packed_topk is not None
                        else None
                    )
                    bos_w, bos_i = moe_fused_gate(
                        logits.index_select(0, bos_idx),
                        correction_bias,
                        topk=config.top_k,
                        scoring_func="sqrtsoftplus",
                        num_fused_shared_experts=num_shared_topk_slots,
                        renormalize=config.renormalize and config.top_k > 1,
                        renormalize_epsilon=_RENORMALIZE_SUM_EPSILON,
                        routed_scaling_factor=config.routed_scaling_factor,
                        apply_routed_scaling_factor_on_output=config.apply_routed_scaling_factor_on_output,
                        packed_out=bos_packed,
                        sqrtsoftplus_log1p=True,
                    )
                    weights.index_copy_(0, bos_idx, bos_w)
                    indices.index_copy_(0, bos_idx, bos_i)
                    if packed_topk is not None and bos_packed is not None:
                        packed_topk.index_copy_(0, bos_idx, bos_packed)
        else:
            gate_bias = correction_bias
            if masked_pair is not None and input_ids is None:
                fb = get_forward().forward_batch
                if fb is not None and not fb.forward_mode.is_extend():
                    gate_bias = masked_pair[0]
            weights, indices = moe_fused_gate(
                logits,
                gate_bias,
                topk=config.top_k,
                scoring_func="sqrtsoftplus",
                num_fused_shared_experts=num_shared_topk_slots,
                bias_alt=correction_bias_vl,
                input_ids=input_ids,
                bias_alt_token_id=moe.config.image_token_id,
                renormalize=config.renormalize and config.top_k > 1,
                renormalize_epsilon=_RENORMALIZE_SUM_EPSILON,
                routed_scaling_factor=config.routed_scaling_factor,
                apply_routed_scaling_factor_on_output=config.apply_routed_scaling_factor_on_output,
                num_token_non_padded=num_token_non_padded,
                packed_out=packed_topk,
                sqrtsoftplus_log1p=True,
            )
        weights, indices = _finish_vision_topk(
            moe,
            logits,
            weights,
            indices,
            num_token_non_padded,
            expert_location_dispatch_info,
            padded_rows_masked=True,
        )
        if packed_topk is not None:
            return StandardTopKOutputPacked(weights, indices, logits, packed_topk)
        return StandardTopKOutput(weights, indices, logits)
    scores = F.softplus(logits.float()).sqrt()
    if input_ids is None:
        bias = correction_bias
        if masked_pair is not None:
            fb = get_forward().forward_batch
            if fb is not None and not fb.forward_mode.is_extend():
                bias = masked_pair[0]
    elif masked_pair is not None:
        bias_non_bos, bias_vl_non_bos = masked_pair
        non_bos_bias = (
            torch.where(
                (input_ids == moe.config.image_token_id)[:, None],
                bias_vl_non_bos,
                bias_non_bos,
            )
            if bias_vl_non_bos is not None
            else bias_non_bos
        )
        bias = torch.where(
            (input_ids == bos_token_id)[:, None],
            correction_bias,
            non_bos_bias,
        )
    else:
        bias = (
            torch.where(
                (input_ids == moe.config.image_token_id)[:, None],
                correction_bias_vl,
                correction_bias,
            )
            if correction_bias_vl is not None
            else correction_bias
        )
    # The shared slots appended below use the same layout as biased_grouped_topk_gpu.
    topk_routed = config.top_k - num_shared_topk_slots
    indices = (scores + bias).topk(topk_routed, dim=-1).indices
    weights = scores.gather(-1, indices)
    routed_sum = weights.sum(-1, keepdim=True, dtype=torch.float32)
    if num_shared_topk_slots:
        shared_ids = logits.shape[-1] + torch.arange(
            num_shared_topk_slots, device=indices.device, dtype=indices.dtype
        )
        indices = torch.cat(
            [indices, shared_ids.expand(indices.shape[0], -1)],
            dim=-1,
        )
        weights = F.pad(weights, (0, num_shared_topk_slots))
        weights[:, topk_routed:] = routed_sum / config.routed_scaling_factor
    if config.renormalize and config.top_k > 1:
        weights = weights / (routed_sum + _RENORMALIZE_SUM_EPSILON)
    if config.apply_routed_scaling_factor_on_output:
        weights = weights * config.routed_scaling_factor
    weights, indices = weights.float(), indices.int()
    weights, indices = _finish_vision_topk(
        moe,
        logits,
        weights,
        indices,
        num_token_non_padded,
        expert_location_dispatch_info,
    )
    return StandardTopKOutput(weights, indices, logits)


def _finish_vision_topk(
    moe,
    logits,
    weights,
    indices,
    num_token_non_padded,
    expert_location_dispatch_info,
    padded_rows_masked=False,
):
    config = moe.topk.topk_config
    use_mega_moe = get_moe_a2a_backend().is_megamoe()
    if routing_simulation_enabled():
        apply_routing_simulation(
            indices,
            weights,
            logits.shape[1],
            num_routed_topk=config.top_k - config.num_shared_topk_slots,
            top_k=config.top_k,
            layer_id=moe.layer_id,
        )
        padded_rows_masked = False
    indices, weights, recorder_ids = _post_process_topk_ids(
        indices,
        weights,
        config,
        logits,
        moe.layer_id,
        num_token_non_padded=num_token_non_padded,
        expert_location_dispatch_info=expert_location_dispatch_info,
        padded_rows_masked=padded_rows_masked,
    )
    if recorder_ids is not None:
        get_global_expert_distribution_recorder().on_select_experts(
            topk_ids=recorder_ids
        )
    # Shared-slot remapping can overwrite padded weights; mask last so idle
    # and partially padded DP ranks never dispatch a phantom shared expert.
    if num_token_non_padded is not None and (
        not padded_rows_masked or (use_mega_moe and config.num_shared_topk_slots)
    ):
        _mask_topk_ids_padded_region(indices, num_token_non_padded)
        _zero_topk_weights_padded_region(weights, num_token_non_padded)
    return weights, indices
