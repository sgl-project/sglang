# SPDX-License-Identifier: Apache-2.0
"""Runtime hooks connecting BiSpec dual-fidelity MoE packing and survival routing."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.kernels.ops.moe.bispec_dual_fidelity import (
    DualPlane8p4TileCOO,
    bispec_full_moe_forward,
    bispec_narrow_moe_forward,
    pack_bf16_to_8p4_coo,
    warmup_bispec_moe_kernels,
)
from sglang.kernels.ops.moe.bispec_survival_router import (
    bispec_survival_route,
    build_survival_expert_schedule,
)
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_forward,
    get_lora,
    get_model,
    get_spec,
    process_model_config,
    remote_instance_transfer_engine_enabled,
)
from sglang.srt.speculative.bispec_config import (
    BISPEC_UNSUPPORTED_DUAL_PLANE_LOAD_FORMATS,
)
from sglang.srt.utils.log_utils import log_info_on_rank0

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        StandardCombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod

logger = logging.getLogger(__name__)

_DERIVED_WEIGHT_CACHE_ERROR_MSG = (
    "BiSpec 8+4+COO dual-plane packed MoE weights do not support in-place "
    "online weight updates."
)
_WEIGHT_EXPORT_ERROR_MSG = (
    "BiSpec 8+4+COO dual-plane packed MoE weights release the original BF16 "
    "expert parameters and do not support checkpoint export or remote weight transfer."
)
_WEIGHT_CHECKER_ERROR_MSG = (
    "BiSpec 8+4+COO dual-plane packed MoE weights release the original BF16 "
    "expert parameters and do not support WeightChecker snapshots or checksums."
)
_SCHEDULE_CACHE: dict[tuple[int, int, int, int], list[int]] = {}


class BiSpecFilterContext(msgspec.Struct):
    """Per-forward filter metadata read by survival routing and narrow-view MoE."""

    node_weights: torch.Tensor
    exact_mask: torch.Tensor
    expert_budget_ratio: float
    filter_active_topk: int = 0
    num_target_moe_layers: int = 0
    filter_tree_width: int = 1
    spec_lmhead_mode: str = ""
    core_mask_buf: Optional[torch.Tensor] = None
    pool_mask_buf: Optional[torch.Tensor] = None
    demand_buf: Optional[torch.Tensor] = None
    c_orig_buf: Optional[torch.Tensor] = None
    out_weights_buf: Optional[torch.Tensor] = None
    out_ids_buf: Optional[torch.Tensor] = None


class BiSpecPackingSummary(msgspec.Struct):
    """Model-scoped packing statistics inspected after target weight loading completes."""

    num_total_target_moe_layers: int = 0
    num_packed_layers: int = 0
    bf16_bytes_total: int = 0
    logical_packed_bytes_total: int = 0
    resident_packed_bytes_total: int = 0
    outlier_elements_total: int = 0
    total_elements: int = 0
    skip_reasons: dict[str, int] = {}


def _effective_filter_budget_ratio(
    budget_ratio: float, eff_bs: int, tree_width: int = 32
) -> float:
    """Compute BS- and width-adaptive narrow-view expert budget ratio.

    Compact W<=16 filter trees use ``max(0.875, 0.75 * sqrt(bs))`` so BS=1
    allocates ``B=28`` (keeping ``cr16`` strictly faster than ``cr32`` while
    preserving ~97% carry survival) and BS=2/4 allocate ``B=34/48`` for
    ``ratio=0.25``. Wide W>16 trees keep full ``sqrt(bs)`` scaling
    (``B=32/45/64``) to preserve ~99% survival for high-tau cruising.
    """
    if budget_ratio >= 1.0:
        return 1.0
    bs = max(1, int(eff_bs))
    if int(tree_width) <= 16:
        scale = max(0.875, 0.75 * math.sqrt(float(bs)))
    else:
        scale = math.sqrt(float(bs))
    return min(1.0, float(budget_ratio) * scale)


def _lookup_layer_budget(
    *,
    layer_idx: int,
    num_layers: int,
    num_experts: int,
    top_k: int,
    budget_ratio: float,
) -> int:
    if budget_ratio >= 1.0 or num_layers <= 0:
        return num_experts
    ratio_key = int(round(budget_ratio * 10000.0))
    cache_key = (num_layers, num_experts, top_k, ratio_key)
    sched = _SCHEDULE_CACHE.get(cache_key)
    if sched is None:
        avg_budget = max(float(top_k), budget_ratio * float(num_experts))
        sched = build_survival_expert_schedule(
            num_layers=num_layers,
            num_experts=num_experts,
            top_k=top_k,
            avg_budget=avg_budget,
        )
        _SCHEDULE_CACHE[cache_key] = sched
    clamped_idx = max(0, min(len(sched) - 1, layer_idx))
    return sched[clamped_idx]


def _dual_plane_skip_reason(
    method: UnquantizedFusedMoEMethod,
    layer: torch.nn.Module,
) -> Optional[str]:
    if not isinstance(layer, FusedMoE):
        return "non_fused_moe_layer"
    if layer.is_draft:
        return "draft_moe_layer"
    ctx = get_context()
    if ctx.is_config_namespace_published("model"):
        model_bag = get_model()
        load_fmt = str(model_bag.load_format or "auto").lower()
        if load_fmt in BISPEC_UNSUPPORTED_DUAL_PLANE_LOAD_FORMATS:
            return f"unsupported_load_format({load_fmt})"
        if (
            model_bag.remote_instance_weight_loader_seed_instance_ip
            or remote_instance_transfer_engine_enabled()
        ):
            return "remote_instance_weight_transfer"
        weight_cache = str(model_bag.weight_cache_mode or "off").lower()
        if weight_cache != "off":
            return f"weight_cache_enabled({weight_cache})"
        mc = process_model_config()
        if mc is not None and mambaish_config(mc) is not None:
            return "hybrid_mamba_target"
    if ctx.is_config_namespace_published("lora") and get_lora().enable_lora:
        return "lora_enabled"
    if ctx.is_config_namespace_published("exec"):
        exec_bag = get_exec()
        if exec_bag.moe.enable_eplb:
            return "eplb_enabled"
        if exec_bag.features.enable_memory_saver:
            return "memory_saver_enabled"
        if (
            float(exec_bag.offload.cpu_offload_gb or 0) > 0
            or int(exec_bag.offload.offload_group_size or -1) > 0
        ):
            return "cpu_or_group_offload_enabled"
    if not get_moe_a2a_backend().is_none():
        return f"non_standard_a2a_backend({get_moe_a2a_backend().name})"
    if getattr(layer, "num_fused_shared_experts", 0) != 0:
        return "fused_shared_experts"
    if getattr(layer, "_has_host_backed_weights", False):
        return "host_backed_weights"

    cfg = method.moe_runner_config
    if (
        method.with_bias
        or method.use_deep_gemm
        or method.use_flashinfer_cutlass
        or method.use_flashinfer_trtllm_moe
        or method.use_flashinfer_batch_invariant
        or method._aiter_runner is not None
    ):
        return "incompatible_runner_method"
    if (
        cfg.activation != "silu"
        or not cfg.is_gated
        or cfg.apply_router_weight_on_input
        or cfg.no_combine
        or cfg.gemm1_alpha is not None
        or cfg.gemm1_clamp_limit is not None
        or cfg.swiglu_limit is not None
    ):
        return "unsupported_activation_or_clamping"

    w13 = layer.w13_weight
    w2 = layer.w2_weight
    if (
        w13.is_meta
        or w2.is_meta
        or not w13.is_cuda
        or w13.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
        or w13.ndim != 3
        or w2.ndim != 3
        or w13.numel() == 0
        or w2.numel() == 0
    ):
        return "non_cuda_or_non_bf16_weights"
    if (
        w13.shape[1] % 32 != 0
        or w13.shape[2] % 64 != 0
        or w2.shape[1] % 32 != 0
        or w2.shape[2] % 64 != 0
    ):
        return f"unaligned_local_dims(w13={tuple(w13.shape)},w2={tuple(w2.shape)})"
    return None


def maybe_pack_bispec_moe_layer(
    method: UnquantizedFusedMoEMethod,
    layer: torch.nn.Module,
) -> bool:
    """Pack an unquantized target FusedMoE layer into 8+4+COO dual planes at load time."""
    ctx = get_context()
    if not ctx.is_config_namespace_published("spec"):
        return False
    spec = get_spec()
    if not spec.enable_bispec or not spec.speculative_bispec_enable_dual_plane_experts:
        return False

    reason = _dual_plane_skip_reason(method, layer)
    if reason is not None:
        layer._bispec_pack_skip_reason = reason
        return False

    w13_coo = pack_bf16_to_8p4_coo(layer.w13_weight.data)
    w2_coo = pack_bf16_to_8p4_coo(layer.w2_weight.data)

    layer_idx = int(getattr(layer, "layer_id", -1))
    layer._bispec_dual_plane_weights = (w13_coo, w2_coo)
    layer._bispec_moe_layer_idx = max(0, layer_idx)
    layer._bispec_pack_skip_reason = None
    layer._derived_weight_cache_error = _DERIVED_WEIGHT_CACHE_ERROR_MSG
    layer._weight_export_error = _WEIGHT_EXPORT_ERROR_MSG
    layer._weight_checker_error = _WEIGHT_CHECKER_ERROR_MSG
    method._has_bispec_dual_plane = True

    dev = layer.w13_weight.device
    layer.w13_weight.data = torch.empty((0,), dtype=torch.bfloat16, device=dev)
    layer.w2_weight.data = torch.empty((0,), dtype=torch.bfloat16, device=dev)
    torch.cuda.empty_cache()
    return True


def collect_bispec_moe_packing_summary(model: torch.nn.Module) -> BiSpecPackingSummary:
    """Inspect a loaded target model and compute exact deduplicated packed statistics."""
    summary = BiSpecPackingSummary(skip_reasons={})
    packed_idx = 0
    for mod in model.modules():
        if not isinstance(mod, FusedMoE) or mod.is_draft:
            continue
        summary.num_total_target_moe_layers += 1
        packed_pair: Optional[tuple[DualPlane8p4TileCOO, DualPlane8p4TileCOO]] = (
            getattr(mod, "_bispec_dual_plane_weights", None)
        )
        if packed_pair is not None:
            w13_coo, w2_coo = packed_pair
            mod._bispec_moe_layer_idx = packed_idx
            packed_idx += 1
            summary.num_packed_layers += 1
            summary.bf16_bytes_total += int(
                w13_coo.stats["bf16_bytes"] + w2_coo.stats["bf16_bytes"]
            )
            summary.logical_packed_bytes_total += int(
                w13_coo.stats["logical_packed_bytes"]
                + w2_coo.stats["logical_packed_bytes"]
            )
            summary.resident_packed_bytes_total += int(
                w13_coo.stats["resident_packed_bytes"]
                + w2_coo.stats["resident_packed_bytes"]
            )
            summary.outlier_elements_total += int(
                w13_coo.stats["exception_count"] + w2_coo.stats["exception_count"]
            )
            summary.total_elements += int(
                w13_coo.stats["numel"] + w2_coo.stats["numel"]
            )
        else:
            reason = (
                getattr(mod, "_bispec_pack_skip_reason", None) or "not_unquantized_bf16"
            )
            summary.skip_reasons[reason] = summary.skip_reasons.get(reason, 0) + 1

    for mod in model.modules():
        if isinstance(mod, FusedMoE) and not mod.is_draft:
            mod._bispec_num_packed_moe_layers = summary.num_packed_layers
    return summary


def validate_and_log_bispec_moe_packing(model: torch.nn.Module) -> BiSpecPackingSummary:
    """Validate target dual-plane MoE packing coverage after model load completes."""
    summary = collect_bispec_moe_packing_summary(model)
    spec = get_spec()
    if (
        spec.enable_bispec
        and spec.speculative_bispec_enable_dual_plane_experts
        and summary.num_packed_layers == 0
    ):
        raise RuntimeError(
            "BiSpec dual-plane MoE packing was enabled, but 0 of "
            f"{summary.num_total_target_moe_layers} target FusedMoE layers were "
            f"eligible for 8+4+COO packing (skip_reasons={summary.skip_reasons}). "
            "Pass --no-speculative-bispec-enable-dual-plane-experts for "
            "filtering-only mode or use a supported BF16 MoE configuration."
        )

    if summary.num_packed_layers > 0:
        # Pre-warm common decode and prefill M-tile tiers across packed layers'
        # capped exception-loop buckets with has_dropped_slots=True to reduce
        # first-request Triton JIT overhead.
        warm_reps: dict[
            tuple[int, int], tuple[DualPlane8p4TileCOO, DualPlane8p4TileCOO]
        ] = {}
        for mod in model.modules():
            if not isinstance(mod, FusedMoE) or mod.is_draft:
                continue
            packed_pair = getattr(mod, "_bispec_dual_plane_weights", None)
            if packed_pair is None or not packed_pair[0].plane_a.is_cuda:
                continue
            w13_c, w2_c = packed_pair
            exc_key = (
                min(4, max(1, int(w13_c.max_row_tile_exc))),
                min(4, max(1, int(w2_c.max_row_tile_exc))),
            )
            warm_reps.setdefault(exc_key, (w13_c, w2_c))
        if warm_reps:
            coo_w = int(spec.speculative_bispec_coo_mode)
            with torch.no_grad():
                for w13_w, w2_w in warm_reps.values():
                    num_e_w = int(w13_w.plane_a.shape[0])
                    warmup_bispec_moe_kernels(
                        w13_w,
                        w2_w,
                        top_k=min(8, num_e_w),
                        coo_mode=coo_w,
                        full_m_buckets=(
                            4,
                            5,
                            8,
                            12,
                            16,
                            17,
                            20,
                            24,
                            28,
                            32,
                            33,
                            40,
                            48,
                            64,
                            65,
                            128,
                            129,
                            256,
                            257,
                            600,
                            601,
                        ),
                        narrow_m_buckets=(16, 32, 48, 64, 96, 128),
                        include_narrow=True,
                    )

        bf16_gib = summary.bf16_bytes_total / (1024.0**3)
        res_gib = summary.resident_packed_bytes_total / (1024.0**3)
        log_gib = summary.logical_packed_bytes_total / (1024.0**3)
        saved_pct = (
            100.0
            * (1.0 - summary.resident_packed_bytes_total / summary.bf16_bytes_total)
            if summary.bf16_bytes_total > 0
            else 0.0
        )
        outlier_pct = (
            100.0 * summary.outlier_elements_total / summary.total_elements
            if summary.total_elements > 0
            else 0.0
        )
        skip_note = f", skipped={summary.skip_reasons}" if summary.skip_reasons else ""
        log_info_on_rank0(
            logger,
            f"BiSpec packed {summary.num_packed_layers}/"
            f"{summary.num_total_target_moe_layers} target MoE layers into lossless "
            f"8+4+COO (BF16 {bf16_gib:.2f} GiB -> resident {res_gib:.2f} GiB "
            f"[logical {log_gib:.2f} GiB], resident saved {saved_pct:.1f}%, "
            f"outliers {outlier_pct:.4f}%, 0 bit mismatches{skip_note}).",
        )
    return summary


def maybe_forward_bispec_moe_layer(
    method: UnquantizedFusedMoEMethod,
    layer: torch.nn.Module,
    dispatch_output: StandardDispatchOutput,
) -> Optional[StandardCombineInput]:
    """Dispatch a packed MoE layer to narrow 1-byte or full-view 8+4+COO kernels (over bit-exact packed BF16 weights)."""
    packed_pair: Optional[tuple[DualPlane8p4TileCOO, DualPlane8p4TileCOO]] = (
        layer._bispec_dual_plane_weights
    )
    if packed_pair is None:
        return None

    if (
        not hasattr(dispatch_output, "topk_output")
        or dispatch_output.hidden_states.ndim != 2
    ):
        raise RuntimeError(
            "BiSpec dual-plane MoE forward requires StandardDispatchOutput with 2D "
            f"hidden_states and topk_output, got {type(dispatch_output).__name__}."
        )

    from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

    w13_coo, w2_coo = packed_pair
    x = dispatch_output.hidden_states
    topk_out = dispatch_output.topk_output
    topk_weights = topk_out.topk_weights
    topk_ids = topk_out.topk_ids
    routed_scale = method.moe_runner_config.routed_scaling_factor

    fwd_flags = get_forward()
    if fwd_flags.bispec_filter_pass:
        filter_ctx: Optional[BiSpecFilterContext] = fwd_flags.bispec_filter_context
        num_experts = int(w13_coo.plane_a.shape[0])
        top_k = int(topk_ids.shape[1])
        expected_u: Optional[int] = None
        if filter_ctx is not None and filter_ctx.expert_budget_ratio < 1.0:
            ftw = max(1, int(filter_ctx.filter_tree_width))
            eff_bs = max(1, int(x.shape[0]) // ftw)
            eff_ratio = _effective_filter_budget_ratio(
                filter_ctx.expert_budget_ratio, eff_bs, tree_width=ftw
            )
            num_layers = max(
                1,
                int(getattr(layer, "_bispec_num_packed_moe_layers", 0))
                or filter_ctx.num_target_moe_layers,
            )
            expected_u = _lookup_layer_budget(
                layer_idx=int(getattr(layer, "_bispec_moe_layer_idx", 0)),
                num_layers=num_layers,
                num_experts=num_experts,
                top_k=top_k,
                budget_ratio=eff_ratio,
            )
        # Note: bispec_survival_route preserves all top_k exact experts on root
        # rows (exact_mask != 0) and marks dropped slots on non-root rows with -1.
        # Keep k_active=None here so root rows retain full top_k exact routing
        # while _align_moe_blocks skips -1 dropped slots on non-root rows.
        out = bispec_narrow_moe_forward(
            x,
            w13_coo.plane_a,
            w13_coo.scale_row,
            w2_coo.plane_a,
            w2_coo.scale_row,
            topk_weights,
            topk_ids,
            expected_unique_experts=expected_u,
            routed_scaling_factor=routed_scale,
            has_dropped_slots=True,
            k_active=None,
        )
        return StandardCombineInput(hidden_states=out)

    # coo_mode=1: unconditional pre-dot BF16 tile restoration before tl.dot
    #   (never enters fast-band post-loop Band-COO or Split-K).
    # coo_mode=2 (default): zeros exceptional dense slots and on eligible SM89+
    #   fast-band kernels sums dense products across K before adding exact BF16
    #   Band-COO products (with selective dense-vs-COO cancellation / Split-K
    #   partial-cancellation / subnormal repair; intra-dense cancellation across
    #   K tiles follows dense K-sum order rather than per-SUB_K interleaved
    #   order), falling back to coo_mode=1 pre-dot restoration when unavailable.
    coo_mode = (
        int(get_spec().speculative_bispec_coo_mode)
        if get_context().is_config_namespace_published("spec")
        else 2
    )
    out = bispec_full_moe_forward(
        x,
        w13_coo,
        w2_coo,
        topk_weights,
        topk_ids,
        inplace=False,
        coo_mode=coo_mode,
        routed_scaling_factor=routed_scale,
        has_dropped_slots=False,
    )
    return StandardCombineInput(hidden_states=out)


def maybe_route_bispec_filter_experts(
    router_logits: torch.Tensor,
    *,
    layer_id: Optional[int],
    top_k: int,
    renormalize: bool,
    scoring_func: str,
    correction_bias: Optional[torch.Tensor],
    routed_scaling_factor: Optional[float],
    apply_routed_scaling_factor_on_output: bool,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Route narrow-view filter tokens within the layer's survival-weighted expert pool."""
    fwd_flags = get_forward()
    if not fwd_flags.bispec_filter_pass:
        return None
    filter_ctx: Optional[BiSpecFilterContext] = fwd_flags.bispec_filter_context
    if filter_ctx is None or filter_ctx.expert_budget_ratio >= 1.0:
        return None
    if scoring_func not in ("softmax", "sigmoid") or not router_logits.is_cuda:
        return None

    num_tokens, num_experts = router_logits.shape
    if num_tokens <= 0 or num_tokens > filter_ctx.node_weights.shape[0]:
        return None

    ftw = max(1, int(filter_ctx.filter_tree_width))
    eff_bs = max(1, num_tokens // ftw)
    eff_ratio = _effective_filter_budget_ratio(
        filter_ctx.expert_budget_ratio, eff_bs, tree_width=ftw
    )
    if eff_ratio >= 1.0:
        return None
    num_layers = max(1, filter_ctx.num_target_moe_layers)
    eff_layer_idx = 0 if layer_id is None else max(0, int(layer_id))
    target_budget = _lookup_layer_budget(
        layer_idx=eff_layer_idx,
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        budget_ratio=eff_ratio,
    )
    if target_budget >= num_experts:
        return None

    dev = router_logits.device
    has_fast_ws = (
        filter_ctx.core_mask_buf is not None
        and filter_ctx.pool_mask_buf is not None
        and filter_ctx.demand_buf is not None
        and filter_ctx.c_orig_buf is not None
        and filter_ctx.core_mask_buf.shape[0] >= num_experts
        and filter_ctx.pool_mask_buf.shape[0] >= num_experts
        and filter_ctx.demand_buf.shape[0] >= num_experts
        and filter_ctx.c_orig_buf.shape[0] >= num_tokens
    )
    if has_fast_ws:
        core_mask = filter_ctx.core_mask_buf[:num_experts]
        pool_mask = filter_ctx.pool_mask_buf[:num_experts]
        demand_i64 = filter_ctx.demand_buf[:num_experts]
        c_orig = filter_ctx.c_orig_buf[:num_tokens]
        reset_buffers = False
    else:
        core_mask = None
        pool_mask = torch.empty((num_experts,), dtype=torch.int32, device=dev)
        demand_i64 = torch.empty((num_experts,), dtype=torch.int64, device=dev)
        c_orig = torch.empty((num_tokens,), dtype=torch.float32, device=dev)
        reset_buffers = True

    out_w_arg = (
        filter_ctx.out_weights_buf[:num_tokens]
        if (
            filter_ctx.out_weights_buf is not None
            and filter_ctx.out_weights_buf.shape[0] >= num_tokens
            and filter_ctx.out_weights_buf.shape[1] == top_k
        )
        else None
    )
    out_id_arg = (
        filter_ctx.out_ids_buf[:num_tokens]
        if (
            filter_ctx.out_ids_buf is not None
            and filter_ctx.out_ids_buf.shape[0] >= num_tokens
            and filter_ctx.out_ids_buf.shape[1] == top_k
        )
        else None
    )

    return bispec_survival_route(
        router_logits,
        node_weights=filter_ctx.node_weights[:num_tokens],
        exact_mask=filter_ctx.exact_mask[:num_tokens],
        pool_mask_buf=pool_mask,
        demand_buf=demand_i64,
        c_orig_buf=c_orig,
        target_budget=target_budget,
        top_k=top_k,
        k_active=filter_ctx.filter_active_topk,
        renormalize=renormalize,
        scoring_func=scoring_func,
        correction_bias=correction_bias,
        routed_scaling_factor=routed_scaling_factor,
        apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
        core_mask_buf=core_mask,
        reset_buffers=reset_buffers,
        out_weights=out_w_arg,
        out_ids=out_id_arg,
    )
