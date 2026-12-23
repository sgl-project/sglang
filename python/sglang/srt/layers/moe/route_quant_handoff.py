"""Attempt-and-verify handoff for the fused K3 MoE-front prep launch.

At decode batch sizes the chain between the K3 fused-front GEMM and the
trtllm-gen SiTU MoE op is three tiny back-to-back kernels on the critical
path — route_radix (top-16 of 896), the triton ``(id << 16) | bf16(weight)``
pack, and per_token_group_quant (mxfp8, ``[T, 3584]``) — about 7.5 us busy
plus two extra launches per MoE layer, each leaving the SMs near idle. The
fused kernel (kernels/ops/moe/moe_route_quant_fused.py) runs all three in one
launch: routing CTAs and one quant CTA per token, concurrently.

The inputs live in different modules (router logits reach the router through
TopK, activations through the MoE runner), so the fusion is wired as a
consume-once stash instead of new signatures:

    KimiK3MoE._forward_routed*      stage(x) before self.topk, clear() after
                                    the experts call
    biased_grouped_topk_gpu         try_route_quant_fused() replaces the
                                    moe_fused_gate call on a hit
    Mxfp4MoEMethod.apply (situ)     take(x) skips the quant and the pack

The same bracket carries the FP8 block-scale variant (sigmoid_topk_fp8_quant:
AOT-numerics sigmoid top-8 of 256 + group-128 fp8 quant, GLM-5 today):

    DeepseekV2MoE.forward_normal_dual_stream   stage(x) / clear()
    biased_topk_aot_gate_numerics              try_sigmoid_topk_fp8_quant()
    fused_experts_none_to_flashinfer_trtllm_fp8  take(x) skips the quant

Every step is fallback-safe: if the routing dispatch never consumes the staged
request (different model, uncovered shape, triton fallback) or the runner's
``take`` misses (activations re-viewed or copied), the unfused chain runs as
before. The stage/clear bracket in the model layer guarantees a published
entry can never leak into another layer whose allocator reused the same
activation address.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import msgspec
import torch

from sglang.kernels.ops.moe import sigmoid_topk_fp8_quant, sigmoid_topk_nvfp4_quant


class _Handoff(msgspec.Struct):
    # staged by the model layer: the activation rows the runner will quantize
    request_x: Optional[torch.Tensor] = None
    request_layer: Optional[Any] = None
    request_nvfp4_global_scale: Optional[torch.Tensor] = None
    num_token_non_padded: Optional[torch.Tensor] = None
    fused_routing_ok: bool = False
    padded_rows_masked: bool = False
    # published by the routing dispatch, keyed by the staged activations
    produced_x: Optional[torch.Tensor] = None
    produced_nvfp4_global_scale: Optional[torch.Tensor] = None
    packed: Optional[torch.Tensor] = None
    prepared_ids: Optional[torch.Tensor] = None
    routing_metadata: Optional[Any] = None
    da_body: Optional[Any] = None
    x_q: Optional[torch.Tensor] = None
    x_s: Optional[torch.Tensor] = None


_handoff = _Handoff()


def stage(
    x: torch.Tensor,
    layer: Optional[Any] = None,
    *,
    nvfp4_global_scale: Optional[torch.Tensor] = None,
) -> None:
    """Publish the routed activations for the upcoming topk call. Caller pairs
    this with clear() after the experts call (try/finally)."""
    clear()
    _handoff.request_x = x
    _handoff.request_layer = layer
    _handoff.request_nvfp4_global_scale = nvfp4_global_scale


def clear() -> None:
    global _handoff
    _handoff = _Handoff()


def bind_select_experts(
    num_token_non_padded: Optional[torch.Tensor], fused_routing_ok: bool
) -> None:
    if _handoff.request_x is None:
        return
    _handoff.num_token_non_padded = num_token_non_padded
    _handoff.fused_routing_ok = fused_routing_ok


def take_padded_rows_masked() -> bool:
    masked = _handoff.padded_rows_masked
    # Writing only a set flag keeps the common unstaged call free of a
    # msgspec.Struct.__setattr__, which graph capture cannot trace.
    if masked:
        _handoff.padded_rows_masked = False
    return masked


def try_route_quant_fused(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    *,
    num_fused_shared_experts: int,
    renormalize: bool,
    routed_scaling_factor: Optional[float],
    apply_routed_scaling_factor_on_output: bool,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused replacement for the ungrouped-sigmoid moe_fused_gate call when a
    staged request covers it. Returns (weights, ids) on a hit, None otherwise
    (caller falls through to the unfused router)."""
    x = _handoff.request_x
    # Both launches below hand the MoE the routes as routed, so a later rewrite
    # (routing simulation, an expert-location remap) would leave them stale.
    if x is None or num_fused_shared_experts != 0 or not _handoff.fused_routing_ok:
        return None
    if routed_scaling_factor is None:
        routed_scaling_factor = 1.0

    from sglang.kernels.ops.moe import kimi_k3_fused_routing, moe_route_quant_fused

    layer = _handoff.request_layer
    if (
        layer is not None
        and kimi_k3_fused_routing.covered(gating_output, correction_bias, topk, x)
        and kimi_k3_fused_routing.available()
    ):
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            select_trtllm_routed_body,
        )

        weights_dtype = kimi_k3_fused_routing.expert_weights_dtype(x.shape[0])
        body = select_trtllm_routed_body(layer, x, topk, weights_dtype)
        if body is not None:
            routed = kimi_k3_fused_routing.fused_routing(
                gating_output,
                correction_bias,
                x,
                topk,
                renormalize=renormalize,
                routed_scaling_factor=routed_scaling_factor,
                apply_scale=apply_routed_scaling_factor_on_output,
                num_token_non_padded=_handoff.num_token_non_padded,
                local_expert_offset=layer.moe_ep_rank * layer.num_local_experts,
                num_local_experts=layer.num_local_experts,
                tile_tokens=body.tile_n,
                weights_dtype=weights_dtype,
            )
            _handoff.padded_rows_masked = True
            _handoff.prepared_ids = routed.ids
            _handoff.routing_metadata = routed.metadata
            _handoff.da_body = body
            return _publish(
                x, routed.weights, routed.ids, routed.ids, routed.x_q, routed.x_s
            )

    if (
        not moe_route_quant_fused.covered(gating_output, correction_bias, topk, x)
        or not moe_route_quant_fused.available()
    ):
        return None

    weights, ids, packed, x_q, x_s = moe_route_quant_fused.route_quant_fused(
        gating_output,
        correction_bias,
        x,
        topk,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        apply_scale=apply_routed_scaling_factor_on_output,
    )
    return _publish(x, weights, ids, packed, x_q, x_s)


def try_sigmoid_topk_fp8_quant(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    *,
    num_fused_shared_experts: int,
    renormalize: bool,
    routed_scaling_factor: float,
    apply_routed_scaling_factor_on_output: bool,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused replacement for the AOT-numerics single-group sigmoid router
    plus the DeepSeek-FP8 group-128 activation quant. Returns
    (weights, ids) on a hit, None otherwise."""
    x = _handoff.request_x
    if (
        x is None
        or _handoff.request_nvfp4_global_scale is not None
        or num_fused_shared_experts != 0
    ):
        return None
    if (
        not sigmoid_topk_fp8_quant.covered(gating_output, correction_bias, topk, x)
        or not sigmoid_topk_fp8_quant.available()
    ):
        return None
    weights, ids, x_q, x_s = sigmoid_topk_fp8_quant.sigmoid_topk_fp8_quant(
        gating_output,
        correction_bias,
        x,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        apply_scale=apply_routed_scaling_factor_on_output,
    )
    return _publish(x, weights, ids, None, x_q, x_s)


def try_sigmoid_topk_nvfp4_quant(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    *,
    num_fused_shared_experts: int,
    renormalize: bool,
    routed_scaling_factor: float,
    apply_routed_scaling_factor_on_output: bool,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused replacement for the AOT-numerics single-group sigmoid router
    plus linear NVFP4 activation quant. Returns (weights, ids) on a hit."""
    x = _handoff.request_x
    global_scale = _handoff.request_nvfp4_global_scale
    if x is None or global_scale is None or num_fused_shared_experts != 0:
        return None
    if not sigmoid_topk_nvfp4_quant.covered(
        gating_output, correction_bias, topk, x, global_scale
    ) or not sigmoid_topk_nvfp4_quant.available(gating_output.device):
        return None
    weights, ids, x_q, x_s = sigmoid_topk_nvfp4_quant.sigmoid_topk_nvfp4_quant(
        gating_output,
        correction_bias,
        x,
        global_scale,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        apply_scale=apply_routed_scaling_factor_on_output,
    )
    return _publish(x, weights, ids, None, x_q, x_s, nvfp4_global_scale=global_scale)


def _publish(x, weights, ids, packed, x_q, x_s, *, nvfp4_global_scale=None):
    _handoff.request_x = None
    _handoff.request_nvfp4_global_scale = None
    _handoff.produced_x = x
    _handoff.produced_nvfp4_global_scale = nvfp4_global_scale
    _handoff.packed = packed
    _handoff.x_q = x_q
    _handoff.x_s = x_s
    return weights, ids


def take_prepared_routing(ids: torch.Tensor) -> Optional[Tuple[Any, Any]]:
    if _handoff.prepared_ids is not ids:
        return None
    out = (_handoff.routing_metadata, _handoff.da_body)
    _handoff.prepared_ids = None
    _handoff.routing_metadata = None
    _handoff.da_body = None
    return out


def take(
    x: torch.Tensor,
    *,
    nvfp4_global_scale: Optional[torch.Tensor] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Consume the published (packed_topk, x_q, x_s) for these exact
    activation rows, or None. Storage identity is verified so a re-viewed or
    copied tensor simply misses."""
    produced = _handoff.produced_x
    if produced is None:
        return None
    if (
        produced.data_ptr() != x.data_ptr()
        or produced.shape != x.shape
        or produced.dtype != x.dtype
        or produced.stride() != x.stride()
    ):
        return None
    produced_gs = _handoff.produced_nvfp4_global_scale
    if nvfp4_global_scale is None:
        if produced_gs is not None:
            return None
    else:
        if (
            produced_gs is None
            or produced_gs.data_ptr() != nvfp4_global_scale.data_ptr()
            or produced_gs.dtype != nvfp4_global_scale.dtype
            or produced_gs.numel() != nvfp4_global_scale.numel()
        ):
            return None
    out = (_handoff.packed, _handoff.x_q, _handoff.x_s)
    _handoff.produced_x = None
    _handoff.produced_nvfp4_global_scale = None
    _handoff.packed = None
    _handoff.x_q = None
    _handoff.x_s = None
    return out
