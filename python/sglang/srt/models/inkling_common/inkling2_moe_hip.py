"""ROCm forward of Inkling2's NVFP4 / MXFP8 experts (Inkling2Experts.uses_hip_path)
and its fused decode routing."""

import torch

from sglang.kernels.ops.communication.inkling2_comm import all_reduce
from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90
from sglang.kernels.ops.gemm.inkling2_linear import linear_k_group_partials
from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90
from sglang.kernels.ops.moe.inkling2_route_hip import (
    ROUTE_FUSED_MAX_TOKENS,
    ROUTE_QUANT_MAX_IDS,
    route_metadata_quantize,
    route_topk_metadata,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.models.inkling_common.inkling2_moe import (
    BF16_COMBINE_MIN_TOKENS,
    RoutedOutput,
)
from sglang.srt.runtime_context import get_parallel


def mfma_reorders(shape):
    """(weight, scale) reorders that load quantized experts of this shape in
    experts_gluon's MFMA order, or (None, None) where Gluon does not take them."""
    if not (experts_hip.MFMA_ORDER and experts_hip.experts_gluon.fits(*shape[1:])):
        return None, None
    gluon = experts_hip.experts_gluon
    return gluon.mfma_order_weights, gluon.mfma_order_scales


def prepare_experts(experts):
    """After loading: AITER's layout where its fused MoE applies; else the identity
    src2dst for the combined decode rows (as on Hopper), kept across reloads, since
    captured graphs hold its address."""
    if experts.aiter_layout:
        from sglang.srt.models.inkling_common import inkling2_moe_aiter

        assert not experts.in_mfma_order("w13") and not experts.in_mfma_order("w2")
        if experts.aiter_moe is None:
            experts.aiter_moe = inkling2_moe_aiter.prepare(experts)
        elif experts.aiter_staged:
            # A reload requantizes each layer once all its tensors arrived; until then nothing changed.
            raise ValueError(
                "Inkling2 AITER experts: incomplete reload, still missing "
                f"{sorted(experts._aiter_checkpoint.keys() - experts.aiter_staged.keys())}"
            )
        return
    if experts._identity is None:
        experts._identity = torch.arange(
            1 << 17, dtype=torch.int32, device=experts.w13_weight.device
        )


def moe_forward(moe, x, combine):
    """Inkling2MoE.forward on this path: AITER's fused MoE where it applies (the fused
    front for decode batches); otherwise gate_and_route's route and quantized x go
    straight to forward_experts."""
    if moe.experts.aiter_moe is not None:
        from sglang.srt.models.inkling_common import inkling2_moe_aiter

        if inkling2_moe_aiter.uses_fused_front(moe.experts, moe.gate, x):
            return inkling2_moe_aiter.forward_fused_front(
                moe.experts, moe.gate, x, combine
            )
        weights, ids = moe.gate(x)
        return inkling2_moe_aiter.forward(moe.experts, x, weights, ids, combine)
    weights, ids, route, quantized = gate_and_route(moe.gate, moe.experts, x)
    if not combine and get_parallel().moe_tp_size == 1:
        return forward_experts(moe.experts, x, weights, ids, False, route, quantized)
    out = forward_experts(moe.experts, x, weights, ids, True, route, quantized)
    if get_parallel().moe_tp_size > 1:
        out = all_reduce(out, get_parallel().moe_tp_group)
    return out


def _weight_width(weight):
    # NVFP4 stores two K elements per byte; MXFP8/BF16 store one per element.
    return weight.shape[2] * (2 if weight.dtype == torch.uint8 else 1)


def _expert_configs(experts, rows):
    nvfp4 = experts.w13_weight.dtype == torch.uint8
    mfma_w13 = experts.in_mfma_order("w13")
    mfma_w2 = experts.in_mfma_order("w2")
    cfg_w13 = experts_hip.default_config(
        rows,
        experts.num_global_experts,
        nvfp4,
        mfma_w13,
        _weight_width(experts.w13_weight),
        experts.output_sizes["w13"],
    )
    cfg_w2 = experts_hip.default_config(
        rows,
        experts.num_global_experts,
        nvfp4,
        mfma_w2,
        _weight_width(experts.w2_weight),
        experts.output_sizes["w2"],
    )
    if cfg_w13.bm != cfg_w2.bm:
        # The route metadata and both GEMMs share one block height. Preserve the
        # old width-independent selection for configurations that do not agree.
        cfg_w13 = experts_hip.default_config(
            rows, experts.num_global_experts, nvfp4, mfma_w13
        )
        cfg_w2 = experts_hip.default_config(
            rows, experts.num_global_experts, nvfp4, mfma_w2
        )
    route_block_m = cfg_w13.bm
    if route_block_m != 1:
        # expert_gemm's config=None path also halves BK for ragged K widths.
        return route_block_m, None, None
    return route_block_m, cfg_w13, cfg_w2


def forward_experts(experts, x, weights, ids, combine, route=None, quantized=None):
    """ROCm NVFP4 / MXFP8 experts in source (token, top-k) order: on AITER's fused
    MoE where it applies (inkling2_moe_aiter), else with the Hopper path's numerics,
    fake-quantized activations against BF16-dequantized weights.
    quantized is x's (fake-quantized rows, amax) when already computed.
    combine=False returns the all-reduced sums for the conv epilogue, which rounds
    them to BF16 and, for FP32 sums, keeps its own math in FP32: rows in token order,
    as Hopper's _forward_source (identity src2dst, top_k 1) here, and on AITER as
    already combined rows (no src2dst, top_k 0)."""
    if experts.aiter_moe is not None:
        from sglang.srt.models.inkling_common import inkling2_moe_aiter

        return inkling2_moe_aiter.forward(experts, x, weights, ids, combine)
    tokens, top_k = ids.shape
    num_local = experts.w13_weight.shape[0]
    start = experts.ep_rank * num_local
    flat = ids.flatten()
    rows = flat.numel()
    gammas = weights.flatten()
    nvfp4 = experts.w13_weight.dtype == torch.uint8
    block_m, cfg_w13, cfg_w2 = _expert_configs(experts, rows)
    caps = (experts.gate_cap, experts.up_cap)
    act_dtype = experts_hip.activation_dtype(experts.w13_weight.dtype)
    if route is None and quantized is None and rows <= ROUTE_QUANT_MAX_IDS:
        # small batches: the routing metadata and x's fake quantization in one launch
        meta, quantized = route_metadata_quantize(
            flat,
            gammas,
            start,
            num_local,
            experts.num_global_experts,
            block_m,
            x.contiguous(),
            "nvfp4" if nvfp4 else "mxfp8",
            act_dtype,
        )
        _, dst2src, _, counts, offsets, _, schedule, _ = meta
        route = experts_hip.Route(dst2src, counts, offsets, block_m, schedule)
    if route is None:
        route = experts_hip.route(
            flat, start, num_local, experts.num_global_experts, gammas, block_m=block_m
        )
    if quantized is not None:
        xq, x_amax = quantized
    elif nvfp4:
        xq, x_amax = experts_sm90.fake_quantize(x.contiguous(), act_dtype)
    else:
        xq = experts_sm90.fake_quantize_mxfp8(x.contiguous())
    # the SwiGLU and combine kernels sum the GEMMs' split-K partials in split order
    acc = experts_hip.expert_gemm(
        xq,
        experts.w13_weight,
        experts.w13_scale,
        route,
        experts.output_sizes["w13"],
        top_k,
        torch.float32 if nvfp4 else torch.bfloat16,
        rows,
        num_experts=experts.num_global_experts,
        mfma_order=experts.in_mfma_order("w13"),
        config=cfg_w13,
    )
    if nvfp4:
        hidden, hidden_amax = marlin_sm90.swiglu_fake_quantize(
            acc,
            flat,
            gammas,
            (x_amax, experts.w13_amax, experts.w13_outer_scale_denominator),
            start,
            num_local,
            top_k,
            caps,
            act_dtype,
        )
        scales = (hidden_amax, experts.w2_amax, experts.w2_outer_scale_denominator)
    else:
        hidden = marlin_sm90.swiglu_fake_quantize_mxfp8(
            acc, flat, gammas, start, num_local, caps
        )
        scales = (None, None, None)
    down = experts_hip.expert_gemm(
        hidden,
        experts.w2_weight,
        experts.w2_scale,
        route,
        experts.output_sizes["w2"],
        1,
        torch.float32 if nvfp4 else torch.bfloat16,
        rows,
        num_experts=experts.num_global_experts,
        mfma_order=experts.in_mfma_order("w2"),
        config=cfg_w2,
    )
    sums = marlin_sm90.source_partial(
        down, flat, scales, start, num_local, top_k, round_bf16=not nvfp4
    )
    if experts.ep_size > 1:
        # Like Hopper: BF16 partial sums above BF16_COMBINE_MIN_TOKENS halve the
        # prefill traffic; the reduction itself accumulates in FP32.
        if tokens > BF16_COMBINE_MIN_TOKENS and not is_batch_invariant_mode_enabled():
            sums = sums.to(torch.bfloat16)
        sums = get_parallel().moe_ep_group.all_reduce(sums)
    if not combine:
        return RoutedOutput(sums, experts._identity[:tokens], 1)
    return sums.to(x.dtype)


def _route_partials(x, weight):
    """Whether the gate's k-group partials (route_topk_metadata's input) apply:
    uses_k_groups without its K >= 2560 floor, a dense-path speed choice; the
    partials kernel masks a ragged last 1024-wide group (Inkling-2-Mini's 2304)."""
    return (
        x.dtype == weight.dtype == torch.bfloat16
        and x.stride(-1) == weight.stride(-1) == 1
        and x.shape[-1] == weight.shape[1]
    )


def gate_and_route(gate, experts, x):
    """The gate's (weights, ids) and, for decode or MTP verify with up to
    ROUTE_FUSED_MAX_TOKENS tokens, the experts' route and fake-quantized x from the
    same launch (route_topk_metadata, bitwise the separate kernels); otherwise
    (weights, ids, None, None)."""
    if is_batch_invariant_mode_enabled() or not (
        1 <= x.shape[0] <= ROUTE_FUSED_MAX_TOKENS
        and gate.topk == 8
        and _route_partials(x, gate.weight)
    ):
        return *gate(x), None, None
    num_local = experts.w13_weight.shape[0]
    nvfp4 = experts.w13_weight.dtype == torch.uint8
    block_m, _, _ = _expert_configs(experts, 8 * x.shape[0])
    x = x.contiguous()
    partials = linear_k_group_partials(x, gate.weight)
    weights, ids, meta, quantized = route_topk_metadata(
        partials,
        gate.bias,
        gate.route_scale,
        gate._one,
        experts.ep_rank * num_local,
        num_local,
        block_m,
        x,
        "nvfp4" if nvfp4 else "mxfp8",
        experts_hip.activation_dtype(experts.w13_weight.dtype),
    )
    _, dst2src, _, counts, offsets, _, schedule, _ = meta
    return (
        weights,
        ids,
        experts_hip.Route(dst2src, counts, offsets, block_m, schedule),
        quantized,
    )
