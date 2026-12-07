"""Forward of the MXFP4 (W4A4) Quark experts on aiter's fused_moe: SiTU v2 with the
Inkling softcaps, MXFP4 activations (per 1x32, E8M0) for both GEMMs, and the route
weights applied after w2, as in Quark's order."""

import torch


def prepare_weights(experts) -> None:
    """Checkpoint layout -> aiter's A4W4 layout, in place: gate/up de-interleaved
    (the export has even rows = gate, odd = up), E8M0 scales and weights shuffled."""
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility.fp4_utils import e8m0_shuffle

    rows = torch.arange(experts.w13_weight.shape[1], device=experts.w13_weight.device)
    rows = torch.cat((rows[0::2], rows[1::2]))
    w13_weight = experts.w13_weight.data[:, rows]
    w13_scale = experts.w13_scale.data[:, rows]
    for name, weight, scale in (
        ("w13", w13_weight, w13_scale),
        ("w2", experts.w2_weight.data, experts.w2_scale.data),
    ):
        experts_count, n, k = scale.shape
        scale = e8m0_shuffle(scale.reshape(experts_count * n, k).contiguous())
        getattr(experts, f"{name}_scale").data = scale.view(experts_count, n, -1)
        getattr(experts, f"{name}_weight").data = shuffle_weight(
            weight.contiguous(), (16, 16)
        )
    if experts.ep_size > 1:
        # aiter takes a global-sized mask of the experts this rank owns
        start = experts.ep_rank * experts.num_local_experts
        experts.expert_mask = torch.zeros(
            experts.num_global_experts, dtype=torch.int32, device=rows.device
        )
        experts.expert_mask[start : start + experts.num_local_experts] = 1


def forward_experts(experts, x, weights, ids, combine):
    """``ids`` and FP32 ``weights`` [tokens, top_k] come from the router."""
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import fused_moe

    # the shuffle flag selects aiter's preshuffled kernel family; .view drops attributes
    w13 = experts.w13_weight.view(dtypes.fp4x2)
    w2 = experts.w2_weight.view(dtypes.fp4x2)
    w13.is_shuffled = w2.is_shuffled = True
    out = fused_moe(
        x,
        w13,
        w2,
        weights,
        ids,
        expert_mask=getattr(experts, "expert_mask", None),
        activation=ActivationType.Situv2,
        quant_type=QuantType.per_1x32,
        w1_scale=experts.w13_scale,
        w2_scale=experts.w2_scale,
        dtype=x.dtype,
        beta=experts.gate_cap,
        linear_beta=experts.up_cap,
        quant_dtype_a=dtypes.fp4x2,
    )
    return experts.finish_forward(out.float(), combine, x.dtype)
