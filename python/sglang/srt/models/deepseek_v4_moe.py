"""DeepSeek-V4.1 MoE TP alignment with BF16 TP8-shaped partials."""

import torch


def split_expert_weights(w13, w2, s13, s2):
    """Split raw packed FC1 output channels and the matching FC2 K channels."""
    intermediate = w13.shape[1] // 2
    shard_size = intermediate // 2
    if (
        w13.shape[1] % 2
        or intermediate % 2
        or shard_size % 128
        or w2.shape[-1] * 2 != intermediate
    ):
        raise ValueError(
            "MoE TP4 alignment requires matching FC1/FC2 dimensions "
            "and two equal intermediate shards aligned to 128."
        )
    parts = []
    for start in (0, shard_size):
        end = start + shard_size
        parts.append(
            (
                torch.cat(
                    (
                        w13[:, start:end],
                        w13[:, intermediate + start : intermediate + end],
                    ),
                    dim=1,
                ).contiguous(),
                w2[:, :, start // 2 : end // 2].contiguous(),
                torch.cat(
                    (
                        s13[:, start:end],
                        s13[:, intermediate + start : intermediate + end],
                    ),
                    dim=1,
                ).contiguous(),
                s2[:, :, start // 32 : end // 32].contiguous(),
            )
        )
    return parts


def project_shared_tp_aligned(method, layer, x):
    """Derive TP8 K shards from the full shared-expert intermediate dimension."""
    shard_size = layer.input_size // 8
    if (
        layer.input_size % 8
        or shard_size == 0
        or shard_size % 32
        or not isinstance(x, torch.Tensor)
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or x.shape[1] != layer.input_size_per_partition
        or x.shape[1] not in (shard_size, 2 * shard_size)
        or layer.weight.shape[1] != x.shape[1]
    ):
        raise ValueError(
            "MoE TP alignment requires one or two BF16 shared TP8 shards "
            "with K=input_size/8 aligned to 32."
        )
    if x.shape[0] == 0:
        return x.new_empty((x.shape[1] // shard_size, 0, layer.weight.shape[0]))
    cached = getattr(layer, "_block_fp8_bf16_weight", None)
    parts = []
    for start in range(0, x.shape[1], shard_size):
        end = start + shard_size
        scale = layer.weight_scale_inv[:, start // 32 : end // 32].contiguous()
        if hasattr(layer.weight_scale_inv, "power_of_two"):
            scale.power_of_two = layer.weight_scale_inv.power_of_two
        extra = (
            {"weight_bf16": cached[:, start:end].contiguous()}
            if cached is not None
            else {}
        )
        part = method.w8a8_block_fp8_linear(
            input=x[:, start:end].contiguous(),
            weight=layer.weight[:, start:end].contiguous(),
            weight_scale=scale,
            block_size=method.weight_block_size,
            input_scale=None,
            bias=None,
            **extra,
        )
        parts.append(part.to(torch.bfloat16))
    return torch.stack(parts)


def sum_moe_tp_aligned(parts, group):
    """Gather eight BF16 merged shards, then sum in one common rank order."""
    if (
        group.world_size not in (4, 8)
        or parts.ndim != 3
        or parts.shape[0] != 8 // group.world_size
        or parts.dtype != torch.bfloat16
    ):
        raise ValueError("MoE TP alignment requires 8/TP independent BF16 partials.")
    if parts.shape[1] == 0:
        return parts.new_empty(parts.shape[1:])
    gathered = parts.new_empty((8, *parts.shape[1:]))
    group.all_gather_into_tensor(gathered, parts.contiguous())
    # TP4 rank r holds TP8 ranks 2r/2r+1; no local pair sum or rounding.
    # Only this common summation uses FP32; every GEMM/merge and the result are BF16.
    total = gathered[0].float()
    for index in range(1, 8):
        total = total + gathered[index].float()
    return total.to(torch.bfloat16)
