"""BF16 GLM-5.3-Flash primitives shared by Ascend serving and training."""

import torch
import torch.distributed as dist


def use_glm5_next_bi() -> bool:
    # Expert placement is validated while loading weights, before the operator
    # overrides are installed. Read the published inference settings here.
    from sglang.srt.runtime_context import get_exec, get_spec, process_model_config

    if not get_exec().deterministic.enable_deterministic_inference:
        return False
    model = process_model_config()
    return (
        getattr(model.hf_config, "model_type", None) == "glm5_next"
        and model.dtype == torch.bfloat16
        and model.quantization is None
        and get_spec().speculative_algorithm is None
    )


def project_rows(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Make the projector independent of the surrounding packed batch."""
    from sglang.srt.hardware_backend.npu.batch_invariant_ops.npu_batch_invariant_ops import (
        npu_mm_batch_invariant,
    )

    rows = value.reshape(-1, value.shape[-1]).contiguous()
    return npu_mm_batch_invariant(rows, weight.contiguous().T).view(
        *value.shape[:-1], weight.shape[0]
    )


def project_head_weights(value, weight, heads):
    # PoolKeyIndexer handles the head dimension scale inside the operator.
    weights = project_rows(value.float(), weight.float())
    return (weights * heads**-0.5).bfloat16().contiguous()


def clipped_swiglu(x: torch.Tensor, limit: float) -> torch.Tensor:
    gate, up = x.chunk(2, dim=-1)
    clipped = torch.cat((gate.clamp(max=limit), up.clamp(-limit, limit)), dim=-1)
    return torch.ops.npu.npu_swiglu(clipped)


def supports_local_experts(config, parallel) -> bool:
    """The standard dispatcher maps remote routes to -1 and local IDs to [0, n)."""
    return (
        config.num_experts == 288
        and config.top_k == 8
        and config.params_dtype == torch.bfloat16
        and parallel.tp_size == parallel.attn_dp_size == parallel.moe_ep_size
        and parallel.moe_ep_size in (2, 16)
        and parallel.moe_tp_size == parallel.dwdp_size == 1
        and config.num_local_experts * parallel.moe_ep_size == config.num_experts
        and config.num_fused_shared_experts == 0
        and not config.apply_router_weight_on_input
        and not config.no_combine
    )


def reduce_rank_order(partials, sizes, group, output=None):
    """Exchange token ranges, then sum source ranks in one fixed FP32 order."""
    world = group.size()
    if len(sizes) != world or sum(sizes) != partials.shape[0]:
        raise ValueError("MoE token splits do not match the expert group")
    rows = sizes[group.rank()]
    received = partials.new_empty((world * rows, *partials.shape[1:]))
    dist.all_to_all_single(
        received,
        partials.contiguous(),
        output_split_sizes=[rows] * world,
        input_split_sizes=list(sizes),
        group=group,
    )
    by_rank = received.view(world, rows, *partials.shape[1:])
    total = by_rank[0].float()
    for source in by_rank[1:]:
        total.add_(source.float())
    if output is None:
        return total.to(partials.dtype)
    return output.copy_(total)


def ordered_dp_step(default, *, variable: bool):
    """Order the BF16 partial sums at the mHC boundary for local EP."""
    from sglang.srt.layers.dp_attention import get_dp_global_num_tokens
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if not (
        parallel.tp_size == parallel.attn_dp_size == parallel.moe_ep_size
        and parallel.moe_ep_size in (2, 16)
        and use_glm5_next_bi()
    ):
        return default

    def reduce(local, partials, forward_batch):
        sizes = (
            get_dp_global_num_tokens()
            if variable
            else [local.shape[0]] * parallel.tp_size
        )
        reduce_rank_order(partials, sizes, parallel.tp_group.device_group, output=local)

    return reduce
