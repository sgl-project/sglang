"""
Torch-native implementation for FusedMoE. This is used for torch.compile.
It is based on https://github.com/pytorch-labs/gpt-fast/blob/32971d3129541c5bfb4f715abc33d1c5f408d204/mixtral-moe/model.py#L204
"""

import torch
from torch.nn import functional as F

from sglang.srt.layers.activation import GeluAndMul, ReLU2, SiluAndMul, SituAndMul
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
    swiglu_gpt_oss_sigmoid_alpha,
)
from sglang.srt.layers.moe.token_dispatcher import (
    StandardCombineInput,
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput


def fused_moe_forward_native(
    layer: torch.nn.Module,
    dispatch_output: StandardDispatchOutput,
) -> StandardCombineInput:

    x = dispatch_output.hidden_states
    topk_output = dispatch_output.topk_output
    moe_runner_config = layer.moe_runner_config

    if moe_runner_config.apply_router_weight_on_input:
        raise NotImplementedError()

    topk_weights, topk_ids, _ = topk_output

    # The dispatcher marks nonlocal experts and padded routes with -1.
    # Gather a valid slot, then discard its contribution before the top-k sum.
    local_expert_mask = topk_ids >= 0
    safe_topk_ids = topk_ids.clamp_min(0)
    topk_weights = topk_weights.masked_fill(~local_expert_mask, 0)
    w13_weights = layer.w13_weight[safe_topk_ids]
    w2_weights = layer.w2_weight[safe_topk_ids]
    if moe_runner_config.activation == "relu2":
        x1 = torch.einsum("ti,taoi -> tao", x, w13_weights)
        expert_acts = F.relu(x1).square()
    else:
        w1_weights, w3_weights = torch.chunk(w13_weights, 2, dim=2)
        x1 = torch.einsum("ti,taoi -> tao", x, w1_weights)
        if moe_runner_config.activation == "silu":
            x1 = F.silu(x1)
        elif moe_runner_config.activation == "gelu":
            x1 = F.gelu(x1)
        elif moe_runner_config.activation == "gelu_tanh":
            x1 = F.gelu(x1, approximate="tanh")
        elif moe_runner_config.activation == "situ":
            beta = (
                moe_runner_config.gemm1_alpha
                if moe_runner_config.gemm1_alpha is not None
                else 4.0
            )
            x1 = beta * torch.tanh(x1.float() / beta) * torch.sigmoid(x1.float())
            x1 = x1.to(x.dtype)
        else:
            raise ValueError(f"Unsupported activation: {moe_runner_config.activation=}")
        x3 = torch.einsum("ti, taoi -> tao", x, w3_weights)
        expert_acts = x1 * x3
    expert_outs = torch.einsum("tao, taio -> tai", expert_acts, w2_weights)
    expert_outs = expert_outs.masked_fill(~local_expert_mask.unsqueeze(-1), 0)
    expert_outs = torch.einsum(
        "tai,ta -> ti", expert_outs, topk_weights.to(expert_outs.dtype)
    )
    return StandardCombineInput(hidden_states=expert_outs)


def moe_forward_native(
    layer: torch.nn.Module,
    x: torch.Tensor,
    topk_output: StandardTopKOutput,
    moe_runner_config: MoeRunnerConfig,
) -> torch.Tensor:

    if moe_runner_config.apply_router_weight_on_input:
        raise NotImplementedError()

    topk_weights, topk_ids, _ = topk_output

    # Ref code from https://huggingface.co/deepseek-ai/DeepSeek-V2/blob/e0828e3cc0a03408724b80c3cc92c8e072db8d01/modeling_deepseek.py#L589
    len_experts = layer.num_experts

    # The dispatcher uses -1 for nonlocal experts and padded routes.
    # Sort and execute only local routes, keeping their original flat indices.
    flat_topk_ids = topk_ids.reshape(-1)
    local_route_idxs = torch.where(flat_topk_ids >= 0)[0]
    idxs = local_route_idxs[flat_topk_ids[local_route_idxs].argsort()]
    tokens_per_expert = torch.bincount(
        flat_topk_ids[idxs].to(torch.int64), minlength=len_experts
    )

    sorted_tokens = x[idxs // topk_ids.shape[1]]
    tokens_per_expert = tokens_per_expert.cpu().numpy()

    if moe_runner_config.activation == "silu":
        act = SiluAndMul()
    elif moe_runner_config.activation in ("gelu", "gelu_tanh"):
        act = GeluAndMul()
    elif moe_runner_config.activation == "situ":
        situ_beta = (
            moe_runner_config.gemm1_alpha
            if moe_runner_config.gemm1_alpha is not None
            else 4.0
        )
        situ_linear_beta = moe_runner_config.gemm1_clamp_limit
        act = SituAndMul(beta=situ_beta, linear_beta=situ_linear_beta)
    elif moe_runner_config.activation == "relu2":
        act = ReLU2()
    else:
        raise ValueError(f"Unsupported activation: {moe_runner_config.activation=}")

    # Get bias terms if available
    w13_bias = getattr(layer, "w13_weight_bias", None)
    w2_bias = getattr(layer, "w2_weight_bias", None)
    outputs = []
    start_idx = 0
    for i, num_tokens in enumerate(tokens_per_expert):
        end_idx = start_idx + num_tokens
        if num_tokens == 0:
            continue
        tokens_for_this_expert = sorted_tokens[start_idx:end_idx]

        layer_w13_weight = layer.w13_weight[i]
        layer_w2_weight = layer.w2_weight[i]

        # Store original dtype
        original_dtype = tokens_for_this_expert.dtype

        # Get bias terms if available for this expert
        layer_w13_bias = w13_bias[i] if w13_bias is not None else None
        layer_w2_bias = w2_bias[i] if w2_bias is not None else None

        # Apply w13 linear
        gate_up = F.linear(tokens_for_this_expert, layer_w13_weight)

        # Add bias if present (for models like GPT-OSS)
        if layer_w13_bias is not None:
            gate_up_fp32 = gate_up.float() + layer_w13_bias
            gate_up = gate_up_fp32.to(original_dtype)

        # Apply activation
        if (
            moe_runner_config.activation == "silu"
            and moe_runner_config.gemm1_alpha is not None
        ):
            assert moe_runner_config.gemm1_clamp_limit is not None
            gate_up = swiglu_gpt_oss_sigmoid_alpha(
                gate_up,
                moe_runner_config.gemm1_alpha,
                moe_runner_config.gemm1_clamp_limit,
            )
        else:
            gate_up = act(gate_up)

        # Apply w2 linear
        expert_out = F.linear(gate_up, layer_w2_weight)

        # Add bias if present (for models like GPT-OSS)
        if layer_w2_bias is not None:
            expert_out = expert_out.float() + layer_w2_bias
            expert_out = expert_out.to(original_dtype)

        outputs.append(expert_out)
        start_idx = end_idx

    new_x = x.new_zeros((topk_ids.numel(), x.shape[-1]))
    if outputs:
        new_x[idxs] = torch.cat(outputs, dim=0)
    # A dropped route must remain zero even if its routing weight is NaN/Inf.
    topk_weights = topk_weights.masked_fill(topk_ids < 0, 0)
    final_out = (
        new_x.view(*topk_ids.shape, x.shape[-1])
        .type(topk_weights.dtype)
        .mul_(topk_weights.unsqueeze(dim=-1))
        .sum(dim=1)
        .type(new_x.dtype)
    )
    return final_out
