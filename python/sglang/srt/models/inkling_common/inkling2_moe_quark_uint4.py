"""Forward of the UINT4-AWQ (W4A16) Quark experts on the native split-K expert GEMM
(``expert_gemm`` with zero points) on the checkpoint's AutoAWQ tensors, with the
rounding points of the BF16 expert path: the split-K partials of GEMM1 are summed in
split order and rounded to BF16, the capped SwiGLU times the route weight is formed in
FP32 and rounded once, GEMM2's partials are rounded to BF16 the same way and each token
sums its rows in FP32 in top-k order."""

import torch

from sglang.kernels.ops.activation import situ_and_mul
from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90
from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip


def forward_experts(experts, x, weights, ids, combine):
    top_k = ids.shape[1]
    num_local = experts.num_local_experts
    num_global = experts.num_global_experts
    start = experts.ep_rank * num_local
    flat, gammas = ids.flatten(), weights.flatten()
    rows = flat.numel()
    # both GEMMs take the same block height: the config table keys on rows
    block_m = experts_hip.uint4_config(rows, num_global).bm
    route = experts_hip.route(
        flat, start, num_local, num_global, gammas, block_m=block_m
    )
    acc = experts_hip.expert_gemm(
        x.contiguous(),
        experts.w13_weight,
        experts.w13_scale,
        route,
        experts.output_sizes["w13"],
        top_k,
        torch.bfloat16,
        rows,
        num_experts=num_global,
        zero_point=experts.w13_weight_zero_point,
    )
    # rows of other ranks' experts come out zero; gate and up alternate on the columns
    gate_up = marlin_sm90.source_partial(
        acc, flat, (None, None, None), start, num_local, 1, round_bf16=True
    )
    gate_up = torch.cat((gate_up[:, 0::2], gate_up[:, 1::2]), 1).to(x.dtype)
    act = situ_and_mul(
        gate_up,
        gate_up.new_empty(rows, experts.intermediate_size, dtype=torch.float32),
        experts.gate_cap,
        experts.up_cap,
    )
    hidden = (act * gammas.reshape(-1, 1)).to(x.dtype)
    down = experts_hip.expert_gemm(
        hidden,
        experts.w2_weight,
        experts.w2_scale,
        route,
        experts.output_sizes["w2"],
        1,
        torch.bfloat16,
        rows,
        num_experts=num_global,
        zero_point=experts.w2_weight_zero_point,
    )
    sums = marlin_sm90.source_partial(
        down, flat, (None, None, None), start, num_local, top_k, round_bf16=True
    )
    return experts.finish_forward(sums, combine, x.dtype)
