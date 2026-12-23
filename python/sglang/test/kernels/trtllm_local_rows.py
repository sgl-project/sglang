import torch

from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8


def make_fp8_moe_inputs(rows, hidden=6144, intermediate=2048, offset=0, seed=0):
    from flashinfer.fused_moe.core import RoutingMethodType

    gen = torch.Generator(device="cuda").manual_seed(seed)
    weights = []
    for shape in ((32, 2 * intermediate, hidden), (32, hidden, intermediate)):
        weight = (torch.randn(shape, device="cuda", generator=gen) * 0.3).to(
            torch.float8_e4m3fn
        )
        scales = (
            torch.rand(
                (shape[0], shape[1] // 128, shape[2] // 128),
                device="cuda",
                generator=gen,
            )
            * 0.02
            + 0.01
        )
        weights.extend((weight, scales))
    x = (torch.randn(rows, hidden, device="cuda", generator=gen) * 0.1).bfloat16()
    q, scales = per_token_group_quant_fp8(x, 128, column_major_scales=True)
    scores = torch.randn(rows, 256, device="cuda", generator=gen)
    vals, ids = scores.topk(8, dim=-1)
    return dict(
        hidden_states=q,
        hidden_states_scale=scales.t(),
        gemm1_weights=weights[0],
        gemm1_weights_scale=weights[1],
        gemm2_weights=weights[2],
        gemm2_weights_scale=weights[3],
        topk_ids=(ids.int(), vals.softmax(-1)),
        routing_bias=None,
        output=torch.empty_like(x),
        num_experts=256,
        top_k=8,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate,
        local_expert_offset=offset,
        local_num_experts=32,
        routed_scaling_factor=1.0,
        routing_method_type=RoutingMethodType.TopK,
        use_shuffled_weight=False,
        tune_max_num_tokens=1 << (rows - 1).bit_length(),
    )
