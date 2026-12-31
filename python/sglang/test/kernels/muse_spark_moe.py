"""Shared synthetic weights, routing inputs, and graph helpers for Muse Spark MoE."""

import torch

NUM_EXPERTS, LOCAL_EXPERTS, LOCAL_OFFSET, TOP_K = 64, 16, 16, 8
HIDDEN, INTER = 4096, 4096


def rand_fp8_scale(*shape, generator=None) -> torch.Tensor:
    return (torch.rand(shape, device="cuda", generator=generator) * 0.5 + 0.5).to(
        torch.float8_e4m3fn
    )


def rand_fp4(*shape, generator=None) -> torch.Tensor:
    return torch.randint(
        0, 256, shape, dtype=torch.uint8, device="cuda", generator=generator
    )


def make_fp4_weight_tensors() -> dict[str, torch.Tensor]:
    e = LOCAL_EXPERTS
    return dict(
        gate_up_proj=rand_fp4(e, 2 * INTER, HIDDEN // 2),
        gate_up_proj_weight_scale=rand_fp8_scale(e, 2 * INTER, HIDDEN // 16),
        down_proj=rand_fp4(e, HIDDEN, INTER // 2),
        down_proj_weight_scale=rand_fp8_scale(e, HIDDEN, INTER // 16),
    )


def make_fp4_experts(*, use_prims_ts: bool, weights: dict[str, torch.Tensor]):
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
    from sglang.srt.runtime_context import get_flags

    backend = (
        MoeRunnerBackend.FLASHINFER_PRIMS_TS
        if use_prims_ts
        else MoeRunnerBackend.FLASHINFER_TRTLLM
    )
    quant_config = ModelOptFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        group_size=16,
        use_per_token_activation=False,
    )
    with (
        get_flags().moe.override(
            runner_backend=backend,
            runner_backend_explicit=True,
        ),
        torch.device("cuda"),
    ):
        layer = MuseSpark1xFp4Experts(
            num_experts=NUM_EXPERTS,
            num_local_experts=LOCAL_EXPERTS,
            local_expert_offset=LOCAL_OFFSET,
            hidden_size=HIDDEN,
            intermediate_size=INTER,
            top_k=TOP_K,
            quant_config=quant_config,
            params_dtype=torch.bfloat16,
        )
    for name, value in weights.items():
        layer.get_parameter(name).data.copy_(value)
    return layer


def make_routing(num_tokens: int, seed: int, *, packed: bool):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.stack(
        [
            torch.randperm(NUM_EXPERTS, device="cuda", generator=gen)[:TOP_K]
            for _ in range(num_tokens)
        ]
    ).to(torch.int32)
    scores = torch.rand(num_tokens, TOP_K, device="cuda", generator=gen)
    if packed:  # Muse's (expert_id << 16 | bf16 weight) routing.
        bits = scores.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
        routing = ((ids << 16) | bits).contiguous()
    else:
        routing = (ids, scores)
    return routing, gen


def make_fp4_inputs(num_tokens: int, seed: int, *, packed: bool = False):
    routing, gen = make_routing(num_tokens, seed, packed=packed)
    hs = rand_fp4(num_tokens, HIDDEN // 2, generator=gen)
    hs_sf = rand_fp8_scale(num_tokens, HIDDEN // 16, generator=gen)
    if packed:
        return routing, hs, hs_sf
    ids, scores = routing
    return ids, scores, hs, hs_sf


def unpermute_outputs(out: torch.Tensor, permuted: torch.Tensor) -> torch.Tensor:
    """Return per-(token, slot) expert outputs; slots routed elsewhere are zero."""
    idx = permuted.reshape(-1).long()
    return torch.where(idx[:, None] >= 0, out[idx.clamp(min=0)].float(), 0.0)


def run_fp4_routed_moe(op, weights, routing, hs, hs_sf, **extra) -> torch.Tensor:
    """Muse's TRT-LLM/prims_ts FP4 routed MoE call; per-(token, slot) expert outputs."""
    scalar = torch.full((LOCAL_EXPERTS,), 1 / 256, device="cuda")
    out, _, permuted = op(
        topk_ids=routing,
        routing_bias=None,
        hidden_states=hs,
        hidden_states_scale=hs_sf,
        gemm1_weights=weights["gate_up_proj"],
        gemm1_weights_scale=weights["gate_up_proj_weight_scale"],
        gemm1_bias=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm2_weights=weights["down_proj"],
        gemm2_weights_scale=weights["down_proj_weight_scale"],
        gemm2_bias=None,
        output1_scale_scalar=scalar,
        output1_scale_gate_scalar=scalar,
        output2_scale_scalar=scalar,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        n_group=0,
        topk_group=0,
        intermediate_size=INTER,
        local_expert_offset=LOCAL_OFFSET,
        local_num_experts=LOCAL_EXPERTS,
        routed_scaling_factor=1.0,
        routing_method_type=1,
        do_finalize=False,
        activation_type=3,
        **extra,
    )[:3]
    return unpermute_outputs(out, permuted)


def capture_cuda_graph(fn):
    """Warm up ``fn`` on a side stream, then capture and return ``(graph, output)``."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fn()
    return graph, captured
