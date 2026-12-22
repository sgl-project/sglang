"""moe.w4a16_experts_gemm_gfx942 against the triton_kernels products it takes the
batches of more than 64 rows from on gfx942, both through
``QuarkW4A4MXFp4MoE.apply_weights``. The arms differ in the gate/up product with its
SwiGLU and in the down product: the routing bookkeeping and the top-k reduction are
triton_kernels' in both. The row counts are those from 256 to 32768 that the scheme
hands to the kernels.

Timed eagerly, as a prefill runs, the cache flushed before every step. A call reads
the weights of every expert, 0.9 GB a layer (128 experts): 3.5 times MI300X's 256 MB
Infinity Cache. A reported time is one step: LAYERS layers that each own their
weights, DRAWS batches a layer.

Routing: a row draws its 4 distinct experts in proportion to ``2 ** (-r / HALF)``, r
the expert's rank in popularity, the HOT most popular HOT_TIMES times over. The three
numbers are fitted to the expert frequencies of two layers of MiniMax-M3.1-Flash's
decode steps recorded under AgentX traffic, by what a routing costs the grouped
products: the groups of up to 128 rows of one expert its pairs make, and the pairs
of its busiest expert. Measured from 256 to 32768 rows, either arm's time with the
formula is within 4% of its time with one of the two layers' frequencies, or between
the two; the layers are up to 12% apart themselves between 1024 and 4096 rows.
"""

import functools
import math

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
    _W4A16_EXPERTS_GEMM_GFX942_ROWS,
    QuarkW4A4MXFp4MoE,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="base-a-jit-kernel-benchmark", runner_config="amd")

LAYERS = 2
# Batches a layer. Below 8192 rows the kernels' time moves by up to 14% from one
# draw of a routing to the next, with which groups share a workgroup.
DRAWS = 4
# MiniMax-M3.1 at TP4, the one shape the kernel covers.
EXPERTS, HIDDEN, INTERMEDIATE, TOP_K = 128, 6144, 768, 4
# Fitted to recorded expert frequencies; see the module docstring.
HALF, HOT, HOT_TIMES = 24, 4, 2.0
ROWS = [
    rows
    for rows in (256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
    if rows >= _W4A16_EXPERTS_GEMM_GFX942_ROWS[0]
]


# LAYERS schemes over random weights of the covered shape: (scheme, layer module).
@functools.cache
def _layers():
    config = MoeRunnerConfig(
        activation="silu", gemm1_alpha=1.702, gemm1_clamp_limit=7.0, top_k=TOP_K
    )
    built = []
    for seed in range(LAYERS):
        g = torch.Generator(device="cuda").manual_seed(seed)

        def u8(shape, low=0, high=256):
            return torch.randint(
                low, high, shape, dtype=torch.uint8, device="cuda", generator=g
            )

        # Scales near the E8M0 bias keep the outputs finite.
        weights = {
            "w13_weight": u8((EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2)),
            "w2_weight": u8((EXPERTS, HIDDEN, INTERMEDIATE // 2)),
            "w13_weight_scale": u8(
                (EXPERTS, 2 * INTERMEDIATE, HIDDEN // 32), low=116, high=122
            ),
            "w2_weight_scale": u8(
                (EXPERTS, HIDDEN, INTERMEDIATE // 32), low=116, high=122
            ),
        }
        scheme = QuarkW4A4MXFp4MoE(
            weight_config={"qscheme": "per_group"},
            input_config={"qscheme": "per_group", "is_dynamic": True},
        )
        layer = torch.nn.Module()
        for name, tensor in weights.items():
            layer.register_parameter(
                name, torch.nn.Parameter(tensor, requires_grad=False)
            )
        scheme.create_moe_runner(layer, config)
        scheme.process_weights_after_loading(layer)
        built.append((scheme, layer))
    return built


# A step's input for one layer.
def _batch(rows: int, seed: int) -> StandardDispatchOutput:
    g = torch.Generator().manual_seed(seed)
    # Ranks scattered over the indices, as recorded popularity is. In index order they
    # would pair a hot expert's group with a cold one's on every workgroup.
    rank = torch.randperm(EXPERTS, generator=g).to(torch.float64)
    # Gumbel top-k: 4 distinct experts, drawn in proportion to their popularity.
    popularity = -rank * (math.log(2.0) / HALF) + (rank < HOT) * math.log(HOT_TIMES)
    noise = torch.rand(rows, EXPERTS, generator=g, dtype=torch.float64)
    noise = -torch.log(-torch.log(noise.clamp_min(1e-300)))
    ids = (popularity + noise).topk(TOP_K, dim=-1).indices
    weights = torch.rand(rows, TOP_K, generator=g) + 0.05
    on_device = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, HIDDEN, generator=on_device, device="cuda")
    return StandardDispatchOutput(
        hidden_states=x.to(torch.bfloat16),
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(
            topk_weights=weights.cuda(),
            topk_ids=ids.to(torch.int32).cuda(),
            router_logits=None,
        ),
    )


# A step's inputs: DRAWS draws of one batch a layer. Both arms time the same ones.
@functools.lru_cache(maxsize=1)
def _batches(rows: int):
    return [
        [_batch(rows, seed=1000 * rows + LAYERS * draw + i) for i in range(LAYERS)]
        for draw in range(DRAWS)
    ]


@marker.parametrize("rows", ROWS, [ROWS[0], ROWS[-1]])
@marker.benchmark("provider", ["triton", "flydsl"], gate=["flydsl"])
def benchmark(rows: int, provider: str):
    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx942":
        marker.skip("requires gfx942")
    try:
        import triton_kernels  # noqa: F401
    except ImportError:
        marker.skip("requires triton_kernels")
    layers = _layers()
    kernels = [scheme._w4a16_experts_gemm for scheme, _ in layers]
    assert all(kernel is not None for kernel in kernels)
    batches = _batches(rows)

    def step():
        for draw in batches:
            for (scheme, layer), batch in zip(layers, draw):
                scheme.apply_weights(layer, batch)

    try:
        for (scheme, _), kernel in zip(layers, kernels):
            scheme._w4a16_experts_gemm = kernel if provider == "flydsl" else None
        return marker.do_bench(step, use_cuda_graph=False, disable_log_bandwidth=True)
    finally:
        for (scheme, _), kernel in zip(layers, kernels):
            scheme._w4a16_experts_gemm = kernel


if __name__ == "__main__":
    benchmark.run()
