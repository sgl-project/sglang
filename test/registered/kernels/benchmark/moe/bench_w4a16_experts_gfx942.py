"""moe.w4a16_experts_gfx942 against the triton_kernels path it takes batches of up to
64 rows from on gfx942, both through ``QuarkW4A4MXFp4MoE.apply_weights``: the stock
arm with its routing bookkeeping, the kernel arm with its slot table.

Cold weights. A timed step runs LAYERS layers that each own their weights (128
experts, 0.9 GB a layer at TP4), and reads the 7 MB of every expert it hits; both are
half that at TP8 and twice that at TP2. Where a step hits few experts, consecutive
steps route to disjoint pools of them, so that other weights of several times MI300X's
256 MB Infinity Cache go by between two reads of the same bytes. A reported time is one
step: LAYERS layers.

Routing: a row draws its 4 experts from a pool sized so that a step hits about as
many experts as the decode steps of MiniMax-M3.1-Flash recorded under AgentX traffic
(20 a layer at 8 rows; larger batches as several such steps stacked). 1, 2 and 4
rows are the shapes of a short prefill.
"""

import functools
import itertools

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
    QuarkW4A4MXFp4MoE,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=180, stage="base-a-jit-kernel-benchmark", runner_config="amd")

LAYERS = 10
# MiniMax-M3.1 at TP8, TP4 and TP2 and Mistral-Large-4 at TP8 and TP4: the shapes the
# kernel covers.
EXPERTS, HIDDEN, INTERMEDIATES, TOP_K = 128, 6144, (384, 768, 1536), 4
# rows of a step -> the pool its rows draw experts from, sized for the experts hit;
# 8, 16 and 32 rows hit 19, 35 and 56, as 1, 2 and 4 recorded steps hit 20, 35, 55.
POOLS = {1: 4, 2: 16, 4: 24, 8: 26, 16: 46, 32: 64, 64: 128}
# (alpha, clamp limit): the clamped SwiGLU-OAI of MiniMax-M3.1, the plain SwiGLU of
# Mistral-Large-4. Each has its own gate/up kernel.
ACTIVATIONS = {"oai": (1.702, 7.0), "plain": (None, None)}


# LAYERS schemes over random weights of a covered shape: (scheme, layer module). A layer
# on AITER's weight layout keeps nothing for triton_kernels, so each arm builds its own.
# The weights are the same for both activations.
@functools.lru_cache(maxsize=2)
def _layers(intermediate: int, activation: str, provider: str):
    alpha, limit = ACTIVATIONS[activation]
    config = MoeRunnerConfig(
        activation="silu", gemm1_alpha=alpha, gemm1_clamp_limit=limit, top_k=TOP_K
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
            "w13_weight": u8((EXPERTS, 2 * intermediate, HIDDEN // 2)),
            "w2_weight": u8((EXPERTS, HIDDEN, intermediate // 2)),
            "w13_weight_scale": u8(
                (EXPERTS, 2 * intermediate, HIDDEN // 32), low=116, high=122
            ),
            "w2_weight_scale": u8(
                (EXPERTS, HIDDEN, intermediate // 32), low=116, high=122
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
        if provider == "triton":
            scheme._prepare_w4a16_experts_gfx942 = lambda *args, **kwargs: None
        scheme.process_weights_after_loading(layer)
        assert (scheme._w4a16_experts is None) == (provider == "triton")
        built.append((scheme, layer))
    return built


# A step's input for one layer; steps of different turn draw from disjoint pools.
def _batch(rows: int, seed: int, turn: int) -> StandardDispatchOutput:
    g = torch.Generator().manual_seed(seed)
    first = turn * POOLS[rows]
    pool = torch.randperm(EXPERTS, generator=g)[first : first + POOLS[rows]]
    ids = torch.stack(
        [pool[torch.randperm(len(pool), generator=g)[:TOP_K]] for _ in range(rows)]
    )
    weights = torch.rand(rows, TOP_K, generator=g) + 0.05
    x = torch.randn(rows, HIDDEN, generator=g).to(torch.bfloat16)
    return StandardDispatchOutput(
        hidden_states=x.cuda(),
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(
            topk_weights=weights.cuda(),
            topk_ids=ids.to(torch.int32).cuda(),
            router_logits=None,
        ),
    )


# The width and the activation are the outer axes: _layers keeps the weights of one pair.
@marker.parametrize("intermediate", list(INTERMEDIATES))
@marker.parametrize("activation", list(ACTIVATIONS))
@marker.parametrize("rows", list(POOLS), [1, 8, 32])
@marker.benchmark("provider", ["triton", "flydsl"], gate=["flydsl"])
def benchmark(rows: int, activation: str, intermediate: int, provider: str):
    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx942":
        marker.skip("requires gfx942")
    try:
        import triton_kernels  # noqa: F401
    except ImportError:
        marker.skip("requires triton_kernels")
    layers = _layers(intermediate, activation, provider)
    turns = EXPERTS // POOLS[rows]
    batches = [
        [_batch(rows, seed=1000 * rows + i, turn=turn) for i in range(LAYERS)]
        for turn in range(turns)
    ]
    calls = itertools.count()

    def step():
        for (scheme, layer), batch in zip(layers, batches[next(calls) % turns]):
            scheme.apply_weights(layer, batch)

    return marker.do_bench(step, disable_log_bandwidth=True)


if __name__ == "__main__":
    benchmark.run()
