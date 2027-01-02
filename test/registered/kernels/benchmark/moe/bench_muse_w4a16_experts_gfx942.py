"""moe.muse_w4a16_experts_gfx942 against muse_moe_triton, the path it takes batches of
up to 192 rows from on gfx942: Muse Spark's MXFP4 experts of one rank at EP4, both arms
through the per-expert norm and the weighted sum.

Cold weights: a timed step runs LAYERS layers that each own their weights (1.7 GB a
layer), and a hit expert is 25 MB, so even one row reads about 600 MB of weights a step,
more than MI300X's 256 MB Infinity Cache. A reported time is one step: LAYERS layers.

Routing: a row draws 8 of the model's 256 experts uniformly; this rank holds 64.
"""

import functools
from types import SimpleNamespace

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=90, stage="base-a-jit-kernel-benchmark", runner_config="amd")

LAYERS = 12
NUM_EXPERTS, EXPERTS, HIDDEN, INTER, TOP_K = 256, 64, 4096, 4096, 8
START = EXPERTS  # rank 1
EPS = 1e-6


# LAYERS layers' local experts, as MuseSpark1xMxfp4Experts holds them.
@functools.cache
def _layers():
    from sglang.srt.rocm_muse_spark import mxfp4_moe

    g = torch.Generator(device="cuda").manual_seed(0)

    def u8(*shape, low=0, high=256):
        return torch.randint(
            low, high, shape, dtype=torch.uint8, device="cuda", generator=g
        )

    built = []
    for _ in range(LAYERS):
        # Scales near the E8M0 bias keep the outputs finite.
        layer = SimpleNamespace(
            num_local_experts=EXPERTS,
            w13_weight=u8(EXPERTS, 2 * INTER, HIDDEN // 2),
            w13_weight_scale=u8(EXPERTS, 2 * INTER, HIDDEN // 32, low=116, high=122),
            w2_weight=u8(EXPERTS, HIDDEN, INTER // 2),
            w2_weight_scale=u8(EXPERTS, HIDDEN, INTER // 32, low=116, high=122),
        )
        reason = mxfp4_moe.prepare_gfx942_w4a16(layer)
        assert reason is None, reason
        built.append(layer)
    return built


def _batch(rows: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    top, ids = torch.topk(torch.randn(rows, NUM_EXPERTS, generator=g), TOP_K)
    x = torch.randn(rows, HIDDEN, generator=g).to(torch.bfloat16)
    return x.cuda(), torch.softmax(top, dim=-1).cuda(), ids.to(torch.int32).cuda()


@marker.parametrize("rows", [1, 2, 4, 8, 16, 32, 64, 128, 192], [1, 8, 64])
@marker.benchmark("provider", ["triton", "flydsl"], gate=["flydsl"])
def benchmark(rows: int, provider: str):
    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx942":
        marker.skip("requires gfx942")
    from sglang.srt.rocm_muse_spark import mxfp4_moe
    from sglang.srt.rocm_muse_spark.muse_moe_triton import muse_moe_triton

    layers = _layers()
    batches = [_batch(rows, seed=1000 * rows + i) for i in range(LAYERS)]
    norm = torch.zeros(HIDDEN, dtype=torch.bfloat16, device="cuda")

    def triton():
        for e, (x, scores, ids) in zip(layers, batches):
            muse_moe_triton(
                x, scores, ids, e.w13_weight, e.w2_weight, START, norm, eps=EPS,
                post_norm_gain=1.0, w13_scale=e.w13_weight_scale,
                w2_scale=e.w2_weight_scale,
            )  # fmt: skip

    def flydsl():
        for e, (x, scores, ids) in zip(layers, batches):
            mxfp4_moe.run_gfx942_w4a16(
                x, scores, ids, e, START, norm, EPS, 1.0, True
            )  # fmt: skip

    step = flydsl if provider == "flydsl" else triton
    return marker.do_bench(step, disable_log_bandwidth=True)


if __name__ == "__main__":
    benchmark.run()
