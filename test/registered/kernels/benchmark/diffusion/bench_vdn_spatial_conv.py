"""VDN-H3 spatial convolution on interleaved BF16 K/V."""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_vdn import (
    VDNShortConv,
    _can_use_vdn_spatial_conv,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-b200"
)

SHAPES = [
    (frames, grid) for grid in ((24, 42), (42, 24)) for frames in (35, 70, 100, 105)
] + [
    (30, (24, 42)),
    (35, (24, 24)),
    (35, (24, 32)),
    (35, (32, 24)),
    (35, (21, 48)),
    (105, (21, 48)),
]


CASES = [(frames, grid, True) for frames, grid in SHAPES] + [
    (1, (1, 1), True),
    (1, (12, 6), True),
    (7, (15, 27), True),
    (111, (27, 43), True),
    (3, (13, 7), False),
    (35, (24, 42), False),
]


@marker.parametrize(
    "frames,grid,interleaved", CASES, [(35, (24, 42), True), (7, (15, 27), True)]
)
@marker.parametrize("projection,slot", [("k", 1), ("v", 2)])
@marker.benchmark("impl", ["cudnn", "r12"], unit="ms", gate=["r12"])
@torch.inference_mode()
def benchmark(frames, grid, interleaved, projection, slot, impl):
    height, width = grid
    generator = torch.Generator(device="cuda").manual_seed(42)
    qkv = torch.randn(
        (frames * height * width, 3, 56, 128),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    tokens = qkv[:, slot]
    if not interleaved:
        tokens = tokens.contiguous()
    conv = VDNShortConv(56 * 128, (projection,)).to("cuda", torch.bfloat16)
    for suffix in ("sp", "tm"):
        getattr(conv, f"{projection}_{suffix}")["weight"].normal_(
            std=0.1, generator=generator
        )
    weight = getattr(conv, f"{projection}_sp")["weight"]
    assert _can_use_vdn_spatial_conv(tokens, weight, frames, grid)

    # Time the whole spatial call, including cuDNN's input layout conversion.
    return marker.do_bench(
        conv.spatial,
        input_args=(projection, tokens, frames, grid),
        input_kwargs={"fused": impl == "r12"},
        use_cuda_graph=False,
        replay_iters=40,
        estimated_time_ms=None,
        disable_log_bandwidth=True,
    )


if __name__ == "__main__":
    benchmark.run()
