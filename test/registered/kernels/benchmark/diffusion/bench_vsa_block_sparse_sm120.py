# SPDX-License-Identifier: Apache-2.0
"""Compare SM120 ClusterVSA with the VSA-H3 Triton pointer kernel."""

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.multimodal_gen.runtime.layers.attention.backends.vsa_h3_kernels import (
    vsa_h3_block_sparse_attn_forward,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=30, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)

SHAPES = [(3, 193, 2, 22), (8, 483, 6, 54), (56, 590, 8, 66)]


@marker.parametrize("heads,blocks,prefix,keep", SHAPES, SHAPES[:2])
@marker.benchmark("impl", ["triton", "cluster"], unit="ms", gate=["cluster"])
def benchmark(heads: int, blocks: int, prefix: int, keep: int, impl: str):
    if not torch.cuda.is_available() or not current_arch().is_sm(12, 0):
        marker.skip("ClusterVSA requires SM120")

    rng = torch.Generator(device="cuda").manual_seed(42)
    q, k, v = torch.randn(
        3,
        1,
        heads,
        blocks * 64,
        128,
        dtype=torch.bfloat16,
        device="cuda",
        generator=rng,
    )
    sizes = torch.full((blocks,), 64, dtype=torch.int32, device="cuda")
    sizes[::7] = 32
    sizes[1::17] = 17

    # Prefix queries attend to every block. Other queries keep the prefix
    # and a sorted random subset of the remaining KV blocks.
    idx = (
        torch.arange(blocks, dtype=torch.int32, device="cuda")
        .expand(1, heads, blocks, blocks)
        .contiguous()
    )
    scores = torch.rand(
        heads, blocks - prefix, blocks - prefix, device="cuda", generator=rng
    )
    idx[0, :, prefix:, prefix:keep] = (
        scores.topk(keep - prefix).indices.sort().values + prefix
    )
    counts = torch.full((1, heads, blocks), keep, dtype=torch.int32, device="cuda")
    counts[:, :, :prefix] = blocks

    # The eager timer flushes L2 before each timed call.
    return marker.do_bench(
        vsa_h3_block_sparse_attn_forward,
        input_args=(q, k, v, idx, counts, sizes),
        input_kwargs={
            "out": torch.empty_like(q),
            "use_sm120_kernel": impl == "cluster",
            "num_prefix_blocks": prefix,
        },
        use_cuda_graph=False,
        warmup_iters=3,
        replay_iters=11,
        estimated_time_ms=None,
        disable_log_bandwidth=True,
    )


if __name__ == "__main__":
    with torch.inference_mode():
        benchmark.run()
