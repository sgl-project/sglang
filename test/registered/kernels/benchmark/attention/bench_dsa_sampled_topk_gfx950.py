"""gfx950 ragged prefill top-k: the sampled kernel vs the default top-k v2.
``short`` cells are the ones the dispatch leaves on v2."""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.dsa.sampled_topk_hip import (
    SAMPLED_TOPK_K,
    dsa_sampled_topk_transform_ragged_fused,
)
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

K = 1024
BATCHES = {
    "1x96k": [96 * K],
    "1x160k": [160 * K],
    "2x128k": [128 * K] * 2,
    "short_8x32k": [32 * K] * 8,
}


@marker.parametrize("batch", list(BATCHES), ["1x160k"])
@marker.parametrize("rows", [384, 1024, 1536], [1024])
@marker.benchmark("provider", ["topk_v2", "sampled"], gate=["sampled"])
def benchmark(batch: str, rows: int, provider: str):
    gen = torch.Generator(device="cuda").manual_seed(7)
    keys = torch.tensor(BATCHES[batch])
    request = torch.arange(rows) * len(keys) // rows
    lengths = keys[request].int().cuda()
    starts = (keys.cumsum(0) - keys)[request].int().cuda()
    scores = torch.randn((rows, int(keys.sum())), generator=gen, device="cuda")

    def run(scores, lengths, starts):
        if provider == "sampled":
            return dsa_sampled_topk_transform_ragged_fused(
                scores, lengths, starts, SAMPLED_TOPK_K, row_starts=starts
            )
        out = lengths.new_empty((rows, SAMPLED_TOPK_K))
        topk_transform_ragged_v2(
            scores, lengths, out_offsets=starts, out_indices=out, row_starts=starts
        )
        return out

    return marker.do_bench(run, input_args=(scores, lengths, starts))


if __name__ == "__main__":
    benchmark.run()
