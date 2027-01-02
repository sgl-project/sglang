"""Benchmark the seeded draft draw: fused FP32-screened kernel vs materialized FP64 scores."""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.sampling.murmur_hash import murmur_hash32
from sglang.kernels.ops.speculative.seeded_race import seeded_race_argmax
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


def torch_sample(
    probs: torch.Tensor, seeds: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    columns = torch.arange(probs.shape[1], device=probs.device)
    scores = murmur_hash32(seeds, positions, columns).to(torch.float64)
    scores.add_(0.5).div_(2.0**32).log_().neg_().reciprocal_()
    return scores.mul_(probs).argmax(dim=-1)


FN_MAP = {"fused": seeded_race_argmax, "torch": torch_sample}


@marker.parametrize("vocab_size", [32000, 129280, 151936, 248320], [151936])
@marker.parametrize("batch_size", [1, 4, 16, 64, 128, 256], [1, 64])
@marker.benchmark("impl", ["fused", "torch"], gate=["fused"])
def benchmark(vocab_size: int, batch_size: int, impl: str):
    probs = torch.softmax(torch.randn((batch_size, vocab_size), device="cuda"), dim=-1)
    seeds = torch.arange(batch_size, device="cuda").to(torch.uint64)
    return marker.do_bench(FN_MAP[impl], input_args=(probs, seeds, seeds))


if __name__ == "__main__":
    benchmark.run()
