"""Hopper prefix attention with cold prefix KV caches.

Bound: the larger of the prefix bytes over the HBM bandwidth and their four reads (one per query head of a KV group)
over the L2 bandwidth. At 2540 keys that is 10.4 MB and 41.6 MB.
"""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import create_random
from sglang.kernels.ops.attention.hopper_prefix_attention import hopper_prefix_attention
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=20, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)

HEADS, KV_HEADS, DIM, HALF, CAPACITY = 16, 4, 256, 32, 4096


def _jit(qkv, prefix_k, prefix_v, length, table, gain):
    return hopper_prefix_attention(
        qkv, prefix_k, prefix_v, length, table, table, gain, gain, 1e-6
    )


@marker.parametrize("length", [512, 1024, 2540, 4000], [1024])
@marker.parametrize("rows", [16, 50, 64], [50])
@marker.benchmark("provider", ["jit"], gate=["jit"])
def benchmark(length, rows, provider):
    if torch.cuda.get_device_capability()[0] != 9:
        marker.skip("requires an SM90 GPU")
    prefix = create_random(2 * KV_HEADS * CAPACITY, DIM)
    prefix_k, prefix_v = prefix.view(2, KV_HEADS, CAPACITY, DIM).unbind(0)
    return marker.do_bench(
        _jit,
        input_args=(
            create_random(rows, 2 * (HEADS + KV_HEADS) * DIM),
            prefix_k.contiguous(),
            prefix_v.contiguous(),
            torch.tensor([length], dtype=torch.int32, device="cuda"),
            torch.rand(rows, HALF, device="cuda"),
            torch.ones(DIM, device="cuda"),
        ),
        graph_clone_args=[1, 2],
    )


if __name__ == "__main__":
    benchmark.run()
