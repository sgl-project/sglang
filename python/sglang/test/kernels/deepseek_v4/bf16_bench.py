"""Shared by the BF16 DeepSeek-V4 decode gather and C4 indexer benchmarks."""

import torch

from sglang.kernels.jit.benchmark import marker


def skip_unless_nvidia_cuda():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        marker.skip("NVIDIA CUDA only")


def bench_cold_l2(fn, *, bytes_moved: int, flops: float | None = None):
    # No CUDA graph: do_bench then flushes L2 before every timed call, where the
    # graph loop would clone the multi-GiB workspace per replay to stay cold.
    return marker.do_bench(
        fn,
        use_cuda_graph=False,
        warmup_iters=8,
        replay_iters=25,
        estimated_time_ms=None,
        memory_args=None,
        memory_output=None,
        extra_memory_footprint=bytes_moved,
        flops=flops,
    )


def batch_lengths(
    *, batch: int, length: int, num_long: int, long_length: int
) -> torch.Tensor:
    lengths = torch.full((batch,), length, dtype=torch.int32, device="cuda")
    lengths[:num_long] = long_length
    return lengths
