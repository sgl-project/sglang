"""Cold-L2 timings of the BF16 DeepSeek-V4 decode gather.

The benchmark sweeps the kernel's CTA target as its lines, over uniform and
skewed (a few long requests among short ones) batches at 1M-context shapes.
"""

import functools
from unittest import mock

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.kvcache import dsv4_bf16_kv_gather
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.deepseek_v4.bf16_bench import (
    batch_lengths,
    bench_cold_l2,
    skip_unless_nvidia_cuda,
)

register_cuda_ci(
    est_time=20, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)

_HEAD_DIM = dsv4_bf16_kv_gather.HEAD_DIM
_PAGE_SIZE = 256
# Decode index widths at a 1M context: the SWA window and ceil(1M / 128) c128 rows.
_SWA_WIDTH = 128
_C128_WIDTH = 8192
_OUT_WIDTH = _SWA_WIDTH + _C128_WIDTH
_NUM_SWA_ROWS = 131072
_NUM_C128_ROWS = 524288


@functools.cache
def _main_kv_caches() -> tuple[torch.Tensor, torch.Tensor]:
    def make(num_rows: int) -> torch.Tensor:
        shape = (num_rows // _PAGE_SIZE, _PAGE_SIZE * _HEAD_DIM)
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda")

    return make(_NUM_SWA_ROWS), make(_NUM_C128_ROWS)


@marker.parametrize("num_queries", [1, 16, 64, 128, 256, 512], [64])
# c128 rows per query (context / 128): 8k, 128k, 256k, 512k and 1M uniform
# batches, then num_long long requests among 8k ones.
@marker.parametrize(
    "extra_len,num_long,long_extra_len",
    [
        (64, 0, 0),
        (1024, 0, 0),
        (2048, 0, 0),
        (4096, 0, 0),
        (8192, 0, 0),
        (64, 1, 4096),
        (64, 1, 8192),
        (64, 4, 8192),
    ],
    [(1024, 0, 0), (64, 1, 8192)],
)
@marker.benchmark(
    "target_ctas",
    [128, 256, 512, 1024, 2048, 4096],
    gate=[dsv4_bf16_kv_gather._TARGET_DECODE_CTAS],
    gate_reason="the other CTA targets are a tuning sweep",
)
def benchmark_decode_gather(
    num_queries: int,
    extra_len: int,
    num_long: int,
    long_extra_len: int,
    target_ctas: int,
):
    skip_unless_nvidia_cuda()
    swa_cache, extra_cache = _main_kv_caches()
    swa_indices = torch.randint(
        0, _NUM_SWA_ROWS, (num_queries, _SWA_WIDTH), dtype=torch.int32, device="cuda"
    )
    extra_indices = torch.randint(
        0, _NUM_C128_ROWS, (num_queries, _C128_WIDTH), dtype=torch.int32, device="cuda"
    )
    swa_lengths = torch.full(
        (num_queries,), _SWA_WIDTH, dtype=torch.int32, device="cuda"
    )
    extra_lengths = batch_lengths(
        batch=num_queries,
        length=extra_len,
        num_long=num_long,
        long_length=long_extra_len,
    )
    workspace = torch.empty(
        (num_queries * _OUT_WIDTH, 1, _HEAD_DIM), dtype=torch.bfloat16, device="cuda"
    )
    out_indices = torch.empty(
        (num_queries, _OUT_WIDTH), dtype=torch.int32, device="cuda"
    )
    out_lengths = torch.empty((num_queries,), dtype=torch.int32, device="cuda")

    def run():
        dsv4_bf16_kv_gather.gather_bf16_decode_workspace(
            swa_cache=swa_cache,
            swa_indices=swa_indices,
            swa_lengths=swa_lengths,
            extra_cache=extra_cache,
            extra_indices=extra_indices,
            extra_lengths=extra_lengths,
            workspace=workspace,
            out_indices=out_indices,
            out_lengths=out_lengths,
        )

    # Each gathered row is read and written once; then the output index rows.
    num_rows = num_queries * _SWA_WIDTH + int(extra_lengths.sum())
    row_bytes = _HEAD_DIM * torch.bfloat16.itemsize
    bytes_moved = num_rows * 2 * row_bytes + out_indices.nbytes
    with mock.patch.object(dsv4_bf16_kv_gather, "_TARGET_DECODE_CTAS", target_ctas):
        return bench_cold_l2(run, bytes_moved=bytes_moved)


if __name__ == "__main__":
    benchmark_decode_gather.run()
