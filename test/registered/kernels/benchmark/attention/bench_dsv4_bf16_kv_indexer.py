"""Cold-L2 timings of the BF16 DeepSeek-V4 C4 indexer logits.

The benchmark sweeps the kernel's CTA target as its lines, over uniform and
skewed (a few long requests among short ones) batches at 1M-context shapes.
"""

import functools
from unittest import mock

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.dsv4 import bf16_indexer
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.deepseek_v4.bf16_bench import (
    batch_lengths,
    bench_cold_l2,
    skip_unless_nvidia_cuda,
)

register_cuda_ci(
    est_time=20, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)

_INDEX_HEAD_DIM = 128
_INDEX_NUM_HEADS = 64
_C4_PAGE_ROWS = 64
# A 1M context is 4096 logical pages; 16384 physical pages are a 256 MiB cache.
_C4_LOGICAL_PAGES = 4096
_C4_PHYSICAL_PAGES = 16384


@functools.cache
def _index_k_cache() -> torch.Tensor:
    shape = (_C4_PHYSICAL_PAGES, _C4_PAGE_ROWS * _INDEX_HEAD_DIM)
    return torch.randn(shape, dtype=torch.bfloat16, device="cuda")


@marker.parametrize("num_rows", [1, 16, 64, 256, 512, 1024], [64])
# c4 keys per row (context / 4): 8k, 128k, 256k, 512k and 1M uniform batches,
# then num_long long requests among 8k ones.
@marker.parametrize(
    "seq_len,num_long,long_seq_len",
    [
        (2048, 0, 0),
        (32768, 0, 0),
        (65536, 0, 0),
        (131072, 0, 0),
        (262144, 0, 0),
        (2048, 1, 131072),
        (2048, 1, 262144),
        (2048, 4, 262144),
    ],
    [(32768, 0, 0), (2048, 1, 262144)],
)
@marker.benchmark(
    "target_ctas",
    [128, 256, 512, 1024, 2048, 4096, 8192],
    gate=[bf16_indexer._TARGET_CTAS],
    gate_reason="the other CTA targets are a tuning sweep",
)
def benchmark_indexer_logits(
    num_rows: int, seq_len: int, num_long: int, long_seq_len: int, target_ctas: int
):
    skip_unless_nvidia_cuda()
    k_cache = _index_k_cache()
    q = torch.randn(
        (num_rows, _INDEX_NUM_HEADS, _INDEX_HEAD_DIM),
        dtype=torch.bfloat16,
        device="cuda",
    )
    weights = torch.randn((num_rows, _INDEX_NUM_HEADS), device="cuda")
    seq_lens = batch_lengths(
        batch=num_rows, length=seq_len, num_long=num_long, long_length=long_seq_len
    )
    page_table = torch.randint(
        0,
        _C4_PHYSICAL_PAGES,
        (num_rows, _C4_LOGICAL_PAGES),
        dtype=torch.int32,
        device="cuda",
    )

    def run():
        return bf16_indexer.bf16_indexer_logits(
            q=q,
            k_cache=k_cache,
            weights=weights,
            seq_lens=seq_lens,
            page_table=page_table,
            page_rows=_C4_PAGE_ROWS,
        )

    # Per key: one BF16 K row read and one FP32 logit written; plus the queries.
    num_keys = int(seq_lens.sum())
    key_bytes = _INDEX_HEAD_DIM * torch.bfloat16.itemsize + torch.float32.itemsize
    bytes_moved = num_keys * key_bytes + q.nbytes
    flops = 2.0 * num_keys * _INDEX_NUM_HEADS * _INDEX_HEAD_DIM
    with mock.patch.object(bf16_indexer, "_TARGET_CTAS", target_ctas):
        return bench_cold_l2(run, bytes_moved=bytes_moved, flops=flops)


if __name__ == "__main__":
    benchmark_indexer_logits.run()
