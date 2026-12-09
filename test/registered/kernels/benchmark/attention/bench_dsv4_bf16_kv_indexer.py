"""Cold-L2 timings of the BF16 DeepSeek-V4 decode gather and C4 indexer logits.

Each benchmark sweeps the kernel's CTA target as its lines, over uniform and
skewed (a few long requests among short ones) batches at 1M-context shapes.
"""

import functools
from unittest import mock

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.dsv4 import bf16_indexer, bf16_kv_gather
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=40, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)

_HEAD_DIM = bf16_kv_gather.HEAD_DIM
_PAGE_SIZE = 256
# Decode index widths at a 1M context: the SWA window and ceil(1M / 128) c128 rows.
_SWA_WIDTH = 128
_C128_WIDTH = 8192
_OUT_WIDTH = _SWA_WIDTH + _C128_WIDTH
_NUM_SWA_ROWS = 131072
_NUM_C128_ROWS = 524288

_INDEX_HEAD_DIM = 128
_INDEX_NUM_HEADS = 64
_C4_PAGE_ROWS = _PAGE_SIZE // 4
# A 1M context is 4096 logical pages; 16384 physical pages are a 256 MiB cache.
_C4_LOGICAL_PAGES = 4096
_C4_PHYSICAL_PAGES = 16384


def _skip_unless_nvidia_cuda():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        marker.skip("NVIDIA CUDA only")


def _bench_cold_l2(fn, *, bytes_moved: int, flops: float | None = None):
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


def _batch_lengths(
    *, batch: int, length: int, num_long: int, long_length: int
) -> torch.Tensor:
    lengths = torch.full((batch,), length, dtype=torch.int32, device="cuda")
    lengths[:num_long] = long_length
    return lengths


@functools.cache
def _main_kv_caches() -> tuple[torch.Tensor, torch.Tensor]:
    def make(num_rows: int) -> torch.Tensor:
        shape = (num_rows // _PAGE_SIZE, _PAGE_SIZE * _HEAD_DIM)
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda")

    return make(_NUM_SWA_ROWS), make(_NUM_C128_ROWS)


@functools.cache
def _index_k_cache() -> torch.Tensor:
    shape = (_C4_PHYSICAL_PAGES, _C4_PAGE_ROWS * _INDEX_HEAD_DIM)
    return torch.randn(shape, dtype=torch.bfloat16, device="cuda")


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
    gate=[bf16_kv_gather._TARGET_DECODE_CTAS],
    gate_reason="the other CTA targets are a tuning sweep",
)
def benchmark_decode_gather(
    num_queries: int,
    extra_len: int,
    num_long: int,
    long_extra_len: int,
    target_ctas: int,
):
    _skip_unless_nvidia_cuda()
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
    extra_lengths = _batch_lengths(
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
        bf16_kv_gather.gather_bf16_decode_workspace(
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
    with mock.patch.object(bf16_kv_gather, "_TARGET_DECODE_CTAS", target_ctas):
        return _bench_cold_l2(run, bytes_moved=bytes_moved)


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
    _skip_unless_nvidia_cuda()
    k_cache = _index_k_cache()
    q = torch.randn(
        (num_rows, _INDEX_NUM_HEADS, _INDEX_HEAD_DIM),
        dtype=torch.bfloat16,
        device="cuda",
    )
    weights = torch.randn((num_rows, _INDEX_NUM_HEADS), device="cuda")
    seq_lens = _batch_lengths(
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
        return _bench_cold_l2(run, bytes_moved=bytes_moved, flops=flops)


if __name__ == "__main__":
    benchmark_decode_gather.run()
    benchmark_indexer_logits.run()
