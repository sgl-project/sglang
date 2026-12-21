"""Benchmark the DeepSeek-V4.1 MXFP4 KV-cache attention against the FP8 path it replaces.

Both sides read the same logical KV: random BF16 rows stored into a serving-size
FP8 V4 pool (584 B/token) and into an MXFP4 row pool (368 B/token), at scattered
slots. Per-rank shape of the TP2 recipe: 32 query heads, one KV head of 448 NoPE
+ 64 RoPE dims, a 128-token sliding window, and up to 512 compressed rows.

The line axis is the implementation:
  - ``mxfp4``: ``dsv41_mxfp4_decode`` / ``dsv41_mxfp4_prefill``.
  - ``fp8``: the HIP radix path for an FP8 V4 cache. Decode is aiter's sparse
    decode with lengths folded into ``-1``; prefill dequantizes the selected
    rows to BF16 and runs OPUS sparse prefill.

Shape axes: ``phase``, ``rows`` (query rows), and ``extra`` (compressed rows per
query; 0 is a sliding-window-only layer). The pools are larger than L2 and the
Infinity Cache, and ``marker.do_bench`` flushes L2 between calls.
"""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import DEFAULT_DEVICE
from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
    dequantize_k_cache_paged_dsv4,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.dsv4.mxfp4_kv_cache.attention import (
    dsv41_mxfp4_decode,
    dsv41_mxfp4_prefill,
)
from sglang.kernels.ops.attention.dsv4.mxfp4_kv_cache.format import (
    make_dsv41_mxfp4_views,
)
from sglang.kernels.ops.attention.dsv4.opus_sparse_prefill_hip import (
    combined_to_csr,
    opus_sparse_prefill,
)
from sglang.kernels.ops.kvcache.dsv41_mxfp4_store import dsv41_mxfp4_store_kv
from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import (
    _fold_lengths_into_index_lists,
)
from sglang.srt.layers.attention.hip_flash_mla import (
    flash_mla_with_kvcache_entrypoint,
)
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

# The MXFP4 kernels are gfx950-only; the base-a JIT benchmark job runs on MI300.
register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

HEADS = 32
PAGE_SIZE = 256
WINDOW = 128
SWA_TOKENS = 1 << 21
COMPRESSED_TOKENS = 1 << 20
SCALE = 512**-0.5

_POOLS = {}


def _pools(tokens: int):
    """An FP8 V4 pool and an MXFP4 row pool holding the same random rows."""
    if tokens not in _POOLS:
        fp8 = torch.zeros(
            tokens // PAGE_SIZE,
            KVLayout.V4.page_bytes(PAGE_SIZE),
            dtype=torch.uint8,
            device=DEFAULT_DEVICE,
        )
        mxfp4 = make_dsv41_mxfp4_views(
            torch.zeros(tokens, 368, dtype=torch.uint8, device=DEFAULT_DEVICE)
        )
        generator = torch.Generator(device=DEFAULT_DEVICE).manual_seed(tokens)
        chunk = 1 << 20
        for start in range(0, tokens, chunk):
            count = min(chunk, tokens - start)
            values = torch.randn(
                count, 512, device=DEFAULT_DEVICE, generator=generator
            ).bfloat16()
            locations = torch.arange(start, start + count, device=DEFAULT_DEVICE)
            fused_store_cache(
                values,
                fp8,
                locations,
                page_size=PAGE_SIZE,
                type="flashmla",
                layout=KVLayout.V4,
            )
            dsv41_mxfp4_store_kv(values, mxfp4, locations=locations)
        _POOLS[tokens] = (fp8, mxfp4)
    return _POOLS[tokens]


def _token_view(fp8: torch.Tensor, tokens: int) -> torch.Tensor:
    """The (pages, page_size, 1, 584) view the HIP radix backend passes to aiter."""
    return fp8[:, : PAGE_SIZE * 584].reshape(tokens // PAGE_SIZE, PAGE_SIZE, 1, 584)


def _decode(rows: int, extra: int, impl: str):
    swa_fp8, swa_mx = _pools(SWA_TOKENS)
    c_fp8, c_mx = _pools(COMPRESSED_TOKENS)
    q = (torch.randn(rows, HEADS, 512, device=DEFAULT_DEVICE) * 0.3).bfloat16()
    sink = torch.randn(HEADS, device=DEFAULT_DEVICE)
    indices = torch.randint(
        1, SWA_TOKENS, (rows, WINDOW), dtype=torch.int32, device=DEFAULT_DEVICE
    )
    lengths = torch.full((rows,), WINDOW, dtype=torch.int32, device=DEFAULT_DEVICE)
    extra_indices = torch.randint(
        1,
        COMPRESSED_TOKENS,
        (rows, max(extra, 64)),
        dtype=torch.int32,
        device=DEFAULT_DEVICE,
    )
    extra_lengths = torch.full((rows,), extra, dtype=torch.int32, device=DEFAULT_DEVICE)
    has_extra = extra > 0
    if impl == "mxfp4":
        return marker.do_bench(
            lambda: dsv41_mxfp4_decode(
                q,
                swa_mx,
                indices,
                lengths,
                sink,
                extra_cache=c_mx if has_extra else None,
                extra_indices=extra_indices if has_extra else None,
                extra_lengths=extra_lengths if has_extra else None,
                softmax_scale=SCALE,
            ),
            memory_args=None,
            memory_output=None,
        )
    folded, folded_extra = _fold_lengths_into_index_lists(
        indices.view(rows, 1, WINDOW),
        lengths,
        extra_indices.view(rows, 1, -1) if has_extra else None,
        extra_lengths if has_extra else None,
    )
    return marker.do_bench(
        lambda: flash_mla_with_kvcache_entrypoint(
            backend="aiter_sparse",
            q=q.view(rows, 1, HEADS, 512),
            k_cache=_token_view(swa_fp8, SWA_TOKENS),
            head_dim_v=512,
            block_table=None,
            cache_seqlens=None,
            tile_scheduler_metadata=None,
            softmax_scale=SCALE,
            is_fp8_kvcache=True,
            indices=folded,
            topk_length=lengths,
            attn_sink=sink,
            extra_k_cache=_token_view(c_fp8, COMPRESSED_TOKENS) if has_extra else None,
            extra_indices_in_kvcache=folded_extra if has_extra else None,
            extra_topk_length=extra_lengths if has_extra else None,
        ),
        memory_args=None,
        memory_output=None,
    )


def _prefill(rows: int, extra: int, impl: str):
    swa_fp8, swa_mx = _pools(SWA_TOKENS)
    c_fp8, c_mx = _pools(COMPRESSED_TOKENS)
    q = (torch.randn(rows, HEADS, 512, device=DEFAULT_DEVICE) * 0.3).bfloat16()
    sink = torch.randn(HEADS, device=DEFAULT_DEVICE)
    base = 4096
    positions = base + WINDOW + torch.arange(rows, device=DEFAULT_DEVICE)
    window = torch.arange(WINDOW, device=DEFAULT_DEVICE)
    indices = (positions[:, None] - window[None, :]).int().contiguous()
    lengths = torch.full((rows,), WINDOW, dtype=torch.int32, device=DEFAULT_DEVICE)
    extra_indices = torch.randint(
        1,
        COMPRESSED_TOKENS,
        (rows, max(extra, 64)),
        dtype=torch.int32,
        device=DEFAULT_DEVICE,
    )
    extra_lengths = torch.full((rows,), extra, dtype=torch.int32, device=DEFAULT_DEVICE)
    has_extra = extra > 0
    if impl == "mxfp4":
        return marker.do_bench(
            lambda: dsv41_mxfp4_prefill(
                q,
                swa_mx,
                indices,
                lengths,
                sink,
                extra_cache=c_mx if has_extra else None,
                extra_indices=extra_indices if has_extra else None,
                extra_lengths=extra_lengths if has_extra else None,
                softmax_scale=SCALE,
            ),
            use_cuda_graph=False,
            memory_args=None,
            memory_output=None,
        )
    swa_ids = torch.arange(
        base, base + rows + WINDOW, dtype=torch.int32, device=DEFAULT_DEVICE
    )
    swa_csr = combined_to_csr((indices - base).contiguous(), lengths, 0, len(swa_ids))
    swa_rows = torch.empty(
        len(swa_ids), 1, 512, dtype=torch.bfloat16, device=DEFAULT_DEVICE
    )
    if has_extra:
        distinct = torch.unique(extra_indices[:, :extra].reshape(-1)).int()
        remap = torch.full(
            (COMPRESSED_TOKENS,), -1, dtype=torch.int32, device=DEFAULT_DEVICE
        )
        remap[distinct.long()] = torch.arange(
            len(distinct), dtype=torch.int32, device=DEFAULT_DEVICE
        )
        extra_csr = combined_to_csr(
            remap[extra_indices.long()].contiguous(), extra_lengths, 0, len(distinct)
        )
        extra_rows = torch.empty(
            len(distinct), 1, 512, dtype=torch.bfloat16, device=DEFAULT_DEVICE
        )

    def fp8_prefill():
        dequantize_k_cache_paged_dsv4(
            swa_fp8, swa_ids, page_size=PAGE_SIZE, out=swa_rows, layout=KVLayout.V4
        )
        if not has_extra:
            return opus_sparse_prefill(q, swa_rows.view(-1, 512), swa_csr, sink, SCALE)
        dequantize_k_cache_paged_dsv4(
            c_fp8, distinct, page_size=PAGE_SIZE, out=extra_rows, layout=KVLayout.V4
        )
        return opus_sparse_prefill(
            q,
            extra_rows.view(-1, 512),
            extra_csr,
            sink,
            SCALE,
            extend_kv=swa_rows.view(-1, 512),
            extend_csr=swa_csr,
        )

    return marker.do_bench(
        fp8_prefill, use_cuda_graph=False, memory_args=None, memory_output=None
    )


@marker.parametrize(
    "phase,rows,extra",
    [
        ("decode", 8, 0),
        ("decode", 32, 0),
        ("decode", 128, 0),
        ("decode", 8, 512),
        ("decode", 32, 512),
        ("decode", 128, 512),
        ("prefill", 512, 0),
        ("prefill", 4096, 0),
        ("prefill", 4096, 512),
    ],
    [("decode", 32, 0), ("decode", 128, 512), ("prefill", 4096, 512)],
)
@marker.benchmark("impl", ["mxfp4", "fp8"])
def benchmark(phase: str, rows: int, extra: int, impl: str):
    # Skip before `_pools` allocates and fills the serving-size pools.
    if not is_gfx95_supported():
        marker.skip("gfx950 required")
    if phase == "decode":
        return _decode(rows, extra, impl)
    return _prefill(rows, extra, impl)


if __name__ == "__main__":
    benchmark.run()
