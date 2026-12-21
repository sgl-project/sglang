"""Fused sequence-parallel embedding gather for Muse Spark on ROCm (``embed_gather_hip.cuh``).

One kernel reads this rank's token shard's bf16 rows straight from the owning ranks' vocab
shards (peer-mapped once at load); bitwise the local-shard lookup + reduce-scatter it replaces.
"""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _module():
    return load_jit(
        "muse_spark_sp_embed_gather_hip",
        cuda_files=["muse_spark/embed_gather_hip.cuh"],
        cuda_wrappers=[
            ("run_i64", "muse_spark_embed_gather::EmbedGather<int64_t>::run"),
            ("run_i32", "muse_spark_embed_gather::EmbedGather<int32_t>::run"),
        ],
    )


def load() -> None:
    """Build / load the kernel now (outside any graph capture)."""
    _module()


def sp_embed_gather(
    ids: torch.Tensor,
    peer_bases: torch.Tensor,
    row0: int,
    rows: int,
    partition: int,
    vocab: int,
    hidden: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``[rows, hidden]`` bf16: the embedding rows of ``ids[row0 : row0 + rows]`` (int32 / int64,
    contiguous), row ``id`` read from ``peer_bases[id // partition]`` (int64 [world] device
    addresses of every rank's ``[partition, hidden]`` bf16 shard) at row ``id % partition``; ids
    outside ``[0, vocab)`` give a zero row."""
    if out is None:
        out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=ids.device)
    fn = _module().run_i64 if ids.dtype == torch.int64 else _module().run_i32
    fn(ids, peer_bases, out, row0, partition, vocab)
    return out
