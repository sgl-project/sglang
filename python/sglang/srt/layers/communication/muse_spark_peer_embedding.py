"""Peer-mapped vocab-parallel embedding tables for the Muse Spark ROCm decoder (``SGLANG_ROCM_MUSE_PEER_EMBEDDING``).

At load time each TP rank moves its embedding shard into symmetric memory and maps every peer's, so a lookup reads each
token's row from the rank that owns it (``kernels/ops/communication/peer_embedding.py``) instead of all-reducing or
reduce-scattering zero-padded local lookups. The table is installed as the module's ``peer_lookup``, so every caller of
the ``VocabParallelEmbedding`` takes it.
"""

from __future__ import annotations

import logging

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)


class PeerEmbeddingTable:
    """The TP group's embedding shards, peer-mapped. ``lookup(ids)`` is local to the calling rank (no collective)."""

    def __init__(self, embed, group) -> None:
        import torch.distributed._symmetric_memory as symm_mem

        weight = embed.weight
        self.shard, self.hidden = weight.shape
        self.vocab = self.shard * group.world_size
        table = symm_mem.empty(
            (self.shard, self.hidden), dtype=weight.dtype, device=weight.device
        )
        table.copy_(weight.data)
        # The module keeps working unchanged (loaders and other readers see the same parameter), now backed by the
        # symmetric table; the old storage is released.
        weight.data = table
        self._handle = symm_mem.rendezvous(table, group=group.device_group)
        self.table_ptrs = torch.tensor(
            self._handle.buffer_ptrs, device=weight.device, dtype=torch.int64
        )

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.communication.peer_embedding import peer_embedding

        return peer_embedding(ids, self.table_ptrs, self.shard, self.vocab, self.hidden)


def make(embed) -> PeerEmbeddingTable | None:
    """The peer table for a ``VocabParallelEmbedding`` whose BF16 shards evenly cover the vocab with no padding or
    added vocab, or None (flag off, TP 1, another layout). Collective over the TP group: at load time only.
    """
    if not envs.SGLANG_ROCM_MUSE_PEER_EMBEDDING.get() or not torch.version.hip:
        return None
    import torch.distributed as dist

    group = get_parallel().tp_group
    if group.world_size == 1:
        return None
    idx = embed.shard_indices
    shard = embed.weight.shape[0]
    fits = (
        embed.weight.dtype == torch.bfloat16
        and embed.output_dtype in (None, torch.bfloat16)
        and not embed.use_attn_tp_group
        and idx.num_org_vocab_padding == 0
        and idx.added_vocab_end_index == idx.added_vocab_start_index
        and idx.org_vocab_start_index == group.rank_in_group * shard
        and idx.org_vocab_end_index == idx.org_vocab_start_index + shard
    )
    # Every rank must take the same branch: the table setup below is collective.
    agree = torch.tensor([int(fits), shard, -shard])
    dist.all_reduce(agree, op=dist.ReduceOp.MIN, group=group.cpu_group)
    if not agree[0] or agree[1] != -agree[2]:
        logger.warning(
            "SGLANG_ROCM_MUSE_PEER_EMBEDDING needs TP > 1 and unpadded BF16 vocab shards; using the vocab-parallel "
            "lookup and its collective"
        )
        return None
    table = PeerEmbeddingTable(embed, group)
    # Other callers of the module (the DFlash draft-input embedding) read the table too.
    embed.peer_lookup = table.lookup
    torch.cuda.empty_cache()
    return table
