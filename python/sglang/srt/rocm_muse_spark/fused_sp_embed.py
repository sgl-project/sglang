"""Fused sequence-parallel embedding for Muse Spark on ROCm (``SGLANG_ROCM_MUSE_FUSED_SP_EMBED``).

An SP prefill keeps a 1/TP token shard per rank. The stock path looks every token up in the local
vocab shard and reduce-scatters the [T, H] partials to the token shards (256 MiB in per rank at
16k x 8192 bf16). Here every rank's vocab shard is peer-mapped once at load (``hip_peer``) and one
HIP kernel (``kernels/ops/embeddings/muse_spark_sp_embed_gather_hip``) reads only this rank's token
shard's rows from the ranks that own them (32 MiB of peer reads at 16k). Exact: the reduce-scatter
is a selection (one rank owns a row, the others add +0.0), which the kernel reproduces bit for bit.

Gated at load on a bf16, unquantized, contiguous embedding whose vocab shards are uniform
(row ``id`` on rank ``id // partition``) with no added vocab; a failed gate raises on every rank
of the group (``build`` agrees over the CPU group) and the caller keeps the stock path.
"""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist

from sglang.kernels.ops.embeddings.muse_spark_sp_embed_gather_hip import (
    load,
    sp_embed_gather,
)
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.rocm_muse_spark.hip_peer import PeerTensors

logger = logging.getLogger(__name__)


def static_reason(embed, world: int, rank: int) -> str | None:
    """Why ``embed`` (a VocabParallelEmbedding) cannot feed the fused gather, or None."""
    w = embed.weight
    si = embed.shard_indices
    if not isinstance(embed.quant_method, UnquantizedEmbeddingMethod):
        return (
            f"embedding quant method {type(embed.quant_method).__name__}, "
            "requires unquantized"
        )
    if w.dtype != torch.bfloat16 or w.dim() != 2:
        return f"weight {w.dtype} {w.dim()}D, requires bfloat16 2D"
    if embed.num_embeddings_padded != embed.org_vocab_size_padded:
        return (
            f"padded vocab {embed.num_embeddings_padded} with added vocab, "
            f"requires the org vocab {embed.org_vocab_size_padded} only"
        )
    if world <= 1:
        return f"TP world {world}, requires > 1"
    if embed.tp_size != world:
        return f"vocab TP {embed.tp_size}, requires the TP world {world}"
    if not w.is_contiguous() or w.shape[1] % 8 or w.data_ptr() % 16:
        return (
            f"weight strides {w.stride()} at address % 16 = {w.data_ptr() % 16}, "
            "requires contiguous 16 B aligned rows"
        )
    part = w.shape[0]
    want = (rank * part, min((rank + 1) * part, embed.org_vocab_size))
    got = (si.org_vocab_start_index, si.org_vocab_end_index)
    if got != want:
        return f"rank {rank} vocab shard {got}, requires the uniform {want}"
    return None


class FusedSpEmbed:
    """The peer-mapped vocab shards of one TP group and the gather over them.

    Bound to the embedding it mapped: ``embed``, its weight tensor (held, so the mapped allocation outlives a
    weight swap on this rank until the mapping is rebuilt) and the weight's address. ``maps(embed)`` tells the
    caller when a reload replaced or moved the weight (rebuild, collectively); ``live()`` is the per-forward
    guard against this rank's weight moving under a mapping no reload hook rebuilt. Both look at this rank
    only: a peer whose weight was replaced at the same address is caught by the collective ``maps()`` agreement
    at the next weight load, not here."""

    def __init__(self, embed, group):
        w = embed.weight
        self.world = group.world_size
        self.rank = group.rank_in_group
        self.partition, self.hidden = w.shape
        self.vocab = embed.org_vocab_size
        self.embed = embed
        self.weight = w
        self.data_ptr = w.data_ptr()
        self.peers = PeerTensors(w, group.cpu_group)
        self._reserve_failed = False

    def maps(self, embed) -> bool:
        """Whether this mapping is of ``embed``'s current weight (same module, same tensor, same address)."""
        return (
            embed is self.embed
            and embed.weight is self.weight
            and embed.weight.data_ptr() == self.data_ptr
        )

    def live(self) -> bool:
        """Whether the mapped embedding still reads this rank's weight at the mapped address."""
        return self.embed.weight.data_ptr() == self.data_ptr

    def can_handle(self, padded: int) -> bool:
        return padded > 0 and padded % self.world == 0

    def _reserve_stock_footprint(self, padded: int, device: torch.device) -> None:
        """Leave the caching allocator the blocks the stock path would have: the [padded, H] bf16 lookup and
        norm outputs and the fp32 stream and its pad copy (1.5 GB at 16k x 8192), allocated and dropped here
        without touching the GPU, every forward like the stock path (a cache hit once the blocks exist). Those
        cached, splittable blocks are what the layer loop's activations land in while the CPU runs far ahead of
        the GPU and recently freed blocks are still stream-pending; without them the loop hipMallocs every
        forward (measured on MI450 TP8 at 16k: 9 more device allocations per forward, +17 ms GPU, +25 ms host
        on two ranks). ``padded`` and H are the same on every rank, so every rank asks the allocator for the
        same blocks; a rank that cannot get them (the stock path would have raised OOM here) just skips the
        reservation for good, which changes nothing but speed and no collective."""
        if self._reserve_failed:
            return
        try:
            keep = [
                torch.empty((padded, self.hidden), dtype=dtype, device=device)
                for dtype in (
                    torch.bfloat16,
                    torch.bfloat16,
                    torch.float32,
                    torch.float32,
                )
            ]
            del keep
        except torch.OutOfMemoryError:
            self._reserve_failed = True
            logger.warning(
                "fused SP embedding: could not reserve the stock path's %d x %d activation blocks, the "
                "layer loop may hipMalloc every forward",
                padded,
                self.hidden,
            )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """``[padded / world, H]`` bf16: this rank's contiguous token shard of ``input_ids``
        (``padded`` ids, a multiple of the world; -1 marks a padding row, which comes back zero).

        The output is a fresh allocation each forward, as the stock path's: a persistent buffer allocated
        during a forward lands inside the reserved blocks and pins a sliver there for the process lifetime,
        fragmenting the very blocks the layer loop needs (hence more hipMalloc, not less).
        """
        padded = input_ids.shape[0]
        shard = padded // self.world
        self._reserve_stock_footprint(padded, input_ids.device)
        return sp_embed_gather(
            input_ids.contiguous(),
            self.peers.addresses,
            self.rank * shard,
            shard,
            self.partition,
            self.vocab,
            self.hidden,
        )

    def close(self) -> None:
        self.peers.close()


def build(embed, group) -> FusedSpEmbed:
    """Collective over ``group`` (the TP group): every rank agrees on the gates, then maps the
    peers' shards. Raises RuntimeError on every rank when any rank's gate or mapping fails."""
    # Build the JIT kernel before the agreement so a compile failure on any rank refuses the path on every
    # rank (the ranks must issue the same collectives afterwards).
    try:
        load()
        reason = static_reason(embed, group.world_size, group.rank_in_group)
    except Exception as e:  # noqa: BLE001 - any build error is a gate failure
        reason = f"rank {group.rank_in_group} JIT build failed: {e}"
    reasons = [None] * group.world_size
    dist.all_gather_object(reasons, reason, group=group.cpu_group)
    bad = [r for r in reasons if r is not None]
    if bad:
        raise RuntimeError(f"fused SP embedding unavailable: {bad[0]}")
    fused = FusedSpEmbed(embed, group)
    logger.info(
        "Fused SP embedding (HIP peer reads): H=%d rows/shard=%d world=%d",
        fused.hidden,
        fused.partition,
        fused.world,
    )
    return fused
