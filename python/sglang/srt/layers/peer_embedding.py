# SPDX-License-Identifier: Apache-2.0
"""A vocab-parallel input embedding without its all-reduce: every rank gathers a token's row straight from the
rank that owns it, over NVLink.

``VocabParallelEmbedding`` shards the table along the vocabulary; each rank embeds the ids of its shard, zeroes
the others and an all-reduce over the TP group sums the partial rows (exactly one rank holds a non-zero row per
token). At decode widths that all-reduce is a whole collective (a kernel, a cross-rank wait and the launch gap
before the next op) for a few rows.

``enable_peer_gather`` moves the rank's shard into symmetric memory (the same bytes; the old storage is freed)
and records every peer's shard address. A lookup is then one kernel: each row reads the owner rank's row
directly (its own shard locally, the others through the peers' mapped memory). The table is read-only after
load, so no flag or barrier orders the reads. The result is the stock result: the owner's row, bit for bit
(the all-reduce adds zeros to it; only the sign of a zero entry may differ), and zero for an id outside the
vocabulary, as the stock mask. Memory: one more shard per rank (the stock allocation is kept, so an address
taken before the move stays valid).

It serves widths up to ``max_rows`` (decode, verify and draft blocks); wider inputs (prefill) keep the stock
lookup and all-reduce. ``SGLANG_PEER_EMBED=0`` keeps the stock lookup everywhere.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

TOGGLE = "SGLANG_PEER_EMBED"
MAX_ROWS = 1024


def toggle_on(environ=os.environ) -> bool:
    return environ.get(TOGGLE, "1").strip() != "0"


@triton.jit
def _peer_embed_kernel(
    ids_ptr,
    bases_ptr,
    out_ptr,
    shard_rows,
    vocab,
    out_stride,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per (row, BLOCK-wide chunk): every chunk of a row is one load in flight (a remote row is a
    # few NVLink round trips if its chunks are loaded one after another).
    r = tl.program_id(0)
    c = tl.program_id(1)
    tok = tl.load(ids_ptr + r).to(tl.int64)
    valid = (tok >= 0) & (tok < vocab)
    tok = tl.where(valid, tok, 0)
    owner = tok // shard_rows
    local = tok - owner * shard_rows
    base = tl.load(bases_ptr + owner).to(tl.pointer_type(out_ptr.dtype.element_ty))
    offs = c * BLOCK + tl.arange(0, BLOCK)
    m = offs < H
    v = tl.load(base + local * H + offs, mask=m & valid, other=0.0)
    tl.store(out_ptr + r.to(tl.int64) * out_stride + offs, v, mask=m)


class PeerEmbeddingTable:
    """The rank's shard in symmetric memory and the peers' shard addresses (one per TP rank)."""

    def __init__(self, module, group, rank: int, world: int):
        import torch.distributed._symmetric_memory as symm_mem

        weight = module.weight
        shard = symm_mem.empty(tuple(weight.shape), dtype=weight.dtype, device=weight.device)
        shard.copy_(weight.detach())
        handle = symm_mem.rendezvous(shard, group)
        ptrs = [int(p) for p in handle.buffer_ptrs]
        if len(ptrs) != world:
            raise RuntimeError(f"peer embedding: {len(ptrs)} peer shards for TP {world}")
        # Same bytes, now in the peer-mapped allocation; the stock lookup reads it as before. The old storage
        # stays alive (its bytes unchanged): anything that took its address before this keeps reading valid rows.
        self.previous = weight.data
        weight.data = shard
        self.shard = shard
        self.handle = handle
        self.bases = torch.tensor(ptrs, dtype=torch.int64, device=weight.device)
        self.shard_rows = int(weight.shape[0])
        self.hidden = int(weight.shape[1])
        self.vocab = int(module.org_vocab_size)
        self.calls = 0

    def serves(self, ids: torch.Tensor) -> bool:
        return ids.is_cuda and ids.is_contiguous() and 0 < ids.numel() <= MAX_ROWS

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """``ids`` [...] (contiguous, any integer dtype) -> [..., hidden]."""
        n = int(ids.numel())
        out = torch.empty(
            tuple(ids.shape) + (self.hidden,), dtype=self.shard.dtype, device=ids.device
        )
        _peer_embed_kernel[(n, triton.cdiv(self.hidden, 1024))](
            ids.view(-1),
            self.bases,
            out,
            self.shard_rows,
            self.vocab,
            self.hidden,
            H=self.hidden,
            BLOCK=1024,
            num_warps=4,
        )
        self.calls += 1
        return out


def peer_gather_refusal(module, tp_size: int, rank: int) -> Optional[str]:
    """Why ``module`` keeps the stock lookup and all-reduce, or None."""
    from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod

    if not toggle_on():
        return f"{TOGGLE}=0"
    if tp_size < 2 or not getattr(module, "enable_tp", True) or module.tp_size != tp_size:
        return "not sharded over the TP group"
    if getattr(module, "use_attn_tp_group", False):
        return "sharded over the attention-TP group"
    if not isinstance(module.quant_method, UnquantizedEmbeddingMethod):
        return "a quantized table"
    if module.output_dtype is not None:
        return "an output dtype cast"
    idx = module.shard_indices
    rows = int(module.num_embeddings_per_partition)
    if (
        idx.num_added_elements != 0
        or idx.org_vocab_start_index != rank * rows
        or int(module.num_embeddings_padded) != tp_size * rows
        or int(module.weight.shape[0]) != rows
    ):
        return "a shard layout other than [rank * rows, (rank + 1) * rows)"
    if not module.weight.is_cuda or module.weight.dim() != 2:
        return "a table not on the GPU"
    return None


def enable_peer_gather(module, *, group, rank: int, world: int) -> bool:
    """Give ``module`` (a VocabParallelEmbedding) the peer-gather lookup. Collective over ``group`` (every TP
    rank, the same order). True when enabled; False (nothing allocated, logged once on rank 0) where it keeps
    the stock lookup."""
    if getattr(module, "_peer_gather", None) is not None:
        return True
    reason = peer_gather_refusal(module, world, rank)
    table = None
    if reason is None:
        try:
            table = PeerEmbeddingTable(module, group, rank, world)
        except Exception as e:  # noqa: BLE001  (no symmetric memory on this setup: keep the stock lookup)
            reason = f"symmetric memory unavailable ({type(e).__name__}: {e})"
    if table is None:
        if rank == 0:
            logger.info("Peer-gather embedding off (%s): the stock lookup and all-reduce", reason)
        return False
    module._peer_gather = table
    if rank == 0:
        logger.info(
            "Peer-gather embedding on: %d rows x %d per rank in symmetric memory, up to %d ids per lookup "
            "without the all-reduce",
            table.shard_rows,
            table.hidden,
            MAX_ROWS,
        )
    return True
