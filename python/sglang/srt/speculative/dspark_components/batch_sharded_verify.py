# SPDX-License-Identifier: Apache-2.0
"""TP4 request ownership for MiniMax M3.1 block verification."""

from __future__ import annotations

import msgspec
import torch

WORLD = 4
WIDTH = 50016
VOCAB = WORLD * WIDTH
GAMMA = 7
STRIDE = GAMMA + 1
MAX_BATCH = 128
CYCLIC_MIN_BATCH = 16


class RowExchange(msgspec.Struct, frozen=True):
    indices: torch.Tensor
    counts: torch.Tensor


class RequestLayout(msgspec.Struct, frozen=True):
    """Rank-local slice and both directions of the rank-major permutation.

    The target graph may have more rows than the actual batch. In cyclic order
    its padding is a suffix *on each owner*, so use the graph's exchange counts
    and the real batch's ownership slice. In contiguous order the source is
    already in batch order and the padded suffix can be dropped before exchange.
    """

    local: slice
    size: int
    capacity: int
    target: RowExchange
    draft: RowExchange
    restore: torch.Tensor
    decisions: torch.Tensor

    def gather_target_rows(self, group, logits, indices):
        """Gather one row per request in original batch order for the sampler.

        Drawing independently on each TP rank with synchronized RNG states
        would reuse the same draws across requests. Every rank participates,
        even those with no local requests.
        """
        local = torch.arange(self.size, device=indices.device) * STRIDE
        rows = local + indices[self.local].remainder(STRIDE)
        width = logits.shape[-1]
        send = logits.new_zeros((self.capacity, width))
        torch.index_select(logits, 0, rows, out=send[: self.size])
        full = logits.new_empty((WORLD * self.capacity, width))
        group.all_gather_into_tensor(full, send)
        return full.index_select(0, self.decisions)

    @classmethod
    def build(cls, bs: int, rank: int, *, cyclic: bool, device) -> RequestLayout:
        if not 1 <= bs <= MAX_BATCH or not 0 <= rank < WORLD:
            raise ValueError(f"Invalid TP4 batch size {bs} or rank {rank}")
        capacity = (bs + WORLD - 1) // WORLD
        if cyclic:
            owners = [slice(r, bs, WORLD) for r in range(WORLD)]
        else:
            owners = [
                slice(min(bs, r * capacity), min(bs, (r + 1) * capacity))
                for r in range(WORLD)
            ]
        requests = [range(bs)[owner] for owner in owners]
        counts = torch.tensor(
            [len(indices) for indices in requests], dtype=torch.int32, device="cpu"
        )
        rank_order = torch.tensor(
            [i for indices in requests for i in indices], device="cpu"
        )

        def rows(stride: int) -> torch.Tensor:
            return (
                rank_order[:, None] * stride + torch.arange(stride, device="cpu")
            ).flatten()

        target = rows(STRIDE)
        destinations = [0] * bs
        for r, indices in enumerate(requests):
            for local, original in enumerate(indices):
                destinations[original] = r * capacity + local
        return cls(
            local=owners[rank],
            size=len(requests[rank]),
            capacity=capacity,
            target=RowExchange(target.to(device), (counts * STRIDE).to(device)),
            draft=RowExchange(rows(GAMMA).to(device), (counts * GAMMA).to(device)),
            restore=target.argsort().to(device),
            decisions=torch.tensor(destinations, dtype=torch.int64, device=device),
        )


def supports_batch_sharded_verify(info) -> bool:
    """Only plain, unseeded top-p requests can be split without row metadata."""
    facts = info.facts
    return (
        info.vocab_size == VOCAB
        and facts.need_top_p
        and not facts.need_top_k
        and not facts.need_min_p
        and not facts.any_greedy
        and not facts.seeded
        and not facts.edits_logits
        and info.request_filtered_rows is None
        and info.sampling_mask_batch_indices is None
        and info.sampling_support_logprobs_capture_indices is None
    )
