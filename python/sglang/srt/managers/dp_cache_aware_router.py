"""Cache-aware routing of requests to data-parallel ranks.

``--load-balance-method cache_aware`` sends a request to the DP rank that holds
the longest prefix of its prompt, so a shared prefix keeps hitting one rank's
radix cache instead of being prefilled on every rank. A load guard keeps one
rank from collecting all traffic: when the best-matching rank has more than
``balance_threshold`` requests above the least-loaded rank, the request goes to
the least-loaded rank instead.

Each rank has an LRU index of the prompt blocks routed to it, as chained hashes,
bounded by the reported device KV pool plus the smallest reported HiCache host
KV capacity. The index records what the router sent, not what
the rank's cache still holds, so the capacity bound stands in for evictions.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional, Sequence


class CacheAwareDPRouter:
    def __init__(
        self,
        num_ranks: int,
        capacity_tokens: int,
        block_size: int,
        balance_threshold: int,
    ) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be positive; got {block_size}")
        if balance_threshold < 0:
            raise ValueError(
                f"balance_threshold must be non-negative; got {balance_threshold}"
            )
        self.block_size = block_size
        self.capacity_blocks = max(1, capacity_tokens // block_size)
        self.balance_threshold = balance_threshold
        # Block hash -> None, least recently routed first.
        self.indexes: list[OrderedDict[int, None]] = [
            OrderedDict() for _ in range(num_ranks)
        ]

    def block_hashes(
        self, token_ids: Sequence[int], namespace: tuple = ()
    ) -> list[int]:
        """Chained hashes of the prompt's whole blocks; a partial tail is skipped."""
        hashes = []
        chained = hash(namespace)
        block = self.block_size
        for start in range(0, len(token_ids) - block + 1, block):
            chained = hash((chained, tuple(token_ids[start : start + block])))
            hashes.append(chained)
        return hashes

    def invalidate_rank(self, rank: int) -> None:
        """Forget the prefixes recorded for a rank whose worker may have changed."""
        self.indexes[rank].clear()

    def matched_blocks(self, hashes: Sequence[int], rank: int) -> int:
        index = self.indexes[rank]
        matched = 0
        for block_hash in hashes:
            if block_hash not in index:
                break
            matched += 1
        return matched

    def route(
        self,
        token_ids: Optional[Sequence[int]],
        loads: Sequence[int],
        routable: Sequence[int],
        namespace: tuple = (),
    ) -> int:
        """Pick a rank among ``routable`` and record the prompt's blocks there."""
        least_loaded = min(routable, key=lambda rank: loads[rank])
        hashes = (
            self.block_hashes(token_ids, namespace) if token_ids is not None else []
        )
        if not hashes:
            return least_loaded
        matched = {rank: self.matched_blocks(hashes, rank) for rank in routable}
        best = max(routable, key=lambda rank: (matched[rank], -loads[rank]))
        if (
            matched[best] == 0
            or loads[best] - loads[least_loaded] > self.balance_threshold
        ):
            best = least_loaded
        self.record(hashes, best)
        return best

    def record(self, hashes: Sequence[int], rank: int) -> None:
        index = self.indexes[rank]
        # Touch the deepest block first so a block is always more recent than
        # its descendants; eviction then drops leaves first and every indexed
        # block keeps its whole prefix in the index.
        for block_hash in reversed(hashes):
            index[block_hash] = None
            index.move_to_end(block_hash)
        while len(index) > self.capacity_blocks:
            index.popitem(last=False)
