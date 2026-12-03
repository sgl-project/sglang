"""Held routes for routed-experts forcing.

Row ``i`` holds the experts token ``i`` was routed to in the forward that
produced token ``i + 1``, so ``n`` tokens have ``n - 1`` rows. The rows stay in
the capturer's host cache; a session holds the ids of its rows and one pin on
each of them.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from typing import TYPE_CHECKING

import msgspec
import numpy as np
import torch

if TYPE_CHECKING:
    from sglang.srt.state_capturer.base import PinnableHostCache


class Admission(msgspec.Struct, frozen=True, kw_only=True, eq=False):
    """The ids of a request's held rows and the store's generation when it was
    admitted. The store's own pins hold the rows only until the key's next commit
    or eviction: a request that keeps them pins them itself."""

    row_ids: torch.Tensor
    generation: int


class _Entry(msgspec.Struct, frozen=True, kw_only=True, eq=False):
    tokens: np.ndarray
    row_ids: torch.Tensor
    generation: int


class HeldRoutesStore:
    """Held rows per session key, LRU-evicted by total rows.

    An evicted key keeps a record of its last change, so a request still running
    for it can commit.
    """

    def __init__(
        self,
        max_tokens: int,
        *,
        host_cache: PinnableHostCache,
        max_evicted_keys: int = 1 << 16,
    ):
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        self.max_tokens = max_tokens
        self._host_cache = host_cache
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._total_tokens = 0
        # Bumped by every commit and invalidation; admissions and entries record it.
        self._generation = 0
        # Last change of recently evicted keys, oldest first, and the newest change
        # among the records dropped to bound them.
        self._evicted: OrderedDict[str, int] = OrderedDict()
        self._max_evicted_keys = max_evicted_keys
        self._forgotten_through = 0

    def admit(self, key: str, *, token_ids: Sequence[int], force_len: int) -> Admission:
        """The key's rows ``[0, n)`` for the largest ``n <= force_len`` whose tokens
        ``[0, n)`` match ``token_ids``: row ``i`` holds while tokens ``[0, i]`` do."""
        row_ids = torch.zeros(0, dtype=torch.int32)
        entry = self._entries.get(key)
        if entry is not None:
            self._entries.move_to_end(key)
            limit = min(force_len, len(entry.row_ids), len(token_ids))
            if limit > 0:
                matched = _common_prefix_len(entry.tokens[:limit], token_ids[:limit])
                row_ids = entry.row_ids[:matched]
        return Admission(row_ids=row_ids, generation=self._generation)

    def commit(
        self,
        key: str,
        *,
        token_ids: Sequence[int],
        row_ids: torch.Tensor,
        admission: Admission,
    ) -> bool:
        """Make ``row_ids`` the key's rows for ``token_ids``; return whether it applied.

        Takes over one pin on every row of ``row_ids``, which the caller made for
        it, and gives it back whenever the rows are not kept. Apply only if the key
        is unchanged since ``admission``; otherwise drop its rows so the next turn
        is refused. A late commit may come from a retried turn's abandoned attempt,
        which the store cannot tell from the kept one.
        """
        if len(row_ids) != len(token_ids) - 1:
            raise ValueError(f"{len(row_ids)} rows for {len(token_ids)} tokens")
        if self._last_change(key) > admission.generation:
            self._host_cache.unpin(row_ids)
            self.invalidate(key)
            return False
        self._discard(key)
        self._generation += 1
        if len(row_ids) > self.max_tokens:
            # Keeping it would first evict every other key, then itself.
            self._host_cache.unpin(row_ids)
            self._remember_evicted(key, self._generation)
            return True
        self._entries[key] = _Entry(
            tokens=np.array(token_ids, dtype=np.int64),
            row_ids=row_ids,
            generation=self._generation,
        )
        self._total_tokens += len(row_ids)
        while self._total_tokens > self.max_tokens:
            evicted_key, evicted = self._entries.popitem(last=False)
            self._total_tokens -= len(evicted.row_ids)
            self._host_cache.unpin(evicted.row_ids)
            self._remember_evicted(evicted_key, evicted.generation)
        return True

    def invalidate(self, key: str) -> None:
        """Drop the key's rows; no request admitted before this can commit."""
        self._discard(key)
        self._generation += 1
        self._remember_evicted(key, self._generation)

    def _last_change(self, key: str) -> int:
        if (entry := self._entries.get(key)) is not None:
            return entry.generation
        if (generation := self._evicted.get(key)) is not None:
            return generation
        # A key with no record either never committed or had its record
        # dropped, which may have been newer than any admission since.
        return self._forgotten_through

    def _discard(self, key: str) -> None:
        if (entry := self._entries.pop(key, None)) is not None:
            self._total_tokens -= len(entry.row_ids)
            self._host_cache.unpin(entry.row_ids)
        self._evicted.pop(key, None)

    def _remember_evicted(self, key: str, generation: int) -> None:
        self._evicted[key] = generation
        while len(self._evicted) > self._max_evicted_keys:
            _, dropped = self._evicted.popitem(last=False)
            self._forgotten_through = max(self._forgotten_through, dropped)


def unforced_recompute_tokens(
    *, prefix_len: int, extend_len: int, held_end: int, force_len: int
) -> int:
    """Positions a forward recomputes that the client holds rows for but the engine
    does not; admission refuses every request that would have one."""
    return max(0, min(prefix_len + extend_len, force_len) - max(prefix_len, held_end))


def _common_prefix_len(stored: np.ndarray, token_ids: Sequence[int]) -> int:
    mismatch = np.flatnonzero(stored != np.asarray(token_ids, dtype=np.int64))
    return int(mismatch[0]) if len(mismatch) else len(stored)
