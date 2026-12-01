from __future__ import annotations

from collections import OrderedDict
from typing import Optional


def complete_page_tokens(total_tokens: int, page_size: int) -> int:
    """Largest page-aligned prefix not exceeding ``total_tokens``."""
    if page_size <= 0:
        raise ValueError(f"page_size must be positive; got {page_size}")
    if total_tokens < 0:
        raise ValueError(f"total_tokens must be non-negative; got {total_tokens}")
    return total_tokens - total_tokens % page_size


class L3BackupLedger:
    """Which prefixes are durably in L3.

    Entries are keyed by the prefix's last rolling hash, not by ``NodeId``: a
    radix split or merge can retire an id or move page content to another
    node, while the hash names the exact prefix bytes and survives both.

    A prefix enters ``written`` only after a storage ack confirms the full
    requested span. A short or failed ack removes the in-flight mark and
    leaves the prefix retryable. ``written`` is bounded; evicting an old
    entry can cause a redundant write, never a missing one.
    """

    def __init__(self, capacity: int = 1 << 18) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive; got {capacity}")
        self._capacity = capacity
        self._written: "OrderedDict[str, None]" = OrderedDict()
        self._inflight_by_node: dict[int, int] = {}
        self._hash_by_op: dict[int, Optional[str]] = {}

    def is_written(self, last_hash: Optional[str]) -> bool:
        return last_hash is not None and last_hash in self._written

    def is_inflight(self, node_id: int) -> bool:
        return node_id in self._inflight_by_node

    def mark_submitted(
        self, node_id: int, operation_id: int, last_hash: Optional[str]
    ) -> bool:
        """Record a submitted write. Returns False if the node is already in
        flight, so a caller cannot orphan the previous operation id."""
        if node_id in self._inflight_by_node:
            return False
        self._inflight_by_node[node_id] = operation_id
        self._hash_by_op[operation_id] = last_hash
        return True

    def mark_acked(
        self, node_id: int, operation_id: int, *, complete: bool
    ) -> None:
        """Settle one ack. Only a complete ack makes the prefix durable."""
        last_hash = self._hash_by_op.pop(operation_id, None)
        if self._inflight_by_node.get(node_id) == operation_id:
            del self._inflight_by_node[node_id]
        if not complete or last_hash is None:
            return
        self._written[last_hash] = None
        self._written.move_to_end(last_hash)
        while len(self._written) > self._capacity:
            self._written.popitem(last=False)

    def clear(self) -> None:
        self._written.clear()
        self._inflight_by_node.clear()
        self._hash_by_op.clear()

    def __len__(self) -> int:
        return len(self._written)
