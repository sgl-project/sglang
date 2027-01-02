from __future__ import annotations

import heapq
from typing import Callable, Generic, Hashable, Optional, TypeVar

T = TypeVar("T", bound=Hashable)


class LazyEvictionHeap(Generic[T]):
    """A bounded eviction queue with lazy deletion and priority validation.

    Additions and priority increases need no eager heap maintenance. Call
    ``refresh`` after a priority decrease so older versions lose immediately.
    Removed nodes and obsolete versions are discarded when reached.
    """

    def __init__(
        self,
        *,
        priority: Callable[[T], object],
        candidate: Callable[[T], bool],
        active_count: Callable[[], int],
        minimum_compaction_size: int = 1024,
    ):
        self._priority = priority
        self._candidate = candidate
        self._active_count = active_count
        self._minimum_compaction_size = minimum_compaction_size
        self._heap: list[tuple[object, int, T]] = []
        self._entries: dict[T, tuple[object, int, T]] = {}

    def __len__(self) -> int:
        return len(self._heap)

    def clear(self) -> None:
        self._heap.clear()
        self._entries.clear()

    def _push(self, node: T, priority: object, version: int) -> None:
        entry = (priority, version, node)
        self._entries[node] = entry
        heapq.heappush(self._heap, entry)

    def add(self, node: T) -> None:
        if node not in self._entries:
            self._push(node, self._priority(node), 0)

    def refresh(self, node: T) -> None:
        entry = self._entries.get(node)
        if entry is None:
            if self._candidate(node):
                self.add(node)
            return
        self._push(node, self._priority(node), entry[1] + 1)

    def _compact_if_needed(self) -> None:
        if len(self._heap) <= max(
            self._minimum_compaction_size, 2 * self._active_count()
        ):
            return
        self._entries = {
            node: (self._priority(node), 0, node)
            for node in self._entries
            if self._candidate(node)
        }
        self._heap = list(self._entries.values())
        heapq.heapify(self._heap)

    def pop(self) -> Optional[T]:
        self._compact_if_needed()
        while self._heap:
            entry = heapq.heappop(self._heap)
            queued_priority, version, node = entry
            # A reinserted node cannot revive an old tuple with the same version.
            if self._entries.get(node) is not entry:
                continue
            del self._entries[node]
            if not self._candidate(node):
                continue
            current_priority = self._priority(node)
            if queued_priority != current_priority:
                self._push(node, current_priority, version)
                continue
            return node
        return None
