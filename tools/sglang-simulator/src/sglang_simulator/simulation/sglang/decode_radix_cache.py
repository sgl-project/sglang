"""Page-aligned, capacity-bounded decode-side radix cache for PD simulation.

Mirrors SGLang's paged ``RadixCache`` semantics (page-aligned prefix matching
and insertion, prefix tree sharing, and LRU leaf eviction) so PD transfer
planning can skip KV pages already resident on a decode instance when
``disaggregation_decode_enable_radix_cache`` is enabled.
"""

from __future__ import annotations

import heapq
from collections.abc import Mapping, Sequence


def _shared_page_aligned_len(
    a: tuple[int, ...], b: tuple[int, ...], page_size: int
) -> int:
    limit = min(len(a), len(b))
    if page_size == 1:
        i = 0
        while i < limit and a[i] == b[i]:
            i += 1
        return i
    i = 0
    while i + page_size <= limit and a[i : i + page_size] == b[i : i + page_size]:
        i += page_size
    return i


class _RadixNode:
    __slots__ = (
        "children",
        "key",
        "last_access",
        "lock_ref",
        "node_id",
        "parent",
    )

    def __init__(
        self,
        *,
        key: tuple[int, ...] = (),
        parent: _RadixNode | None = None,
        last_access: int = 0,
        lock_ref: int = 0,
        node_id: int = 0,
    ):
        self.key = key
        self.parent = parent
        self.children: dict[tuple[int, ...], _RadixNode] = {}
        self.last_access = last_access
        self.lock_ref = lock_ref
        self.node_id = node_id


class DecodeRadixCache:
    """Bounded, page-aligned prefix tree with LRU leaf eviction.

    Keys are truncated to multiples of ``page_size`` on both match and insert,
    matching SGLang's paged ``RadixCache``: any partial trailing page is not
    retained in the tree and must be transferred fresh.
    """

    def __init__(
        self,
        page_size: int = 1,
        capacity_tokens: int | None = None,
    ):
        if page_size < 1:
            raise ValueError(f"page_size must be >= 1, got {page_size}")
        if capacity_tokens is not None and capacity_tokens < 0:
            raise ValueError(f"capacity_tokens must be >= 0, got {capacity_tokens}")
        self._page_size = int(page_size)
        self._capacity_tokens = (
            None
            if capacity_tokens is None
            else (int(capacity_tokens) // self._page_size) * self._page_size
        )
        self._access_seq = 0
        self._next_node_id = 1
        self._root = _RadixNode(node_id=0)
        self._total_tokens = 0
        self._protected_tokens = 0

    @property
    def page_size(self) -> int:
        return self._page_size

    @property
    def capacity_tokens(self) -> int | None:
        return self._capacity_tokens

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    @property
    def protected_tokens(self) -> int:
        return self._protected_tokens

    @property
    def evictable_tokens(self) -> int:
        return self._total_tokens - self._protected_tokens

    def clear(self) -> None:
        self._root = _RadixNode(node_id=0)
        self._total_tokens = 0
        self._protected_tokens = 0
        self._access_seq = 0
        self._next_node_id = 1

    def _next_access(self) -> int:
        self._access_seq += 1
        return self._access_seq

    def _alloc_node_id(self) -> int:
        nid = self._next_node_id
        self._next_node_id += 1
        return nid

    def _align(self, token_ids: Sequence[int]) -> tuple[int, ...]:
        aligned_len = (len(token_ids) // self._page_size) * self._page_size
        if aligned_len <= 0:
            return ()
        return tuple(token_ids[:aligned_len])

    def _child_key(self, key: tuple[int, ...]) -> tuple[int, ...]:
        return key[: self._page_size]

    def _split_node(self, child: _RadixNode, split_len: int) -> _RadixNode:
        """Split ``child`` at ``split_len`` tokens, preserving access and lock state."""
        parent = child.parent
        assert parent is not None
        prefix_key = child.key[:split_len]
        suffix_key = child.key[split_len:]

        mid = _RadixNode(
            key=prefix_key,
            parent=parent,
            last_access=child.last_access,
            lock_ref=child.lock_ref,
            node_id=self._alloc_node_id(),
        )
        child.key = suffix_key
        child.parent = mid
        mid.children[self._child_key(suffix_key)] = child
        parent.children[self._child_key(prefix_key)] = mid
        return mid

    def _match_node(self, aligned: tuple[int, ...]) -> tuple[int, _RadixNode]:
        """Walk the tree for ``aligned`` tokens, touching matched nodes."""
        if not aligned:
            return 0, self._root
        access = self._next_access()
        node = self._root
        offset = 0
        total = len(aligned)
        while offset < total:
            ckey = aligned[offset : offset + self._page_size]
            child = node.children.get(ckey)
            if child is None:
                break
            shared = _shared_page_aligned_len(
                child.key, aligned[offset:], self._page_size
            )
            if shared == 0:
                break
            if shared < len(child.key):
                child = self._split_node(child, shared)
                child.last_access = access
                offset += shared
                node = child
                break
            child.last_access = access
            offset += shared
            node = child
        return offset, node

    def match_prefix(self, token_ids: Sequence[int]) -> int:
        """Return page-aligned matched prefix length in tokens and refresh LRU."""
        if self._capacity_tokens == 0:
            return 0
        aligned = self._align(token_ids)
        matched, _ = self._match_node(aligned)
        return matched

    def lock(self, node: _RadixNode) -> None:
        """Protect ``node`` and its ancestors from eviction."""
        curr: _RadixNode | None = node
        while curr is not None and curr is not self._root:
            if curr.lock_ref == 0:
                self._protected_tokens += len(curr.key)
            curr.lock_ref += 1
            curr = curr.parent

    def unlock(self, node: _RadixNode) -> None:
        """Release one eviction lock along ``node`` and its ancestors."""
        curr: _RadixNode | None = node
        while curr is not None and curr is not self._root:
            if curr.lock_ref <= 0:
                raise RuntimeError("Cannot unlock radix node with lock_ref == 0")
            curr.lock_ref -= 1
            if curr.lock_ref == 0:
                self._protected_tokens -= len(curr.key)
            curr = curr.parent

    def _collect_evictable_leaves(self) -> list[tuple[int, int, _RadixNode]]:
        leaves: list[tuple[int, int, _RadixNode]] = []
        stack = list(self._root.children.values())
        while stack:
            node = stack.pop()
            if node.children:
                stack.extend(node.children.values())
            elif node.lock_ref == 0:
                leaves.append((node.last_access, node.node_id, node))
        heapq.heapify(leaves)
        return leaves

    def evict(self, num_tokens: int) -> int:
        """Evict least-recently-used unlocked leaves until ``num_tokens`` are freed."""
        if num_tokens <= 0:
            return 0
        heap = self._collect_evictable_leaves()
        evicted = 0
        while evicted < num_tokens and heap:
            _, _, leaf = heapq.heappop(heap)
            parent = leaf.parent
            if parent is None or leaf.children or leaf.lock_ref > 0:
                continue
            del parent.children[self._child_key(leaf.key)]
            leaf.parent = None
            length = len(leaf.key)
            self._total_tokens -= length
            evicted += length
            if (
                parent is not self._root
                and not parent.children
                and parent.lock_ref == 0
            ):
                heapq.heappush(heap, (parent.last_access, parent.node_id, parent))
        return evicted

    def _insert_from(self, node: _RadixNode, suffix: tuple[int, ...]) -> int:
        """Insert ``suffix`` under ``node``, evicting LRU leaves as needed."""
        if not suffix or self._capacity_tokens == 0:
            return 0
        if self._capacity_tokens is not None:
            # Cap single-request insertion so cache size stays bounded even if a
            # prompt exceeds the decode KV capacity.
            max_suffix = self._capacity_tokens - self._protected_tokens
            if max_suffix <= 0:
                return 0
            if len(suffix) > max_suffix:
                suffix = suffix[: (max_suffix // self._page_size) * self._page_size]
                if not suffix:
                    return 0
            overflow = self._total_tokens + len(suffix) - self._capacity_tokens
            if overflow > 0:
                self.evict(overflow)
            available = self._capacity_tokens - self._total_tokens
            if available < len(suffix):
                insertable = (available // self._page_size) * self._page_size
                if insertable <= 0:
                    return 0
                suffix = suffix[:insertable]

        access = self._next_access()
        new_node = _RadixNode(
            key=suffix,
            parent=node,
            last_access=access,
            node_id=self._alloc_node_id(),
        )
        node.children[self._child_key(suffix)] = new_node
        self._total_tokens += len(suffix)
        return len(suffix)

    def insert(self, token_ids: Sequence[int]) -> int:
        """Insert page-aligned ``token_ids`` and return newly cached token count."""
        if self._capacity_tokens == 0:
            return 0
        aligned = self._align(token_ids)
        if not aligned:
            return 0
        matched, node = self._match_node(aligned)
        if matched >= len(aligned):
            return 0
        self.lock(node)
        try:
            return self._insert_from(node, aligned[matched:])
        finally:
            self.unlock(node)

    def match_and_insert(self, token_ids: Sequence[int]) -> int:
        """Match prefix, retain matched pages while inserting suffix, return hit tokens."""
        if self._capacity_tokens == 0:
            return 0
        aligned = self._align(token_ids)
        if not aligned:
            return 0
        matched, node = self._match_node(aligned)
        if matched < len(aligned):
            self.lock(node)
            try:
                self._insert_from(node, aligned[matched:])
            finally:
                self.unlock(node)
        return matched


def compute_decode_prefix_hits(
    requests: Sequence[tuple[str, Sequence[int]]],
    prefill_stats: Mapping[str, dict],
    routes: Mapping[str, tuple[int, int]],
    caches: Sequence[DecodeRadixCache | None],
) -> dict[str, int]:
    """Compute decode-side prefix hits for routed requests in decode-arrival order.

    Only decode instances with an active ``DecodeRadixCache`` (i.e.
    ``disaggregation_decode_enable_radix_cache=True``) are evaluated. Requests
    for each decode instance are ordered by ``(prefill_end, created_time, index)``,
    matching the order in which the decode pass admits them.
    """
    if not any(cache is not None for cache in caches):
        return {}

    per_decode: dict[int, list[tuple[float, float, int, str, Sequence[int]]]] = {}
    for index, (req_id, token_ids) in enumerate(requests):
        route = routes.get(req_id)
        if route is None:
            continue
        _, d_index = route
        if d_index < 0 or d_index >= len(caches) or caches[d_index] is None:
            continue
        stat = prefill_stats.get(req_id)
        if stat is None:
            continue
        input_length = int(stat.get("input_length", len(token_ids)))
        trimmed = token_ids[:input_length] if input_length >= 0 else token_ids
        per_decode.setdefault(d_index, []).append(
            (
                float(stat.get("last_event_time", 0.0)),
                float(stat.get("created_time", 0.0)),
                index,
                req_id,
                trimmed,
            )
        )

    hits: dict[str, int] = {}
    for d_index, entries in per_decode.items():
        cache = caches[d_index]
        assert cache is not None
        entries.sort(key=lambda item: (item[0], item[1], item[2]))
        for _, _, _, req_id, tokens in entries:
            hits[req_id] = cache.match_and_insert(tokens)
    return hits
