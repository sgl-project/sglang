"""Scheduler-local index of admitted prefill spans, not a KV cache.

A request's prompt KV enters the radix tree only when its prefill result is
processed (`checkpoint_kv_cache`). A request that arrives while a leader with
the same prefix is still on the GPU therefore misses that prefix and computes
it again. The gate defers such a follower for a bounded number of steps so it
can join the batch that already runs its prefix, and promotes it to the front
of the waiting queue once the leader's KV is published.

The gate holds only metadata: keys, entry ids and token positions. It never
inserts into, or reads KV from, the real prefix cache, so an unpublished span
can never be matched or evicted by anyone else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.mem_cache.radix_cache import RadixKey

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req


@dataclass(slots=True, eq=False)
class InflightSpanEntry:
    """A leader whose [0, planned_end) prompt KV is being computed now.

    ``aligned_target`` is ``planned_end`` cut down to the leader's page size,
    the shortest prefix a follower can really hit after publication.
    """

    entry_id: int
    req: Req
    planned_end: int
    aligned_target: int = 0
    nodes: List[InflightTreeNode] = field(default_factory=list)
    _indices: dict[InflightTreeNode, int] = field(default_factory=dict)
    terminal: Optional[InflightTreeNode] = None

    def attach(self, node: InflightTreeNode) -> None:
        node.entries[self.entry_id] = self
        self._indices[node] = len(self.nodes)
        self.nodes.append(node)

    def detach(self, node: InflightTreeNode) -> None:
        del node.entries[self.entry_id]
        index = self._indices.pop(node)
        last = self.nodes.pop()
        if index < len(self.nodes):
            self.nodes[index] = last
            self._indices[last] = index

    def aborted(self) -> bool:
        r = self.req
        return (
            r.is_retracted
            or r.retracted_stain
            or isinstance(r.to_finish, FINISH_ABORT)
            or isinstance(r.finished_reason, FINISH_ABORT)
        )

    def live(self) -> bool:
        """Whether a follower may still gain by waiting for this span.

        Publication is `cache_protected_len`, which only moves when the KV is
        really in the tree; `prefix_len` also advances for a PD prefill whose
        KV is still unpublished.
        """
        r = self.req
        return (
            not self.aborted()
            and r.kv.cache_protected_len < self.aligned_target
            and not (r.finished() and r.kv.is_kv_released)
        )

    def leader_rank(self) -> Tuple[int, int]:
        # The cheapest remaining leader wins: a follower waits for the least
        # work; ties break deterministically on the entry id.
        return max(0, self.planned_end - self.req.kv.cache_protected_len), self.entry_id


class InflightTreeNode:
    __slots__ = ("children", "parent", "key", "entries")

    def __init__(
        self,
        parent: Optional[InflightTreeNode] = None,
        key: Optional[RadixKey] = None,
    ):
        self.children: dict = {}
        self.parent = parent
        self.key = key
        self.entries: dict[int, InflightSpanEntry] = {}


class InflightPrefixTree:
    """A radix trie over in-flight spans; no values, no eviction, no locks."""

    def __init__(self, *, page_size: int, is_eagle: bool) -> None:
        self.page_size = page_size
        self.is_eagle = is_eagle
        self.root = InflightTreeNode()
        self._active_entries: dict[int, InflightSpanEntry] = {}

    def aligned_key(self, raw: RadixKey) -> RadixKey:
        # A private view: setting limit or bigram mode must not mutate a caller's key.
        key = RadixKey(
            raw.token_ids,
            raw.extra_key,
            raw.is_bigram,
            raw.limit,
            raw.cache_salt,
            raw.request_cache_salt,
            raw.media_identity,
        )
        key.maybe_to_bigram_view(self.is_eagle)
        target = len(key) // self.page_size * self.page_size
        # A bigram view of N bigrams needs N + 1 raw tokens to slice.
        key.limit = target + int(key.is_bigram and target > 0)
        return key

    def insert(self, key: RadixKey, entry: InflightSpanEntry) -> int:
        key = self.aligned_key(key)
        node = self.root
        pos = 0
        while pos < len(key):
            slot = key.child_key_at(pos, self.page_size)
            child = node.children.get(slot)
            if child is None:
                child = InflightTreeNode(node, key[pos:])
                node.children[slot] = child
                pos = len(key)
            else:
                edge = child.key
                common = edge.match_at(key, pos, self.page_size)
                if common < len(edge):
                    mid = InflightTreeNode(node, edge[:common])
                    node.children[slot] = mid
                    child.parent = mid
                    child.key = edge[common:]
                    mid.children[child.key.child_key(self.page_size)] = child
                    for old in child.entries.values():
                        old.attach(mid)
                    child = mid
                pos += common
            entry.attach(child)
            node = child
        if pos:
            entry.terminal = node
            entry.aligned_target = pos
            self._active_entries[entry.entry_id] = entry
        return pos

    def match_prefix(self, key: RadixKey) -> Tuple[int, Optional[InflightSpanEntry]]:
        key = self.aligned_key(key)
        node = self.root
        pos = 0
        while pos < len(key):
            child = node.children.get(key.child_key_at(pos, self.page_size))
            if child is None:
                break
            common = child.key.match_at(key, pos, self.page_size)
            pos += common
            node = child
            if common < len(child.key):
                break
        # Preemption in this pass can invalidate a posting since prune(). If
        # the deepest matching edge has no live leader, fail open.
        leader = min(
            (e for e in node.entries.values() if e.live()),
            key=InflightSpanEntry.leader_rank,
            default=None,
        )
        return (pos, leader) if leader is not None else (0, None)

    def remove_entry(self, entry: InflightSpanEntry) -> None:
        for node in entry.nodes:
            del node.entries[entry.entry_id]
        entry.nodes.clear()
        entry._indices.clear()
        self._gc_upward(entry.terminal)
        entry.terminal = None
        del self._active_entries[entry.entry_id]

    def _gc_upward(self, node: InflightTreeNode) -> None:
        while node.parent is not None:
            parent = node.parent
            if not node.entries:
                del parent.children[node.key.child_key(self.page_size)]
            elif len(node.children) == 1:
                child = next(iter(node.children.values()))
                # Child postings are a subset. Equal size means no span ends
                # at node; keep the child so surviving terminal pointers stay valid.
                if len(child.entries) == len(node.entries):
                    edge = node.key
                    parent.children[edge.child_key(self.page_size)] = child
                    raw = edge.token_ids
                    tail = child.key.token_ids
                    raw.extend(tail[1:] if edge.is_bigram else tail)
                    child.key = edge
                    child.parent = parent
                    for survivor in child.entries.values():
                        survivor.detach(node)
            node = parent


class InflightPrefixGate:
    """Defers a follower only when the wait is cheaper than recomputing."""

    def __init__(
        self,
        *,
        page_size: int,
        is_eagle: bool,
        min_saved_tokens_nonempty: int = 128,
        min_saved_tokens_empty: int = 512,
        min_save_ratio: float = 0.25,
        roi_alpha: float = 0.5,
        max_wait_tokens: int = 16384,
        max_defer_steps: int = 4,
        max_defer_rounds: int = 8,
        max_checks_per_step: int = 128,
    ) -> None:
        self.tree = InflightPrefixTree(page_size=page_size, is_eagle=is_eagle)
        self._req_to_entry: dict[str, InflightSpanEntry] = {}
        self._next_id = 0
        # (outcome, saved_tokens, wait_tokens) of the latest should_defer() call.
        # Read by the scheduler for metrics; the gate itself stays metric-free.
        self.last_decision: Tuple[str, int, int] = ("", 0, 0)
        self.stats: dict[str, int] = {}
        self.deferred_tokens = 0
        self.wait_tokens = 0
        self.min_saved_tokens_nonempty = min_saved_tokens_nonempty
        self.min_saved_tokens_empty = min_saved_tokens_empty
        self.min_save_ratio = min_save_ratio
        self.roi_alpha = roi_alpha
        self.max_wait_tokens = max_wait_tokens
        self.max_defer_steps = max_defer_steps
        self.max_defer_rounds = max_defer_rounds
        self.max_checks_per_step = max_checks_per_step

    @staticmethod
    def _is_eligible(req: Req) -> bool:
        # Same token ids with a different KV source must never share a prefix.
        return (
            not req.skip_radix_cache_insert
            and req.multimodal_inputs is None
            and req.input_embeds is None
            and req.positional_embed_overrides is None
            and req.session is None
            and req.session_id is None
            and req.beam_group is None
            and req.bidir_prefix_len < 0
            and not req.is_retracted
            and not req.retracted_stain
            and not req.output_ids
            and len(req.origin_input_ids) >= 2
            and not isinstance(req.to_finish, FINISH_ABORT)
            and not req.finished()
        )

    @staticmethod
    def _key(req: Req, cap: int) -> RadixKey:
        return RadixKey(
            req.full_untruncated_fill_ids,
            req.extra_key,
            limit=cap,
            cache_salt=req.cache_salt,
        )

    def _remove(self, entry: InflightSpanEntry) -> None:
        self.tree.remove_entry(entry)
        if self._req_to_entry.get(entry.req.rid) is entry:
            del self._req_to_entry[entry.req.rid]

    def prune(self) -> set[int]:
        """Retire spans that published their KV or can no longer be waited on.

        A span that published is returned so the caller can promote the
        followers that deferred on it; everything else is dropped silently.
        """
        published = set()
        retired = []
        for entry in self._req_to_entry.values():
            if not entry.live():
                if (
                    not entry.aborted()
                    and entry.req.kv.cache_protected_len >= entry.aligned_target
                ):
                    published.add(entry.entry_id)
                retired.append(entry)
        for entry in retired:
            self._remove(entry)
        return published

    def _decide(self, outcome: str, saved: int = 0, wait: int = 0) -> bool:
        self.stats[outcome] = self.stats.get(outcome, 0) + 1
        if outcome == "defer":
            self.deferred_tokens += saved
            self.wait_tokens += wait
        self.last_decision = (outcome, saved, wait)
        return outcome == "defer"

    def entry_count(self) -> int:
        return len(self._req_to_entry)

    def should_defer(
        self,
        req: Req,
        *,
        can_run_count: int,
        current_step: int,
        check_index: int = 0,
    ) -> bool:
        """Whether to skip admitting ``req`` for this pass.

        Called after ``req.init_next_round_input()`` so the cached length is
        the real match, and before ``PrefillAdder.add_one_req`` so a deferred
        request takes no KV, slot or row.
        """
        if not self._req_to_entry:
            return self._decide("no_entries")
        if check_index >= self.max_checks_per_step:
            return self._decide("scan_cap")
        start = req.inflight_defer_start_step
        if (
            req.inflight_defer_count >= self.max_defer_rounds
            or current_step - (start if start is not None else current_step)
            >= self.max_defer_steps
        ):
            return self._decide("ttl")
        if not self._is_eligible(req):
            return self._decide("ineligible")
        length = len(req.full_untruncated_fill_ids)
        cap = req._compute_max_prefix_len(length)
        matched, entry = self.tree.match_prefix(self._key(req, cap))
        if entry is None:
            return self._decide("no_match")
        cached = req.prefix_len + req.host_hit_length
        storage_start = req.storage_hit_start
        if (
            not req.host_hit_is_storage
            and storage_start is not None
            and storage_start <= cached
        ):
            cached = max(cached, storage_start + req.storage_hit_length)
        cached = min(cached, cap)
        saved = matched - cached
        threshold = (
            self.min_saved_tokens_nonempty
            if can_run_count
            else self.min_saved_tokens_empty
        )
        if saved <= 0:
            return self._decide("saved_le_0", saved)
        if saved < threshold:
            return self._decide("below_min", saved)
        if saved < self.min_save_ratio * max(1, length - cached):
            return self._decide("ratio", saved)
        wait = max(0, entry.planned_end - entry.req.kv.cache_protected_len)
        if wait > self.max_wait_tokens:
            return self._decide("wait", saved, wait)
        if saved < self.roi_alpha * wait:
            return self._decide("roi", saved, wait)
        # Steps are scheduler counters, never wall clock: every TP/CP rank must
        # reach the same verdict.
        if start is None:
            req.inflight_defer_start_step = current_step
        req.inflight_defer_entry_id = entry.entry_id
        req.inflight_defer_count += 1
        return self._decide("defer", saved, wait)

    def admit(self, req: Req) -> None:
        """Register [0, req.extend_end) as in flight; replace an older span."""
        req.clear_inflight_defer()
        if (old := self._req_to_entry.get(req.rid)) is not None:
            self._remove(old)
        if req.extend_end is None or not self._is_eligible(req):
            return
        key = self._key(req, req.extend_end)
        target = len(self.tree.aligned_key(key))
        if target <= req.kv.cache_protected_len:
            return
        entry = InflightSpanEntry(self._next_id, req, req.extend_end, target)
        # The rid and tree id indexes must refer to exactly the same entries.
        if self.tree.insert(key, entry) > 0:
            self._req_to_entry[req.rid] = entry
            self._next_id += 1

    def reset(self) -> None:
        while self._req_to_entry:
            _, entry = self._req_to_entry.popitem()
            self.tree.remove_entry(entry)


def order_promoted(
    waiting: Sequence[Req],
    *,
    priority_sign: int,
    with_priority: bool,
) -> List[Req]:
    """Put requests whose leader just published first within their priority class.

    A stable sort: the policy's own order survives inside each bucket, and a
    user priority always outranks a promotion, so waking a follower cannot
    jump a higher-priority request.
    """
    if not any(r.inflight_resolved_boost for r in waiting):
        return list(waiting)
    return sorted(
        waiting,
        key=lambda r: (
            r.priority * priority_sign if with_priority else 0,
            not r.inflight_resolved_boost,
        ),
    )
