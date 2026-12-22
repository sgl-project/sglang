"""Flash-GDSF eviction tracker for hybrid-model recurrent state caches
(``--radix-eviction-policy flash_gdsf``).

Combines unit-eviction orphan-KV reclamation (inspired by FlashStates:
  paper: https://www.alphaxiv.org/abs/2611.flashstate
  code: https://github.com/FutureMLS-Lab/FlashStates
  project page: https://flashstates.ai
) with Greedy-Dual-Size-Frequency (GDSF) checkpoint scoring across L1 (device)
and L2 (host) tiers:

  - Every node tracks whether a live recurrent state exists at or below it
    (``_fgdsf_states_below``) and its cached token depth (``_fgdsf_depth``).
  - Full-attention KV with no live state at or below it cannot serve any
    request; its evictable leaves are queued and reclaimed ahead of live KV on
    both device (L1) and host (L2), with unshared tails evicted before
    previously forked prefixes.
  - Recurrent-state victims on L1 and L2 are selected by live GDSF value:

        H(n) = L_tier + min(freq_cap, init_weight + hits(n) + fork_bonus * forked(n))
                        * (restore_cost(fallback(n), depth(n)) / page_cost) ** alpha

    maintained incrementally via a compact sorted ``_ScoreIndex`` with targeted
    descendant invalidation whenever an ancestor gains or loses a checkpoint.
  - On L2, newly demoted states receive a configurable nursery window
    (``l2_nursery_frac``) so cold-start checkpoints are not immediately churned,
    while redundant unshared single-child interior checkpoints bypass nursery
    protection.
"""

from __future__ import annotations

import bisect
import heapq
import itertools
from operator import attrgetter
from typing import TYPE_CHECKING, Optional

from sglang.srt.mem_cache.evict_policy import FlashGDSFStrategy
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
        UnifiedTreeCore,
        UnifiedTreeNode,
    )

# Queue entries kept beyond twice the evictable leaves before a rebuild.
_QUEUE_SLACK = 64
_HOST_ORDER = attrgetter("_fgdsf_host_enter_seq")
_DEVICE_ORDER = attrgetter("last_access_time")


class _ScoreIndex:
    """Sorted index of active Mamba LRU members, refreshed lazily on score changes.

    Owns only node IDs; lock counts, exclusions, and access times are read live.
    A sorted list keeps updates O(log N) for typical Mamba pools (tens to a few
    thousand slots) and avoids stale heap accumulation.
    """

    __slots__ = ("keys", "host", "serial", "arrivals", "newest", "ordered", "dirty")

    def __init__(self, host: bool = False):
        self.keys: dict[int, tuple[float, int]] = {}
        self.host = host
        self.serial = itertools.count()
        self.arrivals: dict[int, tuple[Optional[int], int, int]] = {}
        self.newest: list[tuple[int, int, int]] = []
        self.ordered: list[tuple[float, int]] = []
        self.dirty: set[int] = set()

    def add(self, nid: int) -> None:
        self.dirty.add(nid)
        if self.host:
            # The serial preserves insertion order for equal enter sequences.
            self.arrivals[nid] = (None, next(self.serial), nid)

    def remove(self, nid: int) -> None:
        self.dirty.discard(nid)
        if self.host:
            entry = self.arrivals.pop(nid)
            if entry[0] is not None:
                self.newest.pop(bisect.bisect_left(self.newest, entry))
        key = self.keys.pop(nid, None)
        if key is not None:
            self.ordered.pop(bisect.bisect_left(self.ordered, key))

    def invalidate(self, nid: int) -> None:
        if nid in self.keys:
            self.dirty.add(nid)

    def refresh(
        self,
        cache: dict[int, UnifiedTreeNode],
        tracker: FlashGDSFTracker,
        host: bool,
    ) -> None:
        # Refresh all dirty keys before selecting: inserting a shallower state
        # can lower a descendant's score even far from the current minimum.
        while self.dirty:
            nid = self.dirty.pop()
            node = cache[nid]
            if self.host:
                entry = self.arrivals[nid]
                neg_seq = -node._fgdsf_host_enter_seq
                if entry[0] != neg_seq:
                    if entry[0] is not None:
                        self.newest.pop(bisect.bisect_left(self.newest, entry))
                    entry = (neg_seq, entry[1], nid)
                    self.arrivals[nid] = entry
                    bisect.insort(self.newest, entry)
            score = node._fgdsf_live_l2 if host else node._fgdsf_live_l1
            if score is None:
                score = tracker._live_score_mamba(node, host=host)
            key = (score, nid)
            old = self.keys.get(nid)
            if old == key:
                continue
            if old is not None:
                self.ordered.pop(bisect.bisect_left(self.ordered, old))
            bisect.insort(self.ordered, key)
            self.keys[nid] = key

    def minimum(
        self,
        cache: dict[int, UnifiedTreeNode],
        host: bool,
        exclude: Optional[set[UnifiedTreeNode]],
        nursery: Optional[set[UnifiedTreeNode]] = None,
    ) -> tuple[Optional[UnifiedTreeNode], Optional[float]]:
        best: Optional[UnifiedTreeNode] = None
        best_score: Optional[float] = None
        ct = ComponentType.MAMBA
        for score, nid in self.ordered:
            if best is not None and score > best_score:
                break
            node = cache[nid]
            cd = node.component_data[ct]
            if (cd.host_lock_ref if host else cd.lock_ref) > 0:
                continue
            if (exclude and node in exclude) or (nursery and node in nursery):
                continue
            # Equal scores are already ordered by node ID; only earlier access wins.
            if best is None or node.last_access_time < best.last_access_time:
                best, best_score = node, score
        return best, best_score


class FlashGDSFTracker:
    """Tracks live recurrent-state coverage, dead-KV leaves, and L1/L2 GDSF
    eviction indexes for ``UnifiedTreeCore``."""

    def __init__(self, core: UnifiedTreeCore, strategy: FlashGDSFStrategy):
        self.core = core
        assert ComponentType.MAMBA in core.component_types, (
            "FlashGDSFTracker requires a hybrid model with ComponentType.MAMBA"
        )
        self.state_component = ComponentType.MAMBA
        self.strategy = strategy

        # Dead orphan-KV leaf priority queue: (fork_rank, last_access, seq, node).
        self._dead: list[tuple[int, float, int, UnifiedTreeNode]] = []
        self._dead_entry: dict[UnifiedTreeNode, tuple[int, float, int]] = {}
        self._seq = itertools.count()

        self._l1_clock: float = 0.0
        self._l2_clock: float = 0.0
        self._enter_seq = itertools.count(1)
        self._page_cost: float = max(
            1e-12, strategy.restore_cost(0, max(1, core.page_size))
        )
        self._indexes: Optional[tuple[_ScoreIndex, _ScoreIndex]] = None

    def bind_lrus(self, device, host) -> None:
        """Bind incremental score indexes to freshly created Mamba LRU lists."""
        self._indexes = (_ScoreIndex(host=False), _ScoreIndex(host=True))
        device._score_index, host._score_index = self._indexes

    def reset(self) -> None:
        self._indexes = None
        self._dead.clear()
        self._dead_entry.clear()
        self._l1_clock = 0.0
        self._l2_clock = 0.0

    # ---- Subtree state coverage ----

    def holds(self, node: UnifiedTreeNode) -> bool:
        """Whether ``node`` holds a live recurrent state (device, or host under HiCache)."""
        data = node.component_data[self.state_component]
        return data.value is not None or (
            self.core.enable_hicache and data.host_value is not None
        )

    @staticmethod
    def subtree_holds(node: UnifiedTreeNode) -> bool:
        """Whether any live recurrent state exists at or below ``node``."""
        return node._fgdsf_states_below > 0

    @staticmethod
    def branches(node: UnifiedTreeNode) -> int:
        """Number of children of ``node`` whose subtrees hold a live state."""
        return node._fgdsf_state_branches

    def state_changed(self, node: UnifiedTreeNode) -> None:
        """Update subtree state counters and invalidate descendant fallback costs."""
        # A host-backed node can gain/lose its device state without changing
        # holds(); L1 descendants still need to see the updated fallback depth.
        if node.children:
            self._invalidate_descendants(node)
        holds = self.holds(node)
        if holds != node._fgdsf_holds_state:
            node._fgdsf_holds_state = holds
            self._add(node, 1 if holds else -1)

    def _invalidate_scores(
        self, node: UnifiedTreeNode, *, device_only: bool = False
    ) -> None:
        node._fgdsf_live_l1 = None
        if not device_only:
            node._fgdsf_live_l2 = None
        if self._indexes is not None:
            self._indexes[0].invalidate(node.id)
            if not device_only:
                self._indexes[1].invalidate(node.id)

    def _invalidate_descendants(self, node: UnifiedTreeNode) -> None:
        """Invalidate L1/L2 cached scores down to and including the nearest device state.

        Below a device state both tiers already have a nearer fallback checkpoint.
        A host-only state does not stop the walk because L1 ignores host states.
        """
        pending = list(node.children.values())
        ct = self.state_component
        while pending:
            child = pending.pop()
            self._invalidate_scores(child)
            if child.children and child.component_data[ct].value is None:
                pending.extend(child.children.values())

    @staticmethod
    def split(new_parent: UnifiedTreeNode, child: UnifiedTreeNode) -> None:
        """Preserve token depth and state counts across an edge split."""
        new_parent._fgdsf_depth = new_parent.parent._fgdsf_depth + len(new_parent.key)
        new_parent._fgdsf_states_below = child._fgdsf_states_below
        new_parent._fgdsf_state_branches = int(child._fgdsf_states_below > 0)

    def _add(self, node: UnifiedTreeNode, delta: int) -> None:
        cur = node
        while cur is not None:
            before = cur._fgdsf_states_below
            cur._fgdsf_states_below = before + delta
            if (
                self.core.enable_hicache
                and before > 0
                and cur._fgdsf_states_below == 0
                and cur in self.core.evictable_device_leaves
            ):
                # A leaf that became evictable while a state existed below it
                # missed queuing earlier; its device KV is now unserved.
                self.evictable_leaf(cur)
            parent = cur.parent
            if parent is not None and (before > 0) != (cur._fgdsf_states_below > 0):
                parent._fgdsf_state_branches += 1 if before == 0 else -1
            cur = parent

    def check(self, report) -> None:
        """Verify depth, subtree state counters, and dead-leaf queue invariants."""
        order = [self.core.root_node]
        for cur in order:
            order.extend(cur.children.values())
        below: dict[UnifiedTreeNode, int] = {}
        for node in reversed(order):
            if node is not self.core.root_node:
                depth = node.parent._fgdsf_depth + len(node.key)
                if node._fgdsf_depth != depth:
                    report(
                        f"[FlashGDSF] node {node.id} depth {node._fgdsf_depth} != {depth}"
                    )
            holds = self.holds(node)
            counts = [below[child] for child in node.children.values()]
            below[node] = int(holds) + sum(counts)
            expected = (holds, below[node], sum(1 for n in counts if n))
            found = (
                node._fgdsf_holds_state,
                node._fgdsf_states_below,
                node._fgdsf_state_branches,
            )
            if found != expected:
                report(
                    f"[FlashGDSF] node {node.id} counts {found} != recount {expected}"
                )
        for node in self.core.evictable_device_leaves:
            if self._eligible(node) and node not in self._dead_entry:
                report(
                    f"[FlashGDSF] node {node.id}: unserved KV leaf is not queued"
                )

    # ---- Dead orphan-KV leaf queue ----

    def _eligible(self, node: UnifiedTreeNode) -> bool:
        return not self.subtree_holds(node) and (
            not self.core.enable_hicache
            or self.core.can_reclaim_unit_device_leaf(node)
        )

    @staticmethod
    def _dead_fork_rank(node: UnifiedTreeNode) -> int:
        return 1 if node._fgdsf_ever_forked else 0

    def host_kv_eviction_tier(self, node: UnifiedTreeNode) -> int:
        """Priority tier for L2 Full KV leaf eviction:
        0: unserved unshared leaf (evict first)
        1: unserved previously forked leaf
        2: live leaf served by a state at or below it (protect most)
        """
        if self.subtree_holds(node):
            return 2
        return 1 if node._fgdsf_ever_forked else 0

    def evictable_leaf(self, node: UnifiedTreeNode) -> None:
        """Queue an evictable device leaf if no live state serves its KV."""
        if not self._eligible(node):
            return
        accessed = node.last_access_time
        frank = self._dead_fork_rank(node)
        entry = self._dead_entry.get(node)
        if entry is not None and entry[0] == frank and entry[1] == accessed:
            return
        seq = next(self._seq)
        self._dead_entry[node] = (frank, accessed, seq)
        heapq.heappush(self._dead, (frank, accessed, seq, node))
        if (
            len(self._dead)
            > 2 * len(self.core.evictable_device_leaves) + _QUEUE_SLACK
        ):
            self._requeue()

    def _requeue(self) -> None:
        self._dead_entry = {}
        self._dead = []
        for node in self.core.evictable_device_leaves:
            if self._eligible(node):
                seq = next(self._seq)
                frank = self._dead_fork_rank(node)
                self._dead_entry[node] = (frank, node.last_access_time, seq)
                self._dead.append((frank, node.last_access_time, seq, node))
        heapq.heapify(self._dead)

    def next_dead_leaf(self) -> Optional[UnifiedTreeNode]:
        """Pop the coldest unserved evictable device leaf (unshared tails first)."""
        heap, entries = self._dead, self._dead_entry
        leaves = self.core.evictable_device_leaves
        while heap:
            frank, accessed, seq, node = heap[0]
            entry = entries.get(node)
            if entry is None or entry[2] != seq:
                heapq.heappop(heap)
            elif node not in leaves or not self._eligible(node):
                heapq.heappop(heap)
                del entries[node]
            elif (
                node.last_access_time != accessed
                or self._dead_fork_rank(node) != frank
            ):
                seq = next(self._seq)
                new_frank = self._dead_fork_rank(node)
                entries[node] = (new_frank, node.last_access_time, seq)
                heapq.heapreplace(
                    heap, (new_frank, node.last_access_time, seq, node)
                )
            else:
                heapq.heappop(heap)
                del entries[node]
                return node
        return None

    # ---- Flash-GDSF checkpoint scoring (L1 + L2) ----

    def _fallback_rebuild_cost(
        self, node: UnifiedTreeNode, *, host: bool
    ) -> float:
        """Normalized prefill rebuild cost from nearest shallower live state."""
        ct = self.state_component
        root = self.core.root_node
        fallback = 0
        cur = node.parent
        while cur is not None and cur is not root:
            cd = cur.component_data[ct]
            if cd.value is not None or (host and cd.host_value is not None):
                fallback = cur._fgdsf_depth
                break
            cur = cur.parent
        cost_pages = max(
            1e-6,
            self.strategy.restore_cost(fallback, node._fgdsf_depth) / self._page_cost,
        )
        alpha = self.strategy.alpha_l2 if host else self.strategy.alpha_l1
        if alpha == 0.0:
            return 1.0
        if alpha == 1.0:
            return cost_pages
        return cost_pages**alpha

    def _unit_freq(self, node: UnifiedTreeNode) -> float:
        s = self.strategy
        f = s.init_weight + node._fgdsf_mamba_hits
        if node._fgdsf_ever_forked or len(node.children) > 1:
            f += s.fork_bonus
        return min(s.freq_cap, f)

    def _live_score_mamba(
        self, node: UnifiedTreeNode, *, host: bool
    ) -> float:
        stamp = node._fgdsf_stamp_l2 if host else node._fgdsf_stamp_l1
        score = stamp + self._unit_freq(node) * self._fallback_rebuild_cost(
            node, host=host
        )
        if host:
            node._fgdsf_live_l2 = score
        else:
            node._fgdsf_live_l1 = score
        return score

    def on_mamba_insert(
        self, node: UnifiedTreeNode, *, reused_prefix: bool = False
    ) -> None:
        self._invalidate_scores(node)
        if len(node.children) > 1:
            node._fgdsf_ever_forked = True
        if reused_prefix:
            if len(node.children) >= 1:
                node._fgdsf_ever_forked = True
            if node._fgdsf_mamba_hits == 0:
                node._fgdsf_mamba_hits = 1
        node._fgdsf_stamp_l1 = self._l1_clock

    def on_mamba_hit(self, node: UnifiedTreeNode) -> None:
        self._invalidate_scores(node)
        node._fgdsf_mamba_hits += 1
        if len(node.children) > 1:
            node._fgdsf_ever_forked = True
        cd = node.component_data[self.state_component]
        if cd.value is not None:
            node._fgdsf_stamp_l1 = self._l1_clock
        if self.core.enable_hicache and cd.host_value is not None:
            node._fgdsf_stamp_l2 = self._l2_clock

    def on_mamba_release(self, node: UnifiedTreeNode) -> None:
        """Restamp a device state at the L1 watermark when its last request releases it."""
        self._invalidate_scores(node, device_only=True)
        node._fgdsf_stamp_l1 = self._l1_clock

    def on_mamba_host_enter(self, node: UnifiedTreeNode) -> None:
        self._invalidate_scores(node)
        if len(node.children) > 1:
            node._fgdsf_ever_forked = True
        node._fgdsf_host_enter_seq = next(self._enter_seq)
        node._fgdsf_stamp_l2 = self._l2_clock

    def on_node_forked(self, node: UnifiedTreeNode) -> None:
        if node is self.core.root_node or node._fgdsf_ever_forked:
            return
        self._invalidate_scores(node)
        node._fgdsf_ever_forked = True

    @staticmethod
    def _is_redundant_chunk_interior(node: UnifiedTreeNode) -> bool:
        """Unshared single-child interior checkpoint with another live state below it."""
        return (
            len(node.children) == 1
            and node._fgdsf_mamba_hits == 0
            and not node._fgdsf_ever_forked
            and node._fgdsf_states_below > int(node._fgdsf_holds_state)
        )

    def _indexed_victim(
        self,
        index: _ScoreIndex,
        cache: dict[int, UnifiedTreeNode],
        host: bool,
        exclude: Optional[set[UnifiedTreeNode]],
        frac: float,
    ) -> tuple[Optional[UnifiedTreeNode], Optional[float]]:
        index.refresh(cache, self, host)
        best, score = index.minimum(cache, host, exclude)
        if (
            best is None
            or not (0.0 < frac < 1.0)
            or self._is_redundant_chunk_interior(best)
        ):
            return best, score

        # Upper bound on the nursery window size; if best is outside it, no
        # exact unlocked count is needed.
        limit = int(len(cache) * frac)
        if not limit:
            return best, score
        window: list[UnifiedTreeNode] = []
        ct = self.state_component
        for _, _, nid in index.newest:
            node = cache[nid]
            if node.component_data[ct].host_lock_ref > 0 or (
                exclude and node in exclude
            ):
                continue
            if not self._is_redundant_chunk_interior(node):
                window.append(node)
                if len(window) == limit:
                    break
        if best not in window:
            return best, score
        count = len(cache) - sum(
            1 for n in cache.values() if n.component_data[ct].host_lock_ref > 0
        )
        if exclude:
            count -= sum(
                1
                for n in exclude
                if cache.get(n.id) is n
                and n.component_data[ct].host_lock_ref <= 0
            )
        protected = set(window[: int(count * frac)])
        if best not in protected:
            return best, score
        return index.minimum(cache, host, exclude, protected)

    def pick_mamba_victim(
        self,
        lru,
        *,
        host: bool,
        exclude: Optional[set[UnifiedTreeNode]] = None,
    ) -> Optional[UnifiedTreeNode]:
        ct = self.state_component
        frac = self.strategy.l2_nursery_frac if host else self.strategy.l1_nursery_frac
        if (
            self._indexes is not None
            and (host or frac == 0.0)
            and self._indexes[host] is getattr(lru, "_score_index", None)
        ):
            best, score = self._indexed_victim(
                self._indexes[host], lru.cache, host, exclude, frac
            )
            if best is not None:
                self._advance_clock(host, score)
            return best

        pool = lru.cache.values()
        if host:
            candidates = [
                n for n in pool if n.component_data[ct].host_lock_ref <= 0
            ]
        else:
            candidates = [
                n for n in pool if n.component_data[ct].lock_ref <= 0
            ]
        if exclude:
            candidates = [n for n in candidates if n not in exclude]
        if not candidates:
            return None

        win = int(len(candidates) * frac) if frac > 0.0 else 0
        if 0 < win < len(candidates):
            order = _HOST_ORDER if host else _DEVICE_ORDER
            newest = sorted(candidates, key=order, reverse=True)
            nursery = set(
                itertools.islice(
                    itertools.filterfalse(self._is_redundant_chunk_interior, newest),
                    win,
                )
            )
            outside = [n for n in candidates if n not in nursery]
            candidates = outside or candidates

        best_node: Optional[UnifiedTreeNode] = None
        best_score: float = 0.0
        for node in candidates:
            score = node._fgdsf_live_l2 if host else node._fgdsf_live_l1
            if score is None:
                score = self._live_score_mamba(node, host=host)
            if (
                best_node is None
                or score < best_score
                or (
                    score == best_score
                    and (node.last_access_time, node.id)
                    < (best_node.last_access_time, best_node.id)
                )
            ):
                best_node = node
                best_score = score
        if best_node is not None:
            self._advance_clock(host, best_score)
        return best_node

    def _advance_clock(self, host: bool, score: float) -> None:
        if host:
            self._l2_clock = max(self._l2_clock, score)
        else:
            self._l1_clock = max(self._l1_clock, score)
