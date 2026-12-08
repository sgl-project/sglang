"""A radix tree of the waiting queue, for ``--schedule-policy`` ``peek-lpm``
and ``peek``.

Requests are inserted when they join the queue and removed when they leave.
One co-walk of this tree with a native mirror of the KV cache tree (kept in
sync through ``UnifiedTreeCore.structure_observer``) gives every waiting
request's cache hit, comparing each shared prefix once, not once per request.

Scope: a page_size 1, FULL-attention cache on the Python tree core -- device
(L1) and a HiCache host tier (L2), which is also where a HiCache storage
backend's prefetches land -- and requests without a cache namespace; checked in
``attach_cache`` (once) and ``walkable`` (each pass). A cache linker that probes
the store per match (direct L3) makes a pass lpm's. Outside the scope both are
lpm.

``peek`` also reads the tree's shared-prefix clusters (``cluster_order``).

Needs the optional ``peek-kv`` package: ``pip install "sglang[peek]"``.

Reference: PEEK (Xie et al., 2026), https://github.com/xiexbing/peek
"""

from __future__ import annotations

import logging
from array import array
from importlib import metadata
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set, Tuple

from sglang.srt.environ import envs

try:
    from peek_kv._core import CacheMirror as _CacheMirror
    from peek_kv._core import PendingTree as _PendingTree
except ImportError:  # pragma: no cover - peek-kv is an optional extra
    _CacheMirror = _PendingTree = None

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

logger = logging.getLogger(__name__)


class PendingQueueTree:
    """The waiting queue as a radix tree, synced by diffing queue membership.

    Diffing covers every path that changes the queue (arrival, admission, abort,
    retraction) without hooking any of them.
    """

    def __init__(self, needs_cluster_order: bool = False) -> None:
        if _PendingTree is None:
            raise ImportError(
                "--schedule-policy peek-lpm and peek require the "
                "'peek-kv' package; "
                'install it with `pip install "sglang[peek]"`.'
            )
        # peek needs peek-kv>=0.4.1 (aged_first, aged_lead and the led index):
        # fail at startup, not mid-run.
        if needs_cluster_order and _peek_kv_version() < (0, 4, 1):
            raise ImportError(
                "--schedule-policy peek requires peek-kv>=0.4.1; "
                'upgrade it with `pip install -U "sglang[peek]"`.'
            )
        self.tree = _PendingTree()
        self._rid_to_int: Dict[str, int] = {}
        self._next_int = 0
        # rid -> (req, len(origin_input_ids), len(output_ids)) at insert (see
        # sync).
        self._held: Dict[str, Tuple[Req, int, int]] = {}
        # Held requests the walk cannot rank (see Scope).
        self._unwalkable: Set[str] = set()
        self._tree_cache: Optional[BasePrefixCache] = None
        self._mirror: Optional[_CacheMirrorObserver] = None
        self._walk_memo: Tuple[Optional[Tuple[int, int]], Dict[int, int]] = (None, {})
        self._logged_break: Optional[str] = None

    def sync(self, waiting_queue: List[Req]) -> None:
        # Keyed by (rid, request object, prompt length, output length): a
        # retracted request can return with more output before any pass saw it
        # leave (the scheduler skips an empty queue), an abort shrinks a queued
        # request's prompt in place, and a finished request's rid can be reused
        # by a new request. Req compares by identity. A same-length in-place
        # prompt rewrite would go undetected, here and by cluster_order's length
        # check; no caller makes one.
        current = {
            r.rid: (r, len(r.origin_input_ids), len(r.output_ids))
            for r in waiting_queue
        }
        held = self._held
        if current == held:
            return
        to_int = self._rid_to_int
        for rid, n in held.items():
            if current.get(rid) != n:
                self.tree.discard(to_int.pop(rid))
                self._unwalkable.discard(rid)
        for r in waiting_queue:
            if r.rid not in to_int:
                self._insert(r)
        self._held = current

    def _insert(self, req: Req) -> None:
        rid_int = self._next_int
        self._next_int += 1
        self._rid_to_int[req.rid] = rid_int
        # Fixed while the request waits, so checked once, here.
        if (
            req.extra_key is not None
            or req.cache_salt is not None
            or req.positional_embed_overrides is not None
            or req.is_dllm()
            # A streaming-session turn matches its slot's KV, outside the tree.
            or (req.session is not None and req.session.streaming)
            # Media-prefix keys match up to the first differing media item,
            # which token ids alone do not show.
            or req.media_prefix_identity.boundaries
        ):
            self._unwalkable.add(req.rid)
        origin, output = req.origin_input_ids, req.output_ids
        try:
            if (
                type(origin) is array
                and origin.typecode == "q"
                and (not output or (type(output) is array and output.typecode == "q"))
            ):
                # Pass the int64 buffers as bytes: one copy, no Python list.
                self.tree.insert_i64_bytes(
                    rid_int, origin.tobytes(), output.tobytes() if output else b""
                )
            else:
                self.tree.insert(rid_int, list(origin) + list(output or ()))
        except (ValueError, OverflowError, TypeError):
            # A token id outside [0, 2^32): rank this request as lpm does.
            self._unwalkable.add(req.rid)

    # ---- Scope of the walk ----------------------------------------------
    # The walk equals per-request matching only where the mirror models the
    # cache exactly. Checked:
    #   once (attach_cache): UnifiedRadixCache on the Python UnifiedTreeCore,
    #     page_size 1, FULL attention only, no EAGLE, no session cache, no
    #     cache linker probing the store per match. Otherwise peek-lpm is lpm.
    #   each pass (walkable): mirror intact, no cache linker probing the store
    #     per match (one can attach at runtime), no Unlimited-OCR document
    #     reuse, SGLANG_RADIX_FORCE_MISS off, and no waiting request with
    #     extra_key, cache_salt, positional overrides, dLLM or a streaming
    #     session (its turns match the session slot's KV). Otherwise the pass is
    #     lpm's, cutoff included.

    def attach_cache(self, tree_cache: BasePrefixCache) -> Optional[str]:
        """Start mirroring ``tree_cache``. Returns why it is outside the walk's
        scope, or None. Device and a HiCache host tier are in scope, with or
        without a storage backend behind the host tier."""
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
            UnifiedTreeCore,
        )
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        if not isinstance(tree_cache, UnifiedRadixCache):
            return f"{type(tree_cache).__name__} is not a unified radix cache"
        if tree_cache.probes_external_store():
            # Every pass would be lpm's (walkable); keep no tree to sync.
            return "a cache linker probes the store per match"
        core = tree_cache.tree_core
        if not isinstance(core, UnifiedTreeCore):
            return (
                f"the {type(core).__name__} tree core cannot be mirrored; "
                "use the Python tree core "
                "(SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python)"
            )
        if core.page_size != 1:
            return f"page_size={core.page_size}"
        if core.component_types != (ComponentType.FULL,):
            return "the cache holds components beyond FULL attention"
        if core.is_eagle:
            return "EAGLE bigram keys"
        # A HiCache host tier is in scope. The mirror copies tree structure, and
        # a node stays in the tree while resident on device *or* host (dropped,
        # via on_remove, only once dead), so the co-walk's shared-prefix length
        # equals matching's device_prefix_len + host_hit_length -- lpm's
        # num_matched_prefix_tokens. A HiCache storage backend does not change
        # that: its prefetches land as host nodes (insert_host -> on_add), and
        # ranking's match never reads storage directly. A cache linker that
        # probes the store per match extends a request's hit past the tree, so
        # walkable makes such passes lpm's.
        if tree_cache.enable_session_radix_cache:
            return "session radix cache"
        if getattr(tree_cache, "_enable_media_prefix", False):
            # Keys carry media identities that token ids alone do not show.
            return "media-prefix cache keys"
        if core.structure_observer is not None:
            # One observer per tree: replacing it would leave the first stale.
            return "the cache tree already has a structure observer"
        self._tree_cache = tree_cache
        self._mirror = _CacheMirrorObserver(core)
        core.structure_observer = self._mirror
        return None

    def walkable(self) -> bool:
        """Whether the walk may rank the held queue (see Scope). O(1)."""
        mirror = self._mirror
        if mirror is None:
            return False
        broken = mirror.broken()
        if broken != self._logged_break:
            if broken is not None:
                logger.warning(
                    "pending tree: cache mirror out of sync (%s); ranking as lpm "
                    "until the cache is reset",
                    broken,
                )
            else:
                logger.info("peek-lpm: cache mirror back in sync; walking again")
            self._logged_break = broken
        if broken is not None:
            return False
        return not (
            self._unwalkable
            or self._tree_cache.probes_external_store()
            # Unlimited-OCR document reuse matches outside the tree.
            or self._tree_cache.session.uocr_doc_reuse is not None
            or envs.SGLANG_RADIX_FORCE_MISS.get()
        )

    def resident_hits(self, waiting_queue: List[Req]) -> Optional[List[int]]:
        """Each request's resident prefix length, in queue order, from one
        co-walk of the pending tree and the cache mirror. The mirror spans every
        node resident on device or (under HiCache) host, so this equals
        matching's ``device_prefix_len + host_hit_length`` -- lpm's
        ``num_matched_prefix_tokens`` before its cap. Syncs the tree first; None
        if not walkable."""
        self.sync(waiting_queue)
        if not self.walkable():
            return None
        return self.walk(waiting_queue)

    def device_prefix_reader(self, limit: int) -> Callable[[Req], int]:
        """A reader of each request's device-resident prefix, up to ``limit``
        tokens, for one pass: matching's ``device_prefix_len``, which lpm's
        in-batch check reads and the walk's hit does not separate from host
        hits. Requests sharing their first ``limit`` tokens share the answer,
        so the cache tree is walked once per distinct head. Use it within one
        pass only: moving a prefix between device and host leaves the tree's
        structure, and so the mirror's version, unchanged."""
        memo: Dict[Any, int] = {}

        def read(req: Req) -> int:
            head = req.origin_input_ids[:limit]
            if len(head) < limit:
                head = head + req.output_ids[: limit - len(head)]
            key = head.tobytes() if isinstance(head, array) else tuple(head)
            found = memo.get(key)
            if found is None:
                found = memo[key] = self._device_prefix_len(req, head)
            return found

        return read

    def _device_prefix_len(self, req: Req, head) -> int:
        # Read-only: unlike a match it neither splits nor touches nodes. Device
        # residency is prefix-closed (a node loses its device copy only after
        # its children), so the walk stops at the first node not on device.
        from sglang.srt.mem_cache.radix_cache import RadixKey

        key = RadixKey.from_req(req, head)
        node, matched = self._tree_cache.tree_core.root_node, 0
        while matched < len(key):
            child = node.children.get(key.child_key_at(matched, 1))
            if child is None or child.evicted:
                break
            step = child.key.match_at(key, matched, page_size=1)
            matched += step
            if step < len(child.key):
                break
            node = child
        return matched

    def has_host_tier(self) -> bool:
        return bool(getattr(self._tree_cache.tree_core, "enable_hicache", False))

    def walk(self, waiting_queue: List[Req]) -> List[int]:
        """The co-walk's resident-prefix hits, in queue order. Assumes ``sync``
        has run this pass and ``walkable`` is True: the caller checks the cutoff
        in between, so an oversized queue skips the walk (its order is unused)."""
        mirror = self._mirror
        key = (self.tree.version(), mirror.version())
        memo_key, hits = self._walk_memo
        if memo_key != key:
            hits = self.tree.compute_main_hits_mirror(mirror.mirror)
            self._walk_memo = (key, hits)
        get, to_int = hits.get, self._rid_to_int
        return [get(to_int[r.rid], 0) for r in waiting_queue]

    def cluster_order(
        self,
        waiting_queue: List[Req],
        resident_hits: List[int],
        tok_lens: List[int],
        arrival: List[float],
        now: float,
        *,
        check_threshold: int,
        deprioritize_threshold: int,
        fairness_share: float,
        age_budget_s: float,
        min_cluster_depth: int,
        aged_lead: bool = False,
    ) -> Optional[Tuple[List[int], float, Optional[int]]]:
        """(admission order as queue indices, next pass's lane share, the queue
        index the lead moved to position 0 or None), or None if a request's
        tokens are stale. ``arrival``/``now`` in seconds."""
        to_int = self._rid_to_int
        out = self.tree.clpm_order(
            rids=[to_int[r.rid] for r in waiting_queue],
            main_hits=resident_hits,
            tok_lens=tok_lens,
            arrival=arrival,
            has_arrival=True,
            now=now,
            check_threshold=check_threshold,
            deprioritize_threshold=deprioritize_threshold,
            age_alpha=0.0,  # no cache-hit aging
            big_lane_share=1.0 - fairness_share,  # recomputed by the dynamic lane
            group_major=True,  # clusters contiguous within the cluster lane
            dynamic_lane=True,
            slo_budget_s=age_budget_s,
            prev_b=fairness_share,
            min_cluster_depth=min_cluster_depth,
            # A request outside any cluster waiting past the age budget leads
            # the fairness lane by arrival, whatever its section, so a cold
            # request cannot wait behind a stream of newer warm ones
            # indefinitely. A clustered request is admitted with its cluster.
            aged_first=True,
            # The policy's fairness credit is due: the oldest aged request goes
            # first, so the lane's share holds across passes.
            aged_lead=aged_lead,
        )
        if out is None:
            return None
        order, _, lane = out[:3]
        led = out[3] if aged_lead else None
        # lane[5]: smoothed_b, the next pass's share.
        return order, (lane[5] if lane is not None else fairness_share), led


def _peek_kv_version() -> Tuple[int, ...]:
    try:
        version = metadata.version("peek-kv")
    except metadata.PackageNotFoundError:
        return (0,)
    parts = []
    for part in version.split(".")[:3]:
        digits = "".join(c for c in part if c.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _namespaced(key: Any) -> bool:
    return key.extra_key is not None or key.cache_salt is not None


class _CacheMirrorObserver:
    """Native copy of a UnifiedTreeCore's token structure (TreeStructureObserver).

    Skips namespaced keys (LoRA ``extra_key``, ``cache_salt``): their subtrees
    never hold an unnamespaced prefix, so the copy stays exact for the requests
    the walk ranks. A key it cannot represent marks it broken (passes are lpm's).
    """

    def __init__(self, core: Any) -> None:
        self.mirror = _CacheMirror(int(core.root_node.id))
        stack = [core.root_node]
        while stack:
            node = stack.pop()
            for child in node.children.values():
                self.on_add(node, child)
                stack.append(child)

    def broken(self) -> Optional[str]:
        return self.mirror.broken()

    def version(self) -> int:
        return self.mirror.version()

    def on_add(self, parent: Any, node: Any) -> None:
        key = node.key
        if _namespaced(key):
            return
        if key.is_bigram or key.limit is not None:
            self.mirror.mark_broken(f"unmirrorable key at node {node.id}")
            return
        tokens = key.token_ids
        if type(tokens) is array and tokens.typecode == "q":
            self.mirror.add(int(parent.id), int(node.id), tokens.tobytes())
        else:
            try:
                self.mirror.add_list(int(parent.id), int(node.id), list(tokens))
            except (OverflowError, TypeError):
                self.mirror.mark_broken(f"unmirrorable token at node {node.id}")

    def on_split(self, child: Any, new_parent: Any, split_len: int) -> None:
        if not _namespaced(child.key):
            self.mirror.split(int(child.id), int(new_parent.id), int(split_len))

    def on_remove(self, node: Any) -> None:
        if not _namespaced(node.key):
            self.mirror.remove(int(node.id))

    def on_reset(self, root: Any) -> None:
        self.mirror.reset(int(root.id))
