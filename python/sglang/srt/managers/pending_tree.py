"""A radix tree over the requests waiting to be scheduled.

``--schedule-policy peek-lpm`` keeps one radix tree whose leaves are the
requests in the waiting queue, maintained incrementally (a request is inserted
when it joins the queue and removed when it leaves). Instead of matching every
request against the KV cache, the scheduler co-walks this tree once with a
native mirror of the cache tree's token structure (kept current through
``UnifiedTreeCore.structure_observer``), so each shared prefix is compared once.

Scope: the walk covers a device-only, page_size 1, FULL-attention cache on the
Python tree core, for requests without a cache namespace. The boundary is
checked in ``PendingQueueTree.attach_cache`` (once per deployment) and
``PendingQueueTree.walkable`` (each pass); outside it peek-lpm is lpm.

The tree lives in the optional ``peek-kv`` package (Rust core); install it with
``pip install "sglang[peek]"``.

Reference: PEEK (Xie et al., 2026), https://github.com/xiexbing/peek
"""

from __future__ import annotations

import logging
from array import array
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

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
    """The waiting queue as a radix tree, kept in sync by diffing membership.

    ``sync`` reconciles the tree with the queue it is given: new requests are
    inserted, departed ones removed. Reconciling observed membership (instead of
    hooking every queue mutation) tolerates every path that changes the queue:
    arrivals, admission, aborts and retraction.
    """

    def __init__(self) -> None:
        if _PendingTree is None:
            raise ImportError(
                "--schedule-policy peek-lpm requires the 'peek-kv' package; "
                'install it with `pip install "sglang[peek]"`.'
            )
        self.tree = _PendingTree()
        self._rid_to_int: Dict[str, int] = {}
        self._next_int = 0
        # rid -> output length when inserted (see sync).
        self._held: Dict[str, int] = {}
        # Held requests the walk cannot rank (see Scope); fixed per request.
        self._unwalkable: Set[str] = set()
        self._tree_cache: Optional[BasePrefixCache] = None
        self._mirror: Optional[_CacheMirrorObserver] = None
        self._walk_memo: Tuple[Optional[Tuple[int, int]], Dict[int, int]] = (None, {})
        self._logged_break: Optional[str] = None

    def sync(self, waiting_queue: List[Req]) -> None:
        # Keyed by output length too: a retracted request returns under its rid
        # with more output, possibly with no pass between that saw it leave (the
        # scheduler skips ranking an empty queue). Waiting requests never grow.
        current = {r.rid: len(r.output_ids) for r in waiting_queue}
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
        # Set before the request is queued and kept while it waits, so checked
        # once here rather than every pass.
        if (
            req.extra_key is not None
            or req.cache_salt is not None
            or req.positional_embed_overrides is not None
            or req.is_dllm()
        ):
            self._unwalkable.add(req.rid)
        origin, output = req.origin_input_ids, req.output_ids
        try:
            if (
                type(origin) is array
                and origin.typecode == "q"
                and (not output or (type(output) is array and output.typecode == "q"))
            ):
                # Hand the int64 buffers to Rust (one copy each) rather than build
                # a Python list of every prompt token.
                self.tree.insert_i64_bytes(
                    rid_int, origin.tobytes(), output.tobytes() if output else b""
                )
            else:
                self.tree.insert(rid_int, list(origin) + list(output or ()))
        except (ValueError, OverflowError, TypeError):
            # A token id outside [0, 2^32): match this request per request.
            self._unwalkable.add(req.rid)

    # ---- Scope of the walk ----------------------------------------------
    #
    # The walk equals per-request matching only where the mirror models the
    # cache completely. That boundary is checked in two places:
    #
    #   deployment, once (attach_cache): a UnifiedRadixCache on the Python
    #     UnifiedTreeCore with page_size 1, FULL attention only, no EAGLE
    #     bigram keys, device-only (no host tier, no storage), no session
    #     cache. Outside it, peek-lpm builds no pending tree and is lpm.
    #
    #   each pass (walkable): the mirror is intact, no external linker is
    #     attached (it attaches at runtime), SGLANG_RADIX_FORCE_MISS is off,
    #     and no waiting request has a cache namespace (LoRA extra_key,
    #     cache_salt), positional-embedding overrides, or is a dLLM request.
    #     Such a pass matches per request as lpm does, with lpm's cutoff.

    def attach_cache(
        self, tree_cache: BasePrefixCache, enable_hierarchical_cache: bool = False
    ) -> Optional[str]:
        """Mirror ``tree_cache``'s structure so ``device_hits`` can walk it.

        Returns why the deployment is outside the walk's scope, or None once
        attached.
        """
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
            UnifiedTreeCore,
        )
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        if not isinstance(tree_cache, UnifiedRadixCache):
            return f"{type(tree_cache).__name__} is not a unified radix cache"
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
        if (
            enable_hierarchical_cache
            or tree_cache.cache_controller is not None
            or getattr(tree_cache, "enable_storage", False)
        ):
            return "the cache has a host tier or storage"
        if tree_cache.enable_session_radix_cache:
            return "session radix cache"
        if core.structure_observer is not None:
            # One observer per tree: replacing it would leave the first stale.
            return "the cache tree already has a structure observer"
        self._tree_cache = tree_cache
        self._mirror = _CacheMirrorObserver(core)
        core.structure_observer = self._mirror
        return None

    def walkable(self) -> bool:
        """Whether the held queue can be ranked by the walk (see Scope above).
        O(1): per-request checks happen once, on insert."""
        mirror = self._mirror
        if mirror is None:
            return False
        broken = mirror.broken()
        if broken is not None:
            if broken != self._logged_break:
                self._logged_break = broken
                logger.warning(
                    "peek-lpm: cache mirror out of sync (%s); ranking as lpm "
                    "until the cache is reset",
                    broken,
                )
            return False
        return not (
            self._unwalkable
            or self._tree_cache.linker is not None
            or envs.SGLANG_RADIX_FORCE_MISS.get()
        )

    def device_hits(self, waiting_queue: List[Req]) -> Optional[List[int]]:
        """Each waiting request's device prefix length in the KV cache, in queue
        order: the ``prefix_len`` that ``match_kv_cache`` would set, found by one
        co-walk of the pending tree and the cache mirror instead of a match per
        request. Syncs the tree with the queue first.

        Returns None (the caller matches per request) when the walk is not
        provably equal to matching (see ``walkable``).
        """
        self.sync(waiting_queue)
        if not self.walkable():
            return None
        mirror = self._mirror
        key = (self.tree.version(), mirror.version())
        memo_key, hits = self._walk_memo
        if memo_key != key:
            hits = self.tree.compute_main_hits_mirror(mirror.mirror)
            self._walk_memo = (key, hits)
        get, to_int = hits.get, self._rid_to_int
        return [get(to_int[r.rid], 0) for r in waiting_queue]


def _namespaced(key: Any) -> bool:
    return key.extra_key is not None or key.cache_salt is not None


class _CacheMirrorObserver:
    """A native copy of a UnifiedTreeCore's unnamespaced token structure
    (TreeStructureObserver).

    Namespaced keys (LoRA ``extra_key``, ``cache_salt``) have their own child
    keys, so their subtrees never hold an unnamespaced prefix: the copy skips
    them and stays exact for the unnamespaced requests the walk ranks. Keys it
    cannot represent (bigram, limited) mark it broken; the scheduler then
    matches per request.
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
