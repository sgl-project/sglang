"""Local existence beliefs for HiCache buffer_only mode.

In buffer mode host memory holds no persistent copy, so without a local
existence signal every re-insert of a hot prefix re-stages and re-writes to
L3 storage. The beliefs are that signal: per storage pool, a bounded set of
page hashes *believed* present in storage, kept and healed independently so
a node is written pool by pool (only the pools not believed stored).

Replacement policy (scan-resistant, reuse-adaptive segmented LRU):

- Newly learned positive beliefs enter a probationary LRU; beliefs that
  actually suppress a redundant write (full ``covered`` / ``contains_all`` or
  ``contains`` hit) are promoted to a protected LRU capped at ``C // 2``.
- One-off scans churn only the probationary segment, protecting reused system
  prompts and shared prefixes from write amplification.
- Evicted probationary keys leave a deterministic 32-bit mixed CRC32
  fingerprint in a compact direct-mapped ghost table (``array("I")``,
  <= 2 MiB at the default 512K capacity). A verified re-admission that hits
  the ghost table promotes directly into the protected segment and evicts the
  oldest protected entry if full, while unreferenced protected entries also
  age out after ``4 * C`` new admissions. This delivers scan resistance with
  fast workload phase-change recovery and zero false positives (the ghost
  table never answers lookups).

Semantics are advisory, not authoritative:

- A hit skips the pool's redundant D2H staging + storage write.
- A stale positive (backend evicted the data) costs skipped write-backs until
  a prefetch hit-query shortfall invalidates the pool's entries; the next
  insert then writes that pool back. Never a correctness issue — at worst
  one cold recompute, the same as any cache miss.
- A miss (entry evicted or never seen) just costs one redundant write
  (idempotent: storage keys are content-addressed).

Keys are the content-chained page hashes already computed at insert time, so
lookups never hash anything and entries survive node deletion, splits, and
recompute (same tokens => same chain). Page hashes are chained and the write
path is prefix-contiguous (parent-cover gate), so a node's own page set is
the only thing a caller needs to check.

A pool also tracks its in-flight content (D2H launch to storage ack), which
admission treats as covered; its ``PoolBeliefPolicy`` says how its keys sit
on the chain (a component may supply one via ``buffer_belief_policy``).

TP determinism: replicas stay identical because every mutation happens on the
scheduler thread at lockstep points with cross-rank-reduced inputs
(storage-ack drain, prefetch-hit drain, fill commit), and ghost fingerprints
use deterministic CRC32 + SplitMix32 finalizer (never process-salted
``hash()``) with logical admission counters (never wall-clock time). Do not
touch it from anywhere else.
"""

from __future__ import annotations

import zlib
from array import array
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence

from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy

# Per pool: ~524K entries; at ~150-250 B/entry this is <= ~125 MiB and covers
# roughly 32M tokens at page size 64.
HICACHE_EXISTENCE_CACHE_MAX_ENTRIES = 512 * 1024


def _fingerprint32(page_hash: str) -> int:
    """Deterministic, process-independent 32-bit fingerprint for ghost indexing."""
    x = zlib.crc32(page_hash.encode("utf-8"))
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    return x ^ (x >> 16)


class _CombinedEntriesView(Mapping[str, None]):
    """Read-only mapping view over probationary + protected belief segments."""

    __slots__ = ("_probation", "_protected")

    def __init__(
        self,
        probation: OrderedDict[str, None],
        protected: OrderedDict[str, int],
    ) -> None:
        self._probation = probation
        self._protected = protected

    def __getitem__(self, key: str) -> None:
        if key in self._probation or key in self._protected:
            return None
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return key in self._probation or key in self._protected

    def __iter__(self) -> Iterator[str]:
        yield from self._probation
        yield from self._protected

    def __len__(self) -> int:
        return len(self._probation) + len(self._protected)


class PoolExistenceBeliefs:
    """One pool's scan-resistant adaptive belief cache of page hashes believed
    stored, plus its refcounted in-flight content (D2H launch to storage ack)."""

    def __init__(self, max_entries: int = HICACHE_EXISTENCE_CACHE_MAX_ENTRIES):
        self.max_entries = max(0, max_entries)
        self._protected_cap = self.max_entries // 2
        self._probation: OrderedDict[str, None] = OrderedDict()
        self._protected: OrderedDict[str, int] = OrderedDict()
        self._entries_view = _CombinedEntriesView(self._probation, self._protected)
        self._inflight: dict[str, int] = {}

        if self._protected_cap > 0:
            ghost_size = 1 << (self.max_entries.bit_length() - 1)
            self._ghost = array("I", [0]) * ghost_size
            self._ghost_mask = ghost_size - 1
        else:
            self._ghost = array("I")
            self._ghost_mask = 0
        self._ghost_active = False

        # Logical admission clock for TP-deterministic protected-entry aging.
        self._admissions = 0
        self._stale_age = 4 * self.max_entries
        self.promotions = 0
        self.ghost_hits = 0

    @property
    def _entries(self) -> Mapping[str, None]:
        """Combined read-only view of all exact positive beliefs."""
        return self._entries_view

    @property
    def probation_size(self) -> int:
        return len(self._probation)

    @property
    def protected_size(self) -> int:
        return len(self._protected)

    def _record_ghost(self, page_hash: str) -> None:
        if self._ghost:
            fp = _fingerprint32(page_hash)
            self._ghost[fp & self._ghost_mask] = fp | 1
            self._ghost_active = True

    def _consume_ghost(self, page_hash: str) -> bool:
        if not self._ghost_active:
            return False
        fp = _fingerprint32(page_hash)
        slot = fp & self._ghost_mask
        tag = fp | 1
        if self._ghost[slot] == tag:
            self._ghost[slot] = 0
            return True
        return False

    def _clear_ghost(self, page_hash: str) -> None:
        if not self._ghost_active:
            return
        fp = _fingerprint32(page_hash)
        slot = fp & self._ghost_mask
        if self._ghost[slot] == (fp | 1):
            self._ghost[slot] = 0

    def _demote_protected_overflow(self, *, drop_oldest: bool = False) -> None:
        protected = self._protected
        probation = self._probation
        cap = self._protected_cap
        while len(protected) > cap:
            demoted_key, _ = protected.popitem(last=False)
            if not drop_oldest:
                probation[demoted_key] = None
                probation.move_to_end(demoted_key)

    def _evict_if_full(self) -> None:
        probation = self._probation
        protected = self._protected
        max_entries = self.max_entries
        stale_age = self._stale_age
        while len(probation) + len(protected) > max_entries:
            if protected:
                oldest_key, oldest_clock = next(iter(protected.items()))
                if self._admissions - oldest_clock >= stale_age:
                    del protected[oldest_key]
                    continue
            if probation:
                evicted_key, _ = probation.popitem(last=False)
                self._record_ghost(evicted_key)
            else:
                protected.popitem(last=False)

    def _promote(self, page_hash: str) -> None:
        protected = self._protected
        if page_hash in protected:
            protected[page_hash] = self._admissions
            protected.move_to_end(page_hash)
            return
        if self._protected_cap <= 0:
            self._probation.move_to_end(page_hash)
            return
        self._probation.pop(page_hash, None)
        protected[page_hash] = self._admissions
        protected.move_to_end(page_hash)
        self.promotions += 1
        self._demote_protected_overflow()

    def add(self, hashes: Iterable[str]) -> None:
        if self.max_entries <= 0:
            return
        probation = self._probation
        protected = self._protected
        protected_cap = self._protected_cap
        for h in hashes:
            if h in protected:
                protected[h] = self._admissions
                protected.move_to_end(h)
                continue
            if h in probation:
                probation.move_to_end(h)
                continue
            self._admissions += 1
            if protected_cap > 0 and self._consume_ghost(h):
                self.ghost_hits += 1
                protected[h] = self._admissions
                protected.move_to_end(h)
                # Returning evicted keys displace stale protected entries rather
                # than churning the probationary segment during phase changes.
                self._demote_protected_overflow(
                    drop_oldest=(len(probation) + len(protected) > self.max_entries)
                )
            else:
                probation[h] = None
                probation.move_to_end(h)
            self._evict_if_full()

    def contains(self, page_hash: str) -> bool:
        if page_hash in self._protected:
            self._protected[page_hash] = self._admissions
            self._protected.move_to_end(page_hash)
            return True
        if page_hash in self._probation:
            self._promote(page_hash)
            return True
        return False

    def contains_all(self, hashes: Iterable[str]) -> bool:
        probation = self._probation
        protected = self._protected
        to_promote: list[str] = []
        to_touch_protected: list[str] = []
        for h in hashes:
            if h in protected:
                to_touch_protected.append(h)
            elif h in probation:
                to_promote.append(h)
            else:
                return False
        admissions = self._admissions
        move_protected = protected.move_to_end
        for h in to_touch_protected:
            protected[h] = admissions
            move_protected(h)
        for h in to_promote:
            self._promote(h)
        return True

    def covered(self, hashes: Iterable[str]) -> bool:
        """Every page believed stored or in flight; promotes/touches believed
        entries only on complete coverage (actual write suppression)."""
        inflight = self._inflight
        if not inflight:
            return self.contains_all(hashes)
        probation = self._probation
        protected = self._protected
        to_promote: list[str] = []
        to_touch_protected: list[str] = []
        for h in hashes:
            if h in protected:
                to_touch_protected.append(h)
            elif h in probation:
                to_promote.append(h)
            elif h not in inflight:
                return False
        admissions = self._admissions
        move_protected = protected.move_to_end
        for h in to_touch_protected:
            protected[h] = admissions
            move_protected(h)
        for h in to_promote:
            self._promote(h)
        return True

    def track_inflight(self, hashes: Iterable[str]) -> None:
        """One ref per page hash at its D2H launch (several launched writes
        can carry the same content)."""
        refs = self._inflight
        for h in hashes:
            refs[h] = refs.get(h, 0) + 1

    def untrack_inflight(self, hashes: Iterable[str]) -> None:
        """Drop one ref per page hash at the storage ack (or a failed launch)."""
        refs = self._inflight
        for h in hashes:
            n = refs.get(h, 0) - 1
            if n <= 0:
                refs.pop(h, None)
            else:
                refs[h] = n

    def invalidate_beyond(self, hashes: Sequence[str], keep_pages: int) -> None:
        """Discard the beliefs beyond the leading ``keep_pages`` of ``hashes``;
        the next insert re-writes that span."""
        pop_prob = self._probation.pop
        pop_prot = self._protected.pop
        for h in hashes[keep_pages:]:
            pop_prob(h, None)
            pop_prot(h, None)
            self._clear_ghost(h)

    def clear(self) -> None:
        self._probation.clear()
        self._protected.clear()
        self._inflight.clear()
        if self._ghost:
            self._ghost = array("I", [0]) * len(self._ghost)
        self._ghost_active = False
        self._admissions = 0
        self.promotions = 0
        self.ghost_hits = 0

    def clear_inflight(self) -> None:
        self._inflight.clear()


class StorageExistenceCache:
    """The beliefs of every storage pool, created on first use."""

    def __init__(self, max_entries: int = HICACHE_EXISTENCE_CACHE_MAX_ENTRIES):
        self.max_entries = max_entries
        self._pools: dict[str, PoolExistenceBeliefs] = {}

    def pool(self, name: str) -> PoolExistenceBeliefs:
        beliefs = self._pools.get(name)
        if beliefs is None:
            beliefs = self._pools[name] = PoolExistenceBeliefs(self.max_entries)
        return beliefs

    def clear(self) -> None:
        for beliefs in self._pools.values():
            beliefs.clear()

    def clear_inflight(self) -> None:
        for beliefs in self._pools.values():
            beliefs.clear_inflight()


class PoolBeliefPolicy:
    """How a pool's keys sit on a node's page-hash chain, hence how a storage
    verdict heals its beliefs: a rank-agreed hit-query boundary (``evidence``
    = the query reported this pool) or a transfer's delivered page count."""

    def heal_from_query(
        self,
        beliefs: PoolExistenceBeliefs,
        chain: Sequence[str],
        keys: Sequence[str],
        hit_pages: int,
        *,
        evidence: bool,
    ) -> None:
        raise NotImplementedError

    def heal_from_transfer(
        self,
        beliefs: PoolExistenceBeliefs,
        keys: Sequence[str],
        delivered_pages: int,
    ) -> None:
        beliefs.invalidate_beyond(keys, delivered_pages)


class ChainPagesPolicy(PoolBeliefPolicy):
    """One key per chain page (ALL_PAGES). The agreed boundary is the MIN of
    per-rank prefix hits, so every rank verified the chain up to it."""

    def heal_from_query(self, beliefs, chain, keys, hit_pages, *, evidence):
        beliefs.invalidate_beyond(chain, hit_pages)
        if evidence:
            beliefs.add(chain[:hit_pages])


class TrailingWindowPolicy(PoolBeliefPolicy):
    """Keys are a trailing window of the chain (TRAILING_PAGES). A rank only
    verified the window ending at its own boundary, so the query only
    invalidates; acks and fills teach presence."""

    def heal_from_query(self, beliefs, chain, keys, hit_pages, *, evidence):
        beliefs.invalidate_beyond(chain, hit_pages)


def default_belief_policy(hit_policy: PoolHitPolicy) -> PoolBeliefPolicy:
    """The built-in policy for a pool no component claims."""
    if hit_policy == PoolHitPolicy.TRAILING_PAGES:
        return TrailingWindowPolicy()
    return ChainPagesPolicy()
