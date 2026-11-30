# SPDX-License-Identifier: Apache-2.0
"""Owner-thread L2 protection, independent of operation lifetimes."""

from __future__ import annotations

import hashlib
import heapq
import math
import threading
import time
from array import array
from collections import OrderedDict
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

import msgspec
from sglang.srt.managers.kv_control.contracts import (
    ControlError,
    Priority,
    TargetOutcome,
    validated,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

if TYPE_CHECKING:
    from sglang.srt.mem_cache.base_prefix_cache import DecLockRefParams
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

_MAX_INTEGER = (1 << 53) - 1
_FULL = ComponentType.FULL
ProtectionState = Literal["active", "expired", "released", "invalidated"]


def _identifier(value: str, name: str) -> None:
    if type(value) is not str or not 1 <= len(value) <= 256:
        raise ControlError("invalid", f"{name} must be a bounded nonempty identifier")


def _revision(value: int) -> None:
    if type(value) is not int or not 0 <= value <= _MAX_INTEGER:
        raise ControlError("invalid", "Revision must be a bounded integer")


class ProtectionKey(msgspec.Struct, frozen=True, kw_only=True, order=True):
    caller_id: str
    claim_id: str

    def __post_init__(self) -> None:
        _identifier(self.caller_id, "caller_id")
        _identifier(self.claim_id, "claim_id")


class HostPrefix(msgspec.Struct, frozen=True, kw_only=True):
    """A whole FULL token prefix in this cache's physical compatibility domain.

    ``cache_salt`` is the already resolved physical salt: callers apply the
    executor's compatibility/namespace transform exactly once before creating
    this value. It is not a raw application salt. No token material is inferred.
    """

    token_ids: tuple[int, ...]
    cache_salt: str | None = None


class ProtectionSnapshot(msgspec.Struct, frozen=True, kw_only=True):
    key: ProtectionKey
    revision: int
    state: ProtectionState
    prefixes: tuple[HostPrefix, ...]
    physical_tokens: int
    activated_at: float | None
    expires_at: float | None
    engine_id: str
    engine_epoch: str
    namespace: str
    priority: int | None = None
    reason: str = ""
    actual_scope: tuple[TargetOutcome, ...] = ()


class _Record(msgspec.Struct, kw_only=True):
    snapshot: ProtectionSnapshot
    fingerprint: tuple
    pages: frozenset[int] = frozenset()
    holds: tuple[tuple[int, DecLockRefParams], ...] = ()


class ProtectionRegistry:
    """One registry per Engine/namespace/cache generation on its cache owner.

    Only complete, page-aligned FULL prefixes resident in host memory are
    supported. Native UUID-bounded host-lock receipts survive radix splits; an
    operation completing has no effect on these independently owned locks.

    Active claims and terminal revision records have separate finite bounds.
    Each key has its own revision history. The FIFO keeps compact terminal
    records for replay until newer retirements displace them.
    """

    def __init__(
        self,
        cache: UnifiedRadixCache,
        *,
        engine_id: str,
        engine_epoch: str,
        namespace: str,
        max_claims: int = 1024,
        max_records: int = 4096,
        max_protected_tokens: int = 65536,
        max_scope_tokens: int = 65536,
        max_scope_prefixes: int = 256,
        max_ttl_seconds: float = 86400.0 * 365,
        clock: Callable[[], float] = time.monotonic,
        prepare_shards=None,
    ) -> None:
        for name, value in (
            ("engine_id", engine_id),
            ("engine_epoch", engine_epoch),
            ("namespace", namespace),
        ):
            _identifier(value, name)
        for value in (
            max_claims,
            max_records,
            max_protected_tokens,
            max_scope_tokens,
            max_scope_prefixes,
        ):
            if type(value) is not int or not 1 <= value <= 1 << 24:
                raise ControlError(
                    "invalid", "Protection budgets must be bounded positive integers"
                )
        if (
            type(max_ttl_seconds) not in (int, float)
            or not math.isfinite(max_ttl_seconds)
            or max_ttl_seconds <= 0
        ):
            raise ControlError("invalid", "Maximum TTL must be finite and positive")
        self._thread = threading.get_ident()
        if cache._kv_control_owner_thread != self._thread:
            raise ControlError(
                "wrong_owner", "Bind protection on the cache control owner"
            )
        self._cache = cache
        self._core = cache.tree_core
        self._root = self._core.root_node
        self._supported()
        state = self._core.control_state
        if state is not None and state.config.namespace != namespace:
            raise ControlError("incompatible_namespace", "Cache namespace differs")
        self.engine_id, self.engine_epoch, self.namespace = (
            engine_id,
            engine_epoch,
            namespace,
        )
        self.max_claims, self.max_records = max_claims, max_records
        self.max_protected_tokens = max_protected_tokens
        self.max_scope_tokens, self.max_scope_prefixes = (
            max_scope_tokens,
            max_scope_prefixes,
        )
        self.max_ttl_seconds = float(max_ttl_seconds)
        self._clock = clock
        self._prepare_shards = prepare_shards or (lambda prepare: prepare())
        self._last_now = -math.inf
        self._records: dict[ProtectionKey, _Record] = {}
        # Physical page starts survive radix splits. Remove their entries before
        # returning any published indices to the host allocator.
        self._physical_refs: dict[int, int] = {}
        self._priority_refs: dict[int, dict[ProtectionKey, int]] = {}
        self.priorities: dict[int, int] = {}
        self._retired: OrderedDict[ProtectionKey, _Record] = OrderedDict()
        self._deadlines: list[tuple[float, ProtectionKey, int]] = []
        self._invalidated = ""

    def _supported(self) -> None:
        from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore

        if (
            not isinstance(self._core, UnifiedTreeCore)
            or not self._core.enable_hicache
            or self._core.component_types != (_FULL,)
            or self._cache.host_memory_mode != "cache"
            or self._cache.buffer_pipeline is not None
            or self._cache.sidecar_pool_specs
            or self._cache.disable
            or self._core.enable_external_cache_linker
            or self._cache._kv_control_unsupported_reason
        ):
            raise ControlError(
                "unsupported",
                "Protection requires the native FULL-only persistent host cache",
            )

    def _check(self) -> None:
        if threading.get_ident() != self._thread:
            raise ControlError(
                "wrong_owner", "Protection must run on its cache owner thread"
            )
        if not self._invalidated and (
            self._cache.tree_core is not self._core
            or self._core.root_node is not self._root
        ):
            # Reset destroyed the old tree/allocator ownership. Replaying old
            # receipts against recycled node IDs would release unrelated locks.
            self._invalidate("cache_reset", release_holds=False)

    def _now(self) -> float:
        now = self._clock()
        if (
            type(now) not in (int, float)
            or not math.isfinite(now)
            or now < self._last_now
        ):
            raise ControlError(
                "invalid_clock", "Protection requires a finite monotonic clock"
            )
        self._last_now = now
        return float(now)

    def _ttl(self, ttl_seconds: float, now: float) -> float:
        if (
            type(ttl_seconds) not in (int, float)
            or not math.isfinite(ttl_seconds)
            or not 0 < ttl_seconds <= self.max_ttl_seconds
            or not math.isfinite(now + ttl_seconds)
        ):
            raise ControlError(
                "invalid",
                "TTL must be finite, positive and within the protection limit",
            )
        return float(ttl_seconds)

    def _parameters(self, ttl_seconds, priority, now):
        if ttl_seconds is None and priority is None:
            raise ControlError("invalid", "Protection requires TTL or priority")
        ttl = self._ttl(ttl_seconds, now) if ttl_seconds is not None else None
        return ttl, validated(priority, Priority) if priority is not None else None

    def _record(self, key: ProtectionKey, now: float) -> _Record | None:
        if not isinstance(key, ProtectionKey):
            raise ControlError("invalid", "Protection requires a typed claim key")
        record = self._records.get(key) or self._retired.get(key)
        if record is not None:
            self._expire(record, now)
        return record

    def _replay(
        self, record: _Record | None, revision: int, fingerprint: tuple
    ) -> ProtectionSnapshot | None:
        if record is None:
            return None
        if revision < record.snapshot.revision:
            raise ControlError(
                "stale_revision",
                "Protection revision is older than the recorded revision",
            )
        if revision == record.snapshot.revision:
            if fingerprint != record.fingerprint:
                raise ControlError(
                    "conflict", "Protection revision was used by a different request"
                )
            return record.snapshot
        return None

    def _resolve(
        self, prefixes: tuple[HostPrefix, ...]
    ) -> tuple[tuple[tuple[UnifiedTreeNode, int], ...], frozenset[int]]:
        from sglang.srt.mem_cache.radix_cache import RadixKey

        if (
            type(prefixes) is not tuple
            or not 1 <= len(prefixes) <= self.max_scope_prefixes
        ):
            raise ControlError(
                "invalid", "Protection requires a bounded tuple of whole prefixes"
            )
        if any(
            not isinstance(p, HostPrefix) or type(p.token_ids) is not tuple
            for p in prefixes
        ):
            raise ControlError(
                "invalid", "Protection prefixes must contain immutable token tuples"
            )
        if sum(len(p.token_ids) for p in prefixes) > self.max_scope_tokens:
            raise ControlError(
                "capacity", "Protection scope exceeds its traversal budget"
            )
        spans: dict[int, tuple[UnifiedTreeNode, int]] = {}
        for prefix in prefixes:
            tokens = prefix.token_ids
            if not tokens or len(tokens) % self._core.page_size:
                raise ControlError(
                    "unsupported",
                    "Protection requires a nonempty page-aligned whole prefix",
                )
            if any(type(t) is not int or not 0 <= t <= _MAX_INTEGER for t in tokens):
                raise ControlError(
                    "invalid", "Prefix tokens must be bounded nonnegative integers"
                )
            if prefix.cache_salt is not None:
                _identifier(prefix.cache_salt, "cache_salt")
            key = RadixKey(array("q", tokens), cache_salt=prefix.cache_salt)
            node, offset = self._root, 0
            while offset < len(tokens):
                node = node.children.get(key.child_key_at(offset, self._core.page_size))
                if node is None:
                    raise ControlError("missing", "Protection prefix is not resident")
                if node.key.is_bigram:
                    raise ControlError(
                        "unsupported", "Bigram host prefixes are unsupported"
                    )
                matched = node.key.match_at(key, offset, self._core.page_size)
                if not matched or (
                    matched != len(node.key) and offset + matched != len(tokens)
                ):
                    raise ControlError("missing", "Protection prefix is not resident")
                value = node.component_data[_FULL].host_value
                if value is None:
                    raise ControlError(
                        "missing", "Complete prefix dependencies must be host resident"
                    )
                if node.write_through_pending_id is not None:
                    raise ControlError(
                        "incomplete",
                        "Host prefix backup has not reached its publication fence",
                    )
                if value.numel() != len(node.key):
                    raise ControlError(
                        "unsupported",
                        "Host prefix has an unsupported physical span layout",
                    )
                previous = spans.get(node.id)
                if previous is None or matched > previous[1]:
                    spans[node.id] = (node, matched)
                offset += matched
        pages = set()
        for node, matched in spans.values():
            value = node.component_data[_FULL].host_value
            pages.update(value[: matched : self._core.page_size].tolist())
        return tuple(spans.values()), frozenset(pages)

    def _materialize(
        self, spans: tuple[tuple[UnifiedTreeNode, int], ...]
    ) -> tuple[UnifiedTreeNode, ...]:
        # Split only admitted prefixes so their unrelated suffix stays evictable.
        nodes = []
        for node, matched in spans:
            if matched < len(node.key):
                node, action = self._core._split_node(node.key, node, matched)
                if action is not None:
                    self._cache._apply_cache_action(action)
            nodes.append(node)
        return tuple(nodes)

    def _hold(
        self, nodes: tuple[UnifiedTreeNode, ...]
    ) -> tuple[tuple[int, DecLockRefParams], ...]:
        holds = []
        try:
            for node in nodes:
                receipt = self._cache.inc_host_lock_ref(node.id).to_dec_params()
                holds.append((node.id, receipt))
        except Exception:
            self._release(tuple(holds))
            raise
        return tuple(holds)

    def _release(self, holds: tuple[tuple[int, DecLockRefParams], ...]) -> None:
        for node_id, receipt in reversed(holds):
            self._cache.dec_host_lock_ref(node_id, receipt)

    def _check_hold_budget(self, pages, replacing):
        old_pages = replacing.pages if replacing is not None and replacing.holds else ()
        added = len(pages.difference(self._physical_refs))
        removed = sum(self._physical_refs[p] == 1 for p in set(old_pages) - pages)
        if (len(self._physical_refs) + added - removed) * self._core.page_size > (
            self.max_protected_tokens
        ):
            raise ControlError("capacity", "L2 protection token capacity exhausted")

    def _reserve(self, spans, pages, ttl, now):
        holds = ()

        def reserve():
            nonlocal holds, now
            nodes = self._materialize(spans)
            if nodes and ttl is not None:
                holds = self._hold(nodes)
                now = self._now()
                self._ttl(ttl, now)

        try:
            self._prepare_shards(reserve)
        except Exception:
            self._release(holds)
            raise
        if holds:
            for page in pages:
                self._physical_refs[page] = self._physical_refs.get(page, 0) + 1
        return holds, now

    def _prepare_reservation(self, prepare):
        replay, prepared = self._prepare_shards(prepare)
        if replay is not None:
            # A replay still participates in the reservation vote.
            self._prepare_shards(lambda: None)
            return replay, None
        now, ttl, priority, record, fingerprint, spans, pages = prepared
        holds, now = self._reserve(spans, pages, ttl, now)
        return None, (now, ttl, priority, record, fingerprint, pages, holds)

    def _set_priority(self, record: _Record, priority: int | None):
        if record.snapshot.priority is None and priority is None:
            return
        for page in record.pages:
            refs = self._priority_refs.setdefault(page, {})
            if priority is None:
                refs.pop(record.snapshot.key, None)
            else:
                refs[record.snapshot.key] = priority
            if refs:
                self.priorities[page] = max(refs.values())
            else:
                del self._priority_refs[page]
                self.priorities.pop(page, None)

    def acquire(
        self,
        *,
        key: ProtectionKey,
        revision: int,
        prefixes: tuple[HostPrefix, ...],
        actual_scope: tuple[TargetOutcome, ...] = (),
        ttl_seconds: float | None = None,
        priority: int | None = None,
    ) -> ProtectionSnapshot:
        self._check()
        _revision(revision)

        def prepare():
            now = self._now()
            ttl, effective_priority = self._parameters(ttl_seconds, priority, now)
            record = self._record(key, now)
            fingerprint = (
                "acquire",
                hashlib.sha256(msgspec.json.encode(prefixes)).digest(),
                ttl,
                effective_priority,
            )
            replay = self._replay(record, revision, fingerprint)
            if replay is not None:
                return replay, None
            self._admit_key(record)
            spans, pages = self._resolve(prefixes)
            if ttl is not None:
                self._check_hold_budget(pages, record)
            return None, (
                now,
                ttl,
                effective_priority,
                record,
                fingerprint,
                spans,
                pages,
            )

        replay, reserved = self._prepare_reservation(prepare)
        if replay is not None:
            return replay
        now, ttl, priority, record, fingerprint, pages, holds = reserved
        # Acquire the replacement first: an update never opens an eviction gap.
        if record is not None:
            self._drop_holds(record)
            self._set_priority(record, None)
        snapshot = ProtectionSnapshot(
            key=key,
            revision=revision,
            state="active",
            actual_scope=actual_scope,
            prefixes=prefixes,
            physical_tokens=len(pages) * self._core.page_size,
            activated_at=now,
            expires_at=now + ttl if ttl is not None else None,
            engine_id=self.engine_id,
            engine_epoch=self.engine_epoch,
            namespace=self.namespace,
            priority=priority,
        )
        replacement = _Record(
            snapshot=snapshot, fingerprint=fingerprint, pages=pages, holds=holds
        )
        self._set_priority(replacement, priority)
        self._records[key] = replacement
        self._schedule(snapshot)
        return snapshot

    def _admit_key(self, record: _Record | None) -> None:
        if self._invalidated:
            raise ControlError(
                "invalidated", "Protection registry requires a new control epoch"
            )
        self._supported()
        if record is not None and record.snapshot.state != "active":
            raise ControlError(
                record.snapshot.state,
                "A terminal protection key requires a new claim ID",
            )
        if record is None and len(self._records) >= self.max_claims:
            raise ControlError("capacity", "L2 active claim capacity exhausted")

    def renew(
        self,
        *,
        key: ProtectionKey,
        revision: int,
        ttl_seconds: float | None = None,
        priority: int | None = None,
    ) -> ProtectionSnapshot:
        self._check()
        _revision(revision)

        def prepare():
            now = self._now()
            ttl, effective_priority = self._parameters(ttl_seconds, priority, now)
            record = self._record(key, now)
            fingerprint = ("renew", ttl, effective_priority)
            replay = self._replay(record, revision, fingerprint)
            if replay is not None:
                return replay, None
            if record is None:
                raise ControlError(
                    "missing", "Renew requires an existing active protection claim"
                )
            self._admit_key(record)
            spans, pages = (), frozenset()
            if ttl is not None and not record.holds:
                spans, pages = self._resolve(record.snapshot.prefixes)
                assert pages == record.pages
                self._check_hold_budget(pages, None)
            return None, (
                now,
                ttl,
                effective_priority,
                record,
                fingerprint,
                spans,
                pages,
            )

        replay, reserved = self._prepare_reservation(prepare)
        if replay is not None:
            return replay
        now, ttl, priority, record, fingerprint, pages, holds = reserved
        if holds:
            record.holds = holds
        if priority is not None:
            self._set_priority(record, priority)
        record.snapshot = msgspec.structs.replace(
            record.snapshot,
            revision=revision,
            expires_at=now + ttl if ttl is not None else record.snapshot.expires_at,
            priority=priority if priority is not None else record.snapshot.priority,
        )
        record.fingerprint = fingerprint
        self._schedule(record.snapshot)
        return record.snapshot

    def release(
        self,
        *,
        key: ProtectionKey,
        revision: int,
    ) -> ProtectionSnapshot:
        self._check()
        _revision(revision)
        now = self._now()
        record = self._record(key, now)
        fingerprint = ("release",)
        replay = self._replay(record, revision, fingerprint)
        if replay is not None:
            return replay
        if record is None:
            record = _Record(
                snapshot=ProtectionSnapshot(
                    key=key,
                    revision=revision,
                    state="released",
                    prefixes=(),
                    physical_tokens=0,
                    activated_at=None,
                    expires_at=None,
                    engine_id=self.engine_id,
                    engine_epoch=self.engine_epoch,
                    namespace=self.namespace,
                ),
                fingerprint=fingerprint,
            )
            self._remember_retired(record)
        else:
            self._retire(record, state="released", reason="explicit_release")
            record.snapshot = msgspec.structs.replace(
                record.snapshot, revision=revision
            )
            record.fingerprint = fingerprint
        return record.snapshot

    def _drop_holds(self, record: _Record, *, release_holds: bool = True) -> None:
        if not record.holds:
            return
        if release_holds:
            self._release(record.holds)
        for page in record.pages:
            count = self._physical_refs[page] - 1
            if count:
                self._physical_refs[page] = count
            else:
                del self._physical_refs[page]
        record.holds = ()

    def _retire(
        self,
        record: _Record,
        *,
        state: ProtectionState,
        reason: str,
        release_holds: bool = True,
    ) -> None:
        if record.snapshot.state == "active":
            self._drop_holds(record, release_holds=release_holds)
            self._set_priority(record, None)
            record.pages = frozenset()
            del self._records[record.snapshot.key]
            record.snapshot = msgspec.structs.replace(
                record.snapshot,
                state=state,
                reason=reason,
                priority=None,
                prefixes=(),
                physical_tokens=0,
                expires_at=None,
            )

            self._remember_retired(record)

    def _remember_retired(self, record):
        self._retired[record.snapshot.key] = record
        if len(self._retired) > self.max_records:
            self._retired.popitem(last=False)

    def _schedule(self, snapshot):
        if snapshot.expires_at is None:
            return
        heapq.heappush(
            self._deadlines, (snapshot.expires_at, snapshot.key, snapshot.revision)
        )
        # Bound stale entries when a caller repeatedly renews a long-lived PIN.
        if len(self._deadlines) > 2 * self.max_claims:
            self._deadlines = [
                (s.expires_at, s.key, s.revision)
                for record in self._records.values()
                if (s := record.snapshot).expires_at is not None
            ]
            heapq.heapify(self._deadlines)

    def _first_deadline(self):
        while self._deadlines:
            deadline, key, revision = self._deadlines[0]
            record = self._records.get(key)
            if (
                record is not None
                and record.snapshot.revision == revision
                and record.snapshot.expires_at == deadline
            ):
                return deadline
            heapq.heappop(self._deadlines)
        return None

    def _expire(self, record: _Record, now: float) -> None:
        snapshot = record.snapshot
        if (
            snapshot.state != "active"
            or snapshot.expires_at is None
            or snapshot.expires_at > now
        ):
            return
        if snapshot.priority is None:
            self._retire(record, state="expired", reason="ttl_expired")
        else:
            self._drop_holds(record)
            record.snapshot = msgspec.structs.replace(snapshot, expires_at=None)

    def host_evicted(self, pages) -> None:
        self._check()
        keys = {key for page in pages for key in self._priority_refs.get(page, ())}
        for key in sorted(keys):
            record = self._records[key]
            assert not record.holds, "Capacity eviction must respect L2 host holds"
            self._retire(record, state="invalidated", reason="host_evicted")

    def get(self, key: ProtectionKey) -> ProtectionSnapshot | None:
        self._check()
        record = self._record(key, self._now())
        return record.snapshot if record is not None else None

    def expire(self, *, limit: int = 64) -> tuple[ProtectionSnapshot, ...]:
        """Expire a bounded batch of claims whose deadlines have passed."""
        self._check()
        if type(limit) is not int or not 1 <= limit <= 1 << 24:
            raise ControlError(
                "invalid", "Expiry batch must be a bounded positive integer"
            )
        now = self._now()
        expired = []
        while len(expired) < limit:
            deadline = self._first_deadline()
            if deadline is None or deadline > now:
                break
            _, key, _ = heapq.heappop(self._deadlines)
            record = self._records[key]
            self._expire(record, now)
            expired.append(record.snapshot)
        return tuple(expired)

    def _invalidate(self, reason: str, *, release_holds: bool) -> None:
        for record in list(self._records.values()):
            self._retire(
                record, state="invalidated", reason=reason, release_holds=release_holds
            )
        self._invalidated = reason
        self._root = None

    def invalidate(self, *, reason: str = "cache_cleared") -> None:
        self._check()
        _identifier(reason, "reason")
        self._invalidate(reason, release_holds=not self._invalidated)

    @property
    def next_deadline(self) -> float | None:
        self._check()
        return self._first_deadline()

    @property
    def has_background_work(self) -> bool:
        return self.next_deadline is not None

    @property
    def protected_tokens(self) -> int:
        self._check()
        return len(self._physical_refs) * self._core.page_size

    @property
    def active_claims(self) -> int:
        self._check()
        return len(self._records)
