"""Bounded, request-scoped image snapshots shared by /encode and /preprocess_meta.

This is not a URL cache: the scope identifies one PD bootstrap attempt. Keep
compressed immutable bytes only, never decoded images or GPU tensors. The cache
belongs to one EncoderPreprocessor and is accessed by its I/O executor threads.
"""

import asyncio
import concurrent.futures
import contextlib
import hashlib
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future
from typing import Any, Callable, Optional

import msgspec

from sglang.srt.multimodal.cache.identity import MediaSnapshot


async def _await_shared_future(cf_future: Future) -> MediaSnapshot:
    """Await a shared concurrent.futures.Future without cancelling it on cancel.

    Unlike ``asyncio.wrap_future``, cancelling a waiter here only cancels the
    local asyncio Future and leaves the underlying download running for peer
    consumers (e.g. prefill /encode continuing after decode /preprocess_meta
    times out).
    """
    loop = asyncio.get_running_loop()
    waiter: asyncio.Future = loop.create_future()

    def _copy_state(done_future: Future) -> None:
        if waiter.done():
            return

        def _resolve() -> None:
            if waiter.done():
                return
            if done_future.cancelled():
                waiter.cancel()
                return
            exc = done_future.exception()
            if exc is not None:
                waiter.set_exception(exc)
            else:
                waiter.set_result(done_future.result())

        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(_resolve)

    cf_future.add_done_callback(_copy_state)
    return await waiter


class RequestScopeAbortedError(RuntimeError):
    """Raised when a PD request scope was explicitly aborted via release_scope.

    Inherits from ``RuntimeError`` (an ``Exception``, not ``asyncio.CancelledError``)
    so DP workers report a normal error envelope back to ``DPDispatcher`` while
    preserving ``asyncio.CancelledError`` for actual worker shutdown.
    """


class RequestImageContentChangedError(RuntimeError):
    """The same scoped URL returned different content before release or expiry."""


class RequestDigestCapacityError(RuntimeError):
    """All digest slots are pinned until scope release or expiry."""


class _ObservedDigest(msgspec.Struct):
    digest: str
    expires_at: float
    consumers: set = msgspec.field(default_factory=set)


class _Entry(msgspec.Struct):
    # concurrent.futures.Future of the snapshot; waiters of the same key join it.
    future: Any
    expires_at: float = float("inf")
    size: int = 0
    consumers: set = msgspec.field(default_factory=set)
    owner_future: Any = None
    active_waiters: int = 0
    aborted: bool = False
    # Mutated only under RequestImageCache._lock; guarantees exactly one thread
    # ever resolves entry.future (making InvalidStateError impossible).
    resolved: bool = False


class RequestImageCache:
    def __init__(
        self,
        max_bytes: int,
        *,
        ttl: float = 60.0,
        capacity: int = 4096,
        digest_capacity: Optional[int] = None,
    ):
        self.max_bytes = max(0, max_bytes)
        self.ttl = max(0.0, ttl)
        self.capacity = max(0, capacity)
        self._digest_capacity = (
            max(0, int(digest_capacity))
            if digest_capacity is not None
            else max(self.capacity * 8, 32768)
        )
        self._entries = OrderedDict()
        # Completed (evictable) keys in LRU order for O(1) eviction even when
        # the cache is at capacity with all entries in-flight.
        self._completed = OrderedDict()
        # Keep the first digest even between consumers or split requests. New keys
        # get a retryable capacity error when every slot is still pinned.
        self._observed_digests = OrderedDict()
        # Per-scope O(1) reverse indices so release_scope() never scans tables.
        self._entries_by_scope = {}
        self._inflight_by_scope = {}
        self._digests_by_scope = {}
        self._requests_by_scope = {}
        # Per-key active tracked req_ids so finishing one part of [A, B, A]
        # does not drop bytes still needed by a sibling tracked part.
        self._key_req_ids = {}
        self._min_completed_expires_at: Optional[float] = None
        self._bytes = 0
        self._lock = threading.Lock()
        self._requests = OrderedDict()
        self._cancelled = OrderedDict()
        self._scope_abort_listeners = {}
        self._timer = None

    @staticmethod
    def _key(scope, url):
        return (scope, hashlib.sha256(url.encode("utf-8", "surrogatepass")).digest())

    @staticmethod
    def _add_index(index: dict, group_key, member) -> None:
        bucket = index.get(group_key)
        if bucket is None:
            bucket = set()
            index[group_key] = bucket
        bucket.add(member)

    @staticmethod
    def _discard_index(index: dict, group_key, member) -> None:
        bucket = index.get(group_key)
        if bucket is not None:
            bucket.discard(member)
            if not bucket:
                index.pop(group_key, None)

    def _add_entry_locked(self, key, entry: _Entry) -> None:
        self._entries[key] = entry
        self._add_index(self._entries_by_scope, key[0], key)

    def _register_inflight_locked(self, key, entry: _Entry) -> None:
        self._inflight_by_scope.setdefault(key[0], {})[id(entry)] = (key, entry)

    def _unregister_inflight_locked(self, key, entry: _Entry) -> None:
        owners = self._inflight_by_scope.get(key[0])
        if owners is not None:
            owners.pop(id(entry), None)
            if not owners:
                self._inflight_by_scope.pop(key[0])

    def _set_digest_locked(self, key, digest: str, expires_at: float) -> None:
        self._observed_digests[key] = _ObservedDigest(digest, expires_at)
        self._add_index(self._digests_by_scope, key[0], key)

    def _pop_digest_locked(self, key) -> None:
        if self._observed_digests.pop(key, None) is not None:
            self._discard_index(self._digests_by_scope, key[0], key)

    def _pop_request_locked(self, req_id):
        binding = self._requests.pop(req_id, None)
        if binding is None:
            return None
        keys, _consumer, _deadline, _single_consumer = binding
        touched_scopes = set()
        for key in keys:
            self._discard_index(self._key_req_ids, key, req_id)
            touched_scopes.add(key[0])
        for scope in touched_scopes:
            self._discard_index(self._requests_by_scope, scope, req_id)
        return binding

    @staticmethod
    def _claim_entry_resolution_locked(entry: _Entry) -> bool:
        """Atomically claim the sole right to resolve ``entry.future``."""
        if entry.resolved:
            return False
        entry.resolved = True
        return True

    def track_request(self, req_id, items, consumer):
        """Bind transport IDs to shared image keys before an encode can queue.

        P and D have different transport IDs but the same bootstrap scope.
        Complete only this consumer, not the entire scope, when its work ends.
        """
        if not self.max_bytes or not self.ttl or not self.capacity:
            return
        keys, single_consumer = set(), set()
        pending = [items]
        while pending:
            item = pending.pop()
            if isinstance(item, (list, tuple)):
                pending.extend(item)
            elif isinstance(item, dict):
                scope, url = item.get("_request_image_scope"), item.get("url")
                if self.eligible(scope, url):
                    key = self._key(scope, url)
                    keys.add(key)
                    if item.get("content_hash") is not None:
                        single_consumer.add(key)
        if not keys:
            return
        now = time.monotonic()
        with self._lock:
            # Lazily expire from LRU head instead of scanning all tables on the
            # event loop; background _sweep handles idle expiry.
            while self._requests:
                oldest_id, (_, _, oldest_deadline, _) = next(
                    iter(self._requests.items())
                )
                if oldest_deadline <= now:
                    self._pop_request_locked(oldest_id)
                else:
                    break
            if req_id in self._requests:
                self._pop_request_locked(req_id)
            self._requests[req_id] = (
                keys,
                consumer,
                now + self.ttl,
                single_consumer,
            )
            self._requests.move_to_end(req_id)
            touched_scopes = set()
            for key in keys:
                self._add_index(self._key_req_ids, key, req_id)
                touched_scopes.add(key[0])
            for scope in touched_scopes:
                self._add_index(self._requests_by_scope, scope, req_id)
            while len(self._requests) > self.capacity:
                oldest_id = next(iter(self._requests))
                self._pop_request_locked(oldest_id)
            self._schedule_sweep()

    def _cancel_unstarted_locked(self, key, entry) -> Optional[Future]:
        """Return the shared future to cancel after releasing the cache lock."""
        if entry.owner_future is None or entry.resolved:
            return None
        if not entry.owner_future.cancel():
            return None
        if self._entries.get(key) is entry:
            self._remove(key)
        self._unregister_inflight_locked(key, entry)
        if not self._claim_entry_resolution_locked(entry):
            return None
        return entry.future

    def is_scope_aborted(self, scope) -> bool:
        """O(1) check whether ``release_scope(scope)`` has aborted this scope."""
        if not isinstance(scope, str) or not self.capacity or not self.ttl:
            return False
        now = time.monotonic()
        with self._lock:
            deadline = self._cancelled.get(scope)
            if deadline is None:
                return False
            if deadline <= now:
                self._cancelled.pop(scope, None)
                return False
            return True

    def add_scope_abort_listener(
        self,
        scope: str,
        loop: asyncio.AbstractEventLoop,
        callback: Callable[[], None],
    ) -> bool:
        """Register an O(1) wakeup callback for ``release_scope(scope)``.

        Returns ``False`` if ``scope`` is already aborted (caller should abort
        immediately without registering), otherwise ``True``.
        """
        if not self.eligible(scope, "http://image") or not self.capacity or not self.ttl:
            return True
        now = time.monotonic()
        with self._lock:
            deadline = self._cancelled.get(scope)
            if deadline is not None:
                if deadline <= now:
                    self._cancelled.pop(scope, None)
                else:
                    return False
            self._add_index(self._scope_abort_listeners, scope, (loop, callback))
            return True

    def remove_scope_abort_listener(
        self,
        scope: str,
        loop: asyncio.AbstractEventLoop,
        callback: Callable[[], None],
    ) -> None:
        with self._lock:
            self._discard_index(self._scope_abort_listeners, scope, (loop, callback))

    def finish_request(self, req_id, *, cancelled=False):
        """Release snapshots once BOTH consumers finish; abort retires immediately.

        Removing an in-flight entry leaves its Future alive for existing waiters.
        A late owner must neither reinsert its bytes nor delete a newer entry.
        Observed digests are retained until ``release_scope()`` or TTL expiry so
        repeated URLs across split parts ([A, B, A]) remain verified even after
        earlier parts reclaim image bytes.
        """
        claimed_resolutions = []
        with self._lock:
            binding = self._pop_request_locked(req_id)
            if binding is None:
                return
            keys, consumer, _, single_consumer = binding
            now = time.monotonic()
            for key in keys:
                entry = self._entries.get(key)
                if cancelled:
                    # Only tombstone/drop the entry when no live sibling consumer
                    # or multipart slice still tracks this key (e.g. decode
                    # /preprocess_meta timing out at 30s must not evict bytes or
                    # force a second GET for an active prefill /encode).
                    if not self._key_req_ids.get(key):
                        self._cancelled[key] = now + self.ttl
                        self._cancelled.move_to_end(key)
                        if entry is not None:
                            self._remove(key)
                            if entry.active_waiters == 0:
                                claimed = self._cancel_unstarted_locked(key, entry)
                                if claimed is not None:
                                    claimed_resolutions.append(claimed)
                else:
                    # Completion belongs to the scoped URL even if its payload
                    # was evicted and the second consumer has to download again.
                    state = self._observed_digests.get(key, entry)
                    if state is None:
                        continue
                    state.consumers.add(consumer)
                    if (
                        entry is not None
                        and not self._key_req_ids.get(key)
                        and (
                            state.consumers == {"encode", "meta"}
                            or (consumer == "encode" and key in single_consumer)
                        )
                    ):
                        self._remove(key)
            while len(self._cancelled) > self.capacity:
                self._cancelled.popitem(last=False)
            self._schedule_sweep()
        for future in claimed_resolutions:
            future.cancel()

    def release_scope(self, scope):
        """PD scope cleanup/abort notification (O(k_scope), no full-table scans)."""
        if (
            not self.eligible(scope, "http://image")
            or not self.capacity
            or not self.ttl
        ):
            return
        abort_exc = RequestScopeAbortedError(f"Request image scope aborted: {scope}")
        aborted_futures = []
        with self._lock:
            for key in list(self._entries_by_scope.get(scope, ())):
                if key in self._entries:
                    self._remove(key)
            for key, entry in self._inflight_by_scope.pop(scope, {}).values():
                entry.aborted = True
                if entry.owner_future is not None:
                    entry.owner_future.cancel()
                # Claim the sole right to resolve entry.future under _lock so
                # concurrent completion in _run_owner can never race with us.
                if self._claim_entry_resolution_locked(entry):
                    aborted_futures.append(entry.future)
            for key in list(self._digests_by_scope.get(scope, ())):
                self._pop_digest_locked(key)
            for req_id in list(self._requests_by_scope.get(scope, ())):
                self._pop_request_locked(req_id)
            self._cancelled[scope] = time.monotonic() + self.ttl
            self._cancelled.move_to_end(scope)
            while len(self._cancelled) > self.capacity:
                self._cancelled.popitem(last=False)
            listeners = self._scope_abort_listeners.pop(scope, None)
            self._schedule_sweep()
        for fut in aborted_futures:
            fut.set_exception(abort_exc)
        if listeners:
            for listener_loop, callback in listeners:
                with contextlib.suppress(RuntimeError):
                    listener_loop.call_soon_threadsafe(callback)

    def stats(self):
        """O(1) snapshot of current counters; expiry runs in background _sweep."""
        with self._lock:
            return dict(
                bytes=self._bytes,
                entries=len(self._entries),
                requests=len(self._requests),
                cancelled=len(self._cancelled),
            )

    def _schedule_sweep(self):
        # One daemon timer per cache, including idle encoders. A lazy-only TTL
        # would leave the last burst's images resident until another request.
        # Every table below is ordered by insertion/expiry (with _completed
        # bounded by _min_completed_expires_at), so peeking heads is O(1) and
        # never scans large tables on the event loop.
        if self._timer is not None:
            return
        deadlines = []
        if self._completed:
            if self._min_completed_expires_at is not None:
                deadlines.append(self._min_completed_expires_at)
            else:
                deadlines.append(self._entries[next(iter(self._completed))].expires_at)
        if self._requests:
            deadlines.append(next(iter(self._requests.values()))[2])
        if self._cancelled:
            deadlines.append(next(iter(self._cancelled.values())))
        if self._observed_digests:
            deadlines.append(next(iter(self._observed_digests.values())).expires_at)
        if deadlines:
            self._timer = threading.Timer(
                max(0.01, min(deadlines) - time.monotonic()), self._sweep
            )
            self._timer.daemon = True
            self._timer.start()

    def _sweep(self):
        with self._lock:
            self._timer = None
            self._prune(time.monotonic())
            self._schedule_sweep()

    @staticmethod
    def eligible(scope, url) -> bool:
        return (
            isinstance(scope, str)
            and len(scope) == 64
            and all(c in "0123456789abcdef" for c in scope)
            and isinstance(url, str)
            and url.startswith(("http://", "https://"))
        )

    def _remove(self, key):
        entry = self._entries.pop(key)
        self._completed.pop(key, None)
        if not self._completed:
            self._min_completed_expires_at = None
        self._discard_index(self._entries_by_scope, key[0], key)
        self._bytes -= entry.size

    def _prune(self, now):
        for req_id, (_, _, deadline, _) in list(self._requests.items()):
            if deadline <= now:
                self._pop_request_locked(req_id)
        for key, deadline in list(self._cancelled.items()):
            if deadline <= now:
                self._cancelled.pop(key)
        while self._observed_digests:
            key, observed = next(iter(self._observed_digests.items()))
            if observed.expires_at > now:
                break
            self._pop_digest_locked(key)
        for key in list(self._completed):
            if self._entries[key].expires_at <= now:
                self._remove(key)
        # Do not evict in-flight owners: their other PD consumer must join
        # the same download, not start another one while this one is active.
        while self._completed and self._bytes > self.max_bytes:
            self._remove(next(iter(self._completed)))
        self._min_completed_expires_at = min(
            (self._entries[k].expires_at for k in self._completed),
            default=None,
        )

    def _check_or_record_digest_locked(
        self, key, digest: Optional[str], url: str, now: float
    ) -> None:
        if (
            not isinstance(digest, str)
            or not digest
            or not self.ttl
            or not self._digest_capacity
        ):
            return
        existing = self._observed_digests.get(key)
        if existing is not None:
            if existing.expires_at <= now:
                self._pop_digest_locked(key)
            elif existing.digest != digest:
                raise RequestImageContentChangedError(
                    f"Encoder media content changed for {url}: "
                    f"expected {existing.digest}, got {digest}"
                )
            else:
                return

        if len(self._observed_digests) >= self._digest_capacity:
            oldest_key, oldest = next(iter(self._observed_digests.items()))
            if oldest.expires_at > now:
                raise RequestDigestCapacityError(
                    f"Request image digest table full ({self._digest_capacity} entries); "
                    f"cannot safely verify {url}"
                )
            self._pop_digest_locked(oldest_key)
        self._set_digest_locked(key, digest, now + self.ttl)

    def _evict_completed_to_budget(self, now: float) -> None:
        # O(1) per evicted entry using _completed LRU queue; never scans in-flight entries.
        while self._completed:
            oldest_key = next(iter(self._completed))
            entry = self._entries[oldest_key]
            if entry.expires_at <= now or self._bytes > self.max_bytes:
                self._remove(oldest_key)
            else:
                break

    def _acquire_entry(self, scope, url, *, track_bypass=False):
        if (
            not self.max_bytes
            or not self.capacity
            or self.ttl <= 0
            or not self.eligible(scope, url)
        ):
            return None, None, False, False
        key = self._key(scope, url)
        owner = False
        now = time.monotonic()
        with self._lock:
            # O(1) per-key check on the hot path; full table expiry runs in _sweep.
            scope_deadline = self._cancelled.get(scope)
            if scope_deadline is not None and scope_deadline <= now:
                self._cancelled.pop(scope, None)
                scope_deadline = None
            if scope_deadline is not None:
                return key, None, False, True

            key_deadline = self._cancelled.get(key)
            if key_deadline is not None and key_deadline <= now:
                self._cancelled.pop(key, None)
                key_deadline = None
            key_cancelled = key_deadline is not None

            entry = self._entries.get(key)
            if entry is not None and entry.expires_at <= now:
                self._remove(key)
                entry = None

            if key_cancelled:
                entry = None
            elif entry is not None:
                self._entries.move_to_end(key)
                if key in self._completed:
                    self._completed.move_to_end(key)
            else:
                # Bound key/Future storage as well as payload bytes in O(1):
                # evict the oldest completed entry if any exists; when all
                # entries are in-flight, bypass retention without scanning.
                if len(self._entries) >= self.capacity and self._completed:
                    self._remove(next(iter(self._completed)))
                if len(self._entries) < self.capacity:
                    entry = _Entry(Future())
                    self._add_entry_locked(key, entry)
                    self._register_inflight_locked(key, entry)
                    owner = True
            if entry is None and track_bypass:
                # Keep bypass downloads cancellable without retaining their bytes.
                entry = _Entry(Future())
                self._register_inflight_locked(key, entry)
                owner = True
            if entry is not None:
                entry.active_waiters += 1
        return key, entry, owner, False

    def _fail_owner(self, key, entry: _Entry, exc: BaseException) -> None:
        with self._lock:
            if self._entries.get(key) is entry:
                self._remove(key)
            self._unregister_inflight_locked(key, entry)
            claimed = self._claim_entry_resolution_locked(entry)
        if claimed:
            entry.future.set_exception(exc)

    def _run_owner(
        self,
        key,
        entry: _Entry,
        url: str,
        loader: Callable[[str], MediaSnapshot],
    ) -> MediaSnapshot:
        aborted = False
        no_waiters = False
        claimed = False
        with self._lock:
            if entry.aborted:
                aborted = True
            elif entry.active_waiters == 0:
                no_waiters = True
            if aborted or no_waiters:
                if self._entries.get(key) is entry:
                    self._remove(key)
                self._unregister_inflight_locked(key, entry)
                claimed = self._claim_entry_resolution_locked(entry)
        if aborted:
            exc = RequestScopeAbortedError(f"Request image scope aborted: {key[0]}")
            if claimed:
                entry.future.set_exception(exc)
            raise exc
        if no_waiters:
            if claimed:
                entry.future.cancel()
            raise concurrent.futures.CancelledError()
        try:
            snapshot = loader(url)
        except BaseException as exc:
            self._fail_owner(key, entry, exc)
            raise
        terminal_exc: Optional[BaseException] = None
        with self._lock:
            now = time.monotonic()
            self._unregister_inflight_locked(key, entry)
            if entry.aborted:
                if self._entries.get(key) is entry:
                    self._remove(key)
                terminal_exc = RequestScopeAbortedError(
                    f"Request image scope aborted: {key[0]}"
                )
            else:
                try:
                    self._check_or_record_digest_locked(
                        key, snapshot.content_digest, url, now
                    )
                except (
                    RequestImageContentChangedError,
                    RequestDigestCapacityError,
                ) as exc:
                    terminal_exc = exc
                    if self._entries.get(key) is entry:
                        self._remove(key)
            if terminal_exc is None:
                # Only immutable raw bytes are retained. An oversized image still
                # serves existing waiters, but cannot exceed the retained-byte cap.
                size = len(snapshot.data) if isinstance(snapshot.data, bytes) else 0
                retained = self._entries.get(key) is entry
                if retained and size and size <= self.max_bytes:
                    entry.size = size
                    entry.expires_at = now + self.ttl
                    self._bytes += size
                    self._completed[key] = None
                    self._completed.move_to_end(key)
                    if (
                        self._min_completed_expires_at is None
                        or entry.expires_at < self._min_completed_expires_at
                    ):
                        self._min_completed_expires_at = entry.expires_at
                    self._evict_completed_to_budget(now)
                elif retained:
                    self._remove(key)
                self._schedule_sweep()
            claimed = self._claim_entry_resolution_locked(entry)
        if terminal_exc is not None:
            if claimed:
                entry.future.set_exception(terminal_exc)
            raise terminal_exc
        if claimed:
            entry.future.set_result(snapshot)
        return snapshot

    def _release_waiter(self, key, entry):
        with self._lock:
            entry.active_waiters -= 1
            future = (
                self._cancel_unstarted_locked(key, entry)
                if entry.active_waiters == 0
                else None
            )
        if future is not None:
            future.cancel()

    def get(self, scope, url, loader: Callable[[str], MediaSnapshot]) -> MediaSnapshot:
        key, entry, owner, scope_aborted = self._acquire_entry(scope, url)
        if entry is None:
            snapshot = loader(url)
            if key is not None and not scope_aborted:
                with self._lock:
                    now = time.monotonic()
                    scope_deadline = self._cancelled.get(scope)
                    if scope_deadline is None or scope_deadline <= now:
                        if scope_deadline is not None:
                            self._cancelled.pop(scope, None)
                        self._check_or_record_digest_locked(
                            key, snapshot.content_digest, url, now
                        )
                        self._schedule_sweep()
            return snapshot
        try:
            if not owner:
                return entry.future.result()
            return self._run_owner(key, entry, url, loader)
        finally:
            self._release_waiter(key, entry)

    async def get_async(
        self,
        scope,
        url,
        loader: Callable[[str], MediaSnapshot],
        executor: concurrent.futures.Executor,
    ) -> MediaSnapshot:
        """Async lookup that never holds a worker thread while waiting on an owner."""
        loop = asyncio.get_running_loop()
        key, entry, owner, scope_aborted = self._acquire_entry(scope, url, track_bypass=True)
        if scope_aborted:
            raise RequestScopeAbortedError(f"Request image scope aborted: {scope}")
        if entry is None:
            return await loop.run_in_executor(executor, loader, url)
        try:
            if not owner:
                if entry.future.done() and not entry.future.cancelled():
                    return entry.future.result()
                return await _await_shared_future(entry.future)
            with self._lock:
                if entry.aborted:
                    raise RequestScopeAbortedError(
                        f"Request image scope aborted: {scope}"
                    )
            try:
                owner_future = executor.submit(self._run_owner, key, entry, url, loader)
            except BaseException as exc:
                self._fail_owner(key, entry, exc)
                raise
            with self._lock:
                entry.owner_future = owner_future
                if entry.aborted:
                    # release_scope already claimed the shared future.
                    owner_future.cancel()
            return await _await_shared_future(entry.future)
        finally:
            self._release_waiter(key, entry)
