"""Asynchronous feature consumer and request lifecycle; no engine dependencies."""

import asyncio
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from uuid import uuid4

import anyio
import msgspec
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import (
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)

from . import (
    DEFAULT_INPUT_SCORE_CACHE_BYTES,
    DEFAULT_RECURRENT_BYTES,
    DEFAULT_REQUEST_STATE_BYTES,
    DEFAULT_STATE_STORE_BYTES,
)
from .contract import Gap, RequestStart, Rows, decoder
from .delivery import Scores, Snapshot
from .pending import PendingRows
from .scorers import ScoreResult
from .store import PrefixStore, namespace


class AmbiguousRequest(ValueError):
    pass


@dataclass
class Request:
    key: str
    prompt_len: int
    root: bytes
    tokens: list[int]
    next_position: int
    prefix: tuple[tuple[int, int], ...]
    scores: list[Scores]
    input_scores: list[Scores] = field(default_factory=list)
    input_prefix: bytes = b""
    aliases: set[str] = field(default_factory=set)
    producers: dict[str, int] = field(default_factory=dict)
    cache_page_sizes: dict[str, int | None] = field(default_factory=dict)
    active_producers: set[str] = field(default_factory=set)
    pending_gaps: dict[tuple[str, int], int] = field(default_factory=dict)
    history: list | None = None
    awaiting_prefill: bool = False
    pending: PendingRows = field(default_factory=PendingRows)
    pending_bytes: int = 0
    unavailable: str | None = None
    gap_position: int | None = None
    waiting_since: float | None = None
    prefix_progress_position: int = 0
    last_progress: float | None = None
    end_time: float | None = None
    output_length: int | None = None
    terminal: bool = False
    replay_floor: int = 0
    store_counted: bool = False
    missing_origin: tuple[int, int] | None = None
    failed_at: float | None = None
    last_seen: float = 0.0
    incarnation: str = field(default_factory=lambda: uuid4().hex)
    pins: int = 0
    expired: bool = False
    accounted_bytes: int = 0


class Sidecar:
    def __init__(
        self,
        scorers,
        *,
        state_store_bytes=DEFAULT_STATE_STORE_BYTES,
        state_store_protected_fraction=0.5,
        input_score_cache_bytes=None,
        pending_bytes=64 << 20,
        request_state_bytes=DEFAULT_REQUEST_STATE_BYTES,
        wait_seconds=5.0,
        retain_seconds=300.0,
        max_batch_rows=16384,
        idle_seconds=300.0,
        clock=time.monotonic,
    ):
        if not scorers or min(pending_bytes, request_state_bytes, max_batch_rows) <= 0:
            raise ValueError("scorers and positive queue/batch bounds are required")
        if wait_seconds <= 0 or retain_seconds < 0 or idle_seconds <= 0:
            raise ValueError("invalid wait or retention duration")
        self.scorers = dict(scorers)
        self.instance_id = uuid4().hex
        self.identities = tuple(s.compatibility_id for s in self.scorers.values())
        self.history_window = max(1, *(s.history_window for s in self.scorers.values()))
        if input_score_cache_bytes is None:
            input_score_cache_bytes = min(
                DEFAULT_INPUT_SCORE_CACHE_BYTES,
                max(0, state_store_bytes - DEFAULT_RECURRENT_BYTES),
            )
        self.store = PrefixStore(
            state_store_bytes,
            protected_fraction=state_store_protected_fraction,
            input_score_cache_bytes=input_score_cache_bytes,
        )
        self.pending_limit = pending_bytes
        self.request_limit = request_state_bytes
        self.request_bytes = 0
        self.active, self.retained, self.pinned = {}, OrderedDict(), {}
        self.wait_seconds, self.retain_seconds = wait_seconds, retain_seconds
        self.max_batch_rows = max_batch_rows
        self.idle_seconds = idle_seconds
        self._cursor = 0
        self.clock = clock
        self.requests, self.aliases, self.sequences = {}, {}, {}
        self.lag = deque(maxlen=10000)
        self.local_lag = deque(maxlen=10000)
        self.gaps = self.dropped_rows = self.errors = 0

    def _account(self, request):
        # Logical ownership budget; allocator caches and transport buffers still
        # require an ordinary process/container memory limit.
        size = 0
        if not request.expired or request.pins:
            size = (
                4096
                + 36 * len(request.tokens)
                + 128 * len(request.prefix)
                + request.pending_bytes
                + sum(256 + 4 * len(p) for p, _ in request.pending_gaps)
            )
            size += sum(
                len(s.valid) + len(s.values) * 4
                for s in (*request.scores, *request.input_scores)
            )
            size += len(request.input_prefix)
            storages = {}
            for history in request.history or ():
                for value in (
                    vars(history).values() if hasattr(history, "__dict__") else ()
                ):
                    if isinstance(value, torch.Tensor):
                        storage = value.untyped_storage()
                        storages[(value.device, storage.data_ptr())] = storage.nbytes()
            size += sum(storages.values())
        self.request_bytes += size - request.accounted_bytes
        request.accounted_bytes = size

    def _retire(self, request):
        if self.active.get(request.key) is request:
            del self.active[request.key]
        self.retained.setdefault(request.incarnation, (self.clock(), request))
        self._account(request)

    def _expire(self, request):
        self.retained.pop(request.incarnation, None)
        if self.requests.get(request.key) is request:
            del self.requests[request.key]
            for rid in request.aliases:
                keys = self.aliases.get(rid)
                if keys is not None:
                    keys.discard(request.key)
                    if not keys:
                        del self.aliases[rid]
        request.expired = True
        self._account(request)

    def _enforce_budget(self):
        while self.request_bytes > self.request_limit:
            victim = next((r for _, r in self.retained.values() if not r.pins), None)
            if victim is not None:
                self._expire(victim)
            elif self.active:
                victim = max(self.active.values(), key=lambda r: r.accounted_bytes)
                self._fail(victim, "request_state_overflow")
            else:
                break  # Pinned terminal streams release their charge on close.

    def pin(self, rid):
        request = self.resolve(rid)
        request.pins += 1
        self.pinned[request.incarnation] = request
        return request

    def unpin(self, request):
        request.pins -= 1
        if not request.pins:
            self.pinned.pop(request.incarnation, None)
        self._account(request)

    def _alias(self, request, rid):
        keys = self.aliases.setdefault(rid, set())
        if (
            keys
            and request.key not in keys
            and all(
                self.requests[key].terminal or self.requests[key].unavailable
                for key in keys
            )
        ):
            keys.clear()
        keys.add(request.key)
        request.aliases.add(rid)

    def _fail(self, request, reason, position=None):
        if request.unavailable is None:
            request.unavailable = reason
            request.failed_at = self.clock()
            request.gap_position = (
                request.next_position if position is None else position
            )
            request.pending.clear()
            request.pending_bytes = 0
            request.history = None
            request.prefix = ()
            request.tokens.clear()
            for scores in request.scores:
                scores.invalidate(
                    max(request.gap_position, request.replay_floor)
                    - request.prompt_len
                    + 1
                )
            for scores in request.input_scores:
                scores.invalidate(max(request.gap_position, request.replay_floor))
            self._retire(request)

    def receive(self, envelope, received=None):
        self._receive(envelope, self.clock() if received is None else received)
        request = self.requests.get(envelope.message.key)
        if request is not None:
            self._account(request)
        self._enforce_budget()

    def _missing_request(self, message):
        request = Request(
            key=message.key,
            prompt_len=getattr(message, "prompt_len", 0),
            root=b"",
            tokens=[],
            next_position=0,
            prefix=(),
            scores=[Scores(len(s.outputs)) for s in self.scorers.values()],
            producers={message.producer_id: message.epoch},
            active_producers={message.producer_id},
            last_seen=self.clock(),
        )
        self.requests[message.key] = request
        self._alias(request, getattr(message, "rid", message.key))
        return request

    def _receive(self, envelope, received):
        message = envelope.message
        producer = message.producer_id
        expected = self.sequences.get(producer, envelope.sequence - 1) + 1
        if envelope.sequence < expected:
            return
        if envelope.sequence != expected:
            self.gaps += 1
            for request in self.requests.values():
                if producer in request.active_producers and not request.terminal:
                    self._fail(request, "transport_gap")
        self.sequences[producer] = envelope.sequence
        if isinstance(message, RequestStart):
            self._start(message)
        elif isinstance(message, Gap):
            self.gaps += 1
            if message.key == "*":
                for request in self.requests.values():
                    if not request.terminal and producer in request.active_producers:
                        self._fail(request, "export_gap", message.position)
            elif (request := self.requests.get(message.key)) is None:
                self._fail(
                    self._missing_request(message), "export_gap", message.position
                )
            else:
                epoch = request.producers.get(producer)
                if epoch is None or message.epoch > epoch:
                    # A PD half or a new admission may not have arrived yet.
                    scope = (producer, message.epoch)
                    request.pending_gaps[scope] = min(
                        request.pending_gaps.get(scope, message.position),
                        message.position,
                    )
                elif (
                    message.epoch == epoch
                    and producer in request.active_producers
                    and not request.terminal
                ):
                    self._fail(request, "export_gap", message.position)
        else:
            request = self.requests.get(message.key)
            if request is None:
                if isinstance(message, Rows) and message.rid and message.prompt_len > 0:
                    request = self._missing_request(message)
                    self._fail(request, "missing_start", 0)
                self.dropped_rows += (
                    len(message.token_ids) if isinstance(message, Rows) else 0
                )
                return
            if request.producers.get(producer) != message.epoch:
                return
            request.last_seen = self.clock()
            if isinstance(message, Rows):
                try:
                    self._rows(request, message, received)
                except (ValueError, RuntimeError) as error:
                    self.errors += 1
                    self._fail(request, f"invalid_features: {error}")
            elif message.reason in ("handed_off", "retracted"):
                request.active_producers.discard(producer)
            elif message.reason in ("finished", "aborted"):
                try:
                    self._set_output_length(request, message.output_length)
                except ValueError:
                    self._fail(request, "invalid_output_length")
                    return
                request.end_time = self.clock()
                if message.reason == "aborted":
                    self._fail(request, "aborted")

    @staticmethod
    def _set_output_length(request, length):
        if length < 0 or request.output_length not in (None, length):
            raise ValueError("Conflicting or negative output length")
        request.output_length = length

    def _start(self, message):
        if (
            message.cached_prefix_len != len(message.token_ids)
            or message.prompt_len < 1
            or message.cached_prefix_len < 0
        ):
            self.errors += 1
            return
        root = namespace(message.model_id, message.compatibility_ids)
        request = self.requests.get(message.key)
        aliases = set() if request is None else request.aliases.copy()
        pending_gaps = {} if request is None else request.pending_gaps.copy()
        if request is not None and (
            request.terminal
            or (message.role == "aggregated" and request.end_time is not None)
        ):
            if message.role != "aggregated":
                if root == request.root and message.prompt_len == request.prompt_len:
                    self._alias(request, message.rid)
                return  # A delayed PD half must not reopen a completed room.
            if not request.terminal:
                self._fail(request, "request_id_reused")
            request = None  # Generation may finish before its scores are ready.
        if (
            request is not None
            and (
                request.unavailable == "missing_start"
                or (request.unavailable == "export_gap" and not request.root)
            )
            and message.producer_id in request.producers
            and message.epoch > request.producers[message.producer_id]
            and message.cached_prefix_len <= message.prompt_len
        ):
            # A fresh admission can recover a lost start before output scoring.
            request = None
        if request is None:
            request = Request(
                key=message.key,
                prompt_len=message.prompt_len,
                root=root,
                tokens=list(message.token_ids),
                next_position=message.cached_prefix_len,
                prefix=message.history_origins,
                scores=[Scores(len(s.outputs)) for s in self.scorers.values()],
                waiting_since=self.clock(),
                awaiting_prefill=message.role == "decode",
                pending_gaps=pending_gaps,
            )
            old = self.requests.get(message.key)
            if old is not None:
                self._expire(old)
            self.requests[message.key] = request
            self.active[message.key] = request
        elif not request.root:
            # Retain a failure that preceded its admission, but expose its alias.
            if message.epoch < request.producers.get(message.producer_id, -1):
                return
            request.root, request.prompt_len = root, message.prompt_len
        elif request.root != root or request.prompt_len != message.prompt_len:
            self._fail(request, "incompatible_start")
        elif message.epoch < request.producers.get(message.producer_id, -1):
            return
        else:
            common = min(len(request.tokens), len(message.token_ids))
            if request.tokens[:common] != list(message.token_ids[:common]):
                self._fail(request, "prefix_conflict")
            # Recomputed epochs have new state, but previously delivered scores
            # remain immutable. PD may also supply its uncached beginning late.
            restarted = message.epoch > request.producers.get(
                message.producer_id, message.epoch
            )
            if restarted:
                request.replay_floor = max(request.replay_floor, request.next_position)
            if restarted or (
                request.history is None
                and message.cached_prefix_len < request.next_position
            ):
                request.next_position = message.cached_prefix_len
                request.prefix = message.history_origins
                request.history = None
                request.store_counted = False
                request.waiting_since = self.clock()
                if restarted:
                    request.pending.clear()
                    request.pending_bytes = 0
            elif request.history is None and message.history_origins:
                request.prefix = message.history_origins
        request.aliases.update(aliases | {message.rid})
        self._alias(request, message.rid)
        request.cache_page_sizes[message.producer_id] = message.cache_page_size
        request.producers[message.producer_id] = message.epoch
        request.active_producers.add(message.producer_id)
        request.last_seen = self.clock()
        gap = request.pending_gaps.pop((message.producer_id, message.epoch), None)
        request.pending_gaps = {
            (producer, epoch): position
            for (producer, epoch), position in request.pending_gaps.items()
            if producer != message.producer_id or epoch > message.epoch
        }
        if gap is not None:
            self._fail(request, "export_gap", gap)
        if message.compatibility_ids != self.identities:
            self._fail(request, "incompatible_monitors")
        if message.role == "prefill" and request.unavailable is None:
            request.awaiting_prefill = False
        if message.input_scores:
            if not request.input_scores:
                request.input_scores = [
                    Scores(len(s.outputs)) for s in self.scorers.values()
                ]
            count, remainder = divmod(len(message.input_origins), 16)
            if remainder or count > min(message.prompt_len, message.cached_prefix_len):
                self._fail(request, "invalid_input_origins")
            elif message.input_origins and not request.input_prefix:
                request.input_prefix = (
                    np.column_stack(
                        (
                            np.frombuffer(message.input_origins, dtype="<i8").reshape(
                                -1, 2
                            ),
                            message.token_ids[:count],
                        )
                    )
                    .astype(np.int64)
                    .tobytes()
                )

    def _rows(self, request, message, received):
        if request.unavailable or request.terminal:
            self.dropped_rows += len(message.token_ids)
            return
        if message.output_length is not None:
            self._set_output_length(request, message.output_length)
        if message.start_position < 0 or len(message.features) != len(self.scorers):
            raise ValueError("invalid row position or monitor count")
        if sum(len(feature.data) for feature in message.features) > self.pending_limit:
            self.dropped_rows += len(message.token_ids)
            self._fail(request, "pending_overflow", message.start_position)
            return
        tensors = []
        for feature, (name, scorer) in zip(message.features, self.scorers.items()):
            if (
                feature.name != name
                or feature.compatibility_id != scorer.compatibility_id
            ):
                raise ValueError("monitor identity mismatch")
            dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[
                feature.dtype
            ]
            rows, width = feature.shape
            if rows != len(message.token_ids) or width <= 0:
                raise ValueError("feature shape mismatch")
            if (
                len(feature.data)
                != rows * width * torch.empty((), dtype=dtype).element_size()
            ):
                raise ValueError("feature byte length mismatch")
            tensors.append(
                torch.frombuffer(bytearray(feature.data), dtype=dtype).reshape(
                    rows, width
                )
            )
        start = message.start_position
        if len(message.origins) != len(message.token_ids) or (0, 0) in message.origins:
            raise ValueError("Computed rows require nonzero origins")
        if len(message.history_origins) != min(start, self.history_window):
            raise ValueError("Computed rows require the selected cached history")
        overlap = max(0, min(len(message.token_ids), len(request.tokens) - start))
        if request.tokens[start : start + overlap] != list(message.token_ids[:overlap]):
            raise ValueError("replayed token mismatch")
        skip = max(0, request.next_position - start)
        for offset, origin in enumerate(message.origins[:skip]):
            if not self.store.matches(
                request.root,
                origin,
                start + offset,
                message.token_ids[offset],
            ):
                raise ValueError(
                    "Replayed computation is unknown; a new admission is required"
                )
        request.pending.add(
            start + skip,
            message.token_ids[skip:],
            tuple(t[skip:] for t in tensors),
            message.export_timestamp,
            received,
            message.origins[skip:],
            (message.history_origins + message.origins[:skip])[-self.history_window :],
            self.history_window,
            request.cache_page_sizes.get(message.producer_id),
        )
        request.pending_bytes = request.pending.bytes
        if request.pending_bytes > self.pending_limit:
            self.dropped_rows += len(message.token_ids)
            self._fail(request, "pending_overflow", start)
            return
        if (
            request.waiting_since is None
            and request.pending
            and request.next_position not in request.pending
        ):
            request.waiting_since = self.clock()

    def _restore(self, request):
        # Restore the rows actually selected by this forward, not another
        # computation with the same tokens. A pooled window may mix origins.
        if request.awaiting_prefill:
            return False
        position = request.next_position
        protect = any(request.cache_page_sizes.values())
        if position in request.pending:
            batch = request.pending.peek(position, 1)
            selected = batch.history_origins
            protect = batch.cache_page_size is not None
            if request.prefix != selected:
                request.prefix = selected
                request.history = None
                request.store_counted = False
        if request.history is not None:
            return True
        needs_state = any(s.history_window for s in self.scorers.values())
        if position == 0 or (not needs_state and position != request.prompt_len):
            request.history = [
                scorer.empty_history()
                if position == 0
                else scorer.restore_history(position, {})
                for scorer in self.scorers.values()
            ]
        else:
            count = min(position, self.history_window)
            if len(request.prefix) != count or (0, 0) in request.prefix:
                return False
            records = self.store.restore(
                request.root,
                request.prefix,
                position - count,
                request.tokens[position - count : position],
                count_lookup=not request.store_counted,
                protect=protect,
            )
            request.store_counted = True
            request.missing_origin = self.store.missing(request.root, request.prefix)
            if records is None:
                return False
            histories = []
            for i, scorer in enumerate(self.scorers.values()):
                rows = (
                    {
                        name: value[-scorer.history_window :].to(scorer.device)
                        for name, value in records.states[i].items()
                    }
                    if scorer.history_window
                    else {}
                )
                histories.append(scorer.restore_history(position, rows))
                if position == request.prompt_len:
                    request.scores[i].put(0, records.scores[i][-1])
            request.history = histories
        request.waiting_since = None
        request.prefix_progress_position = 0
        request.missing_origin = None
        return True

    def _prefix_dependencies(self, requests):
        """Share one pending-row scan among all waiters for each computation."""
        needed = {}
        for request in requests:
            if (
                request.history is None
                and not request.unavailable
                and not request.awaiting_prefill
                and request.missing_origin is not None
            ):
                needed.setdefault(request.root, {}).setdefault(
                    request.missing_origin, []
                ).append(request)
        dependencies = {}
        for producer in self.active.values():
            waiting = needed.get(producer.root)
            if producer.unavailable or not waiting:
                continue
            for origin, position in producer.pending.origin_positions(waiting):
                unresolved = []
                for request in waiting[origin]:
                    if producer is request or position >= request.next_position:
                        unresolved.append(request)
                    else:
                        dependencies[request.key] = producer
                if unresolved:
                    waiting[origin] = unresolved
                else:
                    del waiting[origin]
        return dependencies

    @staticmethod
    def _prefix_progress(producer, dependencies, boundary):
        progress = (0, None)
        # Selected history precedes the consumer boundary, so dependencies
        # always point toward a lower unscored position.
        while producer is not None and not producer.unavailable:
            boundary = min(boundary, producer.next_position)
            if producer.last_progress is not None and boundary > progress[0]:
                progress = (boundary, producer.last_progress)
            producer = dependencies.get(producer.key)
        return progress

    def tick(self, max_requests=None):
        now = self.clock()
        while self.retained:
            retained_since, request = next(iter(self.retained.values()))
            if now - retained_since < self.retain_seconds:
                break
            self._expire(request)
        requests = list(self.active.values())
        start = self._cursor % max(1, len(requests))
        requests = requests[start:] + requests[:start]
        self._cursor = start + 1
        ready = []
        for request in requests:
            if not request.pending and now - request.last_seen >= self.idle_seconds:
                self._fail(request, "producer_idle")
            if not request.unavailable:
                try:
                    if (
                        self._restore(request)
                        and request.next_position in request.pending
                    ):
                        ready.append(request)
                except (ValueError, RuntimeError) as error:
                    self.errors += 1
                    self._fail(request, f"scoring_error: {error}")
        ready = [request for request in ready if not request.unavailable]
        dependencies = self._prefix_dependencies(requests)
        priority = {producer.key for producer in dependencies.values()}
        limit = min(self.max_batch_rows, len(ready))
        if max_requests is not None:
            limit = max(0, min(limit, max_requests))
        if len(ready) > limit:
            # Reserve rotating admission before using spare slots for producers.
            fair = min(limit, max(1, limit // 2))
            selected = (
                ready[:fair]
                + sorted(ready[fair:], key=lambda request: request.key not in priority)[
                    : limit - fair
                ]
            )
            admitted = {request.key for request in selected}
            waiting = {request.key for request in ready} - admitted
            if limit:
                self._cursor = start + next(
                    i for i, request in enumerate(requests) if request.key in waiting
                )
            ready = selected
        self._score_batch(ready, priority)
        now = self.clock()
        for request in requests:
            if not request.unavailable:
                # Retry after scoring: a producer may have just supplied this
                # boundary, even after generation finished and handed off.
                if request.history is None:
                    try:
                        self._restore(request)
                    except (ValueError, RuntimeError) as error:
                        self.errors += 1
                        self._fail(request, f"scoring_error: {error}")
                if request.history is None:
                    position, progress = self._prefix_progress(
                        dependencies.get(request.key),
                        dependencies,
                        request.next_position,
                    )
                    if position > request.prefix_progress_position:
                        # A fresh producer at the same prefix is not progress.
                        request.prefix_progress_position = position
                        request.waiting_since = max(
                            now
                            if request.waiting_since is None
                            else request.waiting_since,
                            progress,
                        )
                expected = (
                    request.prompt_len - 1 + request.output_length
                    if request.output_length is not None
                    else None
                )
                missing = request.history is None or (
                    request.next_position not in request.pending
                    and (
                        request.pending
                        or (expected is not None and request.next_position < expected)
                    )
                )
                if missing:
                    if request.waiting_since is None:
                        request.waiting_since = now
                    if now - request.waiting_since >= self.wait_seconds:
                        self._fail(
                            request,
                            "missing_prefix"
                            if request.history is None
                            else "missing_rows",
                        )
            if request.end_time is not None and not request.terminal:
                expected = request.prompt_len - 1 + request.output_length
                if request.unavailable or (
                    request.history is not None
                    and request.next_position >= expected
                    # Final Rows precedes RequestEnd; drain its cached tail too.
                    and not request.pending
                ):
                    request.terminal = True
                    request.pending.clear()
                    request.pending_bytes = 0
                    request.history = None
                    request.prefix = ()
                    request.tokens.clear()
                    request.end_time = now
                    self._retire(request)
            self._account(request)
        self._enforce_budget()

    def _score_batch(self, requests, priority=()):
        if not requests:
            return
        available = [
            request.pending.contiguous_length(
                request.next_position, self.max_batch_rows
            )
            for request in requests
        ]
        # Protect decode and unrelated prefills, then spend the unused budget on
        # contiguous chunks. Round-robin order ages work; dependencies go first.
        quantum = max(1, min(32, self.max_batch_rows // len(requests)))
        widths = [min(count, quantum) for count in available]
        remaining = self.max_batch_rows - sum(widths)
        for i in sorted(
            range(len(requests)), key=lambda i: requests[i].key not in priority
        ):
            extra = min(remaining, available[i] - widths[i])
            widths[i] += extra
            remaining -= extra
        prepared = []
        for request, width in zip(requests, widths, strict=True):
            try:
                prepared.append(
                    (request, request.pending.peek(request.next_position, width))
                )
            except (ValueError, RuntimeError) as error:
                self.errors += 1
                self._fail(request, f"invalid_features: {error}")
        if not prepared:
            return
        requests, batches = zip(*prepared, strict=True)
        results = [[] for _ in requests]
        host_results = [[] for _ in requests]
        for i, scorer in enumerate(self.scorers.values()):
            features = []
            for batch in batches:
                try:
                    value = batch.tensors[i]
                    features.append(
                        value if torch.isfinite(value).all().item() else None
                    )
                except (ValueError, RuntimeError):
                    features.append(None)
            histories = [request.history[i] for request in requests]
            active = [j for j, value in enumerate(features) if value is not None]
            if active and torch.device(scorer.device).type != "cpu":
                try:
                    packed = torch.cat([features[j] for j in active]).to(scorer.device)
                    moved = packed.split([len(features[j]) for j in active])
                except RuntimeError:
                    # Let the scorer isolate a malformed feature width below.
                    for j in active:
                        try:
                            features[j] = features[j].to(scorer.device)
                        except RuntimeError:
                            features[j] = None
                    active = [j for j in active if features[j] is not None]
                else:
                    for j, value in zip(active, moved, strict=True):
                        features[j] = value
            values = [None] * len(requests)
            host_values = [None] * len(requests)
            try:
                scored = scorer.score_batch(
                    [features[j] for j in active], [histories[j] for j in active]
                )
                host = self._to_cpu_batch(scored)
                if (
                    host
                    and not torch.isfinite(torch.cat([value.scores for value in host]))
                    .all()
                    .item()
                ):
                    raise ValueError("Nonfinite batch scores require isolated replay")
                for j, value, cpu in zip(active, scored, host, strict=True):
                    values[j], host_values[j] = value, cpu
            except (ValueError, RuntimeError):
                # Isolate a malformed sequence; do not poison its batch peers.
                for j in active:
                    try:
                        values[j] = scorer.score_features(features[j], histories[j])
                        host_values[j] = self._to_cpu_batch([values[j]])[0]
                        if not torch.isfinite(host_values[j].scores).all().item():
                            host_values[j] = None
                    except (ValueError, RuntimeError):
                        pass
            for destination, value in zip(results, values, strict=True):
                destination.append(value)
            for destination, value in zip(host_results, host_values, strict=True):
                destination.append(value)
        for request, batch, values, host in zip(
            requests, batches, results, host_results, strict=True
        ):
            if any(value is None for value in host):
                self.errors += 1
                self._fail(request, "scoring_error: invalid or nonfinite scores")
                continue
            try:
                self._apply_scores(request, batch, values, host)
            except (ValueError, RuntimeError) as error:
                self.errors += 1
                self._fail(request, f"scoring_error: {error}")

    @staticmethod
    def _to_cpu_batch(results):
        if not results or not results[0].scores.is_cuda:
            return results
        # One device-to-host transfer per column, not per request/token.
        lengths = [len(result.scores) for result in results]
        scores = (
            torch.cat([result.scores for result in results])
            .to("cpu", non_blocking=True)
            .split(lengths)
        )
        state = {
            name: torch.cat([result.state_rows[name] for result in results])
            .to("cpu", non_blocking=True)
            .split(lengths)
            for name in results[0].state_rows
        }
        torch.cuda.current_stream(results[0].scores.device).synchronize()
        return [
            ScoreResult(value, {name: rows[i] for name, rows in state.items()})
            for i, value in enumerate(scores)
        ]

    def _apply_scores(self, request, batch, results, host):
        start = request.next_position
        request.history = [
            scorer.history_after(history, result)
            for scorer, history, result in zip(
                self.scorers.values(), request.history, results, strict=True
            )
        ]
        self.store.put_batch(
            request.root,
            batch.origins,
            start,
            batch.tokens,
            tuple(result.state_rows for result in host),
            tuple(result.scores for result in host),
            page_size=batch.cache_page_size,
            history_window=self.history_window,
            archive_input_scores=bool(request.input_scores),
        )
        request.prefix = (batch.history_origins + batch.origins)[-self.history_window :]
        visible_rows = (
            max(0, request.prompt_len - 1 + request.output_length - start)
            if request.output_length is not None
            else len(batch)
        )
        for scores, result in zip(request.scores, host, strict=True):
            scores.put_batch(
                start - request.prompt_len + 1, result.scores[:visible_rows]
            )
        if request.input_scores and start < request.prompt_len:
            for scores, result in zip(request.input_scores, host, strict=True):
                scores.put_batch(start, result.scores[: request.prompt_len - start])
        overlap = max(0, len(request.tokens) - start)
        request.tokens.extend(batch.tokens[overlap:])
        request.pending.consume(start, len(batch))
        request.pending_bytes = request.pending.bytes
        completed, wall = self.clock(), time.time()
        for count, exported, received in batch.timings:
            self.lag.extend([max(0.0, wall - exported)] * count)
            self.local_lag.extend([max(0.0, completed - received)] * count)
        request.next_position += len(batch)
        request.last_progress = completed
        request.waiting_since = (
            self.clock()
            if request.pending and request.next_position not in request.pending
            else None
        )

    def resolve(self, rid):
        keys = self.aliases.get(rid)
        if not keys:
            raise KeyError(rid)
        if len(keys) != 1:
            raise AmbiguousRequest("Multiple requests share this public request ID")
        key = next(iter(keys))
        return self.requests[key]

    def result(self, rid):
        return self.snapshot(rid).render()

    def render(self, rid, request):
        return self.snapshot(rid, request=request).render()

    def snapshot(self, rid, *, request=None, since=None, limit=4096, scope="output"):
        request = self.resolve(rid) if request is None else request
        if not 1 <= limit <= 4096:
            raise ValueError("limit must be between 1 and 4096")
        if scope == "input":
            return self._input_snapshot(rid, request, since, limit)
        if scope != "output":
            raise ValueError("scope must be input or output")
        available = max((len(s.valid) for s in request.scores), default=0)
        count = request.output_length
        if count is None:
            count = available
        complete = request.terminal or request.unavailable is not None
        status = "running"
        if request.unavailable:
            status = (
                "partial"
                if any(s.valid_count for s in request.scores)
                else "unavailable"
            )
        elif request.terminal:
            status = "completed"
        metadata = {
            "status": status,
            "complete": complete,
            "reason": request.unavailable,
        }
        if since is None and count > limit:
            raise ValueError(
                "Use since=0 and follow the cursor for larger score histories"
            )
        start, end = 0, count
        if since is not None:
            start = self._cursor_offset(request.incarnation, since)
            available = count if complete else min(available, count)
            if start < 0 or start > max(available, len(request.scores[0].valid)):
                raise ValueError("Cursor is outside the score history")
            end = max(start, min(available, start + limit))
            metadata.update(
                offset=start,
                cursor=f"{request.incarnation}:{end}",
                invalid_from=(
                    max(0, request.gap_position - request.prompt_len + 1)
                    if request.unavailable
                    else None
                ),
                output_length=request.output_length,
                has_more=end < available,
            )
        return self._make_snapshot(rid, request.scores, start, end, metadata)

    def _input_snapshot(self, rid, request, since, limit):
        if not request.input_scores:
            raise ValueError("Input scores were not enabled on this request's engine")
        # Scope-bound cursors cannot accidentally skip input rows when an output
        # cursor is supplied. Positions are input activation positions, unshifted.
        identity = request.incarnation + ":input"
        start = (
            int(since)
            if since is not None and since.isdecimal()
            else self._cursor_offset(identity, since)
        )
        if not 0 <= start <= request.prompt_len:
            raise ValueError("Cursor is outside the input score history")
        end = min(request.prompt_len, start + limit)
        cached = np.frombuffer(request.input_prefix, dtype=np.int64).reshape(-1, 3)
        cached_end = min(end, len(cached))
        if request.unavailable:
            cached_end = min(
                cached_end, max(request.gap_position, request.replay_floor)
            )
        if start < cached_end and not all(
            len(s.valid) >= cached_end and all(s.valid[start:cached_end])
            for s in request.input_scores
        ):
            values = self.store.scores(
                request.root,
                cached[start:cached_end, :2],
                start,
                cached[start:cached_end, 2],
                [s.width for s in request.input_scores],
            )
            for scores, value in zip(request.input_scores, values, strict=True):
                scores.put_batch(start, value)
        complete = (
            request.terminal
            or request.unavailable is not None
            or all(s.valid_count == request.prompt_len for s in request.input_scores)
            or (
                end == request.prompt_len
                and all(
                    len(s.valid) >= end and all(s.valid[start:end])
                    for s in request.input_scores
                )
            )
        )
        if not complete:
            # Do not advance a stream past scores that are still being computed.
            for scores in request.input_scores:
                end = min(end, len(scores.valid))
                missing = scores.valid.find(b"\0", start, end)
                if missing != -1:
                    end = min(end, missing)
            end = max(start, end)
        missing = complete and any(
            len(s.valid) < end or not all(s.valid[start:end])
            for s in request.input_scores
        )
        status = "running" if not complete else "completed"
        if missing:
            status = (
                "partial"
                if any(s.valid_count for s in request.input_scores)
                else "unavailable"
            )
        self._account(request)
        return self._make_snapshot(
            rid,
            request.input_scores,
            start,
            end,
            dict(
                scope="input",
                alignment="activation_position",
                input_length=request.prompt_len,
                offset=start,
                cursor=f"{identity}:{end}",
                status=status,
                complete=complete,
                reason=(request.unavailable or "missing_input_scores")
                if missing
                else None,
                invalid_from=max(request.gap_position, request.replay_floor)
                if request.unavailable
                else None,
                has_more=end < request.prompt_len and (complete or end > start),
            ),
        )

    @staticmethod
    def _cursor_offset(identity, since):
        if since in (None, "0"):
            return 0
        prefix = identity + ":"
        if not since.startswith(prefix):
            raise AmbiguousRequest("Cursor belongs to another request or score scope")
        return int(since[len(prefix) :])

    def _make_snapshot(self, rid, scores, start, end, metadata):
        return Snapshot(
            dict(rid=rid, scorer_instance_id=self.instance_id, **metadata),
            end - start,
            tuple(
                (name, scorer.outputs, *score.snapshot(start, end))
                for (name, scorer), score in zip(self.scorers.items(), scores)
            ),
        )

    def metrics(self):
        lag = sorted(self.lag)
        local_lag = sorted(self.local_lag)

        def percentile(fraction):
            return lag[min(len(lag) - 1, int(fraction * len(lag)))] if lag else 0.0

        values = {
            "score_lag_seconds_p50": percentile(0.50),
            "score_lag_seconds_p99": percentile(0.99),
            "ingress_to_score_seconds_p99": (
                local_lag[min(len(local_lag) - 1, int(0.99 * len(local_lag)))]
                if local_lag
                else 0.0
            ),
            "active_requests": len(self.active),
            "retained_requests": len(self.retained),
            "request_state_bytes": self.request_bytes,
            "pending_rows": sum(len(r.pending) for r in self.active.values()),
            "dropped_rows_total": self.dropped_rows,
            "gaps_total": self.gaps,
            "errors_total": self.errors,
            "store_hits_total": self.store.hits,
            "store_misses_total": self.store.misses,
            "store_bytes": self.store.bytes + self.store.score_blocks.bytes,
            "input_score_cache_bytes": self.store.score_blocks.bytes,
            "store_entries": len(self.store.rows),
            "store_protected_entries": len(self.store._protected),
            "store_evictions_total": self.store.evictions,
        }
        return "".join(
            f"activation_monitor_sidecar_{name} {value}\n"
            for name, value in values.items()
        )


def create_app(
    service,
    *,
    endpoint=None,
    tick_seconds=0.01,
    max_score_streams=256,
    max_snapshot_operations=64,
):
    if max_score_streams <= 0 or max_snapshot_operations <= 0:
        raise ValueError("HTTP concurrency limits must be positive")
    leases = set()

    class ScoreStream(StreamingResponse):
        def __init__(self, events, release):
            super().__init__(events, media_type="text/event-stream")
            self.release = release

        async def __call__(self, scope, receive, send):
            try:
                await super().__call__(scope, receive, send)
            finally:
                await self.release()

    @asynccontextmanager
    async def lifespan(app):
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="probe-scorer")
        app.state.worker = worker
        context = socket = None
        if endpoint:
            import zmq
            import zmq.asyncio

            context = zmq.asyncio.Context()
            socket = context.socket(zmq.PULL)
            socket.setsockopt(zmq.RCVHWM, 1024)
            socket.setsockopt(zmq.MAXMSGSIZE, service.pending_limit + (1 << 20))
            socket.bind(endpoint)

        def receive_batch(payloads):
            for payload, received in payloads:
                try:
                    service.receive(decoder.decode(payload), received)
                except (ValueError, RuntimeError):
                    service.errors += 1

        async def receive():
            while True:
                payload = await socket.recv()
                payloads = [(payload, service.clock())]
                size = len(payload)
                # Allow small request envelopes to drain between scoring steps.
                # The byte bound still limits batches of larger envelopes.
                while len(payloads) < 1024 and size < 1 << 20:
                    try:
                        payload = await socket.recv(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    payloads.append((payload, service.clock()))
                    size += len(payload)
                await call(receive_batch, payloads)

        async def process():
            while True:
                await call(service.tick)
                await asyncio.sleep(tick_seconds)

        tasks = [asyncio.create_task(process())]
        if endpoint:
            tasks.append(asyncio.create_task(receive()))
        app.state.tasks = tasks
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.gather(*(release() for release in tuple(leases)))
            if socket is not None:
                socket.close(linger=0)
                context.term()
            worker.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(HTTPException)
    async def http_error(_, error):
        return JSONResponse(
            {"detail": error.detail, "scorer_instance_id": service.instance_id},
            status_code=error.status_code,
            headers=error.headers,
        )

    snapshots = asyncio.Semaphore(max_snapshot_operations)
    streams = asyncio.Semaphore(max_score_streams)

    async def call(function, *args, **kwargs):
        return await asyncio.get_running_loop().run_in_executor(
            app.state.worker, partial(function, *args, **kwargs)
        )

    async def capture(rid, **kwargs):
        try:
            return await call(service.snapshot, rid, **kwargs)
        except KeyError:
            raise HTTPException(404, "Unknown or expired request") from None
        except AmbiguousRequest as error:
            raise HTTPException(409, str(error)) from None
        except ValueError as error:
            raise HTTPException(400, str(error)) from None

    async def encode(snapshot):
        # The actor only copies packed bytes. Rendering/encoding cannot hold up
        # ingestion, scoring, or unrelated HTTP coroutines.
        work = asyncio.create_task(
            asyncio.to_thread(lambda: msgspec.json.encode(snapshot.render()))
        )
        with anyio.CancelScope(shield=True):
            try:
                return await asyncio.shield(work)
            except asyncio.CancelledError:
                # Keep the HTTP admission charge until its immutable snapshot
                # is no longer owned by a running serialization worker.
                await asyncio.shield(work)
                raise

    @app.get("/v1/monitor_scores/{rid}")
    async def scores(
        rid: str, since: str | None = None, limit: int = 4096, scope: str = "output"
    ):
        async with snapshots:
            value = await capture(rid, since=since, limit=limit, scope=scope)
            return Response(await encode(value), media_type="application/json")

    @app.get("/v1/monitor_scores/{rid}/stream")
    async def score_stream(
        rid: str, since: str = "0", limit: int = 4096, scope: str = "output"
    ):
        if streams.locked():
            raise HTTPException(503, "Too many active score streams")
        await streams.acquire()
        pinned = asyncio.create_task(call(service.pin, rid))
        cleanup = None

        async def unpin():
            try:
                request = await pinned
                await call(service.unpin, request)
            except (KeyError, AmbiguousRequest):
                pass
            finally:
                streams.release()
                leases.discard(release)

        async def release():
            nonlocal cleanup
            if cleanup is None:
                cleanup = asyncio.create_task(unpin())
            with anyio.CancelScope(shield=True):
                await asyncio.shield(cleanup)

        leases.add(release)
        try:
            try:
                request = await asyncio.shield(pinned)
            except KeyError:
                raise HTTPException(404, "Unknown or expired request") from None
            except AmbiguousRequest as error:
                raise HTTPException(409, str(error)) from None
            first = await capture(
                rid, request=request, since=since, limit=limit, scope=scope
            )
        except BaseException:
            await release()
            raise

        async def events():
            value, cursor, previous = first, since, None
            try:
                while True:
                    signature = {
                        k: v for k, v in value.metadata.items() if k != "offset"
                    }
                    if signature != previous:
                        encoded = (await encode(value)).decode()
                        yield f"event: scores\ndata: {encoded}\n\n"
                        previous = signature
                    cursor = value.metadata["cursor"]
                    if value.metadata["complete"] and not value.metadata["has_more"]:
                        yield "data: [DONE]\n\n"
                        break
                    if not value.metadata["has_more"]:
                        await asyncio.sleep(tick_seconds)
                    value = await capture(
                        rid, request=request, since=cursor, limit=limit, scope=scope
                    )
            finally:
                await release()

        return ScoreStream(events(), release)

    @app.get("/v1/monitor_scores")
    async def lookup(
        rid: str,
        stream: bool = False,
        since: str | None = None,
        limit: int = 4096,
        scope: str = "output",
    ):
        # Query lookup also accepts IDs containing slashes or an empty string.
        return (
            await score_stream(rid, since or "0", limit, scope)
            if stream
            else await scores(rid, since, limit, scope)
        )

    @app.get("/health")
    async def health():
        if any(task.done() for task in app.state.tasks):
            raise HTTPException(status_code=503, detail="Sidecar worker stopped")
        return {"status": "ok", "scorer_instance_id": service.instance_id}

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics():
        return await call(service.metrics)

    return app
