"""HTTP encoder affinity and short-lived backpressure, owned by each receiver.

Loads use the larger of local in-flight and remote pending counts to avoid
counting this P's requests twice. Queue wait is normalized to the same overload
watermark. P timestamps feedback on receipt with its monotonic clock, avoiding
clock skew between E and P. Feedback decays linearly to zero over its TTL.
Failed encoders cool down for the TTL, independently of their load or header
capability. If all encoders are cooling down, keep ordinary dispatch possible.
Scan the full rendezvous order and skip a candidate only when it is overloaded
and significantly busier than the least-loaded later candidate. This preserves
early affinity under uniform overload. Each adjacent hop enters overflow at
the configured watermark/ratio and leaves at half the watermark and half the
ratio margin. Hop hysteresis uses at most N * (N - 1) entries, never image keys.
By default, one receiver-wide EMA estimates service time from successful HTTP
round trips minus the reported queue wait. The queue watermark is 1.5x that
estimate, bounded to 100-1000 ms. It stays at 150 ms until the first timed
sample. An explicit constructor watermark disables adaptation.
"""

import base64
import binascii
import hashlib
import json
import math
import random
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Sequence

PENDING_HEADER = "X-SGLang-Encoder-Pending"
QUEUE_WAIT_HEADER = "X-SGLang-Encoder-Queue-Wait-Ms"

DEFAULT_PENDING_THRESHOLD = 8
MIN_PENDING_THRESHOLD = 2
DEFAULT_LOAD_RATIO = 2.0
DEFAULT_FEEDBACK_TTL = 5.0
DEFAULT_QUEUE_WAIT_THRESHOLD_MS = 150.0
MIN_QUEUE_WAIT_THRESHOLD_MS = 100.0
MAX_QUEUE_WAIT_THRESHOLD_MS = 1000.0
QUEUE_WAIT_SERVICE_FACTOR = 1.5
SERVICE_TIME_EMA_ALPHA = 0.2


def needs_inline_image_hash(item: Mapping) -> bool:
    """Return True if computing the affinity key requires base64 decoding + hashing."""
    content_hash = item.get("content_hash")
    if isinstance(content_hash, str) and content_hash:
        return False
    source = item.get("url")
    if not isinstance(source, str) or source.startswith(
        ("http://", "https://", "file://")
    ):
        return False
    if source.startswith("data:"):
        prefix, separator, _ = source.partition(",")
        return bool(separator and prefix.lower().endswith(";base64"))
    return bool(source)


def image_affinity_key(item: Mapping) -> Optional[str]:
    """Hash content and every preprocessing option; never fetch external URLs."""
    content_hash = item.get("content_hash")
    if not isinstance(content_hash, str) or not content_hash:
        source = item.get("url")
        if not isinstance(source, str) or source.startswith(
            ("http://", "https://", "file://")
        ):
            return None
        if source.startswith("data:"):
            prefix, separator, source = source.partition(",")
            if not separator or not prefix.lower().endswith(";base64"):
                return None
        try:
            payload = base64.b64decode("".join(source.split()), validate=True)
        except (ValueError, binascii.Error):
            return None
        if not payload:
            return None
        content_hash = "sha256:" + hashlib.sha256(payload).hexdigest()
    elif content_hash.startswith("sha256:"):
        # Match the public content_hash representation, including upper-case
        # hex digits. Opaque routing labels retain their existing behavior.
        digest = content_hash[len("sha256:") :]
        if len(digest) == 64 and all(c in "0123456789abcdefABCDEF" for c in digest):
            content_hash = "sha256:" + digest.lower()
    options = {
        key: value
        for key, value in item.items()
        if key not in ("url", "content_hash", "modality") and value is not None
    }
    try:
        canonical = json.dumps(
            [content_hash, options],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(canonical.encode()).hexdigest()


def rendezvous_order(key: str, urls: Sequence[str]) -> list[str]:
    """Rank endpoint identities independently of discovery order or Python hash."""
    return sorted(
        {url.rstrip("/") for url in urls},
        key=lambda url: (hashlib.sha256(f"{key}\0{url}".encode()).digest(), url),
        reverse=True,
    )


@dataclass(frozen=True)
class _Feedback:
    pending: float
    queue_wait_ms: float
    observed_at: float


class EncoderAffinityRouter:
    def __init__(
        self,
        pending_threshold: int = DEFAULT_PENDING_THRESHOLD,
        queue_wait_threshold_ms: Optional[float] = None,
        load_ratio: float = DEFAULT_LOAD_RATIO,
        feedback_ttl: float = DEFAULT_FEEDBACK_TTL,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._adaptive_queue_wait = queue_wait_threshold_ms is None
        if queue_wait_threshold_ms is None:
            queue_wait_threshold_ms = DEFAULT_QUEUE_WAIT_THRESHOLD_MS
        values = (pending_threshold, queue_wait_threshold_ms, load_ratio, feedback_ttl)
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError(
                "Encoder affinity thresholds and TTL must be finite and > 0"
            )
        if load_ratio <= 1:
            raise ValueError("Encoder affinity load ratio must be > 1")
        self.pending_threshold = pending_threshold
        self.queue_wait_threshold_ms = queue_wait_threshold_ms
        self.load_ratio = load_ratio
        self.feedback_ttl = feedback_ttl
        self._service_ms_ema: Optional[float] = None
        self._clock = clock
        # Planning calls available_urls() and select() under one outer lock.
        self._lock = threading.RLock()
        self._feedback: dict[str, _Feedback] = {}
        self._failures: dict[str, float] = {}
        self._in_flight: Counter[str] = Counter()
        self._reserved: Counter[str] = Counter()
        # Directed adjacent hops, shared across image keys: O(N^2) state.
        self._overflow: dict[tuple[str, str], float] = {}

    @classmethod
    def from_env(cls):
        from sglang.srt.environ import envs

        batch_size = envs.SGLANG_ENCODER_MAX_BATCH_SIZE.get()
        if batch_size is None:
            batch_size = DEFAULT_PENDING_THRESHOLD
        return cls(pending_threshold=max(MIN_PENDING_THRESHOLD, batch_size))

    def observe_headers(
        self,
        url: str,
        headers: Mapping[str, str],
        *,
        successful: bool = True,
        request_started_at: Optional[float] = None,
    ) -> None:
        url = url.rstrip("/")
        headers = {key.lower(): value for key, value in headers.items()}
        try:
            pending = float(headers[PENDING_HEADER.lower()])
            wait = float(headers[QUEUE_WAIT_HEADER.lower()])
            if not all(
                math.isfinite(value) and value >= 0 for value in (pending, wait)
            ):
                raise ValueError("invalid encoder load")
        except (KeyError, TypeError, ValueError, OverflowError):
            sample = None
        else:
            sample = (pending, wait)
        with self._lock:
            # A successful encode ends cooldown even without load headers.
            # A late response to older work cannot clear a newer failure.
            failure_at = self._failures.get(url)
            if (
                successful
                and failure_at is not None
                and (request_started_at is None or request_started_at >= failure_at)
            ):
                self._failures.pop(url, None)
            if sample is None:
                self._feedback.pop(url, None)
                return
            now = self._clock()
            self._feedback[url] = _Feedback(*sample, now)
            if (
                successful
                and self._adaptive_queue_wait
                and request_started_at is not None
            ):
                elapsed_ms = (now - request_started_at) * 1000.0
                if not math.isfinite(elapsed_ms) or elapsed_ms < 0:
                    return
                # A snapshot from another batch or DP rank can exceed this RTT.
                service_ms = max(0.0, elapsed_ms - wait)
                self._service_ms_ema = (
                    service_ms
                    if self._service_ms_ema is None
                    else (1.0 - SERVICE_TIME_EMA_ALPHA) * self._service_ms_ema
                    + SERVICE_TIME_EMA_ALPHA * service_ms
                )
                self.queue_wait_threshold_ms = min(
                    MAX_QUEUE_WAIT_THRESHOLD_MS,
                    max(
                        MIN_QUEUE_WAIT_THRESHOLD_MS,
                        QUEUE_WAIT_SERVICE_FACTOR * self._service_ms_ema,
                    ),
                )

    def record_failure(self, url: str) -> None:
        with self._lock:
            self._failures[url.rstrip("/")] = self._clock()

    def record_delivery_timeout(self, request, missing_parts) -> None:
        """Resolve scheduler part indices against the original dispatch snapshot."""
        if not request.encoder_urls or not request.num_items_assigned:
            return
        parts = (
            url
            for counts in request.num_items_assigned.values()
            for url, count in zip(request.encoder_urls, counts)
            if count
        )
        missing = set(missing_parts)
        for url in {url for i, url in enumerate(parts) if i in missing}:
            self.record_failure(url)

    def plan_and_reserve(self, planner: Callable, reservation: Counter):
        """Publish one reservation per nonempty HTTP part before unlocking."""
        with self._lock:
            urls, assigned = planner()
            reservation.update(
                url.rstrip("/")
                for counts in assigned.values()
                for url, count in zip(urls, counts)
                if count
            )
            self._reserved.update(reservation)
            return urls, assigned

    def release_reservation(self, reservation: Counter) -> None:
        """Release only parts whose HTTP coroutine never started."""
        with self._lock:
            for url, count in reservation.items():
                self._reserved[url] -= count
                if not self._reserved[url]:
                    del self._reserved[url]
            reservation.clear()

    def start_request(self, url: str, reservation: Optional[Counter] = None) -> float:
        url = url.rstrip("/")
        with self._lock:
            if reservation is not None and reservation[url]:
                reservation[url] -= 1
                self._reserved[url] -= 1
                if not self._reserved[url]:
                    del self._reserved[url]
                if not reservation[url]:
                    del reservation[url]
            self._in_flight[url] += 1
            return self._clock()

    def finish_request(self, url: str) -> None:
        url = url.rstrip("/")
        with self._lock:
            self._in_flight[url] -= 1
            if self._in_flight[url] <= 0:
                self._in_flight.pop(url, None)

    def _load(self, url: str, now: float, projected: Counter) -> float:
        sample = self._feedback[url]
        decay = max(0.0, 1.0 - (now - sample.observed_at) / self.feedback_ttl)
        # Remote pending can already include local in-flight requests. Deduplicate
        # those first, then add shards planned here but not submitted to E yet.
        pending = (
            max(self._in_flight[url], decay * sample.pending)
            + self._reserved[url]
            + projected[url]
        )
        return max(
            pending / self.pending_threshold,
            decay * sample.queue_wait_ms / self.queue_wait_threshold_ms,
        )

    def _select_bounded(
        self, order: Sequence[str], now: float, projected: Counter
    ) -> str:
        """Find the first bounded candidate; caller holds the router lock."""
        loads = [self._load(url, now, projected) for url in order]
        suffix_min = loads.copy()
        for index in range(len(loads) - 2, -1, -1):
            suffix_min[index] = min(loads[index], suffix_min[index + 1])

        for index, candidate in enumerate(order[:-1]):
            # The comparison uses the entire suffix. Key hysteresis by the
            # adjacent hop so a change of minimum does not reset that hop.
            hop = (candidate, order[index + 1])
            overflowing = hop in self._overflow
            watermark = 0.5 if overflowing else 1.0
            ratio = (
                1.0 + (self.load_ratio - 1.0) / 2.0 if overflowing else self.load_ratio
            )
            if loads[index] >= watermark and loads[index] >= ratio * max(
                suffix_min[index + 1], 1.0 / self.pending_threshold
            ):
                self._overflow[hop] = now
            else:
                self._overflow.pop(hop, None)
                return candidate
        return order[-1]

    def _available_urls(self, urls: Sequence[str], now: float) -> list[str]:
        """Filter cooling endpoints in discovery order. Caller holds the lock."""
        identities = {url.rstrip("/") for url in urls}
        self._failures = {
            url: ts
            for url, ts in self._failures.items()
            if url in identities and now - ts < self.feedback_ttl
        }
        return [url for url in urls if url.rstrip("/") not in self._failures]

    def available_urls(self, urls: Sequence[str]) -> list[str]:
        """Keep ordinary dispatch possible when every encoder is cooling down."""
        with self._lock:
            return self._available_urls(urls, self._clock()) or list(urls)

    def select(
        self,
        keys: Sequence[Optional[str]],
        urls: Sequence[str],
        fallback: Sequence[str],
    ) -> list[str]:
        """Select in image order, accounting for additional contiguous shards.

        Endpoints first learn capabilities from ordinary random dispatches.
        Expiring a sample removes its pressure, while retaining that capability.
        """
        identities = {url.rstrip("/") for url in urls}
        representatives = {url.rstrip("/"): url for url in urls}
        with self._lock:
            self._feedback = {
                url: sample
                for url, sample in self._feedback.items()
                if url in identities
            }
            now = self._clock()
            self._overflow = {
                pair: ts
                for pair, ts in self._overflow.items()
                if set(pair) <= identities and now - ts < self.feedback_ttl
            }
            available = self._available_urls(list(representatives), now)
            if not available:
                return list(fallback)
            # Compatibility only applies to available encoders. An endpoint
            # can fail before we ever learn its header capability.
            can_rank = len(available) > 1 and all(
                url in self._feedback for url in available
            )
            fallback_replacements: dict[str, str] = {}
            projected: Counter[str] = Counter()
            selected: list[str] = []
            for key, default in zip(keys, fallback):
                target = default.rstrip("/")
                if key is not None and can_rank:
                    order = rendezvous_order(key, available)
                    target = self._select_bounded(order, now, projected)
                elif target in self._failures:
                    # Reassign the failed slot consistently within the request
                    # so a contiguous fallback shard stays contiguous.
                    if target not in fallback_replacements:
                        fallback_replacements[target] = random.choice(available)
                    target = fallback_replacements[target]
                if not selected or target != selected[-1].rstrip("/"):
                    projected[target] += 1
                selected.append(representatives[target])
            return selected
