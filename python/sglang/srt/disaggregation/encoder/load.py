"""Small encoder load snapshots, independent of Prometheus and GPU packages."""

import math
import time
from contextlib import contextmanager

from sglang.srt.disaggregation.encoder.affinity import (
    DEFAULT_FEEDBACK_TTL,
    PENDING_HEADER,
    QUEUE_WAIT_HEADER,
)


def fresh_queue_wait_ms(value: float, observed_at: float, now: float) -> float:
    """Expire E-local samples before a fresh HTTP response can republish them.

    DP workers and the dispatcher share a host's monotonic clock. No absolute
    timestamp crosses the HTTP boundary to P, whose clock can differ.
    """
    age = now - observed_at
    if (
        not math.isfinite(value)
        or not math.isfinite(age)
        or observed_at < 0
        or not 0 <= age < DEFAULT_FEEDBACK_TTL
    ):
        return 0.0
    return max(0.0, value)


class EncoderLoad:
    """Event-loop-owned load with optional shared DP queue-wait storage."""

    def __init__(
        self,
        queue_wait_values=None,
        rank: int = 0,
        queue_wait_timestamps=None,
        *,
        clock=None,
    ):
        self.pending = 0
        self.queue_wait_ms = 0.0
        self._queue_wait_values = queue_wait_values
        self._queue_wait_timestamps = queue_wait_timestamps
        self._queue_wait_observed_at = -1.0
        self._clock = clock or time.monotonic
        self._rank = rank

    @contextmanager
    def track_request(self):
        self.pending += 1
        try:
            yield
        finally:
            self.pending -= 1

    def observe_queue_wait(self, seconds: float) -> None:
        self.queue_wait_ms = max(0.0, seconds * 1000.0)
        self._queue_wait_observed_at = self._clock()
        if self._queue_wait_values is not None:
            if self._queue_wait_timestamps is not None:
                # Invalidate the pair while publishing, without a lock that
                # could strand HTTP if this worker exits mid-write.
                self._queue_wait_timestamps[self._rank] = -1.0
            self._queue_wait_values[self._rank] = self.queue_wait_ms
            if self._queue_wait_timestamps is not None:
                self._queue_wait_timestamps[self._rank] = self._queue_wait_observed_at

    def snapshot(self) -> dict:
        return {
            "pending": self.pending,
            "queue_wait_ms": fresh_queue_wait_ms(
                self.queue_wait_ms, self._queue_wait_observed_at, self._clock()
            ),
        }


def load_headers(snapshot: dict) -> dict[str, str]:
    return {
        PENDING_HEADER: str(snapshot["pending"]),
        QUEUE_WAIT_HEADER: str(snapshot["queue_wait_ms"]),
    }
