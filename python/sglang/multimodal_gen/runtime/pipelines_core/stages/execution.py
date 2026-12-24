# SPDX-License-Identifier: Apache-2.0
"""Bounded execution primitives for async-tail and streaming pipeline stages."""

from __future__ import annotations

import copy
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from typing import Any, Generic, TypeVar

import torch

from sglang.multimodal_gen.runtime.observability.metrics import get_metrics

T = TypeVar("T")
R = TypeVar("R")

_CHANNEL_EOF = object()


class StageChannelCancelledError(RuntimeError):
    """Raised when a producer or consumer accesses a cancelled StageChunkChannel."""


def detach_error(exc: BaseException) -> BaseException:
    """Return a traceback-free copy of ``exc``.

    Prevents stored exceptions from retaining stack frames, sessions, or GPU
    tensor locals (which otherwise form reference cycles that stay live while
    ``request_gc.defer()`` disables cyclic garbage collection).
    """
    try:
        detached = copy.copy(exc)
    except Exception:
        detached = RuntimeError(f"{type(exc).__name__}: {exc}")
    detached.__traceback__ = None
    detached.__cause__ = None
    detached.__context__ = None
    detached.__suppress_context__ = True
    return detached


class StageChunkChannel(Generic[T]):
    """Thread-safe bounded FIFO channel with hard byte and chunk backpressure.

    Memory bound invariant:
    - Total queued bytes stay ``<= max_bytes``. When ``allow_oversized_single``
      is True (default), a single chunk larger than ``max_bytes`` is admitted
      only when the queue is completely empty so a single unusually large frame
      never deadlocks the producer; no second chunk is admitted until that item
      is consumed. When ``allow_oversized_single`` is False, any chunk with
      ``nbytes > max_bytes`` raises ``ValueError`` immediately.
    - When ``max_chunks`` is provided, queued item count also stays
      ``<= max_chunks``.
    - ``fail(exc)`` and ``cancel()`` drop every queued payload reference
      immediately, store only a traceback-free error, wake all waiting
      producers and consumers, and propagate the termination reason to the
      opposite side.
    """

    def __init__(
        self,
        *,
        max_bytes: int,
        max_chunks: int | None = None,
        allow_oversized_single: bool = True,
    ) -> None:
        if max_bytes <= 0:
            raise ValueError(f"max_bytes must be positive, got {max_bytes}")
        if max_chunks is not None and max_chunks <= 0:
            raise ValueError(f"max_chunks must be positive, got {max_chunks}")
        self._max_bytes = int(max_bytes)
        self._max_chunks = int(max_chunks) if max_chunks is not None else None
        self._allow_oversized_single = allow_oversized_single
        self._cond = threading.Condition(threading.Lock())
        self._queue: deque[tuple[T, int]] = deque()
        self._queued_bytes = 0
        self._peak_queued_bytes = 0
        self._peak_queued_chunks = 0
        self._closed = False
        self._cancelled = False
        self._cancel_reason: str | None = None
        self._error: BaseException | None = None

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def max_chunks(self) -> int | None:
        return self._max_chunks

    @property
    def queued_bytes(self) -> int:
        with self._cond:
            return self._queued_bytes

    @property
    def queued_chunks(self) -> int:
        with self._cond:
            return len(self._queue)

    @property
    def peak_queued_bytes(self) -> int:
        with self._cond:
            return self._peak_queued_bytes

    @property
    def peak_queued_chunks(self) -> int:
        with self._cond:
            return self._peak_queued_chunks

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    @property
    def cancelled(self) -> bool:
        with self._cond:
            return self._cancelled

    @property
    def error(self) -> BaseException | None:
        with self._cond:
            return self._error

    def _raise_if_terminated_locked(self) -> None:
        if self._error is not None:
            raise detach_error(self._error)
        if self._cancelled:
            raise StageChannelCancelledError(
                self._cancel_reason or "StageChunkChannel was cancelled"
            )

    def _raise_if_unwritable_locked(self) -> None:
        self._raise_if_terminated_locked()
        if self._closed:
            raise RuntimeError("Cannot put into a closed StageChunkChannel")

    def _has_capacity_locked(self, nbytes: int) -> bool:
        if self._max_chunks is not None and len(self._queue) >= self._max_chunks:
            return False
        if not self._queue:
            return True
        return self._queued_bytes + nbytes <= self._max_bytes

    def _wait_locked(self, deadline: float | None, timeout_msg: str) -> None:
        if deadline is None:
            self._cond.wait()
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(timeout_msg)
        self._cond.wait(timeout=remaining)

    def put(
        self,
        chunk: T,
        nbytes: int,
        *,
        timeout: float | None = None,
    ) -> None:
        """Enqueue ``chunk`` accounting for ``nbytes``, blocking on backpressure."""
        if nbytes < 0:
            raise ValueError(f"nbytes must be non-negative, got {nbytes}")
        if not self._allow_oversized_single and nbytes > self._max_bytes:
            raise ValueError(
                f"Chunk size {nbytes} bytes exceeds StageChunkChannel "
                f"max_bytes={self._max_bytes}"
            )

        deadline = None if timeout is None else time.monotonic() + timeout
        try:
            with self._cond:
                while True:
                    self._raise_if_unwritable_locked()
                    if self._has_capacity_locked(nbytes):
                        break
                    self._wait_locked(
                        deadline, "Timed out waiting for StageChunkChannel capacity"
                    )

                self._queue.append((chunk, nbytes))
                self._queued_bytes += nbytes
                self._peak_queued_bytes = max(
                    self._peak_queued_bytes, self._queued_bytes
                )
                self._peak_queued_chunks = max(
                    self._peak_queued_chunks, len(self._queue)
                )
                self._cond.notify_all()
        except BaseException:
            chunk = None  # type: ignore[assignment]
            raise

    def _get_raw(self, *, timeout: float | None = None) -> Any:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while True:
                self._raise_if_terminated_locked()
                if self._queue:
                    chunk, nbytes = self._queue.popleft()
                    self._queued_bytes -= nbytes
                    self._cond.notify_all()
                    return chunk
                if self._closed:
                    return _CHANNEL_EOF
                self._wait_locked(
                    deadline, "Timed out waiting for chunk from StageChunkChannel"
                )

    def get(self, *, timeout: float | None = None, default: Any = None) -> T | Any:
        """Pop the next FIFO chunk, returning ``default`` after normal ``close()``."""
        item = self._get_raw(timeout=timeout)
        return default if item is _CHANNEL_EOF else item

    def iter_chunks(self) -> Iterator[T]:
        """Yield queued chunks in FIFO order until ``close()`` drains the channel."""
        while True:
            item = self._get_raw()
            if item is _CHANNEL_EOF:
                return
            yield item

    def close(self) -> None:
        """Signal normal end-of-stream; consumers still drain already-queued chunks."""
        with self._cond:
            if not self._closed:
                self._closed = True
                self._cond.notify_all()

    def fail(self, exc: BaseException) -> None:
        """Abort the channel with a traceback-free copy of ``exc``."""
        detached = detach_error(exc)
        with self._cond:
            if self._error is None:
                self._error = detached
            self._queue.clear()
            self._queued_bytes = 0
            self._cond.notify_all()

    def cancel(self, reason: str | None = None) -> None:
        """Cancel the channel, releasing queued references and unblocking both sides."""
        with self._cond:
            if not self._cancelled:
                self._cancelled = True
                self._cancel_reason = reason or "StageChunkChannel was cancelled"
            self._queue.clear()
            self._queued_bytes = 0
            self._cond.notify_all()


def record_async_stage_metrics(
    stage_name: str | None,
    metrics: Any,
    duration_s: float,
) -> None:
    """Attribute an async stage's wall duration to RequestMetrics and Prometheus.

    Unlike ``StageProfiler``, this never touches the main scheduler thread's
    watchdog or performs a device-wide synchronize that would stall the next
    request's compute stream.
    """
    if not stage_name:
        return
    prometheus = get_metrics()
    if prometheus is not None:
        prometheus.observe_stage(stage_name, duration_s)
    if metrics is None:
        return
    if isinstance(metrics, (list, tuple)):
        for item in metrics:
            if item is not None:
                item.record_stage(stage_name, duration_s)
    else:
        metrics.record_stage(stage_name, duration_s)


def execute_ordered_on_stream(
    fn: Callable[[], R],
    *,
    device_index: int | None = None,
    done_event: Any = None,
    stage_name: str | None = None,
    metrics: Any = None,
    stream_getter: Callable[[Any], Any] | None = None,
) -> R:
    """Run ``fn`` ordered after ``done_event`` on a dedicated stream and record metrics.

    Keeps D2H copies and pixel conversions off the next request's compute stream
    while reusing the caller's finalize thread and cached stream.
    """
    if done_event is not None:
        device_module = torch.get_device_module()
        dev_ctx = (
            device_module.device(device_index)
            if device_index is not None
            else nullcontext()
        )
        with dev_ctx:
            stream = (
                stream_getter(device_module)
                if stream_getter is not None
                else device_module.Stream()
            )
            stream.wait_event(done_event)
            start = time.perf_counter()
            with device_module.stream(stream):
                result = fn()
            stream.synchronize()
            duration_s = time.perf_counter() - start
        record_async_stage_metrics(stage_name, metrics, duration_s)
        return result

    start = time.perf_counter()
    result = fn()
    duration_s = time.perf_counter() - start
    record_async_stage_metrics(stage_name, metrics, duration_s)
    return result
