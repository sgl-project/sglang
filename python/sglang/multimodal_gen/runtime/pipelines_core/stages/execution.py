# SPDX-License-Identifier: Apache-2.0
"""Bounded execution primitives for async-tail and streaming pipeline stages."""

from __future__ import annotations

import copy
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from contextlib import nullcontext
from typing import Any, Generic, TypeVar

import torch

from sglang.multimodal_gen.runtime.observability.metrics import get_metrics

T = TypeVar("T")
R = TypeVar("R")

_CHANNEL_EOF = object()


class StageChannelCancelledError(RuntimeError):
    """Raised when a producer or consumer accesses a cancelled StageChunkChannel."""


def _clone_error(exc: BaseException) -> BaseException:
    """Clone an exception so raising it in another thread does not attach that
    thread's stack frame (and its live tensor locals) to ``self._error``.
    """
    try:
        cloned = copy.copy(exc)
        cloned.__traceback__ = exc.__traceback__
        cloned.__cause__ = exc.__cause__
        cloned.__context__ = exc.__context__
        return cloned
    except Exception:
        return exc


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
      immediately (allowing GPU/host buffers to return to the allocator), wake
      all waiting producers and consumers, and propagate the termination reason
      to the opposite side.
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

    def _raise_if_unwritable_locked(self) -> None:
        if self._error is not None:
            raise _clone_error(self._error)
        if self._cancelled:
            raise StageChannelCancelledError(
                self._cancel_reason or "StageChunkChannel was cancelled"
            )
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
            # Release payload reference before the exception traceback frame
            # can pin it (e.g., via self._error.__traceback__).
            chunk = None  # type: ignore[assignment]
            raise

    def _get_raw(self, *, timeout: float | None = None) -> Any:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while True:
                if self._error is not None:
                    raise _clone_error(self._error)
                if self._cancelled:
                    raise StageChannelCancelledError(
                        self._cancel_reason or "StageChunkChannel was cancelled"
                    )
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
        """Abort the channel with ``exc``, releasing queued references immediately."""
        with self._cond:
            if self._error is None:
                self._error = exc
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


class AsyncStageRunner:
    """Bounded background runner for ``ASYNC_TAIL`` pipeline stages.

    Enforces a hard ``max_inflight`` limit via a semaphore so detached tail
    stages cannot accumulate unbounded pending tensors. When ``done_event`` is
    supplied, GPU work executes on a dedicated device stream ordered after
    ``done_event`` so D2H copies and pixel conversions never contend with the
    next request's compute stream.
    """

    def __init__(
        self,
        *,
        max_inflight: int = 2,
        max_workers: int = 1,
        thread_name_prefix: str = "sgl-async-stage",
        device_index: int | None = None,
    ) -> None:
        if max_inflight <= 0:
            raise ValueError(f"max_inflight must be positive, got {max_inflight}")
        if max_workers <= 0:
            raise ValueError(f"max_workers must be positive, got {max_workers}")
        self._max_inflight = int(max_inflight)
        self._max_workers = int(max_workers)
        self._device_index = device_index
        self._slots = threading.BoundedSemaphore(self._max_inflight)
        self._lock = threading.Lock()
        self._active_count = 0
        self._inflight: deque[Future[Any]] = deque()
        self._closed = False
        self._stream_local = threading.local()
        self._executor = ThreadPoolExecutor(
            max_workers=self._max_workers,
            thread_name_prefix=thread_name_prefix,
        )

    @property
    def max_inflight(self) -> int:
        return self._max_inflight

    @property
    def inflight_count(self) -> int:
        with self._lock:
            return self._active_count

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    @staticmethod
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

        Usable both from ``AsyncStageRunner`` worker threads and from callers
        that already own a dedicated finalize thread (avoiding extra thread pools).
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

    def _get_thread_stream(self, device_module: Any, device_index: int | None) -> Any:
        streams: dict[int | None, Any] | None = getattr(
            self._stream_local, "streams", None
        )
        if streams is None:
            streams = {}
            self._stream_local.streams = streams
        stream = streams.get(device_index)
        if stream is None:
            stream = device_module.Stream()
            streams[device_index] = stream
        return stream

    def execute_ordered(
        self,
        fn: Callable[[], R],
        *,
        device_index: int | None = None,
        done_event: Any = None,
        stage_name: str | None = None,
        metrics: Any = None,
    ) -> R:
        """Execute ``fn`` synchronously using this runner's per-thread stream cache."""
        resolved_device = self._device_index if device_index is None else device_index
        return self.execute_ordered_on_stream(
            fn,
            device_index=resolved_device,
            done_event=done_event,
            stage_name=stage_name,
            metrics=metrics,
            stream_getter=lambda mod: self._get_thread_stream(mod, resolved_device),
        )

    def submit(
        self,
        fn: Callable[[], R],
        *,
        stage_name: str | None = None,
        metrics: Any = None,
        done_event: Any = None,
        device_index: int | None = None,
        timeout: float | None = None,
    ) -> Future[R]:
        """Submit ``fn`` to run asynchronously, blocking if ``max_inflight`` are active."""
        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncStageRunner is closed")

        acquired = (
            self._slots.acquire()
            if timeout is None
            else self._slots.acquire(timeout=timeout)
        )
        if not acquired:
            raise TimeoutError(
                f"Timed out waiting for AsyncStageRunner slot "
                f"(max_inflight={self._max_inflight})"
            )

        resolved_device = self._device_index if device_index is None else device_index

        def _run() -> R:
            try:
                return self.execute_ordered(
                    fn,
                    device_index=resolved_device,
                    done_event=done_event,
                    stage_name=stage_name,
                    metrics=metrics,
                )
            finally:
                with self._lock:
                    self._active_count -= 1
                    self._prune_completed_locked()
                self._slots.release()

        with self._lock:
            if self._closed:
                self._slots.release()
                raise RuntimeError("AsyncStageRunner is closed")
            self._prune_completed_locked()
            self._active_count += 1
            try:
                future = self._executor.submit(_run)
            except BaseException:
                self._active_count -= 1
                self._slots.release()
                raise
            self._inflight.append(future)
            return future

    def _prune_completed_locked(self) -> None:
        while self._inflight and self._inflight[0].done():
            self._inflight.popleft()

    def drain(
        self,
        *,
        timeout: float | None = None,
        raise_on_error: bool = True,
    ) -> None:
        """Wait for all currently submitted tasks to finish."""
        with self._lock:
            pending = list(self._inflight)
        if not pending:
            return
        done, not_done = wait_futures(pending, timeout=timeout)
        if not_done:
            raise TimeoutError(
                f"AsyncStageRunner.drain timed out with {len(not_done)} task(s) still running"
            )
        with self._lock:
            self._prune_completed_locked()
        if raise_on_error:
            for future in pending:
                future.result()

    def close(
        self,
        *,
        wait: bool = True,
        timeout: float | None = None,
        cancel_pending: bool = False,
    ) -> None:
        """Stop accepting tasks and cleanly join background worker threads."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._inflight)

        timed_out = False
        if wait and pending and timeout is not None:
            _, not_done = wait_futures(pending, timeout=timeout)
            timed_out = bool(not_done)

        self._executor.shutdown(
            wait=wait and not timed_out,
            cancel_futures=cancel_pending or timed_out,
        )
        with self._lock:
            self._inflight.clear()
            if wait and not timed_out:
                self._active_count = 0
            else:
                self._active_count = sum(1 for future in pending if not future.done())

    def __enter__(self) -> AsyncStageRunner:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close(wait=True)
