"""Account for media bytes while request workers materialize their inputs."""

import asyncio
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from threading import Lock
from typing import Any, Callable, Optional

# same encoded ingress allowance as sglang-mm's MAX_REQUEST_BYTES
MAX_REQUEST_BYTES = 1280 << 20


# Limit the materialized PCM or RGB output of a decode independently of ingress.
MAX_DECODED_BYTES = 1280 << 20


class MediaBudgetExceeded(ValueError):
    pass


def check_decoded_bytes(size: int):
    if size > MAX_DECODED_BYTES:
        raise MediaBudgetExceeded("Decoded media exceeds the byte budget")


class ByteBudget:
    def __init__(self, limit: int):
        self.remaining = limit
        self.lock = Lock()

    def charge(self, size: int):
        with self.lock:
            if size > self.remaining:
                raise MediaBudgetExceeded("Media exceeds the request byte budget")
            self.remaining -= size


_active: ContextVar[ByteBudget | None] = ContextVar("media_byte_budget", default=None)


@contextmanager
def media_budget(limit: int = MAX_REQUEST_BYTES):
    budget = ByteBudget(limit)
    token = _active.set(budget)
    try:
        yield budget
    finally:
        _active.reset(token)


def charge_media_bytes(size: int):
    budget = _active.get()
    if budget is not None:
        budget.charge(size)


# A snapshot has already paid for these exact immutable buffers. Other sources
# decoded by the same worker still consume the active request's allowance.
_admitted: ContextVar[tuple[bytes, ...]] = ContextVar(
    "admitted_media_buffers", default=()
)


@contextmanager
def decoding_admitted_media(data):
    """Admit a single decoded media payload (no-op for non-bytes such as PIL images)."""
    if isinstance(data, bytes):
        prev = _admitted.get()
        token = _admitted.set(prev + (data,))
        try:
            yield
        finally:
            _admitted.reset(token)
    else:
        yield


@contextmanager
def decoding_admitted_media_buffers(buffers):
    """Admit multiple already-charged byte buffers for the active decode scope."""
    items = tuple(item for item in buffers if isinstance(item, bytes))
    if not items:
        yield
        return
    prev = _admitted.get()
    token = _admitted.set(prev + items)
    try:
        yield
    finally:
        _admitted.reset(token)


def charge_media_buffer(data: bytes):
    if not any(data is item for item in _admitted.get()):
        charge_media_bytes(len(data))


def charge_base64(encoded: str | bytes | bytearray):
    pad = "=" if isinstance(encoded, str) else b"="
    padding = 2 if encoded.endswith(pad * 2) else int(encoded.endswith(pad))
    charge_media_bytes(max(0, ((len(encoded) + 3) // 4) * 3 - padding))


_cpu_only_tasks = ContextVar("cpu_only_media_tasks", default=False)


@contextmanager
def cpu_only_media_tasks(enabled: bool = True):
    """Tasks submitted inside touch no GPU, so their pool skips its `prepare_task`."""
    token = _cpu_only_tasks.set(enabled)
    try:
        yield
    finally:
        _cpu_only_tasks.reset(token)


class MediaThreadPool(ThreadPoolExecutor):
    def __init__(
        self, *args, prepare_task: Optional[Callable[[], None]] = None, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self._prepare_task = prepare_task

    def submit(self, fn, /, *args, **kwargs):
        prepare = None if _cpu_only_tasks.get() else self._prepare_task
        return super().submit(
            copy_context().run, _run_task, prepare, fn, *args, **kwargs
        )

    async def run_to_completion(self, fn, /, *args):
        """Run ``fn`` on a worker and return its result.

        Cancelling the caller drops a job that has not started, and otherwise
        resumes the caller only after the worker returns, so whatever the job
        holds is released before the caller's cleanup runs.
        """
        job = self.submit(fn, *args)
        try:
            # what run_in_executor awaits, so the uncancelled path costs nothing more
            return await asyncio.wrap_future(job)
        except asyncio.CancelledError:
            # the cancelled wrapper already dropped the job if it had not started
            if not job.done():
                running = asyncio.wrap_future(job)
                while not running.done():
                    try:
                        await asyncio.wait((running,))
                    except asyncio.CancelledError:
                        pass
                if not running.cancelled():
                    running.exception()
            raise
        finally:
            # an error's traceback holds this frame, so the frame must not hold the
            # job: the job holds the error, and the cycle would keep the worker's
            # frames, decoded media included, until a cyclic collection
            job = running = None


def _run_task(prepare, fn, /, *args, **kwargs):
    if prepare is not None:
        prepare()
    return fn(*args, **kwargs)


def _failed(future: Future) -> bool:
    return future.done() and not future.cancelled() and future.exception() is not None


async def wait_for_all(futures: Sequence[Future]) -> None:
    """Wait for worker futures, resuming the caller once.

    Returns when every future is done, or as soon as one fails, so a failed
    input is reported without waiting for slower ones. On Python 3.12, awaiting
    each ``asyncio.wrap_future`` in turn costs two event-loop turns per future
    even when it has already finished. Read results with ``worker_result``.
    Cancelling the wait cancels futures that have not started.
    """
    # Snapshot before the failure check: a future that fails in between is in
    # ``pending`` and wakes the caller through its callback.
    pending = [future for future in futures if not future.done()]
    if not pending or any(_failed(future) for future in futures):
        return
    loop = asyncio.get_running_loop()
    all_done = loop.create_future()
    remaining = len(pending)
    woken = False
    lock = Lock()

    def resolve():
        if not all_done.done():
            all_done.set_result(None)

    def on_done(future):
        nonlocal remaining, woken
        with lock:
            remaining -= 1
            if woken or (remaining and not _failed(future)):
                return
            woken = True
            loop.call_soon_threadsafe(resolve)

    for future in pending:
        future.add_done_callback(on_done)
    try:
        await all_done
    except asyncio.CancelledError:
        # Disarm the callbacks before the caller's loop can close; a worker
        # still running finishes later.
        with lock:
            woken = True
        for future in pending:
            future.cancel()
        raise


async def worker_result(future: Future, group: Sequence[Future] = ()) -> Any:
    """A worker future's result, suspending only while it still runs.

    After ``wait_for_all`` that happens only when another input failed first.
    Cancelling the read cancels the futures in ``group`` that have not started.
    """
    if future.done():
        return future.result()
    try:
        return await asyncio.wrap_future(future)
    except asyncio.CancelledError:
        for sibling in group:
            sibling.cancel()
        raise


def clear_inherited_media_budget():
    _active.set(None)
    _admitted.set(())


@contextmanager
def ensure_media_budget():
    if _active.get() is not None:
        yield
    else:
        with media_budget():
            yield
