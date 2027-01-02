"""Account for media bytes and image pixels in request workers."""

import asyncio
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from threading import Lock
from typing import Any, Callable, Optional

from sglang.srt.environ import envs

# same encoded ingress allowance as sglang-mm's MAX_REQUEST_BYTES
MAX_REQUEST_BYTES = 1280 << 20


# Limit the materialized PCM or RGB output of a decode independently of ingress.
MAX_DECODED_BYTES = 1280 << 20


class MediaBudgetExceeded(ValueError):
    pass


class ImagePixelBudgetExceeded(MediaBudgetExceeded):
    def __init__(self, per_image_limit: int | None = None):
        self.per_image_limit = per_image_limit
        super().__init__(self.public_message())

    def public_message(self) -> str:
        if self.per_image_limit is None:
            return "Images exceed the request pixel budget"
        return f"Image exceeds the {self.per_image_limit} pixel limit"


class ImagePixelBudget:
    def __init__(self, max_image_pixels: int, max_request_pixels: int):
        self.max_image_pixels = max_image_pixels
        self.remaining: int | None = (
            max_request_pixels if max_request_pixels > 0 else None
        )
        self.lock = Lock()

    def charge(self, size: tuple[int, int]) -> None:
        width, height = size
        pixels = width * height
        if 0 < self.max_image_pixels < pixels:
            raise ImagePixelBudgetExceeded(self.max_image_pixels)
        if self.remaining is not None:
            with self.lock:
                if pixels > self.remaining:
                    raise ImagePixelBudgetExceeded()
                self.remaining -= pixels


def _new_image_pixel_budget() -> ImagePixelBudget | None:
    max_image_pixels = envs.SGLANG_IMAGE_DECODE_MAX_PIXELS.get()
    max_request_pixels = envs.SGLANG_IMAGE_DECODE_MAX_REQUEST_PIXELS.get()
    if max_image_pixels > 0 or max_request_pixels > 0:
        return ImagePixelBudget(max_image_pixels, max_request_pixels)
    return None


def check_decoded_bytes(size: int):
    if size > MAX_DECODED_BYTES:
        raise MediaBudgetExceeded("Decoded media exceeds the byte budget")


class ByteBudget:
    def __init__(self, limit: int):
        self.remaining = limit
        self.lock = Lock()
        self.image_pixels = _new_image_pixel_budget()

    def charge(self, size: int):
        with self.lock:
            if size > self.remaining:
                raise MediaBudgetExceeded("Media exceeds the request byte budget")
            self.remaining -= size


_active: ContextVar[ByteBudget | None] = ContextVar("media_byte_budget", default=None)
_admitted_image_pixels: ContextVar[Any] = ContextVar(
    "admitted_image_pixels", default=None
)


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


def get_image_pixel_budget(data: Any = None) -> ImagePixelBudget | None:
    if data is not None and data is _admitted_image_pixels.get():
        return None
    budget = _active.get()
    if budget is not None:
        return budget.image_pixels
    # A standalone image load is its own scope.
    return _new_image_pixel_budget()


def admit_image_pixels(size: tuple[int, int]) -> None:
    budget = get_image_pixel_budget()
    if budget is not None:
        budget.charge(size)


@contextmanager
def decoding_admitted_image_pixels(data: Any):
    """Allow a prechecked immutable image to enter a shared cache fill."""
    token = _admitted_image_pixels.set(data)
    try:
        yield
    finally:
        _admitted_image_pixels.reset(token)


# A snapshot has already paid for this exact immutable buffer. Other sources
# decoded by the same worker still consume the active request's allowance.
_admitted = ContextVar("admitted_media_buffer", default=None)


@contextmanager
def decoding_admitted_media(data):
    token = _admitted.set(data)
    try:
        yield
    finally:
        _admitted.reset(token)


def charge_media_buffer(data: bytes):
    if data is not _admitted.get():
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
    _admitted.set(None)
    _admitted_image_pixels.set(None)


@contextmanager
def ensure_media_budget():
    if _active.get() is not None:
        yield
    else:
        with media_budget():
            yield
