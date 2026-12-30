import asyncio
import copy
import threading
from typing import Any, Callable, Optional, TypeVar

from sglang.srt.multimodal.media_budget import MediaThreadPool

T = TypeVar("T")


async def run_media_batch(
    io_executor,
    function,
    arguments,
    *,
    select_executor=None,
    select_admission_executor=None,
):
    """Run jobs in parallel and drain workers before callers release media."""
    loop = asyncio.get_running_loop()
    stop = threading.Event()
    submitted = []
    failure_lock = threading.Lock()
    first_failure = None

    def cancel_pending():
        stop.set()
        # Cancel the executor futures so the asyncio wrappers still track running work.
        for future in submitted:
            future.cancel()

    def register_submitted(future):
        submitted.append(future)
        # An admission worker can submit after cancellation has already walked
        # the list. Registration runs on the event loop, so the future is either
        # present for that walk or observes the stop here.
        if stop.is_set():
            future.cancel()

    def run_if_pending(args):
        nonlocal first_failure
        if stop.is_set():
            return
        try:
            return function(*args)
        except BaseException as exc:
            with failure_lock:
                if first_failure is None:
                    first_failure = exc
                    # Stop the next queued job even before the event loop wakes up.
                    stop.set()
                    loop.call_soon_threadsafe(cancel_pending)
            raise

    def run_admitted(executor, args):
        future = executor.submit(run_if_pending, args)
        loop.call_soon_threadsafe(register_submitted, future)
        try:
            return future.result()
        finally:
            # Here and in run_one, the future owns the exception whose
            # traceback points back to this frame.
            future = None

    async def run_one(args):
        if stop.is_set():
            return
        executor = io_executor if select_executor is None else select_executor(*args)
        if executor is None:
            return await loop.run_in_executor(None, run_if_pending, args)
        admission_executor = (
            None
            if select_admission_executor is None
            else select_admission_executor(*args)
        )
        if admission_executor is None:
            future = executor.submit(run_if_pending, args)
        else:
            future = admission_executor.submit(run_admitted, executor, args)
        register_submitted(future)
        try:
            return await asyncio.wrap_future(future)
        finally:
            future = None

    batch = asyncio.gather(
        *(run_one(args) for args in arguments), return_exceptions=True
    )
    cancelled = None
    while True:
        try:
            results = await asyncio.shield(batch)
            break
        except asyncio.CancelledError as exc:
            if cancelled is None:
                cancel_pending()
            cancelled = exc

    try:
        if cancelled is not None:
            raise cancelled
        if first_failure is not None:
            raise first_failure
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return results
    finally:
        # Workers have drained. A traceback through this frame must not keep
        # the exception and the other videos' decoded frames alive until GC.
        submitted.clear()
        batch = results = result = None
        first_failure = cancelled = None


class _WorkerState(threading.local):
    def __init__(self):
        self.processor = None


class MultimodalProcessorExecutor:
    """Run processor calls on isolated, thread-local processor clones."""

    def __init__(
        self,
        resolve_processor: Callable[[], Any],
        max_workers: int,
        *,
        initializer: Optional[Callable[[], None]] = None,
        prepare_task: Optional[Callable[[], None]] = None,
    ):
        # Resolved per clone rather than captured here: a subclass keeps
        # customizing `_processor` after `super().__init__()` has already built
        # this pool, and a clone taken now would miss every one of those edits.
        self._resolve_processor = resolve_processor
        # Probe once, so a processor that cannot be cloned still falls back to
        # synchronous processing at startup instead of failing inside a worker.
        copy.deepcopy(resolve_processor())
        self._executor = MediaThreadPool(
            max_workers=max_workers,
            thread_name_prefix="sglang-mm-processor",
            initializer=initializer,
            prepare_task=prepare_task,
        )
        self._worker_state = _WorkerState()
        self._clone_lock = threading.Lock()

    async def run(self, function: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        # a cancelled caller waits for a running call, which still holds its inputs
        return await self._executor.run_to_completion(self._run, function, args, kwargs)

    def _run(
        self,
        function: Callable[..., T],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> T:
        processor = self._worker_state.processor
        if processor is None:
            # One clone at a time: cloning reads the shared processor, which the
            # worker path also reads for the token-count helpers.
            with self._clone_lock:
                processor = copy.deepcopy(self._resolve_processor())
            self._worker_state.processor = processor
        return function(*args, processor=processor, **kwargs)

    def shutdown(self) -> None:
        self._executor.shutdown()
