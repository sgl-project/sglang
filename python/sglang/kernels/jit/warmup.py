"""Run explicit JIT builders in the background during CUDA startup."""

from concurrent.futures import Future, ThreadPoolExecutor, wait
from threading import Lock
from typing import Callable

import torch

_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="jit-warmup")
_lock = Lock()
_join_lock = Lock()
_pending: dict[tuple[int, int], tuple[Callable[[], object], Future[None]]] = {}


def _build(builder: Callable[[], object], device: int) -> None:
    torch.cuda.set_device(device)
    builder()


def submit(builder: Callable[[], object]) -> None:
    """Queue a builder on the caller's CUDA device without waiting for it.

    Resubmitting the same callable object on the same device before a join
    queues it only once. Distinct callables may run in parallel.
    """
    device = torch.cuda.current_device()
    key = (device, id(builder))
    with _lock:
        if key not in _pending:
            _pending[key] = (builder, _pool.submit(_build, builder, device))


def join() -> None:
    """Drain submitted builds, then raise the first error, if any.

    Submit all startup builds before calling join. Builders must not call join.
    """
    with _join_lock:
        with _lock:
            batch = _pending.copy()
        if not batch:
            return
        futures = [future for _, future in batch.values()]
        wait(futures)
        with _lock:
            for key in batch:
                del _pending[key]
        for future in futures:
            future.result()
