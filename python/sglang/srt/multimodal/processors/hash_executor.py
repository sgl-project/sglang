"""Bounded CPU feature hashing for the tokenizer's event loop."""

import asyncio
import threading
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Optional

import msgspec
import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.multimodal.cache import digest
from sglang.srt.utils.process import available_cpu_count


def _is_cpu_feature(value: object) -> bool:
    # Unknown transports stay on the caller thread, where their device context
    # and lifetime are established. In particular, do not reconstruct CUDA IPC.
    if isinstance(value, torch.Tensor):
        return value.device.type == "cpu"
    if isinstance(value, np.ndarray):
        return True
    if value is None or isinstance(value, (str, bytes, bool, int, float)):
        return True
    if isinstance(value, Mapping):
        return all(_is_cpu_feature(part) for part in value.values())
    if isinstance(value, (list, tuple)):
        return all(_is_cpu_feature(part) for part in value)
    return False


def _set_pad_values(items: list[MultimodalDataItem]) -> None:
    for item in items:
        item.set_pad_value()


_MAX_BACKGROUND_HASH_THREADS = 4


def _background_hash_threads() -> int:
    """Threads a hash job may use, or 0 to leave every item to the receivers.

    The loop thread's own feature copies run on torch's intra-op pool, which the
    tokenizer process sizes to its CPU budget, so only CPUs beyond that pool are
    free. Measured at 120 items/s on a 2x96-core host: with the budget equal to
    the pool, hashing took the dispatch stage from 46 ms to 76-80 ms; with 16
    CPUs to spare it cost 1 ms, and the receivers' hashing is cheaper than that.
    """
    spare = available_cpu_count() - torch.get_num_threads()
    return max(0, min(_MAX_BACKGROUND_HASH_THREADS, spare))


# Runtime-only attribute of a MultimodalProcessorOutput; neither pickle nor msgspec sends it.
_PENDING_IDENTITIES = "_pending_host_identities"


class _PendingIdentities(msgspec.Struct, frozen=True):
    items: list[MultimodalDataItem]
    future: Future
    # Set once dispatch has gone without the result; the worker stops at the next item.
    abandoned: threading.Event


def _shallow(value):
    return list(value) if isinstance(value, list) else value


def _snapshot(item: MultimodalDataItem) -> MultimodalDataItem:
    """A shallow copy that dispatch cannot rewrite while a worker hashes it."""
    return msgspec.structs.replace(
        item,
        feature=_shallow(item.feature),
        precomputed_embeddings=_shallow(item.precomputed_embeddings),
        model_specific_data=dict(item.model_specific_data),
    )


def _identify(
    snapshots: list[MultimodalDataItem],
    slots: threading.BoundedSemaphore,
    abandoned: threading.Event,
    threads: int,
) -> Optional[list[tuple[bytes, int]]]:
    try:
        identities = []
        with digest.thread_limit(threads):
            for item in snapshots:
                if abandoned.is_set():
                    return None
                item.set_pad_value()
                identities.append((item.identity, item.hash))
        return identities
    finally:
        slots.release()


def finish_host_identities(mm_inputs: MultimodalProcessorOutput) -> None:
    """Attach the identities that finished; the receivers hash every other item."""
    pending = mm_inputs.__dict__.pop(_PENDING_IDENTITIES, None)
    if pending is None:
        return
    if not pending.future.done():
        pending.abandoned.set()
        return
    if pending.future.cancelled() or pending.future.exception() is not None:
        return
    for item, (identity, item_hash) in zip(
        pending.items, pending.future.result(), strict=True
    ):
        if item.identity is None:
            item.set_identity(identity)
            item.hash = item_hash


class MultimodalHashExecutor:
    """Keep at most ``max_workers`` native hash jobs in flight per processor.

    Admission happens before submission, so the thread pool has no unbounded
    work queue. A cancelled caller retains its inputs and admission slot until
    the native reader stops, including when cancellation is repeated.
    """

    def __init__(self, *, max_workers: int = 2):
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="sglang-mm-hash"
        )
        self._slots = asyncio.Semaphore(max_workers)
        # Released by the worker, so a request that stops waiting cannot leak one.
        self._background_slots = threading.BoundedSemaphore(max_workers)
        self._background_threads = _background_hash_threads()

    def start_host_identities(self, mm_inputs: MultimodalProcessorOutput) -> None:
        """Start identifying host-resident items once, before they fan out to every rank.

        Never waits: without a free worker, or without a CPU to spare, the receivers
        hash, as they would without this pass. Device-resident items keep their
        receiver-side hash, as does everything under SGLANG_MM_BUFFER_SIZE_MB,
        where the receiver hashes a float32 copy.
        """
        if (
            not self._background_threads
            or envs.SGLANG_MM_BUFFER_SIZE_MB.get() > 0
            or envs.SGLANG_MM_SKIP_COMPUTE_HASH.get()
        ):
            return
        items = [
            item
            for item in mm_inputs.mm_items
            if isinstance(item, MultimodalDataItem)
            and item.identity is None
            and _is_cpu_feature(
                (item.feature, item.precomputed_embeddings, item.model_specific_data)
            )
        ]
        if not items or not self._background_slots.acquire(blocking=False):
            return
        abandoned = threading.Event()
        try:
            future = self._executor.submit(
                _identify,
                [_snapshot(item) for item in items],
                self._background_slots,
                abandoned,
                self._background_threads,
            )
        except BaseException:
            self._background_slots.release()
            raise
        mm_inputs.__dict__[_PENDING_IDENTITIES] = _PendingIdentities(
            items=items, future=future, abandoned=abandoned
        )

    async def set_pad_values(self, items: list[MultimodalDataItem]) -> None:
        cpu_items = []
        for item in items:
            if not isinstance(item, MultimodalDataItem):
                continue
            if (
                item.identity is None
                and not envs.SGLANG_MM_SKIP_COMPUTE_HASH.get()
                and _is_cpu_feature(
                    (
                        item.feature,
                        item.precomputed_embeddings,
                        item.model_specific_data,
                    )
                )
            ):
                cpu_items.append(item)
            else:
                item.set_pad_value()

        if not cpu_items:
            return
        async with self._slots:
            future = asyncio.wrap_future(
                self._executor.submit(_set_pad_values, cpu_items)
            )
            cancelled = False
            while not future.done():
                try:
                    await asyncio.shield(future)
                except asyncio.CancelledError:
                    cancelled = True
                except Exception:
                    break
            if cancelled:
                # Retrieve a worker exception as well; cancellation still wins.
                if not future.cancelled():
                    future.exception()
                raise asyncio.CancelledError
            future.result()

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
