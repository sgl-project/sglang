"""Packs one decode rank's draft KV heads into registered GPU staging, page by page.

Draft KV is [slot, head, head_dim]: with fewer heads per decode rank, the bytes a
decode rank needs are strided per token. Packing them on the prefill GPU turns one
RDMA write per token into one per page.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable, List, Optional, Sequence, Tuple

import msgspec
import numpy as np
import numpy.typing as npt
import torch

from sglang.srt.disaggregation.mooncake.tp_up_gather import (
    _MAX_SCRATCH_ALLOCATIONS,
    is_cuda_fatal,
)
from sglang.srt.disaggregation.transport.base import BufferKey, Copy

# Arbitrary; bounds the staging memory, not the request length.
_MAX_PAGES_PER_BATCH = 256
_NUM_BUFFERS = 4

logger = logging.getLogger(__name__)


class DraftEntryJob(msgspec.Struct, frozen=True):
    entry: int  # index into the draft tensor list
    dst_key: BufferKey
    head_start: int
    num_heads: int


class _StagingBuffer:
    def __init__(self, *, nbytes: int, device: torch.device):
        self.data = torch.empty(nbytes, dtype=torch.uint8, device=device)
        self.stream = torch.cuda.Stream(device=device)
        # Set once the buffer is registered with the Transport.
        self.key: Optional[BufferKey] = None


# Buffers whose engine registration may outlive their packer: a timed-out send
# (RNIC DMA may still read the region for T_err; ADR #44186), a worker that
# outlived teardown, or a failed deregistration. Kept alive for the process
# lifetime so the caching allocator cannot place new tensors over them.
_PINNED_BUFFERS: List[_StagingBuffer] = []
_PINNED_BUFFERS_LOCK = threading.Lock()


def _pin_buffer(buffer: _StagingBuffer, reason: str) -> None:
    with _PINNED_BUFFERS_LOCK:
        if any(b is buffer for b in _PINNED_BUFFERS):
            return
        _PINNED_BUFFERS.append(buffer)
        count = len(_PINNED_BUFFERS)
        total = sum(b.data.nbytes for b in _PINNED_BUFFERS)
    logger.warning(
        "Draft head packer staging [%#x, +%d) pinned: %s (%d pinned, %.1f MB)",
        buffer.data.data_ptr(),
        buffer.data.nbytes,
        reason,
        count,
        total / 2**20,
    )


def _noop_deregister(_keys: Sequence[BufferKey]) -> int:
    return 0


def _noop_untrack(_keys: Sequence[BufferKey]) -> None:
    return None


class DraftHeadPacker:
    def __init__(
        self,
        *,
        tensors: List[torch.Tensor],
        page_size: int,
        window_pages: int,
        register: Callable[[List[Tuple[int, int]]], List[BufferKey]],
        deregister: Callable[[Sequence[BufferKey]], int] = _noop_deregister,
        untrack: Callable[[Sequence[BufferKey]], None] = _noop_untrack,
    ):
        self._tensors = tensors
        self._page_size = page_size
        self._device = tensors[0].device
        self._register = register
        self._deregister = deregister
        self._untrack = untrack
        # A windowed draft sends at most window_pages per request, so a larger
        # staging buffer would sit unused; 0 means every page is sent.
        self._pages_per_batch = (
            min(window_pages, _MAX_PAGES_PER_BATCH)
            if window_pages > 0
            else _MAX_PAGES_PER_BATCH
        )
        # Sized for a decode rank that keeps every local head, the upper bound.
        self._batch_bytes = self._pages_per_batch * sum(
            t[0].nbytes * page_size for t in tensors
        )
        self._cond = threading.Condition()
        self._closed = False
        self._in_use: List[_StagingBuffer] = []
        buffers = [
            _StagingBuffer(nbytes=self._batch_bytes, device=self._device)
            for _ in range(_NUM_BUFFERS)
        ]
        # The engine raises when it rejects a region; there is no status to check.
        keys = register([(b.data.data_ptr(), self._batch_bytes) for b in buffers])
        for b, key in zip(buffers, keys, strict=True):
            b.key = key
        # Reversed so _idle.pop() hands out buffers in registration order.
        self._idle: List[_StagingBuffer] = list(reversed(buffers))

    def send(
        self,
        *,
        src_page_indices: npt.NDArray,
        dst_page_indices: npt.NDArray,
        jobs: List[DraftEntryJob],
        transfer: Callable[[List[Copy]], int],
    ) -> int:
        buffer = self._acquire()
        if buffer is None:
            return -1
        in_flight = False
        try:
            for start in range(0, len(src_page_indices), self._pages_per_batch):
                end = start + self._pages_per_batch
                copies = self._pack(
                    buffer=buffer,
                    src_pages=src_page_indices[start:end],
                    dst_pages=dst_page_indices[start:end],
                    jobs=jobs,
                )
                in_flight = True
                ret = transfer(copies)
                if ret != 0:
                    return ret
                in_flight = False
            return 0
        except torch.OutOfMemoryError as e:
            # Runs on the transfer executor: a raise would stop the transfer
            # worker, so fail only this request.
            logger.error(f"packing draft KV heads ran out of GPU memory: {e}")
            return -1
        except Exception as exc:
            if is_cuda_fatal(exc):
                raise
            logger.exception("draft KV head-packed transfer raised")
            return -1
        finally:
            self._release(buffer, failed=in_flight)

    def close(self) -> None:
        """Deregister idle buffers; pin any still in flight or rejected by deregister."""
        with self._cond:
            self._closed = True
            idle = list(self._idle)
            in_flight = list(self._in_use)
            self._idle.clear()
            self._in_use.clear()
            self._cond.notify_all()
        for buf in in_flight:
            self._pin_and_untrack(buf, "a draft send outlived teardown")
        for buf in idle:
            if buf.key is None:
                continue
            ret = self._deregister([buf.key])
            if ret != 0:
                _pin_buffer(buf, f"deregistering it returned {ret}")

    def abandon(self) -> None:
        """Pin all buffers when a transfer worker outlives teardown."""
        with self._cond:
            self._closed = True
            buffers = [*self._idle, *self._in_use]
            self._idle.clear()
            self._in_use.clear()
            self._cond.notify_all()
        for buf in buffers:
            self._pin_and_untrack(buf, "a transfer worker outlived teardown")

    def _pin_and_untrack(self, buffer: _StagingBuffer, reason: str) -> None:
        if buffer.key is not None:
            self._untrack([buffer.key])
        _pin_buffer(buffer, reason)

    def _acquire(self) -> Optional[_StagingBuffer]:
        while True:
            with self._cond:
                if self._closed:
                    return None
                if self._idle:
                    buf = self._idle.pop()
                    self._in_use.append(buf)
                    return buf
                if len(self._in_use) >= _NUM_BUFFERS:
                    self._cond.wait()
                    continue
            replacement = self._try_allocate_one()
            if replacement is None:
                with self._cond:
                    if not self._idle and not self._in_use:
                        return None
                    if not self._idle and not self._closed:
                        self._cond.wait()
                continue
            with self._cond:
                if self._closed:
                    outdated = replacement
                else:
                    self._in_use.append(replacement)
                    return replacement
            self._pin_and_untrack(outdated, "packer closed during replacement")
            return None

    def _try_allocate_one(self) -> Optional[_StagingBuffer]:
        for attempt in range(_MAX_SCRATCH_ALLOCATIONS):
            try:
                buf = _StagingBuffer(nbytes=self._batch_bytes, device=self._device)
            except torch.OutOfMemoryError as exc:
                logger.error("allocating replacement draft staging failed: %s", exc)
                return None
            try:
                (buf.key,) = self._register([(buf.data.data_ptr(), self._batch_bytes)])
                return buf
            except Exception as exc:
                if is_cuda_fatal(exc):
                    raise
                _pin_buffer(
                    buf,
                    f"it overlaps a stale Mooncake region (attempt {attempt}): {exc}",
                )
        logger.error(
            "replacement draft staging failed registration after %d allocations",
            _MAX_SCRATCH_ALLOCATIONS,
        )
        return None

    def _release(self, buffer: _StagingBuffer, *, failed: bool) -> None:
        with self._cond:
            if buffer not in self._in_use:
                self._cond.notify_all()
                return
            self._in_use.remove(buffer)
            if not failed and not self._closed:
                self._idle.append(buffer)
                self._cond.notify_all()
                return
            self._cond.notify_all()
        self._pin_and_untrack(
            buffer,
            "a send out of it failed" if failed else "packer closed during send",
        )

    def _pack(
        self,
        *,
        buffer: _StagingBuffer,
        src_pages: npt.NDArray,
        dst_pages: npt.NDArray,
        jobs: List[DraftEntryJob],
    ) -> List[Copy]:
        num_pages = len(src_pages)
        copies = []
        offset = 0
        with torch.cuda.device(self._device), torch.cuda.stream(buffer.stream):
            pages = torch.from_numpy(src_pages.astype(np.int64)).to(
                self._device, non_blocking=True
            )
            for job in jobs:
                tensor = self._tensors[job.entry]
                whole_pages = tensor.shape[0] // self._page_size * self._page_size
                # [slot, head, head_dim] -> [page, token, head, head bytes]
                paged = (
                    tensor[:whole_pages]
                    .view(torch.uint8)
                    .view(-1, self._page_size, tensor.shape[1], tensor[0, 0].nbytes)
                )
                # Slice heads before gathering so the temporary holds only these heads.
                picked = paged[
                    :, :, job.head_start : job.head_start + job.num_heads
                ].index_select(0, pages)
                page_bytes = picked[0].numel()
                out = buffer.data[offset : offset + num_pages * page_bytes]
                out.view(picked.shape).copy_(picked)
                ranges = np.empty((num_pages, 3), dtype=np.uint64)
                ranges[:, 0] = (
                    offset + np.arange(num_pages, dtype=np.uint64) * page_bytes
                )
                ranges[:, 1] = dst_pages.astype(np.uint64) * page_bytes
                ranges[:, 2] = page_bytes
                copies.append(Copy(src=buffer.key, dst=job.dst_key, ranges=ranges))
                offset += num_pages * page_bytes
            buffer.stream.synchronize()
        return copies
