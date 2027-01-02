# SPDX-License-Identifier: Apache-2.0
"""Parallel pinned-buffer file-range uploader for snapshot store transports.

Coalesces adjacent or alignment-padded byte ranges within each slab file into
large sequential ``os.preadv`` reads (up to 32 MiB), stages them through
per-thread double-buffered pinned host memory, and copies them asynchronously
onto dedicated per-thread CUDA streams. Falls back cleanly to multi-threaded
direct ``os.preadv`` reads when targeting CPU tensors.
"""

from __future__ import annotations

import concurrent.futures
import os
import threading
import time
from typing import List, Optional, Sequence, Tuple

import torch

# Large enough to saturate PCIe Gen5 H2D DMA and keep GIL acquisitions rare,
# while bounding per-rank pinned staging memory (8 threads x 2 x 32 MiB = 512 MiB).
DEFAULT_RANGE_CHUNK_BYTES = 32 << 20
MIN_RANGE_CHUNK_BYTES = 1 << 20

_OPEN_FLAGS = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)


def _release_pinned(buffers: List[torch.Tensor]) -> None:
    """Return pinned staging buffers to the OS.

    Freed pinned host memory otherwise stays cached in PyTorch's host
    allocator, counting against container RAM for the lifetime of the process.
    """
    if not buffers:
        return
    buffers.clear()
    if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "empty_host_cache"):
        torch.accelerator.empty_host_cache()


def _range_chunk_bytes(total_bytes: int, num_threads: int) -> int:
    """Choose a power-of-two staging buffer size bounded by ``total_bytes``."""
    chunk = DEFAULT_RANGE_CHUNK_BYTES
    while chunk > MIN_RANGE_CHUNK_BYTES and chunk * 2 * num_threads > total_bytes:
        chunk //= 2
    return chunk


def _pread_exact(fd: int, view: memoryview, file_offset: int, path: str) -> None:
    """Read exactly ``len(view)`` bytes starting at ``file_offset``."""
    size = len(view)
    done = 0
    has_preadv = hasattr(os, "preadv")
    while done < size:
        if has_preadv:
            got = os.preadv(fd, [view[done:]], file_offset + done)
        else:
            chunk = os.pread(fd, size - done, file_offset + done)
            got = len(chunk)
            if got:
                view[done : done + got] = chunk
        if got == 0:
            raise EOFError(f"{path} ended {size - done} bytes early")
        done += got


def plan_range_reads(
    ranges: Sequence[Tuple[int, int]],
    chunk_bytes: int,
    *,
    max_gap_bytes: int = 0,
) -> List[Tuple[int, int, List[Tuple[int, int, int, int]]]]:
    """Group non-overlapping ``(file_offset, size)`` ranges into sequential
    reads of at most ``chunk_bytes`` bytes each.

    Adjacent ranges separated by at most ``max_gap_bytes`` (for example,
    512-byte slot-alignment padding inside a slab file) are coalesced into a
    single read so small gaps do not split sequential I/O.

    Each returned item is ``(file_offset, read_size, pieces)`` where every
    piece ``(range_index, offset_in_range, offset_in_read, length)`` maps a
    slice of the read buffer to a slice of ``ranges[range_index]``.
    """
    if chunk_bytes <= 0:
        raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes}")
    if max_gap_bytes < 0:
        raise ValueError(f"max_gap_bytes must be non-negative, got {max_gap_bytes}")

    reads: List[Tuple[int, int, List[Tuple[int, int, int, int]]]] = []
    read_start = 0
    read_end = 0
    pieces: List[Tuple[int, int, int, int]] = []
    prev_end = -1

    for index in sorted(range(len(ranges)), key=lambda i: ranges[i][0]):
        file_offset, total = ranges[index]
        if file_offset < 0 or total < 0:
            raise ValueError(f"invalid range ({file_offset}, {total}) at index {index}")
        if total == 0:
            continue
        if file_offset < prev_end:
            raise ValueError(
                f"overlapping file ranges at offset {file_offset} < {prev_end}"
            )
        prev_end = file_offset + total

        done = 0
        while done < total:
            position = file_offset + done
            if pieces:
                gap = position - read_end
                if gap > max_gap_bytes or position - read_start >= chunk_bytes:
                    reads.append((read_start, read_end - read_start, pieces))
                    pieces = []
            if not pieces:
                read_start = read_end = position
            length = min(total - done, chunk_bytes - (position - read_start))
            pieces.append((index, done, position - read_start, length))
            read_end = position + length
            done += length

    if pieces:
        reads.append((read_start, read_end - read_start, pieces))
    return reads


class _RangeUploader:
    """Worker pool copying file byte ranges into destination tensors.

    For CUDA destinations, each worker thread owns a dedicated CUDA stream and
    two pinned staging buffers so file ``preadv`` overlaps with async H2D DMA.
    For CPU destinations, workers read directly into host memory without CUDA.
    """

    def __init__(self, *, device: torch.device, num_threads: int, chunk_bytes: int):
        self._device = torch.device(device)
        self._is_cuda = self._device.type == "cuda"
        self._workers = max(1, num_threads)
        self._chunk_bytes = chunk_bytes
        self._local = threading.local()
        self._staging: List[torch.Tensor] = []
        self._staging_lock = threading.Lock()
        self._slot_lock = threading.Lock()
        self._next_slot = 0
        self._worker_slots: List[List[torch.Tensor]] = []
        self._fds: List[int] = []
        self._fd_lock = threading.Lock()
        if self._is_cuda:
            # Allocate one contiguous pinned staging pool on the caller thread so
            # workers do not contend on cudaHostAlloc / mmap_lock during upload.
            with torch.cuda.device(self._device):
                pool = torch.empty(
                    (self._workers, 2, chunk_bytes),
                    dtype=torch.uint8,
                    pin_memory=True,
                )
            self._staging.append(pool)
            self._worker_slots = [
                [pool[w, 0], pool[w, 1]] for w in range(self._workers)
            ]
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._workers, thread_name_prefix="slab-upload"
        )

    def _open_cached(self, fds: dict[str, int], path: str) -> int:
        fd = fds.get(path)
        if fd is None:
            fd = os.open(path, _OPEN_FLAGS)
            fds[path] = fd
            with self._fd_lock:
                self._fds.append(fd)
        return fd

    def close_fds(self) -> None:
        with self._fd_lock:
            fds = list(self._fds)
            self._fds.clear()
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._local = threading.local()
        self.close_fds()
        with self._staging_lock:
            self._worker_slots.clear()
            _release_pinned(self._staging)

    def submit(
        self,
        path: str,
        file_offset: int,
        size: int,
        pieces: List[Tuple[torch.Tensor, int, int]],
    ) -> concurrent.futures.Future:
        if self._is_cuda:
            return self._executor.submit(
                self._upload_cuda, path, file_offset, size, pieces
            )
        return self._executor.submit(self._upload_host, path, file_offset, size, pieces)

    def _upload_cuda(
        self,
        path: str,
        file_offset: int,
        size: int,
        pieces: List[Tuple[torch.Tensor, int, int]],
    ) -> torch.cuda.Event:
        state = getattr(self._local, "cuda_state", None)
        if state is None:
            torch.cuda.set_device(self._device)
            with self._slot_lock:
                slot_idx = self._next_slot
                self._next_slot += 1
            if slot_idx < len(self._worker_slots):
                buffers = self._worker_slots[slot_idx]
            else:
                buffers = [
                    torch.empty(self._chunk_bytes, dtype=torch.uint8, pin_memory=True)
                    for _ in range(2)
                ]
                with self._staging_lock:
                    self._staging.extend(buffers)
            state = self._local.cuda_state = [
                torch.cuda.Stream(device=self._device),
                buffers,
                [None, None],
                0,
                {},
            ]
        stream, staging, copied, turn, fds = state
        state[3] = turn ^ 1
        if copied[turn] is not None:
            # Wait for the prior async H2D from this buffer before refilling it.
            copied[turn].synchronize()
        buffer = staging[turn]
        view = memoryview(buffer.numpy())[:size]
        fd = self._open_cached(fds, path)
        _pread_exact(fd, view, file_offset, path)
        with torch.cuda.stream(stream):
            for target, start, length in pieces:
                target.copy_(buffer[start : start + length], non_blocking=True)
            event = torch.cuda.Event()
            event.record(stream)
        copied[turn] = event
        return event

    def _upload_host(
        self,
        path: str,
        file_offset: int,
        size: int,
        pieces: List[Tuple[torch.Tensor, int, int]],
    ) -> None:
        state = getattr(self._local, "host_state", None)
        if state is None:
            state = self._local.host_state = [None, {}]
        buf, fds = state
        fd = self._open_cached(fds, path)

        # Fast path: one CPU tensor covers the whole read — read directly in place.
        if (
            len(pieces) == 1
            and pieces[0][1] == 0
            and pieces[0][2] == size
            and pieces[0][0].device.type == "cpu"
        ):
            target = pieces[0][0]
            _pread_exact(fd, memoryview(target.numpy()), file_offset, path)
            return

        if buf is None or len(buf) < size:
            buf = bytearray(max(size, self._chunk_bytes))
            state[0] = buf
        view = memoryview(buf)[:size]
        _pread_exact(fd, view, file_offset, path)
        src = torch.frombuffer(view, dtype=torch.uint8)
        for target, start, length in pieces:
            target.copy_(src[start : start + length])


class PendingRangeUploads:
    """In-flight file-range uploads; ``wait()`` blocks until all bytes land."""

    def __init__(
        self,
        uploader: Optional[_RangeUploader],
        futures: List[concurrent.futures.Future],
    ):
        self._uploader = uploader
        self._error: Optional[BaseException] = None
        self.finished_at: Optional[float] = None
        if uploader is None:
            self.finished_at = time.perf_counter()
            self._watcher: Optional[threading.Thread] = None
        else:
            self._watcher = threading.Thread(
                target=self._watch,
                args=(futures,),
                name="slab-upload-wait",
                daemon=True,
            )
            self._watcher.start()

    @property
    def is_done(self) -> bool:
        return self.finished_at is not None

    def _watch(self, futures: List[concurrent.futures.Future]) -> None:
        try:
            for future in futures:
                event = future.result()
                if event is not None:
                    event.synchronize()
        except BaseException as exc:
            self._error = exc
        finally:
            self.finished_at = time.perf_counter()
            if self._uploader is not None:
                # Close fds promptly from the watcher thread; release pinned
                # host cache on the caller thread inside wait() to avoid
                # contending on CUDA host-allocator locks with main-thread work.
                self._uploader.close_fds()

    def wait(self) -> None:
        if self._watcher is not None:
            self._watcher.join()
        uploader = self._uploader
        if uploader is not None:
            self._uploader = None
            uploader.close()
        if self._error is not None:
            raise self._error


def start_file_range_uploads(
    jobs: Sequence[Tuple[str, Sequence[Tuple[int, torch.Tensor]]]],
    *,
    device: torch.device,
    num_threads: int = 8,
    max_gap_bytes: int = 0,
) -> PendingRangeUploads:
    """Start filling flat ``uint8`` tensors from file byte ranges.

    ``jobs`` lists ``(path, [(file_offset, target_tensor), ...])`` per file.
    """
    total_bytes = sum(target.numel() for _, ranges in jobs for _, target in ranges)
    if total_bytes == 0:
        return PendingRangeUploads(None, [])
    max_workers = max(1, num_threads)
    chunk_bytes = _range_chunk_bytes(total_bytes, max_workers)
    planned: List[Tuple[str, int, int, List[Tuple[torch.Tensor, int, int]]]] = []
    for path, ranges in jobs:
        reads = plan_range_reads(
            [(offset, target.numel()) for offset, target in ranges],
            chunk_bytes,
            max_gap_bytes=max_gap_bytes,
        )
        for file_offset, size, pieces in reads:
            targets = [
                (ranges[index][1][start : start + length], position, length)
                for index, start, position, length in pieces
            ]
            planned.append((path, file_offset, size, targets))
    if not planned:
        return PendingRangeUploads(None, [])
    workers = min(max_workers, len(planned))
    uploader = _RangeUploader(
        device=device, num_threads=workers, chunk_bytes=chunk_bytes
    )
    futures: List[concurrent.futures.Future] = []
    try:
        for path, file_offset, size, targets in planned:
            futures.append(uploader.submit(path, file_offset, size, targets))
    except BaseException:
        uploader.close()
        raise
    return PendingRangeUploads(uploader, futures)


def upload_file_ranges(
    jobs: Sequence[Tuple[str, Sequence[Tuple[int, torch.Tensor]]]],
    *,
    device: torch.device,
    num_threads: int = 8,
    max_gap_bytes: int = 0,
) -> None:
    """Synchronously fill flat ``uint8`` tensors from file byte ranges."""
    start_file_range_uploads(
        jobs,
        device=device,
        num_threads=num_threads,
        max_gap_bytes=max_gap_bytes,
    ).wait()
