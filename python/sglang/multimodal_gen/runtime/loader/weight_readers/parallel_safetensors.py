# SPDX-License-Identifier: Apache-2.0
"""Parallel safetensors reads into GPU memory, with bounded staging.

The kept tensors of all files are laid end to end as one byte stream, in the order the
default reader yields them and in the dtypes the model uses. A pool of threads reads the
stream with os.preadv into small pinned buffers, with O_DIRECT when a file is not cached.
The GPU copies or converts each piece straight out of the pinned buffer.

A rank that reads alone fills its tensors directly, or only the parts of them that its
parameters take (read_parts). In a load group the stream moves
through two windows on every GPU: each rank fills 1/N of a window, the shares are
all-gathered in place over the device fabric (xGMI / NVLink), and the window is copied into
the tensors, so a replicated component is read from storage once per node. The last tensors
take over the memory of the windows, and every rank reads those itself.
"""

import ctypes
import errno
import functools
import io
import itertools
import json
import math
import mmap
import os
import queue
import struct
import threading
import time
import traceback
import zlib
from bisect import bisect_left, bisect_right
from collections import Counter, deque
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from types import SimpleNamespace
from typing import ClassVar, Literal, NamedTuple

import torch
import torch.distributed as dist

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

DirectIoMode = Literal["auto", "always", "never"]

MIN_THREADS = 2
MAX_THREADS = 8
# Pinned memory of one thread.
MIN_CHUNK_BYTES = 512 << 10
MAX_CHUNK_BYTES = 8 << 20
# Private memory of a load besides the pinned chunks: headers and plans, which grow with
# the number of tensors, and, for each thread, its stack.
BOOKKEEPING_BYTES = 512 << 10
TENSOR_BYTES = 1 << 10
THREAD_BYTES = 1 << 17
LEAST_PINNED_BYTES = MIN_THREADS * (MIN_CHUNK_BYTES + THREAD_BYTES)
# A thread takes this much of the stream at once and moves it in pinned chunks.
REQUEST_BYTES = 16 << 20
# Memory is allocated this far ahead of the tensors already yielded. A loader that merges
# tensors frees the parts only after it has received them.
ALLOCATE_AHEAD_BYTES = 128 << 20
# The kernel may cut a longer request to the read-ahead of the disk, 128 KiB by default.
READ_AHEAD_BYTES = 128 << 10
# The kernel adds pages to the cache of one file at about 10 GB/s, however many threads
# read it. A fast disk needs several files at once.
FILES_FILLED_AT_ONCE = 4
# The staging windows of a load group. One is read while another one is copied.
WINDOW_BYTES = 64 << 20
WINDOW_COUNT = 2
DIRECT_IO_ALIGN = 4096
# PyTorch rounds the size of a tensor in GPU memory up to this.
ALLOCATION_ALIGN = 512
# A file this resident by mincore is read through the page cache.
HOT_RESIDENT_FRACTION = 0.9
MINCORE_SAMPLES = 64
# Left free for the weight loaders' own temporaries while the staging windows live.
STAGING_HEADROOM_BYTES = 4 << 30

SAFETENSORS_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U64": torch.uint64,
    "U32": torch.uint32,
    "U16": torch.uint16,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E8M0": torch.float8_e8m0fnu,
}


def round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


# Dtypes that a plain cast converts. Quantized ones need their scales.
CASTABLE_DTYPES = {torch.float64, torch.float32, torch.float16, torch.bfloat16}
# Every tensor starts here in the stream, so that its part of a window can be viewed as
# its dtype.
STREAM_ALIGN = 8


class StreamTensor(NamedTuple):
    """A kept tensor and the bytes [begin, end) it takes in the stream."""

    name: str
    dtype: torch.dtype
    shape: list[int]
    begin: int
    end: int
    is_cast: bool = False


class FileRange(NamedTuple):
    """Contiguous bytes of one file that fill the stream bytes [begin, end).

    Elements are cast from file_dtype to dtype. Without a cast both are uint8.
    """

    file_index: int
    file_offset: int
    begin: int
    end: int
    file_dtype: torch.dtype = torch.uint8
    dtype: torch.dtype = torch.uint8

    def file_bytes(self, stream_bytes: int) -> int:
        return stream_bytes // self.dtype.itemsize * self.file_dtype.itemsize

    @property
    def length(self) -> int:
        """Bytes to read from the file."""
        return self.file_bytes(self.end - self.begin)


def plan_stream(
    headers: list[tuple[int, dict[str, dict]]],
    key_filter: Callable[[str], bool] | None,
    target_dtype: Callable[[str], torch.dtype | None] | None = None,
) -> tuple[list[StreamTensor], list[FileRange]]:
    """Lay the kept tensors of all files end to end.

    Tensors are ordered by name within a file, as safetensors lists them, so two names
    that map to one parameter resolve as they do in the default reader.
    """
    tensors: list[StreamTensor] = []
    ranges: list[FileRange] = []
    end = 0
    for file_index, (data_start, header) in enumerate(headers):
        for name in sorted(header):
            if key_filter is not None and not key_filter(name):
                continue
            entry = header[name]
            file_dtype = SAFETENSORS_DTYPES.get(entry["dtype"])
            if file_dtype is None:
                raise ValueError(
                    f"tensor {name} has unsupported safetensors dtype {entry['dtype']}"
                )
            dtype = target_dtype(name) if target_dtype is not None else None
            if dtype not in CASTABLE_DTYPES or file_dtype not in CASTABLE_DTYPES:
                dtype = file_dtype
            file_begin, file_end = (data_start + at for at in entry["data_offsets"])
            begin = round_up(end, STREAM_ALIGN)
            end = (
                begin + (file_end - file_begin) // file_dtype.itemsize * dtype.itemsize
            )
            is_cast = dtype != file_dtype
            tensors.append(
                StreamTensor(name, dtype, entry["shape"], begin, end, is_cast)
            )
            if begin == end:
                continue
            cast = (file_dtype, dtype) if is_cast else ()
            added = FileRange(file_index, file_begin, begin, end, *cast)
            last = ranges[-1] if ranges else None
            if (
                last is not None
                and last.file_index == file_index
                and last.end == begin
                and last.file_offset + last.length == file_begin
                and (last.file_dtype, last.dtype) == (added.file_dtype, added.dtype)
            ):
                ranges[-1] = last._replace(end=end)
            else:
                ranges.append(added)
    return tensors, ranges


def plan_reads(
    ranges: list[FileRange], begin: int, end: int, capacity: int
) -> list[FileRange]:
    """Cut the stream bytes [begin, end) into reads of at most `capacity` file bytes.

    Reads end on a block boundary of the file where they can, for O_DIRECT.
    """
    reads = []
    first = max(bisect_right(ranges, begin, key=lambda item: item.begin) - 1, 0)
    for item in ranges[first:]:
        if item.begin >= end:
            break
        position = max(begin, item.begin)
        stop = min(end, item.end)
        while position < stop:
            file_offset = item.file_offset + item.file_bytes(position - item.begin)
            room = capacity - file_offset % DIRECT_IO_ALIGN
            length = room // item.file_dtype.itemsize * item.dtype.itemsize
            read_end = min(stop, position + length)
            reads.append(
                item._replace(file_offset=file_offset, begin=position, end=read_end)
            )
            position = read_end
    return reads


class WeightPart(NamedTuple):
    """The part of a checkpoint tensor that one parameter takes, and where it goes.

    Each row of the target is contiguous in the file. The first one starts at
    file_offset, and `stride` elements lie between the starts of two rows.
    """

    file_index: int
    file_offset: int
    file_dtype: torch.dtype
    stride: int
    target: torch.Tensor

    @property
    def row_bytes(self) -> int:
        """The bytes of the file from one row to the next."""
        return self.stride * self.file_dtype.itemsize

    @property
    def gap_bytes(self) -> int:
        return self.row_bytes - self.target.shape[1] * self.file_dtype.itemsize


class PinnedPool(NamedTuple):
    """Reader threads and the pinned memory of each."""

    num_threads: int
    chunk_bytes: int


def bytes_to_spare(mapped_bytes: int, copied_bytes: int, count: int) -> int:
    """Pinned memory with which a load of `count` tensors needs as much host memory as
    the default reader, which maps files and has a copy of one tensor in host memory.

    A mapping takes 8 bytes of page tables per page.
    """
    page_table_bytes = mapped_bytes // mmap.PAGESIZE * 8
    return page_table_bytes + copied_bytes - BOOKKEEPING_BYTES - count * TENSOR_BYTES


def pinned_bytes_to_spare(
    tensors: list[StreamTensor],
    ranges: list[FileRange],
    ranks: int,
    host_copy_bytes: int = 0,
) -> int:
    """`bytes_to_spare` for a caller that keeps every tensor, and with them the mapping
    of every file. `ranks` share the pages and convert on the GPU. Each of them holds
    `host_copy_bytes` of copied weights before it touches the other pages."""
    converted_bytes = 0
    if ranks == 1:
        converted_bytes = max(
            (t.end - t.begin for t in tensors if t.is_cast), default=0
        )
    mapped_bytes = sum(item.length for item in ranges) // ranks
    room = bytes_to_spare(mapped_bytes, converted_bytes, len(tensors))
    # Chunks for more than this would stay empty. Those that go through the windows
    # would wait until one is free.
    bytes_at_once = mapped_bytes
    if ranks > 1:
        bytes_at_once = min(mapped_bytes, WINDOW_COUNT * WINDOW_BYTES // ranks)
    num_threads = min(bytes_at_once // MIN_CHUNK_BYTES, MAX_THREADS)
    room_for_copies = min(
        bytes_to_spare(0, host_copy_bytes, len(tensors)),
        bytes_at_once + num_threads * THREAD_BYTES,
    )
    return max(room, room_for_copies)


def pinned_bytes_for_parts(parts: dict[str, list[WeightPart]]) -> int:
    """`bytes_to_spare` for a caller that drops each tensor, and with the last one of a
    file its mapping. A copy from separate rows or to another dtype starts with a copy in
    host memory."""
    file_bytes: Counter[int] = Counter()
    copied_bytes = 0
    for part in itertools.chain.from_iterable(parts.values()):
        # a gap of a page or more stays out of the page tables
        read_bytes = part.row_bytes - max(part.gap_bytes - mmap.PAGESIZE, 0)
        file_bytes[part.file_index] += len(part.target) * read_bytes
        if part.gap_bytes or part.file_dtype != part.target.dtype:
            copied_bytes = max(copied_bytes, part.target.nbytes)
    mapped_bytes = max(file_bytes.values(), default=0)
    return bytes_to_spare(mapped_bytes, copied_bytes, len(parts))


def plan_pinned_pool(room: int) -> PinnedPool:
    """Divide the pinned memory among threads that can have more than the least chunk.
    The cost of each read and copy outweighs that of a thread less."""
    num_threads = room // (2 * MIN_CHUNK_BYTES + THREAD_BYTES)
    num_threads = min(max(num_threads, MIN_THREADS), MAX_THREADS)
    chunk_bytes = MIN_CHUNK_BYTES
    while (
        chunk_bytes < MAX_CHUNK_BYTES
        and num_threads * (2 * chunk_bytes + THREAD_BYTES) <= room
    ):
        chunk_bytes *= 2
    return PinnedPool(num_threads, chunk_bytes)


def plan_window(
    stream_bytes: int, window_index: int, world_size: int
) -> tuple[int, int, int]:
    """Return a window's [begin, end) in the stream and the share of each rank."""
    begin = window_index * WINDOW_BYTES
    end = min(begin + WINDOW_BYTES, stream_bytes)
    return begin, end, round_up(-(-(end - begin) // world_size), DIRECT_IO_ALIGN)


def plan_share(
    stream_bytes: int, window_index: int, rank: int, world_size: int
) -> tuple[int, int]:
    """The [begin, end) that one rank reads of a window."""
    begin, end, share = plan_window(stream_bytes, window_index, world_size)
    share_begin = min(begin + rank * share, end)
    return share_begin, min(share_begin + share, end)


@functools.cache
def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_long,
    ]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    return libc


def _resident_fraction(path: str, file_size: int) -> float:
    """Fraction of sampled pages of the file that mincore reports cached."""
    libc = _libc()
    fd = os.open(path, os.O_RDONLY)
    try:
        address = libc.mmap(None, file_size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    finally:
        os.close(fd)
    if address == ctypes.c_void_p(-1).value:
        return 0.0
    try:
        span_pages = 64
        span_bytes = span_pages * mmap.PAGESIZE
        residency = (ctypes.c_ubyte * span_pages)()
        resident_pages = sampled_pages = 0
        step = max(file_size // MINCORE_SAMPLES, span_bytes)
        for offset in range(0, max(file_size - span_bytes, 1), step):
            offset -= offset % mmap.PAGESIZE
            if libc.mincore(ctypes.c_void_p(address + offset), span_bytes, residency):
                return 0.0
            resident_pages += sum(page & 1 for page in residency)
            sampled_pages += span_pages
        return resident_pages / max(sampled_pages, 1)
    finally:
        libc.munmap(address, file_size)


def page_cache_is_hot(path: str) -> bool:
    """Whether the file is cached, so buffered reads cost no storage bandwidth.

    A timed buffered probe is deliberately not used: its own reads stay cached and
    make the next start of the same server judge a cold file hot.
    """
    return _resident_fraction(path, os.path.getsize(path)) >= HOT_RESIDENT_FRACTION


def open_for_read(path: str, use_direct_io: bool) -> tuple[int, bool]:
    """Open the file, with O_DIRECT when asked and supported (tmpfs rejects it)."""
    if use_direct_io:
        try:
            return os.open(path, os.O_RDONLY | os.O_DIRECT), True
        except OSError as exc:
            logger.debug(
                "O_DIRECT open failed (errno=%s); retrying with buffered reads",
                exc.errno,
            )
    return os.open(path, os.O_RDONLY), False


def pread_into(
    fd: int, view: memoryview, offset: int, min_bytes: int, *, is_direct: bool
) -> int:
    """Retry short reads, leaving any unsupported O_DIRECT tail to the caller."""
    got = 0
    while got < min_bytes:
        try:
            n = os.preadv(fd, [view[got:]], offset + got)
        except OSError as exc:
            if not is_direct or exc.errno != errno.EINVAL:
                raise
            break
        if n <= 0:
            raise OSError(f"short read at byte {offset + got}: got {got} < {min_bytes}")
        got += n
        if is_direct and got % DIRECT_IO_ALIGN:
            break
    return got


class PendingReads:
    """Reads that are waited for together."""

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.unfinished = 0

    def add(self) -> None:
        with self.condition:
            self.unfinished += 1

    def finish(self) -> None:
        with self.condition:
            self.unfinished -= 1
            self.condition.notify_all()

    def wait_until_read(self) -> None:
        """Block until every read has returned and its GPU copy is queued."""
        with self.condition:
            while self.unfinished:
                self.condition.wait()


class ReadRequest(NamedTuple):
    source: FileRange
    # (GPU bytes, their offset from the start of the source in the stream), complete
    # once targets_free is set
    targets: list[tuple[torch.Tensor, int]]
    targets_free: threading.Event
    pending: PendingReads


class RowsRequest(NamedTuple):
    # the rows of the target and what lies between them in the file
    source: FileRange
    stride: int
    target: torch.Tensor
    pending: PendingReads


class PinnedChunk:
    """Page-locked host memory for one piece of a file."""

    def __init__(self, chunk_bytes: int, device: torch.device):
        pinned = torch.empty(chunk_bytes, dtype=torch.uint8, pin_memory=True)
        # O_DIRECT needs an aligned destination address and length.
        pinned = pinned[-pinned.data_ptr() % DIRECT_IO_ALIGN :]
        self.data = pinned[: pinned.numel() // DIRECT_IO_ALIGN * DIRECT_IO_ALIGN]
        self.size = self.data.numel()
        self.view = memoryview(self.data.numpy())
        # The GPU can address page-locked memory, so it converts without a buffer of its
        # own. The tensor made here does not own the memory.
        address = SimpleNamespace(
            __cuda_array_interface__={
                "shape": (self.size,),
                "typestr": "|u1",
                "data": (self.data.data_ptr(), False),
                "version": 3,
            }
        )
        self.data_on_device = torch.as_tensor(address, device=device)
        self.elements: dict[tuple[torch.dtype, bool], torch.Tensor] = {}

    def as_elements(self, dtype: torch.dtype, on_device: bool) -> torch.Tensor:
        """The whole chunk as `dtype`, seen from the host or the GPU."""
        key = (dtype, on_device)
        if key not in self.elements:
            data = self.data_on_device if on_device else self.data
            self.elements[key] = data.view(dtype)
        return self.elements[key]


def rows_per_chunk(chunk_bytes: int, row_bytes: int) -> int:
    # O_DIRECT needs a block for what is in front of the first row, and a pinned chunk
    # may lose one to its own alignment.
    return (chunk_bytes - 2 * DIRECT_IO_ALIGN) // row_bytes


def split_targets(
    targets: list[tuple[torch.Tensor, int]], source: FileRange, pieces: list[FileRange]
) -> Iterator[tuple[int, int, torch.Tensor]]:
    """Cut the targets of the source at the ends of its pieces.

    Yields (first stream byte, number of elements, elements). Every tensor operation
    hands the GIL to another thread, so one operation cuts a whole target.
    """
    ends = [piece.end for piece in pieces]
    for target, offset in targets:
        begin = source.begin + offset
        end = begin + target.numel()
        inside = ends[bisect_right(ends, begin) : bisect_left(ends, end)]
        cuts = [begin, *inside, end]
        counts = [(b - a) // source.dtype.itemsize for a, b in itertools.pairwise(cuts)]
        yield from zip(cuts, counts, target.view(source.dtype).split(counts))


def empty_host_cache() -> None:
    # torch.accelerator has this function since torch 2.12.
    if hasattr(torch.accelerator, "empty_host_cache"):
        torch.accelerator.empty_host_cache()
    else:
        torch._C._host_emptyCache()


class StreamReader:
    """Threads that read byte ranges of files and copy them to the GPU.

    Each thread owns one pinned chunk. It takes a request and moves it piece by piece: it
    waits for its previous copy, reads the next piece and queues the copy or the
    conversion. All GPU work of a load is queued on the stream of the caller, which keeps
    it in order. The first stream of their own would make PyTorch create its whole pool
    of streams, which takes 68 MiB of GPU memory for as long as the process lives.
    """

    def __init__(
        self,
        device: torch.device,
        pool: PinnedPool,
        files: list[tuple[int, bool]],
    ):
        self.device = device
        self.stream = torch.cuda.current_stream(device)
        self.pool = pool
        self.files = files
        self.requests: queue.SimpleQueue[ReadRequest | RowsRequest | None] = (
            queue.SimpleQueue()
        )
        self.errors: list[BaseException] = []
        self.closing = False
        self.file_reached = 0
        self.threads: list[threading.Thread] = []
        try:
            for _ in range(pool.num_threads):
                thread = threading.Thread(target=self._run, daemon=True)
                thread.start()
                self.threads.append(thread)
        except BaseException:
            self.close()
            raise

    def _run(self) -> None:
        # Recording a torch.cuda.Event for each chunk holds up the other threads.
        copied = torch.Event(self.device)
        try:
            torch.cuda.set_device(self.device)
            torch.cuda.set_stream(self.stream)
            chunk = PinnedChunk(self.pool.chunk_bytes, self.device)
        except BaseException as error:  # re-raised by the consumer
            self.errors.append(error)
        while (request := self.requests.get()) is not None:
            try:
                if not self.closing and not self.errors:
                    self.file_reached = request.source.file_index
                    if isinstance(request, RowsRequest):
                        self._transfer_rows(request, chunk, copied)
                    else:
                        self._transfer(request, chunk, copied)
            except BaseException as error:  # re-raised by the consumer
                self.errors.append(error)
            pending = request.pending
            # The caller may free the targets as soon as the request is finished.
            del request
            pending.finish()
        # The chunk and the targets may be freed once the threads are joined.
        self.stream.synchronize()

    def _transfer(
        self, request: ReadRequest, chunk: PinnedChunk, copied: torch.Event
    ) -> None:
        source = request.source
        file_dtype, itemsize = source.file_dtype, source.dtype.itemsize
        whole_chunk = chunk.as_elements(file_dtype, source.dtype != file_dtype)
        chunk_count = chunk.size // file_dtype.itemsize
        pieces = plan_reads([source], source.begin, source.end, chunk.size)
        parts = None
        for piece in pieces:
            copied.synchronize()
            lead = self._read(piece, chunk.view)
            if parts is None:
                request.targets_free.wait()
                parts = deque(split_targets(request.targets, source, pieces))
            while parts and parts[0][0] < piece.end:
                part_begin, count, part = parts.popleft()
                if count == chunk_count:
                    part.copy_(whole_chunk, non_blocking=True)
                else:
                    first = lead + (part_begin - piece.begin) // itemsize
                    part.copy_(whole_chunk[first : first + count], non_blocking=True)
            copied.record()

    def _transfer_rows(
        self, request: RowsRequest, chunk: PinnedChunk, copied: torch.Event
    ) -> None:
        source, stride = request.source, request.stride
        # The GPU gathers the rows, so the host needs no second buffer.
        whole_chunk = chunk.as_elements(source.file_dtype, on_device=True)
        itemsize = source.file_dtype.itemsize
        begin = 0
        for part in request.target.split(rows_per_chunk(chunk.size, stride * itemsize)):
            count, width = part.shape
            end = begin + ((count - 1) * stride + width) * itemsize
            piece = source._replace(
                file_offset=source.file_offset + begin, begin=begin, end=end
            )
            copied.synchronize()
            lead = self._read(piece, chunk.view)
            rows = whole_chunk.as_strided((count, width), (stride, 1), lead)
            part.copy_(rows, non_blocking=True)
            copied.record()
            begin += count * stride * itemsize

    def _read(self, piece: FileRange, view: memoryview) -> int:
        fd, is_direct = self.files[piece.file_index]
        # O_DIRECT reads start on a block boundary, which a kept tensor need not
        lead_bytes = piece.file_offset % DIRECT_IO_ALIGN if is_direct else 0
        wanted = lead_bytes + piece.length
        stop = round_up(wanted, DIRECT_IO_ALIGN) if is_direct else wanted
        begin = piece.file_offset - lead_bytes
        got = pread_into(fd, view[:stop], begin, wanted, is_direct=is_direct)
        if got < wanted:
            raise OSError(f"short read at byte {begin}: got {got} < {wanted}")
        lead, unaligned_bytes = divmod(lead_bytes, piece.file_dtype.itemsize)
        if unaligned_bytes:
            view[: piece.length] = view[lead_bytes:wanted]
            return 0
        return lead  # elements in front of the piece

    def submit(self, request: ReadRequest | RowsRequest) -> None:
        request.pending.add()
        self.requests.put(request)

    def raise_errors(self) -> None:
        if self.errors:
            raise self.errors[0]

    def close(self) -> None:
        self.closing = True
        for _ in self.threads:
            self.requests.put(None)
        for thread in self.threads:
            thread.join()
        for error in self.errors:
            # The frames of a failed thread hold its pinned chunk.
            traceback.clear_frames(error.__traceback__)
        # The pinned buffers would otherwise stay allocated for the life of the server.
        empty_host_cache()


class StreamDestinations:
    """The tensors of the stream, allocated and completed in stream order."""

    def __init__(self, tensors: list[StreamTensor], device: torch.device):
        self.tensors = tensors
        self.device = device
        self.allocated_count = 0
        # allocated, with bytes that no read or window has covered yet
        self.uncovered: deque[tuple[StreamTensor, torch.Tensor]] = deque()

    @property
    def next_begin(self) -> float:
        """Where the next tensor to allocate starts, infinity after the last one."""
        if self.allocated_count == len(self.tensors):
            return math.inf
        return self.tensors[self.allocated_count].begin

    def allocate_next(self) -> tuple[StreamTensor, torch.Tensor]:
        tensor = self.tensors[self.allocated_count]
        weight = torch.empty(
            tensor.end - tensor.begin, dtype=torch.uint8, device=self.device
        )
        self.allocated_count += 1
        if weight.numel():
            self.uncovered.append((tensor, weight))
        return tensor, weight

    def cover(self, begin: int, end: int) -> list[tuple[torch.Tensor, int]]:
        """Split the stream bytes [begin, end), which follow the last covered ones,
        into (tensor bytes, offset from begin)."""
        pieces = []
        while self.uncovered:
            tensor, weight = self.uncovered[0]
            if tensor.begin >= end:
                break
            piece_begin = max(begin, tensor.begin)
            piece_end = min(end, tensor.end)
            pieces.append(
                (
                    weight[piece_begin - tensor.begin : piece_end - tensor.begin],
                    piece_begin - begin,
                )
            )
            if tensor.end > end:
                break
            self.uncovered.popleft()
        return pieces


def load_conversions(
    dtypes: set[tuple[torch.dtype, torch.dtype]], device: torch.device
) -> None:
    """The first conversion loads its GPU kernel through host memory. That is over
    before the pinned memory exists."""
    for file_dtype, dtype in dtypes:
        torch.empty(1, dtype=file_dtype, device=device).to(dtype)


def as_weight(tensor: StreamTensor, data: torch.Tensor) -> tuple[str, torch.Tensor]:
    return tensor.name, data.view(tensor.dtype).view(tensor.shape)


def read_into_tensors(
    tensors: list[StreamTensor],
    ranges: list[FileRange],
    reader: StreamReader,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Read the stream from the first of the tensors on straight into them, without a
    staging buffer on the GPU."""
    destinations = StreamDestinations(tensors, reader.device)
    begin, end = (tensors[0].begin, tensors[-1].end) if tensors else (0, 0)
    reads = deque(plan_reads(ranges, begin, end, REQUEST_BYTES))
    queued: deque[ReadRequest] = deque()
    without_targets: deque[ReadRequest] = deque()
    allocated: deque[tuple[StreamTensor, torch.Tensor]] = deque()
    try:
        while reads or queued:
            # Every thread has a next request.
            while reads and len(queued) < 2 * reader.pool.num_threads:
                request = ReadRequest(
                    reads.popleft(), [], threading.Event(), PendingReads()
                )
                reader.submit(request)
                queued.append(request)
                without_targets.append(request)
            request = queued.popleft()
            position = request.source.end
            while destinations.next_begin < position + ALLOCATE_AHEAD_BYTES:
                allocated.append(destinations.allocate_next())
            while (
                without_targets
                and without_targets[0].source.end <= destinations.next_begin
            ):
                ready = without_targets.popleft()
                ready.targets.extend(
                    destinations.cover(ready.source.begin, ready.source.end)
                )
                ready.targets_free.set()
            request.pending.wait_until_read()
            reader.raise_errors()
            while allocated and allocated[0][0].end <= position:
                yield as_weight(*allocated.popleft())
        # Tensors without elements after the last read
        while destinations.allocated_count < len(tensors):
            allocated.append(destinations.allocate_next())
        while allocated:
            yield as_weight(*allocated.popleft())
    finally:
        for request in without_targets:
            request.targets_free.set()


def requests_for_parts(
    parts: list[WeightPart], chunk_bytes: int, pending: PendingReads
) -> Iterator[ReadRequest | RowsRequest]:
    """Cut the parts, which are in the order of the files, into requests."""
    targets_free = threading.Event()
    targets_free.set()
    for part in parts:
        offset = part.file_offset
        # Skipping less than the disk reads ahead saves nothing.
        if (
            len(part.target) > 1
            and part.gap_bytes < READ_AHEAD_BYTES
            and rows_per_chunk(chunk_bytes, part.row_bytes)
        ):
            dtypes = (part.file_dtype, part.file_dtype)
            for target in part.target.split(max(REQUEST_BYTES // part.row_bytes, 1)):
                rows_bytes = len(target) * part.row_bytes
                source = FileRange(
                    part.file_index, offset, 0, rows_bytes - part.gap_bytes, *dtypes
                )
                yield RowsRequest(source, part.stride, target, pending)
                offset += rows_bytes
            continue
        is_cast = part.file_dtype != part.target.dtype
        dtypes = (part.file_dtype, part.target.dtype) if is_cast else ()
        for row in part.target:
            target = row.view(torch.uint8)
            source = FileRange(part.file_index, offset, 0, len(target), *dtypes)
            for piece in plan_reads([source], 0, source.end, REQUEST_BYTES):
                targets = [(target[piece.begin : piece.end], 0)]
                yield ReadRequest(piece, targets, targets_free, pending)
            offset += part.row_bytes


def read_parts(
    files: list[str],
    parts: dict[str, list[WeightPart]],
    group: dist.ProcessGroup | None,
    direct_io: DirectIoMode,
) -> None:
    """Read the parts of each named tensor straight into their targets.

    The ranks of the group read their parts of the same tensors at the same time.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    start = time.perf_counter()
    in_order = sorted(
        itertools.chain.from_iterable(parts.values()),
        key=lambda part: (part.file_index, part.file_offset),
    )
    opened: list[tuple[int, bool]] = []
    reader = None

    def ranges_to_fill() -> list[FileRange]:
        headers = [read_safetensors_header(path) for path in files]
        _, ranges = plan_stream(headers, parts.__contains__)
        return [item for item in ranges if not opened[item.file_index][1]]

    try:
        for path in files:
            use_direct_io = direct_io == "always" or (
                direct_io == "auto" and not page_cache_is_hot(path)
            )
            opened.append(open_for_read(path, use_direct_io))
        load_conversions({(p.file_dtype, p.target.dtype) for p in in_order}, device)
        pool = plan_pinned_pool(pinned_bytes_for_parts(parts))
        reader = StreamReader(device, pool, opened)
        pending = PendingReads()
        with filling_page_cache(
            files, ranges_to_fill, group, lambda: reader.file_reached
        ):
            for request in requests_for_parts(in_order, pool.chunk_bytes, pending):
                reader.submit(request)
            pending.wait_until_read()
        reader.raise_errors()
    finally:
        if reader is not None:
            reader.close()
        for fd, _ in opened:
            os.close(fd)
    logger.info(
        "parallel_safetensors: %.1f GB in place in %.1fs, %d/%d files with O_DIRECT, "
        "%d threads with %d KiB each",
        sum(part.target.nbytes for part in in_order) / 1e9,
        time.perf_counter() - start,
        sum(is_direct for _, is_direct in opened),
        len(opened),
        pool.num_threads,
        pool.chunk_bytes >> 10,
    )


def allocated_bytes(tensor: StreamTensor) -> int:
    return round_up(tensor.end - tensor.begin, ALLOCATION_ALIGN)


def count_shared(tensors: list[StreamTensor], staging_bytes: int) -> int:
    """How many tensors go through the windows. The others take at least the memory of
    the windows, so that a load needs no memory besides its tensors."""
    room = staging_bytes
    for index in range(len(tensors) - 1, -1, -1):
        room -= allocated_bytes(tensors[index])
        if room <= 0:
            return index
    return 0


def allocate_windows(
    staging_bytes: int, load_bytes: int, device: torch.device
) -> torch.Tensor:
    """Take the end of the free memory that the load fills. The last tensors get it
    together with what is still free in front of it, so one of them can be larger than
    the windows."""
    largest_free_bytes = max(
        (
            block["size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == device.index
            for block in segment["blocks"]
            if block["state"] == "inactive"
        ),
        default=0,
    )
    in_front = torch.empty(
        max(min(largest_free_bytes, load_bytes) - staging_bytes, 0),
        dtype=torch.uint8,
        device=device,
    )
    windows = torch.empty(staging_bytes, dtype=torch.uint8, device=device)
    del in_front
    return windows


def read_together(
    tensors: list[StreamTensor],
    ranges: list[FileRange],
    reader: StreamReader,
    staging_bytes: int,
    group: dist.ProcessGroup,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Share the reads among the ranks of the group. The last tensors take over the
    memory of the staging windows, and every rank reads those itself."""
    shared = count_shared(tensors, staging_bytes)
    load_bytes = sum(map(allocated_bytes, tensors))
    yield from read_through_windows(
        tensors[:shared], ranges, reader, staging_bytes, load_bytes, group
    )
    error = None
    try:
        yield from read_into_tensors(tensors[shared:], ranges, reader)
    except Exception as exc:  # raised once the load group has agreed on it
        error = exc
    agree_on_read_success(error, "the end of the checkpoint", reader.device, group)


def read_through_windows(
    tensors: list[StreamTensor],
    ranges: list[FileRange],
    reader: StreamReader,
    staging_bytes: int,
    load_bytes: int,
    group: dist.ProcessGroup,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Read the stream up to the last of the tensors through the staging windows,
    together with the ranks of the group."""
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    status_buf = torch.zeros(1, dtype=torch.int64, device=reader.device)
    with checkpoint_metadata_check(reader.device, group):
        staging = allocate_windows(staging_bytes, load_bytes, reader.device)
    stream_bytes = tensors[-1].end if tensors else 0
    window_count = max(1, -(-stream_bytes // WINDOW_BYTES))
    windows = staging.chunk(WINDOW_COUNT)
    # One more than there is memory for, because only the GPU copy of a read has to wait.
    windows_ahead = WINDOW_COUNT + 1
    # releases[i] covers the last use of the memory before the stream's window i
    releases = [threading.Event() for _ in range(window_count + WINDOW_COUNT)]
    for release in releases[:WINDOW_COUNT]:
        release.set()
    started: deque[PendingReads] = deque()

    def start_window(window_index: int) -> None:
        pending = PendingReads()
        begin, end, share = plan_window(stream_bytes, window_index, world_size)
        share_begin, share_end = plan_share(
            stream_bytes, window_index, rank, world_size
        )
        capacity = round_up(-(-share // reader.pool.num_threads), DIRECT_IO_ALIGN)
        capacity = max(capacity, reader.pool.chunk_bytes)
        window = windows[window_index % WINDOW_COUNT]
        for source in plan_reads(ranges, share_begin, share_end, capacity):
            target = window[source.begin - begin : source.end - begin]
            reader.submit(
                ReadRequest(source, [(target, 0)], releases[window_index], pending)
            )
        started.append(pending)

    destinations = StreamDestinations(tensors, reader.device)
    allocated: deque[tuple[StreamTensor, torch.Tensor]] = deque()
    try:
        for window_index in range(min(windows_ahead, window_count)):
            start_window(window_index)
        for window_index in range(window_count):
            begin, end, share = plan_window(stream_bytes, window_index, world_size)
            is_last = window_index + 1 == window_count
            error: BaseException | None = None
            try:
                while destinations.next_begin < (math.inf if is_last else end):
                    allocated.append(destinations.allocate_next())
            except Exception as exc:  # raised once the load group has agreed on it
                error = exc
            pending = started.popleft()
            pending.wait_until_read()
            if reader.errors:
                error = reader.errors[0]
            agree_on_read_success(
                error,
                f"bytes {begin} to {end} of the checkpoint",
                reader.device,
                group,
                status_buf=status_buf,
            )
            window = windows[window_index % WINDOW_COUNT]
            if share:
                gathered = window[: share * world_size]
                dist.all_gather_into_tensor(
                    gathered, gathered[rank * share : (rank + 1) * share], group=group
                )
            for target, offset in destinations.cover(begin, end):
                target.copy_(window[offset : offset + target.numel()])
            releases[window_index + WINDOW_COUNT].set()
            if window_index + windows_ahead < window_count:
                start_window(window_index + windows_ahead)
            while allocated and allocated[0][0].end <= end:
                yield as_weight(*allocated.popleft())
    finally:
        for release in releases:
            release.set()


def ranks_can_stage(
    staging_bytes: int,
    retained_bytes: int,
    device: torch.device,
    group: dist.ProcessGroup,
) -> bool:
    """Whether the windows fit next to the loaded tensors on every rank of the group."""
    free_bytes = (
        torch.cuda.mem_get_info(device)[0]
        + torch.cuda.memory_reserved(device)
        - torch.cuda.memory_allocated(device)
    )
    fits = free_bytes - retained_bytes - STAGING_HEADROOM_BYTES >= staging_bytes
    agreed = torch.tensor([int(fits)], device=device)
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
    return bool(agreed.item())


def ranks_share_a_plan(
    files: list[str],
    tensors: list[StreamTensor],
    ranges: list[FileRange],
    device: torch.device,
    group: dist.ProcessGroup,
) -> bool:
    """Whether every rank of the group planned the same tensors from the same bytes of
    the same files. The all-gather assembles one window from the ranks' shares, so their
    layouts must match. Every rank must call this, or its peers wait for it."""
    plan = ([os.path.basename(path) for path in files], tensors, ranges, WINDOW_BYTES)
    digest = zlib.crc32(repr(plan).encode())
    lowest_and_highest = torch.tensor([digest, -digest], device=device)
    dist.all_reduce(lowest_and_highest, op=dist.ReduceOp.MIN, group=group)
    return lowest_and_highest[0].item() == -lowest_and_highest[1].item()


def agree_on_read_success(
    error: BaseException | None,
    path: str,
    device: torch.device,
    group: dist.ProcessGroup | None,
    *,
    status_buf: torch.Tensor | None = None,
) -> None:
    """Raise on every rank of the group if any rank failed to read its slab.

    A rank that raised alone would leave its peers waiting for it in the all-gather.
    Callers may pass a preallocated 1-element int64 ``status_buf`` on ``device``
    so error agreement never has to allocate GPU memory right after an OOM.
    """
    if group is not None:
        world_size = dist.get_world_size(group)
        # the lowest failing rank, or world_size when every rank read its slab
        val = world_size if error is None else dist.get_rank(group)
        if status_buf is not None:
            status_buf.fill_(val)
            failed_rank = status_buf
        else:
            failed_rank = torch.tensor([val], device=device)
        dist.all_reduce(failed_rank, op=dist.ReduceOp.MIN, group=group)
        if error is None and failed_rank.item() < world_size:
            raise RuntimeError(
                f"parallel_safetensors: rank {failed_rank.item()} failed to read "
                f"its slab while loading {path}; that rank raises the error"
            )
    if error is not None:
        raise error


@contextmanager
def checkpoint_metadata_check(
    device: torch.device, group: dist.ProcessGroup | None
) -> Iterator[None]:
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    agree_on_read_success(error, "checkpoint metadata", device, group)


def read_safetensors_header(path: str) -> tuple[int, dict[str, dict]]:
    # By default the buffer has the block size of the file system, 4 MiB on GPFS.
    with open(path, "rb", buffering=io.DEFAULT_BUFFER_SIZE) as file:
        (header_bytes,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(header_bytes))
    header.pop("__metadata__", None)
    return 8 + header_bytes, header


@contextmanager
def filling_page_cache(
    files: list[str],
    plan: Callable[[], list[FileRange]],
    group: dist.ProcessGroup | None,
    file_reached: Callable[[], int] = lambda: -1,
) -> Iterator[None]:
    """Until the block ends, load the next files of the plan into the page cache.

    The ranks of the group divide the files, and each takes its own section of a file
    when there are fewer files than ranks. `file_reached` is the file that is being
    read, -1 for none. It is left to its readers, which a second source of pages would
    slow down. No file far behind it is started, so that a host with little memory still
    has the pages when they are read.
    """
    rank, ranks = (
        (dist.get_rank(group), dist.get_world_size(group)) if group else (0, 1)
    )
    ended = threading.Event()

    def fill_file(
        index: int, ranges: list[FileRange], section: int, sections: int
    ) -> None:
        while index > file_reached() + FILES_FILLED_AT_ONCE:
            if ended.wait(0.001):
                return
        if index <= file_reached() or page_cache_is_hot(files[index]):
            return
        with open(files[index], "rb", 0) as file:
            for item in ranges:
                begin, end = (
                    item.file_offset + item.length * cut // sections
                    for cut in (section, section + 1)
                )
                for offset in range(begin, end, READ_AHEAD_BYTES):
                    if ended.is_set():
                        return
                    length = min(READ_AHEAD_BYTES, end - offset)
                    os.posix_fadvise(
                        file.fileno(), offset, length, os.POSIX_FADV_WILLNEED
                    )

    def fill() -> None:
        # The load itself reports a file that cannot be read.
        with suppress(Exception), ThreadPoolExecutor(FILES_FILLED_AT_ONCE) as pool:
            by_file = itertools.groupby(plan(), key=lambda item: item.file_index)
            kept = [(index, list(ranges)) for index, ranges in by_file]
            sections = -(-ranks // max(len(kept), 1))
            work = [
                (*file, part, sections) for file in kept for part in range(sections)
            ]
            for item in work[rank::ranks]:
                pool.submit(fill_file, *item)

    thread = threading.Thread(target=fill, daemon=True)
    thread.start()
    try:
        yield
    finally:
        ended.set()
        thread.join()


def reason_for_default_reader(
    files: list[str],
    *,
    key_filter: Callable[[str], bool] | None,
    target_dtype: Callable[[str], torch.dtype | None] | None,
    ranks: int,
    model_bytes: int | None = None,
    is_quantized: bool = False,
) -> str | None:
    """Why this load would take more memory with this reader than with the default one,
    or None if it would not. Every rank gets the same answer.

    `model_bytes` is the memory that the caller fills with the tensors it keeps.
    """
    headers = [read_safetensors_header(path) for path in sorted(files)]
    dtypes = {
        entry["dtype"]
        for _, header in headers
        for name, entry in header.items()
        if key_filter is None or key_filter(name)
    }
    if unknown := dtypes - SAFETENSORS_DTYPES.keys():
        return f"it has weights of type {', '.join(sorted(unknown))}"
    if is_quantized and not all(
        SAFETENSORS_DTYPES[d].is_floating_point for d in dtypes
    ):
        return "its weights are quantized to integers"
    tensors, ranges = plan_stream(headers, key_filter, target_dtype)
    if not tensors:
        return "it has no safetensors weights"
    if model_bytes is not None and model_bytes < sum(
        tensor.end - tensor.begin for tensor in tensors
    ):
        return "its files hold more bytes than the model"
    room = pinned_bytes_to_spare(tensors, ranges, ranks)
    if room < LEAST_PINNED_BYTES:
        return "it is too small to read in parallel without extra host memory"
    return None


def stage_safetensors_on_gpu(
    hf_weights_files: list[str],
    group: dist.ProcessGroup | None,
    *,
    key_filter: Callable[[str], bool] | None = None,
    target_dtype: Callable[[str], torch.dtype | None] | None = None,
    direct_io: DirectIoMode = "auto",
    host_copy_bytes: int = 0,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Yield (name, GPU tensor) for every kept tensor, in the default reader's order.

    Every yielded tensor owns its storage, and a floating-point one already has the
    dtype that target_dtype names. The ranks of the group split each window's bytes.
    Ranks that would read different tensors, or that lack memory for the windows, read
    alone.
    """
    hf_weights_files = sorted(hf_weights_files)
    device = torch.device("cuda", torch.cuda.current_device())
    start = time.perf_counter()
    files: list[tuple[int, bool]] = []
    reader = None
    try:
        with checkpoint_metadata_check(device, group):
            headers = [read_safetensors_header(path) for path in hf_weights_files]
            tensors, ranges = plan_stream(headers, key_filter, target_dtype)
            for path in hf_weights_files:
                use_direct_io = direct_io == "always" or (
                    direct_io == "auto" and not page_cache_is_hot(path)
                )
                files.append(open_for_read(path, use_direct_io))
        total_bytes = tensors[-1].end if tensors else 0
        ranks = dist.get_world_size(group) if group is not None else 1
        if group is not None and not ranks_share_a_plan(
            hf_weights_files, tensors, ranges, device, group
        ):
            logger.warning(
                "parallel_safetensors: the ranks of the load group keep different "
                "tensors, so every rank reads its own"
            )
            group = None
        if group is not None:
            window_bytes = plan_window(total_bytes, 0, ranks)[2] * ranks
            staging_bytes = WINDOW_COUNT * window_bytes
            if not ranks_can_stage(staging_bytes, total_bytes, device, group):
                needed = total_bytes + staging_bytes
                logger.warning(
                    "parallel_safetensors: %.1f GB of free GPU memory are needed to "
                    "share the reads, so every rank reads its own",
                    (needed + STAGING_HEADROOM_BYTES) / 1e9,
                )
                group = None
        with checkpoint_metadata_check(device, group):
            load_conversions({(r.file_dtype, r.dtype) for r in ranges}, device)
            pool = plan_pinned_pool(
                pinned_bytes_to_spare(tensors, ranges, ranks, host_copy_bytes)
            )
            reader = StreamReader(device, pool, files)
        cached_ranges = [item for item in ranges if not files[item.file_index][1]]
        with filling_page_cache(
            hf_weights_files,
            lambda: cached_ranges,
            group,
            lambda: reader.file_reached,
        ):
            if group is not None:
                yield from read_together(tensors, ranges, reader, staging_bytes, group)
            else:
                yield from read_into_tensors(tensors, ranges, reader)
    finally:
        if reader is not None:
            reader.close()
        for fd, _ in files:
            os.close(fd)
    elapsed = time.perf_counter() - start
    file_bytes = sum(item.length for item in ranges)
    logger.info(
        "parallel_safetensors: %.1f GB in %.1fs (%.1f GB/s per node), %d/%d files "
        "with O_DIRECT, %d threads with %d KiB each, %s",
        file_bytes / 1e9,
        elapsed,
        file_bytes / 1e9 / elapsed,
        sum(is_direct for _, is_direct in files),
        len(files),
        pool.num_threads,
        pool.chunk_bytes >> 10,
        "shared by the load group" if group is not None else "read alone",
    )


class ParallelSafetensorsReader:
    name: ClassVar[str] = "parallel_safetensors"
    # only the bytes of the kept tensors are read and staged
    supports_key_filter: ClassVar[bool] = True
    retains_file_mapping: ClassVar[bool] = False

    @classmethod
    def is_available(cls) -> bool:
        return torch.cuda.is_available()

    def iter_weights(
        self,
        files: list[str],
        *,
        device: str,
        to_cpu: bool,
        key_filter: Callable[[str], bool] | None = None,
        clone_tensors: bool = True,
        show_progress: bool = True,
        load_group: dist.ProcessGroup | None = None,
        target_dtype: Callable[[str], torch.dtype | None] | None = None,
        host_copy_bytes: int = 0,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        if to_cpu or torch.device(device).type != "cuda":
            raise ValueError(f"{self.name} stages on the GPU; got device {device}")
        yield from stage_safetensors_on_gpu(
            files,
            load_group,
            key_filter=key_filter,
            target_dtype=target_dtype,
            # A load that nobody asked to bypass the page cache leaves the files cached
            # for the next start, as the default reader does.
            direct_io=(
                "auto" if envs.SGLANG_DIFFUSION_PARALLEL_SAFETENSORS else "never"
            ),
            host_copy_bytes=host_copy_bytes,
        )
