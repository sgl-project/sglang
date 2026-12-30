# SPDX-License-Identifier: Apache-2.0
"""Rank-sharded safetensors reads with parallel O_DIRECT, staged on the GPU.

Every rank of the load group reads a 1/N slab of each checkpoint file with a pool of
threads issuing os.preadv into pinned buffers, copies each chunk to its GPU as soon as it
lands, then the slabs are all-gathered in place over the device fabric (xGMI / NVLink),
so a replicated DiT is read from storage once per node. Each tensor is then copied out of
the staged file, so it suits direct-GPU loading only. A key filter narrows a file to the
bytes of the tensors it keeps before the ranks split it.
"""

import ctypes
import errno
import functools
import json
import mmap
import os
import queue
import struct
import threading
import time
import zlib
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from typing import ClassVar, Literal

import torch
import torch.distributed as dist

from sglang.multimodal_gen.runtime.loader.weight_readers.safetensors_mmap import (
    SafetensorsMmapReader,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

DirectIoMode = Literal["auto", "always", "never"]

DEFAULT_NUM_THREADS = 16
READ_CHUNK_BYTES = 64 << 20
DIRECT_IO_ALIGN = 4096
# A file this resident by mincore is read through the page cache.
HOT_RESIDENT_FRACTION = 0.9
MINCORE_SAMPLES = 64
# Left free for the weight loaders' own temporaries while the staging buffers live.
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


def plan_rank_reads(
    file_size: int, world_size: int, rank: int, num_threads: int
) -> tuple[int, list[tuple[int, int]]]:
    """Return the slab size and this rank's (offset, length) reads of a file.

    Slabs and reads start on DIRECT_IO_ALIGN boundaries; the slabs of all ranks
    tile [0, file_size) without gaps or overlap, and slab * world_size >= file_size.
    """
    slab_bytes = round_up(-(-file_size // world_size), DIRECT_IO_ALIGN)
    slab_start = rank * slab_bytes
    slab_end = min(file_size, slab_start + slab_bytes)
    if slab_end <= slab_start:
        return slab_bytes, []
    piece_bytes = max(
        round_up(-(-(slab_end - slab_start) // num_threads), DIRECT_IO_ALIGN),
        READ_CHUNK_BYTES,
    )
    reads = [
        (offset, min(piece_bytes, slab_end - offset))
        for offset in range(slab_start, slab_end, piece_bytes)
    ]
    return slab_bytes, reads


def plan_staged_ranges(
    file_size: int,
    data_start: int,
    header: dict[str, dict],
    key_filter: Callable[[str], bool] | None,
) -> tuple[list[tuple[int, int]], list[tuple[str, dict, int]]]:
    """Return the [begin, end) byte ranges of a file to stage, and (name, header
    entry, staged offset) of every tensor to yield.

    Without a filter that is the whole file. With one it is the bytes of the kept
    tensors alone, in file order, touching ranges merged; a staged offset counts
    from the start of the ranges laid end to end.
    """
    if key_filter is None:
        return [(0, file_size)], [
            (name, entry, data_start + entry["data_offsets"][0])
            for name, entry in header.items()
        ]
    ranges: list[tuple[int, int]] = []
    tensors = []
    earlier_ranges_bytes = 0
    kept = [(name, entry) for name, entry in header.items() if key_filter(name)]
    for name, entry in sorted(kept, key=lambda item: item[1]["data_offsets"]):
        begin, end = entry["data_offsets"]
        if ranges and begin <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
        else:
            if ranges:
                earlier_ranges_bytes += ranges[-1][1] - ranges[-1][0]
            ranges.append((begin, end))
        tensors.append((name, entry, earlier_ranges_bytes + begin - ranges[-1][0]))
    return [(data_start + begin, data_start + end) for begin, end in ranges], tensors


def locate_reads(
    ranges: list[tuple[int, int]], reads: list[tuple[int, int]]
) -> list[tuple[int, int, int]]:
    """Map (offset, length) reads of the staged ranges laid end to end onto the
    file: (file offset, staged offset, length) pieces, none crossing a range."""
    pieces = []
    range_start = 0
    for file_begin, file_end in ranges:
        range_end = range_start + file_end - file_begin
        for offset, length in reads:
            begin = max(offset, range_start)
            end = min(offset + length, range_end)
            if begin < end:
                pieces.append((file_begin + begin - range_start, begin, end - begin))
        range_start = range_end
    return pieces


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


class ShardReader:
    """Thread pool reading byte ranges of a file into a GPU buffer via pinned staging.

    Each thread owns one pinned chunk and one stream: it waits for its previous
    H2D copy, reads the next chunk, and enqueues the copy, so reads and H2D overlap.
    """

    def __init__(self, device: torch.device, num_threads: int):
        self.device = device
        self.pending_reads: queue.SimpleQueue = queue.SimpleQueue()
        self.errors: list[BaseException] = []
        self.threads = []
        ready = queue.SimpleQueue()
        try:
            for _ in range(num_threads):
                thread = threading.Thread(
                    target=self.read_loop, args=(ready,), daemon=True
                )
                thread.start()
                self.threads.append(thread)
            for _ in self.threads:
                ready.get()
            if self.errors:
                raise self.errors[0]
        except BaseException:
            self.close()
            raise

    def read_loop(self, ready: queue.SimpleQueue) -> None:
        try:
            torch.cuda.set_device(self.device)
            stream = torch.cuda.Stream(device=self.device)
            copy_done = torch.cuda.Event()
            copy_done.record(stream)
            # The pinned allocator rounds up to a power of two, so padding for
            # alignment would double the buffer.
            staging = torch.empty(READ_CHUNK_BYTES, dtype=torch.uint8, pin_memory=True)
            # O_DIRECT needs an aligned destination address.
            align_offset = -staging.data_ptr() % DIRECT_IO_ALIGN
            staging = staging[align_offset:]
            chunk_capacity = staging.numel() // DIRECT_IO_ALIGN * DIRECT_IO_ALIGN
            staging_view = memoryview(staging.numpy())
        except BaseException as error:
            self.errors.append(error)
            return
        finally:
            ready.put(None)
        while (request := self.pending_reads.get()) is not None:
            fd, is_direct, offset, length, destination, buffer_free, on_done = request
            try:
                stream.wait_event(buffer_free)
                position = 0
                while position < length:
                    # O_DIRECT reads start on a block boundary; a kept tensor need not
                    lead_bytes = (
                        (offset + position) % DIRECT_IO_ALIGN if is_direct else 0
                    )
                    chunk_bytes = min(chunk_capacity - lead_bytes, length - position)
                    request_bytes = (
                        round_up(lead_bytes + chunk_bytes, DIRECT_IO_ALIGN)
                        if is_direct
                        else chunk_bytes
                    )
                    copy_done.synchronize()
                    # an aligned O_DIRECT read running past EOF returns the bytes up to it
                    read_bytes = os.preadv(
                        fd,
                        [staging_view[:request_bytes]],
                        offset + position - lead_bytes,
                    )
                    if read_bytes < lead_bytes + chunk_bytes:
                        raise OSError(
                            f"short read at byte {offset + position}: "
                            f"{read_bytes - lead_bytes} < {chunk_bytes}"
                        )
                    with torch.cuda.stream(stream):
                        destination[position : position + chunk_bytes].copy_(
                            staging[lead_bytes : lead_bytes + chunk_bytes],
                            non_blocking=True,
                        )
                    copy_done.record(stream)
                    position += chunk_bytes
                copy_done.synchronize()
            except BaseException as error:  # re-raised by the consumer
                self.errors.append(error)
            finally:
                on_done()

    def submit(
        self,
        fd: int,
        is_direct: bool,
        offset: int,
        length: int,
        destination: torch.Tensor,
        buffer_free: torch.cuda.Event,
        on_done: Callable[[], None],
    ) -> None:
        self.pending_reads.put(
            (fd, is_direct, offset, length, destination, buffer_free, on_done)
        )

    def close(self) -> None:
        for _ in self.threads:
            self.pending_reads.put(None)
        for thread in self.threads:
            thread.join()


class PendingFile:
    """A file being read into a staging buffer; wait() blocks until all reads land."""

    def __init__(self, path: str, buffer_index: int, slab_bytes: int, fd: int):
        self.path = path
        self.buffer_index = buffer_index
        self.slab_bytes = slab_bytes
        self.fd = fd
        self._closed = False
        self._close_pending = False
        self.remaining = 0
        self.condition = threading.Condition()

    def add_read(self) -> None:
        with self.condition:
            self.remaining += 1

    def finish_read(self) -> None:
        with self.condition:
            self.remaining -= 1
            self.condition.notify_all()
            if not self.remaining and self._close_pending:
                self.close_fd()

    def close_fd(self) -> None:
        # An interrupted waiter must leave ownership with the outstanding reads.
        with self.condition:
            if self.remaining:
                self._close_pending = True
            elif not self._closed:
                self._closed = True
                os.close(self.fd)

    def wait(self) -> None:
        try:
            with self.condition:
                while self.remaining:
                    self.condition.wait()
        finally:
            self.close_fd()


def agree_on_buffer_count(
    buffer_bytes: int,
    retained_bytes: int,
    device: torch.device,
    group: dist.ProcessGroup | None,
) -> int:
    """How many whole-file staging buffers every rank of the group can afford."""
    free_bytes = (
        torch.cuda.mem_get_info(device)[0] - retained_bytes - STAGING_HEADROOM_BYTES
    )
    buffer_count = min(2, max(0, free_bytes // max(buffer_bytes, 1)))
    if group is not None:
        agreed = torch.tensor([buffer_count], device=device)
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
        buffer_count = int(agreed.item())
    return buffer_count


def ranks_share_a_plan(
    files: list[str],
    plans: list[tuple[list[tuple[int, int]], list[tuple[str, dict, int]]]],
    device: torch.device,
    group: dist.ProcessGroup,
) -> bool:
    """Whether every rank of the group planned the same tensors from the same ranges of
    the same files; the all-gather assembles one image from the ranks' slabs, so their
    layouts must match. Every rank must call this, or its peers wait for it."""
    digest = zlib.crc32(repr([os.path.basename(path) for path in files]).encode())
    digest = zlib.crc32(repr(plans).encode(), digest)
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
    with open(path, "rb") as file:
        (header_bytes,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(header_bytes))
    header.pop("__metadata__", None)
    return 8 + header_bytes, header


def stage_safetensors_on_gpu(
    hf_weights_files: list[str],
    group: dist.ProcessGroup | None,
    *,
    key_filter: Callable[[str], bool] | None = None,
    num_threads: int = DEFAULT_NUM_THREADS,
    direct_io: DirectIoMode = "auto",
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Yield (name, GPU tensor) for every tensor of the files, in file order.

    Every rank of `group` must call this with the same files at the same time; each
    reads 1/N of every file and the slabs are all-gathered. None reads alone. Each
    yielded tensor is a copy out of the staging buffer: the caller may keep it, and
    it has the allocator's alignment, which fused kernels need and a safetensors
    offset does not give. If not even one whole-file buffer fits in free GPU memory,
    the files are loaded by the default safetensors reader.

    With a `key_filter`, only the tensors it keeps are read, staged and yielded. Ranks
    whose filters keep different bytes cannot share slabs, so each then reads alone.
    """
    hf_weights_files = sorted(hf_weights_files)
    device = torch.device("cuda", torch.cuda.current_device())
    with checkpoint_metadata_check(device, group):
        plans = [
            plan_staged_ranges(
                os.path.getsize(path), *read_safetensors_header(path), key_filter
            )
            for path in hf_weights_files
        ]
    staged_ranges = [ranges for ranges, _ in plans]
    staged_tensors = [tensors for _, tensors in plans]
    if group is not None and not ranks_share_a_plan(
        hf_weights_files, plans, device, group
    ):
        logger.warning(
            "parallel_safetensors: the ranks of the load group keep different "
            "tensors; every rank reads its own"
        )
        group = None
    if not hf_weights_files:
        return
    world_size = dist.get_world_size(group) if group is not None else 1
    rank = dist.get_rank(group) if group is not None else 0
    staged_sizes = [
        sum(end - begin for begin, end in ranges) for ranges in staged_ranges
    ]
    total_bytes = sum(staged_sizes)
    buffer_bytes = plan_rank_reads(max(staged_sizes), world_size, 0, num_threads)[0]
    buffer_bytes *= world_size
    # callers may retain every yielded weight while the staging buffers are live
    retained_bytes = sum(
        entry["data_offsets"][1] - entry["data_offsets"][0]
        for tensors in staged_tensors
        for _, entry, _ in tensors
    )
    buffer_count = min(
        agree_on_buffer_count(buffer_bytes, retained_bytes, device, group),
        len(hf_weights_files),
    )
    if buffer_count == 0:
        logger.warning(
            "parallel_safetensors needs %.1f GB of free GPU memory to stage the "
            "largest checkpoint file; using the default safetensors loader",
            (retained_bytes + buffer_bytes + STAGING_HEADROOM_BYTES) / 1e9,
        )
        yield from SafetensorsMmapReader().iter_weights(
            hf_weights_files,
            device=str(device),
            to_cpu=False,
            key_filter=key_filter,
            show_progress=False,
        )
        return

    reader = None
    setup_error = None
    try:
        buffers = [
            torch.empty(buffer_bytes, dtype=torch.uint8, device=device)
            for _ in range(buffer_count)
        ]
        buffer_free = [torch.cuda.Event() for _ in buffers]
        for event in buffer_free:
            event.record()
        reader = ShardReader(device, num_threads)
    except Exception as error:
        setup_error = error
    start = time.perf_counter()
    direct_files = 0

    def start_file(file_index: int) -> PendingFile | None:
        try:
            return submit_file_reads(file_index)
        except Exception as error:  # raised once the load group has agreed on it
            reader.errors.append(error)
            return None

    def submit_file_reads(file_index: int) -> PendingFile:
        nonlocal direct_files
        path = hf_weights_files[file_index]
        buffer_index = file_index % buffer_count
        slab_bytes, reads = plan_rank_reads(
            staged_sizes[file_index], world_size, rank, num_threads
        )
        if direct_io == "auto":
            use_direct_io = not page_cache_is_hot(path)
        else:
            use_direct_io = direct_io == "always"
        fd, is_direct = open_for_read(path, use_direct_io)
        direct_files += is_direct
        pending = PendingFile(path, buffer_index, slab_bytes, fd)
        buffer = buffers[buffer_index]
        try:
            for file_offset, staged_offset, length in locate_reads(
                staged_ranges[file_index], reads
            ):
                pending.add_read()
                try:
                    reader.submit(
                        fd,
                        is_direct,
                        file_offset,
                        length,
                        buffer[staged_offset : staged_offset + length],
                        buffer_free[buffer_index],
                        pending.finish_read,
                    )
                except BaseException:
                    pending.finish_read()
                    raise
        except BaseException:
            # Drain any reads already enqueued before closing fd so worker
            # threads never read from a closed or reused descriptor.
            pending.wait()
            raise
        return pending

    active_pending: PendingFile | None = None
    upcoming: PendingFile | None = None
    try:
        agree_on_read_success(setup_error, "reader setup", device, group)
        upcoming = start_file(0)
        for file_index in range(len(hf_weights_files)):
            current = upcoming
            upcoming = None
            if current is not None:
                active_pending = current
                current.wait()
                active_pending = None
            agree_on_read_success(
                reader.errors[0] if reader.errors else None,
                hf_weights_files[file_index],
                device,
                group,
            )
            buffer = buffers[current.buffer_index]
            # a file with nothing kept stages no bytes on any rank
            if group is not None and current.slab_bytes:
                gathered = buffer[: current.slab_bytes * world_size]
                rank_slab = gathered[
                    rank * current.slab_bytes : (rank + 1) * current.slab_bytes
                ]
                dist.all_gather_into_tensor(gathered, rank_slab, group=group)
            has_next = file_index + 1 < len(hf_weights_files)
            tensors = staged_tensors[file_index]
            for tensor_index, (name, entry, staged_offset) in enumerate(tensors):
                begin, end = entry["data_offsets"]
                dtype = SAFETENSORS_DTYPES.get(entry["dtype"])
                if dtype is None:
                    raise ValueError(
                        f"{current.path}: tensor {name} has unsupported safetensors "
                        f"dtype {entry['dtype']}"
                    )
                weight = buffer[staged_offset : staged_offset + end - begin].clone()
                yield name, weight.view(dtype).view(entry["shape"])
                if buffer_count > 1 and tensor_index == 0 and has_next:
                    upcoming = start_file(file_index + 1)
            buffer_free[current.buffer_index].record()
            if has_next and (buffer_count == 1 or not tensors):
                upcoming = start_file(file_index + 1)
    finally:
        for pending in (active_pending, upcoming):
            if pending is not None:
                try:
                    pending.wait()
                except Exception:
                    try:
                        pending.close_fd()
                    except OSError:
                        pass
        if reader is not None:
            reader.close()
        torch.cuda.current_stream().synchronize()
    elapsed = time.perf_counter() - start
    logger.info(
        "parallel_safetensors: %.1f GB in %.1fs (%.1f GB/s per node), %d/%d files "
        "with O_DIRECT, %d staging buffers",
        total_bytes / 1e9,
        elapsed,
        total_bytes / 1e9 / elapsed,
        direct_files,
        len(hf_weights_files),
        buffer_count,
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
    ) -> Iterator[tuple[str, torch.Tensor]]:
        if to_cpu or torch.device(device).type != "cuda":
            raise ValueError(f"{self.name} stages on the GPU; got device {device}")
        yield from stage_safetensors_on_gpu(files, load_group, key_filter=key_filter)
