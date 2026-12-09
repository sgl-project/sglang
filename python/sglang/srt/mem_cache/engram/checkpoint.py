"""Deferred safetensors row ranges used while publishing Engram tables."""

import json
import logging
import mmap
import os
import re
import threading
from bisect import bisect_right
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial

import torch
from safetensors import safe_open
from safetensors.torch import _getdtype

logger = logging.getLogger(__name__)

_READ_CHUNK_BYTES = 32 << 20

_ENGRAM_WEIGHT = re.compile(
    r"(?:^|\.)(?:engram\.embed\.(?:weight|scale)|ngram_embedding\.shard_\d+\.weight)$"
)


def is_engram_weight(name):
    return _ENGRAM_WEIGHT.search(name) is not None


def has_engram_weights(path):
    with safe_open(path, framework="pt", device="cpu") as file:
        return any(is_engram_weight(name) for name in file.keys())


def engram_row_sources(path, file, *, drop_cache=False):
    """Read offsets only after safe_open has validated this shard's header."""
    keys = [name for name in file.keys() if is_engram_weight(name)]
    if not keys:
        return {}
    with open(path, "rb") as header_file:
        size = int.from_bytes(header_file.read(8), "little")
        header = json.loads(header_file.read(size))
    sources = {}
    for name in keys:
        meta = header[name]
        shape = tuple(meta["shape"])
        if len(shape) != 2:
            raise ValueError(f"Expected a row matrix for {name}, got {shape}")
        # E8M0 may be missing from safetensors' Python dtype map.
        dtype = (
            torch.float8_e8m0fnu
            if meta["dtype"] == "F8_E8M0"
            else _getdtype(meta["dtype"])
        )
        lo, hi = meta["data_offsets"]
        if hi - lo != shape[0] * shape[1] * dtype.itemsize:
            raise ValueError(f"Invalid Engram row byte count for {name}")
        sources[name] = SafetensorRows(path, shape, dtype, 8 + size + lo, drop_cache)
    return sources


def _drop_whole_cached_pages(fd, begin, end, path):
    # Keep boundary pages that may contain unread neighboring rows.
    posix_fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if posix_fadvise is None or dontneed is None:
        return
    begin = -(-begin // mmap.PAGESIZE) * mmap.PAGESIZE
    length = end // mmap.PAGESIZE * mmap.PAGESIZE - begin
    if length <= 0:
        return
    try:
        posix_fadvise(fd, begin, length, dontneed)
    except OSError as e:
        logger.debug("Failed to drop file cache for %s: %s", path, e)


@dataclass(frozen=True)
class SafetensorRows:
    path: str
    shape: tuple
    dtype: torch.dtype
    offset: int
    # Deferred rows are read after the loader's per-file cache drop has run.
    drop_cache: bool = False

    def _row_offset(self, row):
        return self.offset + row * self.shape[1] * self.dtype.itemsize

    def drop_cached_rows(self, fd, start, stop):
        """Release the page cache of rows [start, stop) once they have been read."""
        if self.drop_cache:
            _drop_whole_cached_pages(
                fd, self._row_offset(start), self._row_offset(stop), self.path
            )

    def copy_into(self, fd, start, target):
        # Bound each read to 32 MiB, or one row if larger.
        source_row_bytes = self.shape[1] * self.dtype.itemsize
        chunk_rows = max(1, _READ_CHUNK_BYTES // max(1, source_row_bytes))
        direct = target.is_contiguous() and target.dtype == self.dtype
        read_buffer = None
        if not direct and len(target):
            read_buffer = torch.empty(
                (min(chunk_rows, len(target)), self.shape[1]),
                device="cpu",
                dtype=self.dtype,
            )
        for offset in range(0, len(target), chunk_rows):
            self._copy_chunk_into(
                fd, start + offset, target[offset : offset + chunk_rows], read_buffer
            )

    def _copy_chunk_into(self, fd, start, target, read_buffer):
        # Avoid safetensors backends that materialize entire tensors for slices.
        src = target if read_buffer is None else read_buffer[: len(target)]
        buf = memoryview(src.view(torch.uint8).numpy()).cast("B")
        offset = self._row_offset(start)
        while buf:
            size = os.preadv(fd, [buf], offset)
            if not size:
                raise EOFError(f"Short Engram row range in {self.path}")
            buf = buf[size:]
            offset += size
        if read_buffer is not None:
            if src.dtype == target.dtype:
                target.view(torch.uint8).numpy()[:] = src.view(torch.uint8).numpy()
            else:
                target.copy_(src)
        self.drop_cached_rows(fd, start, start + target.shape[0])


class EngramCheckpoint:
    """Pack checkpoint columns using global source row ranges."""

    def __init__(self, num_rows, columns, *, row_range=None):
        self.num_rows = num_rows
        self.start, self.stop = row_range or (0, num_rows)
        self.columns = {}
        self.ranges = {name: [] for name in columns}
        self.lock = threading.Lock()
        offset = 0
        for name, (width, dtype) in columns.items():
            end = offset + width * dtype.itemsize
            self.columns[name] = (slice(offset, end), width, dtype)
            offset = end
        self.row_bytes = offset
        self.rows = None
        self.sources = {name: {} for name in columns}

    def load(self, component, tensor, *, start=None):
        column, width, dtype = self.columns[component]
        deferred = isinstance(tensor, SafetensorRows)
        if start is None:
            if (
                tensor.dtype != dtype
                or tuple(tensor.shape) != (self.num_rows, width)
                or (
                    not deferred
                    and (tensor.device.type != "cpu" or not tensor.is_contiguous())
                )
            ):
                raise ValueError(
                    "Engram checkpoint component does not match the model layout"
                )
            start = 0
        if len(tensor.shape) != 2 or tensor.shape[1] != width:
            raise ValueError("Invalid Engram checkpoint row shape")
        end = start + tensor.shape[0]
        if not 0 <= start < end <= self.num_rows:
            raise ValueError("Invalid Engram checkpoint row range")

        with self.lock:
            ranges = self.ranges[component]
            if (start, end) in ranges:
                raise RuntimeError(f"Duplicate Engram checkpoint range for {component}")
            lo, hi = max(start, self.start), min(end, self.stop)
            if lo < hi:
                if deferred:
                    self.sources[component][start] = tensor
                else:
                    # Tensor-only loaders may reuse their input as soon as this returns.
                    if self.rows is None:
                        self.rows = torch.empty(
                            (self.stop - self.start, self.row_bytes),
                            device="cpu",
                            dtype=torch.uint8,
                        )
                    target = self.rows[lo - self.start : hi - self.start, column]
                    target.view(dtype).copy_(tensor.detach()[lo - start : hi - start])
            ranges.append((start, end))

    def validate(self):
        for name, ranges in self.ranges.items():
            ranges.sort()
            end = 0
            for start, stop in ranges:
                if start != end:
                    raise ValueError(
                        f"Engram checkpoint has missing or overlapping rows for {name}"
                    )
                end = stop
            if end != self.num_rows:
                raise ValueError(f"Incomplete Engram checkpoint for {name}")

    def _owned_sources(self):
        """Yield each deferred source with the global rows this worker reads from it."""
        for name, sources in self.sources.items():
            for source_start, source in sources.items():
                lo = max(source_start, self.start)
                hi = min(source_start + source.shape[0], self.stop)
                yield name, source, source_start, lo, hi

    @contextmanager
    def open_rows(self):
        """Yield (rows, reader); the reader is valid only inside this context."""
        with self.lock, ExitStack() as resources:
            self.validate()
            files = {}
            for _, source, *_ in self._owned_sources():
                if source.path not in files:
                    file = resources.enter_context(open(source.path, "rb", buffering=0))
                    files[source.path] = file.fileno()
            resources.callback(self._drop_cached_sources, files)
            if self.rows is None:
                yield None, partial(self.read_rows_into, files=files)
                return

            self.read_rows_into(0, self.rows.numpy(), files=files)
            yield self.rows, None

    def _drop_cached_sources(self, files):
        # Release pages spanning chunk boundaries after all reads finish.
        for _, source, source_start, lo, hi in self._owned_sources():
            source.drop_cached_rows(
                files[source.path], lo - source_start, hi - source_start
            )

    def read_rows_into(self, local_start, buffer, *, files):
        """Fill a chunk at local_start, relative to this worker's first row."""
        rows = torch.from_numpy(buffer)
        begin = self.start + local_start
        end = begin + len(rows)
        if not self.start <= begin <= end <= self.stop:
            raise ValueError("Engram reader request exceeds its table shard")
        if self.rows is not None:
            rows.copy_(self.rows[local_start : local_start + len(rows)])
        for name, (column, _, dtype) in self.columns.items():
            if not self.sources[name]:
                continue
            ranges = self.ranges[name]
            index = bisect_right(ranges, (begin, self.num_rows)) - 1
            at = begin
            while at < end:
                source_start, source_stop = ranges[index]
                upto = min(source_stop, end)
                target = rows[at - begin : upto - begin, column].view(dtype)
                source = self.sources[name].get(source_start)
                if source is not None:
                    source.copy_into(files[source.path], at - source_start, target)
                at = upto
                index += 1
