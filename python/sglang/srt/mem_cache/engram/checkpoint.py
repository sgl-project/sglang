"""Deferred safetensors row ranges used while publishing Engram tables."""

import json
import logging
import mmap
import os
import re
from dataclasses import dataclass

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
        # Some safetensors versions support E8M0 in Rust but omit it from
        # their Python dtype mapping.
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
    # Partial pages at either end may hold bytes of a neighbouring range that
    # has not been read yet, so only pages wholly inside [begin, end) are dropped.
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
        # Bound the read buffer even when a store requests its entire table.
        # A single row larger than the budget still has to be read in full.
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
        # Read only the requested bytes. Some safetensors pread backends first
        # materialize the entire source tensor even for a small row slice.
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
