"""Host-side storage for the offloaded Qwen4-Exp PLE n-gram table.

``--ple-offload-embedding`` keeps the PLE table (47.7 GiB in fp8 for
Qwen3.8-Flash-Next) out of device memory and lets the Triton gather kernel read
rows straight from a host pointer. Two backends provide that pointer:

``pinned`` (default)
    Page-locked host memory of exactly the table's size. On a discrete GPU this
    frees VRAM. On CUDA the table is an anonymous mapping on transparent huge
    pages, page-locked with ``cudaHostRegister`` (on base pages the random-row
    gather is bound by address translation); if that fails, ``cudaHostAlloc``.
    ``sycl::malloc_host`` on XPU for qwen4_moe / qwen4 checkpoints;
    ``torch.empty(..., pin_memory=True)`` on other builds and unmarked XPU
    checkpoints.

``file``
    A file-backed, shared ``mmap`` of a sparse file under
    ``--ple-offload-dir``. Meant for unified-memory parts (GB10 / DGX Spark and
    similar), where pinned host memory comes out of the *same* pool as the
    model weights and ``pinned`` therefore frees nothing: Qwen3.8-Flash-Next is
    126.0 GiB of weights on a 121.63 GiB box and does not boot with ``pinned``.
    The kernel dereferences the pageable pointer directly, which only works on
    devices that report ``cudaDevAttrPageableMemoryAccess`` (GB10 through the
    host page tables, a discrete GPU on the open kernel modules through HMM);
    rows are paged in from storage on demand, the file is sparse, deterministic
    in name and reused across restarts, and gathers of prefill size hint the
    page cache (``posix_fadvise(WILLNEED)``) so page faults are served
    concurrently instead of one at a time. A background trimmer keeps the
    mapping's resident set under a budget, because faulting rows in maps whole
    page-cache folios and the table would otherwise creep towards full
    residency (see ``PleFileRssTrimmer``).

This module has no Triton or CUDA-kernel imports so that its allocator and
prefetcher can be unit-tested on CPU.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import logging
import os
import re
import sys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Sequence

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_LIBC: Optional[ctypes.CDLL] = None
_WILLNEED_FAILED = False
_SMAPS_HEADER = re.compile(r"^([0-9a-f]+)-([0-9a-f]+) ")
_SMAPS_RSS = re.compile(r"^Rss:\s+(\d+) kB")

PLE_OFFLOAD_BACKENDS = ("pinned", "file")

# cudaDeviceAttr enum values (cuda_runtime_api.h).
_CUDA_DEV_ATTR_PAGEABLE_MEMORY_ACCESS = 88
_CUDA_DEV_ATTR_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES = 100
_MADV_RANDOM = 1
_MADV_DONTNEED = 4
_MADV_HUGEPAGE = 14
_PAGE_SHIFT = 12
# The huge-page table is used only with 64 KiB base pages (the hosts it was measured on),
# where a PMD huge page is 512 MiB; the mapping starts aligned to it.
_HUGEPAGE_BASE_PAGE = 64 << 10
_HUGEPAGE_ALIGN = 512 << 20
# Below this share of the table on huge pages the gather is translation-bound again.
_MIN_HUGEPAGE_COVERAGE = 0.9
# One MADV_DONTNEED call takes mmap_lock for its whole range; over the full
# 47.7 GiB table that is ~3.5 s during which every fault in the process --
# including the ones the gather kernel takes -- stalls. Trim in slices.
PLE_FILE_RSS_TRIM_CHUNK_BYTES = 1 << 30
# Below this many rows a gather is decode-sized (16 rows per token): the page
# faults are cheap and the host-side hint would cost more than it saves.
PLE_FILE_PREFETCH_MIN_ROWS = 2048


class PleFilePrefetcher:
    """Hint the page cache about the rows a prefill-sized gather is about to read.

    With the table on storage, a cold prefill chunk faults tens of thousands of
    4 KiB pages one at a time from inside the gather kernel. Advising them
    first (``posix_fadvise(WILLNEED)`` per distinct page, on one background
    thread) lets the block layer serve them concurrently. Measured on a GB10 /
    NVMe: cold prefill 650-750 tok/s -> 1,000-2,100 tok/s (warm: ~2,200-2,600).
    Decode-sized gathers are skipped; nothing runs during CUDA-graph capture.
    """

    def __init__(
        self,
        path: str,
        row_bytes: int,
        min_rows: int = PLE_FILE_PREFETCH_MIN_ROWS,
    ) -> None:
        self._fd = os.open(path, os.O_RDONLY)
        self._row_bytes = int(row_bytes)
        self._min_rows = int(min_rows)
        self._pool = ThreadPoolExecutor(max_workers=1)

    @staticmethod
    def pages_for_rows(row_ids: torch.Tensor, row_bytes: int) -> list[int]:
        start = row_ids.to(torch.int64) * row_bytes
        end = start + (row_bytes - 1)
        return (
            torch.cat([start >> _PAGE_SHIFT, end >> _PAGE_SHIFT])
            .unique(sorted=True)
            .tolist()
        )

    def _advise(self, pages: list[int]) -> None:
        for p in pages:
            try:
                os.posix_fadvise(
                    self._fd, p << _PAGE_SHIFT, 1 << _PAGE_SHIFT, os.POSIX_FADV_WILLNEED
                )
            except OSError:
                return

    def enqueue(
        self,
        flat_ids: torch.Tensor,
        *,
        vocab_start: int = 0,
        vocab_end: Optional[int] = None,
    ) -> bool:
        """Queue the hint for ``flat_ids``. Returns whether anything was queued."""
        if flat_ids.numel() < self._min_rows:
            return False
        if flat_ids.is_cuda and torch.cuda.is_current_stream_capturing():
            return False
        # The .cpu() syncs the stream; acceptable for prefill chunks (~1 s) and
        # it is what lets the page set be computed without touching the kernel.
        row_ids = flat_ids.detach().cpu()
        if vocab_end is not None:
            # The file contains only this rank's vocabulary shard.
            row_ids = row_ids[(row_ids >= vocab_start) & (row_ids < vocab_end)]
        row_ids = row_ids - vocab_start
        if row_ids.numel() == 0:
            return False
        pages = self.pages_for_rows(row_ids, self._row_bytes)
        self._pool.submit(self._advise, pages)
        return True

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        try:
            os.close(self._fd)
        except OSError:
            pass


class PleFileRssTrimmer:
    """Keep the mapped table's resident set under a budget.

    Every random row fault maps in a whole page-cache folio, so with large
    folios (Linux 6.x) the mapping's Rss climbs towards the table's full size
    while a generated token only reads a few KB of it: measured ~45 KB of Rss
    growth per token on a GB10. On a unified-memory part that is not a slow
    leak, it is a countdown -- the free-memory readings that size the KV pool
    come from the same pool the folios are accumulating in.

    ``MADV_RANDOM`` does not prevent it (it limits readahead I/O, not the
    mapping-in of folios already in cache) and ``posix_fadvise(DONTNEED)`` does
    not release them either. ``MADV_DONTNEED`` over the mapping does: the page
    table entries go, the pages stay in the page cache, and hot rows come back
    at minor-fault cost.

    Dropping entries under a running gather is the state this backend already
    handles: the file starts out entirely unfaulted and every cold row is
    faulted in from inside the kernel through the same host page tables. What
    must not happen is one ``madvise`` call over the whole table, so the trim
    is chunked (see ``PLE_FILE_RSS_TRIM_CHUNK_BYTES``) and runs on its own
    daemon thread -- decode replays a CUDA graph and executes no Python, so a
    hook in the gather would never fire in the phase that grows the table.
    """

    def __init__(
        self,
        addr: int,
        nbytes: int,
        budget_bytes: int,
        interval_s: float,
        chunk_bytes: int = PLE_FILE_RSS_TRIM_CHUNK_BYTES,
    ) -> None:
        self._addr = int(addr)
        self._nbytes = int(nbytes)
        self._budget = int(budget_bytes)
        self._interval = float(interval_s)
        self._chunk = int(chunk_bytes)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, name="ple-file-rss-trim", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def mapping_rss_bytes(self) -> Optional[int]:
        """Resident bytes of the VMAs backing the table, or None off Linux."""
        return _mapping_rss_bytes(self._addr, self._nbytes)

    def trim_once(self) -> int:
        """Drop the mapping's resident pages if over budget. Returns bytes freed."""
        before = self.mapping_rss_bytes()
        if before is None or before <= self._budget:
            return 0
        for offset in range(0, self._nbytes, self._chunk):
            if self._stop.is_set():
                break
            length = min(self._chunk, self._nbytes - offset)
            if not _madvise(self._addr + offset, length, _MADV_DONTNEED):
                return 0
            # Let the faults that queued behind mmap_lock through.
            self._stop.wait(0.005)
        after = self.mapping_rss_bytes()
        freed = before - after if after is not None else 0
        logger.info(
            "PLE table: trimmed resident set %.1f -> %.1f GiB (budget %.1f GiB)",
            before / 2**30,
            (after if after is not None else 0) / 2**30,
            self._budget / 2**30,
        )
        return max(freed, 0)

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self.trim_once()
            except Exception as exc:  # advisory only; never fail a request
                logger.warning("PLE table: resident-set trim skipped (%s)", exc)

    def close(self) -> None:
        self._stop.set()


def allocate_ple_host_table(
    shape: Sequence[int],
    dtype: torch.dtype,
    backend: str = "pinned",
    table_dir: Optional[str] = None,
    tag: Optional[str] = None,
    xpu_exact_size: bool = False,
) -> torch.Tensor:
    """Return a host tensor of ``shape``/``dtype`` for the PLE table.

    ``xpu_exact_size`` selects the exact-size ``sycl::malloc_host`` table on
    XPU builds; without it XPU keeps torch's (rounding) pinned allocator.

    For the file backend, ``table_dir`` should be private to one checkpoint
    (the server defaults it to ``$SGLANG_CACHE_DIR/ple/<model path>``): the
    file name only encodes shape, dtype and ``tag``, and every boot rewrites
    the whole table through the weight loader.
    """
    if backend not in PLE_OFFLOAD_BACKENDS:
        raise ValueError(
            f"unknown PLE offload backend {backend!r}; choose from {PLE_OFFLOAD_BACKENDS}"
        )
    if backend == "pinned":
        if torch.version.cuda is not None:
            if os.sysconf("SC_PAGESIZE") == _HUGEPAGE_BASE_PAGE:
                table = _pinned_hugepage_table(shape, dtype)
                if table is not None:
                    return table
            return _alloc_cuda_host_table(tuple(shape), dtype)
        if torch.version.xpu is not None and xpu_exact_size:
            return _alloc_xpu_host_table(tuple(shape), dtype)
        return torch.empty(tuple(shape), dtype=dtype, device="cpu", pin_memory=True)

    numel = 1
    for d in shape:
        numel *= int(d)
    nbytes = numel * torch.empty(0, dtype=dtype).element_size()
    table_dir = os.path.expanduser(table_dir or envs.SGLANG_QWEN4_PLE_FILE_DIR.get())
    os.makedirs(table_dir, exist_ok=True)
    path = os.path.join(table_dir, ple_table_file_name(shape, dtype, tag))
    if not os.path.exists(path) or os.path.getsize(path) != nbytes:
        # Sparse: only pages that get written take disk space.
        with open(path, "wb") as f:
            f.truncate(nbytes)
    logger.info(
        "PLE table: file-backed mmap %s (%.1f GiB, %s)", path, nbytes / 2**30, dtype
    )
    storage = torch.from_file(path, shared=True, size=nbytes, dtype=torch.uint8)
    _madvise_random(storage, nbytes)
    table = storage.view(dtype).view(*[int(d) for d in shape])
    table._sglang_ple_file_path = path  # consumed by PleFilePrefetcher
    return table


def make_ple_file_prefetcher(table: torch.Tensor) -> Optional[PleFilePrefetcher]:
    """A prefetcher for a table returned by ``allocate_ple_host_table(..., "file")``."""
    path = getattr(table, "_sglang_ple_file_path", None)
    if path is None or not envs.SGLANG_QWEN4_PLE_FILE_PREFETCH.get():
        return None
    row_bytes = (
        int(table.shape[-1]) * table.element_size()
        if table.dim() >= 2
        else table.element_size()
    )
    prefetcher = PleFilePrefetcher(path=path, row_bytes=row_bytes)
    logger.info(
        "PLE table: WILLNEED prefetch on for gathers of >= %d rows (row = %d B)",
        PLE_FILE_PREFETCH_MIN_ROWS,
        row_bytes,
    )
    return prefetcher


def make_ple_file_rss_trimmer(table: torch.Tensor) -> Optional[PleFileRssTrimmer]:
    """A started trimmer for a table from ``allocate_ple_host_table(..., "file")``.

    ``SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB=0`` turns it off; it is also absent
    where the resident set cannot be read (no ``/proc/self/smaps``).
    """
    path = getattr(table, "_sglang_ple_file_path", None)
    if path is None:
        return None
    budget_gb = float(envs.SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB.get())
    if budget_gb <= 0:
        return None
    nbytes = table.numel() * table.element_size()
    if _mapping_rss_bytes(table.data_ptr(), nbytes) is None:
        logger.warning(
            "PLE table: resident-set trim off, /proc/self/smaps is not readable; "
            "the mapping will creep towards %.1f GiB resident",
            nbytes / 2**30,
        )
        return None
    trimmer = PleFileRssTrimmer(
        addr=table.data_ptr(),
        nbytes=nbytes,
        budget_bytes=int(budget_gb * 2**30),
        interval_s=float(envs.SGLANG_QWEN4_PLE_FILE_RSS_INTERVAL_S.get()),
    )
    trimmer.start()
    logger.info(
        "PLE table: resident set capped at %.1f GiB, checked every %.0f s",
        budget_gb,
        float(envs.SGLANG_QWEN4_PLE_FILE_RSS_INTERVAL_S.get()),
    )
    return trimmer


def check_file_backend_supported(device_index: int = 0) -> None:
    """Fail fast at load time instead of silently reading garbage in the kernel."""
    if envs.SGLANG_QWEN4_PLE_FILE_SKIP_DEVICE_CHECK.get():
        logger.warning(
            "PLE table: file backend device check skipped by "
            "SGLANG_QWEN4_PLE_FILE_SKIP_DEVICE_CHECK"
        )
        return
    supported = device_reads_pageable_memory(device_index)
    if supported is None:
        raise RuntimeError(
            "--ple-offload-backend file: could not query "
            "cudaDevAttrPageableMemoryAccess. Set "
            "SGLANG_QWEN4_PLE_FILE_SKIP_DEVICE_CHECK=1 only if you know the "
            "device reads pageable host memory."
        )
    if not supported:
        raise ValueError(
            "--ple-offload-backend file needs a device that reads pageable "
            "host memory (GB10, or a discrete GPU with HMM on the open kernel "
            "modules). This device reports it does not; use "
            "--ple-offload-backend pinned."
        )


def default_ple_table_dir(model_path: str) -> str:
    """``$SGLANG_QWEN4_PLE_FILE_DIR/<model path>``, one directory per checkpoint."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(model_path).rstrip("/")).strip("_")
    return os.path.join(envs.SGLANG_QWEN4_PLE_FILE_DIR.get(), safe or "model")


def ple_table_file_name(
    shape: Sequence[int], dtype: torch.dtype, tag: Optional[str] = None
) -> str:
    """Deterministic file name so the sparse table is reused across restarts.

    ``tag`` distinguishes tables of the same shape that must not share a file,
    e.g. the vocabulary shards of different tensor-parallel ranks.
    """
    numel = 1
    for d in shape:
        numel *= int(d)
    elem = torch.empty(0, dtype=dtype).element_size()
    dims = "x".join(str(int(d)) for d in shape)
    suffix = f"_{tag}" if tag else ""
    return f"ple_table_{dims}_{str(dtype).replace('torch.', '')}_{numel * elem}B{suffix}.bin"


def device_reads_pageable_memory(device_index: int = 0) -> Optional[bool]:
    """Whether pageable host memory is directly addressable by the GPU.

    Returns None when the CUDA runtime library cannot be queried.
    """
    value = _device_attribute(_CUDA_DEV_ATTR_PAGEABLE_MEMORY_ACCESS, device_index)
    return None if value is None else bool(value)


def device_faults_pageable_pages(device_index: int = 0) -> bool:
    """Whether the GPU reaches pageable host memory through page faults the driver
    serves (HMM on a discrete GPU), rather than through the host's page tables (ATS, as
    on GB10). False when either attribute cannot be queried."""
    reads = _device_attribute(_CUDA_DEV_ATTR_PAGEABLE_MEMORY_ACCESS, device_index)
    host_tables = _device_attribute(
        _CUDA_DEV_ATTR_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES, device_index
    )
    return reads == 1 and host_tables == 0


def _device_attribute(attribute: int, device_index: int) -> Optional[int]:
    """``cudaDeviceGetAttribute`` through the CUDA runtime library; None when it
    cannot be queried."""
    candidates = [ctypes.util.find_library("cudart")]
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.isdir(torch_lib):
        candidates += sorted(
            os.path.join(torch_lib, f)
            for f in os.listdir(torch_lib)
            if f.startswith("libcudart.so")
        )
    try:
        import nvidia.cuda_runtime  # type: ignore

        nv_lib = os.path.join(os.path.dirname(nvidia.cuda_runtime.__file__), "lib")
        if os.path.isdir(nv_lib):
            candidates += sorted(
                os.path.join(nv_lib, f)
                for f in os.listdir(nv_lib)
                if f.startswith("libcudart.so")
            )
    except Exception:
        pass
    for name in [c for c in candidates if c]:
        try:
            cudart = ctypes.CDLL(name)
            value = ctypes.c_int()
            rc = cudart.cudaDeviceGetAttribute(
                ctypes.byref(value),
                ctypes.c_int(attribute),
                ctypes.c_int(device_index),
            )
            if rc == 0:
                return value.value
        except OSError:
            continue
    return None


def advise_rows_willneed(fd: int, rows: torch.Tensor, row_bytes: int) -> int:
    """Queue the page-cache reads of ``rows`` of the file-backed table open as ``fd``
    and return once they are queued: ``posix_fadvise(WILLNEED)``, one call per run
    of adjacent pages.

    The host gather copies its rows on one thread (the server runs torch with one
    thread) from a ``MADV_RANDOM`` mapping, so without this each cold row is its own
    4 KiB read from storage, one after another. Advised first, the reads are in flight
    together and the copy finds the rows in the page cache. Advisory: returns the number
    of pages advised, and stops at the first call that fails.
    """
    global _WILLNEED_FAILED
    if rows.numel() == 0:
        return 0
    first = rows.to(torch.int64) * row_bytes
    pages = torch.cat(
        [first >> _PAGE_SHIFT, (first + row_bytes - 1) >> _PAGE_SHIFT]
    ).unique(sorted=True)
    run_starts = torch.ones_like(pages, dtype=torch.bool)
    run_starts[1:] = pages[1:] != pages[:-1] + 1
    starts = torch.nonzero(run_starts).flatten()
    lengths = torch.diff(starts, append=starts.new_tensor([pages.numel()]))
    advised = 0
    for page, count in zip(pages[starts].tolist(), lengths.tolist()):
        try:
            os.posix_fadvise(
                fd, page << _PAGE_SHIFT, count << _PAGE_SHIFT, os.POSIX_FADV_WILLNEED
            )
        except OSError as exc:
            if not _WILLNEED_FAILED:
                _WILLNEED_FAILED = True
                logger.warning(
                    "PLE table: posix_fadvise(WILLNEED) failed (%s); host gathers "
                    "read cold rows one at a time",
                    exc,
                )
            break
        advised += count
    return advised


def _madvise_random(storage: torch.Tensor, nbytes: int) -> None:
    """The table is pure random access (16 rows of 160 B per token). Without
    this the kernel's readahead pulls its whole window: measured 1.4 MB of disk
    per token, ~560x the bytes actually used.

    It bounds readahead I/O only. Folios that are already in the page cache are
    still mapped in whole on a fault, which is what ``PleFileRssTrimmer``
    exists for."""
    if not _madvise(storage.data_ptr(), nbytes, _MADV_RANDOM):
        logger.warning("PLE table: madvise(MADV_RANDOM) not applied")


def _alloc_cuda_host_table(shape: tuple, dtype: torch.dtype) -> torch.Tensor:
    # torch's pinned allocator rounds each block up to a power of two, pinning up
    # to ~2x the requested size; cudaHostAlloc pins exactly nbytes and is freed
    # with the table. Same call and flags as torch's (cudaHostAllocDefault).
    from sglang.srt.distributed.device_communicators.cuda_wrapper import (
        CudaRTLibrary,
    )
    from sglang.srt.mem_cache.pool_host.common import alloc_owned_host_tensor

    cudart = CudaRTLibrary()
    return alloc_owned_host_tensor(
        dims=shape,
        dtype=dtype,
        alloc=lambda nbytes: cudart.cudaHostAlloc(nbytes).value,
        free=lambda ptr: cudart.cudaFreeHost(ctypes.c_void_p(ptr)),
    )


def _pinned_hugepage_table(
    shape: Sequence[int], dtype: torch.dtype
) -> Optional[torch.Tensor]:
    """A page-locked, huge-page-backed host tensor of ``shape``/``dtype``; None (with a warning)
    when the mapping, the advice or the registration fails, so the caller takes cudaHostAlloc."""
    import mmap

    numel = 1
    for d in shape:
        numel *= int(d)
    nbytes = numel * torch.empty(0, dtype=dtype).element_size()
    try:
        mapping = mmap.mmap(
            -1, nbytes + _HUGEPAGE_ALIGN, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
        )
        raw = (ctypes.c_char * (nbytes + _HUGEPAGE_ALIGN)).from_buffer(mapping)
        base = ctypes.addressof(raw)
        offset = -base % _HUGEPAGE_ALIGN
        if not _madvise(base + offset, nbytes, _MADV_HUGEPAGE):
            raise OSError("madvise(MADV_HUGEPAGE) failed")
        storage = torch.frombuffer(raw, dtype=torch.uint8, count=nbytes, offset=offset)
        cudart = torch.cuda.cudart()
        rc = int(cudart.cudaHostRegister(base + offset, nbytes, 0))
        if rc != 0:
            _clear_cuda_last_error()
            raise OSError(f"cudaHostRegister returned {rc}")
    except Exception as exc:  # noqa: BLE001 - fall back to cudaHostAlloc
        logger.warning(
            "PLE table: huge-page mapping failed, using cudaHostAlloc (%s)",
            exc,
        )
        return None
    table = storage.view(dtype).view(*[int(d) for d in shape])
    table._sglang_ple_mapping = (mapping, raw)
    # Unregistered with the table's last view, before the mapping is unmapped; at
    # interpreter exit the driver reclaims it.
    weakref.finalize(raw, cudart.cudaHostUnregister, base + offset).atexit = False
    covered = _huge_page_bytes(base + offset, nbytes)
    # only whole huge pages fit: the tail past the last one stays on base pages
    coverable = nbytes // _HUGEPAGE_ALIGN * _HUGEPAGE_ALIGN
    if covered is not None and covered < _MIN_HUGEPAGE_COVERAGE * coverable:
        logger.warning(
            "PLE table: only %.0f%% of the %.1f GiB table is on transparent huge pages, "
            "so its gather is slower; check /sys/kernel/mm/transparent_hugepage/enabled "
            "and defrag, and the host's free memory",
            100 * covered / nbytes,
            nbytes / 2**30,
        )
    else:
        logger.info(
            "PLE table: on transparent huge pages, page-locked (%.1f GiB, %s, %s%%)",
            nbytes / 2**30,
            dtype,
            "?" if covered is None else f"{100 * covered / nbytes:.0f}",
        )
    return table


def _clear_cuda_last_error() -> None:
    """A failed cudaHostRegister leaves the runtime's last error set, and torch's next launch
    check would raise it; clear it in every libcudart this process loaded. Failure path only:
    torch's runtime need not be the first libcudart in the process, the one CudaRTLibrary opens."""
    try:
        with open("/proc/self/maps") as f:
            paths = sorted({ln.split()[-1] for ln in f if "libcudart.so" in ln})
    except OSError:
        paths = []
    for path in paths:
        try:
            ctypes.CDLL(path).cudaGetLastError()
        except (OSError, AttributeError):
            continue


def _huge_page_bytes(start: int, length: int) -> Optional[int]:
    """AnonHugePages of the mappings overlapping ``[start, start + length)``; None if
    /proc/self/smaps cannot be read."""
    end, total, inside = start + length, 0, False
    try:
        with open("/proc/self/smaps") as f:
            for line in f:
                head = line.split(maxsplit=1)[0]
                if not head.endswith(":"):  # a mapping's header: "lo-hi perms ..."
                    lo, hi = (int(x, 16) for x in head.split("-"))
                    inside = lo < end and hi > start
                elif inside and head == "AnonHugePages:":
                    total += int(line.split()[1]) << 10
    except (OSError, ValueError):
        return None
    return total


def _alloc_xpu_host_table(shape: tuple, dtype: torch.dtype) -> torch.Tensor:
    # torch-xpu's pinned allocator also rounds up to a power of two (a 20 GiB table
    # pins 32 GiB per rank); sycl::malloc_host pins exactly nbytes of USM host
    # memory, which device kernels dereference, and is freed with the table.
    from sglang.srt.mem_cache.pool_host.common import alloc_owned_host_tensor

    runtime = _sycl_runtime()

    def alloc(nbytes: int) -> int:
        ptr = runtime.malloc_host(
            ctypes.c_size_t(nbytes),
            _current_sycl_queue(),
            ctypes.addressof(_SYCL_NO_CODE_LOCATION),
        )
        if not ptr:
            raise RuntimeError(
                f"sycl::malloc_host failed for the PLE table: {nbytes / 2**30:.2f} GiB"
            )
        return ptr

    def free(ptr: int) -> None:
        runtime.free(
            ctypes.c_void_p(ptr),
            _current_sycl_queue(),
            ctypes.addressof(_SYCL_NO_CODE_LOCATION),
        )

    return alloc_owned_host_tensor(dims=shape, dtype=dtype, alloc=alloc, free=free)


# sycl::detail::code_location (two strings and two integers, 32 bytes), all zero:
# it only feeds tracing.
_SYCL_NO_CODE_LOCATION = (ctypes.c_uint64 * 4)()
# Itanium names of sycl::_V1::malloc_host / free (size_t|void*, const queue&,
# const detail::code_location&).
_SYCL_MALLOC_HOST_SYMBOL = (
    "_ZN4sycl3_V111malloc_hostEmRKNS0_5queueERKNS0_6detail13code_locationE"
)
_SYCL_FREE_SYMBOL = "_ZN4sycl3_V14freeEPvRKNS0_5queueERKNS0_6detail13code_locationE"


class _SyclRuntime:
    def __init__(self, library: ctypes.CDLL) -> None:
        self.malloc_host = library[_SYCL_MALLOC_HOST_SYMBOL]
        self.malloc_host.argtypes = [ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
        self.malloc_host.restype = ctypes.c_void_p
        self.free = library[_SYCL_FREE_SYMBOL]
        self.free.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self.free.restype = None


_SYCL_RUNTIME: Optional[_SyclRuntime] = None


def _libsycl_candidates() -> list:
    """Paths or sonames of libsycl, the one this process has mapped first.

    torch-xpu finds libsycl through the oneAPI library path, not torch/lib, so the
    mapped file is the one whose context holds the table."""
    candidates = []
    try:
        torch.xpu.current_stream()  # initialises the XPU runtime, which maps libsycl
        with open("/proc/self/maps", "r") as f:
            for line in f:
                fields = line.split(None, 5)
                if len(fields) == 6:
                    path = fields[5].strip()
                    if (
                        os.path.basename(path).startswith("libsycl.so")
                        and path not in candidates
                    ):
                        candidates.append(path)
    except (OSError, RuntimeError, AttributeError):
        pass
    candidates += ["libsycl.so.8", "libsycl.so"]
    lib_dirs = [os.path.join(sys.prefix, "lib")]
    for root in (os.environ.get("ONEAPI_ROOT"), "/opt/intel/oneapi"):
        if root:
            lib_dirs.append(os.path.join(root, "compiler", "latest", "lib"))
    for lib_dir in lib_dirs:
        candidates += sorted(glob.glob(os.path.join(lib_dir, "libsycl.so*")))
    return candidates


def _sycl_runtime() -> _SyclRuntime:
    """The libsycl torch-xpu loaded, so the allocation lands in torch's context."""
    global _SYCL_RUNTIME
    if _SYCL_RUNTIME is None:
        errors = []
        for candidate in _libsycl_candidates():
            try:
                _SYCL_RUNTIME = _SyclRuntime(ctypes.CDLL(candidate))
                break
            except (OSError, AttributeError) as exc:
                errors.append(f"{candidate}: {exc}")
        else:
            raise RuntimeError(
                "cannot allocate the PLE table as exact-size XPU host memory: "
                f"no libsycl exports sycl::malloc_host ({errors})"
            )
    return _SYCL_RUNTIME


def _current_sycl_queue() -> ctypes.c_void_p:
    # torch's Stream.sycl_queue is the address of the stream's sycl::queue.
    return ctypes.c_void_p(torch.xpu.current_stream().sycl_queue)


def _libc() -> Optional[ctypes.CDLL]:
    global _LIBC
    if _LIBC is None:
        try:
            _LIBC = ctypes.CDLL(
                ctypes.util.find_library("c") or "libc.so.6", use_errno=True
            )
        except OSError:
            return None
    return _LIBC


def _madvise(addr: int, length: int, advice: int) -> bool:
    """``madvise(2)`` on our own mapping. Advisory: never affects correctness."""
    libc = _libc()
    if libc is None:
        return False
    try:
        rc = libc.madvise(
            ctypes.c_void_p(addr), ctypes.c_size_t(length), ctypes.c_int(advice)
        )
    except Exception:
        return False
    if rc != 0:
        logger.warning(
            "PLE table: madvise(advice=%d) failed (errno %d)",
            advice,
            ctypes.get_errno(),
        )
        return False
    return True


def _mapping_rss_bytes(
    addr: int, nbytes: int, smaps_path: str = "/proc/self/smaps"
) -> Optional[int]:
    """Resident bytes of the VMAs overlapping ``[addr, addr + nbytes)``.

    Summed per mapping rather than taken from ``statm``/``smaps_rollup``: only
    the table's own residency should drive the trim, and on a unified-memory
    box the process RSS is dominated by everything else.
    """
    lo, hi = int(addr), int(addr) + int(nbytes)
    total = 0
    overlapping = False
    try:
        with open(smaps_path, "r") as f:
            for line in f:
                header = _SMAPS_HEADER.match(line)
                if header is not None:
                    start = int(header.group(1), 16)
                    end = int(header.group(2), 16)
                    overlapping = start < hi and end > lo
                elif overlapping:
                    rss = _SMAPS_RSS.match(line)
                    if rss is not None:
                        total += int(rss.group(1)) * 1024
    except OSError:
        return None
    return total
