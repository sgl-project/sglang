"""Host-side storage for the offloaded Qwen4-Exp PLE n-gram table.

``--ple-offload-embedding`` keeps the PLE table (47.7 GiB in fp8 for
Qwen3.8-Flash-Next) out of device memory and lets the Triton gather kernel read
rows straight from a host pointer. Two backends provide that pointer:

``pinned`` (default)
    ``torch.empty(..., pin_memory=True)``. On a discrete GPU this frees VRAM.

``file``
    A file-backed, shared ``mmap`` of a sparse file under
    ``--ple-offload-dir``. Meant for unified-memory parts (GB10 / DGX Spark and
    similar), where pinned host memory comes out of the *same* pool as the
    model weights and ``pinned`` therefore frees nothing: Qwen3.8-Flash-Next is
    126.0 GiB of weights on a 121.63 GiB box and does not boot with ``pinned``.
    The kernel dereferences the pageable pointer directly, which only works on
    devices that report ``cudaDevAttrPageableMemoryAccessUsesHostPageTables``;
    rows are paged in from storage on demand, the file is sparse, deterministic
    in name and reused across restarts, and gathers of prefill size hint the
    page cache (``posix_fadvise(WILLNEED)``) so page faults are served
    concurrently instead of one at a time. A background trimmer keeps the
    mapping's resident set under a budget, because faulting rows in maps whole
    page-cache folios and the table would otherwise creep towards full
    residency (see ``PleFileRssTrimmer``).

``shared``
    One page-locked table per node for several single-GPU servers that open it
    by the same name, so the node holds the table once and only the server that
    created it is charged for it. The memory is a file on a private huge-page
    tmpfs, handed between servers as a file descriptor (see ``PleSharedTable``).

This module has no Triton or CUDA-kernel imports so that its allocator and
prefetcher can be unit-tested on CPU.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import fcntl
import hashlib
import json
import logging
import mmap
import os
import re
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional, Sequence

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_LIBC: Optional[ctypes.CDLL] = None
_SMAPS_HEADER = re.compile(r"^([0-9a-f]+)-([0-9a-f]+) ")
_SMAPS_RSS = re.compile(r"^Rss:\s+(\d+) kB")

PLE_OFFLOAD_BACKENDS = ("pinned", "file", "shared")
PLE_SHARED_DIR = "/dev/shm"
PLE_SHARED_ROLES = ("auto", "creator", "attacher")
# How long an attacher waits for the creator to allocate and then fill the node's table.
PLE_SHARED_WAIT_S = 1800.0
PLE_SHARED_CHECKSUM_CHUNK_BYTES = 1 << 30
# An attacher checks a sample of chunks instead of the whole table: a full read from the
# far socket is slow and leaves the mapping's page-table entries to be faulted back by the GPU.
PLE_SHARED_SAMPLE_CHUNKS = 64
PLE_SHARED_SAMPLE_CHUNK_BYTES = 16 << 20
# Page-table entries of the table went away while the node's servers loaded at once
# (mlock does not keep them); a thread puts back whatever is missing.
PLE_SHARED_REMAP_S = 10.0
_MADV_POPULATE_WRITE = 23
_MPOL_BIND = 2
_THP_SYSFS = "/sys/kernel/mm/transparent_hugepage"
# Runs as `python -S -c`: unshare(CLONE_NEWUSER) needs a single-threaded process. In its own
# user and mount namespace it may mount a tmpfs with huge pages, which shmem_enabled=never
# denies to /dev/shm and memfd; the file outlives the mount through its fd.
_HUGE_TMPFS_HELPER = r"""
import ctypes, os, socket, sys
sock, size = socket.socket(fileno=int(sys.argv[1])), int(sys.argv[2])
uid, gid = os.getuid(), os.getgid()
os.unshare(os.CLONE_NEWUSER | os.CLONE_NEWNS)
for name, text in (("setgroups", "deny"), ("uid_map", f"0 {uid} 1"), ("gid_map", f"0 {gid} 1")):
    with open(f"/proc/self/{name}", "w") as f:
        f.write(text)
libc = ctypes.CDLL(None, use_errno=True)
opts = f"huge=always,size={size + (1 << 30)},mode=0700"
if libc.mount(b"tmpfs", b"/tmp", b"tmpfs", 0, opts.encode()):
    raise OSError(ctypes.get_errno(), "mount -t tmpfs -o huge=always")
fd = os.open("/tmp/ple-table", os.O_RDWR | os.O_CREAT, 0o600)
os.ftruncate(fd, size)
socket.send_fds(sock, [b"ple"], [fd])
"""

# cudaDeviceAttr enum values (cuda_runtime_api.h).
_CUDA_DEV_ATTR_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES = 100
_MADV_RANDOM = 1
_MADV_HUGEPAGE = 14
# SGLANG_PLE_PINNED_HUGEPAGE (default off): back the pinned table with transparent huge pages
# (an anonymous mapping, MADV_HUGEPAGE, then cudaHostRegister) instead of cudaHostAlloc. The
# gather reads 160 B rows at random over the whole table, and on 64 KiB base pages it is bound
# by address translation: measured on VR200, 5.29 -> 1.14 ms for a 16K-token pass, same bytes.
_PINNED_HUGEPAGE = os.environ.get("SGLANG_PLE_PINNED_HUGEPAGE", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
# A PMD huge page with 64 KiB base pages; mapping starts are aligned to it.
_HUGEPAGE_ALIGN = 512 << 20
_MADV_DONTNEED = 4
_PAGE_SHIFT = 12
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


class PleSharedTable:
    """One PLE table per node for several single-GPU servers, charged to the one that creates it.

    The first opener takes the exclusive flock on ``<path>.lock`` and keeps it: it is the
    creator. It takes the memory from a private huge-page tmpfs (or, with a warning, a memfd on
    base pages), binds it to its NUMA node, faults and registers all of it, and hands the file
    descriptor to every other server over an abstract unix socket. The weight loader fills it and
    ``finish_load`` publishes ``<path>.json`` (identity, checksum, sample digest). Every other
    opener attaches: it maps the descriptor, the loader skips the copy, and ``finish_load``
    checks the publication and a sample of the bytes.

    No file holds the table: its memory goes with the last server that maps it. A server that
    starts after the creator exited becomes the creator of a new table.

    ``role`` (``--ple-offload-shared-role``) fixes the role instead: an attacher never takes
    the lock and waits for a creator to appear; a creator refuses to start next to a live one.

    ``shape=None`` (attachers only) takes the size from the creator's descriptor: a flat uint8
    table whose layout the creator publishes in ``extra`` (the compressed PLE table).
    """

    def __init__(
        self,
        path: str,
        shape: Optional[Sequence[int]],
        dtype: torch.dtype,
        tag: Optional[str] = None,
        register: Optional[Callable[[int, int], None]] = None,
        wait_s: Optional[float] = None,
        role: Optional[str] = None,
    ) -> None:
        self.path = path
        self._set_shape(shape, dtype, tag)
        # Creator: published with the table; attacher: the creator's publication (finish_load).
        self.extra: dict = {}
        self.meta: Optional[dict] = None
        self._register = register or _cuda_host_register
        self._wait_s = float(PLE_SHARED_WAIT_S if wait_s is None else wait_s)
        # Abstract socket names live in the network namespace, which a job's Slurm steps share.
        self._address = "\0sglang-ple-" + hashlib.sha256(path.encode()).hexdigest()[:32]
        self.role = "auto" if role is None else role
        if self.role not in PLE_SHARED_ROLES:
            raise ValueError(
                f"PLE table: shared role {self.role!r}: expected auto, creator or attacher"
            )
        if shape is None and self.role != "attacher":
            raise ValueError("PLE table: only an attacher may take the size from the creator")
        self._lock_fd = os.open(path + ".lock", os.O_RDWR | os.O_CREAT, 0o600)
        self.creator = False
        if self.role != "attacher":
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.creator = True
            except BlockingIOError:
                if self.role == "creator":
                    raise RuntimeError(
                        f"PLE table: a live server already created {path}; "
                        "--ple-offload-shared-role creator allows one creator per node"
                    ) from None
        t0 = time.monotonic()
        if self.creator:
            if os.path.exists(path + ".json"):
                os.unlink(path + ".json")
            before = _shmem_folio_counts()
            self._fd, self.backing = _ple_shared_memory_fd(self.nbytes)
            self._map()
            self.resident_at_map = _resident_pages(self.bytes.data_ptr(), self.nbytes)
            # Before the first touch, so no attacher's access can place a page elsewhere.
            self.node = _bind_to_preferred_node(self.bytes.data_ptr(), self.nbytes)
            _mlock(self.bytes.data_ptr(), self.nbytes)
            self._register(self.bytes.data_ptr(), self.nbytes)
            after = _shmem_folio_counts()
            self.folios = {
                k: after[k] - before.get(k, 0)
                for k in after
                if after[k] != before.get(k, 0)
            }
            self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._listener.bind(self._address)
            self._listener.listen()
            threading.Thread(
                target=self._hand_out_fd, name="ple-shared-fd", daemon=True
            ).start()
        else:
            self._fd = self._receive_fd(time.monotonic() + self._wait_s)
            size = os.fstat(self._fd).st_size
            if shape is None:
                self._set_shape((size,), dtype, tag)
            if size != self.nbytes:
                raise ValueError(
                    f"PLE table: {path} holds {size} bytes, this server's table is "
                    f"{self.nbytes} ({self.ident})"
                )
            self._map()
            self.resident_at_map = _resident_pages(self.bytes.data_ptr(), self.nbytes)
            _mlock(self.bytes.data_ptr(), self.nbytes)
            self._register(self.bytes.data_ptr(), self.nbytes)
            self.node = self.backing = self.folios = None
        st = os.fstat(self._fd)
        self.inode = [st.st_dev, st.st_ino]
        self.table = self.bytes.view(dtype).view(*self.ident["shape"])
        if self.creator:
            logger.info(
                "PLE table: shared %s as creator (role %s; %s, NUMA node %s, shmem folios %s, "
                "%.1f GiB %s, ready in %.1f s)",
                path,
                self.role,
                self.backing,
                self.node,
                self.folios,
                self.nbytes / 2**30,
                dtype,
                time.monotonic() - t0,
            )
        else:
            logger.info(
                "PLE table: shared %s as attacher (role %s; inode %s, %.1f GiB %s, mapped in %.1f s)",
                path,
                self.role,
                self.inode,
                self.nbytes / 2**30,
                dtype,
                time.monotonic() - t0,
            )

    def _set_shape(self, shape, dtype: torch.dtype, tag: Optional[str]) -> None:
        if shape is None:
            self.nbytes = self._pages = None
            self.ident = {"dtype": str(dtype), "tag": tag}
            return
        numel = 1
        for d in shape:
            numel *= int(d)
        self.nbytes = numel * torch.empty(0, dtype=dtype).element_size()
        self._pages = -(-self.nbytes // mmap.PAGESIZE)
        self.ident = {
            "shape": [int(d) for d in shape],
            "dtype": str(dtype),
            "nbytes": self.nbytes,
            "tag": tag,
        }

    def _map(self) -> None:
        self._mm = mmap.mmap(
            self._fd,
            self.nbytes,
            flags=mmap.MAP_SHARED,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
        self.bytes = torch.frombuffer(self._mm, dtype=torch.uint8)

    def _hand_out_fd(self) -> None:
        while True:
            conn, _ = self._listener.accept()
            with conn:
                socket.send_fds(conn, [b"ple"], [self._fd])

    def _receive_fd(self, deadline: float) -> int:
        while True:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                try:
                    conn.connect(self._address)
                except ConnectionRefusedError:
                    if self.role != "attacher":
                        self._wait_for_creator(deadline, "allocated")
                        continue
                    # A free lock only means the creator has not started yet.
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            f"PLE table: no creator handed out {self.path} within "
                            f"{self._wait_s:.0f} s (--ple-offload-shared-role attacher)"
                        ) from None
                    time.sleep(0.2)
                    continue
                return socket.recv_fds(conn, 16, 1)[1][0]

    def _wait_for_creator(self, deadline: float, what: str) -> None:
        """One poll while the creator works; raises once it has exited or time is up."""
        try:
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"PLE table: {self.path} not {what} after {self._wait_s:.0f} s"
                )
            time.sleep(0.2)
            return
        raise RuntimeError(
            f"PLE table: the server that created {self.path} exited before the table "
            f"was {what}; restart the node's servers"
        )

    def finish_load(self) -> None:
        """Publish (creator) or check (attacher) the table, then keep all of it mapped."""
        self._publish_or_check()
        t0 = time.monotonic()
        missing = self.remap()
        logger.info(
            "PLE table: %d of %d pages of %s were unmapped at the end of load, "
            "mapped again in %.2f s; re-checked every %.0f s",
            missing,
            self._pages,
            self.path,
            time.monotonic() - t0,
            PLE_SHARED_REMAP_S,
        )
        threading.Thread(
            target=self._keep_mapped, name="ple-shared-remap", daemon=True
        ).start()

    def remap(self) -> int:
        """Map the pages whose page-table entries the kernel dropped; returns how many.

        The GPU reads the table through the CPU page tables, so an unmapped page costs a
        fault on every gather that lands on it.
        """
        with open("/proc/self/pagemap", "rb") as f:
            f.seek(self.bytes.data_ptr() // mmap.PAGESIZE * 8)
            entries = torch.frombuffer(
                bytearray(f.read(self._pages * 8)), dtype=torch.int64
            )
        # Bit 63 (present) makes the entry negative.
        missing = int((entries >= 0).sum())
        if missing and not _madvise(
            self.bytes.data_ptr(), self.nbytes, _MADV_POPULATE_WRITE
        ):
            raise OSError(
                ctypes.get_errno(), "madvise(MADV_POPULATE_WRITE) on the PLE table"
            )
        return missing

    def _keep_mapped(self) -> None:
        # An attacher keeps the table mapped through its own fd, so the creator's exit frees nothing;
        # warn once and re-check the bytes against the published checksum.
        creator_pid = (self.meta or {}).get("pid") if not self.creator else None
        watch = creator_pid is not None and os.path.exists(f"/proc/{creator_pid}")
        while True:
            time.sleep(PLE_SHARED_REMAP_S)
            if watch and not os.path.exists(f"/proc/{creator_pid}"):
                watch = False
                t0 = time.monotonic()
                ok = ple_table_checksum(self.bytes) == self.meta["checksum"]
                logger.warning(
                    "PLE table: creator pid %d of %s exited; this attacher still maps the table (its "
                    "memory stays charged to the creator's cgroup); full checksum %s in %.1f s. A "
                    "restarted creator would build a second table; restart the node's servers together.",
                    creator_pid, self.path, "OK" if ok else "MISMATCH", time.monotonic() - t0,
                )
                if not ok:
                    os._exit(70)  # a daemon thread cannot raise into the server; bad reads must not go on
            missing = self.remap()
            if missing:
                logger.warning(
                    "PLE table: %d of %d pages of %s had lost their page-table entries; "
                    "mapped them again",
                    missing,
                    self._pages,
                    self.path,
                )

    def _publish_or_check(self) -> None:
        t0 = time.monotonic()
        meta_path = self.path + ".json"
        if self.creator:
            checksum = ple_table_checksum(self.bytes)
            meta = dict(
                self.ident,
                checksum=checksum,
                sample=ple_table_sample_digest(self.bytes, checksum),
                inode=self.inode,
                pid=os.getpid(),
                node=self.node,
                backing=self.backing,
                folios=self.folios,
                **self.extra,
            )
            tmp = f"{meta_path}.{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                json.dump(meta, f)
            os.rename(tmp, meta_path)
            logger.info(
                "PLE table: published shared %s (checksum %s, %.1f s)",
                self.path,
                checksum[:16],
                time.monotonic() - t0,
            )
            return
        deadline = t0 + self._wait_s
        while not os.path.exists(meta_path):
            self._wait_for_creator(deadline, "filled")
        with open(meta_path) as f:
            meta = json.load(f)
        self.meta = meta
        if meta["inode"] != self.inode:
            raise RuntimeError(
                f"PLE table: {self.path} was re-created while this server attached; "
                "restart it"
            )
        mismatch = {
            k: (meta.get(k), v) for k, v in self.ident.items() if meta.get(k) != v
        }
        if mismatch:
            raise ValueError(
                f"PLE table: {self.path} holds another table (published, ours): {mismatch}"
            )
        waited = time.monotonic() - t0
        sample = ple_table_sample_digest(self.bytes, meta["checksum"])
        if sample != meta["sample"]:
            raise ValueError(
                f"PLE table: {self.path} does not match its published checksum "
                f"(sample {sample[:16]} != {meta['sample'][:16]})"
            )
        logger.info(
            "PLE table: attached to shared %s (created by pid %d: %s, NUMA node %s, "
            "shmem folios %s; checksum %s; waited %.1f s, sampled in %.1f s)",
            self.path,
            meta["pid"],
            meta["backing"],
            meta["node"],
            meta["folios"],
            meta["checksum"][:16],
            waited,
            time.monotonic() - t0 - waited,
        )


def ple_table_checksum(data: torch.Tensor) -> str:
    """sha256 over the wrapping int64 sums of 1 GiB slices of a uint8 tensor.

    Runs at memory bandwidth on the torch threads; it catches a partly filled, stale or
    overwritten table, not a forged one.
    """
    return _chunk_sums_digest(
        data,
        range(0, data.numel(), PLE_SHARED_CHECKSUM_CHUNK_BYTES),
        PLE_SHARED_CHECKSUM_CHUNK_BYTES,
    )


def ple_table_sample_digest(data: torch.Tensor, seed: str) -> str:
    """``ple_table_checksum`` over a sample of 16 MiB chunks at offsets drawn from ``seed``."""
    step = PLE_SHARED_SAMPLE_CHUNK_BYTES
    chunks = max(1, data.numel() // step)
    offsets = sorted(
        {
            int.from_bytes(
                hashlib.sha256(f"{seed}:{i}".encode()).digest()[:8], "little"
            )
            % chunks
            * step
            for i in range(PLE_SHARED_SAMPLE_CHUNKS)
        }
    )
    return _chunk_sums_digest(data, offsets, step)


def _chunk_sums_digest(data: torch.Tensor, offsets, step: int) -> str:
    h = hashlib.sha256()
    for off in offsets:
        part = data[off : off + step]
        words = part.numel() // 8
        total = int(part[: words * 8].view(torch.int64).sum())
        h.update(total.to_bytes(8, "little", signed=True))
        h.update(part[words * 8 :].numpy().tobytes())
    return h.hexdigest()


def _ple_shared_memory_fd(nbytes: int) -> tuple[int, str]:
    """A file of ``nbytes`` on a private huge-page tmpfs, else a memfd on base pages."""
    parent, child = socket.socketpair()
    with parent, child:
        proc = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                _HUGE_TMPFS_HELPER,
                str(child.fileno()),
                str(nbytes),
            ],
            pass_fds=(child.fileno(),),
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            return socket.recv_fds(parent, 16, 1)[1][0], "tmpfs huge=always"
    logger.warning(
        "PLE table: no huge-page tmpfs for the shared table (%s); falling back to a memfd "
        "on %d KiB pages, where PLE gathers are bound by address translation",
        (proc.stderr.strip().splitlines() or ["rc %d" % proc.returncode])[-1],
        mmap.PAGESIZE >> 10,
    )
    fd = os.memfd_create("sglang-ple", 0)
    os.ftruncate(fd, nbytes)
    return fd, "memfd"


def _gpu_numa_node() -> Optional[int]:
    """NUMA node of the current CUDA device (sysfs), None if unknown."""
    try:
        p = torch.cuda.get_device_properties(torch.cuda.current_device())
        bus = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
        with open(f"/sys/bus/pci/devices/{bus}/numa_node") as f:
            node = int(f.read())
    except (AttributeError, OSError, RuntimeError, ValueError):
        return None
    return node if node >= 0 else None


def _bind_to_preferred_node(ptr: int, nbytes: int) -> Optional[int]:
    """mbind(MPOL_BIND) the range to the NUMA node of this process's GPU, else its preferred node
    (libnuma answers 0 when no policy is set), else the node it runs on; None without libnuma."""
    from sglang.srt.utils.numa_utils import get_libnuma

    libnuma = get_libnuma()
    if libnuma is None or libnuma.numa_available() < 0:
        logger.warning("PLE table: no libnuma; the shared table is not bound to a node")
        return None
    node = _gpu_numa_node()
    if node is None:
        node = int(libnuma.numa_preferred())
    if node < 0:
        node = int(libnuma.numa_node_of_cpu(_libc().sched_getcpu()))
    mask = (ctypes.c_ulong * (node // 64 + 1))()
    mask[node // 64] = 1 << (node % 64)
    libnuma.mbind.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_uint,
    ]
    if libnuma.mbind(ptr, nbytes, _MPOL_BIND, mask, len(mask) * 64 + 1, 0):
        raise OSError(f"mbind of the PLE table to NUMA node {node} failed")
    return node


def _mlock(ptr: int, nbytes: int) -> None:
    """The GPU translates through this process's page tables, which must stay filled;
    unlocked, a far-socket pass over the table unmaps many of the creator's entries."""
    if _libc().mlock(ctypes.c_void_p(ptr), ctypes.c_size_t(nbytes)):
        raise OSError(
            ctypes.get_errno(), "mlock of the shared PLE table (RLIMIT_MEMLOCK?)"
        )


def _resident_pages(ptr: int, nbytes: int) -> tuple[int, int]:
    """(resident, total) base pages of a fresh mapping per mincore(2) (an attacher maps
    pages its creator filled)."""
    pages = -(-nbytes // mmap.PAGESIZE)
    vec = (ctypes.c_ubyte * pages)()
    if _libc().mincore(ctypes.c_void_p(ptr), ctypes.c_size_t(nbytes), vec):
        return -1, pages
    return sum(v & 1 for v in vec), pages


def _shmem_folio_counts() -> dict:
    """Node-wide shmem folios allocated so far, by size (the THP sysfs counters)."""
    out = {}
    if os.path.isdir(_THP_SYSFS):
        for sz in os.listdir(_THP_SYSFS):
            stat = os.path.join(_THP_SYSFS, sz, "stats", "shmem_alloc")
            if os.path.exists(stat):
                with open(stat) as f:
                    out[sz.removeprefix("hugepages-")] = int(f.read())
    return out


def _cuda_host_register(ptr: int, nbytes: int) -> None:
    rc = int(torch.cuda.cudart().cudaHostRegister(ptr, nbytes, 0))
    if rc != 0:
        raise RuntimeError(f"cudaHostRegister({nbytes} bytes) failed: {rc}")


def default_ple_shared_name(model_path: str) -> str:
    """Per Slurm job and checkpoint, so tables of other jobs or models never match."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(model_path).rstrip("/")).strip("_")
    run = os.environ.get("SLURM_JOB_ID", "nojob")
    return f"sglang-ple-{run}-{safe or 'model'}"


def allocate_ple_host_table(
    shape: Sequence[int],
    dtype: torch.dtype,
    backend: str = "pinned",
    table_dir: Optional[str] = None,
    tag: Optional[str] = None,
    shared_name: Optional[str] = None,
    shared_role: str = "auto",
) -> torch.Tensor:
    """Return a host tensor of ``shape``/``dtype`` for the PLE table.

    For the file backend, ``table_dir`` should be private to one checkpoint
    (the server defaults it to ``$SGLANG_CACHE_DIR/ple/<model path>``): the
    file name only encodes shape, dtype and ``tag``, and every boot rewrites
    the whole table through the weight loader.

    For the shared backend the servers that pass the same ``shared_name`` (the
    server defaults it per Slurm job and checkpoint) share one table, whose lock
    and publication files live in ``table_dir`` (default ``/dev/shm``); the tensor carries its
    ``PleSharedTable`` as ``_sglang_ple_shared``.
    """
    if backend not in PLE_OFFLOAD_BACKENDS:
        raise ValueError(
            f"unknown PLE offload backend {backend!r}; choose from {PLE_OFFLOAD_BACKENDS}"
        )
    if backend == "pinned":
        if _PINNED_HUGEPAGE:
            table = _pinned_hugepage_table(shape, dtype)
            if table is not None:
                return table
        return torch.empty(tuple(shape), dtype=dtype, device="cpu", pin_memory=True)
    if backend == "shared":
        name = ple_table_file_name(shape, dtype, tag)
        if shared_name:
            name = f"{shared_name}-{name}"
        shared = PleSharedTable(
            os.path.join(table_dir or PLE_SHARED_DIR, name), shape, dtype, tag, role=shared_role
        )
        shared.table._sglang_ple_shared = shared
        return shared.table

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
    supported = device_uses_host_page_tables(device_index)
    if supported is None:
        raise RuntimeError(
            "--ple-offload-backend file: could not query "
            "cudaDevAttrPageableMemoryAccessUsesHostPageTables. Set "
            "SGLANG_QWEN4_PLE_FILE_SKIP_DEVICE_CHECK=1 only if you know the "
            "device reads pageable host memory through the host page tables."
        )
    if not supported:
        raise ValueError(
            "--ple-offload-backend file needs a device whose pageable host "
            "memory accesses go through the host page tables (unified-memory "
            "parts such as GB10). This device reports it does not; use "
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


def device_uses_host_page_tables(device_index: int = 0) -> Optional[bool]:
    """Whether pageable host memory is directly addressable by the GPU.

    Returns None when the CUDA runtime library cannot be queried.
    """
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
                ctypes.c_int(
                    _CUDA_DEV_ATTR_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES
                ),
                ctypes.c_int(device_index),
            )
            if rc == 0:
                return bool(value.value)
        except OSError:
            continue
    return None


def _madvise_random(storage: torch.Tensor, nbytes: int) -> None:
    """The table is pure random access (16 rows of 160 B per token). Without
    this the kernel's readahead pulls its whole window: measured 1.4 MB of disk
    per token, ~560x the bytes actually used.

    It bounds readahead I/O only. Folios that are already in the page cache are
    still mapped in whole on a fault, which is what ``PleFileRssTrimmer``
    exists for."""
    if not _madvise(storage.data_ptr(), nbytes, _MADV_RANDOM):
        logger.warning("PLE table: madvise(MADV_RANDOM) not applied")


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
        rc = int(torch.cuda.cudart().cudaHostRegister(base + offset, nbytes, 0))
        if rc != 0:
            _clear_cuda_last_error()
            raise OSError(f"cudaHostRegister returned {rc}")
    except Exception as exc:  # noqa: BLE001 - fall back to cudaHostAlloc
        logger.warning(
            "SGLANG_PLE_PINNED_HUGEPAGE: kept cudaHostAlloc for the PLE table (%s)", exc
        )
        return None
    table = storage.view(dtype).view(*[int(d) for d in shape])
    # The mapping must outlive the tensor; it is never unregistered (one per process).
    table._sglang_ple_mapping = (mapping, raw)
    logger.info(
        "SGLANG_PLE_PINNED_HUGEPAGE: PLE table on transparent huge pages, page-locked "
        "(%.1f GiB, %s; process AnonHugePages %s)",
        nbytes / 2**30,
        dtype,
        _anon_huge_pages(),
    )
    return table


def _clear_cuda_last_error() -> None:
    """A failed cudaHostRegister leaves the runtime's last error set, and torch's next launch
    check would raise it; clear it in every libcudart this process loaded."""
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


def _anon_huge_pages() -> str:
    try:
        with open("/proc/self/smaps_rollup") as f:
            for line in f:
                if line.startswith("AnonHugePages:"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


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
