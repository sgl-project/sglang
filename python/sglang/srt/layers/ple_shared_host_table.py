"""Node-shared host storage for the offloaded Qwen4-Exp PLE table.

``--ple-offload-backend shared`` lets the servers of one checkpoint on a node keep
a single copy of the PLE table in host memory instead of one per server. With the
same tensor-parallel size, TP rank ``k`` of every server holds the same
vocabulary shard, so each rank maps its shard from one named file on a tmpfs
(``/dev/shm`` by default) with ``MAP_SHARED`` and page-locks the mapping with
``cudaHostRegister``. The gather kernel and the all-reduce are unchanged: every
server still looks its own tokens up locally, it only reads the rows from memory
that other servers map too.

Who loads a shard is decided per shard file:

* the first process to take ``<shard>.lock`` (``flock``) is the *writer*: it
  loads the shard through the weight loader and then publishes ``<shard>.ready``
  (shape, dtype and size), releasing the lock;
* a process that finds ``<shard>.ready`` is a *reader*: it maps the file and
  skips loading the shard;
* a process that finds the lock taken waits. ``flock`` is dropped when its
  holder dies, so if the writer crashes before publishing, a waiter takes the
  lock and becomes the writer.

The table is read-only once published; online weight updates are refused.
The protocol functions need neither CUDA nor a tmpfs so they are unit-tested on
CPU.
"""

from __future__ import annotations

import ctypes
import fcntl
import glob
import hashlib
import logging
import mmap
import os
import re
import time
import weakref
from typing import Dict, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.ple_host_table import (
    _MADV_HUGEPAGE,
    _MIN_HUGEPAGE_COVERAGE,
    _clear_cuda_last_error,
    _huge_page_bytes,
    _madvise,
    ple_table_file_name,
    safe_model_dir_name,
)

logger = logging.getLogger(__name__)

DEFAULT_PLE_SHARED_ROOT = "/dev/shm/sglang-ple"
_POLL_S = 0.5
_SHARED_HUGE_PAGE_FIELDS = ("ShmemPmdMapped:", "FilePmdMapped:")
_NUMA_MAPS_NODE = re.compile(r"\bN(\d+)=(\d+)\b")


class SharedTableMeta(msgspec.Struct, frozen=True):
    """What a published shard file holds; a server needing anything else must not map it."""

    shape: Tuple[int, ...]
    dtype: str
    nbytes: int
    tag: str


class SharedTableHandle:
    """This process's claim on one shard file.

    A writer holds the shard's lock until ``publish_ready``; a reader never holds it.
    """

    def __init__(
        self, *, path: str, meta: SharedTableMeta, lock_fd: Optional[int]
    ) -> None:
        self.path = path
        self.meta = meta
        self.is_writer = lock_fd is not None
        self.published = not self.is_writer
        self._lock_fd = lock_fd

    def publish_ready(self) -> None:
        """Mark the shard loaded so readers map it; no-op for readers and when repeated."""
        if self.published:
            return
        ready = ready_path(self.path)
        tmp = f"{ready}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(msgspec.json.encode(self.meta))
        os.replace(tmp, ready)
        self.published = True
        self.release()
        logger.info("PLE shared table: published %s", self.path)

    def release(self) -> None:
        """Drop the lock without publishing, so a waiting server takes the shard over."""
        if self._lock_fd is not None:
            _unlock(self._lock_fd)
            self._lock_fd = None


def ready_path(path: str) -> str:
    return f"{path}.ready"


def lock_path(path: str) -> str:
    return f"{path}.lock"


def claim_shared_table(
    *,
    path: str,
    meta: SharedTableMeta,
    timeout_s: float,
    poll_s: float = _POLL_S,
) -> SharedTableHandle:
    """Become the reader of a published shard or the writer of an unpublished one.

    Waits up to ``timeout_s`` while another process holds the shard's lock.
    Raises if the published shard does not match ``meta``.
    """
    deadline = time.monotonic() + timeout_s
    waited = False
    while True:
        if _is_published(path, meta):
            return SharedTableHandle(path=path, meta=meta, lock_fd=None)
        lock_fd = _try_lock(lock_path(path))
        if lock_fd is not None:
            # The previous holder may have published between the check and the lock.
            if _is_published(path, meta):
                _unlock(lock_fd)
                return SharedTableHandle(path=path, meta=meta, lock_fd=None)
            return SharedTableHandle(path=path, meta=meta, lock_fd=lock_fd)
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"PLE shared table {path}: another server held its lock for over "
                f"{timeout_s:.0f} s without publishing it; raise "
                "SGLANG_QWEN4_PLE_SHARED_TIMEOUT_S if it is still loading"
            )
        if not waited:
            logger.info("PLE shared table: waiting for another server to load %s", path)
            waited = True
        time.sleep(poll_s)


def map_shared_file(
    *, path: str, nbytes: int, create: bool
) -> Tuple[mmap.mmap, ctypes.Array, int]:
    """``MAP_SHARED`` the shard file; returns the mapping, a buffer over it and its address.

    ``create`` (the writer) sizes the file; a reader requires it to be ``nbytes`` already.
    """
    fd = os.open(path, os.O_RDWR | (os.O_CREAT if create else 0), 0o600)
    try:
        size = os.fstat(fd).st_size
        if size != nbytes:
            if not create:
                raise RuntimeError(
                    f"PLE shared table {path} is {size} bytes, expected {nbytes}"
                )
            os.ftruncate(fd, nbytes)
        mapping = mmap.mmap(
            fd, nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE
        )
    finally:
        os.close(fd)
    raw = (ctypes.c_char * nbytes).from_buffer(mapping)
    return mapping, raw, ctypes.addressof(raw)


def open_shared_host_table(
    *,
    shape: Sequence[int],
    dtype: torch.dtype,
    table_dir: str,
    tag: Optional[str],
    timeout_s: Optional[float] = None,
) -> torch.Tensor:
    """The page-locked shard tensor; ``table._sglang_ple_shared`` is its ``SharedTableHandle``."""
    if torch.version.cuda is None:
        raise ValueError("--ple-offload-backend shared needs a CUDA build of torch")
    shape = tuple(int(d) for d in shape)
    numel = 1
    for d in shape:
        numel *= d
    nbytes = numel * torch.empty(0, dtype=dtype).element_size()
    table_dir = os.path.expanduser(table_dir)
    os.makedirs(table_dir, exist_ok=True)
    path = os.path.join(table_dir, ple_table_file_name(shape, dtype, tag))
    meta = SharedTableMeta(
        shape=shape,
        dtype=str(dtype).replace("torch.", ""),
        nbytes=nbytes,
        tag=tag or "",
    )
    if timeout_s is None:
        timeout_s = float(envs.SGLANG_QWEN4_PLE_SHARED_TIMEOUT_S.get())
    handle = claim_shared_table(path=path, meta=meta, timeout_s=timeout_s)
    try:
        mapping, raw, base = map_shared_file(
            path=path, nbytes=nbytes, create=handle.is_writer
        )
        # Takes effect where the writer first touches the pages (tmpfs huge=advise);
        # readers map the huge pages the writer's faults allocated.
        _madvise(base, nbytes, _MADV_HUGEPAGE)
        cudart = torch.cuda.cudart()
        rc = int(cudart.cudaHostRegister(base, nbytes, 0))
        if rc != 0:
            _clear_cuda_last_error()
            # Linux refuses to long-term pin writable shared mappings of most
            # disk filesystems; tmpfs and hugetlbfs are fine.
            raise RuntimeError(
                f"PLE shared table {path}: cudaHostRegister returned {rc}; "
                "--ple-offload-dir must be on a tmpfs such as /dev/shm, and "
                "Docker needs --ulimit memlock=-1"
            )
    except BaseException:
        handle.release()
        raise
    storage = torch.frombuffer(raw, dtype=torch.uint8, count=nbytes)
    table = storage.view(dtype).view(*shape)
    table._sglang_ple_mapping = (mapping, raw)
    table._sglang_ple_shared = handle
    # Unregistered with the table's last view, before the mapping is unmapped; at
    # interpreter exit the driver reclaims it.
    weakref.finalize(raw, cudart.cudaHostUnregister, base).atexit = False
    _log_shared_table(handle, base, nbytes, dtype)
    return table


def _hub_commit(
    repo_id: str, revision: Optional[str], download_dir: Optional[str]
) -> Optional[str]:
    """The commit ``revision`` of hub repo ``repo_id`` resolves to in the local cache,
    or None if it is not cached. The model config was fetched at this revision before
    the model is built, so the lookup needs no network."""
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id,
            revision=revision,
            cache_dir=download_dir,
            allow_patterns=["config.json"],
            local_files_only=True,
        )
    except (OSError, ValueError):  # not cached / not a repo id
        return None
    return os.path.basename(os.path.normpath(snapshot))


def checkpoint_fingerprint(
    model_path: str,
    revision: Optional[str] = None,
    download_dir: Optional[str] = None,
) -> str:
    """Keys the shared directory so a server never maps a table published from
    another checkpoint.

    A local directory hashes the names, sizes and mtimes of its safetensors files, so
    a re-downloaded or edited checkpoint gets a new key. A hub repo id hashes the
    commit ``revision`` resolves to, or the revision name if it is not cached, so two
    revisions of one repo never share a table.
    """
    digest = hashlib.sha1()
    if os.path.isdir(str(model_path)):
        files = sorted(glob.glob(os.path.join(str(model_path), "*.safetensors")))
        for f in files:
            st = os.stat(f)
            digest.update(
                f"{os.path.basename(f)}:{st.st_size}:{st.st_mtime_ns}\n".encode()
            )
        if not files:
            digest.update(str(model_path).encode())
    else:
        commit = _hub_commit(str(model_path), revision, download_dir)
        digest.update(f"{model_path}@{commit or revision or 'main'}".encode())
    return digest.hexdigest()[:12]


def default_ple_shared_dir(
    model_path: str,
    root: Optional[str] = None,
    revision: Optional[str] = None,
    download_dir: Optional[str] = None,
) -> str:
    """``<root>/<model path>-<checkpoint fingerprint>``; ``root`` defaults to /dev/shm/sglang-ple."""
    fingerprint = checkpoint_fingerprint(model_path, revision, download_dir)
    name = f"{safe_model_dir_name(model_path)}-{fingerprint}"
    return os.path.join(os.path.expanduser(root or DEFAULT_PLE_SHARED_ROOT), name)


def _is_published(path: str, meta: SharedTableMeta) -> bool:
    try:
        with open(ready_path(path), "rb") as f:
            raw = f.read()
    except FileNotFoundError:
        return False
    found = msgspec.json.decode(raw, type=SharedTableMeta)
    if found != meta:
        raise RuntimeError(
            f"PLE shared table {path} was published as {found}, but this server "
            f"needs {meta}; remove {os.path.dirname(path)} or point "
            "--ple-offload-dir elsewhere"
        )
    return True


def _try_lock(path: str) -> Optional[int]:
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


def _unlock(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _numa_pages(start: int) -> Optional[Dict[int, int]]:
    """Pages per NUMA node of the mapping starting at ``start``; None off Linux."""
    try:
        with open("/proc/self/numa_maps") as f:
            for line in f:
                addr, _, rest = line.partition(" ")
                if int(addr, 16) == start:
                    return {int(n): int(p) for n, p in _NUMA_MAPS_NODE.findall(rest)}
    except (OSError, ValueError):
        return None
    return None


def _log_shared_table(
    handle: SharedTableHandle, base: int, nbytes: int, dtype: torch.dtype
) -> None:
    role = "writer, loading it" if handle.is_writer else "reader, skipping its load"
    covered = _huge_page_bytes(base, nbytes, fields=_SHARED_HUGE_PAGE_FIELDS)
    numa = _numa_pages(base)
    logger.info(
        "PLE shared table: %s (%s) %.1f GiB %s, page-locked, %s%% on huge pages, "
        "pages per NUMA node %s",
        handle.path,
        role,
        nbytes / 2**30,
        dtype,
        "?" if covered is None else f"{100 * covered / nbytes:.0f}",
        numa if numa else "?",
    )
    # cudaHostRegister faulted every page in, so the writer's coverage is final too.
    if covered is not None and covered < _MIN_HUGEPAGE_COVERAGE * nbytes:
        logger.warning(
            "PLE shared table: %.0f%% of %s is on huge pages, so its gather is "
            "slower; mount the tmpfs with huge=advise (e.g. "
            "`mount -o remount,huge=advise /dev/shm`) before the first server starts",
            100 * covered / nbytes,
            handle.path,
        )
