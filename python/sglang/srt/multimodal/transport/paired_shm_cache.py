"""Paired sender/receiver read-only /dev/shm feature cache for colocated IPC.

Repeated multimodal features (such as multi-turn conversation history images)
are written once to a read-only POSIX /dev/shm file and mapped read-only by
every colocated scheduler rank (1x physical tmpfs pages across all TP ranks).
Subsequent turns send only a small wire reference instead of copying feature
tensors through transient /dev/shm segments.

Ownership and lifecycle invariants:
- The sender owns file naming, crash-safe flock(LOCK_SH), resource_tracker
  registration, eviction, and unlinking. Receivers never unlink cached files.
- Each dispatched CachedShmFeatureRef pins its sender entry until the first
  scheduler output (or abort/failed dispatch) releases the lease, guaranteeing
  the named file exists whenever any rank opens it on a receiver miss.
- Mapping objects backing torch.frombuffer views are never closed explicitly;
  references are dropped (preferably on a background remover thread) so the
  last live view unmaps them safely.
"""

from __future__ import annotations

import atexit
import errno
import fcntl
import logging
import math
import mmap
import os
import queue
import resource
import stat
import struct
import sys
import threading
import time
import uuid
import warnings
import weakref
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from multiprocessing import resource_tracker
from typing import Optional

import torch

from sglang.srt.multimodal.cache.preprocess_cache import (
    ADMIT_ALL,
    ADMIT_ON_REUSE,
    CACHE_ADMISSION_POLICIES,
    MultimodalPreprocessCache,
)
from sglang.srt.multimodal.transport import determine_tensor_transport_mode
from sglang.srt.multimodal.transport.host_copy import (
    MIN_STAGED_H2D_BYTES,
    track_shm_mapping,
)
from sglang.srt.runtime_context import (
    get_context,
    get_disagg,
    get_mm,
    get_parallel,
    get_serving,
)
from sglang.srt.utils import print_warning_once

logger = logging.getLogger(__name__)

_SHM_DIR = "/dev/shm"
_CACHE_SHM_PREFIX = "sgl_shm_mmcache_"
_TEMP_SHM_PREFIX = ".sgl_shm_mmcache_tmp_"
_O_NOFOLLOW = os.O_NOFOLLOW if sys.platform != "win32" else 0
_O_TMPFILE = os.O_TMPFILE if sys.platform == "linux" else 0
# keep retained segments within 25% of /dev/shm so worst-case turnover stays <= 50%
_DEV_SHM_BUDGET_DIVISOR = 4
_DEV_SHM_FREE_RESERVE_MAX_BYTES = 64 << 20
_DEV_SHM_FREE_RESERVE_DIVISOR = 8
# proactive background eviction headroom so steady-state full-cache promotions do not sawtooth
_ASYNC_HEADROOM_MAX_BYTES = 128 << 20
_ASYNC_HEADROOM_DIVISOR = 16
_DEFAULT_MIN_TENSOR_BYTES = 64 << 10
_DEFAULT_MAX_ENTRIES = 4096
_DEFAULT_MAX_SEEN = 8192
_MAX_PWRITE_CHUNK = 64 << 20
_TRANSIENT_RETRY_S = 30.0
_NAME_DRAW_ATTEMPTS = 16

FIELD_FEATURE = 0
FIELD_PRECOMPUTED_EMBEDDINGS = 1

_PERMANENT_ERRNOS = frozenset(
    (
        errno.EPERM,
        errno.EACCES,
        errno.ENOSYS,
        errno.EOPNOTSUPP,
        errno.EINVAL,
        errno.EROFS,
        errno.EXDEV,
        errno.ENOTDIR,
        errno.EISDIR,
        errno.ENOENT,
    )
)
_TMPFILE_FALLBACK_ERRNOS = frozenset(
    (
        errno.EOPNOTSUPP,
        errno.EINVAL,
        errno.EISDIR,
        errno.ENOENT,
        errno.EXDEV,
        errno.EPERM,
        errno.EACCES,
    )
)


def _is_permanent_errno(err: OSError) -> bool:
    return err.errno in _PERMANENT_ERRNOS


def _soft_fd_entry_cap() -> int:
    """bound cached mmap file descriptors to 25% of the process soft limit"""
    try:
        soft_limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (OSError, ValueError):
        return _DEFAULT_MAX_ENTRIES
    return 0 if soft_limit < 64 else min(_DEFAULT_MAX_ENTRIES, soft_limit // 4)


def make_feature_cache_key(
    identity: bytes,
    field_tag: int,
    shape: Sequence[int],
    dtype: torch.dtype,
    *,
    elem_index: int = -1,
) -> bytes:
    """injective key binding item identity, field, element slot, shape, and dtype"""
    dims = tuple(int(dim) for dim in shape)
    return b"".join(
        (
            identity,
            struct.pack(">Bii", field_tag, elem_index, len(dims)),
            *(struct.pack(">q", dim) for dim in dims),
            str(dtype).encode("ascii"),
        )
    )


def _is_safe_shm_basename(shm_name: str, prefix: str) -> bool:
    return (
        isinstance(shm_name, str)
        and shm_name.startswith(prefix)
        and "/" not in shm_name
        and "\\" not in shm_name
        and ".." not in shm_name
    )


def _parse_cache_shm_name(shm_name: str) -> Optional[int]:
    """validate sgl_shm_mmcache_<inode>_<pid>_<rand> and return its inode"""
    if not _is_safe_shm_basename(shm_name, _CACHE_SHM_PREFIX):
        return None
    parts = shm_name.split("_")
    # sgl _ shm _ mmcache _ <inode> _ <pid> _ <rand>
    if len(parts) != 6 or parts[:3] != ["sgl", "shm", "mmcache"]:
        return None
    try:
        inode, pid = int(parts[3]), int(parts[4])
    except ValueError:
        return None
    return inode if inode > 0 and pid > 0 and parts[5] else None


def _is_temp_cache_shm_name(shm_name: str) -> bool:
    """validate .sgl_shm_mmcache_tmp_<pid>_<rand> fallback staging names"""
    if not _is_safe_shm_basename(shm_name, _TEMP_SHM_PREFIX):
        return False
    parts = shm_name[len(_TEMP_SHM_PREFIX) :].split("_")
    if len(parts) != 2 or not parts[1]:
        return False
    try:
        return int(parts[0]) > 0
    except ValueError:
        return False


def _readonly_tensor_from_mmap(
    mapping: mmap.mmap, shape: tuple[int, ...], dtype: torch.dtype
) -> torch.Tensor:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="The given buffer is not writable", category=UserWarning
        )
        tensor = torch.frombuffer(mapping, dtype=dtype).reshape(shape)
    tensor.requires_grad_(False)
    return tensor


def _unlink_quiet(path: Optional[str]) -> None:
    if path is not None:
        try:
            os.unlink(path)
        except OSError:
            pass


def _cleanup_temp_shm(tmp_path: Optional[str], tmp_tracker: Optional[str]) -> None:
    _unlink_quiet(tmp_path)
    if tmp_tracker is not None:
        _unregister_shm_if_tracker_alive(tmp_tracker)


def _link_fd_or_tmp(fd: int, tmp_path: Optional[str], dst_path: str) -> None:
    if tmp_path is None:
        os.link(f"/proc/self/fd/{fd}", dst_path, follow_symlinks=True)
    else:
        os.link(tmp_path, dst_path)


def _open_and_alloc_shm_fd(
    shm_dir: str, nbytes: int, use_tmpfile: bool
) -> tuple[int, Optional[str], Optional[str]]:
    """open an anonymous or hidden SHM file, acquire flock(LOCK_SH), and allocate nbytes"""
    fd, tmp_path, tmp_tracker = -1, None, None
    try:
        if use_tmpfile:
            fd = os.open(shm_dir, _O_TMPFILE | os.O_RDWR, 0o600)
        else:
            tmp_name = f"{_TEMP_SHM_PREFIX}{os.getpid()}_{uuid.uuid4().hex[:8]}"
            tmp_path = os.path.join(shm_dir, tmp_name)
            resource_tracker.ensure_running()
            tmp_tracker = f"/{tmp_name}"
            resource_tracker.register(tmp_tracker, "shared_memory")
            fd = os.open(tmp_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_SH)
        os.ftruncate(fd, nbytes)
        if sys.platform == "linux":
            os.posix_fallocate(fd, 0, nbytes)
        return fd, tmp_path, tmp_tracker
    except BaseException:
        if fd >= 0:
            os.close(fd)
        _cleanup_temp_shm(tmp_path, tmp_tracker)
        raise


def _write_tensor_pwrite(fd: int, tensor: torch.Tensor) -> None:
    """write tensor bytes via pwrite without creating a writable mmap or OpenMP pool"""
    raw = memoryview(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy())
    total, written = len(raw), 0
    while written < total:
        try:
            count = os.pwrite(
                fd, raw[written : min(written + _MAX_PWRITE_CHUNK, total)], written
            )
        except InterruptedError:
            continue
        if count <= 0:
            raise OSError(errno.EIO, "Short pwrite to cached multimodal SHM segment")
        written += count


def _unregister_shm_if_tracker_alive(tracker_name: str) -> None:
    """unregister without relaunching a resource_tracker killed during teardown"""
    try:
        if resource_tracker._resource_tracker._check_alive():
            resource_tracker.unregister(tracker_name, "shared_memory")
    except (AttributeError, KeyError, OSError):
        pass


def reclaim_stale_cached_shm(shm_dir: str = _SHM_DIR) -> tuple[int, int]:
    """unlink published or staging cache SHM files whose owner flock(LOCK_SH) is gone"""
    if not os.path.isdir(shm_dir):
        return 0, 0
    try:
        entries = list(os.scandir(shm_dir))
    except OSError as exc:
        logger.warning("reclaim_stale_cached_shm: cannot list %s: %s", shm_dir, exc)
        return 0, 0

    removed, freed_bytes = 0, 0
    for entry in entries:
        expected_ino = _parse_cache_shm_name(entry.name)
        is_temp = expected_ino is None and _is_temp_cache_shm_name(entry.name)
        if expected_ino is None and not is_temp:
            continue
        fd = -1
        try:
            fd = os.open(entry.path, os.O_RDONLY | _O_NOFOLLOW)
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                continue
            if expected_ino is not None and st.st_ino != expected_ino:
                continue
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    continue
                raise
            # confirm the directory entry still points to this locked inode before unlink
            if is_temp and os.lstat(entry.path).st_ino != st.st_ino:
                continue
            os.unlink(entry.path)
            removed += 1
            freed_bytes += st.st_size
        except FileNotFoundError:
            continue
        except OSError as exc:
            logger.warning(
                "reclaim_stale_cached_shm: failed on %s: %s", entry.name, exc
            )
        finally:
            if fd >= 0:
                os.close(fd)

    if removed:
        logger.info(
            "reclaim_stale_cached_shm: removed %d stale cached segment(s), freed %.1f MiB",
            removed,
            freed_bytes / (1 << 20),
        )
    return removed, freed_bytes


@dataclass(slots=True)
class CachedShmFeatureRef:
    """small wire handle referencing a sender-owned read-only /dev/shm feature"""

    sender_id: str
    cache_key: bytes
    shm_name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    precomputed_hash: Optional[int]
    entry_seq: int
    min_live_seq: int

    def __post_init__(self) -> None:
        self.shape = tuple(int(dim) for dim in self.shape)
        self.entry_seq = int(self.entry_seq)
        self.min_live_seq = int(self.min_live_seq)


@dataclass(slots=True)
class _RemovalJob:
    shm_path: Optional[str]
    tracker_name: Optional[str]
    mapping: Optional[mmap.mmap]
    tensor: Optional[torch.Tensor]
    on_before_unlink: Optional[Callable[[], None]] = None
    on_done: Optional[Callable[[], None]] = None


class _ShmRemover:
    """optional single background thread offloading unlink and munmap page freeing"""

    def __init__(self, *, name: str) -> None:
        self._name = name
        self._lock = threading.Lock()
        self._queue: Optional[queue.SimpleQueue] = None
        self._thread: Optional[threading.Thread] = None
        self._retry_at = 0.0

    def _run_job(self, job: _RemovalJob) -> None:
        on_before = job.on_before_unlink
        on_done = job.on_done
        # detach callbacks early so captured tensor refs never outlive on_done
        job.on_before_unlink = job.on_done = None
        try:
            if on_before is not None:
                on_before()
            on_before = None
            if job.shm_path is not None:
                try:
                    os.unlink(job.shm_path)
                except FileNotFoundError:
                    pass
                except OSError:
                    logger.warning(
                        "Failed to unlink cached multimodal SHM segment %s",
                        job.shm_path,
                        exc_info=True,
                    )
            if job.tracker_name is not None:
                _unregister_shm_if_tracker_alive(job.tracker_name)
        finally:
            # never call mapping.close() under torch.frombuffer views; drop all
            # references before crediting budget so unlinked pages can free immediately
            on_before = None
            job.tensor = job.mapping = None
            if on_done is not None:
                on_done()

    def _worker_loop(self, q: queue.SimpleQueue) -> None:
        while True:
            item = q.get()
            if item is None:
                return
            if isinstance(item, threading.Event):
                item.set()
            else:
                self._run_job(item)
            # release completed job before blocking in q.get()
            item = None

    def _ensure_thread(self) -> Optional[queue.SimpleQueue]:
        with self._lock:
            if (
                self._queue is not None
                and self._thread is not None
                and self._thread.is_alive()
            ):
                return self._queue
            now = time.monotonic()
            if now < self._retry_at:
                return None
            q: queue.SimpleQueue = queue.SimpleQueue()
            t = threading.Thread(
                target=self._worker_loop, args=(q,), name=self._name, daemon=True
            )
            try:
                t.start()
            except RuntimeError:
                self._retry_at = now + _TRANSIENT_RETRY_S
                print_warning_once(
                    "Could not start cached multimodal SHM remover thread; falling back to inline cleanup."
                )
                return None
            self._queue, self._thread = q, t
            return q

    def submit(self, job: _RemovalJob, *, inline: bool = False) -> None:
        q = None if inline else self._ensure_thread()
        if q is None:
            self._run_job(job)
        else:
            q.put(job)

    def drain(self, timeout_s: float = 5.0) -> None:
        with self._lock:
            q, t = self._queue, self._thread
        if q is None or t is None or not t.is_alive():
            return
        done = threading.Event()
        q.put(done)
        done.wait(timeout=timeout_s)


@dataclass(slots=True)
class _SenderEntry:
    cache_key: bytes
    shm_name: str
    shm_path: str
    tracker_name: str
    nbytes: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    mapping: Optional[mmap.mmap]
    tensor: Optional[torch.Tensor]
    seq: int
    in_flight_refs: int = 0
    deferred_unlink: bool = False


class ShmCacheLease:
    """in-flight pin keeping a cached segment named until scheduler opens it"""

    __slots__ = ("_cache", "_entry", "_released")

    def __init__(self, cache: ShmFeatureSenderCache, entry: _SenderEntry) -> None:
        self._cache: Optional[ShmFeatureSenderCache] = cache
        self._entry: Optional[_SenderEntry] = entry
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        cache, entry = self._cache, self._entry
        self._cache = self._entry = None
        if cache is not None and entry is not None:
            cache._release_entry_pin(entry)

    def __del__(self) -> None:
        if not self._released and self._cache is not None:
            self.release()


class _StatvfsProbe:
    """cached /dev/shm statvfs with permanent vs transient errno retry split"""

    def __init__(self, shm_dir: str) -> None:
        self._shm_dir = shm_dir
        self._lock = threading.Lock()
        self._total_bytes: Optional[int] = None
        self._permanent_failure = False
        self._retry_at = 0.0

    def total_and_available_bytes(self) -> tuple[int, int]:
        with self._lock:
            if self._permanent_failure or time.monotonic() < self._retry_at:
                return 0, 0
        try:
            st = os.statvfs(self._shm_dir)
            total = int(st.f_blocks) * int(st.f_frsize)
            avail = int(st.f_bavail) * int(st.f_frsize)
        except OSError as exc:
            with self._lock:
                if _is_permanent_errno(exc):
                    self._permanent_failure = True
                else:
                    self._retry_at = time.monotonic() + _TRANSIENT_RETRY_S
            return 0, 0
        with self._lock:
            self._total_bytes = total
        return total, avail


class ShmFeatureSenderCache:
    """bounded per-worker /dev/shm LRU publishing read-only feature segments"""

    def __init__(
        self,
        *,
        max_budget_bytes: int,
        admission: str = ADMIT_ON_REUSE,
        tokenizer_worker_num: int = 1,
        preprocess_cache: Optional[MultimodalPreprocessCache] = None,
        shm_dir: str = _SHM_DIR,
        min_tensor_bytes: int = _DEFAULT_MIN_TENSOR_BYTES,
        max_entries: Optional[int] = None,
        max_seen: int = _DEFAULT_MAX_SEEN,
        async_remove: bool = True,
        run_startup_reclaim: bool = True,
    ) -> None:
        if max_budget_bytes < 0:
            raise ValueError("max_budget_bytes must be non-negative")
        if admission not in CACHE_ADMISSION_POLICIES:
            raise ValueError(
                f"admission must be one of {CACHE_ADMISSION_POLICIES}, got {admission!r}"
            )
        self.sender_id = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self.admission = admission
        self.shm_dir = shm_dir
        self.min_tensor_bytes = max(1, int(min_tensor_bytes))
        self._tokenizer_worker_num = max(1, int(tokenizer_worker_num))
        # per-worker budget (already divided by tokenizer_worker_num by caller)
        self._requested_budget_bytes = int(max_budget_bytes)
        self._preprocess_cache = preprocess_cache
        self._async_remove = async_remove
        self._max_seen = max(1, int(max_seen))
        fd_cap = _soft_fd_entry_cap() // self._tokenizer_worker_num
        self.max_entries = (
            min(int(max_entries), fd_cap) if max_entries is not None else fd_cap
        )

        self._lock = threading.Lock()
        self._entries: OrderedDict[bytes, _SenderEntry] = OrderedDict()
        self._seen: OrderedDict[bytes, None] = OrderedDict()
        self._deferred_unlink: dict[str, _SenderEntry] = {}
        self._live_names: set[str] = set()
        self._live_bytes = self._reserved_bytes = self._pending_removal_bytes = 0
        self._reserved_entries = self._pending_removal_entries = 0
        self._seq = self._generation = 0

        self._statvfs = _StatvfsProbe(shm_dir)
        self._probe_ok: Optional[bool] = None
        self._probe_permanent_fail = False
        self._probe_retry_at = 0.0
        self._use_tmpfile = False
        self._remover = _ShmRemover(name="mm-shm-sender-remover")
        self._closed = False
        self.hits = self.promotions = self.misses = self.evictions = (
            self.skips_over_budget
        ) = 0

        if (
            run_startup_reclaim
            and self._requested_budget_bytes > 0
            and self.max_entries > 0
        ):
            reclaim_stale_cached_shm(self.shm_dir)
            self._probe_shm_capabilities()

    @property
    def enabled(self) -> bool:
        return (
            not self._closed
            and self._requested_budget_bytes > 0
            and self.max_entries > 0
            and not self._probe_permanent_fail
        )

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def _effective_max_bytes_and_avail(self) -> tuple[int, int, int]:
        total_shm, avail_shm = self._statvfs.total_and_available_bytes()
        if total_shm <= 0:
            return 0, 0, 0
        shm_cap = (total_shm // _DEV_SHM_BUDGET_DIVISOR) // self._tokenizer_worker_num
        reserve = min(
            _DEV_SHM_FREE_RESERVE_MAX_BYTES, total_shm // _DEV_SHM_FREE_RESERVE_DIVISOR
        )
        return min(self._requested_budget_bytes, shm_cap), avail_shm, reserve

    def _probe_once(self, use_tmpfile: bool) -> None:
        fd, tmp_path, tmp_tracker = _open_and_alloc_shm_fd(
            self.shm_dir, 16, use_tmpfile
        )
        probe_path = None
        try:
            os.pwrite(fd, b"\x00" * 16, 0)
            ino = os.fstat(fd).st_ino
            probe_path = os.path.join(
                self.shm_dir,
                f"{_CACHE_SHM_PREFIX}{ino}_{os.getpid()}_{uuid.uuid4().hex[:8]}",
            )
            _link_fd_or_tmp(fd, tmp_path, probe_path)
            mmap.mmap(fd, 16, access=mmap.ACCESS_READ).close()
        finally:
            _unlink_quiet(probe_path)
            _cleanup_temp_shm(tmp_path, tmp_tracker)
            os.close(fd)

    def _probe_shm_capabilities(self) -> bool:
        """probe /dev/shm file creation, flock(LOCK_SH), and read-only mmap"""
        with self._lock:
            if self._probe_permanent_fail or time.monotonic() < self._probe_retry_at:
                return False
            if self._probe_ok is True:
                return True

        # prefer O_TMPFILE + /proc/self/fd linkat on Linux tmpfs; fall back to
        # hidden-file link when bind-mount EXDEV or container policy blocks it
        has_o_tmpfile = (
            sys.platform == "linux"
            and _O_TMPFILE != 0
            and os.path.isdir("/proc/self/fd")
        )
        last_exc: Optional[OSError] = None
        for use_tmpfile in (True, False) if has_o_tmpfile else (False,):
            try:
                self._probe_once(use_tmpfile)
                with self._lock:
                    self._probe_ok, self._use_tmpfile = True, use_tmpfile
                return True
            except OSError as exc:
                last_exc = exc
                if use_tmpfile and exc.errno in _TMPFILE_FALLBACK_ERRNOS:
                    continue
                break

        assert last_exc is not None
        with self._lock:
            if _is_permanent_errno(last_exc):
                self._probe_permanent_fail = True
            else:
                self._probe_retry_at = time.monotonic() + _TRANSIENT_RETRY_S
        logger.warning(
            "Paired multimodal SHM cache probe failed on %s (%s); using standard SHM transport.",
            self.shm_dir,
            last_exc,
        )
        return False

    def _min_live_seq_locked(self) -> int:
        oldest = next(iter(self._entries.values())).seq if self._entries else None
        for entry in self._deferred_unlink.values():
            if oldest is None or entry.seq < oldest:
                oldest = entry.seq
        return self._seq + 1 if oldest is None else oldest

    def _has_room_locked(self, nbytes: int, max_bytes: int) -> bool:
        return (
            self._live_bytes
            + self._reserved_bytes
            + self._pending_removal_bytes
            + nbytes
            <= max_bytes
            and len(self._entries)
            + len(self._deferred_unlink)
            + self._reserved_entries
            + self._pending_removal_entries
            < self.max_entries
        )

    def _mark_pending_removal_locked(self, nbytes: int, *, from_live: bool) -> None:
        if from_live:
            self._live_bytes -= nbytes
        self._pending_removal_bytes += nbytes
        self._pending_removal_entries += 1

    def _is_stale_gen_locked(self, expected_generation: Optional[int]) -> bool:
        return (
            expected_generation is not None and expected_generation != self._generation
        )

    def _release_reservation_locked(self, nbytes: int) -> None:
        self._reserved_bytes -= nbytes
        self._reserved_entries -= 1

    def begin_request(
        self,
        candidate_keys: Sequence[bytes],
        *,
        expected_generation: Optional[int] = None,
    ) -> bool:
        """record request keys and decide whether uncached items may promote"""
        if not candidate_keys or not self.enabled:
            return False
        with self._lock:
            if self._is_stale_gen_locked(expected_generation):
                return False
            if self.admission == ADMIT_ALL:
                return True
            seen_in_request: set[bytes] = set()
            request_seen_any = False
            for key in candidate_keys:
                if key in self._entries or key in self._seen or key in seen_in_request:
                    request_seen_any = True
                seen_in_request.add(key)
            for key in candidate_keys:
                if key in self._seen:
                    self._seen.move_to_end(key)
                else:
                    self._seen[key] = None
                    if len(self._seen) > self._max_seen:
                        self._seen.popitem(last=False)
            return request_seen_any

    def _rebind_preprocess_tensor(
        self,
        source_tensor: torch.Tensor,
        shm_tensor: Optional[torch.Tensor],
        nbytes: int,
    ) -> None:
        """swap a retained heap tensor in preprocess_cache to the read-only SHM view"""
        if (
            self._preprocess_cache is not None
            and shm_tensor is not None
            and source_tensor is not shm_tensor
            and source_tensor.is_contiguous()
            and source_tensor.untyped_storage().nbytes() == nbytes
        ):
            self._preprocess_cache.replace_feature_tensor(source_tensor, shm_tensor)

    def _build_ref_locked(
        self,
        entry: _SenderEntry,
        precomputed_hash: Optional[int],
        leases: list[ShmCacheLease],
    ) -> CachedShmFeatureRef:
        self._seq += 1
        entry.seq = self._seq
        self._entries.move_to_end(entry.cache_key)
        entry.in_flight_refs += 1
        leases.append(ShmCacheLease(self, entry))
        return CachedShmFeatureRef(
            self.sender_id,
            entry.cache_key,
            entry.shm_name,
            entry.shape,
            entry.dtype,
            precomputed_hash,
            entry.seq,
            self._min_live_seq_locked(),
        )

    def _reserve_slot(
        self,
        cache_key: bytes,
        nbytes: int,
        max_bytes: int,
        precomputed_hash: Optional[int],
        leases: list[ShmCacheLease],
        expected_generation: Optional[int],
    ) -> tuple[Optional[CachedShmFeatureRef], Optional[torch.Tensor], Optional[int]]:
        """evict unpinned LRU entries and reserve (nbytes, 1 slot)"""
        generation: Optional[int] = None
        with self._lock:
            if self._is_stale_gen_locked(expected_generation):
                return None, None, None
            existing = self._entries.get(cache_key)
            if existing is not None:
                self.hits += 1
                return (
                    self._build_ref_locked(existing, precomputed_hash, leases),
                    existing.tensor,
                    None,
                )
            evicted = self._evict_unpinned_locked(
                max_bytes - nbytes, self.max_entries - 1
            )
            if self._async_remove and self._has_room_locked(nbytes, max_bytes):
                self._reserved_bytes += nbytes
                self._reserved_entries += 1
                generation = self._generation

        for victim in evicted:
            self._enqueue_removal(victim)
        if generation is not None:
            return None, None, generation
        with self._lock:
            if self._is_stale_gen_locked(expected_generation):
                return None, None, None
            if self._has_room_locked(nbytes, max_bytes):
                self._reserved_bytes += nbytes
                self._reserved_entries += 1
                return None, None, self._generation
            self.skips_over_budget += 1
            return None, None, None

    def _commit_segment(
        self,
        created: _SenderEntry,
        source_tensor: torch.Tensor,
        generation: int,
        max_bytes: int,
        precomputed_hash: Optional[int],
        leases: list[ShmCacheLease],
    ) -> Optional[CachedShmFeatureRef]:
        """publish a created segment into LRU and trim proactive async headroom"""
        nbytes, discard, ref = created.nbytes, False, None
        bound_tensor: Optional[torch.Tensor] = None
        headroom_evictions: list[_SenderEntry] = []
        with self._lock:
            self._release_reservation_locked(nbytes)
            if self._closed or generation != self._generation:
                self._mark_pending_removal_locked(nbytes, from_live=False)
                discard = True
            elif created.cache_key in self._entries:
                self._mark_pending_removal_locked(nbytes, from_live=False)
                discard = True
                self.hits += 1
                existing = self._entries[created.cache_key]
                bound_tensor = existing.tensor
                ref = self._build_ref_locked(existing, precomputed_hash, leases)
            else:
                self._entries[created.cache_key] = created
                self._live_bytes += nbytes
                self.promotions += 1
                bound_tensor = created.tensor
                ref = self._build_ref_locked(created, precomputed_hash, leases)
                if self._async_remove and max_bytes >= 4 * nbytes:
                    headroom = max(
                        nbytes,
                        min(
                            _ASYNC_HEADROOM_MAX_BYTES,
                            max_bytes // _ASYNC_HEADROOM_DIVISOR,
                        ),
                    )
                    if self._live_bytes + self._reserved_bytes > max_bytes - headroom:
                        headroom_evictions = self._evict_unpinned_locked(
                            max_bytes - headroom, max(1, self.max_entries - 2)
                        )

        if discard:
            self._enqueue_removal(created, demote=False)
            if ref is not None:
                self._rebind_preprocess_tensor(source_tensor, bound_tensor, nbytes)
            return ref
        for victim in headroom_evictions:
            self._enqueue_removal(victim)
        self._rebind_preprocess_tensor(source_tensor, bound_tensor, nbytes)
        return ref

    def try_wrap_tensor(
        self,
        *,
        cache_key: bytes,
        tensor: torch.Tensor,
        precomputed_hash: Optional[int],
        admit_new: bool,
        leases: list[ShmCacheLease],
        expected_generation: Optional[int] = None,
    ) -> Optional[CachedShmFeatureRef]:
        """return a CachedShmFeatureRef on hit or promotion, else None for main path"""
        if not self.enabled or not tensor.is_cpu:
            return None
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes < self.min_tensor_bytes:
            return None

        # 1. fast path: already cached in /dev/shm (0 bytes written, 0 syscalls)
        hit_ref: Optional[CachedShmFeatureRef] = None
        hit_tensor: Optional[torch.Tensor] = None
        with self._lock:
            if self._is_stale_gen_locked(expected_generation):
                return None
            existing = self._entries.get(cache_key)
            if existing is not None:
                self.hits += 1
                hit_ref = self._build_ref_locked(existing, precomputed_hash, leases)
                hit_tensor = existing.tensor
            elif not admit_new:
                self.misses += 1
                return None
        if hit_ref is not None:
            self._rebind_preprocess_tensor(tensor, hit_tensor, nbytes)
            return hit_ref

        if not self._probe_shm_capabilities():
            return None

        # 2. check budget and reserve byte + fd headroom
        max_bytes, avail_shm, free_reserve = self._effective_max_bytes_and_avail()
        if max_bytes <= 0 or nbytes > max_bytes or avail_shm < nbytes + free_reserve:
            with self._lock:
                self.skips_over_budget += 1
            return None
        hit_ref, hit_tensor, generation = self._reserve_slot(
            cache_key, nbytes, max_bytes, precomputed_hash, leases, expected_generation
        )
        if hit_ref is not None:
            self._rebind_preprocess_tensor(tensor, hit_tensor, nbytes)
            return hit_ref
        if generation is None:
            return None

        # 3. create the read-only /dev/shm file outside the lock and commit
        try:
            created = self._create_segment(cache_key, tensor, nbytes)
        except OSError as exc:
            with self._lock:
                self._release_reservation_locked(nbytes)
                if _is_permanent_errno(exc):
                    self._probe_permanent_fail = True
                else:
                    self._probe_retry_at = time.monotonic() + _TRANSIENT_RETRY_S
            print_warning_once(
                f"Failed to promote cached multimodal feature to /dev/shm ({exc}); "
                "falling back to standard SHM transport."
            )
            return None
        except BaseException:
            with self._lock:
                self._release_reservation_locked(nbytes)
            raise

        return self._commit_segment(
            created, tensor, generation, max_bytes, precomputed_hash, leases
        )

    def _evict_unpinned_locked(
        self, target_bytes: int, target_entries: int
    ) -> list[_SenderEntry]:
        evicted: list[_SenderEntry] = []
        while self._entries and (
            self._live_bytes + self._reserved_bytes > target_bytes
            or len(self._entries) + len(self._deferred_unlink) + self._reserved_entries
            > target_entries
        ):
            victim_key = next(
                (k for k, entry in self._entries.items() if entry.in_flight_refs == 0),
                None,
            )
            if victim_key is None:
                break
            victim = self._entries.pop(victim_key)
            self._mark_pending_removal_locked(victim.nbytes, from_live=True)
            self.evictions += 1
            evicted.append(victim)
        return evicted

    def _link_unique_name(
        self, fd: int, inode: int, tmp_path: Optional[str]
    ) -> tuple[str, str, str]:
        resource_tracker.ensure_running()
        pid = os.getpid()
        for _ in range(_NAME_DRAW_ATTEMPTS):
            name = f"{_CACHE_SHM_PREFIX}{inode}_{pid}_{uuid.uuid4().hex[:8]}"
            with self._lock:
                if name in self._live_names:
                    continue
                self._live_names.add(name)
            path, tracker = os.path.join(self.shm_dir, name), f"/{name}"
            resource_tracker.register(tracker, "shared_memory")
            try:
                _link_fd_or_tmp(fd, tmp_path, path)
                return name, path, tracker
            except BaseException as exc:
                _unregister_shm_if_tracker_alive(tracker)
                with self._lock:
                    self._live_names.discard(name)
                if not isinstance(exc, FileExistsError):
                    raise
        raise OSError(errno.EEXIST, "Failed to link unique cached SHM name")

    def _create_segment(
        self, cache_key: bytes, tensor: torch.Tensor, nbytes: int
    ) -> _SenderEntry:
        """allocate, flock(LOCK_SH), populate, name with inode, and map read-only"""
        src = tensor if tensor.is_contiguous() else tensor.contiguous()
        shape, dtype = tuple(int(dim) for dim in src.shape), src.dtype
        fd, tmp_path, tmp_tracker = _open_and_alloc_shm_fd(
            self.shm_dir, nbytes, self._use_tmpfile
        )
        shm_name = shm_path = tracker_name = None
        mapping: Optional[mmap.mmap] = None
        try:
            _write_tensor_pwrite(fd, src)
            # map read-only before closing fd: mmap dups fd and keeps LOCK_SH
            mapping = mmap.mmap(fd, nbytes, access=mmap.ACCESS_READ)
            shm_name, shm_path, tracker_name = self._link_unique_name(
                fd, os.fstat(fd).st_ino, tmp_path
            )
            os.close(fd)
            fd = -1
            shm_tensor = _readonly_tensor_from_mmap(mapping, shape, dtype)
            return _SenderEntry(
                cache_key,
                shm_name,
                shm_path,
                tracker_name,
                nbytes,
                shape,
                dtype,
                mapping,
                shm_tensor,
                0,
            )
        except BaseException:
            _unlink_quiet(shm_path)
            if tracker_name is not None:
                _unregister_shm_if_tracker_alive(tracker_name)
            if shm_name is not None:
                with self._lock:
                    self._live_names.discard(shm_name)
            if mapping is not None:
                mapping.close()
            if fd >= 0:
                os.close(fd)
            raise
        finally:
            _cleanup_temp_shm(tmp_path, tmp_tracker)

    def _enqueue_removal(
        self, entry: _SenderEntry, *, demote: bool = True, inline: bool = False
    ) -> None:
        preprocess_cache = self._preprocess_cache if demote else None
        shm_tensor, shm_name, nbytes = entry.tensor, entry.shm_name, entry.nbytes

        def on_before_unlink() -> None:
            if preprocess_cache is not None and shm_tensor is not None:
                preprocess_cache.demote_feature_tensor(shm_tensor)

        def on_done() -> None:
            with self._lock:
                self._live_names.discard(shm_name)
                self._pending_removal_bytes -= nbytes
                self._pending_removal_entries -= 1

        job = _RemovalJob(
            entry.shm_path,
            entry.tracker_name,
            entry.mapping,
            entry.tensor,
            on_before_unlink=on_before_unlink if preprocess_cache is not None else None,
            on_done=on_done,
        )
        entry.tensor = entry.mapping = None
        self._remover.submit(job, inline=inline or not self._async_remove)

    def _release_entry_pin(self, entry: _SenderEntry) -> None:
        to_remove: Optional[_SenderEntry] = None
        with self._lock:
            entry.in_flight_refs = max(0, entry.in_flight_refs - 1)
            if entry.in_flight_refs == 0 and entry.deferred_unlink:
                if self._deferred_unlink.pop(entry.shm_name, None) is entry:
                    self._mark_pending_removal_locked(entry.nbytes, from_live=True)
                    to_remove = entry
        if to_remove is not None:
            self._enqueue_removal(to_remove, demote=False)

    def clear(self, *, drain: bool = False) -> None:
        """drop all entries, deferring unlink for entries pinned by in-flight requests"""
        self._reset_entries(close=False, inline=drain)

    def shutdown(self) -> None:
        """release all owned /dev/shm segments synchronously at process exit"""
        self._reset_entries(close=True, inline=True)

    def _reset_entries(self, *, close: bool, inline: bool) -> None:
        immediate: list[_SenderEntry] = []
        with self._lock:
            if close and self._closed:
                return
            if close:
                self._closed = True
            else:
                self._seq += 1
            self._generation += 1
            self._seen.clear()
            while self._entries:
                _, entry = self._entries.popitem(last=False)
                if not close and entry.in_flight_refs > 0:
                    entry.deferred_unlink = True
                    self._deferred_unlink[entry.shm_name] = entry
                else:
                    self._mark_pending_removal_locked(entry.nbytes, from_live=True)
                    immediate.append(entry)
            if close:
                while self._deferred_unlink:
                    _, entry = self._deferred_unlink.popitem()
                    self._mark_pending_removal_locked(entry.nbytes, from_live=True)
                    immediate.append(entry)
        for entry in immediate:
            self._enqueue_removal(entry, demote=False, inline=inline)
        if inline:
            self._remover.drain()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "deferred_unlink": len(self._deferred_unlink),
                "live_bytes": self._live_bytes,
                "reserved_bytes": self._reserved_bytes,
                "pending_removal_bytes": self._pending_removal_bytes,
                "hits": self.hits,
                "promotions": self.promotions,
                "misses": self.misses,
                "evictions": self.evictions,
                "skips_over_budget": self.skips_over_budget,
            }


@dataclass(slots=True)
class _ReceiverEntry:
    sender_id: str
    cache_key: bytes
    shm_name: str
    nbytes: int
    mapping: Optional[mmap.mmap]
    tensor: Optional[torch.Tensor]
    seq: int


class ShmFeatureReceiverCache:
    """process-local scheduler cache mapping sender-owned read-only /dev/shm files"""

    def __init__(
        self,
        *,
        max_bytes: Optional[int] = None,
        max_entries: Optional[int] = None,
        shm_dir: str = _SHM_DIR,
        async_remove: bool = True,
    ) -> None:
        self.shm_dir = shm_dir
        self._explicit_max_bytes = max_bytes
        self._explicit_max_entries = max_entries
        self._async_remove = async_remove
        self._statvfs = _StatvfsProbe(shm_dir)
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, bytes], _ReceiverEntry] = OrderedDict()
        self._by_sender: dict[str, OrderedDict[bytes, _ReceiverEntry]] = {}
        self._sender_min_live_seq: dict[str, int] = {}
        self._sender_max_seq: dict[str, int] = {}
        self._sender_unordered: set[str] = set()
        self._current_bytes = 0
        self._remover = _ShmRemover(name="mm-shm-receiver-remover")
        self.hits = self.misses = self.evictions = self.pruned = 0

    def _effective_limits(self) -> tuple[int, int]:
        fd_cap = _soft_fd_entry_cap()
        max_entries = (
            min(self._explicit_max_entries, fd_cap)
            if self._explicit_max_entries is not None
            else fd_cap
        )
        if self._explicit_max_bytes is not None:
            return max(0, self._explicit_max_bytes), max_entries

        total_shm, _ = self._statvfs.total_and_available_bytes()
        if total_shm <= 0:
            return 0, max_entries
        shm_cap = total_shm // _DEV_SHM_BUDGET_DIVISOR

        ctx = get_context()
        if ctx.is_config_namespace_published("mm"):
            req_mb = get_mm().mm_preprocess_cache_size_mb
            if req_mb is not None and req_mb > 0:
                shm_cap = min(shm_cap, int(req_mb) * 1024 * 1024)
        if ctx.is_config_namespace_published("parallel"):
            num_dp_ranks = max(1, int(get_parallel().num_dp_ranks))
            if num_dp_ranks > 1:
                shm_cap //= num_dp_ranks
        return shm_cap, max_entries

    def _record_sender_seq_locked(self, sender_id: str, entry_seq: int) -> None:
        if entry_seq < self._sender_max_seq.get(sender_id, 0):
            self._sender_unordered.add(sender_id)
        else:
            self._sender_max_seq[sender_id] = entry_seq

    def _lookup_cached(
        self,
        ref: CachedShmFeatureRef,
        full_key: tuple[str, bytes],
        protected: set[tuple[str, bytes]],
    ) -> tuple[Optional[torch.Tensor], list[_ReceiverEntry]]:
        with self._lock:
            min_live_seq = max(
                self._sender_min_live_seq.get(ref.sender_id, 0), ref.min_live_seq
            )
            self._sender_min_live_seq[ref.sender_id] = min_live_seq
            existing = self._entries.get(full_key)
            if existing is None or existing.shm_name != ref.shm_name:
                return None, []
            self.hits += 1
            self._record_sender_seq_locked(ref.sender_id, ref.entry_seq)
            if ref.entry_seq > existing.seq:
                existing.seq = ref.entry_seq
            self._entries.move_to_end(full_key)
            sender_map = self._by_sender.get(ref.sender_id)
            if sender_map is not None and ref.cache_key in sender_map:
                sender_map.move_to_end(ref.cache_key)
            return existing.tensor, self._prune_sender_locked(
                ref.sender_id, min_live_seq, protected
            )

    def resolve(
        self,
        ref: CachedShmFeatureRef,
        *,
        protected_keys: Optional[set[tuple[str, bytes]]] = None,
    ) -> torch.Tensor:
        """return a read-only tensor view for ref, opening /dev/shm only on miss"""
        expected_ino = _parse_cache_shm_name(ref.shm_name)
        if expected_ino is None:
            raise ValueError(f"Invalid cached SHM feature name: {ref.shm_name!r}")
        nbytes = math.prod(ref.shape) * ref.dtype.itemsize
        if nbytes <= 0:
            raise ValueError("Cached SHM feature must not be empty")

        full_key = (ref.sender_id, ref.cache_key)
        protected = protected_keys or {full_key}

        # 1. fast path: already mapped on this scheduler rank
        cached, dropped = self._lookup_cached(ref, full_key, protected)
        if cached is not None:
            for item in dropped:
                self._drop_entry(item)
            return cached

        # 2. receiver miss: open and mmap the read-only /dev/shm file once
        mapping, tensor = self._open_readonly(ref, expected_ino, nbytes)
        max_bytes, max_entries = self._effective_limits()

        # 3. cache unless the tensor exceeds this rank's budget
        new_entry = _ReceiverEntry(
            ref.sender_id,
            ref.cache_key,
            ref.shm_name,
            nbytes,
            mapping,
            tensor,
            ref.entry_seq,
        )
        with self._lock:
            self.misses += 1
            min_live_seq = self._sender_min_live_seq.get(
                ref.sender_id, ref.min_live_seq
            )
            dropped = self._prune_sender_locked(ref.sender_id, min_live_seq, protected)
            old = self._entries.pop(full_key, None)
            if old is not None:
                self._remove_from_sender_locked(old)
                self._current_bytes -= old.nbytes
                dropped.append(old)
            if max_bytes >= nbytes and max_entries > 0:
                dropped.extend(
                    self._evict_lru_locked(nbytes, max_bytes, max_entries, protected)
                )
                if (
                    self._current_bytes + nbytes <= max_bytes
                    and len(self._entries) < max_entries
                ):
                    self._record_sender_seq_locked(ref.sender_id, ref.entry_seq)
                    self._entries[full_key] = new_entry
                    self._by_sender.setdefault(ref.sender_id, OrderedDict())[
                        ref.cache_key
                    ] = new_entry
                    self._current_bytes += nbytes

        for item in dropped:
            self._drop_entry(item)
        return tensor

    def _open_readonly(
        self, ref: CachedShmFeatureRef, expected_ino: int, nbytes: int
    ) -> tuple[mmap.mmap, torch.Tensor]:
        shm_name = ref.shm_name
        fd = os.open(os.path.join(self.shm_dir, shm_name), os.O_RDONLY | _O_NOFOLLOW)
        mapping: Optional[mmap.mmap] = None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise RuntimeError(
                    f"Cached SHM path {shm_name!r} is not a regular file"
                )
            if st.st_ino != expected_ino:
                raise RuntimeError(
                    f"Cached SHM inode mismatch for {shm_name!r}: expected {expected_ino}, got {st.st_ino}"
                )
            if st.st_size < nbytes:
                raise RuntimeError(
                    f"Cached SHM segment {shm_name!r} truncated: size {st.st_size} < {nbytes}"
                )
            mapping = mmap.mmap(fd, nbytes, access=mmap.ACCESS_READ)
            tensor = _readonly_tensor_from_mmap(mapping, ref.shape, ref.dtype)
            if nbytes >= MIN_STAGED_H2D_BYTES:
                track_shm_mapping(tensor=tensor, mapping=mapping)
            return mapping, tensor
        except BaseException:
            if mapping is not None:
                mapping.close()
            raise
        finally:
            os.close(fd)

    def _remove_from_sender_locked(self, entry: _ReceiverEntry) -> None:
        sender_map = self._by_sender.get(entry.sender_id)
        if sender_map is not None and sender_map.get(entry.cache_key) is entry:
            del sender_map[entry.cache_key]
            if not sender_map:
                del self._by_sender[entry.sender_id]
                self._sender_unordered.discard(entry.sender_id)

    def _prune_sender_locked(
        self, sender_id: str, min_live_seq: int, protected: set[tuple[str, bytes]]
    ) -> list[_ReceiverEntry]:
        sender_map = self._by_sender.get(sender_id)
        if not sender_map:
            return []
        unordered = sender_id in self._sender_unordered
        stale_keys = []
        for cache_key, entry in sender_map.items():
            if entry.seq >= min_live_seq:
                if not unordered:
                    break
                continue
            if (sender_id, cache_key) not in protected:
                stale_keys.append(cache_key)
        dropped = []
        for cache_key in stale_keys:
            entry = sender_map.pop(cache_key)
            self._entries.pop((sender_id, cache_key), None)
            self._current_bytes -= entry.nbytes
            self.pruned += 1
            dropped.append(entry)
        if not sender_map:
            del self._by_sender[sender_id]
            self._sender_unordered.discard(sender_id)
        return dropped

    def _evict_lru_locked(
        self,
        needed_bytes: int,
        max_bytes: int,
        max_entries: int,
        protected: set[tuple[str, bytes]],
    ) -> list[_ReceiverEntry]:
        dropped: list[_ReceiverEntry] = []
        while self._entries and (
            self._current_bytes + needed_bytes > max_bytes
            or len(self._entries) >= max_entries
        ):
            victim_key = next((k for k in self._entries if k not in protected), None)
            if victim_key is None:
                break
            victim = self._entries.pop(victim_key)
            self._remove_from_sender_locked(victim)
            self._current_bytes -= victim.nbytes
            self.evictions += 1
            dropped.append(victim)
        return dropped

    def _drop_entry(self, entry: _ReceiverEntry, *, inline: bool = False) -> None:
        job = _RemovalJob(None, None, entry.mapping, entry.tensor)
        entry.tensor = entry.mapping = None
        self._remover.submit(job, inline=inline or not self._async_remove)

    def clear(self) -> None:
        """release all cached read-only mappings on /flush_cache"""
        with self._lock:
            dropped = list(self._entries.values())
            self._entries.clear()
            self._by_sender.clear()
            self._sender_min_live_seq.clear()
            self._sender_max_seq.clear()
            self._sender_unordered.clear()
            self._current_bytes = 0
        for entry in dropped:
            self._drop_entry(entry, inline=True)
        self._remover.drain()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "current_bytes": self._current_bytes,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "pruned": self.pruned,
            }


_RECEIVER_CACHE = ShmFeatureReceiverCache()


def get_mm_shm_receiver_cache() -> ShmFeatureReceiverCache:
    return _RECEIVER_CACHE


def clear_mm_shm_receiver_cache() -> None:
    _RECEIVER_CACHE.clear()


def create_mm_shm_sender_cache(
    *, preprocess_cache: Optional[MultimodalPreprocessCache]
) -> Optional[ShmFeatureSenderCache]:
    """create a paired /dev/shm sender cache when colocated POSIX SHM and preprocess cache are active"""
    if (
        sys.platform != "linux"
        or preprocess_cache is None
        or not preprocess_cache.enabled
        or determine_tensor_transport_mode() == "default"
    ):
        return None
    serving = get_serving()
    if (
        serving.skip_tokenizer_init
        # /flush_cache clears only the handling tokenizer worker's preprocess cache;
        # restrict paired SHM caching to single-worker mode until flush clears all workers
        or serving.tokenizer_worker_num != 1
    ):
        return None
    disagg = get_disagg()
    if disagg.encoder_only or disagg.language_only:
        return None

    sender = ShmFeatureSenderCache(
        max_budget_bytes=preprocess_cache.max_size_bytes,
        admission=preprocess_cache.admission,
        tokenizer_worker_num=serving.tokenizer_worker_num,
        preprocess_cache=preprocess_cache,
    )
    if not sender.enabled:
        return None
    # drain synchronously on clear so /dev/shm files are unlinked before /flush_cache returns
    preprocess_cache.register_clear_hook(lambda: sender.clear(drain=True))
    sender_ref = weakref.ref(sender)
    atexit.register(lambda: (live := sender_ref()) is not None and live.shutdown())
    max_bytes, _, _ = sender._effective_max_bytes_and_avail()
    logger.info(
        "Paired read-only /dev/shm multimodal feature cache enabled: "
        "up to %d MiB per tokenizer worker (max %d entries, admission %r).",
        max_bytes // (1024 * 1024),
        sender.max_entries,
        sender.admission,
    )
    return sender


def _reset_after_fork() -> None:
    global _RECEIVER_CACHE
    _RECEIVER_CACHE = ShmFeatureReceiverCache()


if sys.platform == "linux":
    os.register_at_fork(after_in_child=_reset_after_fork)
