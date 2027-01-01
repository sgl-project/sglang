"""Paired sender/receiver read-only /dev/shm feature cache for colocated IPC.

Sender writes repeated CPU features once to a flock(LOCK_SH)-guarded /dev/shm
file and sends compact wire refs; colocated scheduler ranks mmap it read-only
(1x tmpfs pages across TP ranks) and drop mappings without explicit close().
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
from typing import Any, Optional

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
# cap retained segments at 25% of /dev/shm so worst-case turnover stays <= 50%
_DEV_SHM_BUDGET_DIVISOR = 4
_MAX_PWRITE_CHUNK = 64 << 20
_TRANSIENT_RETRY_S = 30.0
_NAME_DRAW_ATTEMPTS = 16

FIELD_FEATURE = 0
FIELD_PRECOMPUTED_EMBEDDINGS = 1

_E = errno
_TMPFILE_FALLBACK_ERRNOS = frozenset(
    {_E.EOPNOTSUPP, _E.EINVAL, _E.EISDIR, _E.ENOENT, _E.EXDEV, _E.EPERM, _E.EACCES}
)
_PERMANENT_ERRNOS = _TMPFILE_FALLBACK_ERRNOS | {_E.ENOSYS, _E.EROFS, _E.ENOTDIR}


def _soft_fd_entry_cap() -> int:
    """bound cached mmap descriptors to 25% of soft RLIMIT_NOFILE"""
    try:
        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (OSError, ValueError):
        return 4096
    return 0 if soft < 64 else min(4096, soft // 4)


def make_feature_cache_key(
    identity: bytes,
    field_tag: int,
    shape: Sequence[int],
    dtype: torch.dtype,
    *,
    elem_index: int = -1,
) -> bytes:
    """injective key binding item identity, field, element slot, shape, and dtype"""
    dims = tuple(int(d) for d in shape)
    hdr = struct.pack(">Bii", field_tag, elem_index, len(dims))
    dim_bytes = b"".join(struct.pack(">q", d) for d in dims)
    return b"".join((identity, hdr, dim_bytes, str(dtype).encode("ascii")))


def _parse_shm_name(name: str) -> tuple[Optional[int], bool]:
    """return (published_inode, is_temp_staging) for valid cache basenames"""
    if not isinstance(name, str) or any(s in name for s in ("/", "\\", "..")):
        return None, False
    try:
        if name.startswith(_CACHE_SHM_PREFIX):
            p = name[len(_CACHE_SHM_PREFIX) :].split("_")
            return (
                (int(p[0]), False)
                if len(p) == 3 and p[2] and int(p[0]) > 0 and int(p[1]) > 0
                else (None, False)
            )
        if name.startswith(_TEMP_SHM_PREFIX):
            p = name[len(_TEMP_SHM_PREFIX) :].split("_")
            return (None, len(p) == 2 and bool(p[1]) and int(p[0]) > 0)
    except ValueError:
        pass
    return None, False


def _readonly_tensor_from_mmap(
    mapping: mmap.mmap, shape: tuple[int, ...], dtype: torch.dtype
) -> torch.Tensor:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="The given buffer is not writable", category=UserWarning
        )
        t = torch.frombuffer(mapping, dtype=dtype).reshape(shape)
    return t.requires_grad_(False)


def _unregister_shm(tracker_name: str) -> None:
    """unregister without relaunching a resource_tracker killed during teardown"""
    try:
        if resource_tracker._resource_tracker._check_alive():
            resource_tracker.unregister(tracker_name, "shared_memory")
    except (AttributeError, KeyError, OSError):
        pass


def _cleanup_shm(path: Optional[str], tracker: Optional[str] = None) -> None:
    if path is not None:
        try:
            os.unlink(path)
        except OSError:
            pass
    if tracker is not None:
        _unregister_shm(tracker)


def _link_fd_or_tmp(fd: int, tmp_path: Optional[str], dst_path: str) -> None:
    if tmp_path is None:
        os.link(f"/proc/self/fd/{fd}", dst_path, follow_symlinks=True)
        return
    try:
        os.link(tmp_path, dst_path)
    except FileNotFoundError:
        # treat disappearance of an owned staging pathname as a recoverable race
        raise OSError(_E.EAGAIN, f"Staging file {tmp_path!r} vanished") from None


def _alloc_fd(fd: int, nbytes: int) -> None:
    os.ftruncate(fd, nbytes)
    if sys.platform == "linux":
        os.posix_fallocate(fd, 0, nbytes)


def _open_and_alloc_shm_fd(
    shm_dir: str, nbytes: int, use_tmpfile: bool
) -> tuple[int, Optional[str], Optional[str]]:
    """open an anonymous or hidden SHM file, lock(LOCK_SH), and allocate nbytes"""
    if use_tmpfile:
        fd = os.open(shm_dir, _O_TMPFILE | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
            _alloc_fd(fd, nbytes)
            return fd, None, None
        except BaseException:
            os.close(fd)
            raise

    resource_tracker.ensure_running()
    pid = os.getpid()
    for _ in range(_NAME_DRAW_ATTEMPTS):
        tmp_name = f"{_TEMP_SHM_PREFIX}{pid}_{uuid.uuid4().hex[:8]}"
        tmp_path, tmp_tr = os.path.join(shm_dir, tmp_name), f"/{tmp_name}"
        resource_tracker.register(tmp_tr, "shared_memory")
        fd, owned = -1, False
        try:
            fd = os.open(tmp_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            owned = True
            fcntl.flock(fd, fcntl.LOCK_SH)
            # recheck pathname -> inode after flock in case startup reclaim swept it
            try:
                if os.lstat(tmp_path).st_ino == os.fstat(fd).st_ino:
                    _alloc_fd(fd, nbytes)
                    return fd, tmp_path, tmp_tr
            except FileNotFoundError:
                pass
            os.close(fd)
            owned, fd = False, -1
            _unregister_shm(tmp_tr)
        except FileExistsError:
            _unregister_shm(tmp_tr)
        except BaseException:
            if fd >= 0:
                os.close(fd)
            _cleanup_shm(tmp_path if owned else None, tmp_tr)
            raise
    raise OSError(_E.EAGAIN, "Cached SHM staging file was reclaimed concurrently")


def _write_tensor_pwrite(fd: int, tensor: torch.Tensor) -> None:
    """write tensor bytes via pwrite without writable mmap or OpenMP workers"""
    raw = memoryview(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy())
    total, written = len(raw), 0
    while written < total:
        try:
            end = min(written + _MAX_PWRITE_CHUNK, total)
            count = os.pwrite(fd, raw[written:end], written)
        except InterruptedError:
            continue
        if count <= 0:
            raise OSError(_E.EIO, "Short pwrite to cached multimodal SHM segment")
        written += count


def reclaim_stale_cached_shm(shm_dir: str = _SHM_DIR) -> tuple[int, int]:
    """unlink published or staging cache SHM files whose owner flock(LOCK_SH) is gone"""
    try:
        entries = list(os.scandir(shm_dir))
    except OSError:
        return 0, 0
    removed = freed = 0
    for entry in entries:
        expected_ino, is_temp = _parse_shm_name(entry.name)
        if expected_ino is None and not is_temp:
            continue
        fd = -1
        try:
            fd = os.open(entry.path, os.O_RDONLY | _O_NOFOLLOW)
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or (
                expected_ino and st.st_ino != expected_ino
            ):
                continue
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # confirm directory entry still points to this locked inode before unlink
            if is_temp and os.lstat(entry.path).st_ino != st.st_ino:
                continue
            os.unlink(entry.path)
            removed, freed = removed + 1, freed + st.st_size
        except FileNotFoundError:
            continue
        except OSError as exc:
            if exc.errno not in (_E.EAGAIN, _E.EWOULDBLOCK):
                logger.warning("reclaim_stale_cached_shm: %s: %s", entry.name, exc)
        finally:
            if fd >= 0:
                os.close(fd)
    if removed:
        logger.info(
            "reclaim_stale_cached_shm: %d segs, %.1f MiB", removed, freed / (1 << 20)
        )
    return removed, freed


@dataclass(slots=True)
class CachedShmFeatureRef:
    """compact wire handle referencing a sender-owned read-only /dev/shm feature"""

    sender_id: str
    cache_key: bytes
    shm_name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    precomputed_hash: Optional[int]
    entry_seq: int
    min_live_seq: int

    def __post_init__(self) -> None:
        self.shape = tuple(int(d) for d in self.shape)
        self.entry_seq, self.min_live_seq = int(self.entry_seq), int(self.min_live_seq)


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
        self._name, self._lock, self._retry_at = name, threading.Lock(), 0.0
        self._queue: Optional[queue.SimpleQueue] = None
        self._thread: Optional[threading.Thread] = None

    def _run_job(self, job: _RemovalJob) -> None:
        on_before, on_done = job.on_before_unlink, job.on_done
        # detach callbacks early so captured tensor refs never outlive on_done
        job.on_before_unlink = job.on_done = None
        try:
            if on_before is not None:
                try:
                    on_before()
                except Exception as exc:
                    logger.warning(
                        "SHM pre-unlink callback failed for %s: %s: %s",
                        job.shm_path,
                        type(exc).__name__,
                        str(exc),
                    )
            on_before = None
            if job.shm_path is not None:
                try:
                    os.unlink(job.shm_path)
                except OSError as exc:
                    if exc.errno != _E.ENOENT:
                        logger.warning("Failed to unlink %s: %s", job.shm_path, exc)
            if job.tracker_name is not None:
                _unregister_shm(job.tracker_name)
        finally:
            # never call mapping.close() under torch.frombuffer views
            on_before = job.tensor = job.mapping = None
            if on_done is not None:
                try:
                    on_done()
                except Exception as exc:
                    logger.warning(
                        "SHM post-unlink callback failed for %s: %s: %s",
                        job.shm_path,
                        type(exc).__name__,
                        str(exc),
                    )

    def _worker_loop(self, q: queue.SimpleQueue) -> None:
        while (item := q.get()) is not None:
            try:
                item.set() if isinstance(item, threading.Event) else self._run_job(item)
            except Exception as exc:
                logger.error(
                    "Unhandled error in SHM remover %s: %s: %s",
                    self._name,
                    type(exc).__name__,
                    str(exc),
                )
            finally:
                item = None  # drop job before blocking in q.get()

    def _ensure_thread(self) -> Optional[queue.SimpleQueue]:
        with self._lock:
            if self._queue and self._thread and self._thread.is_alive():
                return self._queue
            if (now := time.monotonic()) < self._retry_at:
                return None
            q: queue.SimpleQueue = queue.SimpleQueue()
            t = threading.Thread(
                target=self._worker_loop, args=(q,), name=self._name, daemon=True
            )
            try:
                t.start()
            except RuntimeError:
                self._retry_at = now + _TRANSIENT_RETRY_S
                print_warning_once("Cached SHM remover failed; using inline cleanup.")
                return None
            self._queue, self._thread = q, t
            return q

    def submit(self, job: _RemovalJob, *, inline: bool = False) -> None:
        q = None if inline else self._ensure_thread()
        self._run_job(job) if q is None else q.put(job)

    def drain(self, timeout_s: float = 5.0) -> None:
        with self._lock:
            q, t = self._queue, self._thread
        if q and t and t.is_alive():
            done = threading.Event()
            q.put(done)
            done.wait(timeout=timeout_s)


class SharedShmBudgetLease:
    """refcounted wrapper sharing one ShmBudgetLease across concurrent cache hits"""

    __slots__ = ("_lock", "_lease", "_refs")

    def __init__(self, lease: Any) -> None:
        self._lock, self._lease, self._refs = threading.Lock(), lease, 1

    def try_acquire(self) -> Optional[SharedShmBudgetLeaseHandle]:
        with self._lock:
            if self._refs <= 0 or self._lease is None:
                return None
            self._refs += 1
        return SharedShmBudgetLeaseHandle(self)

    def _release_one(self, *, threadsafe: bool) -> None:
        to_release: Any = None
        with self._lock:
            if self._refs > 0:
                self._refs -= 1
                if self._refs == 0:
                    to_release, self._lease = self._lease, None
        if to_release is not None:
            to_release.release(threadsafe=threadsafe)


class SharedShmBudgetLeaseHandle:
    """idempotent per-request handle on a SharedShmBudgetLease"""

    __slots__ = ("_shared",)

    def __init__(self, shared: SharedShmBudgetLease) -> None:
        self._shared: Optional[SharedShmBudgetLease] = shared

    def release(self, *, threadsafe: bool = False) -> None:
        shared, self._shared = self._shared, None
        if shared is not None:
            shared._release_one(threadsafe=threadsafe)

    def __del__(self) -> None:
        self.release(threadsafe=True)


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
    budget_lease: Optional[SharedShmBudgetLease] = None


@dataclass(slots=True)
class _WrapCtx:
    precomputed_hash: Optional[int]
    leases: list[ShmCacheLease]
    expected_gen: Optional[int]
    budget_lease: Any
    budget_handles: Optional[list[SharedShmBudgetLeaseHandle]]


class ShmCacheLease:
    """in-flight pin keeping a cached segment named until scheduler opens it"""

    __slots__ = ("_cache", "_entry")

    def __init__(self, cache: ShmFeatureSenderCache, entry: _SenderEntry) -> None:
        self._cache: Optional[ShmFeatureSenderCache] = cache
        self._entry: Optional[_SenderEntry] = entry

    def release(self) -> None:
        cache, entry = self._cache, self._entry
        self._cache = self._entry = None
        if cache is not None and entry is not None:
            cache._release_entry_pin(entry)

    def __del__(self) -> None:
        self.release()


class _StatvfsProbe:
    """statvfs probe with permanent vs transient errno retry split"""

    def __init__(self, shm_dir: str) -> None:
        self._shm_dir, self._lock = shm_dir, threading.Lock()
        self._permanent_failure, self._retry_at = False, 0.0

    def total_and_available_bytes(self) -> tuple[int, int]:
        with self._lock:
            if self._permanent_failure or time.monotonic() < self._retry_at:
                return 0, 0
        try:
            st = os.statvfs(self._shm_dir)
            fr = int(st.f_frsize)
            return int(st.f_blocks) * fr, int(st.f_bavail) * fr
        except OSError as exc:
            with self._lock:
                if exc.errno in _PERMANENT_ERRNOS:
                    self._permanent_failure = True
                else:
                    self._retry_at = time.monotonic() + _TRANSIENT_RETRY_S
            return 0, 0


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
        min_tensor_bytes: int = 64 << 10,
        max_entries: Optional[int] = None,
        max_seen: int = 8192,
        async_remove: bool = True,
        run_startup_reclaim: bool = True,
    ) -> None:
        if max_budget_bytes < 0 or admission not in CACHE_ADMISSION_POLICIES:
            raise ValueError(
                f"invalid budget/admission: {max_budget_bytes}, {admission!r}"
            )
        self.sender_id = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self.admission, self.shm_dir = admission, shm_dir
        self.min_tensor_bytes = max(1, int(min_tensor_bytes))
        self._worker_num = max(1, int(tokenizer_worker_num))
        self._requested_budget = int(max_budget_bytes)
        self._preprocess_cache, self._async_remove = preprocess_cache, async_remove
        self._max_seen = max(1, int(max_seen))
        fd_cap = _soft_fd_entry_cap() // self._worker_num
        self.max_entries = min(int(max_entries), fd_cap) if max_entries else fd_cap
        self._lock = threading.Lock()
        self._entries: OrderedDict[bytes, _SenderEntry] = OrderedDict()
        self._seen: OrderedDict[bytes, None] = OrderedDict()
        self._deferred_unlink: dict[str, _SenderEntry] = {}
        self._live_names: set[str] = set()
        self._live_bytes = self._pinned_bytes = self._reserved_bytes = 0
        self._pending_removal_bytes = self._reserved_entries = 0
        self._pending_removal_entries = self._seq = self._generation = 0
        self._statvfs, self._probe_ok = _StatvfsProbe(shm_dir), None
        self._probe_permanent_fail = self._use_tmpfile = self._closed = False
        self._probe_retry_at = 0.0
        self._remover = _ShmRemover(name="mm-shm-sender-remover")
        self.hits = self.promotions = self.misses = self.evictions = 0
        self.skips_over_budget = 0
        if run_startup_reclaim and self._requested_budget > 0 and self.max_entries > 0:
            reclaim_stale_cached_shm(self.shm_dir)
            self._probe_shm_capabilities()

    @property
    def enabled(self) -> bool:
        return (
            not self._closed
            and self._requested_budget > 0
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
        cap = (total_shm // _DEV_SHM_BUDGET_DIVISOR) // self._worker_num
        res = min(64 << 20, total_shm // 8)
        return min(self._requested_budget, cap), avail_shm, res

    def _record_os_error_locked(self, exc: OSError) -> None:
        if exc.errno in _PERMANENT_ERRNOS:
            self._probe_permanent_fail = True
        else:
            self._probe_retry_at = time.monotonic() + _TRANSIENT_RETRY_S

    def _probe_shm_capabilities(self) -> bool:
        """probe /dev/shm file creation, flock(LOCK_SH), and read-only mmap"""
        with self._lock:
            if self._probe_permanent_fail or time.monotonic() < self._probe_retry_at:
                return False
            if self._probe_ok is True:
                return True

        # prefer O_TMPFILE + /proc/self/fd linkat; fall back to hidden staging file
        can_tmp = (
            sys.platform == "linux"
            and bool(_O_TMPFILE)
            and os.path.isdir("/proc/self/fd")
        )
        last_exc: Optional[OSError] = None
        for use_tmp in (True, False) if can_tmp else (False,):
            fd, tmp, tmp_tr, probe = -1, None, None, None
            try:
                fd, tmp, tmp_tr = _open_and_alloc_shm_fd(self.shm_dir, 16, use_tmp)
                os.pwrite(fd, b"\x00" * 16, 0)
                ino = os.fstat(fd).st_ino
                pname = f"{_CACHE_SHM_PREFIX}{ino}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
                probe = os.path.join(self.shm_dir, pname)
                _link_fd_or_tmp(fd, tmp, probe)
                mmap.mmap(fd, 16, access=mmap.ACCESS_READ).close()
                with self._lock:
                    self._probe_ok, self._use_tmpfile = True, use_tmp
                return True
            except OSError as exc:
                last_exc = exc
                if not (use_tmp and exc.errno in _TMPFILE_FALLBACK_ERRNOS):
                    break
            finally:
                _cleanup_shm(probe)
                _cleanup_shm(tmp, tmp_tr)
                if fd >= 0:
                    os.close(fd)

        assert last_exc is not None
        with self._lock:
            self._record_os_error_locked(last_exc)
        logger.warning("Paired SHM probe failed on %s (%s).", self.shm_dir, last_exc)
        return False

    def _has_room_locked(self, nb: int, max_b: int) -> bool:
        used = self._live_bytes + self._reserved_bytes + self._pending_removal_bytes
        cnt = (
            len(self._entries)
            + len(self._deferred_unlink)
            + self._reserved_entries
            + self._pending_removal_entries
        )
        return used + nb <= max_b and cnt < self.max_entries

    def _mark_pending_locked(self, nb: int, *, from_live: bool) -> None:
        if from_live:
            self._live_bytes -= nb
        self._pending_removal_bytes += nb
        self._pending_removal_entries += 1

    def _any_seen_locked(self, keys: Sequence[bytes], *extra) -> bool:
        sh: set[bytes] = set()
        return any(
            k in self._entries
            or k in self._seen
            or any(k in s for s in extra)
            or (k in sh or sh.add(k))
            for k in keys
        )

    def plan_bytes(
        self,
        items: Sequence[
            tuple[Optional[bytes], int] | tuple[Optional[bytes], int, float]
        ],
        *,
        expected_generation: Optional[int] = None,
        assumed_promoted: Optional[dict[bytes, int]] = None,
        assumed_seen: Optional[set[bytes]] = None,
    ) -> int:
        """estimate new /dev/shm bytes needed for one request without mutating state"""
        if not items or not self.enabled:
            return sum(item[1] for item in items)
        min_b, eg = self.min_tensor_bytes, expected_generation
        with self._lock:
            if eg is not None and eg != self._generation:
                return sum(item[1] for item in items)
            cands = [
                item[0] for item in items if item[0] is not None and item[1] >= min_b
            ]
            live, uniq = {k for k in cands if k in self._entries}, set(cands)
            dedup, pinned = False, 0
            need_dedup = assumed_promoted is not None or len(cands) > len(uniq)
            if len(live) < len(uniq) and self._probe_ok is not False and need_dedup:
                if self.admission == ADMIT_ALL or self._any_seen_locked(
                    cands, assumed_promoted or (), assumed_seen or ()
                ):
                    dedup, pinned = True, self._reserved_bytes + self._pinned_bytes
        prom = assumed_promoted if assumed_promoted is not None else {}
        pb = sum(prom.values()) if dedup else 0
        max_b, avail, res = (
            self._effective_max_bytes_and_avail() if dedup else (0, 0, 0)
        )
        total = 0
        for item in items:
            key, nb = item[0], item[1]
            frac = item[2] if len(item) > 2 else 1.0
            if key is None or nb < min_b:
                total += nb
            elif key not in live and key not in prom:
                total += nb
                entry_limit = max_b if frac >= 1.0 else int(max_b * frac)
                if (
                    dedup
                    and nb <= entry_limit
                    and pinned + pb + nb <= max_b
                    and avail >= nb + res
                ):
                    prom[key], pb = nb, pb + nb
                if assumed_seen is not None:
                    assumed_seen.add(key)
        return total

    def begin_request(
        self,
        candidate_keys: Sequence[bytes],
        *,
        expected_generation: Optional[int] = None,
    ) -> bool:
        """record request keys and decide whether uncached items may promote"""
        if not candidate_keys or not self.enabled:
            return False
        eg = expected_generation
        with self._lock:
            if eg is not None and eg != self._generation:
                return False
            if self.admission == ADMIT_ALL:
                return True
            seen_any = self._any_seen_locked(candidate_keys)
            for k in candidate_keys:
                self._seen[k] = None
                self._seen.move_to_end(k)
                if len(self._seen) > self._max_seen:
                    self._seen.popitem(last=False)
            return seen_any

    def _rebind_preprocess(
        self, src: torch.Tensor, shm_t: Optional[torch.Tensor], nb: int
    ) -> None:
        pc = self._preprocess_cache
        if pc and shm_t is not None and src is not shm_t and src.is_contiguous():
            if src.untyped_storage().nbytes() == nb:
                pc.replace_feature_tensor(src, shm_t)

    def _min_live_seq_locked(self) -> int:
        oldest = next(iter(self._entries.values())).seq if self._entries else None
        for d in self._deferred_unlink.values():
            oldest = d.seq if oldest is None or d.seq < oldest else oldest
        return self._seq + 1 if oldest is None else oldest

    def refresh_ref_seq(self, ref: CachedShmFeatureRef) -> None:
        """re-stamp a pinned ref's sequence metadata right before dispatch"""
        with self._lock:
            e = self._entries.get(ref.cache_key)
            if e is None or e.shm_name != ref.shm_name:
                return
            self._seq += 1
            e.seq = ref.entry_seq = self._seq
            self._entries.move_to_end(e.cache_key)
            ref.min_live_seq = self._min_live_seq_locked()

    def _build_ref_locked(
        self, e: _SenderEntry, ctx: _WrapCtx, *, join_budget: bool = True
    ) -> CachedShmFeatureRef:
        self._seq += 1
        e.seq = self._seq
        self._entries.move_to_end(e.cache_key)
        if e.in_flight_refs == 0:
            self._pinned_bytes += e.nbytes
        e.in_flight_refs += 1
        ctx.leases.append(ShmCacheLease(self, e))
        if join_budget and ctx.budget_handles is not None and e.budget_lease:
            if (h := e.budget_lease.try_acquire()) is not None:
                ctx.budget_handles.append(h)
            else:
                e.budget_lease = None
        ms = self._min_live_seq_locked()
        args = (self.sender_id, e.cache_key, e.shm_name, e.shape, e.dtype)
        return CachedShmFeatureRef(*args, ctx.precomputed_hash, e.seq, ms)

    def _reserve_slot(
        self, key: bytes, nb: int, max_b: int, ctx: _WrapCtx
    ) -> tuple[Optional[CachedShmFeatureRef], Optional[torch.Tensor], Optional[int]]:
        """evict unpinned LRU entries and reserve (nb, 1 slot)"""
        for attempt in (0, 1):
            evicted, gen = [], None
            with self._lock:
                eg = ctx.expected_gen
                if eg is not None and eg != self._generation:
                    return None, None, None
                if attempt == 0 and (ex := self._entries.get(key)) is not None:
                    self.hits += 1
                    return self._build_ref_locked(ex, ctx), ex.tensor, None
                if attempt == 0:
                    evicted = self._evict_unpinned_locked(
                        max_b - nb, self.max_entries - 1
                    )
                can_res = attempt == 1 or self._async_remove
                if can_res and self._has_room_locked(nb, max_b):
                    self._reserved_bytes += nb
                    self._reserved_entries += 1
                    gen = self._generation
                elif attempt == 1:
                    self.skips_over_budget += 1
                    return None, None, None
            for v in evicted:
                self._enqueue_removal(v)
            if gen is not None:
                return None, None, gen
        return None, None, None

    def _commit_segment(
        self,
        created: _SenderEntry,
        src: torch.Tensor,
        gen: int,
        max_b: int,
        ctx: _WrapCtx,
    ) -> Optional[CachedShmFeatureRef]:
        """publish a created segment into LRU and trim proactive async headroom"""
        nb, discard, ref, bound_t = created.nbytes, True, None, None
        headroom_evictions: list[_SenderEntry] = []
        with self._lock:
            self._reserved_bytes -= nb
            self._reserved_entries -= 1
            stale = self._closed or gen != self._generation
            ex = None if stale else self._entries.get(created.cache_key)
            under = ctx.budget_lease is not None and ctx.budget_lease.nbytes < nb
            if ex is not None:
                self.hits, bound_t = self.hits + 1, ex.tensor
                ref = self._build_ref_locked(ex, ctx)
            elif not stale and not under:
                discard = False
                if ctx.budget_lease is not None:
                    assert ctx.budget_handles is not None
                    shared = SharedShmBudgetLease(ctx.budget_lease.split(nb))
                    created.budget_lease = shared
                    ctx.budget_handles.append(SharedShmBudgetLeaseHandle(shared))
                self._entries[created.cache_key] = created
                self._live_bytes += nb
                self.promotions += 1
                bound_t = created.tensor
                # promoter already owns the initial SharedShmBudgetLease ref above
                ref = self._build_ref_locked(created, ctx, join_budget=False)
                if self._async_remove and max_b >= 4 * nb:
                    hr = max(nb, min(128 << 20, max_b // 16))
                    if self._live_bytes + self._reserved_bytes > max_b - hr:
                        headroom_evictions = self._evict_unpinned_locked(
                            max_b - hr, max(1, self.max_entries - 2)
                        )
            if discard:
                self._mark_pending_locked(nb, from_live=False)
        if discard:
            self._enqueue_removal(created, demote=False)
        else:
            for v in headroom_evictions:
                self._enqueue_removal(v)
        if ref is not None:
            self._rebind_preprocess(src, bound_t, nb)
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
        budget_lease: Any = None,
        budget_handles: Optional[list[SharedShmBudgetLeaseHandle]] = None,
        max_entry_fraction: float = 1.0,
    ) -> Optional[CachedShmFeatureRef]:
        """return a CachedShmFeatureRef on hit or promotion, else None for main path"""
        if not self.enabled or not tensor.is_cpu:
            return None
        nb = tensor.numel() * tensor.element_size()
        if nb < self.min_tensor_bytes:
            return None
        ctx = _WrapCtx(
            precomputed_hash, leases, expected_generation, budget_lease, budget_handles
        )

        # 1. fast path: already cached in /dev/shm (0 bytes written, 0 syscalls)
        hit_ref = hit_t = None
        with self._lock:
            if ctx.expected_gen is not None and ctx.expected_gen != self._generation:
                return None
            if (ex := self._entries.get(cache_key)) is not None:
                self.hits += 1
                hit_ref, hit_t = self._build_ref_locked(ex, ctx), ex.tensor
            elif not admit_new:
                self.misses += 1
                return None
        if hit_ref is None:
            if (
                budget_lease is not None and budget_lease.nbytes < nb
            ) or not self._probe_shm_capabilities():
                return None
            # 2. check budget and reserve byte + fd headroom
            max_b, avail, res = self._effective_max_bytes_and_avail()
            entry_limit = (
                max_b if max_entry_fraction >= 1.0 else int(max_b * max_entry_fraction)
            )
            if max_b <= 0 or nb > entry_limit or avail < nb + res:
                with self._lock:
                    self.skips_over_budget += 1
                return None
            hit_ref, hit_t, gen = self._reserve_slot(cache_key, nb, max_b, ctx)
        if hit_ref is not None:
            self._rebind_preprocess(tensor, hit_t, nb)
            return hit_ref
        if gen is None:
            return None

        # 3. create the read-only /dev/shm file outside the lock and commit
        try:
            created = self._create_segment(cache_key, tensor, nb)
        except BaseException as exc:
            with self._lock:
                self._reserved_bytes -= nb
                self._reserved_entries -= 1
                if isinstance(exc, OSError):
                    self._record_os_error_locked(exc)
            if isinstance(exc, OSError):
                print_warning_once(
                    f"SHM feature cache promotion failed ({exc}); using standard SHM."
                )
                return None
            raise
        return self._commit_segment(created, tensor, gen, max_b, ctx)

    def _evict_unpinned_locked(
        self, target_b: int, target_n: int
    ) -> list[_SenderEntry]:
        evicted: list[_SenderEntry] = []
        while self._entries:
            cur_n = len(self._entries) + len(self._deferred_unlink)
            cur_b = self._live_bytes + self._reserved_bytes
            if cur_b <= target_b and cur_n + self._reserved_entries <= target_n:
                break
            vkey = next(
                (k for k, e in self._entries.items() if e.in_flight_refs == 0), None
            )
            if vkey is None:
                break
            v = self._entries.pop(vkey)
            self._mark_pending_locked(v.nbytes, from_live=True)
            self.evictions += 1
            evicted.append(v)
        return evicted

    def _link_unique_name(
        self, fd: int, ino: int, tmp: Optional[str]
    ) -> tuple[str, str, str]:
        resource_tracker.ensure_running()
        pid = os.getpid()
        for _ in range(_NAME_DRAW_ATTEMPTS):
            name = f"{_CACHE_SHM_PREFIX}{ino}_{pid}_{uuid.uuid4().hex[:8]}"
            with self._lock:
                if name in self._live_names:
                    continue
                self._live_names.add(name)
            path, tr = os.path.join(self.shm_dir, name), f"/{name}"
            resource_tracker.register(tr, "shared_memory")
            try:
                _link_fd_or_tmp(fd, tmp, path)
                return name, path, tr
            except BaseException as exc:
                _unregister_shm(tr)
                with self._lock:
                    self._live_names.discard(name)
                if not isinstance(exc, FileExistsError):
                    raise
        raise OSError(_E.EEXIST, "Failed to link unique cached SHM name")

    def _create_segment(
        self, key: bytes, tensor: torch.Tensor, nb: int
    ) -> _SenderEntry:
        """allocate, flock(LOCK_SH), populate, name with inode, and map read-only"""
        src = tensor if tensor.is_contiguous() else tensor.contiguous()
        shape, dtype = tuple(int(d) for d in src.shape), src.dtype
        fd, tmp, tmp_tr = _open_and_alloc_shm_fd(self.shm_dir, nb, self._use_tmpfile)
        name = path = tr = mapping = None
        try:
            _write_tensor_pwrite(fd, src)
            # map read-only before closing fd: mmap dups fd and keeps LOCK_SH
            mapping = mmap.mmap(fd, nb, access=mmap.ACCESS_READ)
            name, path, tr = self._link_unique_name(fd, os.fstat(fd).st_ino, tmp)
            os.close(fd)
            fd = -1
            shm_t = _readonly_tensor_from_mmap(mapping, shape, dtype)
            return _SenderEntry(
                key, name, path, tr, nb, shape, dtype, mapping, shm_t, 0
            )
        except BaseException:
            _cleanup_shm(path, tr)
            if name is not None:
                with self._lock:
                    self._live_names.discard(name)
            if mapping is not None:
                mapping.close()
            if fd >= 0:
                os.close(fd)
            raise
        finally:
            _cleanup_shm(tmp, tmp_tr)

    def _enqueue_removal(
        self, e: _SenderEntry, *, demote: bool = True, inline: bool = False
    ) -> None:
        pc = self._preprocess_cache if demote else None
        shm_t, name, nb = e.tensor, e.shm_name, e.nbytes
        before: Optional[Callable[[], None]] = None
        if pc is not None and shm_t is not None:

            def before() -> None:
                try:
                    pc.demote_feature_tensor(shm_t)
                except Exception:
                    try:
                        if hasattr(pc, "evict_feature_tensor"):
                            pc.evict_feature_tensor(shm_t)
                    except Exception as evict_exc:
                        logger.warning(
                            "Failed to evict SHM-backed preprocess cache entry after demotion failure: %s: %s",
                            type(evict_exc).__name__,
                            str(evict_exc),
                        )
                    raise

        def on_done() -> None:
            with self._lock:
                self._live_names.discard(name)
                self._pending_removal_bytes -= nb
                self._pending_removal_entries -= 1

        job = _RemovalJob(e.shm_path, e.tracker_name, e.mapping, shm_t, before, on_done)
        e.tensor = e.mapping = None
        self._remover.submit(job, inline=inline or not self._async_remove)

    def _release_entry_pin(self, e: _SenderEntry) -> None:
        to_remove: Optional[_SenderEntry] = None
        with self._lock:
            if e.in_flight_refs > 0:
                e.in_flight_refs -= 1
                if e.in_flight_refs == 0:
                    self._pinned_bytes -= e.nbytes
            if e.in_flight_refs == 0 and e.deferred_unlink:
                if self._deferred_unlink.pop(e.shm_name, None) is e:
                    self._mark_pending_locked(e.nbytes, from_live=True)
                    to_remove = e
        if to_remove is not None:
            self._enqueue_removal(to_remove, demote=False)

    def _reset_entries(self, *, close: bool, inline: bool) -> None:
        immediate, deferred_paths = [], []

        def queue_drop(e: _SenderEntry) -> None:
            if e.in_flight_refs > 0:
                self._pinned_bytes -= e.nbytes
                e.in_flight_refs = 0
            self._mark_pending_locked(e.nbytes, from_live=True)
            immediate.append(e)

        with self._lock:
            if close and self._closed:
                return
            self._closed = self._closed or close
            self._seq += 0 if close else 1
            self._generation += 1
            self._seen.clear()
            while self._entries:
                _, e = self._entries.popitem(last=False)
                if not close and e.in_flight_refs > 0:
                    e.deferred_unlink = True
                    self._deferred_unlink[e.shm_name] = e
                    deferred_paths.append(e.shm_path)
                else:
                    queue_drop(e)
            while close and self._deferred_unlink:
                queue_drop(self._deferred_unlink.popitem()[1])
        # drop owner write bit so late receiver opens read without re-caching
        for path in deferred_paths:
            try:
                os.chmod(path, 0o400)
            except OSError:
                pass
        for e in immediate:
            self._enqueue_removal(e, demote=False, inline=inline)
        if inline:
            self._remover.drain()

    def clear(self, *, drain: bool = False) -> None:
        self._reset_entries(close=False, inline=drain)

    def shutdown(self) -> None:
        self._reset_entries(close=True, inline=True)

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
        self.shm_dir, self._async_remove = shm_dir, async_remove
        self._explicit_max_bytes, self._explicit_max_entries = max_bytes, max_entries
        self._statvfs, self._lock = _StatvfsProbe(shm_dir), threading.Lock()
        self._entries: OrderedDict[tuple[str, bytes], _ReceiverEntry] = OrderedDict()
        self._by_sender: dict[str, OrderedDict[bytes, _ReceiverEntry]] = {}
        self._sender_min_live_seq: dict[str, int] = {}
        self._sender_max_seq: dict[str, int] = {}
        # per-sender unordered watermark and clear floor; both clear once pruned past
        self._sender_unordered_until: dict[str, int] = {}
        self._cleared_floor: dict[str, int] = {}
        self._current_bytes = self.hits = self.misses = self.evictions = self.pruned = 0
        self._remover = _ShmRemover(name="mm-shm-receiver-remover")

    def _effective_limits(self) -> tuple[int, int]:
        fd_cap, em = _soft_fd_entry_cap(), self._explicit_max_entries
        max_n = min(em, fd_cap) if em is not None else fd_cap
        if self._explicit_max_bytes is not None:
            return max(0, self._explicit_max_bytes), max_n
        total_shm = self._statvfs.total_and_available_bytes()[0]
        if total_shm <= 0:
            return 0, max_n
        cap, ctx = total_shm // _DEV_SHM_BUDGET_DIVISOR, get_context()
        if ctx.is_config_namespace_published("mm"):
            if mb := get_mm().mm_preprocess_cache_size_mb:
                cap = min(cap, int(mb) << 20)
        if ctx.is_config_namespace_published("parallel"):
            cap //= max(1, int(get_parallel().num_dp_ranks))
        return cap, max_n

    def _record_seq_locked(self, sid: str, seq: int) -> None:
        max_s = self._sender_max_seq.get(sid, 0)
        if seq < max_s:
            self._sender_unordered_until[sid] = max(
                self._sender_unordered_until.get(sid, 0), max_s
            )
        else:
            self._sender_max_seq[sid] = seq

    def _drop_entries(
        self, dropped: Sequence[_ReceiverEntry], *, inline: bool = False
    ) -> None:
        for e in dropped:
            job = _RemovalJob(None, None, e.mapping, e.tensor)
            e.tensor = e.mapping = None
            self._remover.submit(job, inline=inline or not self._async_remove)

    def resolve(
        self,
        ref: CachedShmFeatureRef,
        *,
        protected_keys: Optional[set[tuple[str, bytes]]] = None,
    ) -> torch.Tensor:
        """return a read-only tensor view for ref, opening /dev/shm only on miss"""
        expected_ino, _ = _parse_shm_name(ref.shm_name)
        if expected_ino is None:
            raise ValueError(f"Invalid cached SHM feature name: {ref.shm_name!r}")
        nb = math.prod(ref.shape) * ref.dtype.itemsize
        if nb <= 0:
            raise ValueError("Cached SHM feature must not be empty")

        sid, ckey = ref.sender_id, ref.cache_key
        fkey, prot = (sid, ckey), protected_keys or {(sid, ckey)}

        # 1. fast path: already mapped on this scheduler rank
        cached, dropped = None, []
        with self._lock:
            min_s = max(self._sender_min_live_seq.get(sid, 0), ref.min_live_seq)
            self._sender_min_live_seq[sid] = min_s
            ex = self._entries.get(fkey)
            if ex is not None and ex.shm_name == ref.shm_name:
                self.hits += 1
                self._record_seq_locked(sid, ref.entry_seq)
                ex.seq = max(ex.seq, ref.entry_seq)
                self._entries.move_to_end(fkey)
                if (smap := self._by_sender.get(sid)) is not None and ckey in smap:
                    smap.move_to_end(ckey)
                cached, dropped = ex.tensor, self._prune_sender_locked(sid, min_s, prot)
        if cached is not None:
            self._drop_entries(dropped)
            return cached

        # 2. receiver miss: open/mmap once and cache if still live and within rank budget
        mapping, tensor, cacheable = self._open_readonly(ref, expected_ino, nb)
        max_b, max_n = self._effective_limits() if cacheable else (0, 0)
        ent = _ReceiverEntry(
            sid, ckey, ref.shm_name, nb, mapping, tensor, ref.entry_seq
        )
        with self._lock:
            self.misses += 1
            min_s = self._sender_min_live_seq.get(sid, ref.min_live_seq)
            dropped = self._prune_sender_locked(sid, min_s, prot)
            if (old := self._entries.pop(fkey, None)) is not None:
                self._remove_entry_locked(old, dropped)
            floor = self._cleared_floor.get(sid, 0)
            if floor and ref.min_live_seq > floor:
                floor = self._cleared_floor.pop(sid) and 0
            if cacheable and ref.entry_seq > floor and max_b >= nb and max_n > 0:
                while self._entries and (
                    self._current_bytes + nb > max_b or len(self._entries) >= max_n
                ):
                    vkey = next((k for k in self._entries if k not in prot), None)
                    if vkey is None:
                        break
                    self._remove_entry_locked(self._entries.pop(vkey), dropped)
                    self.evictions += 1
                if self._current_bytes + nb <= max_b and len(self._entries) < max_n:
                    self._record_seq_locked(sid, ref.entry_seq)
                    self._entries[fkey] = ent
                    self._by_sender.setdefault(sid, OrderedDict())[ckey] = ent
                    self._current_bytes += nb
        self._drop_entries(dropped)
        return tensor

    def _open_readonly(
        self, ref: CachedShmFeatureRef, expected_ino: int, nb: int
    ) -> tuple[mmap.mmap, torch.Tensor, bool]:
        fd = os.open(
            os.path.join(self.shm_dir, ref.shm_name), os.O_RDONLY | _O_NOFOLLOW
        )
        mapping: Optional[mmap.mmap] = None
        try:
            st = os.fstat(fd)
            if (
                not stat.S_ISREG(st.st_mode)
                or st.st_ino != expected_ino
                or st.st_size < nb
            ):
                raise RuntimeError(f"Invalid cached SHM {ref.shm_name!r}")
            mapping = mmap.mmap(fd, nb, access=mmap.ACCESS_READ)
            t = _readonly_tensor_from_mmap(mapping, ref.shape, ref.dtype)
            if nb >= MIN_STAGED_H2D_BYTES:
                track_shm_mapping(tensor=t, mapping=mapping)
            return mapping, t, bool(st.st_mode & stat.S_IWUSR)
        except BaseException:
            if mapping is not None:
                mapping.close()
            raise
        finally:
            os.close(fd)

    def _remove_entry_locked(
        self, e: _ReceiverEntry, dropped: list[_ReceiverEntry]
    ) -> None:
        self._current_bytes -= e.nbytes
        dropped.append(e)
        smap = self._by_sender.get(e.sender_id)
        if smap is not None and smap.get(e.cache_key) is e:
            del smap[e.cache_key]
            if not smap:
                del self._by_sender[e.sender_id]
                self._sender_unordered_until.pop(e.sender_id, None)

    def _prune_sender_locked(
        self, sid: str, min_live_seq: int, prot: set[tuple[str, bytes]]
    ) -> list[_ReceiverEntry]:
        smap = self._by_sender.get(sid)
        if not smap:
            return []
        unord = self._sender_unordered_until.get(sid)
        stale, has_below = [], False
        for ckey, e in smap.items():
            if e.seq < min_live_seq and (sid, ckey) not in prot:
                stale.append(ckey)
            elif unord is None and e.seq >= min_live_seq:
                break
            elif unord is not None and e.seq <= unord:
                has_below = True
        dropped = []
        for ckey in stale:
            e = smap.pop(ckey)
            self._entries.pop((sid, ckey), None)
            self._current_bytes -= e.nbytes
            self.pruned += 1
            dropped.append(e)
        if not smap:
            del self._by_sender[sid]
            self._sender_unordered_until.pop(sid, None)
        elif unord is not None and not has_below:
            del self._sender_unordered_until[sid]
        return dropped

    def clear(self) -> None:
        """release all cached read-only mappings on /flush_cache"""
        with self._lock:
            dropped = list(self._entries.values())
            for sid in set(self._sender_max_seq) | set(self._sender_min_live_seq):
                self._cleared_floor[sid] = max(
                    self._cleared_floor.get(sid, 0),
                    self._sender_max_seq.get(sid, 0),
                    self._sender_min_live_seq.get(sid, 0),
                )
            for d in (self._entries, self._by_sender, self._sender_min_live_seq):
                d.clear()
            self._sender_max_seq.clear()
            self._sender_unordered_until.clear()
            self._current_bytes = 0
        self._drop_entries(dropped, inline=True)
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
    """create a paired /dev/shm sender cache when colocated SHM and preprocess cache are active"""
    if (
        sys.platform != "linux"
        or preprocess_cache is None
        or not preprocess_cache.enabled
        or determine_tensor_transport_mode() == "default"
    ):
        return None
    # /flush_cache clears only the handling tokenizer worker's preprocess cache
    srv, dis = get_serving(), get_disagg()
    if srv.skip_tokenizer_init or srv.tokenizer_worker_num != 1:
        return None
    if dis.encoder_only or dis.language_only:
        return None
    sender = ShmFeatureSenderCache(
        max_budget_bytes=preprocess_cache.max_size_bytes,
        admission=preprocess_cache.admission,
        tokenizer_worker_num=srv.tokenizer_worker_num,
        preprocess_cache=preprocess_cache,
        shm_dir=_SHM_DIR,
    )
    if not sender.enabled:
        return None
    # drain synchronously on clear so /dev/shm files are unlinked before /flush_cache returns
    preprocess_cache.register_clear_hook(lambda: sender.clear(drain=True))
    ref = weakref.ref(sender)
    atexit.register(lambda: (live := ref()) is not None and live.shutdown())
    max_b = sender._effective_max_bytes_and_avail()[0]
    msg = "Paired /dev/shm MM cache: %d MiB (max %d entries, admission=%r)."
    logger.info(msg, max_b >> 20, sender.max_entries, sender.admission)
    return sender


def _reset_after_fork() -> None:
    global _RECEIVER_CACHE
    _RECEIVER_CACHE = ShmFeatureReceiverCache()


if sys.platform == "linux":
    os.register_at_fork(after_in_child=_reset_after_fork)
