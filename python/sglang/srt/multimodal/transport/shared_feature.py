"""Send a cached multimodal feature to the scheduler without copying it again.

On the CPU transport every dispatch copies its features into a new POSIX
shared-memory segment, which the scheduler maps copy-on-write and unlinks. The
first cache hit of a feature is dispatched the same way, but the tokenizer keeps
the segment it wrote: once the request is sent, it links the file under a cache
name of its own, maps it read-only, and the cache holds that mapping in place of
its tensor. Each later dispatch hard-links the file under a new segment name, so
the scheduler opens, maps and unlinks it exactly like a segment written for that
request. A miss is sent as it was without sharing. The first hit only marks
its feature; keeping the file is left until after its request is sent.

Nothing writes the file after it is shared: the cache maps it read-only and
receivers map it copy-on-write. The kernel frees it only when the cache has
dropped the feature and every name is unlinked, so a reader never sees another
feature's bytes. The cache's name is registered with multiprocessing's resource
tracker, which unlinks it if this process is killed, as it does the names of
per-request segments. A crash that tears down the whole process tree kills the
tracker too. Each process therefore holds a shared lock on its files, which the
kernel drops when the process dies, and a process that shares features first
removes every cache file that no process holds. Locks work across containers
that share /dev/shm, where pids do not.

Shared features take at most half of /dev/shm, split across the processes that
share into it, and a quarter of this process's file descriptors. Beyond that the
cache keeps features in process memory and every hit copies them into a segment.
"""

import asyncio
import atexit
import errno
import fcntl
import functools
import math
import mmap
import os
import queue
import resource
import sys
import threading
import time
import warnings
import weakref
from multiprocessing import resource_tracker, shared_memory
from typing import Callable, Hashable, Optional

import torch

from sglang.srt.utils.log_utils import print_warning_once
from sglang.srt.utils.stale_shm_cleanup import make_shm_name

# The tmpfs mount where glibc's shm_open resolves segment names.
_SHM_DIR = "/dev/shm"
_CACHE_KIND = "mmcache"

# id(tensor) -> (the tensor, weakly; the name the cache keeps for its file)
_shared_files: dict[int, tuple[weakref.ref, str]] = {}
# id(tensor) -> (the tensor, weakly; its cache key; called with the key, it and its copy)
_offers: dict[int, tuple[weakref.ref, Hashable, Callable]] = {}
# How many processes share into /dev/shm, set at startup.
_processes = 1
# Set by the first offer. Until then no dispatch can link or keep a file, so
# dispatches skip the lookup.
in_use = False
# What shared_dispatch returns for a plain copy.
_COPY = (None, None)
_warnings_lock = threading.Lock()
# The /dev/shm pages and the files of the shared features this process holds.
_shared_bytes = 0
_shared_count = 0
# The cache names this process holds. Two files drawn under one name would
# share one resource-tracker entry, and dropping either would drop both.
_cache_names: set[str] = set()
_shared_lock = threading.Lock()


def share_on_dispatch(
    tensor: torch.Tensor,
    *,
    key: Hashable,
    on_shared: Callable[[Hashable, torch.Tensor, torch.Tensor], None],
) -> None:
    """Keep the segment that the next dispatch of a cached CPU tensor writes.

    Once that dispatch is sent, ``on_shared(key, tensor, shared)`` is called on
    the event loop with a read-only tensor over the kept file; dispatches of
    ``shared`` link the file instead of copying. A feature that could never be
    kept, because linking does not work or it alone passes this process's share
    of /dev/shm, is sent as a miss is. Nothing is kept either when the limits
    are full at dispatch or when the receiver unlinks the segment first; a later
    hit tries again. Writing to ``shared`` faults instead of reaching receivers.
    """
    global in_use
    tensor_id = id(tensor)
    if tensor_id in _shared_files or not _could_share(tensor.nbytes):
        return
    in_use = True
    _offers[tensor_id] = (
        weakref.ref(tensor, lambda _: _offers.pop(tensor_id, None)),
        key,
        on_shared,
    )


def _could_share(nbytes: int) -> bool:
    # Checks that a later hit cannot change, apart from a transient probe or statfs failure.
    return _linking_works() and nbytes <= _share_limit()


def prepare_feature_sharing(*, processes: int) -> None:
    """Run the one-time probe and sweep at startup rather than in the first request.

    ``processes`` processes share into /dev/shm, and each takes its part of the limit.
    """
    global _processes, _limit
    if processes != _processes:
        # The limit is this process's part of the share.
        _processes, _limit = processes, None
    if _linking_works():
        _remove_files_of_dead_processes()
        _file_remover()


def shared_dispatch(tensor: torch.Tensor) -> tuple[Optional[str], Optional[tuple]]:
    """How one dispatch of ``tensor`` uses shared memory, if at all.

    Returns ``(name, None)`` when ``tensor`` is a shared copy: ``name`` is a new
    segment name for its file, which the receiver unlinks as it does a segment
    written for the request. Returns ``(None, offer)`` when a cache hit asked to
    keep the segment this dispatch writes: pass ``offer`` with that segment's
    descriptor to ``keep_dispatched_segment``. Otherwise ``(None, None)``.
    """
    tensor_id = id(tensor)
    offer = _offers.pop(tensor_id, None)
    if offer is not None:
        return (None, offer) if offer[0]() is tensor else _COPY
    entry = _shared_files.get(tensor_id)
    if entry is None or entry[0]() is not tensor:
        return _COPY
    name = make_shm_name("mm")
    try:
        os.link(entry[1], name, src_dir_fd=_shm_dir_fd(), dst_dir_fd=_shm_dir_fd())
    except OSError:
        return _COPY
    resource_tracker.register(f"/{name}", "shared_memory")
    return name, None


def keep_dispatched_segment(fd: int, offer: tuple) -> None:
    """Keep a written segment once its request is sent; takes ``fd``."""
    tensor = offer[0]()
    charged = 0 if tensor is None else _whole_pages(tensor.nbytes)
    # Reserved before the descriptor waits for the loop, so a burst of first
    # hits cannot hold more descriptors than the file limit allows.
    if tensor is None or not _reserve(charged):
        os.close(fd)
        if tensor is not None:
            print_warning_once(
                "Cached multimodal features fill their share of /dev/shm or of "
                "file descriptors; further ones stay in process memory, and their "
                "cache hits copy them per request."
            )
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # Nothing sends this dispatch later, so keep the file now.
        _keep_segment(fd, offer, charged)
        return
    # The request goes out before the loop runs this.
    loop.call_soon(_keep_segment, fd, offer, charged)


def _keep_segment(fd: int, offer: tuple, charged: int) -> None:
    tensor_ref, key, on_shared = offer
    tensor = tensor_ref()
    try:
        if tensor is None:
            _release(charged)
            return
        shared = _share_file(
            fd, shape=tensor.shape, dtype=tensor.dtype, charged=charged
        )
    finally:
        os.close(fd)
    if shared is not None:
        on_shared(key, tensor, shared)


def _share_file(
    fd: int, *, shape: torch.Size, dtype: torch.dtype, charged: int
) -> Optional[torch.Tensor]:
    """Name a written segment for the cache and return a read-only tensor over it.

    Takes ``charged``, reserved with ``_reserve``; the tensor returns it when freed.
    """
    _remove_files_of_dead_processes()
    nbytes = math.prod(shape) * dtype.itemsize
    try:
        name, mapping = _name_and_map(fd, nbytes)
    except FileNotFoundError:
        # The receiver unlinked the segment first; a later hit tries again.
        _release(charged)
        return None
    except OSError as error:
        _release(charged)
        print_warning_once(
            f"Keeping cached multimodal features out of shared memory ({error}); "
            "cache hits copy them into a new segment per request."
        )
        return None
    # torch warns that it cannot mark the tensor read-only; the mapping is.
    # catch_warnings swaps process-wide filters, so threads take turns.
    with _warnings_lock, warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        shared = torch.frombuffer(mapping, dtype=dtype).reshape(shape)
    _shared_files[id(shared)] = (weakref.ref(shared), name)
    weakref.finalize(shared, _close_file, id(shared), name, charged, mapping)
    return shared


def _name_and_map(fd: int, nbytes: int) -> tuple[str, mmap.mmap]:
    """Link the file under a cache name and map it read-only."""
    # Taken before the file has a cache name. The mapping's duplicate of fd
    # keeps the lock until the mapping closes or this process dies.
    fcntl.flock(fd, fcntl.LOCK_SH)
    mapping = mmap.mmap(fd, nbytes, access=mmap.ACCESS_READ)
    try:
        return _name_file(fd), mapping
    except BaseException:
        mapping.close()
        raise


def _name_file(fd: int) -> str:
    """Link the file under a cache name of its own, registered with the tracker."""
    inode = os.fstat(fd).st_ino
    # Arbitrary: a random name rarely meets another process's file even once.
    for _ in range(4):
        name = _claim_cache_name(inode)
        try:
            # A file whose last name is unlinked cannot be linked again (linkat
            # fails with ENOENT), so the cache keeps a name of its own.
            _link(fd, name)
        except FileExistsError:
            # Another process's file that carries this pid.
            _release_cache_name(name)
            continue
        except BaseException:
            _release_cache_name(name)
            raise
        try:
            # Only once the name is this file's: the tracker removes names, not files.
            # A kill before this line leaves an unheld file for the next sweep.
            resource_tracker.register(f"/{name}", "shared_memory")
        except BaseException:
            os.unlink(name, dir_fd=_shm_dir_fd())
            _release_cache_name(name)
            raise
        return name
    raise FileExistsError("no free cache name in /dev/shm")


def _claim_cache_name(inode: int) -> str:
    # sgl_shm_mmcache_<inode>_<pid>_<rand>: while a file exists, no other file
    # on the mount has its inode number, so none can take its name.
    with _shared_lock:
        while (name := make_shm_name(f"{_CACHE_KIND}_{inode}")) in _cache_names:
            pass
        _cache_names.add(name)
    return name


def _release_cache_name(name: str) -> None:
    with _shared_lock:
        _cache_names.discard(name)


@functools.cache
def _remove_files_of_dead_processes() -> None:
    """Unlink cache files that no live process holds, left by a crashed process tree."""
    prefix = f"sgl_shm_{_CACHE_KIND}_"
    try:
        names = os.listdir(_SHM_DIR)
    except OSError:
        return
    for name in names:
        if name.startswith(prefix):
            _remove_if_unheld(name)


def _remove_if_unheld(name: str) -> None:
    try:
        fd = os.open(
            name,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            dir_fd=_shm_dir_fd(),
        )
    except OSError:
        return
    try:
        # Fails while any process, in any pid namespace, still holds the file.
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Another sweeper or a surviving resource tracker may remove the name
        # first; fd keeps the inode, so no new file can take the name meanwhile.
        os.unlink(name, dir_fd=_shm_dir_fd())
    except OSError:
        pass
    finally:
        os.close(fd)


def _reserve(nbytes: int) -> bool:
    # Counts only this process's shared files, not what /dev/shm holds now:
    # segments copied for features that could not be shared must not, by
    # filling /dev/shm, keep every later feature from being shared.
    global _shared_bytes, _shared_count
    with _shared_lock:
        if _shared_bytes + nbytes > _share_limit() or _shared_count >= _file_limit():
            return False
        _shared_bytes += nbytes
        _shared_count += 1
        return True


def _release(nbytes: int, *, name: Optional[str] = None) -> None:
    global _shared_bytes, _shared_count
    with _shared_lock:
        _shared_bytes -= nbytes
        _shared_count -= 1
        if name is not None:
            # Untracked by now: a name drawn again earlier would share the tracker entry.
            _cache_names.discard(name)


def _whole_pages(nbytes: int) -> int:
    # tmpfs allocates whole pages, so a small feature takes a page.
    return -(-nbytes // mmap.PAGESIZE) * mmap.PAGESIZE


def _share_limit() -> int:
    """This process's share of /dev/shm in bytes; 0 while its size is unknown."""
    global _limit, _statfs_again_at
    if _limit is not None:
        return _limit
    now = time.monotonic()
    if now < _statfs_again_at:
        return 0
    try:
        stats = os.statvfs(_SHM_DIR)
    except OSError as error:
        # A sandbox may deny statfs for good; then hits copy as on main.
        if error.errno in _TRANSIENT_ERRNOS:
            _statfs_again_at = now + _PROBE_RETRY_S
        else:
            _limit = 0
        print_warning_once(
            f"Cannot read the size of /dev/shm ({error.strerror}); cached multimodal "
            "features stay in process memory meanwhile, and their hits copy them "
            "per request."
        )
        return 0
    # Arbitrary: leave half of /dev/shm for per-request segments and other users such as NCCL.
    allowance = stats.f_blocks * stats.f_frsize // 2 // _processes
    # tmpfs charges whole pages; a partial page cannot fund another feature
    _limit = allowance - allowance % mmap.PAGESIZE
    return _limit


@functools.cache
def _file_limit() -> int:
    """How many shared features this process may hold: each keeps one descriptor."""
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY:
        return sys.maxsize
    # Arbitrary: leave three quarters for requests, media reads and sockets.
    return soft // 4


def _link(fd: int, name: str) -> None:
    # A directory descriptor makes os.link call linkat(AT_SYMLINK_FOLLOW), which
    # links the open file; plain link() would try to link the /proc symlink.
    os.link(f"/proc/self/fd/{fd}", name, dst_dir_fd=_shm_dir_fd(), follow_symlinks=True)


@functools.cache
def _shm_dir_fd() -> int:
    return os.open(_SHM_DIR, os.O_RDONLY | os.O_DIRECTORY)


def _close_file(key: int, name: str, nbytes: int, mapping: mmap.mmap) -> None:
    # Runs while the tensor is being freed, before its id can be reused.
    _shared_files.pop(key, None)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        files = None
    else:
        files = _file_remover()
    if files is None:
        # The tensor's storage unmaps the file once this returns.
        try:
            _remove_file(name)
        finally:
            _release(nbytes, name=name)
        return
    # The last unmap frees the file's pages, which takes up to milliseconds, and the
    # cache drops features on the event loop when a miss evicts them. Holding the
    # mapping leaves that unmap to the remover, unless a view of the tensor is alive.
    files.put((name, nbytes, mapping))


def _file_remover() -> Optional[queue.SimpleQueue]:
    """The remover thread's queue, or None while the thread cannot be started."""
    global _removals, _remover_again_at
    if _removals is not None:
        return _removals
    now = time.monotonic()
    if now < _remover_again_at:
        return None
    files: queue.SimpleQueue = queue.SimpleQueue()
    thread = threading.Thread(
        target=_remove_files,
        args=(files,),
        name="sglang-shm-feature-remover",
        daemon=True,
    )
    try:
        thread.start()
    except RuntimeError as error:
        # Such as a container at its thread limit.
        _remover_again_at = now + _PROBE_RETRY_S
        print_warning_once(
            f"Cannot start a thread to remove cached multimodal feature files "
            f"({error}); the event loop removes them meanwhile."
        )
        return None
    atexit.register(_drain, files, thread)
    _removals = files
    return files


def _remove_files(files: queue.SimpleQueue) -> None:
    while (item := files.get()) is not None:
        name, nbytes, mapping = item
        del item
        try:
            _remove_file(name)
        except Exception as error:
            print_warning_once(f"Removing a cached feature file failed: {error}")
        # Not close(): torch holds no buffer export, so a live view would lose its pages.
        del mapping
        # Only now, so files waiting here still count against the limits.
        _release(nbytes, name=name)


def _drain(files: queue.SimpleQueue, thread: threading.Thread) -> None:
    files.put(None)
    thread.join()


def _remove_file(name: str) -> None:
    try:
        os.unlink(name, dir_fd=_shm_dir_fd())
    except FileNotFoundError:
        pass
    # Server shutdown kills the tracker with the other children before the cache
    # frees its features; unregistering would start a tracker that never saw them.
    if resource_tracker._resource_tracker._check_alive():
        resource_tracker.unregister(f"/{name}", "shared_memory")


# The probe's answer once it succeeds or fails for good.
_linking: Optional[bool] = None
_probe_again_at = 0.0
# This process's share of /dev/shm once statfs answers; 0 once it fails for good.
_limit: Optional[int] = None
_statfs_again_at = 0.0
# The remover thread's queue once the thread runs.
_removals: Optional[queue.SimpleQueue] = None
_remover_again_at = 0.0
# Arbitrary: how long to wait before retrying the probe, statfs or the remover
# thread after a transient failure.
_PROBE_RETRY_S = 30.0
# Failed for lack of descriptors, inodes, space or memory, or on an I/O error, just then.
_TRANSIENT_ERRNOS = frozenset(
    {
        errno.EMFILE,
        errno.ENFILE,
        errno.ENOSPC,
        errno.EDQUOT,
        errno.ENOMEM,
        errno.EAGAIN,
        errno.EINTR,
        errno.EIO,
    }
)


def _linking_works() -> bool:
    """Whether a linked unnamed tmpfs file can be opened by its segment name."""
    global _linking, _probe_again_at
    if _linking is not None:
        return _linking
    now = time.monotonic()
    if now < _probe_again_at:
        return False
    try:
        _linking = _probe_linking()
    except OSError as error:
        if error.errno in _TRANSIENT_ERRNOS:
            _probe_again_at = now + _PROBE_RETRY_S
        else:
            _linking = False
        return False
    return _linking


def _probe_linking() -> bool:
    if (
        sys.platform != "linux"
        or not shared_memory._USE_POSIX
        or not os.path.isdir(_SHM_DIR)
    ):
        return False
    fd = os.open(_SHM_DIR, os.O_TMPFILE | os.O_RDWR, 0o600)
    try:
        name = make_shm_name("probe")
        _link(fd, name)
        try:
            os.close(shared_memory._posixshmem.shm_open(f"/{name}", os.O_RDONLY))
        finally:
            os.unlink(os.path.join(_SHM_DIR, name))
    finally:
        os.close(fd)
    return True
