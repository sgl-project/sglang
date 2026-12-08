"""Send a cached multimodal feature to the scheduler without copying it again.

On the CPU transport every dispatch copies its features into a new POSIX
shared-memory segment, which the scheduler maps copy-on-write and unlinks. A
feature retained by the preprocess cache is instead written once into a tmpfs
file that keeps a name of its own while the cache holds the feature. Each
dispatch hard-links that file under a new segment name, so the scheduler opens,
maps and unlinks it exactly like a segment written for that request.

Nothing writes the file after it is shared: the cache maps it read-only and
receivers map it copy-on-write. The kernel frees it only when the cache has
dropped the feature and every name is unlinked, so a reader never sees another
feature's bytes. The cache's name is registered with multiprocessing's resource
tracker, which unlinks it if this process is killed, as it does the names of
per-request segments. A crash that tears down the whole process tree kills the
tracker too. Each process therefore holds a shared lock on its files, which the
kernel drops when the process dies, and the first feature a later process
shares first removes every cache file that no process holds. Locks work across
containers that share /dev/shm, where pids do not.

Shared features take at most half of /dev/shm, split across the processes that
share into it, and a quarter of this process's file descriptors. Beyond that the
cache keeps features in process memory and a hit copies them into a segment as
before. A miss writes the file with the copy a per-request segment makes, on the
thread that makes it, so sharing a feature costs what sending it once did.
"""

import fcntl
import functools
import mmap
import os
import resource
import sys
import threading
import warnings
import weakref
from multiprocessing import resource_tracker, shared_memory
from typing import Optional

import torch

from sglang.srt.utils.log_utils import print_warning_once
from sglang.srt.utils.stale_shm_cleanup import make_shm_name

# The tmpfs mount where glibc's shm_open resolves segment names.
_SHM_DIR = "/dev/shm"
_CACHE_KIND = "mmcache"

# id(tensor) -> (the tensor, weakly; the name the cache keeps for its file)
_shared_files: dict[int, tuple[weakref.ref, str]] = {}
_warnings_lock = threading.Lock()
# The /dev/shm pages and the files of the shared features this process holds.
_shared_bytes = 0
_shared_count = 0
# The cache names this process holds. Two files drawn under one name would
# share one resource-tracker entry, and dropping either would drop both.
_cache_names: set[str] = set()
_shared_lock = threading.Lock()


def share_feature(
    tensor: torch.Tensor, *, processes: int = 1
) -> Optional[torch.Tensor]:
    """Copy a CPU tensor into an unnamed tmpfs file and return a read-only tensor over it.

    Returns None when shared files are unsupported, when this process's shared
    features would pass its share of the limits (``processes`` processes share
    into /dev/shm), or when /dev/shm is out of space; the caller keeps
    ``tensor``. The file lives as long as the returned tensor. Writing to that
    tensor faults instead of reaching receivers. Call it on the thread that sends
    features: a torch copy on any other thread starts an OpenMP pool of its own.
    """
    if tensor.device.type != "cpu" or tensor.numel() == 0 or not _linking_works():
        return None
    _remove_files_of_dead_processes()
    nbytes = tensor.numel() * tensor.element_size()
    charged = _whole_pages(nbytes)
    if not _has_room(charged):
        # The write would fail, and the dispatch copy would then fail the same way.
        return None
    if not _reserve(charged, processes=processes):
        print_warning_once(
            "Cached multimodal features fill their share of /dev/shm or of file "
            "descriptors; further ones stay in process memory, and their cache "
            "hits copy them per request."
        )
        return None
    try:
        name, mapping = _create_file(tensor)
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
        shared = torch.frombuffer(mapping, dtype=tensor.dtype).reshape(tensor.shape)
    _shared_files[id(shared)] = (weakref.ref(shared), name)
    weakref.finalize(shared, _close_file, id(shared), name, charged)
    return shared


def prepare_feature_sharing() -> None:
    """Run the one-time probe and sweep at startup rather than in the first request."""
    if _linking_works():
        _remove_files_of_dead_processes()


def link_shared_feature(tensor: torch.Tensor) -> Optional[str]:
    """Name ``tensor``'s file as a new segment for one dispatch.

    Returns None unless ``tensor`` itself came from ``share_feature``. The
    receiver unlinks the name, as it does a segment written for the request.
    """
    entry = _shared_files.get(id(tensor))
    if entry is None or entry[0]() is not tensor:
        return None
    name = make_shm_name("mm")
    try:
        os.link(entry[1], name, src_dir_fd=_shm_dir_fd(), dst_dir_fd=_shm_dir_fd())
    except OSError:
        return None
    resource_tracker.register(f"/{name}", "shared_memory")
    return name


def _create_file(tensor: torch.Tensor) -> tuple[str, mmap.mmap]:
    """Write ``tensor`` into a new named tmpfs file and map it read-only."""
    nbytes = tensor.numel() * tensor.element_size()
    fd = os.open(_SHM_DIR, os.O_TMPFILE | os.O_RDWR, 0o600)
    mapping = None
    try:
        os.ftruncate(fd, nbytes)
        _write(fd, tensor, nbytes)
        # Taken before the file has a name. The mapping's duplicate of fd keeps
        # the lock until the mapping closes or this process dies.
        fcntl.flock(fd, fcntl.LOCK_SH)
        mapping = mmap.mmap(fd, nbytes, access=mmap.ACCESS_READ)
        return _name_file(fd), mapping
    except BaseException:
        if mapping is not None:
            mapping.close()
        raise
    finally:
        # The mapping keeps its own descriptor.
        os.close(fd)


def _name_file(fd: int) -> str:
    """Link the file under a cache name of its own, registered with the tracker."""
    inode = os.fstat(fd).st_ino
    # Arbitrary: a random name rarely meets another process's file even once.
    for _ in range(4):
        name = _claim_cache_name(inode)
        try:
            # Named before any dispatch: a file whose last name is unlinked cannot
            # be linked again (linkat fails with ENOENT), so the cache keeps one.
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


def _has_room(nbytes: int) -> bool:
    try:
        stats = os.statvfs(_SHM_DIR)
    except OSError:
        return False
    return stats.f_bavail * stats.f_frsize >= nbytes


def _reserve(nbytes: int, *, processes: int) -> bool:
    # Counts only this process's shared files, not what /dev/shm holds now:
    # segments copied for features that could not be shared must not, by
    # filling /dev/shm, keep every later feature from being shared.
    global _shared_bytes, _shared_count
    with _shared_lock:
        if (
            _shared_bytes + nbytes > _share_limit(processes)
            or _shared_count >= _file_limit()
        ):
            return False
        _shared_bytes += nbytes
        _shared_count += 1
        return True


def _release(nbytes: int) -> None:
    global _shared_bytes, _shared_count
    with _shared_lock:
        _shared_bytes -= nbytes
        _shared_count -= 1


def _whole_pages(nbytes: int) -> int:
    # tmpfs allocates whole pages, so a small feature takes a page.
    return -(-nbytes // mmap.PAGESIZE) * mmap.PAGESIZE


@functools.cache
def _share_limit(processes: int) -> int:
    stats = os.statvfs(_SHM_DIR)
    # Arbitrary: leave half of /dev/shm for per-request segments and other users such as NCCL.
    return stats.f_blocks * stats.f_frsize // 2 // processes


@functools.cache
def _file_limit() -> int:
    """How many shared features this process may hold: each keeps one descriptor."""
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY:
        return sys.maxsize
    # Arbitrary: leave three quarters for requests, media reads and sockets.
    return soft // 4


def _write(fd: int, tensor: torch.Tensor, nbytes: int) -> None:
    # The copy ShmPointerMMData makes for a segment. Reserving the pages first
    # turns a full /dev/shm into ENOSPC instead of SIGBUS mid-copy.
    os.posix_fallocate(fd, 0, nbytes)
    writable = mmap.mmap(fd, nbytes)
    try:
        # Unnamed, so the view is gone before the mapping closes.
        torch.frombuffer(writable, dtype=torch.uint8).copy_(
            tensor.contiguous().reshape(-1).view(torch.uint8)
        )
    finally:
        writable.close()


def _link(fd: int, name: str) -> None:
    # A directory descriptor makes os.link call linkat(AT_SYMLINK_FOLLOW), which
    # links the open file; plain link() would try to link the /proc symlink.
    os.link(f"/proc/self/fd/{fd}", name, dst_dir_fd=_shm_dir_fd(), follow_symlinks=True)


@functools.cache
def _shm_dir_fd() -> int:
    return os.open(_SHM_DIR, os.O_RDONLY | os.O_DIRECTORY)


def _close_file(key: int, name: str, nbytes: int) -> None:
    # Runs while the tensor is being freed, before its id can be reused.
    _shared_files.pop(key, None)
    try:
        os.unlink(name, dir_fd=_shm_dir_fd())
    except FileNotFoundError:
        pass
    # Server shutdown kills the tracker with the other children before the cache
    # frees its features; unregistering would start a tracker that never saw them.
    if resource_tracker._resource_tracker._check_alive():
        resource_tracker.unregister(f"/{name}", "shared_memory")
    # Released only now: a name drawn again earlier would share the tracker entry.
    _release_cache_name(name)
    _release(nbytes)


@functools.cache
def _linking_works() -> bool:
    """Whether a linked unnamed tmpfs file can be opened by its segment name."""
    if (
        sys.platform != "linux"
        or not shared_memory._USE_POSIX
        or not os.path.isdir(_SHM_DIR)
    ):
        return False
    try:
        fd = os.open(_SHM_DIR, os.O_TMPFILE | os.O_RDWR, 0o600)
    except OSError:
        return False
    name = make_shm_name("probe")
    try:
        _link(fd, name)
        try:
            os.close(shared_memory._posixshmem.shm_open(f"/{name}", os.O_RDONLY))
        finally:
            os.unlink(os.path.join(_SHM_DIR, name))
        return True
    except OSError:
        return False
    finally:
        os.close(fd)
