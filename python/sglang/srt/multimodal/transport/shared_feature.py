"""Send a cached multimodal feature to the scheduler without copying it again.

On the CPU transport every dispatch copies its features into a new POSIX
shared-memory segment, which the scheduler maps copy-on-write and unlinks. A
feature retained by the preprocess cache is instead written once into an
unnamed tmpfs file. Each dispatch hard-links that file under a new segment name,
so the scheduler opens, maps and unlinks it exactly like a segment written for
that request.

Nothing writes the file after it is shared: the cache maps it read-only and
receivers map it copy-on-write. The kernel frees it only when the cache has
dropped the feature and every dispatched name is unlinked, so a reader never
sees another feature's bytes. An unnamed file also dies with this process, even
after SIGKILL.

Shared features take at most half of /dev/shm, split across the processes that
share into it. Beyond that the cache keeps features in process memory and a hit
copies them into a segment as before.
"""

import functools
import mmap
import os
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

# id(tensor) -> (the tensor, weakly; descriptor of its tmpfs file)
_shared_files: dict[int, tuple[weakref.ref, int]] = {}
_warnings_lock = threading.Lock()
# Bytes of the shared files this process still holds open.
_shared_bytes = 0
_shared_bytes_lock = threading.Lock()


def share_feature(
    tensor: torch.Tensor, *, processes: int = 1
) -> Optional[torch.Tensor]:
    """Copy a CPU tensor into an unnamed tmpfs file and return a read-only tensor over it.

    Returns None when shared files are unsupported, when this process's shared
    features would pass its share of the limit (``processes`` processes share
    into /dev/shm), or when /dev/shm is out of space; the caller keeps
    ``tensor``. The file lives as long as the returned tensor. Writing to that
    tensor faults instead of reaching receivers.
    """
    if tensor.device.type != "cpu" or tensor.numel() == 0 or not _linking_works():
        return None
    nbytes = tensor.numel() * tensor.element_size()
    if not _reserve(nbytes, limit=_share_limit(processes)):
        print_warning_once(
            "Cached multimodal features fill half of /dev/shm; further ones stay "
            "in process memory, and their cache hits copy them per request."
        )
        return None
    fd = -1
    try:
        fd = os.open(_SHM_DIR, os.O_TMPFILE | os.O_RDWR, 0o600)
        os.ftruncate(fd, nbytes)
        # Reserve the pages now, so a full /dev/shm fails here rather than
        # with SIGBUS on first write.
        os.posix_fallocate(fd, 0, nbytes)
        _write(fd, tensor)
        mapping = mmap.mmap(fd, nbytes, access=mmap.ACCESS_READ)
    except OSError as error:
        if fd >= 0:
            os.close(fd)
        _release(nbytes)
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
    _shared_files[id(shared)] = (weakref.ref(shared), fd)
    weakref.finalize(shared, _close_file, id(shared), fd, nbytes)
    return shared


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
        _link(entry[1], name)
    except OSError:
        return None
    resource_tracker.register(f"/{name}", "shared_memory")
    return name


def _reserve(nbytes: int, *, limit: int) -> bool:
    # Counts only this process's shared files, not what /dev/shm holds now:
    # segments copied for features that could not be shared must not, by
    # filling /dev/shm, keep every later feature from being shared.
    global _shared_bytes
    with _shared_bytes_lock:
        if _shared_bytes + nbytes > limit:
            return False
        _shared_bytes += nbytes
        return True


def _release(nbytes: int) -> None:
    global _shared_bytes
    with _shared_bytes_lock:
        _shared_bytes -= nbytes


@functools.cache
def _share_limit(processes: int) -> int:
    stats = os.statvfs(_SHM_DIR)
    # Arbitrary: leave half of /dev/shm for per-request segments and other users such as NCCL.
    return stats.f_blocks * stats.f_frsize // 2 // processes


def _write(fd: int, tensor: torch.Tensor) -> None:
    writable = mmap.mmap(fd, tensor.numel() * tensor.element_size())
    target = torch.frombuffer(writable, dtype=tensor.dtype).reshape(tensor.shape)
    target.copy_(tensor)
    del target
    writable.close()


def _link(fd: int, name: str) -> None:
    # A directory descriptor makes os.link call linkat(AT_SYMLINK_FOLLOW), which
    # links the open file; plain link() would try to link the /proc symlink.
    os.link(f"/proc/self/fd/{fd}", name, dst_dir_fd=_shm_dir_fd(), follow_symlinks=True)


@functools.cache
def _shm_dir_fd() -> int:
    return os.open(_SHM_DIR, os.O_RDONLY | os.O_DIRECTORY)


def _close_file(key: int, fd: int, nbytes: int) -> None:
    # Runs while the tensor is being freed, before its id can be reused.
    _shared_files.pop(key, None)
    os.close(fd)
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
