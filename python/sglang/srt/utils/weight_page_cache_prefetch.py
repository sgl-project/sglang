"""Read a local checkpoint into the Linux page cache while the server starts up.

The launcher and the scheduler spend tens of seconds importing and resolving
arguments before the loader opens the first shard. Reading the shards in the
background during that time turns the loader's disk reads into page-cache hits.
Reads release the GIL, so the imports are not slowed. Best effort: any failure
skips the prefetch and leaves loading as it was.
"""

from __future__ import annotations

import atexit
import glob
import json
import logging
import os
import queue
import stat
import threading

logger = logging.getLogger(__name__)

_BLOCK_BYTES = 16 * 1024 * 1024
_NUM_READERS = 8
# Leave the page cache room for everything else the start needs; arbitrary.
_MAX_FRACTION_OF_AVAILABLE_MEMORY = 0.5
# Shared storage is left to --weight-loader-prefetch-checkpoints, which splits
# the reads across ranks; a whole-checkpoint read per node is unmeasured there.
_SHARED_FILESYSTEMS = frozenset(
    (
        "nfs",
        "nfs4",
        "lustre",
        "cifs",
        "smb3",
        "ceph",
        "glusterfs",
        "beegfs",
        "gpfs",
        "wekafs",
        "9p",
        "virtiofs",
    )
)


def maybe_start_weight_page_cache_prefetch(server_args) -> bool:
    """Prefetch a plain safetensors checkpoint on a local disk into the page cache."""
    from sglang.srt.environ import envs

    if not envs.SGLANG_ENABLE_WEIGHT_PAGE_CACHE_PREFETCH.get():
        return False
    if server_args.load_format not in ("auto", "safetensors"):
        return False
    # These modes own the reads: the rank-aware prefetch, the overlapped
    # startup load with its own prefetch, and weights served by the cache daemon.
    if (
        server_args.weight_loader_prefetch_checkpoints
        or server_args.startup_weight_load_mode == "overlap"
        or server_args.weight_cache_mode != "off"
    ):
        return False
    # Drop-cache-after-load evicts each shard once loaded, which a late reader
    # would undo; an encoder-only server loads only part of the checkpoint.
    if server_args.weight_loader_drop_cache_after_load or server_args.encoder_only:
        return False
    try:
        return _start_weight_page_cache_prefetch(server_args.model_path)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        logger.debug("Weight prefetch skipped: %s", error)
        return False


def _mount_table() -> list[tuple[str, str]]:
    """(mount point, filesystem type), longest mount point first."""
    mounts = []
    with open("/proc/self/mounts") as f:
        for line in f:
            fields = line.split()
            if len(fields) >= 3:
                mounts.append((fields[1].replace("\\040", " "), fields[2]))
    return sorted(mounts, key=lambda mount: len(mount[0]), reverse=True)


def _filesystem_type(path: str, mounts: list[tuple[str, str]]) -> str | None:
    path = os.path.realpath(path)
    for mount, fs_type in mounts:
        if path == mount or path.startswith(mount.rstrip("/") + "/"):
            return fs_type
    return None


def _is_shared_filesystem(fs_type: str | None) -> bool:
    return fs_type is not None and (
        fs_type in _SHARED_FILESYSTEMS or fs_type.startswith("fuse")
    )


def _checkpoint_shards(model_dir: str) -> list[str]:
    """The regular ``*.safetensors`` files the loader would open.

    Index entries count only when they name such a file in ``model_dir``.
    """
    on_disk = set(glob.glob(os.path.join(model_dir, "*.safetensors")))
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path) as f:
            listed = set(json.load(f)["weight_map"].values())
        on_disk &= {os.path.join(model_dir, name) for name in listed}
    return sorted(path for path in on_disk if stat.S_ISREG(os.stat(path).st_mode))


def _read_through(path: str, cancel: threading.Event) -> None:
    # O_NONBLOCK keeps a shard swapped for a FIFO after the listing from
    # blocking the open; the fstat check then refuses anything but a regular file.
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, "rb", buffering=0) as f:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
            return
        buffer = bytearray(min(_BLOCK_BYTES, info.st_size))
        while not cancel.is_set() and f.readinto(buffer):
            pass


def _reader(shards: queue.SimpleQueue, cancel: threading.Event) -> None:
    while not cancel.is_set():
        try:
            path = shards.get_nowait()
        except queue.Empty:
            return
        try:
            _read_through(path, cancel)
        except OSError as error:
            logger.debug("Weight prefetch read of %s failed: %s", path, error)


def _start_weight_page_cache_prefetch(model_path: str) -> bool:
    """Start reading ``model_path``'s safetensors shards in daemon threads.

    Skipped for a non-local path or any shard on shared storage (symlinked
    shards are checked where they resolve), or when the shards exceed half of
    the memory the container may still use, so the prefetch cannot evict itself
    before the loader runs.
    """
    from sglang.srt.mem_cache.host_memory import host_memory_headroom_bytes

    if not os.path.isdir(model_path):
        return False
    shards = _checkpoint_shards(model_path)
    if not shards:
        return False
    mounts = _mount_table()
    if any(_is_shared_filesystem(_filesystem_type(p, mounts)) for p in shards):
        return False
    sizes = [os.path.getsize(path) for path in shards]
    num_readers = min(_NUM_READERS, len(shards))
    total = sum(sizes) + _reader_buffer_bytes(sizes, num_readers)
    # TODO(yz-wqf): prefetch the first shards that fit (loader order) and mlock them,
    # or pin a shared workspace for copy-engine loads; today it is all or nothing.
    if total > host_memory_headroom_bytes() * _MAX_FRACTION_OF_AVAILABLE_MEMORY:
        return False

    pending: queue.SimpleQueue = queue.SimpleQueue()
    for path in shards:
        pending.put(path)
    # Daemon threads and a cancel flag set at exit: a launcher that fails while
    # the disk is still being read exits without waiting for the remaining shards.
    cancel = threading.Event()
    atexit.register(cancel.set)
    threading.Thread(
        target=_start_readers,
        args=(pending, cancel, num_readers),
        name="weight-prefetch-start",
        daemon=True,
    ).start()
    return True


def _reader_buffer_bytes(sizes: list[int], num_readers: int) -> int:
    """Most read-buffer memory live at once: the largest buffers, one per reader."""
    buffers = sorted((min(_BLOCK_BYTES, size) for size in sizes), reverse=True)
    return sum(buffers[:num_readers])


def _gpu_has_dedicated_memory() -> bool:
    """True only for an NVIDIA CUDA GPU that is not integrated (not GB10 / DGX Spark).

    ``is_integrated_gpu`` reads device properties on CUDA only; it is False on
    ROCm even for an APU that uses system RAM, so other backends do not qualify.
    """
    from sglang.srt.runtime_context import get_platform

    try:
        platform = get_platform()
        return bool(platform.is_cuda and not platform.is_integrated_gpu)
    except Exception as error:  # noqa: BLE001 -- unknown means stay out of the way
        logger.debug("Weight prefetch skipped, GPU type unknown: %s", error)
        return False


def _start_readers(
    shards: queue.SimpleQueue, cancel: threading.Event, num_readers: int
) -> None:
    # The GPU query starts CUDA, so it runs here rather than on the launcher's
    # main thread. Where the GPU uses system RAM the page cache and the GPU's
    # allocations share one pool; how the two interact there is unmeasured, so skip.
    if not _gpu_has_dedicated_memory():
        return
    for i in range(num_readers):
        threading.Thread(
            target=_reader,
            args=(shards, cancel),
            name=f"weight-prefetch-{i}",
            daemon=True,
        ).start()
