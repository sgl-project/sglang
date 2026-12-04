"""Read a local checkpoint into the OS page cache while the server starts up.

The launcher and the scheduler spend tens of seconds importing and resolving
arguments before the loader opens the first shard. Reading the shards in the
background during that time turns the loader's disk reads into page-cache hits.
Reads release the GIL, so the imports are not slowed. Best effort: any failure
skips the warmup and leaves loading as it was.
"""

from __future__ import annotations

import glob
import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

_BLOCK_BYTES = 16 * 1024 * 1024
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


def maybe_start_checkpoint_warmup(server_args) -> bool:
    """Warm the page cache for a plain safetensors checkpoint on a local disk."""
    from sglang.srt.environ import envs

    if envs.SGLANG_DISABLE_CHECKPOINT_WARMUP.get():
        return False
    if server_args.load_format not in ("auto", "safetensors"):
        return False
    if server_args.weight_loader_prefetch_checkpoints:
        return False
    try:
        return _start_checkpoint_warmup(server_args.model_path)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        logger.debug("Checkpoint warmup skipped: %s", error)
        return False


def _filesystem_type(path: str) -> str | None:
    path = os.path.realpath(path)
    best_mount, best_type = "", None
    with open("/proc/self/mounts") as f:
        for line in f:
            fields = line.split()
            if len(fields) < 3:
                continue
            mount = fields[1].replace("\\040", " ")
            inside = path == mount or path.startswith(mount.rstrip("/") + "/")
            if inside and len(mount) > len(best_mount):
                best_mount, best_type = mount, fields[2]
    return best_type


def _is_shared_filesystem(fs_type: str | None) -> bool:
    return fs_type is not None and (
        fs_type in _SHARED_FILESYSTEMS or fs_type.startswith("fuse")
    )


def _checkpoint_shards(model_dir: str) -> list[str]:
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path) as f:
            files = set(json.load(f)["weight_map"].values())
        return sorted(os.path.join(model_dir, name) for name in files)
    return sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))


def _read_through(path: str) -> None:
    buffer = bytearray(_BLOCK_BYTES)
    with open(path, "rb", buffering=0) as f:
        while f.readinto(buffer):
            pass


def _start_checkpoint_warmup(model_path: str, *, num_threads: int = 8) -> bool:
    """Start reading ``model_path``'s safetensors shards in daemon threads.

    Skipped for a non-local path or shared storage, or when the shards exceed
    half of the memory the container may still use, so the warmup cannot evict
    itself before the loader runs.
    """
    from sglang.srt.mem_cache.host_memory import host_memory_headroom_bytes

    if not os.path.isdir(model_path):
        return False
    if _is_shared_filesystem(_filesystem_type(model_path)):
        return False
    shards = _checkpoint_shards(model_path)
    if not shards:
        return False
    total = sum(os.path.getsize(path) for path in shards)
    if total > host_memory_headroom_bytes() * _MAX_FRACTION_OF_AVAILABLE_MEMORY:
        return False

    def run() -> None:
        with ThreadPoolExecutor(
            max_workers=min(num_threads, len(shards)),
            thread_name_prefix="checkpoint-warmup",
        ) as pool:
            for future in [pool.submit(_read_through, path) for path in shards]:
                try:
                    future.result()
                except OSError as error:
                    logger.debug("Checkpoint warmup read failed: %s", error)

    threading.Thread(target=run, name="checkpoint-warmup", daemon=True).start()
    return True
