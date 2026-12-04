"""Read a local checkpoint into the OS page cache while the server starts up.

The launcher and the scheduler spend tens of seconds importing and resolving
arguments before the loader opens the first shard. Reading the shards in the
background during that time turns the loader's disk reads into page-cache hits.
Reads release the GIL, so the imports are not slowed.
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


def _available_memory_bytes() -> int | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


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


def maybe_start_checkpoint_warmup(server_args) -> bool:
    """Warm the page cache for a plain local safetensors checkpoint."""
    from sglang.srt.environ import envs

    if envs.SGLANG_DISABLE_CHECKPOINT_WARMUP.get():
        return False
    if server_args.load_format not in ("auto", "safetensors"):
        return False
    return start_checkpoint_warmup(server_args.model_path)


def start_checkpoint_warmup(model_path: str, *, num_threads: int = 8) -> bool:
    """Start reading ``model_path``'s safetensors shards in daemon threads.

    Skipped for a non-local path, or when the shards exceed half of the
    available memory, so the warmup cannot evict itself before the loader runs.
    """
    if not os.path.isdir(model_path):
        return False
    try:
        shards = [
            path for path in _checkpoint_shards(model_path) if os.path.isfile(path)
        ]
    except (OSError, ValueError, KeyError) as error:
        logger.debug("Checkpoint warmup skipped: %s", error)
        return False
    if not shards:
        return False
    total = sum(os.path.getsize(path) for path in shards)
    available = _available_memory_bytes()
    if available is None or total > available * _MAX_FRACTION_OF_AVAILABLE_MEMORY:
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
