"""Ownership of Linux SHM segments between a tokenizer worker and its router."""

import asyncio
import hashlib
import logging
import os
import re
import threading
from multiprocessing import resource_tracker, shared_memory
from pathlib import Path

logger = logging.getLogger(__name__)
_shm_dir = Path("/dev/shm")
_worker_kind = "mm"
_owner_suffix = re.compile(r"([0-9]+)_([1-9][0-9]*)_[0-9a-f]{8}")


def _scope(endpoint: str) -> str:
    return hashlib.blake2s(endpoint.encode(), digest_size=8).hexdigest()


def _start_time(pid: int) -> bytes | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return None
    # The comm field can contain spaces and parentheses. Field 22 is the
    # start time, which distinguishes a new process reusing the same PID.
    fields = stat.rpartition(b")")[2].split()
    if len(fields) < 20 or not fields[19].isdigit():
        raise OSError(f"Could not read the start time of PID {pid}")
    return None if fields[0] in (b"Z", b"X", b"x") else fields[19]


def configure_tokenizer_shm(endpoint: str) -> None:
    global _worker_kind
    try:
        start = _start_time(os.getpid())
    except OSError:
        start = None
    _worker_kind = (
        "mm" if start is None else f"mm_{_scope(endpoint)}_{start.decode('ascii')}"
    )


def tokenizer_shm_kind() -> str:
    return _worker_kind


class TokenizerShmReaper:
    def __init__(self, endpoint: str):
        self.prefix = f"sgl_shm_mm_{_scope(endpoint)}_"
        self._adopted: set[str] = set()
        self._lock = threading.Lock()

    async def run(self) -> None:
        while True:
            await asyncio.sleep(30)
            try:
                await asyncio.to_thread(self.sweep)
            except OSError:
                logger.warning("Could not scan tokenizer shared memory", exc_info=True)

    def adopt(self, names: list[str]) -> None:
        # These names must remain available until every scheduler rank opens
        # the segment, even if the producing worker exits after enqueue.
        with self._lock:
            self._adopted.update(
                n for n in names if n.startswith(self.prefix) and "/" not in n
            )

    def sweep(self) -> None:
        # Scan off the router event loop. Recheck ownership under the lock
        # before unlinking; the router may have accepted a packet meanwhile.
        with self._lock:
            adopted = self._adopted.copy()
        names = {n for n in os.listdir(_shm_dir) if n.startswith(self.prefix)}
        gone = {n for n in adopted - names if not (_shm_dir / n).exists()}
        with self._lock:
            self._adopted.difference_update(gone)
        starts = {}
        for name in names - adopted:
            owner = _owner_suffix.fullmatch(name, len(self.prefix))
            if owner is None:
                continue
            start, pid = owner.groups()
            try:
                if pid not in starts:
                    starts[pid] = _start_time(int(pid))
                if starts[pid] == start.encode("ascii"):
                    continue
                with self._lock:
                    if name in self._adopted:
                        continue
                    posix_name = "/" + name
                    # Works even if the creator exited before ftruncate.
                    shared_memory._posixshmem.shm_unlink(posix_name)
                # A crash can precede registration, or a tracker can be shared.
                # Balance the tracker only for the process that actually unlinked.
                resource_tracker.register(posix_name, "shared_memory")
                resource_tracker.unregister(posix_name, "shared_memory")
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning(
                    "Could not check or reclaim tokenizer SHM %s", name, exc_info=True
                )
