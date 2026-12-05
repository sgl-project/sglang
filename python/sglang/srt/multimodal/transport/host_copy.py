"""Device-to-host copies of preprocessed multimodal features."""

import ctypes
import functools
import math
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import torch

# Above glibc's 32 MiB mmap threshold every pageable copy target is fresh memory,
# which the driver faults in on one thread; above it, stage through pinned memory.
_STAGING_BYTES = 32 << 20
# Measured on a 32 MiB chunk: eight threads already copy faster than an
# 80-thread torch intra-op pool, at a thirtieth of its CPU time.
_MAX_COPY_THREADS = 8
_PROC_CGROUP = "/proc/self/cgroup"
_CGROUP_ROOT = "/sys/fs/cgroup"


class _PinnedStaging(threading.local):
    def __init__(self):
        self.buffer = None


_staging = _PinnedStaging()


def copy_to_host(tensor: torch.Tensor) -> torch.Tensor:
    """Same values as ``tensor.cpu()``; staged copies come back contiguous."""
    if tensor.device.type != "cuda" or tensor.nbytes <= _STAGING_BYTES:
        return tensor.cpu()
    src = tensor.contiguous().view(-1).view(torch.uint8)
    out = torch.empty(tensor.shape, dtype=tensor.dtype)
    if _staging.buffer is None:
        _staging.buffer = torch.empty(
            _STAGING_BYTES, dtype=torch.uint8, pin_memory=True
        )
    for start in range(0, src.numel(), _STAGING_BYTES):
        end = min(start + _STAGING_BYTES, src.numel())
        _staging.buffer[: end - start].copy_(src[start:end])
        _copy_from_staging(
            dst=out.data_ptr() + start,
            src=_staging.buffer.data_ptr(),
            nbytes=end - start,
        )
    return out


def _copy_from_staging(*, dst: int, src: int, nbytes: int) -> None:
    # torch's copy_ would spread this over every intra-op thread, which spin
    # when the process has fewer cores than that pool. memmove releases the GIL.
    pool, threads = _copy_pool()
    step = -(-nbytes // threads)
    futures = [
        pool.submit(
            ctypes.memmove, dst + offset, src + offset, min(step, nbytes - offset)
        )
        for offset in range(step, nbytes, step)
    ]
    ctypes.memmove(dst, src, min(step, nbytes))
    for future in futures:
        future.result()


@functools.cache
def _copy_pool() -> tuple[Optional[ThreadPoolExecutor], int]:
    """Workers that copy alongside the calling thread, one per usable core up to the cap."""
    threads = min(_MAX_COPY_THREADS, _available_cpus())
    pool = (
        ThreadPoolExecutor(max_workers=threads - 1, thread_name_prefix="mm-host-copy")
        if threads > 1
        else None
    )
    return pool, threads


if sys.platform == "linux":
    # A forked child has none of the parent's worker threads.
    os.register_at_fork(after_in_child=_copy_pool.cache_clear)


def _available_cpus() -> int:
    """CPUs this process may run on: its affinity, capped by any cgroup CPU quota."""
    if sys.platform != "linux":
        return os.cpu_count() or 1
    cpus = len(os.sched_getaffinity(0))
    quota = _cgroup_cpu_quota()
    return cpus if quota is None else max(1, min(cpus, quota))


def _cgroup_cpu_quota() -> Optional[int]:
    """The tightest CPU quota on this process's cgroup or its ancestors, in whole CPUs."""
    try:
        with open(_PROC_CGROUP) as f:
            entries = [line.split(":", 2) for line in f.read().splitlines()]
    except OSError:
        return None
    quotas = []
    for _, controllers, path in entries:
        if controllers == "":
            mount, read = _CGROUP_ROOT, _read_cgroup_v2_quota
        elif "cpu" in controllers.split(","):
            mount, read = os.path.join(_CGROUP_ROOT, controllers), _read_cgroup_v1_quota
        else:
            continue
        # Without a cgroup namespace the path is the host's; the walk up still
        # reaches the container's own cgroup, mounted at the root.
        parts = [part for part in path.split("/") if part]
        for depth in range(len(parts), -1, -1):
            quota = read(os.path.join(mount, *parts[:depth]))
            if quota is not None:
                quotas.append(quota)
    return min(quotas, default=None)


def _read_cgroup_v2_quota(directory: str) -> Optional[int]:
    try:
        with open(os.path.join(directory, "cpu.max")) as f:
            quota, period = f.read().split()
    except (OSError, ValueError):
        return None
    return None if quota == "max" else math.ceil(int(quota) / int(period))


def _read_cgroup_v1_quota(directory: str) -> Optional[int]:
    try:
        with open(os.path.join(directory, "cpu.cfs_quota_us")) as f:
            quota = int(f.read())
        with open(os.path.join(directory, "cpu.cfs_period_us")) as f:
            period = int(f.read())
    except (OSError, ValueError):
        return None
    return None if quota < 0 else math.ceil(quota / period)
