"""Copies of multimodal features between pageable host memory and the GPU."""

import ctypes
import logging
import math
import mmap
import os
import platform
import re
import sys
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import torch

from sglang.srt.utils.device import is_pin_memory_available

logger = logging.getLogger(__name__)

# Above glibc's 32 MiB mmap threshold every pageable copy target is fresh memory,
# which the driver faults in on one thread; such targets go through pinned memory.
_STAGING_BYTES = 32 << 20
# Measured on a 32 MiB chunk: eight threads already copy faster than an
# 80-thread torch intra-op pool, at a thirtieth of its CPU time.
_MAX_COPY_THREADS = 8
# Host-to-device staging of shared-memory features, measured on x86_64 hosts with
# RTX 5090 and H200: from 32 MiB up staging wins; 64 MiB chunks halve the
# per-chunk overhead of 32 MiB ones, and 128 MiB ones gain little more.
MIN_STAGED_H2D_BYTES = 32 << 20
_H2D_STAGING_BYTES = 64 << 20
_STAGES_H2D_ON_HOST = platform.machine() == "x86_64"
_PROC_CGROUP = "/proc/self/cgroup"
_PROC_MOUNTINFO = "/proc/self/mountinfo"


class _PinnedStaging(threading.local):
    def __init__(self):
        self.buffer = None
        # Once pinning fails, this thread copies plainly until then (monotonic s).
        self.retry_at = 0.0


_staging = _PinnedStaging()


class _DeviceStaging(threading.local):
    def __init__(self):
        self.buffers = None
        # The last copy out of each buffer; it must finish before a refill.
        self.copied = [None, None]
        # The buffer the next chunk fills; it alternates across features too.
        self.next_slot = 0
        # Once pinning fails, this thread copies plainly until then (monotonic s).
        self.retry_at = 0.0


_device_staging = _DeviceStaging()

# Live private mappings of shared-memory feature segments not fully copied, by address.
# Their pages fault in on first touch, which copy_ to the GPU takes on one thread.
_shm_mappings = weakref.WeakValueDictionary()
# Sorted disjoint byte ranges of each tracked mapping already read: they are resident.
_copied_ranges = weakref.WeakKeyDictionary()


def move_feature_to_cpu(value):
    if isinstance(value, torch.Tensor):
        return copy_to_host(value)
    if isinstance(value, list):
        return [move_feature_to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(move_feature_to_cpu(v) for v in value)
    return value


def copy_to_host(
    tensor: torch.Tensor, *, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Same values as ``tensor.cpu()``; staged copies come back contiguous.

    ``out``, a contiguous CPU tensor of the same shape and dtype, receives the
    copy and is returned.
    """
    if out is not None and (
        out.device.type != "cpu"
        or not out.is_contiguous()
        or out.shape != tensor.shape
        or out.dtype != tensor.dtype
    ):
        raise ValueError("out must be a contiguous CPU tensor shaped like tensor")
    # A slice of a larger `out` is as fresh as the whole buffer.
    target_bytes = tensor.nbytes if out is None else out.untyped_storage().nbytes()
    if (
        tensor.device.type != "cuda"
        # Measured on NVIDIA GPUs only.
        or torch.version.cuda is None
        or target_bytes <= _STAGING_BYTES
        # Measured: one thread copies no faster than tensor.cpu().
        or _workers.get()[1] == 1
    ):
        return tensor.cpu() if out is None else out.copy_(tensor)
    staging = _pinned_staging()
    if staging is None:
        return tensor.cpu() if out is None else out.copy_(tensor)
    src = tensor.contiguous().view(-1).view(torch.uint8)
    if out is None:
        out = torch.empty(tensor.shape, dtype=tensor.dtype)
    out_bytes = out.view(-1).view(torch.uint8)
    for start in range(0, src.numel(), _STAGING_BYTES):
        end = min(start + _STAGING_BYTES, src.numel())
        staging[: end - start].copy_(src[start:end])
        _copy_bytes(dst=out_bytes[start:end], src=staging[: end - start])
    return out


def _pinned_staging() -> Optional[torch.Tensor]:
    """This thread's staging buffer, or None when pinned memory is unavailable."""
    if (
        _staging.buffer is None
        and time.monotonic() >= _staging.retry_at
        and is_pin_memory_available()
    ):
        try:
            _staging.buffer = torch.empty(
                _STAGING_BYTES, dtype=torch.uint8, pin_memory=True
            )
        except RuntimeError:
            # Not again on every copy: a failed pin only adds to the plain copy.
            _staging.retry_at = time.monotonic() + _CopyWorkers.retry_delay_s
            return None
    return _staging.buffer


def track_shm_mapping(*, tensor: torch.Tensor, mapping: mmap.mmap) -> None:
    """Record that ``tensor`` views the whole of ``mapping``, fresh and untouched.

    Callers track only mappings of at least ``MIN_STAGED_H2D_BYTES``.
    """
    # Measured on x86_64 hosts with NVIDIA GPUs only. Elsewhere, such as on Grace
    # hosts or ROCm builds, untracked sources keep copy_ and skip the bookkeeping.
    if _STAGES_H2D_ON_HOST and torch.version.cuda is not None:
        _shm_mappings[tensor.data_ptr()] = mapping


def copy_to_device(*, dst: torch.Tensor, src: torch.Tensor) -> None:
    """Same result as ``dst.copy_(src, non_blocking=True)``; ``src`` is free on return.

    A source that is a tracked shared-memory mapping is read on several threads
    into two pinned buffers, each copied to the GPU while the other refills.
    """
    buffers = None
    if _shm_mappings:
        staged = _stages_to_device(dst=dst, src=src)
        _mark_read(src)
        if staged:
            buffers = _pinned_buffers()
    if buffers is None:
        dst.copy_(src, non_blocking=True)
        return
    stream = torch.cuda.current_stream(dst.device)
    src_bytes = src.view(-1).view(torch.uint8)
    if src.dtype == dst.dtype:
        landing, converted = dst.view(-1).view(torch.uint8), None
    else:
        # Bytes land in the source dtype and are converted on the GPU, as copy_ does.
        # No larger than the source, which bounds copy_'s own temporary.
        landing = torch.empty(
            min(src_bytes.numel(), _H2D_STAGING_BYTES),
            dtype=torch.uint8,
            device=dst.device,
        )
        converted = dst.view(-1)
    for start in range(0, src_bytes.numel(), _H2D_STAGING_BYTES):
        end = min(start + _H2D_STAGING_BYTES, src_bytes.numel())
        slot = _device_staging.next_slot
        _device_staging.next_slot = 1 - slot
        if _device_staging.copied[slot] is not None:
            _device_staging.copied[slot].synchronize()
        buffer = buffers[slot][: end - start]
        _copy_bytes(dst=buffer, src=src_bytes[start:end])
        if converted is None:
            landing[start:end].copy_(buffer, non_blocking=True)
        else:
            landing[: end - start].copy_(buffer, non_blocking=True)
            first = start // src.element_size()
            converted[first : first + buffer.numel() // src.element_size()].copy_(
                landing[: end - start].view(src.dtype)
            )
        _device_staging.copied[slot] = stream.record_event()


def _stages_to_device(*, dst: torch.Tensor, src: torch.Tensor) -> bool:
    return not (
        # A small view of a tracked mapping also copies faster plainly.
        src.nbytes < MIN_STAGED_H2D_BYTES
        or not src.is_cpu
        or not dst.is_cuda
        or dst.shape != src.shape
        or not (src.is_contiguous() and dst.is_contiguous())
        # Memory that is already resident copies faster without staging.
        or not _is_cold(src)
        # Measured: one thread copies no faster than copy_.
        or _workers.get()[1] == 1
    )


def _is_cold(src: torch.Tensor) -> bool:
    """Whether ``src`` lies in a tracked mapping, in bytes no earlier copy read."""
    storage = src.untyped_storage()
    mapping = _shm_mappings.get(storage.data_ptr())
    if mapping is None:
        return False
    start = src.data_ptr() - storage.data_ptr()
    end = start + src.nbytes
    return all(
        end <= first or last <= start for first, last in _copied_ranges.get(mapping, ())
    )


def _mark_read(src: torch.Tensor) -> None:
    """Record the bytes a copy of ``src`` reads; a fully read mapping is untracked."""
    if not src.is_cpu or src.numel() == 0:
        return
    storage = src.untyped_storage()
    mapping = _shm_mappings.get(storage.data_ptr())
    if mapping is None:
        return
    # The span a strided view reads within, which covers a contiguous one exactly.
    start = src.data_ptr() - storage.data_ptr()
    elements = 1 + sum(
        (size - 1) * stride for size, stride in zip(src.shape, src.stride())
    )
    read = (start, start + elements * src.element_size())
    if read != (0, storage.nbytes()):
        read = _merged([*_copied_ranges.get(mapping, ()), read])
        if read != [(0, storage.nbytes())]:
            _copied_ranges[mapping] = read
            return
    del _shm_mappings[storage.data_ptr()]
    _copied_ranges.pop(mapping, None)


def _merged(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged = []
    for first, last in sorted(ranges):
        if merged and first <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], last))
        else:
            merged.append((first, last))
    return merged


def _pinned_buffers() -> Optional[list[torch.Tensor]]:
    """This thread's two staging buffers, or None when pinned memory is unavailable."""
    if (
        _device_staging.buffers is None
        and time.monotonic() >= _device_staging.retry_at
        and is_pin_memory_available()
    ):
        try:
            _device_staging.buffers = [
                torch.empty(_H2D_STAGING_BYTES, dtype=torch.uint8, pin_memory=True)
                for _ in range(2)
            ]
        except RuntimeError:
            _device_staging.retry_at = time.monotonic() + _CopyWorkers.retry_delay_s
            return None
    return _device_staging.buffers


def clone_host_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Own the CPU storage, parallelizing large copies over the host copy pool."""
    if (
        tensor.device.type != "cpu"
        or not tensor.is_contiguous()
        or tensor.is_conj()
        or tensor.is_neg()
        or tensor.nbytes < 1 << 20
    ):
        return tensor.clone()
    out = torch.empty_like(tensor)
    _copy_bytes(
        dst=out.view(-1).view(torch.uint8), src=tensor.view(-1).view(torch.uint8)
    )
    return out


def _copy_bytes(*, dst: torch.Tensor, src: torch.Tensor) -> None:
    # torch's copy_ would spread this over every intra-op thread, which spin
    # when the process has fewer cores than that pool. memmove releases the GIL.
    pool, threads = _workers.get()
    step = -(-dst.numel() // threads)
    copies = [
        _RangeCopy(dst=dst[start : start + step], src=src[start : start + step])
        for start in range(0, dst.numel(), step)
    ]
    try:
        for copy in copies[1:]:
            pool.submit(copy.run)
    except RuntimeError:
        # submit queues a job before starting its thread, so a failed start leaves
        # it queued; cancel the queue and stop submitting. finish() runs the rest.
        _workers.retire(pool)
    for copy in copies:
        copy.finish()


class _RangeCopy:
    """One memmove between byte views, run once by whichever thread claims it first."""

    def __init__(self, *, dst: torch.Tensor, src: torch.Tensor):
        # The views keep both buffers alive for as long as a worker may copy.
        self._dst, self._src = dst, src
        self._claim = threading.Lock()
        self._done = threading.Event()

    def run(self) -> None:
        if not self._claim.acquire(blocking=False):
            return
        ctypes.memmove(self._dst.data_ptr(), self._src.data_ptr(), self._dst.numel())
        self._dst = self._src = None
        self._done.set()

    def finish(self) -> None:
        """Copy here unless a worker already claimed it; complete on return."""
        self.run()
        self._done.wait()


class _CopyWorkers:
    """Reuse copy threads; give a process at its thread limit time to recover."""

    retry_delay_s = 30

    def __init__(self):
        self._lock = threading.Lock()
        self._current = None
        self._retry_at = 0.0

    def get(self) -> tuple[Optional[ThreadPoolExecutor], int]:
        current = self._current
        if current is not None:
            return current
        with self._lock:
            if self._current is None:
                if self._retry_at and time.monotonic() < self._retry_at:
                    return None, 1
                threads = min(_MAX_COPY_THREADS, _available_cpus())
                pool = (
                    ThreadPoolExecutor(
                        max_workers=threads - 1, thread_name_prefix="mm-host-copy"
                    )
                    if threads > 1
                    else None
                )
                self._current = pool, threads
            return self._current

    def retire(self, pool: ThreadPoolExecutor) -> None:
        with self._lock:
            if self._current is None or self._current[0] is not pool:
                return
            pool.shutdown(wait=False, cancel_futures=True)
            self._retry_at = time.monotonic() + self.retry_delay_s
            self._current = None
            logger.warning(
                "Host copy workers cannot start; retrying in %d seconds.",
                self.retry_delay_s,
            )


_workers = _CopyWorkers()


def _reset_copy_workers() -> None:
    # A child inherits neither live worker threads nor a usable parent lock.
    global _workers
    _workers = _CopyWorkers()


if sys.platform == "linux":
    os.register_at_fork(after_in_child=_reset_copy_workers)


def _available_cpus() -> int:
    """CPUs this process may run on: its affinity, capped by its own cgroup's CPU quota."""
    if sys.platform != "linux":
        return os.cpu_count() or 1
    cpus = len(os.sched_getaffinity(0))
    quota = _cgroup_cpu_quota()
    return cpus if quota is None else max(1, min(cpus, quota))


def _cgroup_cpu_quota() -> Optional[int]:
    """The CPU quota set on this process's own cgroup, in whole CPUs.

    None if unlimited or unknown. Quotas on parent cgroups are deliberately not read.
    """
    try:
        with open(_PROC_CGROUP) as f:
            entries = [line.split(":", 2) for line in f.read().splitlines()]
        with open(_PROC_MOUNTINFO) as f:
            mounts = [_parse_mountinfo_line(line) for line in f.read().splitlines()]
    except (OSError, ValueError, IndexError):
        return None
    quotas = []
    for _, controllers, path in entries:
        if controllers == "":
            fstype, controller, read = "cgroup2", None, _read_cgroup_v2_quota
        elif "cpu" in controllers.split(","):
            fstype, controller, read = "cgroup", "cpu", _read_cgroup_v1_quota
        else:
            continue
        directories = _cgroup_directories(
            mounts, path=path, fstype=fstype, controller=controller
        )
        # Several mounts showing the path may cover one another, so none is trusted.
        if len(directories) != 1:
            continue
        mount_point, parts = directories[0]
        quota = read(os.path.join(mount_point, *parts))
        if quota is not None:
            quotas.append(quota)
    return min(quotas, default=None)


def _parse_mountinfo_line(line: str) -> tuple[str, str, str, set[str]]:
    """(root, mount point, fstype, super options) of one /proc/self/mountinfo line."""
    fields, _, tail = line.partition(" - ")
    fields, tail = fields.split(), tail.split()
    return (
        _unescape_mount_path(fields[3]),
        _unescape_mount_path(fields[4]),
        tail[0],
        set(tail[2].split(",")),
    )


def _unescape_mount_path(value: str) -> str:
    # mountinfo writes space, tab, newline and backslash as octal escapes.
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), value)


def _cgroup_directories(
    mounts: list[tuple[str, str, str, set[str]]],
    *,
    path: str,
    fstype: str,
    controller: Optional[str],
) -> list[tuple[str, list[str]]]:
    """Each mount point that shows `path`, with `path`'s parts below its mounted root."""
    directories = []
    for root, mount_point, mount_fstype, options in mounts:
        if mount_fstype != fstype or (controller and controller not in options):
            continue
        relative = os.path.relpath(path, root)
        if relative == ".." or relative.startswith("../"):
            continue
        parts = [part for part in relative.split("/") if part not in ("", ".")]
        directories.append((mount_point, parts))
    return directories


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
