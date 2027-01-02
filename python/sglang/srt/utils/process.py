# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Process lifecycle helpers: killing process trees, ulimits, CPU affinity."""

from __future__ import annotations

import ctypes
import itertools
import logging
import math
import multiprocessing
import multiprocessing.connection
import os
import re
import resource
import shutil
import signal
import sys
import time
from typing import Optional

import psutil

from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

__all__ = [
    "available_cpu_count",
    "kill_process_tree",
    "set_ulimit",
    "delete_directory",
    "set_gpu_proc_affinity",
    "kill_itself_when_parent_died",
    "resolve_failure_notification_parent",
    "notify_parent_of_failure",
    "disable_transparent_hugepages",
]

_PR_SET_THP_DISABLE = 41


def _still_holding_resources(procs):
    """Procs still holding GPU context, pinned memory or fds.

    A zombie has already had its resources freed by the kernel (only the exit
    status lingers), so it counts as gone; NoSuchProcess / OSError (see
    _wait_for_reap_or_raise) mean the same.
    """
    alive = []
    for p in procs:
        try:
            if p.is_running() and p.status() != psutil.STATUS_ZOMBIE:
                alive.append(p)
        except (psutil.NoSuchProcess, OSError):
            pass
    return alive


def _wait_for_reap_or_raise(procs, wait_timeout: float) -> None:
    """Wait for `procs` to exit; warn at ~10s, raise on `wait_timeout`.

    SIGKILL is asynchronous -- children hold GPU context, pinned memory and
    fds until the kernel reaps them. Raise on timeout so a stuck process
    surfaces instead of leaving a latent race.

    Polls /proc via is_running()/status() rather than psutil.wait_procs, whose
    os.pidfd_open path (used for non-child procs) raises OSError(EINVAL) against
    a just-killed process on some kernels and aborts the whole wait.
    """
    warn_at = min(10.0, wait_timeout / 2)
    deadline = time.monotonic() + wait_timeout
    warn_deadline = time.monotonic() + warn_at
    warned = False
    while True:
        alive = _still_holding_resources(procs)
        if not alive:
            return
        now = time.monotonic()
        if now >= deadline:
            raise RuntimeError(
                f"kill_process_tree: {len(alive)} process(es) not reaped within "
                f"{wait_timeout}s after SIGKILL; pids={[p.pid for p in alive]}"
            )
        if not warned and now >= warn_deadline:
            logger.warning(
                "kill_process_tree: %d process(es) still alive after %.1fs SIGKILL; "
                "continuing to wait up to %.1fs total. pids=%s",
                len(alive),
                warn_at,
                wait_timeout,
                [p.pid for p in alive],
            )
            warned = True
        time.sleep(0.1)


def kill_process_tree(
    parent_pid,
    include_parent: bool = True,
    skip_pid: int = None,
    wait_timeout: Optional[float] = 60,
    *,
    self_exit_code: int = 1,
):
    """Kill the process and all its child processes.

    `wait_timeout` (seconds) blocks until every killed process is reaped and
    raises `RuntimeError` on timeout. SIGKILL only queues the teardown, so
    returning without waiting leaves the GPU context, the pinned host memory
    and the ports held for seconds; pass `None` only where blocking is
    unacceptable, such as a `__del__`. The `parent_pid == os.getpid()` branch
    sends SIGKILL to itself and, if that does not terminate the process (e.g.
    Linux container PID 1 ignores self-sent SIGKILL), calls
    `os._exit(self_exit_code)` directly so failures do not report exit 0 and
    background-thread callers still terminate the process; it cannot wait for
    itself -- use `include_parent=False` if child reap must finish first.
    """
    logger.info(
        f"kill_process_tree called: parent_pid={parent_pid}, "
        f"include_parent={include_parent}, pid={os.getpid()}"
    )

    if parent_pid is None:
        parent_pid = os.getpid()
        include_parent = False

    try:
        itself = psutil.Process(parent_pid)
        children = itself.children(recursive=True)
    except psutil.NoSuchProcess:
        return

    killed = []
    for child in children:
        if child.pid == skip_pid:
            continue
        try:
            child.kill()
            killed.append(child)
        except psutil.NoSuchProcess:
            pass

    if include_parent:
        try:
            if parent_pid == os.getpid():
                itself.kill()
                # Linux container PID 1 ignores self-sent SIGKILL; exit the whole
                # process directly without flushing stdio (flushing from a SIGQUIT
                # handler or into a backpressured log pipe can deadlock).
                os._exit(self_exit_code)

            itself.kill()

            # Sometime processes cannot be killed with SIGKILL (e.g, PID=1 launched by kubernetes),
            # so we send an additional signal to kill them.
            itself.send_signal(signal.SIGQUIT)
            killed.append(itself)
        except psutil.NoSuchProcess:
            pass

    if wait_timeout is not None and killed:
        _wait_for_reap_or_raise(killed, wait_timeout)


def set_ulimit(target_soft_limit=65535):
    # number of open files
    resource_type = resource.RLIMIT_NOFILE
    current_soft, current_hard = resource.getrlimit(resource_type)

    if current_soft < target_soft_limit:
        try:
            resource.setrlimit(resource_type, (target_soft_limit, current_hard))
        except ValueError as e:
            logger.warning(f"Fail to set RLIMIT_NOFILE: {e}")

    # stack size
    resource_type = resource.RLIMIT_STACK
    current_soft, current_hard = resource.getrlimit(resource_type)
    target_soft_limit_stack_size = 1024 * target_soft_limit
    if current_soft < target_soft_limit_stack_size:
        try:
            resource.setrlimit(
                resource_type, (target_soft_limit_stack_size, current_hard)
            )
        except ValueError as e:
            logger.warning(f"Fail to set RLIMIT_STACK: {e}")


def delete_directory(dirpath):
    try:
        # This will remove the directory and all its contents
        shutil.rmtree(dirpath)
    except OSError as e:
        logger.warning("Failed to delete directory %s: %s", dirpath, e.strerror)


def available_cpu_count() -> int:
    """CPUs this process can keep busy: its affinity, capped by its cgroup's CPU quota.

    A container limited to a few CPUs still sees every host CPU in its affinity,
    which is what thread pools size themselves by.
    """
    if hasattr(os, "sched_getaffinity"):
        count = len(os.sched_getaffinity(0))
    else:
        count = os.cpu_count() or 1
    quota = _cgroup_cpu_quota()
    return count if quota is None else max(1, min(count, math.ceil(quota)))


_PROC_CGROUP = "/proc/self/cgroup"
_PROC_MOUNTINFO = "/proc/self/mountinfo"


def _cgroup_cpu_quota(
    *,
    proc_cgroup: str = _PROC_CGROUP,
    mountinfo: str = _PROC_MOUNTINFO,
) -> Optional[float]:
    """The CPU quota, in CPUs, set on this process's own cgroup.

    None if unlimited or unknown. A cgroup mount can expose a subtree of the
    hierarchy, so the process's path is taken relative to the mounted root that
    contains it. Quotas on parent cgroups are deliberately not read.
    """
    try:
        with open(proc_cgroup) as f:
            entries = [
                (controllers, path)
                for _, controllers, path in (
                    line.split(":", 2) for line in f.read().splitlines()
                )
            ]
        with open(mountinfo) as f:
            mounts = [_parse_mountinfo_line(line) for line in f.read().splitlines()]
    except (OSError, ValueError, IndexError):
        return None
    quotas = []
    for controllers, path in entries:
        if controllers == "":
            fstype, controller, read = "cgroup2", None, _read_cgroup2_quota
        elif "cpu" in controllers.split(","):
            fstype, controller, read = "cgroup", "cpu", _read_cgroup1_quota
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
    """Each mount point showing `path`, with `path`'s parts below that mount's root."""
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


def _read_cgroup2_quota(directory: str) -> Optional[float]:
    try:
        with open(os.path.join(directory, "cpu.max")) as f:
            quota, period = f.read().split()
    except (OSError, ValueError):
        return None
    return None if quota == "max" else int(quota) / int(period)


def _read_cgroup1_quota(directory: str) -> Optional[float]:
    try:
        with open(os.path.join(directory, "cpu.cfs_quota_us")) as f:
            quota = int(f.read())
        with open(os.path.join(directory, "cpu.cfs_period_us")) as f:
            period = int(f.read())
    except (OSError, ValueError):
        return None
    return None if quota <= 0 else quota / period


def set_gpu_proc_affinity(gpu_id: int):
    # current process
    pid = os.getpid()
    p = psutil.Process(pid)

    parallel = get_parallel()
    nnodes_per_tp_group = max(parallel.nnodes // parallel.pp_size, 1)
    tp_size_per_node = parallel.tp_size // nnodes_per_tp_group

    # total physical cores
    total_pcores = psutil.cpu_count(logical=False)
    # physical cores per TP (N.B. more Cores than GPUs on node)
    num_cores_bind = total_pcores // tp_size_per_node

    # able to handle multiple DP per node
    start_cpu_id = (gpu_id * num_cores_bind) % total_pcores
    end_cpu_id = start_cpu_id + num_cores_bind

    if psutil.cpu_count() != psutil.cpu_count(logical=False):
        # HT on
        lower_cpu_ids = [id for id in range(start_cpu_id, end_cpu_id)]
        upper_cpu_ids = [id + total_pcores for id in range(start_cpu_id, end_cpu_id)]
        bind_cpu_ids = list(itertools.chain(lower_cpu_ids, upper_cpu_ids))
    else:
        # HT off
        bind_cpu_ids = [id for id in range(start_cpu_id, end_cpu_id)]

    # set cpu_affinity to current process
    p.cpu_affinity(bind_cpu_ids)
    logger.info(f"Process {pid} gpu_id {gpu_id} is running on CPUs: {p.cpu_affinity()}")


def kill_itself_when_parent_died():
    if sys.platform == "linux":
        # sigkill this process when parent worker manager dies
        PR_SET_PDEATHSIG = 1
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
    elif sys.platform == "darwin":
        # macOS has no PR_SET_PDEATHSIG equivalent; the MLX backend provides a
        # kqueue-based watchdog that SIGKILLs this worker once it is orphaned.
        from sglang.srt.hardware_backend.mlx.parent_watchdog import (
            start_parent_death_watcher,
        )

        start_parent_death_watcher()
    else:
        logger.warning(
            "kill_itself_when_parent_died is only supported on linux and macOS."
        )


def disable_transparent_hugepages() -> bool:
    if sys.platform != "linux":
        logger.warning("Transparent huge pages can only be disabled on Linux.")
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        args = [ctypes.c_ulong(value) for value in (1, 0, 0, 0)]
        if libc.prctl(_PR_SET_THP_DISABLE, *args) != 0:
            logger.warning(
                "prctl(PR_SET_THP_DISABLE) failed: %s",
                os.strerror(ctypes.get_errno()),
            )
            return False
    except (OSError, AttributeError) as e:
        logger.warning(
            "Cannot disable transparent huge pages: prctl(PR_SET_THP_DISABLE) is "
            "unavailable in libc (%s). THP stays enabled for this process.",
            e,
        )
        return False
    return True


def _multiprocessing_parent_alive(mp_parent) -> bool:
    """Whether the multiprocessing parent recorded at spawn time is alive.

    The parent sentinel becomes readable when the launcher exits, so a
    readable sentinel means the launcher is gone even if its PID has since
    been reused by an unrelated process. `multiprocessing.connection.wait`
    is the sanctioned way to poll a sentinel (see `Process.sentinel`).
    """
    sentinel = getattr(mp_parent, "sentinel", None)
    if sentinel is None:
        # No liveness channel for this start method: fall back to whether
        # the recorded PID still exists.
        try:
            return psutil.Process(mp_parent.pid).is_running()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return False
    try:
        return not multiprocessing.connection.wait([sentinel], timeout=0)
    except Exception:
        # Liveness cannot be determined; never signal a PID we cannot
        # prove is the launcher.
        return False


def resolve_failure_notification_parent() -> Optional[psutil.Process]:
    """Return the launcher to notify (SIGQUIT) when this worker fails.

    Workers are spawned by the launcher via multiprocessing, so the true
    supervisor is `multiprocessing.parent_process()`, which multiprocessing
    records at spawn time. `psutil.Process().parent()` instead reflects the
    *current* OS parent: if the launcher dies while the worker is still
    importing modules, the kernel reparents the worker to PID 1 and the
    failure notification would SIGQUIT init (see #41539).

    Returns None when there is no live launcher to notify. Outside
    multiprocessing, falls back to the OS parent, which also preserves
    notifying a legitimate PID-1 launcher.
    """
    mp_parent = multiprocessing.parent_process()
    if mp_parent is not None:
        if not _multiprocessing_parent_alive(mp_parent):
            return None
        try:
            return psutil.Process(mp_parent.pid)
        except psutil.NoSuchProcess:
            return None
    try:
        return psutil.Process().parent()
    except psutil.NoSuchProcess:
        return None


def notify_parent_of_failure() -> bool:
    """Send SIGQUIT to the launcher that spawned this worker, if it is alive.

    Returns True when the signal was sent. Returns False (and sends nothing)
    when the launcher is already gone, so an orphaned worker never signals
    PID 1 (see #41539).
    """
    parent = resolve_failure_notification_parent()
    if parent is None:
        logger.warning(
            "Skipping failure notification: launcher process is gone; "
            "not signalling PID 1."
        )
        return False
    try:
        parent.send_signal(signal.SIGQUIT)
    except psutil.NoSuchProcess:
        # The launcher exited after the liveness check; nothing to notify.
        return False
    return True
