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
"""CUDA core dump and py-spy dump utilities."""

from __future__ import annotations

import ctypes
import logging
import os
import platform
import subprocess
import sys
import time
from errno import ENXIO
from pathlib import Path
from typing import List

import psutil

logger = logging.getLogger(__name__)

# Yama's prctl option and "any process" value, from <linux/prctl.h>.
_PR_SET_PTRACER = 0x59616D61
_PR_SET_PTRACER_ANY = ctypes.c_ulong(-1)


def allow_pyspy_attach() -> None:
    """Let any same-user process ptrace this one under Yama ptrace_scope=1."""
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(_PR_SET_PTRACER, _PR_SET_PTRACER_ANY, 0, 0, 0) != 0:
            logger.debug(
                "prctl(PR_SET_PTRACER_ANY) failed: %s", os.strerror(ctypes.get_errno())
            )
    except (OSError, AttributeError) as e:
        logger.debug("prctl(PR_SET_PTRACER_ANY) unavailable: %s", e)


def _process_cwd(proc: psutil.Process) -> Path:
    try:
        return Path(proc.cwd())
    except (psutil.Error, OSError):
        return Path.cwd()


def _default_cuda_coredump_pipe_names(pid: int) -> tuple[str, str]:
    """FIFO names to try when ``CUDA_COREDUMP_PIPE`` is unset.

    libcuda creates ``corepipe_%h_%p``. The CUDA-GDB guide documents
    ``corepipe.cuda.%h.%p``, which is not the FIFO the driver opens.
    """
    host = platform.node()
    pid_s = str(pid)
    return (f"corepipe_{host}_{pid_s}", f"corepipe.cuda.{host}.{pid_s}")


def _is_fifo(path: Path) -> bool:
    try:
        return path.is_fifo()
    except OSError:
        return False


def _resolve_cuda_coredump_pipe_path(proc: psutil.Process) -> Path:
    pipe_template = os.environ.get("CUDA_COREDUMP_PIPE")
    if pipe_template is None:
        # Prefer the FIFO the driver actually created. Fall back to the
        # documented name for a driver that follows the CUDA-GDB guide.
        directory = _process_cwd(proc)
        driver_name, documented_name = _default_cuda_coredump_pipe_names(proc.pid)
        for name in (driver_name, documented_name):
            candidate = directory / name
            if _is_fifo(candidate):
                return candidate
        return directory / driver_name

    pipe_path = (
        pipe_template.replace("%h", platform.node())
        .replace("%p", str(proc.pid))
        .replace("%t", str(int(time.time())))
    )
    path = Path(pipe_path)
    if path.is_absolute():
        return path
    return _process_cwd(proc) / path


def _is_sglang_scheduler_process(proc: psutil.Process) -> bool:
    try:
        proc_title = " ".join(proc.cmdline())
    except (psutil.Error, OSError):
        return False
    return proc_title.startswith("sglang::scheduler")


def collect_scheduler_processes() -> List[psutil.Process]:
    current = psutil.Process()
    return [
        proc
        for proc in current.children(recursive=True)
        if _is_sglang_scheduler_process(proc)
    ]


def pyspy_dump_schedulers(scheduler_only=False):
    """py-spy dump on all scheduler in a local node."""
    if scheduler_only:
        procs = collect_scheduler_processes()
        if not procs:
            logger.error("No sglang scheduler processes found for py-spy dump.")
            return
        pids = [proc.pid for proc in procs]
    else:
        pids = [psutil.Process().pid]
    for pid in pids:
        for attempt, native_flag in enumerate(["--native", ""]):
            try:
                args = [
                    "py-spy",
                    "dump",
                    *([native_flag] if native_flag else []),
                    "--pid",
                    str(pid),
                ]
                cmd = " ".join(args)
                result = subprocess.run(
                    args, capture_output=True, text=True, check=True
                )
                logger.error(f"Pyspy dump for PID {pid} ({cmd}):\n{result.stdout}")
                break
            except (subprocess.CalledProcessError, OSError) as e:
                logger.error(f"Pyspy failed ({cmd}). Error: {getattr(e, 'stderr', e)}")
                if attempt == 1:
                    logger.error(f"All pyspy dump attempts failed for PID {pid}.")


def trigger_cuda_user_coredump(scheduler_only=False):
    """Trigger CUDA user-induced GPU core dumps by writing to coredump pipes."""
    if os.environ.get("CUDA_ENABLE_USER_TRIGGERED_COREDUMP") != "1":
        logger.error(
            "CUDA user-triggered coredump is not enabled. Set "
            "CUDA_ENABLE_USER_TRIGGERED_COREDUMP=1 before CUDA initialization."
        )

    if scheduler_only:
        procs = collect_scheduler_processes()
        if not procs:
            logger.error("No sglang scheduler processes found for CUDA coredump.")
            return
    else:
        procs = [psutil.Process()]

    for proc in procs:
        pipe_path = _resolve_cuda_coredump_pipe_path(proc)
        try:
            fd = os.open(pipe_path, os.O_WRONLY | os.O_NONBLOCK)
            try:
                os.write(fd, b"1")
            finally:
                os.close(fd)
            logger.error(
                "Triggered CUDA user coredump for PID %s via %s",
                proc.pid,
                pipe_path,
            )
        except FileNotFoundError:
            logger.error(
                "CUDA coredump pipe not found for PID %s: %s. Ensure "
                "CUDA_ENABLE_USER_TRIGGERED_COREDUMP=1 was set before this "
                "process initialized CUDA.",
                proc.pid,
                pipe_path,
            )
        except OSError as e:
            if e.errno == ENXIO:
                logger.error(
                    "CUDA coredump pipe has no reader for PID %s: %s",
                    proc.pid,
                    pipe_path,
                )
            else:
                logger.exception(
                    "Failed to trigger CUDA user coredump for PID %s via %s",
                    proc.pid,
                    pipe_path,
                )
