# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/utils.py

import collections
import contextlib
import csv
import ctypes
import functools
import gc
import importlib.metadata
import inspect
import os
import re
import signal
import sys
import threading
from collections.abc import Iterator

import psutil


def local_media_subprocess_env() -> dict[str, str]:
    """Local codecs need system paths and execution settings, not service credentials."""
    keys = (
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "WINDIR",
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "DYLD_FALLBACK_LIBRARY_PATH",
        "TMPDIR",
        "TMP",
        "TEMP",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "NVIDIA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "OMP_NUM_THREADS",
        "OMP_THREAD_LIMIT",
    )
    return {key: value for key in keys if (value := os.environ.get(key)) is not None}


def kill_itself_when_parent_died() -> None:
    if sys.platform != "linux":
        return

    # keep GPU workers tied to the CLI process even if the parent is SIGKILLed
    PR_SET_PDEATHSIG = 1
    # Capture parent before arming PDEATHSIG: if the parent already died in the
    # fork->prctl window, PDEATHSIG won't fire, so detect the reparent explicitly.
    parent_pid = os.getppid()
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    # getppid() changing means we were reparented (parent gone). Comparing to the
    # captured pid instead of "== 1" avoids self-killing when PID 1 is the real
    # parent (e.g. running as a container's init process).
    if os.getppid() != parent_pid:
        os.kill(os.getpid(), signal.SIGKILL)


def use_thread_lock_for_tqdm() -> None:
    """Keep tqdm off its default multiprocessing RLock, a POSIX semaphore.

    A worker killed by SIGTERM or PDEATHSIG never unlinks it, so shutdown prints
    resource_tracker's "leaked semaphore objects" warning.
    """
    from tqdm import tqdm

    tqdm.set_lock(threading.RLock())


def hold_nvml() -> None:
    """Keep one NVML initialization for this process's lifetime.

    NVML counts initializations: while one is held, the nvmlInit / nvmlShutdown
    pairs of the platform, NUMA and device probes during startup only update
    the count. Unheld, each pair initializes the driver library again, and the
    ranks starting together serialize on it (8 ranks x 8 pairs: 2.7 s each on
    8x B200, 0.07 s with one held).
    """
    try:
        ctypes.CDLL("libnvidia-ml.so.1").nvmlInit_v2()
    except OSError:
        pass  # not an NVIDIA host


def init_gpu_drivers() -> None:
    """Hold NVML and initialize CUDA, which creates no context.

    Both calls release the GIL, so a thread can run them while the process
    imports. A later initialization waits for this one and returns at once.
    """
    hold_nvml()
    with contextlib.suppress(OSError):  # not an NVIDIA host
        ctypes.CDLL("libcuda.so.1").cuInit(0)


def _distribution_name(dist: importlib.metadata.Distribution) -> str:
    # dist.metadata["Name"] parses all other headers too.
    text = dist.read_text("METADATA") or dist.read_text("PKG-INFO") or ""
    found = re.search(r"^Name:[ \t]*(\S+)[ \t]*$", text, re.IGNORECASE | re.MULTILINE)
    return found[1] if found else dist.metadata["Name"]


def _packages_distributions() -> dict[str, list[str]]:
    # To learn the top-level names of a distribution without top_level.txt,
    # importlib.metadata.packages_distributions looks up each of its files on disk.
    # One existing file of a name is enough.
    packages = collections.defaultdict(list)
    for dist in importlib.metadata.distributions():
        names = (dist.read_text("top_level.txt") or "").split()
        if not names:
            record = dist.read_text("RECORD")
            paths = (
                [row[0] for row in csv.reader(record.splitlines())]
                if record
                else map(str, dist.files or ())
            )
            names = set()
            for path in paths:
                top, nested, _ = path.partition("/")
                name = top if nested else inspect.getmodulename(path)
                if (
                    name
                    and "." not in name
                    and name not in names
                    and dist.locate_file(path).exists()
                ):
                    names.add(name)
        if names:
            dist_name = _distribution_name(dist)
        for name in names:
            packages[name].append(dist_name)
    return dict(packages)


@contextlib.contextmanager
def cache_package_distributions() -> Iterator[None]:
    """Share the expensive distribution scan during worker imports only."""
    original = importlib.metadata.packages_distributions
    # Python 3.10 reads one file per distribution, which is faster still.
    cached = functools.cache(
        _packages_distributions if sys.version_info >= (3, 11) else original
    )

    def snapshot():
        if cached is None:
            # An importer may retain a direct reference to the temporary wrapper.
            return original()
        return {name: providers.copy() for name, providers in cached().items()}

    importlib.metadata.packages_distributions = snapshot
    try:
        yield
    finally:
        importlib.metadata.packages_distributions = original
        cached = None


_full_gc_lock = threading.Lock()
_full_gc_deferrals = 0
_gc_thresholds = gc.get_threshold()
# The largest third threshold the collector accepts, a C int, so never reached.
_NO_FULL_GC = 2**31 - 1


@contextlib.contextmanager
def defer_full_gc_for_imports(young: bool = False) -> Iterator[None]:
    """Run no automatic full garbage collection while a process imports its runtime.

    Imports create long-lived modules, classes and functions and little garbage,
    yet each full collection traces the whole growing heap, and how many of them
    fall inside an import depends on the import order rather than on the work
    done. Young collections still run, so short-lived cyclic garbage is freed as
    usual. Restoring the entry thresholds lets automatic full collections resume
    after the block; nested or concurrent blocks restore them when the last one
    exits.

    ``young`` defers the young collections too. It is for a block that ends with
    ``gc.freeze()``: otherwise the first collection after it traces every new object.
    """
    global _full_gc_deferrals, _gc_thresholds
    # Python 3.14.0-3.14.4 uses incremental GC and ignores threshold2
    if (3, 14) <= sys.version_info < (3, 14, 5):
        yield
        return

    pid = os.getpid()
    with _full_gc_lock:
        if _full_gc_deferrals == 0:
            _gc_thresholds = gc.get_threshold()
            first = _NO_FULL_GC if young else _gc_thresholds[0]
            gc.set_threshold(first, _gc_thresholds[1], _NO_FULL_GC)
        _full_gc_deferrals += 1
    try:
        yield
    finally:
        # A child forked inside the block restored the thresholds at fork.
        if os.getpid() == pid:
            with _full_gc_lock:
                _full_gc_deferrals -= 1
                if _full_gc_deferrals == 0:
                    gc.set_threshold(*_gc_thresholds)


def _restore_gc_thresholds_in_forked_child() -> None:
    # The parent restores the thresholds in the parent only, so a child forked
    # inside the block would otherwise never run a full collection.
    global _full_gc_lock, _full_gc_deferrals
    _full_gc_lock = threading.Lock()
    if _full_gc_deferrals:
        _full_gc_deferrals = 0
        gc.set_threshold(*_gc_thresholds)


os.register_at_fork(after_in_child=_restore_gc_thresholds_in_forked_child)


def kill_process_tree(
    parent_pid,
    include_parent: bool = True,
    skip_pid: int = None,
    wait_timeout: float | None = 10,
):
    """Kill a process tree and wait for its resources to be released.

    SIGKILL is asynchronous. Waiting prevents a subsequent server test from
    racing the old process for ports or accelerator resources. Pass ``None``
    only in a context where blocking is not acceptable.
    """
    # Remove sigchld handler to avoid spammy logs.
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)

    if parent_pid is None:
        parent_pid = os.getpid()
        include_parent = False

    try:
        itself = psutil.Process(parent_pid)
    except psutil.NoSuchProcess:
        return

    children = itself.children(recursive=True)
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
                sys.exit(0)

            itself.kill()

            # Sometime processes cannot be killed with SIGKILL (e.g, PID=1 launched by kubernetes),
            # so we send an additional signal to kill them.
            itself.send_signal(signal.SIGQUIT)
            killed.append(itself)
        except psutil.NoSuchProcess:
            pass

    if wait_timeout is not None and killed:
        _, alive = psutil.wait_procs(killed, timeout=wait_timeout)
        if alive:
            raise RuntimeError(
                f"kill_process_tree: {len(alive)} process(es) did not exit "
                f"within {wait_timeout}s; pids={[process.pid for process in alive]}"
            )
