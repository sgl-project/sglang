"""Time a scheduler thread spends blocked on the GPU, timed at the CUDA API by a preloaded
library (gpu_wait.c), so no call site marks its waits."""

import ctypes
import hashlib
import logging
import os
import platform
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Optional

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_device, get_observability

logger = logging.getLogger(__name__)

_SOURCE = Path(__file__).with_name("gpu_wait.c")
_LIBRARY = "libsglang_gpu_wait.so"
_SYMBOL = "sglang_gpu_wait_ns"


def gpu_wait_enabled() -> bool:
    return (
        envs.SGLANG_ENABLE_METRICS_GPU_WAIT.get()
        and get_observability().enable_metrics
        and get_device().device == "cuda"
    )


def _build_library() -> Path:
    from sglang.kernels.jit.utils.compile.cache import cache_root

    digest = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:16]
    path = cache_root() / "gpu_wait" / f"{platform.machine()}-{digest}" / _LIBRARY
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    # Concurrent builds, also from hosts sharing the cache, rename their own file into place.
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        compiler = os.environ.get("CC", "cc")
        subprocess.run(
            [compiler, "-O2", "-fPIC", "-shared", "-o", tmp, str(_SOURCE), "-ldl"],
            check=True,
        )
        os.chmod(tmp, 0o755)  # mkstemp's 0600 would hide it from other cache users
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


@contextmanager
def preload_gpu_wait_library() -> Iterator[None]:
    """When enabled, subprocesses started inside the block preload the library."""
    if not gpu_wait_enabled():
        yield
        return
    try:
        library = str(_build_library())
    except (OSError, subprocess.CalledProcessError) as e:
        logger.warning(
            "SGLANG_ENABLE_METRICS_GPU_WAIT: building %s failed (%s); the wait_gpu "
            "stage stays empty.",
            _LIBRARY,
            e,
        )
        yield
        return
    preload = os.environ.get("LD_PRELOAD")
    os.environ["LD_PRELOAD"] = f"{library}:{preload}" if preload else library
    try:
        yield
    finally:
        if preload is None:
            del os.environ["LD_PRELOAD"]
        else:
            os.environ["LD_PRELOAD"] = preload


def gpu_wait_ns_reader() -> Optional[Callable[[], int]]:
    """Reads the calling thread's GPU wait in ns; None if the library is not loaded."""
    try:
        read = getattr(ctypes.CDLL(None), _SYMBOL)
    except AttributeError:
        logger.warning(
            "SGLANG_ENABLE_METRICS_GPU_WAIT is set but %s is not loaded in this "
            "process (a scheduler started as a Ray actor does not inherit the "
            "preload); the wait_gpu stage stays empty.",
            _LIBRARY,
        )
        return None
    read.restype = ctypes.c_uint64
    read.argtypes = []
    return read
