"""Stop point for an external process checkpointer (e.g. CRIU) in a scheduler process.

With SGLANG_CHECKPOINT_STOP_DIR set, a scheduler process imports the modules that
open no GPU device, writes `scheduler.<pid>.stopped` there and waits for `resume`.
An image taken at that point holds no GPU state; the imports that open the driver
run after the restore. `resume` may carry KEY=VALUE lines, applied to the environment
before those imports: a variable read later (e.g. CUDA_VISIBLE_DEVICES) takes the new
value, one a preloaded module read at import time keeps the launch value.
"""

import importlib
import os
import sys
import time
from collections.abc import Iterable
from contextlib import contextmanager

from sglang.srt.environ import EnvField, Envs, envs

RESUME_FILE = "resume"
# NVIDIA device nodes, and AMD's KFD and DRM render nodes.
_GPU_DEVICE_PREFIXES = ("/dev/nvidia", "/dev/kfd", "/dev/dri/")
# Arbitrary; a restored process notices the resume file within one period.
_POLL_INTERVAL_S = 0.01

# Imported before the stop point. Each opens no GPU device on import (measured on
# an NVIDIA host); sglang.srt.utils, flashinfer, tvm_ffi, sgl_kernel and deep_ep do.
_DEFAULT_PRELOAD_MODULES = (
    "numpy",
    "scipy",
    "sympy",
    "networkx",
    "torch",
    "torch.distributed",
    "torch.nn.functional",
    "torchvision",
    "triton",
    "tokenizers",
    "safetensors",
    "huggingface_hub",
    "transformers",
    "transformers.configuration_utils",
    "transformers.tokenization_utils_base",
    "transformers.models.auto",
    "transformers.image_utils",
    "compressed_tensors",
    "deep_gemm",
    "pydantic",
    "msgspec",
    "orjson",
    "fastapi",
    "starlette",
    "uvicorn",
    "uvloop",
    "aiohttp",
    "requests",
    "httpx",
    "openai",
    "zmq",
    "psutil",
    "PIL",
    "einops",
    "sentencepiece",
    "tiktoken",
    "jinja2",
    "yaml",
)


@contextmanager
def mark_scheduler_subprocess():
    """A process started inside this block stops at its stop point (if enabled).

    The mark is an environment variable, so a process another thread starts inside
    the block stops as well; SGLang starts its schedulers from one thread.
    """
    if envs.SGLANG_CHECKPOINT_STOP_DIR.get() is None:
        yield
        return
    with envs.SGLANG_CHECKPOINT_STOP_PENDING.override(True):
        yield


def reject_unmarked_scheduler_start(*, start_path: str) -> None:
    """Fail the start of schedulers that `mark_scheduler_subprocess` does not reach."""
    if envs.SGLANG_CHECKPOINT_STOP_DIR.get() is None:
        return
    raise RuntimeError(
        f"SGLANG_CHECKPOINT_STOP_DIR is set, but the schedulers of this configuration "
        f"are started by {start_path}, which has no checkpoint stop point; "
        "unset SGLANG_CHECKPOINT_STOP_DIR."
    )


def stop_before_driver_imports() -> None:
    stop_dir = envs.SGLANG_CHECKPOINT_STOP_DIR.get()
    if stop_dir is None or not envs.SGLANG_CHECKPOINT_STOP_PENDING.get():
        return
    # The processes this one starts must not stop.
    envs.SGLANG_CHECKPOINT_STOP_PENDING.clear()

    start = time.perf_counter()
    num_imported = _preload_without_gpu_devices(_preload_module_names())
    # Logging is not configured yet in this process, so the summary goes to the marker.
    _write_marker(
        stop_dir=stop_dir,
        state="stopped",
        detail=f"imported={num_imported} seconds={time.perf_counter() - start:.2f}",
    )
    _wait_for_resume(os.path.join(stop_dir, RESUME_FILE))
    _write_marker(stop_dir=stop_dir, state="resumed")


def _preload_module_names() -> tuple[str, ...]:
    path = envs.SGLANG_CHECKPOINT_STOP_PRELOAD.get()
    if path is None:
        return _DEFAULT_PRELOAD_MODULES
    with open(path) as f:
        lines = (line.strip() for line in f)
        return tuple(line for line in lines if line and not line.startswith("#"))


def _preload_without_gpu_devices(module_names: tuple[str, ...]) -> int:
    open_devices = _open_gpu_devices()
    if open_devices:
        raise RuntimeError(
            f"A GPU device ({', '.join(open_devices)}) is open before the checkpoint "
            "stop point imports its preload list."
        )
    num_imported = 0
    for name in module_names:
        newly_imported = name not in sys.modules
        try:
            importlib.import_module(name)
        except ImportError:
            # Optional dependency, or a module another version does not have.
            continue
        num_imported += 1
        if newly_imported and (open_devices := _open_gpu_devices()):
            raise RuntimeError(
                f"Importing {name!r} before the checkpoint stop point opened a GPU "
                f"device ({', '.join(open_devices)}); list the modules to preload "
                "without it in SGLANG_CHECKPOINT_STOP_PRELOAD."
            )
    return num_imported


def _open_gpu_devices() -> list[str]:
    fd_dir = "/proc/self/fd"
    if not os.path.isdir(fd_dir):
        return []
    targets = set()
    for fd in os.listdir(fd_dir):
        try:
            targets.add(os.readlink(os.path.join(fd_dir, fd)))
        except OSError:
            # The fd of the listing itself is closed by now.
            continue
    return _gpu_device_paths(targets)


def _gpu_device_paths(paths: Iterable[str]) -> list[str]:
    return sorted(path for path in paths if path.startswith(_GPU_DEVICE_PREFIXES))


def _wait_for_resume(resume_path: str) -> None:
    # Before the scheduler sets its parent-death signal: a parked process whose
    # launcher is gone would otherwise wait forever.
    parent_pid = os.getppid()
    while not os.path.exists(resume_path):
        if os.getppid() != parent_pid:
            raise RuntimeError(
                "The launcher exited while this scheduler waited at the checkpoint "
                "stop point."
            )
        time.sleep(_POLL_INTERVAL_S)
    _apply_resume_env(resume_path)


def _apply_resume_env(resume_path: str) -> None:
    # What differs between the dumped process and this restore (e.g. CUDA_VISIBLE_DEVICES).
    with open(resume_path) as f:
        for line in f:
            key, sep, value = line.rstrip("\n").partition("=")
            if sep:
                _set_env(key=key, value=value)


def _set_env(*, key: str, value: str) -> None:
    field = vars(Envs).get(key)
    if isinstance(field, EnvField):
        try:
            field.parse(value)
        except ValueError as e:
            raise ValueError(
                f"Invalid value for {key} in the checkpoint resume file: {e}"
            ) from None
        field.set(value)
    elif key.startswith("SGLANG_"):
        raise ValueError(
            f"{key} in the checkpoint resume file is not a registered SGLang "
            "environment variable."
        )
    else:
        os.environ[key] = value


def _write_marker(*, stop_dir: str, state: str, detail: str = "") -> None:
    # Wall clock: the checkpointer compares it with its own timestamps.
    path = os.path.join(stop_dir, f"scheduler.{os.getpid()}.{state}")
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        f.write(f"{time.time():.6f} {detail}".rstrip() + "\n")
    os.replace(tmp_path, path)
