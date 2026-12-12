"""Stop point for an external process checkpointer (e.g. CRIU) in a scheduler process.

With SGLANG_CHECKPOINT_STOP_DIR set, a scheduler process imports the modules that
open no GPU device, writes `scheduler.<pid>.stopped` there and waits for `resume`.
An image taken at that point holds no GPU state; the imports that open the driver
run after the restore. `resume` may carry KEY=VALUE lines, applied to the environment.
"""

import importlib
import logging
import os
import time
from contextlib import contextmanager

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

RESUME_FILE = "resume"
_GPU_DEVICE_PREFIX = "/dev/nvidia"
# Arbitrary; a restored process notices the resume file within one period.
_POLL_INTERVAL_S = 0.001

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
    """A process started inside this block stops at its stop point (if enabled)."""
    if envs.SGLANG_CHECKPOINT_STOP_DIR.get() is None:
        yield
        return
    with envs.SGLANG_CHECKPOINT_STOP_PENDING.override(True):
        yield


def stop_before_driver_imports() -> None:
    stop_dir = envs.SGLANG_CHECKPOINT_STOP_DIR.get()
    if stop_dir is None or not envs.SGLANG_CHECKPOINT_STOP_PENDING.get():
        return
    # The processes this one starts must not stop.
    envs.SGLANG_CHECKPOINT_STOP_PENDING.clear()

    start = time.perf_counter()
    num_imported = _preload(_preload_module_names())
    open_devices = _open_gpu_devices()
    if open_devices:
        raise RuntimeError(
            "A module imported before the checkpoint stop point opened a GPU device "
            f"({', '.join(open_devices)}); remove it from the preload list "
            "(SGLANG_CHECKPOINT_STOP_PRELOAD)."
        )
    logger.info(
        f"Checkpoint stop point: imported {num_imported} modules in "
        f"{time.perf_counter() - start:.2f}s, no GPU device open; "
        f"waiting for {RESUME_FILE!r} in {stop_dir}"
    )

    _write_marker(stop_dir=stop_dir, state="stopped")
    resume_path = os.path.join(stop_dir, RESUME_FILE)
    while not os.path.exists(resume_path):
        time.sleep(_POLL_INTERVAL_S)
    _apply_resume_env(resume_path)
    _write_marker(stop_dir=stop_dir, state="resumed")


def _preload_module_names() -> tuple[str, ...]:
    path = envs.SGLANG_CHECKPOINT_STOP_PRELOAD.get()
    if path is None:
        return _DEFAULT_PRELOAD_MODULES
    with open(path) as f:
        lines = (line.strip() for line in f)
        return tuple(line for line in lines if line and not line.startswith("#"))


def _preload(module_names: tuple[str, ...]) -> int:
    num_imported = 0
    for name in module_names:
        try:
            importlib.import_module(name)
        except ImportError:
            # Optional dependency, or a module another version does not have.
            continue
        num_imported += 1
    return num_imported


def _open_gpu_devices() -> list[str]:
    fd_dir = "/proc/self/fd"
    if not os.path.isdir(fd_dir):
        return []
    targets = set()
    for fd in os.listdir(fd_dir):
        try:
            target = os.readlink(os.path.join(fd_dir, fd))
        except OSError:
            # The fd of the listing itself is closed by now.
            continue
        if target.startswith(_GPU_DEVICE_PREFIX):
            targets.add(target)
    return sorted(targets)


def _apply_resume_env(resume_path: str) -> None:
    # What differs between the dumped process and this restore (e.g. CUDA_VISIBLE_DEVICES).
    with open(resume_path) as f:
        for line in f:
            key, sep, value = line.rstrip("\n").partition("=")
            if sep:
                os.environ[key] = value


def _write_marker(*, stop_dir: str, state: str) -> None:
    # Wall clock: the checkpointer compares it with its own timestamps.
    path = os.path.join(stop_dir, f"scheduler.{os.getpid()}.{state}")
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        f.write(f"{time.time():.6f}\n")
    os.replace(tmp_path, path)
