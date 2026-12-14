"""Optional CUDA placement for multi-tokenizer video workers.

Uvicorn workers are separate processes and do not have stable process indices.
Lease an ordinal using advisory locks; after a worker exits, its lease becomes
available to its replacement without requiring a supervisor restart.
"""

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None

_LEASE_DIR_ENV = "SGLANG_TOKENIZER_VIDEO_GPU_LEASE_DIR"
_lease_fd = None
_assigned_device = None


def validate_video_worker_devices(devices, worker_count, *, http2=False):
    """Validate logical CUDA IDs against tokenizer workers before serving."""
    if devices is None:
        return None
    if not isinstance(devices, list) or not devices:
        raise ValueError("video.worker_gpu_ids must be a nonempty list of CUDA device IDs")
    if any(type(device) is not int or device < 0 for device in devices):
        raise ValueError("video.worker_gpu_ids must contain nonnegative integers")
    if len(devices) != worker_count or worker_count < 2:
        raise ValueError(
            "video.worker_gpu_ids must have exactly one entry per tokenizer worker "
            "and requires --tokenizer-worker-num > 1"
        )
    if http2:
        raise ValueError("video.worker_gpu_ids is only supported with Uvicorn HTTP workers")
    if fcntl is None:
        raise ValueError("video.worker_gpu_ids currently requires POSIX file locking")
    return devices


@contextmanager
def video_worker_gpu_lease_scope(devices):
    """Give all Uvicorn children a private shared lease directory."""
    if devices is None:
        yield
        return

    previous = os.environ.get(_LEASE_DIR_ENV)
    with tempfile.TemporaryDirectory(prefix="sglang-video-gpus-") as directory:
        os.environ[_LEASE_DIR_ENV] = directory
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop(_LEASE_DIR_ENV, None)
            else:
                os.environ[_LEASE_DIR_ENV] = previous


def get_video_worker_device():
    """Return the assigned CUDA index in this process, if enabled."""
    return _assigned_device


def resolve_video_worker_device(default_device):
    """Prefer the process lease, including CUDA device zero, over the default."""
    device = get_video_worker_device()
    return default_device if device is None else device


def release_video_worker_device():
    """Release the slot on explicit shutdown (also released on process exit)."""
    global _lease_fd, _assigned_device
    if _lease_fd is not None:
        os.close(_lease_fd)
        _lease_fd = None
    _assigned_device = None


def assign_video_worker_device(devices, cuda):
    """Acquire the first free ordinal slot and use its configured CUDA device."""
    global _lease_fd, _assigned_device
    if devices is None:
        return None
    if _lease_fd is not None:
        return _assigned_device

    directory = os.environ.get(_LEASE_DIR_ENV)
    if not directory or not Path(directory).is_dir():
        raise RuntimeError("Tokenizer GPU lease directory is unavailable")
    available = cuda.device_count()
    if any(device >= available for device in devices):
        raise ValueError(
            f"video.worker_gpu_ids contains a device outside the {available} visible CUDA GPUs"
        )

    for slot, device in enumerate(devices):
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(Path(directory) / f"slot-{slot}.lock"), flags, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            continue
        except BaseException:
            os.close(fd)
            raise
        try:
            cuda.set_device(device)
        except BaseException:
            os.close(fd)
            raise

        _lease_fd = fd
        _assigned_device = device
        return device
    raise RuntimeError(
        "No free tokenizer worker GPU slot; worker count exceeds configured slots"
    )
