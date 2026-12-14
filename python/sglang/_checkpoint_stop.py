"""Stop point for an external process checkpointer (e.g. CRIU).

With SGLANG_CHECKPOINT_STOP_DIR set, no process of the server holds GPU state when
the launcher writes `launcher.<pid>.stopped`. A scheduler or detokenizer process
imports the modules that open no GPU device, writes `<role>.<pid>.stopped` there and
waits for `resume`; the imports that open the driver run after the restore. `resume`
may carry KEY=VALUE lines, applied to the environment before those imports: a variable
read later (e.g. CUDA_VISIBLE_DEVICES) takes the new value, one a preloaded module read
at import time keeps the launch value. The launcher resolves the server arguments and
starts these processes without opening the driver: a short-lived child answers its
CUDA device queries.
"""

import functools
import importlib
import json
import logging
import multiprocessing
import os
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from multiprocessing.reduction import ForkingPickler

from sglang.srt.environ import EnvField, Envs, envs

logger = logging.getLogger(__name__)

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

# torch.cuda queries the launcher answers from a child process,
# until CUDA is initialized in the launcher.
_ANSWERED_CUDA_QUERIES = (
    "is_available",
    "device_count",
    "current_device",
    "get_device_properties",
    "get_device_name",
    "get_device_capability",
)
# The same torch calls, run in a child process with the launcher's environment.
_CUDA_QUERY_SCRIPT = """
import json
import torch

devices = []
if torch.cuda.is_available():
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        fields = {}
        for name in dir(props):
            value = getattr(props, name)
            if not name.startswith("_") and not callable(value):
                ok = isinstance(value, (bool, int, float, str))
                fields[name] = value if ok else str(value)
        devices.append(fields)
print(json.dumps({"available": torch.cuda.is_available(), "devices": devices}))
"""

# Started inside `mark_stopping_subprocess`; listed in the launcher's marker.
_stopping_pids: list[int] = []
# Import trace of the launcher until its marker: names where a GPU device appeared.
_tracing_imports = False
_last_import = None
_first_gpu_open = None
# Puts the original torch.cuda queries back; set while the launcher answers them.
_restore_cuda_queries = None
# Variables set in the launcher only; the processes it starts detect these themselves.
_launcher_only_env: dict[str, str] = {}


@contextmanager
def mark_stopping_subprocess(role: str):
    """A process started inside this block stops at its stop point (if enabled).

    The mark is an environment variable, so a process another thread starts inside
    the block stops as well; SGLang starts these processes from one thread.
    """
    if envs.SGLANG_CHECKPOINT_STOP_DIR.get() is None:
        yield
        return
    started_before = {proc.pid for proc in multiprocessing.active_children()}
    # Binding under numactl needs the launcher's NVML query; a stopped
    # scheduler binds itself after the restore, on the GPU it then has.
    with (
        envs.SGLANG_CHECKPOINT_STOP_PENDING.override(role),
        envs.SGLANG_NUMA_BIND_V2.override(False),
        _without_launcher_only_env(),
    ):
        yield
    _stopping_pids.extend(
        proc.pid
        for proc in multiprocessing.active_children()
        if proc.pid not in started_before
    )


def start_stopping_subprocess(
    *, role: str, target: Callable, args: tuple, kwargs: dict | None = None
) -> multiprocessing.Process:
    """Start `target(*args, **kwargs)` in a process that stops at its stop point."""
    if envs.SGLANG_CHECKPOINT_STOP_DIR.get() is None:
        proc = multiprocessing.Process(target=target, args=args, kwargs=kwargs or {})
        proc.start()
        return proc
    # The child stops while it imports sglang, before it reads the rest of its process
    # object; one larger than a pipe buffer would block start() until the restore.
    # So the arguments follow from a thread, which the child drains after the restore.
    reader, writer = multiprocessing.Pipe(duplex=True)
    proc = multiprocessing.Process(
        target=run_with_args_from_pipe, args=(target, reader)
    )
    with mark_stopping_subprocess(role):
        proc.start()
    reader.close()
    # Pickled here: the caller may change the arguments after this returns.
    payload = ForkingPickler.dumps((args, kwargs or {}))
    threading.Thread(
        target=_send_and_close, args=(writer, payload), daemon=True
    ).start()
    return proc


def _send_and_close(pipe, payload: bytes) -> None:
    with pipe:
        pipe.send_bytes(payload)


def run_with_args_from_pipe(target: Callable, pipe) -> None:
    args, kwargs = pipe.recv()
    pipe.close()
    target(*args, **kwargs)


def reject_unmarked_scheduler_start(*, start_path: str) -> None:
    """Fail the start of schedulers that `mark_stopping_subprocess` does not reach."""
    if envs.SGLANG_CHECKPOINT_STOP_DIR.get() is None:
        return
    raise RuntimeError(
        f"SGLANG_CHECKPOINT_STOP_DIR is set, but the schedulers of this configuration "
        f"are started by {start_path}, which has no checkpoint stop point; "
        "unset SGLANG_CHECKPOINT_STOP_DIR."
    )


def decline_unsupported_model(server_args) -> None:
    """Start without the stop point (a plain start) unless the model is Muse Spark."""
    stop_dir = envs.SGLANG_CHECKPOINT_STOP_DIR.get()
    if stop_dir is None:
        return
    # Local imports: this module loads with `import sglang`, before the launcher
    # has resolved anything.
    from sglang.srt.arg_groups.model_override_base import model_config_of
    from sglang.srt.layers.layernorm_sp import is_muse_spark_architecture

    architectures = model_config_of(server_args).hf_config.architectures
    architecture = architectures[0] if architectures else None
    if is_muse_spark_architecture(architecture):
        return
    reason = (
        f"model architecture {architecture!r}: the checkpoint stop point "
        "currently supports Muse Spark only"
    )
    logger.warning("%s; starting without it.", reason)
    # What the launcher starts from now on is a plain start; the marker tells the
    # checkpointer that no image will follow.
    _end_driver_free_start()
    _write_marker(stop_dir=stop_dir, role="launcher", state="disabled", detail=reason)
    envs.SGLANG_CHECKPOINT_STOP_DIR.clear()


def stop_before_driver_imports() -> None:
    stop_dir = envs.SGLANG_CHECKPOINT_STOP_DIR.get()
    if stop_dir is None:
        return
    role = envs.SGLANG_CHECKPOINT_STOP_PENDING.get()
    if role is None:
        _run_on_without_driver()
        return
    # The processes this one starts must not stop.
    envs.SGLANG_CHECKPOINT_STOP_PENDING.clear()

    start = time.perf_counter()
    num_imported = _preload_without_gpu_devices(_preload_module_names())
    # Logging is not configured yet in this process, so the summary goes to the marker.
    _write_marker(
        stop_dir=stop_dir,
        role=role,
        state="stopped",
        detail=f"imported={num_imported} seconds={time.perf_counter() - start:.2f}",
    )
    _wait_for_resume(os.path.join(stop_dir, RESUME_FILE))
    _write_marker(stop_dir=stop_dir, role=role, state="resumed")
    # What this process starts from now on is not part of the image.
    envs.SGLANG_CHECKPOINT_STOP_DIR.clear()


def finish_launcher_stop() -> None:
    """Fail if the launcher or a child holds a GPU device, else write its marker.

    Called once the launcher has started every process of the image and only waits
    for the schedulers; a checkpointer may dump the tree after the marker appears.
    """
    stop_dir = envs.SGLANG_CHECKPOINT_STOP_DIR.get()
    if stop_dir is None:
        return
    _end_driver_free_start()
    held = _gpu_devices_of_launcher_tree()
    if held:
        raise RuntimeError(
            "SGLANG_CHECKPOINT_STOP_DIR is set, but at the checkpoint stop point "
            + "; ".join(held)
        )
    _write_marker(
        stop_dir=stop_dir,
        role="launcher",
        state="stopped",
        detail="stopping=" + ",".join(str(pid) for pid in _stopping_pids),
    )
    # What the launcher starts from now on is not part of the image.
    envs.SGLANG_CHECKPOINT_STOP_DIR.clear()


def cuda_queries_answered() -> bool:
    """Whether this process answers torch.cuda device queries without the driver."""
    return _restore_cuda_queries is not None


def _end_driver_free_start() -> None:
    global _tracing_imports, _restore_cuda_queries
    _tracing_imports = False
    if _restore_cuda_queries is not None:
        _restore_cuda_queries()
        _restore_cuda_queries = None
    for key in _launcher_only_env:
        os.environ.pop(key, None)
    _launcher_only_env.clear()


def _run_on_without_driver() -> None:
    global _tracing_imports, _restore_cuda_queries
    _restore_cuda_queries = _answer_cuda_queries_from_child()
    # CuTe DSL reads its target arch from here instead of calling cuInit.
    if "CUTE_DSL_ARCH" not in os.environ and (arch := _cute_dsl_arch()) is not None:
        _launcher_only_env["CUTE_DSL_ARCH"] = arch
        os.environ.update(_launcher_only_env)
    _tracing_imports = True
    sys.addaudithook(_trace_gpu_device_open)


def _answer_cuda_queries_from_child() -> Callable[[], None]:
    import torch

    cuda = torch.cuda
    originals = {name: getattr(cuda, name) for name in _ANSWERED_CUDA_QUERIES}
    answers = {
        "is_available": lambda: _cuda_snapshot()["available"],
        "device_count": lambda: len(_cuda_snapshot()["devices"]),
        # torch's current device before CUDA is initialized.
        "current_device": lambda: 0,
        "get_device_properties": _device_properties,
        "get_device_name": lambda device=None: _device_properties(device).name,
        "get_device_capability": lambda device=None: (
            _device_properties(device).major,
            _device_properties(device).minor,
        ),
    }

    def answered(name):
        @functools.wraps(originals[name])
        def query(*args, **kwargs):
            if cuda.is_initialized():
                return originals[name](*args, **kwargs)
            return answers[name](*args, **kwargs)

        return query

    for name in _ANSWERED_CUDA_QUERIES:
        setattr(cuda, name, answered(name))

    def restore():
        for name, query in originals.items():
            setattr(cuda, name, query)

    return restore


def _cute_dsl_arch() -> str | None:
    devices = _cuda_snapshot()["devices"]
    if not devices:
        return None
    # CuTe DSL's own naming of device 0 (cutlass.base_dsl.env_manager.detect_gpu_arch).
    major, minor = devices[0]["major"], devices[0]["minor"]
    return f"sm_{major}{minor}{'a' if major >= 9 else ''}"


@contextmanager
def _without_launcher_only_env():
    for key in _launcher_only_env:
        os.environ.pop(key, None)
    try:
        yield
    finally:
        os.environ.update(_launcher_only_env)


def _device_properties(device=None) -> types.SimpleNamespace:
    import torch

    devices = _cuda_snapshot()["devices"]
    index = torch.cuda._get_device_index(device, optional=True)
    if not 0 <= index < len(devices):
        raise AssertionError("Invalid device id")
    return types.SimpleNamespace(**devices[index])


@functools.lru_cache(maxsize=1)
def _cuda_snapshot() -> dict:
    result = subprocess.run(
        [sys.executable, "-c", _CUDA_QUERY_SCRIPT],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "The CUDA device query for the checkpoint stop point failed: "
            f"{result.stderr.strip()}"
        )
    return json.loads(result.stdout.splitlines()[-1])


def _trace_gpu_device_open(event: str, args: tuple) -> None:
    # Audit hooks cannot be removed; the trace ends at the launcher's marker.
    global _last_import, _first_gpu_open
    if event != "import" or not _tracing_imports:
        return
    if _first_gpu_open is None and (open_devices := _open_gpu_devices()):
        _first_gpu_open = (
            f"{', '.join(open_devices)} (first seen before importing {args[0]!r}, "
            f"after importing {_last_import!r})"
        )
    _last_import = args[0]


def _gpu_devices_of_launcher_tree() -> list[str]:
    import psutil

    held = []
    if open_devices := _open_gpu_devices():
        where = _first_gpu_open or (
            f"{', '.join(open_devices)} (opened after importing {_last_import!r})"
        )
        held.append(f"the launcher holds the GPU device {where}")
    for child in psutil.Process().children(recursive=True):
        try:
            child_devices = _open_gpu_devices(pid=child.pid)
            name = child.name()
        except psutil.NoSuchProcess:
            continue
        if child_devices:
            held.append(
                f"process {child.pid} ({name}) holds {', '.join(child_devices)}"
            )
    return held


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


def _open_gpu_devices(pid: int | str = "self") -> list[str]:
    fd_dir = f"/proc/{pid}/fd"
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
                "The launcher exited while this process waited at the checkpoint "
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


def _write_marker(*, stop_dir: str, role: str, state: str, detail: str = "") -> None:
    # Wall clock: the checkpointer compares it with its own timestamps.
    path = os.path.join(stop_dir, f"{role}.{os.getpid()}.{state}")
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        f.write(f"{time.time():.6f} {detail}".rstrip() + "\n")
    os.replace(tmp_path, path)
