import contextlib
import os
import sys
import threading
from dataclasses import dataclass
from multiprocessing import spawn

# Set in the child only. Keep this module free of imports that initialize CUDA.
worker_gpu: tuple[int, str] | None = None


@dataclass
class MediaWorkerApp:
    """Uvicorn factory that isolates the GPU before loading user or server code."""

    path: str
    devices: tuple[tuple[int, str], ...]
    launcher: dict
    device: tuple[int, str] | None = None

    def __call__(self):
        import logging

        from uvicorn import config

        try:
            return self._load()
        except Exception:
            # Report setup errors as startup failures so the supervisor does
            # not keep retrying a broken assignment or an invalid app path.
            logging.getLogger("uvicorn.error").exception("Media worker startup failed")
            raise SystemExit(getattr(config, "STARTUP_FAILURE", 3))

    def _load(self):
        import ctypes

        from uvicorn.importer import import_from_string

        global worker_gpu
        count = ctypes.c_int()
        status = ctypes.CDLL("libcuda.so.1").cuDeviceGetCount(ctypes.byref(count))
        if status != 3:  # CUDA_ERROR_NOT_INITIALIZED
            raise RuntimeError(
                "Cannot safely change CUDA_VISIBLE_DEVICES "
                f"(cuDeviceGetCount status={status}). Move CUDA calls into "
                'if __name__ == "__main__":'
            )
        if self.device is None:
            raise RuntimeError("Missing media worker GPU assignment")
        worker_gpu = self.device
        os.environ["CUDA_VISIBLE_DEVICES"] = worker_gpu[1]
        # Preserve custom launchers, including module-level CUDA calls.
        spawn.prepare(self.launcher)
        return import_from_string(self.path)


@contextlib.contextmanager
def worker_app(path, devices, workers):
    if devices is None:
        with skip_main_reimport_in_spawned_workers():
            yield path
        return
    if len(devices) != workers:
        raise ValueError("Expected one GPU assignment per tokenizer worker")
    app = MediaWorkerApp(path, tuple(devices), {})
    with skip_main_reimport_in_spawned_workers(app):
        yield app


def _launched_by_sglang_entrypoint() -> bool:
    main = sys.modules["__main__"]
    if main.__spec__ is not None:
        return main.__spec__.name == "sglang.launch_server"
    # __file__ is unset in an interactive session.
    return os.path.basename(vars(main).get("__file__") or "") == "sglang"


@contextlib.contextmanager
def skip_main_reimport_in_spawned_workers(app=None):
    """Do not re-run sglang's launcher as __main__ in spawned uvicorn workers.

    The re-import (torch, transformers) can outlast the worker health-check
    timeout. Workers import the app by string, so they need nothing from it.
    A user's own launcher script still runs in every worker.

    With GPU isolation, defer custom launcher execution to the app factory.
    Only the supervisor thread spawns these workers. Other threads must keep
    their own spawn metadata, including any custom process targets.
    """
    official = _launched_by_sglang_entrypoint()
    if not official and app is None:
        yield
        return

    get_preparation_data = spawn.get_preparation_data
    owner = threading.get_ident()

    def get_preparation_data_without_main(name):
        data = get_preparation_data(name)
        if app is not None and threading.get_ident() != owner:
            return data
        for key in ("init_main_from_name", "init_main_from_path"):
            if key in data:
                value = data.pop(key)
                if not official and app is not None:
                    app.launcher[key] = value
        return data

    spawn.get_preparation_data = get_preparation_data_without_main
    try:
        yield
    finally:
        spawn.get_preparation_data = get_preparation_data
