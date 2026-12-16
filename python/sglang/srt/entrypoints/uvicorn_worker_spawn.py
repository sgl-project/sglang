import contextlib
import logging
import os
import signal
import sys
import threading
from multiprocessing import spawn

import uvicorn

# Set in the child only. Keep this module free of imports that initialize CUDA.
worker_gpu: tuple[int, str] | None = None


class MediaWorkerConfig(uvicorn.Config):
    """Bind a tokenizer worker to one GPU before Uvicorn imports its ASGI app."""

    def __init__(self, path: str, devices: tuple[tuple[int, str], ...], **options):
        super().__init__(path, **options)
        if len(devices) != self.workers:
            raise ValueError("Expected one GPU assignment per tokenizer worker")
        self.devices = devices
        self.device: tuple[int, str] | None = None
        self.launcher: dict = {}
        self._prepared = False
        self._startup_error: Exception | SystemExit | None = None

    def get_loop_factory(self):
        # Server.run resolves this after starting the health-check thread and
        # before opening the event loop. Launchers can still use asyncio.run().
        if self.launcher and not self._prepared:
            try:
                self._prepare_media_worker()
            except (Exception, SystemExit) as exc:
                # Server.run has already created its serve coroutine. Report
                # the failure inside it so it is awaited and shut down cleanly.
                self._startup_error = exc
        return super().get_loop_factory()

    def load(self) -> None:
        global worker_gpu
        try:
            if self._startup_error is not None:
                raise self._startup_error
            if not self._prepared:
                self._prepare_media_worker()
            # Leave app/factory detection to Uvicorn and protect its handlers
            # across both the import and the factory call.
            with _preserve_shutdown_handlers():
                super().load()
            self._check_device_mask()
        except (Exception, SystemExit) as exc:
            from uvicorn.config import STARTUP_FAILURE

            worker_gpu = None
            logging.getLogger("uvicorn.error").exception("Media worker startup failed")
            raise SystemExit(STARTUP_FAILURE) from exc

    def _check_device_mask(self) -> None:
        if (
            self.device is None
            or os.environ.get("CUDA_VISIBLE_DEVICES") != self.device[1]
        ):
            raise RuntimeError(
                "Worker startup changed CUDA_VISIBLE_DEVICES. Move device "
                'selection into if __name__ == "__main__":'
            )

    def _prepare_media_worker(self) -> None:
        import ctypes

        global worker_gpu
        if self.device is None:
            raise RuntimeError("Missing media worker GPU assignment")
        cuda = ctypes.CDLL("libcuda.so.1")
        count = ctypes.c_int()
        status = cuda.cuDeviceGetCount(ctypes.byref(count))
        if status != 3:  # CUDA_ERROR_NOT_INITIALIZED
            raise RuntimeError(
                "Cannot safely change CUDA_VISIBLE_DEVICES "
                f"(cuDeviceGetCount status={status}). Move CUDA calls into "
                'if __name__ == "__main__":'
            )
        _, gpu_uuid = self.device
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        # Pin device enumeration before any launcher or app can change the mask.
        if cuda.cuInit(0) != 0:
            raise RuntimeError(f"Failed to initialize CUDA on {gpu_uuid}")
        worker_gpu = self.device
        if self.launcher:
            with _preserve_shutdown_handlers():
                spawn.prepare(self.launcher)
            self._check_device_mask()
        self._prepared = True


@contextlib.contextmanager
def _preserve_shutdown_handlers():
    from uvicorn.server import HANDLED_SIGNALS

    handlers = {sig: signal.getsignal(sig) for sig in HANDLED_SIGNALS}
    try:
        yield
    finally:
        for sig, handler in handlers.items():
            if handler is not None and signal.getsignal(sig) is not handler:
                signal.signal(sig, handler)


@contextlib.contextmanager
def worker_config(path, devices, **options):
    if devices is None:
        config = uvicorn.Config(path, **options)
        with skip_main_reimport_in_spawned_workers():
            yield config
        return
    config = MediaWorkerConfig(path, tuple(devices), **options)
    with skip_main_reimport_in_spawned_workers(config):
        yield config


def _launched_by_sglang_entrypoint() -> bool:
    main = sys.modules["__main__"]
    if main.__spec__ is not None:
        return main.__spec__.name == "sglang.launch_server"
    # __file__ is unset in an interactive session.
    return os.path.basename(vars(main).get("__file__") or "") == "sglang"


@contextlib.contextmanager
def skip_main_reimport_in_spawned_workers(config=None):
    """Do not re-run sglang's launcher as __main__ in spawned uvicorn workers.

    The re-import (torch, transformers) can outlast the worker health-check
    timeout. Workers import the app by string, so they need nothing from it.
    A user's own launcher script still runs in every worker.

    With GPU isolation, run custom launchers after binding the device.
    Only the supervisor thread spawns these workers. Other threads must keep
    their own spawn metadata, including any custom process targets.
    """
    official = _launched_by_sglang_entrypoint()
    if not official and config is None:
        yield
        return

    get_preparation_data = spawn.get_preparation_data
    owner = threading.get_ident()

    def get_preparation_data_without_main(name):
        data = get_preparation_data(name)
        if config is not None and threading.get_ident() != owner:
            return data
        for key in ("init_main_from_name", "init_main_from_path"):
            if key in data:
                value = data.pop(key)
                if not official and config is not None:
                    config.launcher[key] = value
        return data

    spawn.get_preparation_data = get_preparation_data_without_main
    try:
        yield
    finally:
        spawn.get_preparation_data = get_preparation_data
