"""The request dump file: requests a server served, pickled with the launch
state. ``--crash-dump-folder`` writes one before a crash, and the
``dump_requests_folder`` logging setting (``/configure_logging``) writes one
every ``dump_requests_threshold`` requests, from the Python
``TokenizerManager`` and the scheduler that embeds the Rust server alike; the
dump readers such as ``scripts/playground/replay_request_dump.py`` load any of
them."""

from __future__ import annotations

import dataclasses
import io
import logging
import os
import pickle
import secrets
import signal
import socket
import sys
import threading
import time
import types
from contextlib import contextmanager
from datetime import datetime
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    BinaryIO,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.watermarking.redaction import (
    redact_watermark_command_line,
    redact_watermark_secrets,
)
from sglang.srt.server_args import redact_secret_cli_args, redact_server_args_secrets
from sglang.srt.utils.serialization import SafeUnpickler

if TYPE_CHECKING:
    from sglang.srt.rust_extensions._server import RequestDump

logger = logging.getLogger(__name__)

# How long the Rust-mode main process waits, after a child reports a failure,
# for the schedulers that embed the Rust server to finish their dumps, and how
# long it looks for one to start.
CRASH_DUMP_GRACE_SECS = 30.0
CRASH_DUMP_START_SECS = 1.0


def crash_dump_hostname() -> str:
    """The folder under ``--crash-dump-folder`` this host's dumps go to."""
    return os.getenv("HOSTNAME", socket.gethostname())


def _redacted_config(config: Any) -> Optional[dict]:
    """``config`` -- a ``ServerArgs`` or a dict of its fields -- as a dict
    without the secrets, or None when it cannot be serialized."""
    if config is None:
        return None
    try:
        if not isinstance(config, dict):
            config = config.resolved_dict()
        return redact_server_args_secrets(config)
    except Exception as e:
        logger.error(f"Failed to snapshot the config for the dump: {e!r}")
        return None


def build_request_dump(
    requests: List[Tuple],
    server_args: Any,
    resolved_config: Optional[dict],
    launch_command: Optional[str] = None,
) -> dict:
    """``requests`` are ``(request object, output dict, created time, finished
    time)`` tuples."""
    data = {
        "server_args": _redacted_config(server_args),
        "config_updates": [
            (source, redact_server_args_secrets(fields))
            for source, fields in get_context().overrides_log()
        ],
        "resolved_config": _redacted_config(resolved_config),
        "requests": redact_watermark_secrets(requests),
    }
    if launch_command is not None:
        data["launch_command"] = launch_command
    return data


def save_request_dump(filename: str, data: dict) -> None:
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "wb") as f:
        _pickle_dump(data, f)


def _pickle_dump(data: dict, f: BinaryIO, protocol: Optional[int] = None) -> None:
    try:
        pickle.dump(data, f, protocol)
    except Exception as e:
        # When the server is launched with --trust-remote-code,
        # server_args sometimes fails to pickle. Retry without
        # server_args so the request data still gets persisted.
        logger.error(
            f"Failed to pickle dump with server_args: {e!r}; "
            "retrying without server_args"
        )
        f.seek(0)
        f.truncate()
        data["server_args"] = None
        # The snapshot copies the same object field by field.
        data["resolved_config"] = None
        pickle.dump(data, f, protocol)


@contextmanager
def _written_whole(filename: str):
    """A path to write instead of ``filename``, which appears there once
    written: whole or not at all, whatever kills the process meanwhile."""
    folder, name = os.path.split(filename)
    temp_path = os.path.join(folder, f".{name}.{secrets.token_hex(8)}.tmp")
    try:
        yield temp_path
        os.replace(temp_path, filename)
    except BaseException:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        raise


def write_crash_dump(
    folder: str,
    hostname: str,
    requests: List[Tuple],
    server_args: Any,
    resolved_config: Optional[dict],
    watermark_config: Any,
    filename_suffix: str = "",
) -> str:
    """Write the crash dump to
    ``<folder>/<hostname>/crash_dump_<time><filename_suffix>.pkl`` and return
    the path. The file appears whole or not at all: a process killed while
    writing leaves no partial dump behind.

    Secrets are redacted here, for every writer: ``server_args`` (a
    ``ServerArgs`` or a dict of its fields) and ``resolved_config`` are stored
    as dicts without them, and the launch command without their values."""
    filename = os.path.join(
        folder,
        hostname,
        f"crash_dump_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
        f"{filename_suffix}.pkl",
    )
    data = build_request_dump(
        requests,
        server_args,
        resolved_config,
        launch_command=redact_watermark_command_line(
            redact_secret_cli_args(sys.argv), watermark_config
        ),
    )
    with _written_whole(filename) as temp_path:
        save_request_dump(temp_path, data)
    return filename


def write_rust_request_dump(
    dump: RequestDump, server_args: Any, resolved_config: Optional[dict]
) -> str:
    """Write a request dump the Rust server collected to
    ``<dump_requests_folder>/<time>_<random>.pkl`` and return the path. The
    Rust server writes the requests itself, without the GIL; only the launch
    state is pickled here. The random part keeps apart the dumps of one second
    and those of several DP ranks, which share the folder."""
    launch_state = build_request_dump([], server_args, resolved_config)
    del launch_state["requests"]
    pickled = io.BytesIO()
    _pickle_dump(launch_state, pickled, protocol=3)
    filename = os.path.join(
        dump.folder,
        f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{secrets.token_hex(4)}.pkl",
    )
    with _written_whole(filename) as temp_path:
        dump.write(temp_path, pickled.getvalue())
    return filename


class DumpedObject(SimpleNamespace):
    """The attributes of a dumped object, without its class."""

    def __init__(self, *args):
        super().__init__()


class RequestDumpUnpickler(SafeUnpickler):
    """``SafeUnpickler`` for request dumps, which hold objects of classes not on
    its allowlist: a model package's own request class, and the media items and
    statistics the server put in a request. These load as ``DumpedObject``,
    which runs nothing and needs no package; what the standard library names is
    refused as before."""

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except RuntimeError:  # refused
            if module.split(".")[0] in sys.stdlib_module_names:
                raise
            return DumpedObject


def load_request_dump(path: str) -> List[Tuple]:
    """The ``(request, output, created time, finished time)`` tuples of a
    request dump or crash dump file."""
    with open(path, "rb") as f:
        data = RequestDumpUnpickler(f).load()
    return data["requests"] if isinstance(data, dict) else data


def generate_body(request: Any) -> Dict[str, Any]:
    """The ``/generate`` body that sends a dumped request again: the fields it
    set, with its media as ``/generate`` takes them. An object in any other
    field is the server's own, as a client sends JSON."""
    if dataclasses.is_dataclass(request):
        names = {field.name for field in dataclasses.fields(request)}
        request = {name: v for name, v in vars(request).items() if name in names}
    elif not isinstance(request, dict):
        request = vars(request)
    body = {
        name: value
        for name, value in request.items()
        if value is not None and not name.startswith("_")
    }
    for name in ("image_data", "video_data", "audio_data"):
        if name in body:
            body[name] = _media_as_sent(body[name])
    # A server that decodes the ids a request came with keeps both, and
    # /generate takes one.
    if "input_ids" in body:
        body.pop("text", None)
    # A batch item holds its one entry of the batch's list.
    if isinstance(body.get("modalities"), str):
        body["modalities"] = [body["modalities"]]
    return {
        name: value
        for name, value in body.items()
        if not isinstance(value, DumpedObject)
    }


def _media_as_sent(media: Any) -> Any:
    """``media`` with each item its source, or an object when it has hints (a
    video's ``fps``, an image's ``detail``)."""
    if isinstance(media, list):
        return [_media_as_sent(item) for item in media]
    if isinstance(media, DumpedObject):
        # `ImageData.detail` defaults to "auto".
        media = {k: v for k, v in vars(media).items() if (k, v) != ("detail", "auto")}
    if not isinstance(media, dict):
        return media
    item = {name: value for name, value in media.items() if value is not None}
    return item["url"] if item.keys() == {"url"} else item


def dumping_marker(folder: str, hostname: str, pid: int) -> str:
    """The file a process holds while it writes its crash dump."""
    return os.path.join(folder, hostname, f".dumping.{pid}")


@contextmanager
def dumping(folder: str, hostname: str):
    """Mark this process as writing its crash dump, for the main process to
    wait on (see ``wait_for_crash_dumps``)."""
    marker = dumping_marker(folder, hostname, os.getpid())
    os.makedirs(os.path.dirname(marker), exist_ok=True)
    open(marker, "wb").close()
    try:
        yield
    finally:
        os.unlink(marker)


def wait_for_crash_dumps(
    folder: str,
    hostname: str,
    writer_pids: Sequence[int],
    start_timeout: float = CRASH_DUMP_START_SECS,
    timeout: float = CRASH_DUMP_GRACE_SECS,
    poll_interval: float = 0.05,
) -> str:
    """Wait for the processes in ``writer_pids`` that are writing a crash dump
    (they hold ``dumping_marker`` while they do). Returns at once with
    ``"none"`` when no writer is known, ``"none"`` after ``start_timeout`` if
    none has started, else ``"written"`` once every marker is gone or
    ``"timeout"`` after ``timeout`` seconds."""
    markers = [dumping_marker(folder, hostname, pid) for pid in writer_pids]
    if not markers:
        return "none"
    start = time.monotonic()
    while not any(os.path.exists(m) for m in markers):
        if time.monotonic() - start >= start_timeout:
            return "none"
        time.sleep(poll_interval)
    while any(os.path.exists(m) for m in markers):
        if time.monotonic() - start >= timeout:
            return "timeout"
        time.sleep(poll_interval)
    return "written"


class CrashDumpGrace:
    """The Rust-mode main process's ``SIGQUIT`` handler with
    ``--crash-dump-folder`` or crash diagnostics enabled. A child reports a
    failure with ``SIGQUIT``; the requests live in the schedulers that embed
    the Rust server (``writer_pids``), which dump on their own exception or
    watchdog timeout. Killing the process tree at once would cut a dump in
    progress short, so the first ``SIGQUIT`` waits for the dumps under way
    (see ``wait_for_crash_dumps``) and runs ``after_wait`` off the main
    thread, then signals the process again; that ``SIGQUIT`` runs the handler
    this one replaced (``previous``), which kills the tree on the main thread
    as before. Other ``SIGQUIT``s while waiting belong to the same failure.

    With no known writer (a DP-controller layout reports none) it does not
    wait. TODO: take the writers from ``SchedulerInitResult.rust_listener_procs``
    once the graceful-shutdown work that adds it lands."""

    def __init__(
        self,
        folder: Optional[str],
        writer_pids: Sequence[int],
        previous: Callable[[int, Any], None],
        before_wait: Callable[[], None] = lambda: None,
        after_wait: Callable[[], None] = lambda: None,
        timeout: float = CRASH_DUMP_GRACE_SECS,
    ):
        self.folder = folder
        self.writer_pids = list(writer_pids)
        self.previous = previous
        self.before_wait = before_wait
        self.after_wait = after_wait
        self.timeout = timeout
        self._started = threading.Event()
        self._waited = threading.Event()

    def is_started(self) -> bool:
        return self._started.is_set()

    def is_in_progress(self) -> bool:
        return self._started.is_set() and not self._waited.is_set()

    def wait_until_started(self, timeout: float) -> bool:
        return self._started.wait(timeout)

    def wait_until_done(self, timeout: Optional[float] = None) -> bool:
        return self._waited.wait(timeout)

    def handle_sigquit(self, signum=None, frame=None) -> None:
        if self._waited.is_set():
            self.previous(signum, frame)
            return
        logger.error(
            "Received sigquit from a child process. It usually means the child failed."
        )
        if self._started.is_set():
            return
        self._started.set()
        threading.Thread(
            target=self._wait_then_signal, name="crash-dump-grace", daemon=True
        ).start()

    def _wait_then_signal(self) -> None:
        try:
            self.before_wait()
            if self.folder:
                reason = wait_for_crash_dumps(
                    self.folder,
                    crash_dump_hostname(),
                    self.writer_pids,
                    timeout=self.timeout,
                )
                logger.error(
                    f"Crash dump wait ended ({reason}); killing the process tree."
                )
            try:
                self.after_wait()
            except BaseException:
                logger.exception(
                    "Crash diagnostics failed before killing the process tree"
                )
        finally:
            self._waited.set()
            os.kill(os.getpid(), signal.SIGQUIT)


def get_installed_crash_dump_grace() -> Optional[CrashDumpGrace]:
    handler = signal.getsignal(signal.SIGQUIT)
    if isinstance(handler, types.MethodType) and isinstance(
        handler.__self__, CrashDumpGrace
    ):
        return handler.__self__
    return None
