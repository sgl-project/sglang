"""Strip exception messages from logged tracebacks and exception arguments when
--redact-exception-messages is enabled, keeping exception types and stack frames."""

import asyncio
import builtins
import contextlib
import logging
import re
import threading
import traceback
from collections.abc import Mapping
from concurrent.futures.process import _RemoteTraceback
from multiprocessing.pool import RemoteTraceback
from typing import Any, Dict, List, Optional

from sglang.srt.runtime_context import get_context, get_observability

logger = logging.getLogger(__name__)

_process_redact_exceptions: Optional[bool] = None


def configure_redact_exception_messages(enabled: bool) -> None:
    """Set the flag in a process that does not publish the server config, such
    as a spawned worker or detokenizer router."""
    global _process_redact_exceptions
    _process_redact_exceptions = enabled


def redact_exception_messages() -> bool:
    if _process_redact_exceptions is not None:
        return _process_redact_exceptions
    if not get_context().is_config_namespace_published("observability"):
        return False
    return get_observability().redact_exception_messages


def _placeholder(value: Any) -> str:
    try:
        return f"<redacted len={len(value)}>"
    except TypeError:
        return "<redacted>"


def _format_redacted_exception(e: BaseException) -> str:
    try:
        msg = str(e)
    except Exception:
        return f"{type(e).__name__}(<redacted>)"
    return f"{type(e).__name__}({_placeholder(msg)})"


# Logger name prefix that `redact_exception_logs` covers; None before it runs.
_redacted_loggers: Optional[str] = None
_thread = threading.local()


def _under_prefix(name: str, prefix: str) -> bool:
    return not prefix or name == prefix or name.startswith(f"{prefix}.")


def _exception_messages_redacted(logger_name: str = __name__) -> bool:
    return (
        _redacted_loggers is not None
        and _under_prefix(logger_name, _redacted_loggers)
        and not getattr(_thread, "keeps_messages", False)
        and redact_exception_messages()
    )


@contextlib.contextmanager
def exception_messages_kept():
    """Keep exception messages in logs from the calling thread, for work that
    never sees a client request, such as the HTTP startup warmup thread."""
    previous = getattr(_thread, "keeps_messages", False)
    _thread.keeps_messages = True
    try:
        yield
    finally:
        _thread.keeps_messages = previous


_FRAME_LINE = re.compile(r'  File ".*", line \d+, in ')


def _worker_frames(remote: BaseException) -> str:
    """Stack frames from a pool worker's traceback text. Lines after the frames
    can quote the exception message."""
    frames: List[str] = []
    for line in remote.tb.splitlines():
        if _FRAME_LINE.match(line) or (frames and line.startswith("    ")):
            frames.append(line + "\n")
        elif frames or line not in (
            "",
            '"""',
            "Traceback (most recent call last):",
        ):
            break
    return "".join(frames)


def _traceback_without_messages(exc: Optional[BaseException]) -> str:
    blocks: List[str] = []
    seen: set[int] = set()

    def add(exc: Optional[BaseException], heading: str) -> None:
        while exc is not None and id(exc) not in seen and len(blocks) < 8:
            seen.add(id(exc))
            if isinstance(exc, (_RemoteTraceback, RemoteTraceback)):
                frames = _worker_frames(exc)
            else:
                frames = "".join(traceback.format_tb(exc.__traceback__))
            blocks.append(
                f"{heading}Traceback (most recent call last):\n{frames}{type(exc).__name__}: <redacted>"
            )
            if isinstance(exc, builtins.BaseExceptionGroup):
                for sub in exc.exceptions:
                    add(sub, "Sub-exception:\n\n")
            exc = exc.__cause__ or (
                None if exc.__suppress_context__ else exc.__context__
            )
            heading = "Caused by:\n\n"

    add(exc, "")
    return "\n\n".join(blocks)


def traceback_for_log(exc: BaseException) -> str:
    """The traceback to log for a request-path error in a process that does not
    call `redact_exception_logs`."""
    if not redact_exception_messages():
        return "".join(traceback.format_exception(exc))
    return _traceback_without_messages(exc)


def _without_message(value: Any) -> Any:
    return (
        _format_redacted_exception(value) if isinstance(value, BaseException) else value
    )


def redact_exception_logs(loggers: str = "") -> None:
    """Log exceptions as type and stack frames, without messages, when
    `--redact-exception-messages` is enabled.

    Call when the process starts handling requests. `loggers` limits this to
    loggers whose name equals `loggers` or starts with `f"{loggers}."` (empty
    covers every logger). No-op when `--redact-exception-messages` is off, so
    default runs keep the existing `LogRecord` factory untouched.
    """
    if not redact_exception_messages():
        return
    global _redacted_loggers
    installed = _redacted_loggers is not None
    if not installed or _under_prefix(_redacted_loggers, loggers):
        _redacted_loggers = loggers
    if installed:
        return
    make_record = logging.getLogRecordFactory()

    def factory(*args, **kwargs) -> logging.LogRecord:
        record = make_record(*args, **kwargs)
        log_args = record.args or ()
        values = log_args.values() if isinstance(log_args, Mapping) else log_args
        if not (
            record.exc_info
            or isinstance(record.msg, BaseException)
            or any(isinstance(value, BaseException) for value in values)
        ):
            return record
        if not _exception_messages_redacted(record.name):
            return record
        record.msg = _without_message(record.msg)
        if isinstance(log_args, Mapping):
            record.args = {k: _without_message(v) for k, v in log_args.items()}
        elif log_args:
            record.args = tuple(_without_message(v) for v in log_args)
        if record.exc_info:
            record.exc_text = _traceback_without_messages(record.exc_info[1])
            # Clear exc_info so handlers that read it directly (OTel, JSON
            # formatters) cannot serialize the unredacted exception message.
            record.exc_info = None
        return record

    logging.setLogRecordFactory(factory)


def _passed_through(exc: Optional[BaseException], module_prefix: str) -> bool:
    """Whether the exception, its causes or its group members have a stack
    frame in a module under `module_prefix`."""
    if not module_prefix:
        return True
    pending = [exc]
    seen = set()
    while pending:
        exc = pending.pop()
        if exc is None or id(exc) in seen:
            continue
        seen.add(id(exc))
        tb = exc.__traceback__
        while tb is not None:
            if _under_prefix(tb.tb_frame.f_globals.get("__name__", ""), module_prefix):
                return True
            tb = tb.tb_next
        pending += [exc.__cause__, exc.__context__]
        if isinstance(exc, builtins.BaseExceptionGroup):
            pending += exc.exceptions
    return False


def log_loop_exception(
    loop: asyncio.AbstractEventLoop, context: Dict[str, Any]
) -> None:
    """asyncio exception handler. The default one logs the failed task's repr,
    which embeds the exception message."""
    exc = context.get("exception")
    if not (_exception_messages_redacted() and _passed_through(exc, _redacted_loggers)):
        loop.default_exception_handler(context)
        return
    if exc is None:
        logger.error(
            "%s", context.get("message") or "Unhandled exception in event loop"
        )
        return
    logger.error("Unhandled exception in event loop", exc_info=exc)
