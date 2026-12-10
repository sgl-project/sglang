"""Size-only placeholders for request content in error and watchdog logs."""

from typing import Any, Optional

from sglang.srt.runtime_context import get_context, get_observability

_process_setting: Optional[bool] = None


def configure_log_request_content_on_error(enabled: bool) -> None:
    """Set the flag in a process that does not publish the server config, such
    as a spawned worker."""
    global _process_setting
    _process_setting = enabled


def log_request_content_on_error() -> bool:
    if _process_setting is not None:
        return _process_setting
    if not get_context().is_config_namespace_published("observability"):
        return False
    return get_observability().log_request_content_on_error


def _placeholder(value: Any) -> str:
    try:
        return f"<redacted len={len(value)}>"
    except TypeError:
        return "<redacted>"


def redact_content(value: Any) -> str:
    if value is None or log_request_content_on_error():
        return repr(value)
    return _placeholder(value)


def redact_exception(e: BaseException) -> str:
    """Exception messages quote the input that was rejected."""
    if log_request_content_on_error():
        return repr(e)
    if getattr(e, "_sglang_sanitized", False):
        return str(e)
    try:
        msg = str(e)
    except Exception:
        return f"{type(e).__name__}(<redacted>)"
    return f"{type(e).__name__}({_placeholder(msg)})"
