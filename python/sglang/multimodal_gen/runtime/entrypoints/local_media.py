# SPDX-License-Identifier: Apache-2.0
"""Admit and localize request media while isolating client paths from server files."""

import base64
import binascii
import json
import os
import re
import shutil
import tempfile
import threading
from collections.abc import Callable, Collection, Mapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from fastapi import HTTPException

from sglang.multimodal_gen.runtime.utils.image_io import temporary_media_directory
from sglang.srt.multimodal.media_budget import MediaBudgetExceeded, charge_base64
from sglang.srt.multimodal.media_io import (
    media_url_timeout,
    open_remote_media,
    read_local_media_file,
)

_active: ContextVar["RequestMedia | None"] = ContextVar(
    "diffusion_request_media", default=None
)

UPLOAD_URI_SCHEME = "upload://"
_AMBIGUOUS_UPLOAD = object()
_DEFAULT_LOCALIZE_TIMEOUT_S = 30.0
_BASE64_CHUNK_CHARS = 1024 * 1024
_BASE64_HEADER_MAX_CHARS = 4 * 1024
_LOCALIZED_RESOURCES_EXTRA_KEY = "_localized_media_resources"

_SAFE_MEDIA_SUFFIXES = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".bmp",
        ".tif",
        ".tiff",
        ".mp4",
        ".mov",
        ".mkv",
        ".webm",
        ".avi",
        ".m4v",
        ".mpeg",
        ".mpg",
        ".wav",
        ".mp3",
        ".m4a",
        ".flac",
        ".ogg",
        ".aac",
        ".opus",
        ".safetensors",
        ".npy",
        ".npz",
        ".json",
    }
)
_SUFFIX_BY_MEDIA_TYPE = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
    "image/tiff": ".tiff",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
    "video/x-msvideo": ".avi",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a",
    "audio/flac": ".flac",
    "audio/ogg": ".ogg",
    "audio/aac": ".aac",
    "audio/opus": ".opus",
}


def _safe_suffix_from_media_type(content_type: str | None) -> str:
    if not content_type:
        return ""
    media_type = content_type.split(";", 1)[0].strip().lower()
    return _SUFFIX_BY_MEDIA_TYPE.get(media_type, "")


def _safe_suffix_from_url(url: str, content_type: str | None) -> str:
    suffix = _safe_suffix_from_media_type(content_type)
    if suffix:
        return suffix
    candidate = Path(unquote(urlsplit(url).path)).suffix.lower()
    return candidate if candidate in _SAFE_MEDIA_SUFFIXES else ""


def _parse_base64_uri(source: str) -> tuple[str, str]:
    prefix = source[:16].lower()
    if prefix.startswith("data:"):
        comma = source.find(",")
        if comma < 0 or comma > _BASE64_HEADER_MAX_CHARS:
            raise ValueError("Invalid data media URI header")
        parts = [p.strip().lower() for p in source[5:comma].split(";") if p.strip()]
        if "base64" not in parts:
            raise ValueError("Data media URI must use base64 encoding")
        media_type = parts[0] if parts and "/" in parts[0] else ""
        return _safe_suffix_from_media_type(media_type), source[comma + 1 :]
    if prefix.startswith("base64://"):
        body = source[len("base64://") :]
        comma = body.find(",")
        if 0 <= comma <= _BASE64_HEADER_MAX_CHARS:
            return _safe_suffix_from_media_type(body[:comma]), body[comma + 1 :]
        return "", body
    if prefix.startswith("base64:"):
        return "", source[len("base64:") :]
    raise ValueError("Unsupported base64 media URI")


def _write_base64_to_file(payload: str, destination) -> None:
    stripped = "".join(payload.split())
    if not stripped:
        raise ValueError("Base64 media payload is empty")
    charge_base64(stripped)
    for start in range(0, len(stripped), _BASE64_CHUNK_CHARS):
        chunk = stripped[start : start + _BASE64_CHUNK_CHARS]
        try:
            decoded = base64.b64decode(chunk, validate=True)
        except (binascii.Error, ValueError):
            raise ValueError("Invalid base64 media payload") from None
        destination.write(decoded)


def _decode_structured_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    trimmed = value.strip()
    if not trimmed or trimmed[0] not in "[{":
        return value
    try:
        parsed = json.loads(trimmed)
    except json.JSONDecodeError:
        return value
    return parsed if isinstance(parsed, (list, dict)) else value


def _map_media_leaf(value: Any, fn: Callable[[Any], Any]) -> Any:
    if isinstance(value, (tuple, list)):
        return [_map_media_leaf(item, fn) for item in value]
    return fn(value)


def _map_structured_container(
    value: Any,
    media_keys: Collection[str],
    fn: Callable[[Any], Any],
) -> Any:
    if isinstance(value, list):
        return [_map_structured_container(item, media_keys, fn) for item in value]
    if isinstance(value, dict):
        return {
            key: _map_media_leaf(item, fn)
            if key in media_keys
            else _map_structured_container(item, media_keys, fn)
            for key, item in value.items()
        }
    return value


def map_structured_media(
    value: Any,
    media_keys: Collection[str],
    fn: Callable[[Any], Any],
) -> Any:
    """Apply ``fn`` to every leaf under ``media_keys`` inside a list/dict or JSON string."""
    # Decode JSON only at the outer field boundary so nested non-media text
    # (such as per-camera prompts containing JSON) stays a string.
    return _map_structured_container(_decode_structured_json(value), media_keys, fn)


def _apply_media_spec(value: Any, spec: Any, fn: Callable[[Any], Any]) -> Any:
    if spec.keys is None:
        return _map_media_leaf(value, fn)
    return map_structured_media(value, spec.keys, fn)


def is_upload_uri(source: Any) -> bool:
    return (
        isinstance(source, str)
        and source[: len(UPLOAD_URI_SCHEME)].lower() == UPLOAD_URI_SCHEME
    )


def _is_localizable_uri(source: Any) -> bool:
    return isinstance(source, str) and source[:16].lower().startswith(
        ("http://", "https://", "data:", "base64:")
    )


class RequestMedia:
    def __init__(self, resources: ExitStack):
        self.resources = resources
        self.lock = threading.Lock()
        self.uploads: set[str] = set()
        self.named_uploads: dict[str, str | object] = {}
        self.staged_uploads: dict[str, str] = {}
        self.snapshots: dict[str, str] = {}
        self.localized: dict[str, str] = {}
        self.directory: str | None = None

    def _ensure_directory_locked(self) -> str:
        if self.directory is None:
            self.directory = self.resources.enter_context(temporary_media_directory())
        return self.directory

    def _ensure_directory(self) -> str:
        with self.lock:
            return self._ensure_directory_locked()

    def _stage_file(
        self, cache_key: str, suffix: str, writer: Callable[[Any], None]
    ) -> str:
        try:
            directory = self._ensure_directory()
        except OSError:
            raise ValueError("Failed to prepare scratch directory for media") from None
        saved: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=directory, suffix=suffix, delete=False
            ) as f:
                saved = f.name
                writer(f)
        except Exception:
            if saved is not None and os.path.exists(saved):
                os.unlink(saved)
            raise
        with self.lock:
            self.localized[cache_key] = saved
            self.uploads.add(saved)
        return saved

    def register_upload(
        self,
        alias: str,
        path: str,
        *,
        allow_ambiguous: bool = False,
        staged: bool = False,
    ) -> str:
        with self.lock:
            self.uploads.add(path)
            if staged:
                self.staged_uploads.setdefault(path, "")
            existing = self.named_uploads.get(alias)
            if existing is None or existing == path:
                self.named_uploads[alias] = path
            elif allow_ambiguous:
                self.named_uploads[alias] = _AMBIGUOUS_UPLOAD
            else:
                raise HTTPException(400, f"Duplicate upload alias: {alias!r}")
        return path

    def has_upload(self, source: str) -> bool:
        if not is_upload_uri(source):
            return False
        alias = source[len(UPLOAD_URI_SCHEME) :]
        with self.lock:
            return alias in self.named_uploads

    def resolve_upload(self, source: str) -> str:
        alias = source[len(UPLOAD_URI_SCHEME) :]
        if not alias:
            raise HTTPException(400, "Upload media reference cannot be empty")
        with self.lock:
            target = self.named_uploads.get(alias)
            if target is _AMBIGUOUS_UPLOAD:
                raise HTTPException(
                    400,
                    f"Ambiguous upload reference {alias!r}; use upload://<index> "
                    "or a distinct multipart field name",
                )
            if not isinstance(target, str):
                raise HTTPException(400, f"Unknown upload media reference: {alias!r}")
            if target not in self.staged_uploads:
                return target
            promoted = self.staged_uploads[target]
            if promoted:
                return promoted
            directory = self._ensure_directory_locked()
            promoted = os.path.join(directory, os.path.basename(target))
            shutil.move(target, promoted)
            self.staged_uploads[target] = promoted
            self.uploads.discard(target)
            self.uploads.add(promoted)
            return promoted

    def admit(self, source):
        if not isinstance(source, str) or not source:
            return source
        with self.lock:
            if source in self.uploads:
                return source
        prefix = source[:16].lower()
        if prefix.startswith(UPLOAD_URI_SCHEME):
            return self.resolve_upload(source)
        if prefix.startswith(("http://", "https://", "data:", "base64:")):
            return source
        if source.startswith(("tar+offset://", "tar+b64header://")):
            scheme, reference = source.split("://", 1)
            archive, separator, header = reference.rpartition(":")
            if not separator or not archive or "://" in archive:
                raise HTTPException(400, "Invalid archive media reference")
            return f"{scheme}://{self.snapshot(archive)}:{header}"
        path = source
        if prefix.startswith("file:"):
            uri = urlsplit(source)
            if uri.netloc not in ("", "localhost") or not uri.path.startswith("/"):
                raise HTTPException(400, "Expected a local file URI")
            path = unquote(uri.path)
        try:
            return self.snapshot(path)
        except HTTPException:
            # Inline image interfaces also accept bare base64. An explicit
            # data URI prevents downstream readers from treating it as a path.
            if source.startswith(("iVBORw0KGgo", "/9j/", "R0lGOD", "UklGR")):
                return "data:image/octet-stream;base64," + source
            raise

    def snapshot(self, path: str) -> str:
        with self.lock:
            cached = self.snapshots.get(path)
            if cached is not None:
                return cached
        try:
            data = read_local_media_file(path)
        except (ValueError, OSError):
            raise HTTPException(
                400, "Invalid or disallowed local media source"
            ) from None
        directory = self._ensure_directory()
        suffix = Path(path).suffix.lower()
        if not re.fullmatch(r"\.[a-z0-9]{1,10}", suffix):
            suffix = ""
        with tempfile.NamedTemporaryFile(
            dir=directory, suffix=suffix, delete=False
        ) as f:
            f.write(data)
            saved = f.name
        with self.lock:
            self.snapshots[path] = saved
            self.uploads.add(saved)
        return saved

    def localize(self, source):
        if not isinstance(source, str) or not source:
            return source
        with self.lock:
            if source in self.uploads:
                return source
            cached = self.localized.get(source)
            if cached is not None:
                return cached
        prefix = source[:16].lower()
        if prefix.startswith(UPLOAD_URI_SCHEME):
            return self.resolve_upload(source)
        if prefix.startswith(("http://", "https://")):
            return self._localize_remote_url(source)
        if prefix.startswith(("data:", "base64:")):
            return self._localize_base64(source)
        return source

    def _localize_remote_url(self, url: str) -> str:
        try:
            self._ensure_directory()
        except OSError:
            raise ValueError("Failed to prepare scratch directory for media") from None
        timeout = media_url_timeout(_DEFAULT_LOCALIZE_TIMEOUT_S)
        try:
            with open_remote_media(url, timeout=timeout) as (headers, chunks):
                suffix = _safe_suffix_from_url(url, headers.get("Content-Type"))

                def _write_chunks(f) -> None:
                    for chunk in chunks:
                        f.write(chunk)

                return self._stage_file(url, suffix, _write_chunks)
        except MediaBudgetExceeded as exc:
            raise MediaBudgetExceeded(str(exc)) from None
        except Exception:
            raise ValueError("Failed to download remote media source") from None

    def _localize_base64(self, source: str) -> str:
        suffix, payload = _parse_base64_uri(source)
        try:
            return self._stage_file(
                source, suffix, lambda f: _write_base64_to_file(payload, f)
            )
        except MediaBudgetExceeded as exc:
            raise MediaBudgetExceeded(str(exc)) from None
        except ValueError:
            raise
        except Exception:
            raise ValueError("Failed to decode inline media payload") from None


@contextmanager
def request_media_scope(resources=None):
    with ExitStack() as owned:
        token = _active.set(RequestMedia(resources if resources is not None else owned))
        try:
            yield
        finally:
            _active.reset(token)


def record_server_upload(path: str) -> str:
    context = _active.get()
    if context is not None:
        with context.lock:
            context.uploads.add(path)
    return path


def register_request_upload(
    alias: str,
    path: str,
    *,
    allow_ambiguous: bool = False,
    staged: bool = False,
) -> str:
    context = _active.get()
    if context is not None:
        return context.register_upload(
            alias, path, allow_ambiguous=allow_ambiguous, staged=staged
        )
    return path


def is_registered_upload_ref(source: str) -> bool:
    context = _active.get()
    return context is not None and context.has_upload(source)


def resolve_request_upload(source: str) -> str:
    context = _active.get()
    if context is None:
        raise HTTPException(400, "Upload media references require multipart uploads")
    return context.resolve_upload(source)


def admit_media(source):
    context = _active.get()
    if context is None:
        # Programmatic calls outside the serving app use operator-owned inputs.
        return source
    return _map_media_leaf(source, context.admit)


def admit_structured_media(value, media_keys: Collection[str]):
    """Rewrite only declared media inputs; leave prompts and model configuration intact."""
    context = _active.get()
    if context is None:
        return value
    return map_structured_media(value, media_keys, context.admit)


def localize_request_media_fields(
    sampling_params: Any,
    req: Any,
    specs: Mapping[str, Any],
) -> None:
    """Materialize fields marked ``localize=True`` onto ``sampling_params`` and ``req``."""
    params_dict = vars(sampling_params)
    req_dict = vars(req)
    context = _active.get()
    owned_stack: ExitStack | None = None
    offline_context: RequestMedia | None = None

    try:
        for field_name, spec in specs.items():
            if field_name not in params_dict:
                continue
            value = params_dict[field_name]
            if value is None:
                continue
            if context is None:
                found = False

                def _check(item):
                    nonlocal found
                    if _is_localizable_uri(item):
                        found = True
                    return item

                _apply_media_spec(value, spec, _check)
                if not found:
                    continue
                if offline_context is None:
                    owned_stack = ExitStack()
                    offline_context = RequestMedia(owned_stack)
                local_ctx = offline_context
            else:
                local_ctx = context

            localized = _apply_media_spec(value, spec, local_ctx.localize)
            setattr(sampling_params, field_name, localized)
            if field_name in req_dict:
                setattr(req, field_name, localized)
    except Exception:
        if owned_stack is not None:
            owned_stack.close()
        raise
    if owned_stack is not None:
        req.extra[_LOCALIZED_RESOURCES_EXTRA_KEY] = owned_stack


def cleanup_request_media_fields(req: Any) -> None:
    extra = vars(req).get("extra")
    if not isinstance(extra, dict):
        return
    resources = extra.pop(_LOCALIZED_RESOURCES_EXTRA_KEY, None)
    if resources is not None:
        resources.close()
