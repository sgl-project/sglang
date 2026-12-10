# SPDX-License-Identifier: Apache-2.0
"""Admit local media while client references and server-created files are distinguishable."""

import re
import tempfile
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
from urllib.parse import unquote, urlsplit

from fastapi import HTTPException

from sglang.multimodal_gen.runtime.utils.image_io import temporary_media_directory
from sglang.srt.multimodal.media_io import read_local_media_file

_active = ContextVar("diffusion_request_media", default=None)


class RequestMedia:
    def __init__(self, resources):
        self.resources = resources
        self.uploads = set()
        self.snapshots = {}
        self.directory = None

    def admit(self, source):
        if not isinstance(source, str) or not source or source in self.uploads:
            return source
        if source.lower().startswith(("http://", "https://", "data:", "base64:")):
            return source
        if source.startswith(("tar+offset://", "tar+b64header://")):
            scheme, reference = source.split("://", 1)
            archive, separator, header = reference.rpartition(":")
            if not separator or not archive or "://" in archive:
                raise HTTPException(400, "Invalid archive media reference")
            return f"{scheme}://{self.snapshot(archive)}:{header}"
        path = source
        if source.lower().startswith("file:"):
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

    def snapshot(self, path):
        if path in self.snapshots:
            return self.snapshots[path]
        try:
            data = read_local_media_file(path)
        except (ValueError, OSError):
            raise HTTPException(
                400, "Invalid or disallowed local media source"
            ) from None
        if self.directory is None:
            self.directory = self.resources.enter_context(temporary_media_directory())
        suffix = Path(path).suffix.lower()
        if not re.fullmatch(r"\.[a-z0-9]{1,10}", suffix):
            suffix = ""
        with tempfile.NamedTemporaryFile(
            dir=self.directory, suffix=suffix, delete=False
        ) as f:
            f.write(data)
        self.snapshots[path] = f.name
        self.uploads.add(f.name)
        return f.name


@contextmanager
def request_media_scope(resources=None):
    with ExitStack() as owned:
        token = _active.set(RequestMedia(resources if resources is not None else owned))
        try:
            yield
        finally:
            _active.reset(token)


def record_server_upload(path):
    context = _active.get()
    if context is not None:
        context.uploads.add(path)
    return path


def admit_media(source):
    context = _active.get()
    if context is None:
        # Programmatic calls outside the serving app use operator-owned inputs.
        return source
    if isinstance(source, (tuple, list)):
        return [admit_media(item) for item in source]
    return context.admit(source)


def admit_structured_media(value, media_keys):
    """Rewrite only declared media inputs; leave prompts and model configuration intact."""
    if isinstance(value, list):
        return [admit_structured_media(item, media_keys) for item in value]
    if isinstance(value, dict):
        return {
            key: admit_media(item)
            if key in media_keys
            else admit_structured_media(item, media_keys)
            for key, item in value.items()
        }
    return value
