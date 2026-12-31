# SPDX-License-Identifier: Apache-2.0
import base64
import os
import re
import tempfile
from pathlib import Path

from sglang.srt.multimodal.media_budget import MediaBudgetExceeded, charge_base64


def inline_local_image_paths(image_paths):
    """inline head-owned files; anything the head cannot stat as a file passes through"""
    paths = image_paths if isinstance(image_paths, (list, tuple)) else [image_paths]
    return [
        "data:application/octet-stream;base64,"
        + base64.b64encode(Path(path).read_bytes()).decode("ascii")
        if isinstance(path, str) and os.path.isfile(path)
        else path
        for path in paths
    ]


def temporary_media_directory() -> tempfile.TemporaryDirectory:
    # tempfile's implicit search can fall back to another disk. A configured
    # per-service scratch volume must either be used or fail the request.
    root = os.environ.get("TMPDIR") or None
    if root is not None and not os.path.isabs(root):
        raise ValueError("TMPDIR for temporary media must be an absolute path")
    return tempfile.TemporaryDirectory(prefix="sglang_", dir=root)


def ensure_path_within_root(target_path: str, root_dir: str) -> str:
    root_path = Path(root_dir).resolve()
    candidate = Path(target_path).resolve()
    if root_path != candidate and root_path not in candidate.parents:
        raise ValueError("Upload path escapes the uploads root")
    return str(candidate)


def save_image_bytes_to_path(content: bytes, target_path: str) -> str:
    """Publish a complete input without truncating an existing file on failure."""
    directory = os.path.dirname(target_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    fd, part_path = tempfile.mkstemp(dir=directory)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
        os.replace(part_path, target_path)
    finally:
        if os.path.exists(part_path):
            os.remove(part_path)
    return target_path


def save_base64_image_to_path(
    base64_data: str, target_path: str, *, uploads_root: str | None = None
) -> str:
    b64_format_hint = (
        "Failed to decode base64 image. "
        "Expected format: `data:[<media-type>];base64,<data>`"
    )

    match = re.match(r"data:([^,;\r\n]*)(;base64)?,((?s:.*))", base64_data)
    if not match:
        raise ValueError(b64_format_hint)
    media_type = match.group(1)
    is_base64 = match.group(2)
    if not is_base64:
        raise ValueError(f"{b64_format_hint} (missing ;base64 marker)")
    data = match.group(3)
    if not data:
        raise ValueError(f"{b64_format_hint} (empty data payload)")

    if media_type.startswith("image/"):
        ext = media_type.split("/")[-1].lower()
        if ext == "jpeg":
            ext = "jpg"
    else:
        ext = "jpg"
    target_path = f"{target_path}.{ext}"
    if uploads_root is not None:
        target_path = ensure_path_within_root(target_path, uploads_root)
    try:
        data = "".join(data.split())
        charge_base64(data)
        image_data = base64.b64decode(data, validate=True)
    except MediaBudgetExceeded:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to decode base64 image: {str(exc)}") from exc

    return save_image_bytes_to_path(image_data, target_path)
