# SPDX-License-Identifier: Apache-2.0
"""Validate and store uploaded or remote image inputs."""

# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo
import asyncio
import inspect
import os
import re
import tempfile
from contextlib import asynccontextmanager, suppress
from typing import Any, List, Union
from urllib.parse import urljoin, urlparse

import httpx
from requests.utils import get_environ_proxies, select_proxy
from starlette.datastructures import UploadFile

from sglang.multimodal_gen.runtime.entrypoints.local_media import (
    record_server_upload,
)
from sglang.multimodal_gen.runtime.utils.image_io import (
    ensure_path_within_root,
    save_base64_image_to_path,
    save_image_bytes_to_path,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import (
    init_logger,
)
from sglang.srt.multimodal.media_budget import charge_media_bytes
from sglang.srt.multimodal.media_io import (
    approved_media_addresses,
    media_url_max_file_size_bytes,
    media_url_timeout,
    validate_remote_media_url,
)

logger = init_logger(__name__)


def sanitize_upload_filename(filename: str, fallback: str) -> str:
    name = os.path.basename((filename or "").replace("\\", "/"))
    if not name or name in {".", ".."}:
        name = fallback

    stem, ext = os.path.splitext(name)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    safe_ext = re.sub(r"[^A-Za-z0-9.]+", "", ext)
    if not safe_stem:
        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", fallback).strip("._") or "upload"
    return f"{safe_stem}{safe_ext}"


async def save_image_to_path(
    image: Union[UploadFile, bytes, str],
    target_path: str,
    *,
    uploads_root: str | None = None,
) -> str:
    if uploads_root is not None:
        target_path = ensure_path_within_root(target_path, uploads_root)
    input_path = await _maybe_url_image(
        image,
        target_path,
        uploads_root=uploads_root,
    )
    if input_path is None:
        input_path = await _save_upload_to_path(image, target_path)
    return record_server_upload(input_path)


# Helpers
async def save_first_input_image(
    image_sources,
    request_id: str,
    uploads_dir: str,
) -> str | None:
    """Save the first input image from a list of sources and return its path."""
    image_list = merge_image_input_list(image_sources)
    if not image_list:
        return None
    image = image_list[0]

    os.makedirs(uploads_dir, exist_ok=True)

    filename = image.filename if hasattr(image, "filename") else "url_image"
    safe_name = sanitize_upload_filename(filename, "url_image")
    target_path = os.path.join(uploads_dir, f"{request_id}_{safe_name}")
    return await save_image_to_path(
        image,
        target_path,
        uploads_root=uploads_dir,
    )


async def _save_upload_to_path(
    upload: Union[UploadFile, bytes], target_path: str
) -> str:
    if isinstance(upload, UploadFile):
        directory = os.path.dirname(target_path)
        os.makedirs(directory, exist_ok=True)
        fd, part_path = tempfile.mkstemp(dir=directory)
        try:
            with os.fdopen(fd, "wb") as f:
                while chunk := await upload.read(64 * 1024):
                    charge_media_bytes(len(chunk))
                    f.write(chunk)
            os.replace(part_path, target_path)
        finally:
            if os.path.exists(part_path):
                os.remove(part_path)
        return target_path
    if isinstance(upload, bytes):
        content = upload
    elif isinstance(upload, (bytearray, memoryview)):
        content = bytes(upload)
    else:
        read = getattr(upload, "read", None)
        if not callable(read):
            raise TypeError(f"Unsupported image upload type: {type(upload).__name__}")
        content = read()
        if inspect.isawaitable(content):
            content = await content
        if isinstance(content, (bytearray, memoryview)):
            content = bytes(content)
        if not isinstance(content, bytes):
            raise TypeError(
                f"Image upload read() returned {type(content).__name__}, expected bytes"
            )
    charge_media_bytes(len(content))
    return save_image_bytes_to_path(content, target_path)


async def _maybe_url_image(
    img_url: str,
    target_path: str,
    *,
    uploads_root: str | None = None,
) -> str | None:
    if not isinstance(img_url, str):
        return None

    if img_url.lower().startswith(("http://", "https://")):
        input_path = await _save_url_image_to_path(
            img_url, target_path, uploads_root=uploads_root
        )
        return input_path
    elif img_url.startswith("data:image"):
        # encode image base64 url and persist on disk
        input_path = save_base64_image_to_path(
            img_url, target_path, uploads_root=uploads_root
        )
        return input_path
    else:
        raise ValueError("Unsupported image url format")


# Seconds for one image URL, redirects and retries included, when neither
# --media-url-timeout nor REQUEST_TIMEOUT is set.
_IMAGE_DOWNLOAD_TIMEOUT_S = 10


_MAX_IMAGE_DOWNLOAD_REDIRECTS = 5


_IMAGE_REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}

_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"})
_IMAGE_CONTENT_TYPE_EXTENSIONS = (
    ("jpeg", ".jpg"),
    ("jpg", ".jpg"),
    ("png", ".png"),
    ("webp", ".webp"),
)


def _image_extension_from_url(url: str) -> str | None:
    _, ext = os.path.splitext(urlparse(url).path)
    ext = ext.lower()
    if ext not in _IMAGE_EXTENSIONS:
        return None
    return ".jpg" if ext == ".jpeg" else ext


def _image_extension_from_content_type(content_type: str) -> str | None:
    for marker, ext in _IMAGE_CONTENT_TYPE_EXTENSIONS:
        if marker in content_type:
            return ext
    return None


async def _download_capped_to_temp_file(
    response: httpx.Response, directory: str
) -> str:
    max_bytes = media_url_max_file_size_bytes()
    too_large = f"Image exceeds the {max_bytes} byte download limit"
    declared = response.headers.get("content-length")
    if max_bytes and declared and declared.isdigit() and int(declared) > max_bytes:
        raise ValueError(too_large)
    encoding = response.headers.get("content-encoding", "identity").strip().lower()
    if encoding not in ("", "identity"):
        # Bytes are counted as received, so a compressed body is not decoded here.
        raise ValueError(f"Unsupported Content-Encoding for image: {encoding}")
    fd, part_path = tempfile.mkstemp(dir=directory)
    try:
        with os.fdopen(fd, "wb") as f:
            total = 0
            async for chunk in response.aiter_raw():
                charge_media_bytes(len(chunk))
                total += len(chunk)
                if max_bytes and total > max_bytes:
                    raise ValueError(too_large)
                await asyncio.to_thread(f.write, chunk)
    except BaseException:
        os.remove(part_path)
        raise
    return part_path


@asynccontextmanager
async def _open_image_response(client: httpx.AsyncClient, url: str, timeout: float):
    origin = httpx.URL(url)
    if select_proxy(url, get_environ_proxies(url)):
        raise ValueError(
            "Pinned media connections require a direct route; configure NO_PROXY for the media origin"
        )
    addresses = await asyncio.to_thread(approved_media_addresses, origin.host)
    for index, address in enumerate(addresses):
        request = client.build_request(
            "GET",
            origin.copy_with(host=str(address)),
            timeout=timeout,
            headers={
                "Host": origin.netloc.decode("ascii"),
                "Accept-Encoding": "identity",
            },
            extensions={"sni_hostname": origin.raw_host.decode("ascii")},
        )
        # Each numeric URL represents one virtual host for this hop only.
        request.headers.pop("cookie", None)
        try:
            response = await client.send(request, stream=True)
            break
        except (httpx.ConnectError, httpx.ConnectTimeout):
            if index + 1 == len(addresses):
                raise
    try:
        yield response
    finally:
        await response.aclose()


async def _save_url_image_to_path(
    image_url: str, target_path: str, *, uploads_root: str | None = None
) -> str:
    """Download image from URL and save to target path.

    Redirects are followed manually so every destination is validated
    against the media URL policy before a connection is made. One deadline,
    the configured media URL timeout, covers every redirect and retry.
    """

    def _is_retryable_download_error(error: Exception) -> bool:
        if isinstance(error, httpx.HTTPStatusError):
            status_code = error.response.status_code
            # Retry on rate limit and transient server-side failures.
            return status_code == 429 or 500 <= status_code < 600
        # Retry on transient network/protocol issues.
        return isinstance(
            error,
            (
                httpx.TimeoutException,
                httpx.NetworkError,
                httpx.RemoteProtocolError,
            ),
        )

    os.makedirs(os.path.dirname(target_path), exist_ok=True)

    max_attempts = 3
    backoff_seconds = 0.2
    timeout = media_url_timeout(_IMAGE_DOWNLOAD_TIMEOUT_S)

    async def download() -> str:
        nonlocal target_path
        async with httpx.AsyncClient(
            follow_redirects=False,
            trust_env=False,
            verify=httpx.create_ssl_context(),
            limits=httpx.Limits(max_keepalive_connections=0),
        ) as client:
            for attempt in range(1, max_attempts + 1):
                part_path = None
                try:
                    current_url = await asyncio.to_thread(
                        validate_remote_media_url, image_url
                    )
                    downloaded = False
                    for redirect_count in range(_MAX_IMAGE_DOWNLOAD_REDIRECTS + 1):
                        async with _open_image_response(
                            client, current_url, timeout
                        ) as response:
                            location = response.headers.get("Location")
                            if (
                                response.status_code in _IMAGE_REDIRECT_STATUS_CODES
                                and location
                            ):
                                if redirect_count == _MAX_IMAGE_DOWNLOAD_REDIRECTS:
                                    raise httpx.TooManyRedirects(
                                        "Image URL exceeded "
                                        f"{_MAX_IMAGE_DOWNLOAD_REDIRECTS} "
                                        f"redirects: {image_url}"
                                    )
                                current_url = await asyncio.to_thread(
                                    validate_remote_media_url,
                                    urljoin(current_url, location),
                                )
                                continue
                            response.raise_for_status()
                            part_path = await _download_capped_to_temp_file(
                                response, os.path.dirname(target_path)
                            )

                            # Determine file extension from the final URL,
                            # response content type, or the original URL.
                            if not os.path.splitext(target_path)[1]:
                                content_type = response.headers.get(
                                    "content-type", ""
                                ).lower()

                                ext = _image_extension_from_url(current_url)
                                if ext is None and content_type.startswith("image/"):
                                    ext = (
                                        _image_extension_from_content_type(content_type)
                                        or _image_extension_from_url(image_url)
                                        or ".jpg"
                                    )
                                if ext is None:
                                    ext = _image_extension_from_url(image_url)
                                if ext is None:
                                    if content_type != "application/octet-stream":
                                        raise ValueError(
                                            f"URL does not point to an image. Content-Type: {content_type}"
                                        )
                                    ext = ".jpg"
                                target_path = f"{target_path}{ext}"

                            if uploads_root is not None:
                                target_path = ensure_path_within_root(
                                    target_path, uploads_root
                                )
                            # same-filesystem rename publishes only a complete download
                            os.replace(part_path, target_path)
                            downloaded = True
                        if downloaded:
                            return target_path
                    raise AssertionError("unreachable")
                except Exception as e:
                    if attempt == max_attempts or not _is_retryable_download_error(e):
                        raise
                    wait_s = backoff_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        "Retrying image download (%s/%s) for %s after %.1fs due to: %s",
                        attempt,
                        max_attempts,
                        image_url,
                        wait_s,
                        e,
                    )
                    await asyncio.sleep(wait_s)
                finally:
                    if part_path is not None:
                        with suppress(FileNotFoundError):
                            os.remove(part_path)

    try:
        return await asyncio.wait_for(download(), timeout)
    except Exception as e:
        # The message reaches the client; the URL and the cause stay in the log.
        logger.warning("Image download failed for %s: %s", image_url, e)
        raise ValueError("Failed to download image from URL") from e


def merge_image_input_list(*inputs: Union[List, Any, None]) -> List:
    """
    Merge multiple image input sources into a single list.

    This function handles both single items and lists of items, merging them
    into a single flattened list. Useful for processing images, URLs, or other
    multimedia inputs that can come as either single items or lists.

    Args:
        *inputs: Variable number of inputs, each can be None, single item, or list

    Returns:
        List: Flattened list of all non-None inputs

    Example:
        >>> merge_image_input_list(["img1", "img2"], "img3", None)
        ["img1", "img2", "img3"]
    """
    result = []
    for input_item in inputs:
        if input_item is not None:
            if isinstance(input_item, list):
                result.extend(input_item)
            else:
                result.append(input_item)
    return result
