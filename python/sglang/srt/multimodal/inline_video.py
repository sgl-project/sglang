"""Inline MP4 input shared by the Messages and Responses adapters."""

import re

MP4_DATA_URI = "data:video/mp4;base64,"
_NON_SPACE = re.compile(r"\S")


def inline_mp4_part(url: str) -> dict:
    # The media loader already decodes Base64 strictly in its I/O worker.
    # Search after the prefix without copying a potentially large payload.
    if not (
        isinstance(url, str)
        and url.startswith(MP4_DATA_URI)
        and _NON_SPACE.search(url, len(MP4_DATA_URI))
    ):
        raise ValueError("video_url must be an inline MP4 data URI with Base64 data")
    return {"type": "video_url", "video_url": {"url": url}}
