import re

MP4_DATA_URI = "data:video/mp4;base64,"
_NON_SPACE = re.compile(r"\S")


def is_inline_mp4(value: object) -> bool:
    return isinstance(value, str) and value.startswith(MP4_DATA_URI)


def inline_mp4_part(url: str) -> dict:
    if not is_inline_mp4(url) or not _NON_SPACE.search(url, len(MP4_DATA_URI)):
        raise ValueError("video_url must be an inline MP4 data URI with Base64 data")
    return {"type": "video_url", "video_url": {"url": url}}
