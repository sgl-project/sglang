"""Wire-format helpers for metadata-only image sizes sent to PD decode workers.

In prefill/decode disaggregation, decode workers never run the vision encoder;
they only need each image's post-EXIF ``(width, height)`` (plus optional
per-image request options and content hash) to expand visual placeholder tokens
and compute MRoPE positions.

Wire format (carried inside ``image_url.url`` or ``image_data`` entries)::

    sglang-image-size://<width>x<height>[#sha256=<64-hex-chars>]

Non-decode workers and unsupported models reject this scheme fail-closed.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.modality import Modality

IMAGE_SIZE_URI_SCHEME = "sglang-image-size://"

_URI_RE = re.compile(
    r"^sglang-image-size://([1-9][0-9]*)x([1-9][0-9]*)(?:#sha256=([0-9a-fA-F]{64}))?$"
)
_MAX_IMAGE_DIM = 1 << 20


@dataclass(frozen=True)
class ImageSizeSpec:
    """Parsed metadata-only image specification for PD decode."""

    width: int
    height: int
    content_hash: Optional[str] = None
    raw_item: Any = None

    def identity_bytes(self, *, preprocess_key: str = "") -> bytes:
        """Return a 32-byte identity suitable for ``MultimodalDataItem.set_identity``.

        When a content hash is supplied (e.g. SHA-256 of the prefetched image
        bytes), derive a deterministic domain-separated digest incorporating
        the effective preprocessing/resize signature so identical images with
        different resize parameters never share a Decode KV cache entry.
        Otherwise use a fresh random digest so distinct images with identical
        dimensions never collide.
        """
        if self.content_hash is not None:
            return hashlib.sha256(
                f"sglang-image-size:v2:{self.width}x{self.height}:"
                f"{self.content_hash}:{preprocess_key}".encode("ascii")
            ).digest()
        return hashlib.sha256(
            f"sglang-image-size:v2:anon:{uuid.uuid4().hex}".encode("ascii")
        ).digest()


def _extract_uri(item: Any) -> Optional[str]:
    if isinstance(item, str):
        return item
    if isinstance(item, ImageData):
        return item.url if isinstance(item.url, str) else None
    if isinstance(item, dict):
        url = item.get("url")
        return url if isinstance(url, str) else None
    return None


def is_image_size_uri(item: Any) -> bool:
    """Return True if ``item`` carries a ``sglang-image-size://`` URI."""
    uri = _extract_uri(item)
    return uri is not None and uri.startswith(IMAGE_SIZE_URI_SCHEME)


def has_any_image_size_uri(image_data: Any) -> bool:
    """Return True if ``image_data`` (scalar or list) contains any image-size URI."""
    if image_data is None:
        return False
    if isinstance(image_data, (list, tuple)):
        return any(is_image_size_uri(item) for item in image_data)
    return is_image_size_uri(image_data)


def parse_image_size_uri(item: Any) -> ImageSizeSpec:
    """Parse a single ``sglang-image-size://`` item into an ``ImageSizeSpec``."""
    uri = _extract_uri(item)
    if uri is None or not uri.startswith(IMAGE_SIZE_URI_SCHEME):
        raise ValueError(
            "expected a sglang-image-size://<width>x<height> URI for every "
            "image when using metadata-only PD decode"
        )
    match = _URI_RE.match(uri)
    if match is None:
        raise ValueError(f"invalid image size URI: {uri!r}")
    width = int(match.group(1))
    height = int(match.group(2))
    if width > _MAX_IMAGE_DIM or height > _MAX_IMAGE_DIM:
        raise ValueError(
            f"image size URI dimensions exceed {_MAX_IMAGE_DIM}: {width}x{height}"
        )
    content_hash = match.group(3).lower() if match.group(3) is not None else None
    return ImageSizeSpec(
        width=width,
        height=height,
        content_hash=content_hash,
        raw_item=item,
    )


def parse_image_size_uris(image_data: Any) -> List[ImageSizeSpec]:
    """Parse all entries of ``image_data`` as ``ImageSizeSpec``s.

    Rejects mixed lists where some items are real images and others are
    ``sglang-image-size://`` URIs.
    """
    items: Sequence[Any] = (
        image_data if isinstance(image_data, (list, tuple)) else [image_data]
    )
    return [parse_image_size_uri(item) for item in items if item is not None]


def build_decode_image_metadata_item(
    *,
    spec: ImageSizeSpec,
    offsets: List[tuple[int, int]],
    model_specific_data: Optional[dict] = None,
    preprocess_key: str = "",
) -> MultimodalDataItem:
    """Build a metadata-only ``MultimodalDataItem`` (``feature=None``) for PD decode."""
    msd = dict(model_specific_data or {})
    key_parts = []
    grid = msd.get("image_grid_thw")
    if grid is not None:
        grid_list = grid.tolist() if hasattr(grid, "tolist") else grid
        key_parts.append(f"grid={grid_list!r}")
    if preprocess_key:
        key_parts.append(preprocess_key)
    item = MultimodalDataItem(
        modality=Modality.IMAGE,
        offsets=offsets,
        feature=None,
        model_specific_data=msd,
    )
    item.set_identity(spec.identity_bytes(preprocess_key=";".join(key_parts)))
    return item
