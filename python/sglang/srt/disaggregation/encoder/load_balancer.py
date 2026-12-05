"""EPD vision encoder load balancing: media goes where the fewest pixels are in
flight, a stand-in for ViT patches read from the image header."""

import base64
import binascii
import io
import itertools
import random
import threading
from collections import OrderedDict, defaultdict
from typing import Dict, List, Optional, Sequence

from PIL import Image

from sglang.srt.multimodal.modality import Modality

# Weight of media whose size the header does not give (remote URLs, video,
# audio); arbitrary, about one 1024x1024 image.
UNKNOWN_MEDIA_PIXELS = 1 << 20
# Image headers that carry the size (PNG IHDR, JPEG SOF after EXIF) fit here.
_HEADER_BYTES = 64 * 1024


def media_pixels(media) -> int:
    """Pixel count of an image from its header, without decoding the image."""
    if isinstance(media, Image.Image):
        return max(1, media.width * media.height)
    if isinstance(media, dict):
        media = media.get("url")
    if isinstance(media, str) and media.startswith("data:image"):
        encoded = media.partition(",")[2][: _HEADER_BYTES * 4 // 3]
        try:
            media = base64.b64decode(encoded[: len(encoded) // 4 * 4])
        except binascii.Error:
            return UNKNOWN_MEDIA_PIXELS
    if not isinstance(media, bytes):
        return UNKNOWN_MEDIA_PIXELS
    try:
        with Image.open(io.BytesIO(media[:_HEADER_BYTES])) as image:
            width, height = image.size
    except (OSError, ValueError):
        return UNKNOWN_MEDIA_PIXELS
    return max(1, width * height)


def split_by_load(loads: Sequence[int], weights: Sequence[int]) -> List[int]:
    """Cut items, in order, into one contiguous run per encoder (parts join in
    encoder order) so that the encoders' loads end as level as possible."""
    # Each encoder's share is what water-filling adds to it; an item goes to
    # the encoder whose share holds the item's midpoint.
    total = sum(weights)
    ordered = sorted(loads)
    level = ordered[-1] + total / len(ordered)
    prefix = 0
    for k, load in enumerate(ordered, start=1):
        prefix += load
        candidate = (prefix + total) / k
        if k == len(ordered) or candidate <= ordered[k]:
            level = candidate
            break
    bounds = list(itertools.accumulate(max(0.0, level - load) for load in loads))
    counts = [0] * len(loads)
    encoder = 0
    position = 0.0
    for weight in weights:
        midpoint = position + weight / 2
        while encoder < len(bounds) - 1 and bounds[encoder] < midpoint:
            encoder += 1
        counts[encoder] += 1
        position += weight
    return counts


class EncoderLoadBalancer:
    """In-flight pixels per encoder URL, reserved at dispatch and released
    when the encoder answers. Exact for one prefill; with several prefills
    each sees only its own share of an encoder's load.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inflight_pixels: Dict[str, int] = defaultdict(int)

    def assign(
        self, urls: Sequence[str], mm_data: List[dict], pixels: Sequence[int]
    ) -> "OrderedDict[Modality, List[int]]":
        """Per modality, the number of items each URL encodes (index-aligned
        with ``urls``), reserving their pixels."""
        assignment = OrderedDict()
        with self._lock:
            # Under a pixel of random offset breaks ties, so prefills that see
            # the same idle encoders spread out instead of all taking the first.
            loads = [self._inflight_pixels[url] + random.random() for url in urls]
            for modality in dict.fromkeys(item["modality"] for item in mm_data):
                weights = [
                    weight
                    for item, weight in zip(mm_data, pixels)
                    if item["modality"] == modality
                ]
                counts = split_by_load(loads, weights)
                start = 0
                for index, count in enumerate(counts):
                    reserved = sum(weights[start : start + count])
                    loads[index] += reserved
                    self._inflight_pixels[urls[index]] += reserved
                    start += count
                assignment[modality] = counts
        return assignment

    def reroute(
        self, src: str, urls: Sequence[str], exclude: set, pixels: int
    ) -> Optional[str]:
        """Move a part's reservation from ``src`` to the least loaded of
        ``urls`` not in ``exclude``; None when no encoder is left."""
        with self._lock:
            candidates = [url for url in urls if url not in exclude]
            self._inflight_pixels[src] -= pixels
            if not candidates:
                return None
            dst = min(candidates, key=self._inflight_pixels.__getitem__)
            self._inflight_pixels[dst] += pixels
            return dst

    def release(self, url: str, pixels: int) -> None:
        with self._lock:
            self._inflight_pixels[url] -= pixels
