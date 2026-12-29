from array import array
from typing import Optional, Sequence

import numpy as np

from sglang.srt.managers.req_types import (
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    _compute_pad_values,
)
from sglang.srt.multimodal.cache.digest import structured_digest
from sglang.srt.multimodal.cache.prefix_identity import (
    MediaCacheSpan,
    MediaPrefixIdentity,
)
from sglang.srt.multimodal.modality import Modality


def media_prefix_for_prompt(
    input_ids: Sequence[int], mm_items: Sequence[MultimodalDataItem]
) -> Optional[MediaPrefixIdentity]:
    """Bind complete identities at their first token; isolate an uncertain suffix."""
    if input_ids is None or any(not item.offsets for item in mm_items):
        return None
    ids = (
        np.frombuffer(input_ids, dtype=np.int64)
        if isinstance(input_ids, array) and input_ids.typecode == "q"
        else np.asarray(input_ids, dtype=np.int64)
    )
    spans = []
    cursor = 0
    unsafe = len(ids)
    # A processor can yield many patch rows for the same image.
    keys = [item.cache_key for item in mm_items]
    canonical_pads = [_compute_pad_values(key) for key in keys]
    layout = []
    for i, item in enumerate(mm_items):
        for offset in item.offsets:
            if not isinstance(offset, (tuple, list)) or len(offset) != 2:
                return None
            start, end = offset
            if type(start) is not int or type(end) is not int:
                return None
            layout.append((start, end, i))
    for start, end, index in sorted(layout):
        if start < 0 or end < start:
            return None  # no trustworthy position for this item
        if start < cursor:
            unsafe = min(start, spans[-1].start)
            break
        gap = ids[cursor:start] >= MM_PAD_SHIFT_VALUE
        if gap.any():
            unsafe = cursor + int(gap.argmax())
            break
        if end >= len(ids):
            unsafe = min(start, len(ids))
            break
        if mm_items[index].modality != Modality.IMAGE:
            unsafe = start
            break
        tokens = ids[start : end + 1]
        canonical = canonical_pads[index]
        # both legacy scalar placement and repeated wide padding have a
        # full identity in the sidecar, even for a single token
        if not (
            all(
                (tokens[j :: len(canonical)] == value).all()
                for j, value in enumerate(canonical[: len(tokens)])
            )
            or (tokens == canonical[0]).all()
        ):
            unsafe = start
            break
        spans.append(MediaCacheSpan(start, end + 1, keys[index]))
        cursor = end + 1
    else:
        gap = ids[cursor:] >= MM_PAD_SHIFT_VALUE
        if gap.any():
            unsafe = cursor + int(gap.argmax())

    if unsafe < len(ids):
        # use whole-layout isolation only from the first uncertain token
        spans = [span for span in spans if span.end <= unsafe]
        suffix_key = structured_digest(
            (
                "sglang-mm-opaque-suffix-v1",
                tuple((key, tuple(item.offsets)) for key, item in zip(keys, mm_items)),
            )
        )
        spans.append(MediaCacheSpan(unsafe, unsafe + 1, suffix_key))
    return MediaPrefixIdentity.from_spans(spans)
