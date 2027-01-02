"""Cache-only image identity words for whole-page radix comparisons."""

import hashlib
from array import array
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from sglang.srt.managers.req_types import (
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    _compute_pad_values,
)
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat

# high signed-int64 range disjoint from both vocabulary IDs and canonical pads
_PROOF_TAG = 3 << 61
_WORD_BYTES = 7
_WORD_COUNT = 5  # 32 bytes split into 7 + 7 + 7 + 7 + 4
MM_PAGE_NAMESPACE = "sglang-mm-page-v1:"
MM_PAGE_PROOF_NAMESPACE = MM_PAGE_NAMESPACE + "pages:"


def is_mm_page_proof_namespace(salt: str | None) -> bool:
    return isinstance(salt, str) and salt.startswith(MM_PAGE_PROOF_NAMESPACE)


@dataclass(frozen=True, slots=True)
class MediaCacheProof:
    words_by_start: tuple[tuple[int, tuple[int, ...]], ...]

    @classmethod
    def build(
        cls, ids: Sequence[int], items: Sequence[MultimodalDataItem], page_size: int
    ) -> "MediaCacheProof | None":
        """Require each complete proof to fit in its media span's first cache page."""
        if page_size < _WORD_COUNT or ids is None or not items:
            return None
        tokens = np.asarray(ids)
        if tokens.ndim != 1 or tokens.dtype.kind not in "iu":
            return None
        cursor = 0
        proofs = []
        for item in items:
            if (
                item.modality != Modality.IMAGE
                or item.format != MultimodalInputFormat.NORMAL
                or not item.offsets
                or len(item.offsets) != 1
                or not isinstance(item.identity, bytes)
                or len(item.identity) != 32
            ):
                return None
            offset = item.offsets[0]
            if not isinstance(offset, (tuple, list)) or len(offset) != 2:
                return None
            start, end = offset
            if type(start) is not int or type(end) is not int:
                return None
            length = end - start + 1
            if (
                start < cursor
                or end >= len(tokens)
                or length < _WORD_COUNT
                or start % page_size + _WORD_COUNT > page_size
                or (tokens[cursor:start] >= MM_PAD_SHIFT_VALUE).any()
            ):
                return None
            canonical = _compute_pad_values(item.identity)
            span = tokens[start : end + 1]
            if not all(
                (span[i :: len(canonical)] == pad).all()
                for i, pad in enumerate(canonical)
            ):
                return None
            digest = hashlib.sha256(
                b"sglang-mm-cache-page-v1\0" + length.to_bytes(8, "big") + item.identity
            ).digest()
            words = tuple(
                _PROOF_TAG | int.from_bytes(digest[i : i + _WORD_BYTES], "big")
                for i in range(0, len(digest), _WORD_BYTES)
            )
            proofs.append((start, words))
            cursor = end + 1
        if (tokens[cursor:] >= MM_PAD_SHIFT_VALUE).any():
            return None
        return cls(tuple(proofs))

    def apply(self, token_ids: array) -> array:
        """Project an absolute request prefix, never a suffix or model input in place."""
        projected = array("q", token_ids)
        for start, words in self.words_by_start:
            if start >= len(projected):
                break
            for offset, word in enumerate(words[: len(projected) - start], start):
                projected[offset] = word
        return projected
