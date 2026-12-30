# SPDX-License-Identifier: Apache-2.0
"""External encoder handoff wire format, validation, and selective-encoding helpers."""

from __future__ import annotations

import json
from typing import AbstractSet, Any, Dict, List, Optional, Sequence, Tuple, Union

import fastapi
import msgspec

from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.multimodal.modality import Modality

MM_EMBEDDING_MISSING_CACHE_MISS = "MM_EMBEDDING_MISSING_CACHE_MISS"
DEFAULT_REPLAY_WINDOW = 128
_REPLAY_WINDOW_MODEL_TYPES = frozenset({"deepseek_v4", "deepseek_v41"})


class EncoderHandoffPart(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    modality: str
    items: int


class EncoderHandoffItem(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    item_index: int
    encoder_url: str
    req_id: str
    part_idx: int = 0
    modality: str = "image"


class EncoderHandoff(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """The ``encoder_handoff`` request field.

    Supports both:
    - legacy ``{encoder_url, parts}`` where one encoder received
      ``{rid}_local_part_{index}`` requests, and
    - selective ``{items: [{item_index, encoder_url, req_id, part_idx, modality}]}``
      where ``items`` may be empty (all KV-cached) or a multi-encoder subset.
    """

    encoder_url: Optional[str] = None
    parts: Optional[list[EncoderHandoffPart]] = None
    items: Optional[list[EncoderHandoffItem]] = None


class ParsedEncoderHandoff(msgspec.Struct, frozen=True):
    """Validated external encoder handoff ready for legacy or selective dispatch."""

    encoder_url: Optional[str] = None
    num_items_assigned: Optional[Dict[Modality, List[int]]] = None
    items: Optional[Tuple[EncoderHandoffItem, ...]] = None

    @property
    def is_selective(self) -> bool:
        return self.items is not None


class AbortHTTPException(fastapi.HTTPException):
    """HTTPException carrying scheduler abort err_type and structured details."""

    def __init__(
        self,
        *,
        status_code: int,
        detail: str,
        err_type: Optional[str] = None,
        error_details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(status_code=status_code, detail=detail)
        self.err_type = err_type
        self.error_details = (
            error_details
            if error_details is not None
            else parse_mm_missing_cache_miss_details(detail)
        )


def _decode_encoder_handoff(
    raw_handoff: Union[bytes, bytearray, memoryview, str, dict, EncoderHandoff],
) -> EncoderHandoff:
    if isinstance(raw_handoff, EncoderHandoff):
        return raw_handoff
    if isinstance(raw_handoff, (bytes, bytearray, memoryview)):
        return msgspec.json.decode(memoryview(raw_handoff), type=EncoderHandoff)
    if isinstance(raw_handoff, str):
        return msgspec.json.decode(raw_handoff.encode("utf-8"), type=EncoderHandoff)
    if isinstance(raw_handoff, dict):
        return msgspec.convert(raw_handoff, type=EncoderHandoff, strict=True)
    raise ValueError(
        f"encoder_handoff must be a JSON object, got {type(raw_handoff).__name__}"
    )


def _check_encoder_url(url: str, allowed_encoder_urls: AbstractSet[str]) -> str:
    normalized = url.rstrip("/")
    if not normalized:
        raise ValueError("encoder_handoff encoder_url must be non-empty")
    if allowed_encoder_urls and normalized not in allowed_encoder_urls:
        raise ValueError("encoder_handoff names an encoder outside --encoder-urls")
    return normalized


def parse_encoder_handoff(
    raw_handoff: Union[bytes, bytearray, memoryview, str, dict, EncoderHandoff],
    *,
    allowed_encoder_urls: AbstractSet[str] = frozenset(),
    limits: Optional[Dict[str, int]] = None,
) -> ParsedEncoderHandoff:
    """Decode and validate legacy or per-item ``encoder_handoff``."""
    selected = _decode_encoder_handoff(raw_handoff)
    effective_limits = limits or {}

    if selected.items is not None:
        if selected.encoder_url is not None or selected.parts is not None:
            raise ValueError(
                "encoder_handoff cannot specify both items and encoder_url/parts"
            )
        seen_indices: set[int] = set()
        modality_counts: Dict[Modality, int] = {}
        normalized_items: List[EncoderHandoffItem] = []
        for entry in selected.items:
            if type(entry.item_index) is not int or entry.item_index < 0:
                raise ValueError(
                    f"encoder_handoff item_index must be a non-negative int, "
                    f"got {entry.item_index!r}"
                )
            if entry.item_index in seen_indices:
                raise ValueError(
                    f"encoder_handoff contains duplicate item_index {entry.item_index}"
                )
            seen_indices.add(entry.item_index)
            url = _check_encoder_url(entry.encoder_url, allowed_encoder_urls)
            if not entry.req_id:
                raise ValueError("encoder_handoff item req_id must be non-empty")
            if type(entry.part_idx) is not int or entry.part_idx < 0:
                raise ValueError(
                    f"encoder_handoff part_idx must be a non-negative int, "
                    f"got {entry.part_idx!r}"
                )
            modality = Modality.from_str(entry.modality)
            modality_counts[modality] = modality_counts.get(modality, 0) + 1
            limit = effective_limits.get(modality.name.lower())
            if limit is not None and modality_counts[modality] > limit:
                raise ValueError(
                    f"{modality.name.lower()} count exceeds --limit-mm-data-per-request"
                )
            normalized_items.append(
                EncoderHandoffItem(
                    item_index=entry.item_index,
                    encoder_url=url,
                    req_id=entry.req_id,
                    part_idx=entry.part_idx,
                    modality=modality.name.lower(),
                )
            )
        normalized_items.sort(key=lambda item: item.item_index)
        return ParsedEncoderHandoff(items=tuple(normalized_items))

    if selected.encoder_url is None or selected.parts is None:
        raise ValueError(
            "encoder_handoff must provide either items or both encoder_url and parts"
        )
    url = _check_encoder_url(selected.encoder_url, allowed_encoder_urls)
    assigned: Dict[Modality, List[int]] = {}
    for part in selected.parts:
        modality = Modality.from_str(part.modality)
        if part.items <= 0 or modality in assigned:
            raise ValueError("encoder_handoff parts must be nonempty and distinct")
        limit = effective_limits.get(modality.name.lower())
        if limit is not None and part.items > limit:
            raise ValueError(
                f"{modality.name.lower()} count exceeds --limit-mm-data-per-request"
            )
        assigned[modality] = [part.items]
    if not assigned:
        raise ValueError("encoder_handoff names no media")
    return ParsedEncoderHandoff(encoder_url=url, num_items_assigned=assigned)


def validate_handoff_items_against_mm_inputs(
    items: Sequence[EncoderHandoffItem],
    mm_items: Optional[Sequence[MultimodalDataItem]],
) -> None:
    """Check that every selective handoff item targets a valid multimodal descriptor."""
    if not items:
        return
    if not mm_items:
        raise ValueError(
            "encoder_handoff.items requires multimodal metadata (mm_metadata)"
        )
    num_items = len(mm_items)
    for entry in items:
        if entry.item_index >= num_items:
            raise ValueError(
                f"encoder_handoff item_index {entry.item_index} out of range "
                f"for {num_items} multimodal item(s)"
            )
        expected_modality = mm_items[entry.item_index].modality
        actual_modality = Modality.from_str(entry.modality)
        if actual_modality != expected_modality:
            raise ValueError(
                f"encoder_handoff item_index {entry.item_index} modality "
                f"{actual_modality.name.lower()} does not match metadata modality "
                f"{expected_modality.name.lower()}"
            )


def resolve_mm_replay_window(
    model_type: Optional[str],
    *,
    enable_encoder_swa_bounded_replay: bool = False,
) -> int:
    """Return the SWA prefix replay window (tokens) that still needs MM embeddings."""
    if enable_encoder_swa_bounded_replay:
        return DEFAULT_REPLAY_WINDOW
    if model_type is not None and model_type.lower() in _REPLAY_WINDOW_MODEL_TYPES:
        return DEFAULT_REPLAY_WINDOW
    return 0


def is_missing_mm_embedding(item: MultimodalDataItem) -> bool:
    return item.feature is None and item.precomputed_embeddings is None


def is_metadata_only_mm_item(item: MultimodalDataItem) -> bool:
    return bool(item.model_specific_data.get("metadata_only"))


def required_mm_item_indices(
    mm_items: Sequence[Optional[MultimodalDataItem]],
    *,
    prefix_len: int,
    replay_window: int = 0,
    seq_len: Optional[int] = None,
) -> List[int]:
    """Return item indices overlapping ``[max(0, prefix_len - replay_window), seq_len)``."""
    if prefix_len < 0:
        raise ValueError(f"prefix_len must be non-negative, got {prefix_len}")
    if replay_window < 0:
        raise ValueError(f"replay_window must be non-negative, got {replay_window}")
    window_start = max(0, prefix_len - replay_window)
    if seq_len is not None and seq_len <= window_start:
        return []
    required: List[int] = []
    for idx, item in enumerate(mm_items):
        if item is None:
            continue
        if item.offsets is None:
            required.append(idx)
            continue
        if any(
            end >= window_start and (seq_len is None or start < seq_len)
            for start, end in item.offsets
        ):
            required.append(idx)
    return required


def find_missing_mm_item_indices(
    mm_items: Sequence[Optional[MultimodalDataItem]],
    *,
    prefix_len: int,
    replay_window: int = 0,
    seq_len: Optional[int] = None,
    handoff_items: Optional[Sequence[EncoderHandoffItem]] = None,
) -> List[int]:
    """Return required metadata-only item indices lacking both embeddings and handoff."""
    provided = (
        {entry.item_index for entry in handoff_items}
        if handoff_items is not None
        else set()
    )
    missing: List[int] = []
    for idx in required_mm_item_indices(
        mm_items,
        prefix_len=prefix_len,
        replay_window=replay_window,
        seq_len=seq_len,
    ):
        item = mm_items[idx]
        if item is not None and is_missing_mm_embedding(item) and idx not in provided:
            missing.append(idx)
    return missing


def select_handoff_items_to_fetch(
    mm_items: Sequence[Optional[MultimodalDataItem]],
    handoff_items: Sequence[EncoderHandoffItem],
    *,
    prefix_len: int,
    replay_window: int = 0,
    seq_len: Optional[int] = None,
) -> List[EncoderHandoffItem]:
    """Return only handoff items still needed for ``[max(0, prefix_len - replay_window), seq_len)``."""
    if not handoff_items:
        return []
    required = set(
        required_mm_item_indices(
            mm_items,
            prefix_len=prefix_len,
            replay_window=replay_window,
            seq_len=seq_len,
        )
    )
    return [
        entry
        for entry in handoff_items
        if entry.item_index in required
        and entry.item_index < len(mm_items)
        and mm_items[entry.item_index] is not None
        and is_missing_mm_embedding(mm_items[entry.item_index])
    ]


def format_mm_missing_cache_miss_message(
    missing_item_indices: Sequence[int],
    *,
    prefix_len: int,
    replay_window: int,
    seq_len: int,
) -> str:
    """Encode structured 409 error payload for stale-cache MM embedding misses."""
    return json.dumps(
        {
            "error_code": MM_EMBEDDING_MISSING_CACHE_MISS,
            "missing_item_indices": list(missing_item_indices),
            "prefix_len": prefix_len,
            "replay_window": replay_window,
            "seq_len": seq_len,
        }
    )


def parse_mm_missing_cache_miss_details(message: str) -> Optional[Dict[str, Any]]:
    if not isinstance(message, str) or not message.startswith("{"):
        return None
    try:
        parsed = json.loads(message)
    except ValueError:
        return None
    if (
        isinstance(parsed, dict)
        and parsed.get("error_code") == MM_EMBEDDING_MISSING_CACHE_MISS
        and isinstance(parsed.get("missing_item_indices"), list)
    ):
        return parsed
    return None
