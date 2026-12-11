"""Canonical image spans for pretokenized Qwen image-only prompts."""

from collections.abc import Callable, Sequence
from typing import Any


def collapse_image_spans(
    *,
    token_ids: Sequence[int],
    image_token_id: int,
    vision_start_token_id: int,
    vision_end_token_id: int,
    image_count: int,
) -> list[int]:
    collapsed = []
    index = 0
    spans = 0
    while index < len(token_ids):
        token = token_ids[index]
        if token == image_token_id:
            raise ValueError(
                "A Qwen image placeholder is outside its vision delimiters"
            )
        collapsed.append(token)
        index += 1
        if token != vision_start_token_id or index == len(token_ids):
            continue
        if token_ids[index] != image_token_id:
            continue
        collapsed.append(image_token_id)
        while index < len(token_ids) and token_ids[index] == image_token_id:
            index += 1
        if index == len(token_ids) or token_ids[index] != vision_end_token_id:
            raise ValueError("A pretokenized Qwen image span is not closed")
        spans += 1
    if spans != image_count:
        raise ValueError(
            f"Prompt contains {spans} image spans but {image_count} images were provided"
        )
    return collapsed


def rebuild_image_token_layout(
    *,
    build_input_ids: Callable,
    original_ids: list[int],
    image_grid_thw: Any,
    image_token_id: int,
    vision_start_token_id: int,
    vision_end_token_id: int,
) -> tuple[list[int], list[tuple[int, int]]]:
    image_count = len(image_grid_thw)
    expanded, offsets, modalities = build_input_ids(
        prompt=original_ids, img_grid_thw=image_grid_thw
    )
    if len(offsets) != image_count or len(modalities) != image_count:
        raise ValueError("Native Qwen image grids and expanded spans disagree")
    previous_end = -1
    for start, end in offsets:
        # SGLang media offsets are inclusive, unlike Python slices.
        if not 0 < start <= end < len(expanded) - 1 or start <= previous_end:
            raise ValueError("Native Qwen image offsets are invalid")
        if (
            expanded[start - 1] != vision_start_token_id
            or expanded[end + 1] != vision_end_token_id
            or any(token != image_token_id for token in expanded[start : end + 1])
        ):
            raise ValueError("Native Qwen image offsets do not cover an image span")
        previous_end = end
    collapsed = collapse_image_spans(
        token_ids=expanded,
        image_token_id=image_token_id,
        vision_start_token_id=vision_start_token_id,
        vision_end_token_id=vision_end_token_id,
        image_count=image_count,
    )
    if collapsed != original_ids:
        raise ValueError("Native Qwen image expansion changed non-image token IDs")
    return expanded, offsets


def partition_image_offsets(
    *, offsets: Sequence[tuple[int, int]], item_image_counts: Sequence[int]
) -> list[list[tuple[int, int]]]:
    if any(count <= 0 for count in item_image_counts) or sum(item_image_counts) != len(
        offsets
    ):
        raise ValueError("Native Qwen image items do not cover all image spans")
    partitioned = []
    cursor = 0
    for count in item_image_counts:
        partitioned.append(list(offsets[cursor : cursor + count]))
        cursor += count
    return partitioned
