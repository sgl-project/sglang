"""Transfer Qwen-VL image metadata alongside disaggregated KV.

Decode takes an expanded token prompt and restores positions and media
identity from Prefill. Decode prefix caching is disabled because allocation
precedes receipt of the identity.
"""

from __future__ import annotations

import hashlib
import struct
from array import array
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.managers.req_types import MultimodalInputs


def media_mode() -> str:
    mode = envs.SGLANG_PD_MEDIA_METADATA_MODE.get()
    if mode not in ("original", "transfer"):
        raise ValueError(f"Unknown P/D media metadata mode: {mode}")
    return mode


def validate_server_args(config, disagg, parallel, *, speculative: bool) -> int | None:
    """Return the image merge size when transferring metadata is enabled."""
    if media_mode() == "original":
        return None
    if disagg.disaggregation_mode not in ("prefill", "decode"):
        raise ValueError("P/D media metadata requires a prefill or decode worker")
    if disagg.disaggregation_decode_enable_radix_cache:
        raise ValueError("P/D media metadata does not support Decode radix caching")
    if speculative or disagg.decoupled_spec_role != "null":
        raise ValueError(
            "P/D media metadata currently requires non-speculative decoding"
        )
    if disagg.disaggregation_transfer_backend != "mooncake":
        raise ValueError("P/D media metadata currently requires Mooncake")
    if disagg.enable_pd_role_switch:
        raise ValueError(
            "P/D media metadata does not support runtime P/D role switching"
        )
    if parallel.pp_size != 1 or parallel.dcp_size != 1:
        raise ValueError("P/D media metadata requires PP=DCP=1")
    if parallel.attn_dp_size != 1:
        raise ValueError("P/D media metadata does not support DP attention")
    merge_size = getattr(
        getattr(config, "vision_config", None), "spatial_merge_size", None
    )
    if (
        config.model_type not in ("qwen2_vl", "qwen2_5_vl", "qwen3_vl")
        or not isinstance(merge_size, int)
        or merge_size <= 0
        or not isinstance(getattr(config, "image_token_id", None), int)
    ):
        raise ValueError("P/D media metadata requires an image-capable Qwen-VL model")
    return merge_size


def grid_row(value, *, merge_size: int) -> tuple[int, int, int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(
            "image_grid_thw must contain exactly one [t, h, w] row per image"
        )
    if any(type(x) is not int or x <= 0 for x in value):
        raise ValueError("image grid dimensions must be positive integers")
    t, h, w = value
    if t != 1 or merge_size <= 0 or h % merge_size or w % merge_size:
        raise ValueError(
            "image grid must have t=1 and h/w divisible by spatial_merge_size"
        )
    return t, h, w


def image_mrope(length: int, grids, spans, merge_size: int):
    """Qwen image-only position rule, independent of pixel preprocessing."""

    positions = torch.empty((3, length), dtype=torch.int64)
    cursor = base = 0
    if len(grids) != len(spans):
        raise ValueError("Grid and span counts differ")
    for grid, (start, end) in zip(grids, spans):
        t, h, w = grid_row(grid, merge_size=merge_size)
        h, w = h // merge_size, w // merge_size
        if not cursor <= start <= end < length or end - start + 1 != t * h * w:
            raise ValueError("Image span is inconsistent with its grid or prompt")
        text_len = start - cursor
        positions[:, cursor:start] = torch.arange(base, base + text_len)
        base += text_len
        positions[0, start : end + 1] = base
        positions[1, start : end + 1] = torch.arange(h).repeat_interleave(w) + base
        positions[2, start : end + 1] = torch.arange(w).repeat(h) + base
        base += max(t, h, w)
        cursor = end + 1
    positions[:, cursor:] = torch.arange(base, base + length - cursor)
    return positions, torch.tensor([[base - cursor]], dtype=torch.int64)


class ImageMetadata(msgspec.Struct, forbid_unknown_fields=True):
    grid: tuple[int, int, int]
    span: tuple[int, int]
    identity: bytes


class MediaMetadata(msgspec.Struct, forbid_unknown_fields=True):
    version: int
    length: int
    image_token_id: int
    merge_size: int
    prompt_digest: bytes
    images: list[ImageMetadata]


def canonical_digest(ids, spans, image_token_id):
    canonical = list(ids)
    for start, end in spans:
        if not 0 <= start <= end < len(canonical):
            raise ValueError("Image span lies outside the prompt")
        canonical[start : end + 1] = [image_token_id] * (end - start + 1)
    return hashlib.sha256(struct.pack(f"<{len(canonical)}q", *canonical)).digest()


def image_token_count(images, *, length: int, merge_size: int) -> int:
    """Validate sorted, non-overlapping spans and their exact image token counts."""
    count = cursor = 0
    for image in images:
        start, end = image.span
        t, h, w = grid_row(image.grid, merge_size=merge_size)
        tokens = t * (h // merge_size) * (w // merge_size)
        if not cursor <= start <= end < length or end - start + 1 != tokens:
            raise ValueError("Image span is inconsistent with its grid or prompt")
        count += tokens
        cursor = end + 1
    return count


def export_metadata(req, *, merge_size: int, capacity: int) -> bytes:
    mm = req.multimodal_inputs
    if mm is None or not mm.mm_items:
        return b""
    if req.session_id is not None:
        raise ValueError("P/D media metadata does not support image token sessions")
    if not isinstance(mm.im_token_id, int):
        raise ValueError("Prefill is missing the image placeholder token ID")
    images = []
    for item in mm.mm_items:
        if not item.is_image() or not item.offsets or len(item.offsets) != 1:
            raise ValueError(
                "P/D metadata transfer currently supports images with one span each"
            )
        grid = grid_row(
            item.model_specific_data.get("image_grid_thw"), merge_size=merge_size
        )
        if item.identity is None or len(item.identity) != 32:
            raise ValueError("Prefill must compute each image's full content identity")
        images.append(ImageMetadata(grid, tuple(item.offsets[0]), item.identity))
    ids = req.origin_input_ids
    image_token_count(images, length=len(ids), merge_size=merge_size)
    spans = [image.span for image in images]
    meta = MediaMetadata(
        1,
        len(ids),
        mm.im_token_id,
        merge_size,
        canonical_digest(ids, spans, mm.im_token_id),
        images,
    )
    payload = msgspec.msgpack.encode(meta)
    if len(payload) > capacity:
        raise ValueError(
            f"P/D media metadata needs {len(payload)} bytes; capacity is {capacity}"
        )
    return payload


@dataclass(frozen=True)
class PreparedMedia:
    """Rank-local result. Only the digest needs to cross the Decode group."""

    digest: bytes
    padded_ids: array
    inputs: MultimodalInputs

    def commit(self, req) -> None:
        if req.multimodal_inputs is not None:
            raise ValueError("Decode media metadata already committed")
        req.origin_input_ids = self.padded_ids
        req.extend_image_inputs(self.inputs)
        req.full_untruncated_fill_ids = self.padded_ids + array("q", req.output_ids)


def _agree_on_media(req, prepared: PreparedMedia | None, valid: bool, group) -> None:
    """Vote even on empty or invalid slots. Never gather the media or prompt."""
    if group is None or dist.get_world_size(group) == 1:
        return
    digest = prepared.digest if prepared is not None else b""
    identity = msgspec.msgpack.encode((req.rid, req.bootstrap_room, digest))
    # One status byte and one request-bound SHA-256 per rank. A text-only
    # success must be distinguishable from a local validation failure.
    with torch.inference_mode(False):
        vote = torch.tensor(
            [int(valid), *hashlib.sha256(identity).digest()],
            dtype=torch.uint8,
            device="cpu",
        )
        votes = [torch.empty_like(vote) for _ in range(dist.get_world_size(group))]
        dist.all_gather(votes, vote, group=group)
    # If all ranks reject the same request, propagate the original local
    # validation error (e.g. a prompt mismatch) rather than a disagreement.
    if any(not torch.equal(vote, other) for other in votes):
        raise ValueError("Decode ranks disagree on media metadata or transfer identity")


def import_metadata(
    read_payload: Callable[[], bytes],
    req,
    *,
    merge_size: int,
    image_token_id: int,
    expected_image_tokens: int,
    group,
) -> None:
    # The transfer queue calls us in its globally polled success order. Include
    # slot reads in local validation: a corrupt length must not skip the vote.
    prepared = None
    error = None
    try:
        prepared = prepare_metadata(
            read_payload(),
            req,
            merge_size=merge_size,
            image_token_id=image_token_id,
            expected_image_tokens=expected_image_tokens,
        )
    except (ValueError, OverflowError, RuntimeError) as exc:
        error = exc
    _agree_on_media(req, prepared, error is None, group)
    if error is not None:
        raise ValueError(str(error)) from error
    if prepared is not None:
        prepared.commit(req)


def prepare_metadata(
    payload: bytes,
    req,
    *,
    merge_size: int,
    image_token_id: int,
    expected_image_tokens: int,
) -> PreparedMedia | None:
    """Validate and stage the local result, leaving the request untouched."""
    from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
    from sglang.srt.multimodal.modality import Modality

    if req.multimodal_inputs is not None:
        raise ValueError(
            "Decode must send token IDs without media in P/D transfer mode"
        )
    ids = req.origin_input_ids
    if not payload:
        if expected_image_tokens or image_token_id in ids:
            raise ValueError("Prefill did not send metadata for decode's image prompt")
        return
    if req.session_id is not None:
        raise ValueError("P/D media metadata does not support image token sessions")
    try:
        meta = msgspec.msgpack.decode(payload, type=MediaMetadata)
    except msgspec.DecodeError as exc:
        raise ValueError("Malformed P/D image metadata") from exc
    if (meta.version, meta.length, meta.image_token_id, meta.merge_size) != (
        1,
        len(ids),
        image_token_id,
        merge_size,
    ):
        raise ValueError(
            "P/D media metadata version, prompt length or model geometry differs"
        )
    covered_tokens = image_token_count(
        meta.images, length=len(ids), merge_size=merge_size
    )
    if not covered_tokens or covered_tokens != expected_image_tokens:
        raise ValueError("Image spans do not match Prefill's image token count")
    if ids.count(image_token_id) != covered_tokens:
        raise ValueError("Decode must supply all expanded image placeholders")
    if canonical_digest(ids, [], image_token_id) != meta.prompt_digest:
        raise ValueError("Decode's expanded prompt does not match prefill")
    padded_ids = array("q", ids)
    items = []
    for image in meta.images:
        if len(image.identity) != 32:
            raise ValueError("Invalid prefill media identity")
        start, end = image.span
        if any(token != image_token_id for token in ids[start : end + 1]):
            raise ValueError("Decode must supply expanded image placeholders")
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[image.span],
            model_specific_data={"image_grid_thw": [list(image.grid)]},
        )
        item.set_identity(image.identity)
        padded_ids[start : end + 1] = array("q", item.padding_sequence(end - start + 1))
        items.append(item)
    spans = [image.span for image in meta.images]
    grids = [image.grid for image in meta.images]
    positions, delta = image_mrope(len(ids), grids, spans, merge_size)
    mm = MultimodalInputs(
        mm_items=items,
        im_token_id=image_token_id,
        mrope_positions=positions,
        mrope_position_delta=delta,
    )
    # The prompt digest alone cannot distinguish two images of the same shape.
    return PreparedMedia(hashlib.sha256(payload).digest(), padded_ids, mm)
