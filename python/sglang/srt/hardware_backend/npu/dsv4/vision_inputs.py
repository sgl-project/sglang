# SPDX-License-Identifier: Apache-2.0
"""Assemble DeepSeek V4.1 image rows on Ascend before context parallelism."""

from functools import partial
from itertools import accumulate
from typing import Callable, List, Optional, Tuple

import torch

from sglang.srt.hardware_backend.npu.dsv4.vision import (
    encode_images_parallel,
    prepare_image_groups,
)
from sglang.srt.hardware_backend.npu.dsv4.vision_preprocess import (
    materialize_image_npu,
    normalize_patches,
)
from sglang.srt.managers import mm_schedule
from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE, MultimodalInputs
from sglang.srt.multimodal.deepseek_v41_image_processing import GPU_PLAN_KEY
from sglang.srt.runtime_context import get_mm, get_parallel
from sglang.srt.utils.common import ceil_div


def pack_image_span(
    features: torch.Tensor,
    height: int,
    width: int,
    start: torch.Tensor,
    newline: torch.Tensor,
    end: torch.Tensor,
) -> torch.Tensor:
    """Build the complete cached span without device masks or dynamic indexing."""
    grid = features.reshape(height, width, start.numel())
    rows = torch.cat((grid, newline.expand(height, 1, -1)), dim=1)
    return torch.cat((start[None], rows.flatten(0, 1), end[None]))


def encode_image_spans(model, items, vision_forward=None):
    """Return one independently allocated embedding per image in miss order."""
    device, dtype = model.image_start.device, model.image_start.dtype
    if vision_forward is None:
        vision_forward = model.vision

    def prepare(item):
        item.reconstruct(device.index)
        pixels = torch.as_tensor(item.feature, device=device)
        metadata = item.model_specific_data
        # Both raw RGB and packed patches are uint8. Only RGB has a resize plan.
        if (plan := metadata.get(GPU_PLAN_KEY)) is not None:
            pixels = materialize_image_npu(pixels, plan)
        elif pixels.dtype == torch.uint8:
            pixels = normalize_patches(pixels)
        return pixels.to(dtype)

    ratio = model.config.vision_downsample_ratio

    def project(x, h, w):
        features = model.aligner(x, h, w)
        return pack_image_span(
            features.to(dtype),
            ceil_div(h, ratio),
            ceil_div(w, ratio),
            model.image_start,
            model.image_newline,
            model.image_end,
        )

    spans = []
    for grids, patches in prepare_image_groups(model, items, prepare):
        if len(grids) == 1:
            h, w = grids[0]
            spans.append(project(vision_forward(patches[0], h, w), h, w))
            continue
        outputs = model.vision.forward_packed(patches, grids)
        # Align and assemble separately: odd grid borders must not share
        # pixels and each entry in the embedding cache must own its storage.
        spans.extend(project(x, h, w) for x, (h, w) in zip(outputs, grids, strict=True))
        del outputs
    return spans


def get_fixed_image_spans(
    embedder: mm_schedule.DataEmbeddingFunc,
    mm_inputs: List[Optional[MultimodalInputs]],
    prefix_lens: List[int],
    extend_lens: List[int],
    device: torch.device,
    *,
    hidden_size: int,
    owner_rids: Optional[List[str]] = None,
    encode_misses: Optional[Callable] = None,
) -> Optional[List[Tuple[int, torch.Tensor]]]:
    """Return packed destination offsets and cached image slices before CP.

    None delegates variable layouts and precomputed features to the general
    embedder. An empty list means the active chunks contain only text.
    Each image has one inclusive prompt range. Encoders must return rows in
    miss order with stable storage, since the cache may retain them directly.
    The parallel callback receives every overlapping span size, even on hits.
    """
    # Length arrays may include trailing padding for data parallelism.
    num_requests = len(mm_inputs)
    if len(prefix_lens) < num_requests or len(extend_lens) < num_requests:
        return None
    if owner_rids is not None and len(owner_rids) < num_requests:
        return None
    requests = []
    for i, mm in enumerate(mm_inputs):
        if mm is None or not mm.mm_items:
            continue
        offsets = []
        next_start = 0
        for item in mm.mm_items:
            if not item.is_image() or item.precomputed_embeddings is not None:
                return None
            if not item.offsets or len(item.offsets) != 1:
                return None
            start, end = item.offsets[0]
            if not next_start <= start <= end:
                return None
            offsets.append(item.offsets[0])
            next_start = end + 1
        requests.append(
            mm_schedule.PerImageRequestInfo(
                req_idx=i,
                owner=None if owner_rids is None else owner_rids[i],
                items=mm.mm_items,
                items_offset=offsets,
                extend_prefix_len=prefix_lens[i],
                extend_seq_len=extend_lens[i],
            )
        )

    def encode(items, **kwargs):
        mm_schedule._move_items_to_device(items, device, embedder)
        return embedder(items, **kwargs)

    def encode_batch(misses, token_counts):
        if encode_misses is None:
            outputs = encode(misses) if misses else []
        else:
            # Overlap is shared across ranks. Local cache contents are not.
            sizes = [count for req in requests for _, count, _, _ in req.overlapping]
            outputs = encode_misses(encode, misses, sizes) if sizes else []

        # Reject malformed results before admitting any entry. In particular,
        # copy_ would silently broadcast a width of one to the entire row.
        for count, rows in zip(token_counts, outputs, strict=True):
            expected = (count, hidden_size)
            if rows.shape != expected:
                raise ValueError(
                    f"Expected image embedding of shape {expected}, got {tuple(rows.shape)}"
                )
        return outputs

    cached = mm_schedule._batch_encode_per_image_misses(
        embedder, requests, device, encode_misses=encode_batch
    )
    spans = []
    # Text-only requests also contribute rows to the packed input.
    bases = list(accumulate(extend_lens, initial=0))
    for req in requests:
        # The scheduler slices cached or retained rows. Only the destination
        # offset differs from the general path, which concatenates the chunks.
        chunks = mm_schedule._assemble_per_image_chunk(req, cached)
        for (item, _, _, _), chunk in zip(req.overlapping, chunks, strict=True):
            offset = max(item.offsets[0][0] - req.extend_prefix_len, 0)
            spans.append((bases[req.req_idx] + offset, chunk))
    return spans


def prepare_image_embeddings(model, input_ids, batch):
    # Prefix matching still needs the original image IDs after this forward.
    model_ids = input_ids.masked_fill(
        input_ids >= MM_PAD_SHIFT_VALUE, model.config.image_token_id
    )
    parallel_encoder = None
    if get_mm().mm_enable_dp_encoder and get_parallel().attn_tp_size > 1:
        parallel_encoder = partial(
            encode_images_parallel, get_parallel().attn_tp_group, model
        )
    spans = get_fixed_image_spans(
        model.get_image_feature,
        batch.mm_inputs,
        batch.extend_prefix_lens_cpu,
        batch.extend_seq_lens_cpu,
        model_ids.device,
        hidden_size=model.config.hidden_size,
        owner_rids=batch.rids,
        encode_misses=parallel_encoder,
    )
    if spans is None:
        return model_ids, model._prepare_mm_embeddings(input_ids, batch)

    # Chunks without overlapping images stay on the token-only path.
    embeds = None
    if spans:
        embeds = model.get_input_embeddings()(model_ids)
        for start, rows in spans:
            embeds.narrow(0, start, rows.shape[0]).copy_(rows)
    batch.mm_input_embeds = embeds
    return model_ids, embeds
