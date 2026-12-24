"""Rank-local Qwen-VL image preprocessing for a colocated TP vision tower."""

from __future__ import annotations

import hashlib
import logging
import math
from io import BytesIO
from typing import NamedTuple

import torch
import torch.distributed as dist
from PIL import Image
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

from sglang.srt.multimodal.media_io import CLIENT_MEDIA_EXCEPTIONS, load_image

logger = logging.getLogger(__name__)

DEFERRED_IMAGE_PATCH_WIDTH_KEY = "_qwen_vl_deferred_tp_image"
DEFERRED_IMAGE_SIZE_KEY = "_qwen_vl_deferred_image_size"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# Limit the packed batch by the size of its FP32 processor output.
MAX_FP32_PIXEL_BATCH_BYTES = 512 << 20
_LOCAL_PREPROCESS_RGB_BUDGET_BYTES = 128 << 20
_SUPPORTED_IMAGE_KWARGS = frozenset(
    {
        "do_convert_rgb",
        "do_resize",
        "size",
        "min_pixels",
        "max_pixels",
        "patch_size",
        "merge_size",
        "temporal_patch_size",
        "device",
        "return_tensors",
    }
)


class CompressedImage(NamedTuple):
    data: bytes
    size: tuple[int, int]
    mode: str


def inspect_compressed_image(data: object) -> CompressedImage | None:
    if not isinstance(data, bytes) or not data.startswith((b"\xff\xd8", PNG_SIGNATURE)):
        return None
    try:
        with Image.open(BytesIO(data)) as image:
            if (
                image.format not in ("JPEG", "PNG")
                or getattr(image, "n_frames", 1) != 1
            ):
                return None
            size = image.size
            mode = image.mode
            baseline_jpeg = (
                image.format == "JPEG"
                and mode == "RGB"
                and not image.info.get("progressive")
                and data.endswith(b"\xff\xd9")
            )
            # Reject truncated/corrupt payloads before they reach a TP collective.
            # Draft-decode baseline JPEGs at 1/8 scale (~1/64 pixels) so tokenizer
            # ingress validates the bitstream without full-resolution RGB decoding.
            if baseline_jpeg:
                image.draft("L", tuple(max(1, dim // 8) for dim in size))
            image.load()
            return CompressedImage(data, size, mode)
    except (OSError, *CLIENT_MEDIA_EXCEPTIONS) as exc:
        raise ValueError(f"Could not load image: {exc}") from exc


def _is_positive_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _extract_size_bounds(size) -> tuple[int | None, int | None] | None:
    if size is None:
        return None, None
    if isinstance(size, dict):
        return size.get("shortest_edge"), size.get("longest_edge")
    return (
        getattr(size, "shortest_edge", None),
        getattr(size, "longest_edge", None),
    )


def _resolve_pixel_bounds(processor, kwargs) -> tuple[int, int] | None:
    has_size = "size" in kwargs and kwargs["size"] is not None
    has_min = "min_pixels" in kwargs and kwargs["min_pixels"] is not None
    has_max = "max_pixels" in kwargs and kwargs["max_pixels"] is not None
    if has_size and (has_min or has_max):
        return None

    if has_size:
        extracted = _extract_size_bounds(kwargs["size"])
        if extracted is None:
            return None
        min_pixels, max_pixels = extracted
    else:
        extracted = _extract_size_bounds(getattr(processor, "size", None))
        min_pixels, max_pixels = extracted if extracted is not None else (None, None)
        if min_pixels is None:
            min_pixels = getattr(processor, "min_pixels", None)
        if max_pixels is None:
            max_pixels = getattr(processor, "max_pixels", None)
        if has_min:
            min_pixels = kwargs["min_pixels"]
        if has_max:
            max_pixels = kwargs["max_pixels"]

    if (
        not _is_positive_int(min_pixels)
        or not _is_positive_int(max_pixels)
        or min_pixels > max_pixels
    ):
        return None
    return min_pixels, max_pixels


def prepare_deferred_image(image: CompressedImage, processor, kwargs):
    """Build the prompt grid without materializing a transport pixel tensor."""
    if not set(kwargs).issubset(_SUPPORTED_IMAGE_KWARGS):
        return None
    width, height = image.size
    do_convert_rgb = kwargs.get(
        "do_convert_rgb", getattr(processor, "do_convert_rgb", True)
    )
    if image.mode != "RGB" and not do_convert_rgb:
        return None
    patch = kwargs.get("patch_size", getattr(processor, "patch_size", None))
    merge = kwargs.get("merge_size", getattr(processor, "merge_size", None))
    temporal = kwargs.get(
        "temporal_patch_size", getattr(processor, "temporal_patch_size", None)
    )
    if not (
        _is_positive_int(patch)
        and _is_positive_int(merge)
        and _is_positive_int(temporal)
    ):
        return None
    factor = patch * merge
    decoded_bytes = height * width * 3
    do_resize = kwargs.get("do_resize", getattr(processor, "do_resize", True))
    if do_resize:
        bounds = _resolve_pixel_bounds(processor, kwargs)
        if bounds is None:
            return None
        min_pixels, max_pixels = bounds
        try:
            height, width = smart_resize(
                height,
                width,
                factor=factor,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )
        except ValueError:
            return None
    if height % factor or width % factor:
        return None
    grid = (1, height // patch, width // patch)
    patch_width = 3 * temporal * patch**2
    expected_fp32_bytes = math.prod(grid) * patch_width * torch.float32.itemsize
    if (
        expected_fp32_bytes > MAX_FP32_PIXEL_BATCH_BYTES
        or max(decoded_bytes, len(image.data)) > MAX_FP32_PIXEL_BATCH_BYTES
    ):
        return None
    return torch.tensor([grid], dtype=torch.long), patch_width


def _decode_owner_image(data: bytes, device: torch.device):
    if device.type == "cuda":
        with torch.cuda.device(device):
            image, _ = load_image(data, gpu_image_decode=True)
    else:
        image, _ = load_image(data, gpu_image_decode=False)
    return image


def _image_hw_from_decoded(image) -> tuple[int, int]:
    if isinstance(image, torch.Tensor):
        return (int(image.shape[-1]), int(image.shape[-2]))
    return tuple(image.size)


def _image_layout(item):
    """Describe fields that determine which encoder and collectives run."""
    grid = getattr(item, "image_grid_thw", None)
    if DEFERRED_IMAGE_PATCH_WIDTH_KEY not in item.model_specific_data:
        return None, None if grid is None else tuple(map(tuple, grid.tolist())), None
    width = item.model_specific_data[DEFERRED_IMAGE_PATCH_WIDTH_KEY]
    feature = item.feature
    size = item.model_specific_data.get(DEFERRED_IMAGE_SIZE_KEY)
    if (
        not isinstance(width, int)
        or width <= 0
        or grid is None
        or grid.shape != (1, 3)
        or grid.dtype != torch.long
        or len(item.offsets) != 1
        or not isinstance(feature, bytes)
        or not feature
        or not isinstance(size, (tuple, list))
        or len(size) != 2
        or any(not isinstance(dim, int) or dim <= 0 for dim in size)
    ):
        raise ValueError("Invalid deferred Qwen-VL image metadata")
    grid_values = tuple(grid.tolist()[0])
    if min(grid_values) <= 0:
        raise ValueError("Invalid deferred Qwen-VL image grid")
    return width, (grid_values,), (tuple(size), len(feature))


def _gather_image_plans(local_plan, group, stage, error):
    rank_plans = [None] * group.world_size
    dist.all_gather_object(rank_plans, local_plan, group=group.cpu_group)
    if any(plan is None for plan in rank_plans):
        raise RuntimeError(f"A TP rank could not plan Qwen-VL {stage}") from error
    return rank_plans


def _assign_images_to_ranks(items, layouts, world_size):
    """Assign the largest images first, balancing source pixels by rank."""
    by_owner = [[] for _ in range(world_size)]
    loads = [0] * world_size
    first_owner = int.from_bytes(items[0].cache_key[:8], "little") % world_size
    ranks = tuple((first_owner + offset) % world_size for offset in range(world_size))
    areas = [math.prod(size) for _, _, (size, _) in layouts]
    for index in sorted(range(len(items)), key=areas.__getitem__, reverse=True):
        owner = min(ranks, key=loads.__getitem__)
        by_owner[owner].append(index)
        loads[owner] += areas[index]
    return by_owner


class _ImageBatchPlan(NamedTuple):
    start: int
    stop: int
    patch_width: int
    patch_rows: tuple[int, ...]
    images_by_rank: tuple[tuple[int, ...], ...]


def _plan_image_batches(items, layouts, world_size):
    start = batch_bytes = 0
    batch_width = None
    patch_rows = []
    plans = []
    for index, (width, (grid,), _) in enumerate(layouts):
        rows = math.prod(grid)
        image_bytes = rows * width * torch.float32.itemsize
        if image_bytes > MAX_FP32_PIXEL_BATCH_BYTES:
            raise ValueError("Deferred Qwen-VL image exceeds the packed batch budget")
        if index > start and (
            batch_bytes + image_bytes > MAX_FP32_PIXEL_BATCH_BYTES
            or width != batch_width
        ):
            plans.append((start, index, batch_width, tuple(patch_rows)))
            start, batch_bytes, patch_rows = index, 0, []
        batch_width = width
        patch_rows.append(rows)
        batch_bytes += image_bytes
    if patch_rows:
        plans.append((start, len(items), batch_width, tuple(patch_rows)))
    return [
        _ImageBatchPlan(
            start,
            stop,
            width,
            rows,
            tuple(
                map(
                    tuple,
                    _assign_images_to_ranks(
                        items[start:stop], layouts[start:stop], world_size
                    ),
                )
            ),
        )
        for start, stop, width, rows in plans
    ]


def _preprocess_single_to_target(
    processor, image, item, target, processor_device, image_kwargs
) -> None:
    try:
        output = processor(
            images=[image],
            return_tensors="pt",
            device=processor_device,
            **image_kwargs,
        )
    except torch.cuda.OutOfMemoryError:
        logger.warning("Qwen-VL rank-local image preprocessing OOM; retrying on CPU")
        output = processor(
            images=[image.cpu() if isinstance(image, torch.Tensor) else image],
            return_tensors="pt",
            device="cpu",
            **image_kwargs,
        )
    pixels = output["pixel_values"]
    if (
        pixels.shape != target.shape
        or not pixels.is_floating_point()
        or not torch.equal(output["image_grid_thw"].cpu(), item.image_grid_thw)
    ):
        raise ValueError("Qwen-VL TP image pixels disagree with the prompt grid")
    target.copy_(pixels)


def _preprocess_same_shape_group(
    processor,
    group_items,
    group_images,
    group_targets,
    processor_device,
    image_kwargs,
) -> None:
    """Batch same-shape CHW uint8 tensors so ExactGpuQwen2VLImageProcessor fuses them."""
    try:
        output = processor(
            images=group_images,
            return_tensors="pt",
            device=processor_device,
            **image_kwargs,
        )
    except torch.cuda.OutOfMemoryError:
        logger.warning(
            "Qwen-VL rank-local batched image preprocessing OOM; retrying on CPU"
        )
        output = processor(
            images=[
                im.cpu() if isinstance(im, torch.Tensor) else im for im in group_images
            ],
            return_tensors="pt",
            device="cpu",
            **image_kwargs,
        )
    pixels = output["pixel_values"]
    expected_grids = torch.cat([item.image_grid_thw for item in group_items], dim=0)
    row_counts = [target.shape[0] for target in group_targets]
    if (
        not pixels.is_floating_point()
        or pixels.ndim != 2
        or pixels.shape[0] != sum(row_counts)
        or pixels.shape[1] != group_targets[0].shape[1]
        or not torch.equal(output["image_grid_thw"].cpu(), expected_grids)
    ):
        raise ValueError("Qwen-VL TP image pixels disagree with the prompt grid")
    for target, chunk in zip(group_targets, pixels.split(row_counts, dim=0)):
        target.copy_(chunk)


def _flush_owner_chunk(
    processor,
    chunk_items,
    chunk_images,
    chunk_targets,
    image_kwargs,
    device,
) -> None:
    if not chunk_items:
        return
    processor_device = str(device)
    groups: dict[tuple, list[int]] = {}
    singles: list[int] = []
    for pos, image in enumerate(chunk_images):
        if (
            isinstance(image, torch.Tensor)
            and image.ndim == 3
            and image.shape[0] == 3
            and image.dtype == torch.uint8
        ):
            key = (image.device, int(image.shape[1]), int(image.shape[2]))
            groups.setdefault(key, []).append(pos)
        else:
            singles.append(pos)
    for positions in groups.values():
        if len(positions) == 1:
            singles.append(positions[0])
            continue
        _preprocess_same_shape_group(
            processor,
            [chunk_items[pos] for pos in positions],
            [chunk_images[pos] for pos in positions],
            [chunk_targets[pos] for pos in positions],
            processor_device,
            image_kwargs,
        )
    for pos in singles:
        _preprocess_single_to_target(
            processor,
            chunk_images[pos],
            chunk_items[pos],
            chunk_targets[pos],
            processor_device,
            image_kwargs,
        )


def _preprocess_local_items(
    items,
    local_indices,
    patch_rows,
    patch_width,
    load_processor,
    image_kwargs,
    device,
    dtype,
    target_span: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode and preprocess only the images assigned to the calling rank."""
    total_local_rows = sum(patch_rows[index] for index in local_indices)
    if target_span is None:
        target_span = torch.empty(
            (total_local_rows, patch_width), device=device, dtype=dtype
        )
    if not local_indices:
        return target_span
    processor = load_processor()
    targets = target_span.split([patch_rows[index] for index in local_indices])
    chunk_items, chunk_images, chunk_targets = [], [], []
    chunk_rgb_bytes = 0
    for index, target in zip(local_indices, targets):
        item = items[index]
        image = _decode_owner_image(item.feature, device)
        size = _image_hw_from_decoded(image)
        if size != tuple(item.model_specific_data[DEFERRED_IMAGE_SIZE_KEY]):
            raise ValueError("Decoded Qwen-VL image dimensions changed")
        rgb_bytes = 3 * size[0] * size[1]
        if (
            chunk_items
            and chunk_rgb_bytes + rgb_bytes > _LOCAL_PREPROCESS_RGB_BUDGET_BYTES
        ):
            _flush_owner_chunk(
                processor,
                chunk_items,
                chunk_images,
                chunk_targets,
                image_kwargs,
                device,
            )
            chunk_items.clear()
            chunk_images.clear()
            chunk_targets.clear()
            chunk_rgb_bytes = 0
        chunk_items.append(item)
        chunk_images.append(image)
        chunk_targets.append(target)
        chunk_rgb_bytes += rgb_bytes
    _flush_owner_chunk(
        processor,
        chunk_items,
        chunk_images,
        chunk_targets,
        image_kwargs,
        device,
    )
    chunk_items.clear()
    chunk_images.clear()
    chunk_targets.clear()
    return target_span


def _sync_packed_pixels(packed_pixels, rank_spans, rows_by_rank, group) -> None:
    world_size = group.world_size
    if world_size == 1:
        return
    total_rows = packed_pixels.shape[0]
    if (
        packed_pixels.is_cuda
        and hasattr(group, "all_gather_into_tensor")
        and rows_by_rank
    ):
        max_rows = max(rows_by_rank)
        if max_rows > 0 and all(r == max_rows for r in rows_by_rank):
            group.all_gather_into_tensor(packed_pixels, rank_spans[group.rank_in_group])
            return
        if max_rows > 0 and all(r > 0 for r in rows_by_rank):
            if getattr(group, "pynccl_comm", None) is not None and hasattr(
                group, "all_gatherv"
            ):
                group.all_gatherv(
                    rank_spans[group.rank_in_group],
                    sizes=rows_by_rank,
                    output=packed_pixels,
                )
                return
            if max_rows * world_size * 4 <= total_rows * 5:
                width = packed_pixels.shape[1]
                local_rows = rows_by_rank[group.rank_in_group]
                local_buf = torch.empty(
                    (max_rows, width),
                    device=packed_pixels.device,
                    dtype=packed_pixels.dtype,
                )
                local_buf[:local_rows].copy_(rank_spans[group.rank_in_group])
                gathered = torch.empty(
                    (world_size * max_rows, width),
                    device=packed_pixels.device,
                    dtype=packed_pixels.dtype,
                )
                group.all_gather_into_tensor(gathered, local_buf)
                chunks = gathered.split(max_rows, dim=0)
                for owner, (chunk, dst, r) in enumerate(
                    zip(chunks, rank_spans, rows_by_rank)
                ):
                    if owner != group.rank_in_group and r > 0:
                        dst.copy_(chunk[:r])
                return

    for owner, span in enumerate(rank_spans):
        if rows_by_rank[owner]:
            if hasattr(group, "broadcast"):
                group.broadcast(span, src=owner)
            else:
                dist.broadcast(span, src=group.ranks[owner], group=group.device_group)


def _preprocess_and_broadcast_pixels(
    items, plan, load_processor, image_kwargs, device, dtype, group
) -> tuple[torch.Tensor, list[int]]:
    """Return packed pixels and their image indices in owner order."""
    patch_rows = plan.patch_rows
    images_by_rank = plan.images_by_rank
    image_order = [index for indices in images_by_rank for index in indices]
    rows_by_rank = [
        sum(patch_rows[index] for index in indices) for indices in images_by_rank
    ]

    # Coordinate rank-local preprocessing errors before entering device collectives.
    error = None
    try:
        packed_pixels = torch.empty(
            (sum(patch_rows), plan.patch_width), device=device, dtype=dtype
        )
        rank_spans = packed_pixels.split(rows_by_rank)
        local_indices = images_by_rank[group.rank_in_group]
        if local_indices:
            _preprocess_local_items(
                items,
                local_indices,
                patch_rows,
                plan.patch_width,
                load_processor,
                image_kwargs,
                device,
                dtype,
                target_span=rank_spans[group.rank_in_group],
            )
    except Exception as exc:
        error = exc
    failure = torch.tensor(int(error is not None), dtype=torch.int32)
    dist.all_reduce(failure, op=dist.ReduceOp.MAX, group=group.cpu_group)
    if failure.item():
        raise RuntimeError("A TP rank could not prepare its Qwen-VL images") from error

    logger.debug(
        "Qwen-VL TP image preprocessing rank=%d local_images=%d batch_images=%d",
        group.rank_in_group,
        len(local_indices),
        len(items),
    )
    _sync_packed_pixels(packed_pixels, rank_spans, rows_by_rank, group)
    return packed_pixels, image_order


def _encode_image_batch(
    items, plan, encode, load_processor, image_kwargs, device, dtype, group
):
    packed_pixels, image_order = _preprocess_and_broadcast_pixels(
        items, plan, load_processor, image_kwargs, device, dtype, group
    )
    ordered_items = [items[index] for index in image_order]
    grids = torch.cat([item.image_grid_thw for item in ordered_items], dim=0)
    embeddings = encode(packed_pixels, grid_thw=grids)

    # The tower returns embeddings in owner order. Restore the caller's image order.
    token_counts = [
        item.offsets[0][1] - item.offsets[0][0] + 1 for item in ordered_items
    ]
    embeddings_in_request_order = [None] * len(items)
    for index, embedding in zip(image_order, embeddings.split(token_counts, dim=0)):
        embeddings_in_request_order[index] = embedding
    return embeddings_in_request_order


def _resolve_image_batches(items, image_kwargs, dtype, group):
    kwargs = {
        key: value
        for key, value in image_kwargs.items()
        if key not in ("device", "return_tensors")
    }
    error = None
    local_plan = None
    try:
        layouts = [_image_layout(item) for item in items]
        batches = _plan_image_batches(items, layouts, group.world_size)
        metadata = tuple(
            (item.cache_key, tuple(item.offsets[0]), layout)
            for item, layout in zip(items, layouts)
        )
        local_plan = hashlib.sha256(
            repr((str(dtype), metadata, batches)).encode()
        ).digest()
    except Exception as exc:
        error = exc
    rank_plans = _gather_image_plans(local_plan, group, "pixel broadcasts", error)
    if any(plan != local_plan for plan in rank_plans):
        raise RuntimeError("Qwen-VL TP ranks disagree on the pixel broadcast plan")
    return batches, kwargs


def encode_tp_images(items, encode, load_processor, image_kwargs, device, dtype, group):
    """Bound the live packed batch and preserve image identity across groups."""
    batches, kwargs = _resolve_image_batches(items, image_kwargs, dtype, group)
    result = []
    for batch in batches:
        result.extend(
            _encode_image_batch(
                items[batch.start : batch.stop],
                batch,
                encode,
                load_processor,
                kwargs,
                device,
                dtype,
                group,
            )
        )
    return result


def encode_dp_images(
    items, vision_model, load_processor, image_kwargs, device, dtype, group
) -> list[torch.Tensor]:
    """Preprocess rank-local DP shards directly without pixel AllGather."""
    from sglang.srt.multimodal.mm_utils import (
        get_dp_encoder_lb_assignment,
        run_dp_sharded_mrope_vision_model,
    )

    batches, kwargs = _resolve_image_batches(items, image_kwargs, dtype, group)
    result = []
    for batch in batches:
        batch_items = items[batch.start : batch.stop]
        grid_thw_list = [item.image_grid_thw[0].tolist() for item in batch_items]
        image_to_rank, gpu_sample_counts, _ = get_dp_encoder_lb_assignment(
            list(batch.patch_rows), group.world_size
        )
        offset = sum(gpu_sample_counts[: group.rank_in_group])
        count = gpu_sample_counts[group.rank_in_group]
        local_indices = image_to_rank[offset : offset + count]
        error = None
        local_pixels = None
        try:
            if local_indices:
                local_pixels = _preprocess_local_items(
                    batch_items,
                    local_indices,
                    batch.patch_rows,
                    batch.patch_width,
                    load_processor,
                    kwargs,
                    device,
                    dtype,
                )
        except Exception as exc:
            error = exc
        failure = torch.tensor(int(error is not None), dtype=torch.int32)
        dist.all_reduce(failure, op=dist.ReduceOp.MAX, group=group.cpu_group)
        if failure.item():
            raise RuntimeError(
                "A TP rank could not prepare its Qwen-VL images"
            ) from error

        def _load_local(expected_indices, _local=local_pixels, _expected=local_indices):
            if list(expected_indices) != list(_expected):
                raise RuntimeError("DP vision shard assignment mismatch")
            return _local

        embeddings = run_dp_sharded_mrope_vision_model(
            vision_model,
            None,
            grid_thw_list,
            rope_type="rope_3d",
            load_local_pixel_values=_load_local,
            pixel_values_device=device,
            pixel_values_dtype=dtype,
        )
        token_counts = [
            item.offsets[0][1] - item.offsets[0][0] + 1 for item in batch_items
        ]
        result.extend(embeddings.split(token_counts, dim=0))
    return result
