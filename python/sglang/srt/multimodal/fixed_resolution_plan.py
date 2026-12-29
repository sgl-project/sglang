# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Bounded metadata-only geometry and M-RoPE plan caches for fixed-camera VLM streams."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Callable, Hashable, Optional

import msgspec
import torch

from sglang.srt.multimodal.mrope_rope_index import get_image_mrope_positions

# Metadata-only geometry cache bounds: 256 per-image plans + 64 batch plans stay well under 100 KiB.
DEFAULT_IMAGE_PLAN_CACHE_MAX_ENTRIES = 256
DEFAULT_BATCH_PLAN_CACHE_MAX_ENTRIES = 64

# Bounded CPU M-RoPE template cache: caps worst-case footprint at 32 * 3 * 4096 * 8 B = 3 MiB.
DEFAULT_MROPE_TEMPLATE_CACHE_MAX_ENTRIES = 32
DEFAULT_MROPE_TEMPLATE_MAX_SEQ_LEN = 4096

# Conservative GPU working-set estimate per image pixel, matching qwen_vl.py.
_PREPROCESS_SOURCE_BYTES_PER_PIXEL = 18
_PREPROCESS_TARGET_BYTES_PER_PIXEL = 24


class ImageGeometryPlan(msgspec.Struct, frozen=True):
    """Cached resize and grid geometry for one (H, W, config) pair; holds no pixel data."""

    source_height: int
    source_width: int
    content_height: int
    content_width: int
    pad_bottom: int
    pad_right: int
    canvas_height: int
    canvas_width: int
    grid_thw: tuple[int, int, int]
    num_patches: int
    num_tokens: int
    estimated_gpu_bytes: int


class SameShapeRun(msgspec.Struct, frozen=True):
    """Contiguous slice of input images sharing identical (H, W) for batched GPU resize."""

    start_index: int
    end_index: int
    row_start: int
    row_end: int
    plan: ImageGeometryPlan


class BatchResizePlan(msgspec.Struct, frozen=True):
    """Cached multi-camera batch resize layout derived purely from input shapes and config."""

    plans: tuple[ImageGeometryPlan, ...]
    runs: tuple[SameShapeRun, ...]
    total_patches: int
    row_counts: tuple[int, ...]
    grid_thw_rows: tuple[tuple[int, int, int], ...]
    total_estimated_gpu_bytes: int


class ResolutionGeometryPlanCache:
    """Thread-safe, entry-bounded LRU cache for fixed-resolution image geometry plans."""

    def __init__(
        self,
        *,
        max_image_entries: int = DEFAULT_IMAGE_PLAN_CACHE_MAX_ENTRIES,
        max_batch_entries: int = DEFAULT_BATCH_PLAN_CACHE_MAX_ENTRIES,
    ) -> None:
        self._max_image_entries = max(1, int(max_image_entries))
        self._max_batch_entries = max(1, int(max_batch_entries))
        self._lock = threading.Lock()
        self._image_plans: OrderedDict[tuple, ImageGeometryPlan] = OrderedDict()
        self._batch_plans: OrderedDict[tuple, BatchResizePlan] = OrderedDict()

    @property
    def image_entry_count(self) -> int:
        with self._lock:
            return len(self._image_plans)

    @property
    def batch_entry_count(self) -> int:
        with self._lock:
            return len(self._batch_plans)

    def clear(self) -> None:
        with self._lock:
            self._image_plans.clear()
            self._batch_plans.clear()

    def _get_image_plan_locked(self, key: tuple) -> Optional[ImageGeometryPlan]:
        plan = self._image_plans.get(key)
        if plan is not None:
            self._image_plans.move_to_end(key)
        return plan

    def _put_image_plan_locked(self, key: tuple, plan: ImageGeometryPlan) -> None:
        if key in self._image_plans:
            self._image_plans.move_to_end(key)
            self._image_plans[key] = plan
            return
        while len(self._image_plans) >= self._max_image_entries:
            self._image_plans.popitem(last=False)
        self._image_plans[key] = plan

    def get_or_build_image_plan(
        self,
        height: int,
        width: int,
        config_key: Hashable,
        compute_canvas: Callable[[int, int], tuple[int, int, int, int]],
        *,
        patch_size: int,
        merge_size: int,
    ) -> ImageGeometryPlan:
        """Return cached geometry plan for (height, width, config_key), building on miss."""
        key = (height, width, config_key)
        with self._lock:
            cached = self._get_image_plan_locked(key)
            if cached is not None:
                return cached

        content_h, content_w, pad_bottom, pad_right = compute_canvas(height, width)
        canvas_h = content_h + pad_bottom
        canvas_w = content_w + pad_right
        grid_h = canvas_h // patch_size
        grid_w = canvas_w // patch_size
        num_patches = grid_h * grid_w
        merge_area = merge_size * merge_size
        estimated_gpu_bytes = (
            height * width * _PREPROCESS_SOURCE_BYTES_PER_PIXEL
            + canvas_h * canvas_w * _PREPROCESS_TARGET_BYTES_PER_PIXEL
        )
        plan = ImageGeometryPlan(
            source_height=height,
            source_width=width,
            content_height=content_h,
            content_width=content_w,
            pad_bottom=pad_bottom,
            pad_right=pad_right,
            canvas_height=canvas_h,
            canvas_width=canvas_w,
            grid_thw=(1, grid_h, grid_w),
            num_patches=num_patches,
            num_tokens=num_patches // merge_area,
            estimated_gpu_bytes=estimated_gpu_bytes,
        )
        with self._lock:
            self._put_image_plan_locked(key, plan)
        return plan

    def get_or_build_batch_plan(
        self,
        shapes: tuple[tuple[int, int], ...],
        config_key: Hashable,
        compute_canvas: Callable[[int, int], tuple[int, int, int, int]],
        *,
        patch_size: int,
        merge_size: int,
    ) -> BatchResizePlan:
        """Return cached multi-image resize plan including consecutive same-shape runs."""
        batch_key = (shapes, config_key)
        with self._lock:
            cached = self._batch_plans.get(batch_key)
            if cached is not None:
                self._batch_plans.move_to_end(batch_key)
                return cached

        plans = tuple(
            self.get_or_build_image_plan(
                height,
                width,
                config_key,
                compute_canvas,
                patch_size=patch_size,
                merge_size=merge_size,
            )
            for height, width in shapes
        )
        runs: list[SameShapeRun] = []
        row_cursor = 0
        idx = 0
        num_images = len(plans)
        while idx < num_images:
            plan = plans[idx]
            end_idx = idx + 1
            run_rows = plan.num_patches
            while (
                end_idx < num_images
                and plans[end_idx].source_height == plan.source_height
                and plans[end_idx].source_width == plan.source_width
            ):
                run_rows += plans[end_idx].num_patches
                end_idx += 1
            runs.append(
                SameShapeRun(
                    start_index=idx,
                    end_index=end_idx,
                    row_start=row_cursor,
                    row_end=row_cursor + run_rows,
                    plan=plan,
                )
            )
            row_cursor += run_rows
            idx = end_idx

        batch_plan = BatchResizePlan(
            plans=plans,
            runs=tuple(runs),
            total_patches=row_cursor,
            row_counts=tuple(plan.num_patches for plan in plans),
            grid_thw_rows=tuple(plan.grid_thw for plan in plans),
            total_estimated_gpu_bytes=sum(plan.estimated_gpu_bytes for plan in plans),
        )
        with self._lock:
            if batch_key in self._batch_plans:
                self._batch_plans.move_to_end(batch_key)
                self._batch_plans[batch_key] = batch_plan
            else:
                while len(self._batch_plans) >= self._max_batch_entries:
                    self._batch_plans.popitem(last=False)
                self._batch_plans[batch_key] = batch_plan
        return batch_plan


class ImageMropeTemplateCache:
    """Bounded LRU cache for fixed-layout image-only M-RoPE position templates.

    Stores immutable CPU int64 templates for short fixed-camera layouts and
    always returns fresh clones so callers cannot alias or mutate cached state.
    """

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_MROPE_TEMPLATE_CACHE_MAX_ENTRIES,
        max_seq_len: int = DEFAULT_MROPE_TEMPLATE_MAX_SEQ_LEN,
    ) -> None:
        self._max_entries = max(1, int(max_entries))
        self._max_seq_len = max(1, int(max_seq_len))
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple, tuple[torch.Tensor, torch.Tensor]] = (
            OrderedDict()
        )

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def get_or_build(
        self,
        *,
        input_len: int,
        offsets: tuple[tuple[int, int], ...],
        grid_key: tuple[tuple[int, int, int], ...],
        spatial_merge_size: int,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Return fresh (mrope_positions [3, L], delta [1, 1]) CPU int64 tensors, or None."""
        cacheable = input_len <= self._max_seq_len
        cache_key = (spatial_merge_size, input_len, offsets, grid_key)
        if cacheable:
            with self._lock:
                cached = self._entries.get(cache_key)
                if cached is not None:
                    self._entries.move_to_end(cache_key)
                    return cached[0].clone(), cached[1].clone()

        spans = [(start, end + 1) for start, end in offsets]
        result = get_image_mrope_positions(
            input_len,
            spans,
            grid_key,
            spatial_merge_size,
            torch.long,
            torch.device("cpu"),
        )
        if result is None:
            return None
        positions, delta = result
        if positions.ndim == 3:
            positions = positions.squeeze(1)

        if cacheable:
            with self._lock:
                if cache_key in self._entries:
                    self._entries.move_to_end(cache_key)
                else:
                    while len(self._entries) >= self._max_entries:
                        self._entries.popitem(last=False)
                self._entries[cache_key] = (positions, delta)
            return positions.clone(), delta.clone()
        return positions, delta


# Shared process-wide bounded caches (deepcopy-safe across processor worker clones).
RESOLUTION_GEOMETRY_PLAN_CACHE = ResolutionGeometryPlanCache()
IMAGE_MROPE_TEMPLATE_CACHE = ImageMropeTemplateCache()
