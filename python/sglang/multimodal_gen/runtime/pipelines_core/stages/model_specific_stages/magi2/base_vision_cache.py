# SPDX-License-Identifier: Apache-2.0
"""Per-media Qwen3.5 vision feature cache, zero-pixel template rebuild, and DP ViT."""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import msgspec
import torch
from PIL import Image
from torch import nn

from sglang.multimodal_gen.runtime.cache.conditioning import conditioning_weights_epoch
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import (
    base_media,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs

DEFAULT_VIT_CACHE_MAX_BYTES = 512 * 1024 * 1024
DEFAULT_VIT_CACHE_MAX_ENTRIES = 4096
_VID_SENTINEL_PREFIX = "ref_1 / video_1: "
_VID_SENTINEL_SUFFIX = "\n"
_VID_PLACEHOLDER = "<|vision_start|><|video_pad|><|vision_end|>"
_IMG_PLACEHOLDER_SENTINEL = "\ue000"


class VisionCacheEntry(msgspec.Struct, frozen=True):
    """Immutable CPU cache entry for one image or video's Qwen3.5 ViT output."""

    feature: torch.Tensor
    grid_thw: torch.Tensor
    nbytes: int
    video_token_ids: tuple[int, ...] | None = None
    video_mm_type_ids: tuple[int, ...] | None = None


class PreparedMediaItem(msgspec.Struct, frozen=True):
    """CPU-preprocessed vision tensors ready for one B=1 Qwen3.5 ViT forward."""

    kind: str
    pixel_values: torch.Tensor
    grid_thw: torch.Tensor
    video_token_ids: tuple[int, ...] | None = None
    video_mm_type_ids: tuple[int, ...] | None = None


class Magi2VisionFeatureCache:
    """Bounded CPU LRU cache for per-image and per-video Qwen3.5 ViT features."""

    def __init__(
        self,
        max_bytes: int = DEFAULT_VIT_CACHE_MAX_BYTES,
        max_entries: int = DEFAULT_VIT_CACHE_MAX_ENTRIES,
    ) -> None:
        if max_bytes < 0:
            raise ValueError("vision feature cache max_bytes must be nonnegative")
        if max_entries < 1:
            raise ValueError("vision feature cache max_entries must be positive")
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self._entries: OrderedDict[tuple, VisionCacheEntry] = OrderedDict()
        self._pinned: set[tuple] = set()
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self._weights_epoch = conditioning_weights_epoch()

    def sync_epoch(self) -> None:
        epoch = conditioning_weights_epoch()
        if epoch != self._weights_epoch:
            self.clear()
            self._weights_epoch = epoch

    def resolve_policy(self, server_args: ServerArgs | None) -> bool:
        self.sync_epoch()
        if server_args is None:
            return self.max_bytes > 0
        if server_args.disable_conditioning_cache:
            return False
        max_mb = server_args.conditioning_cache_max_size_mb
        if max_mb is not None:
            max_bytes = max(0, int(float(max_mb) * 1024 * 1024))
            if max_bytes == 0:
                return False
            self.configure(max_bytes=max_bytes)
        return self.max_bytes > 0

    def configure(self, *, max_bytes: int) -> None:
        if max_bytes < 0:
            raise ValueError("vision feature cache max_bytes must be nonnegative")
        self.max_bytes = max_bytes
        if self.max_bytes == 0:
            self.clear()
            return
        self._evict_to_fit(max_bytes=self.max_bytes, max_entries=self.max_entries)

    def clear(self) -> None:
        self._entries.clear()
        self.bytes = 0

    def __len__(self) -> int:
        return len(self._entries)

    @contextmanager
    def pin_keys(self, keys: list[tuple]):
        added = [k for k in keys if k not in self._pinned]
        self._pinned.update(added)
        try:
            yield
        finally:
            for k in added:
                self._pinned.discard(k)

    def _evict_to_fit(self, *, max_bytes: int, max_entries: int) -> bool:
        if max_bytes < 0 or max_entries < 0:
            return False
        for key in list(self._entries.keys()):
            if self.bytes <= max_bytes and len(self._entries) <= max_entries:
                return True
            if key in self._pinned:
                continue
            evicted = self._entries.pop(key)
            self.bytes -= evicted.nbytes
            self.evictions += 1
        return self.bytes <= max_bytes and len(self._entries) <= max_entries

    def get(self, key: tuple) -> VisionCacheEntry | None:
        if self.max_bytes <= 0:
            return None
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return entry

    def put(
        self,
        key: tuple,
        feature: torch.Tensor,
        grid_thw: torch.Tensor,
        *,
        video_token_ids: tuple[int, ...] | None = None,
        video_mm_type_ids: tuple[int, ...] | None = None,
    ) -> VisionCacheEntry | None:
        if self.max_bytes <= 0:
            return None
        with torch.inference_mode(False), torch.no_grad():
            cpu_feat = feature.detach().to("cpu", copy=True).contiguous()
            cpu_grid = (
                grid_thw.detach().to("cpu", dtype=torch.long, copy=True).contiguous()
            )
        meta_bytes = (
            len(video_token_ids) * 8 if video_token_ids is not None else 0
        ) + (len(video_mm_type_ids) * 4 if video_mm_type_ids is not None else 0)
        nbytes = (
            cpu_feat.numel() * cpu_feat.element_size()
            + cpu_grid.numel() * cpu_grid.element_size()
            + meta_bytes
        )
        if nbytes == 0 or nbytes > self.max_bytes:
            return None
        old = self._entries.pop(key, None)
        if old is not None:
            self.bytes -= old.nbytes
        if not self._evict_to_fit(
            max_bytes=self.max_bytes - nbytes,
            max_entries=self.max_entries - 1,
        ):
            if old is not None:
                self._entries[key] = old
                self.bytes += old.nbytes
            return None
        entry = VisionCacheEntry(
            feature=cpu_feat,
            grid_thw=cpu_grid,
            nbytes=nbytes,
            video_token_ids=video_token_ids,
            video_mm_type_ids=video_mm_type_ids,
        )
        self._entries[key] = entry
        self.bytes += nbytes
        return entry


def media_content_digest(
    item: Any, *, media_digests: dict[str, str] | None = None
) -> str:
    if isinstance(item, Image.Image):
        hasher = hashlib.blake2b(digest_size=16)
        hasher.update(f"pil:{item.mode}:{item.size[0]}x{item.size[1]}:".encode())
        hasher.update(item.tobytes())
        return hasher.hexdigest()
    fspath = os.fspath(item)
    if media_digests is not None and fspath in media_digests:
        return media_digests[fspath]
    return base_media.file_content_digest(fspath)


def processor_signatures(processor, *, video_fps: float) -> tuple[tuple, tuple]:
    ip = processor.image_processor
    vp = processor.video_processor
    img_sig = (
        int(ip.size["shortest_edge"]),
        int(ip.size["longest_edge"]),
        int(ip.patch_size),
        int(ip.merge_size),
        int(ip.temporal_patch_size),
        tuple(float(v) for v in ip.image_mean),
        tuple(float(v) for v in ip.image_std),
    )
    vid_sig = (
        int(vp.size["shortest_edge"]),
        int(vp.size["longest_edge"]),
        int(vp.patch_size),
        int(vp.merge_size),
        int(vp.temporal_patch_size),
        int(vp.max_frames),
        float(video_fps),
        tuple(float(v) for v in vp.image_mean),
        tuple(float(v) for v in vp.image_std),
    )
    return img_sig, vid_sig


def _video_sentinel_bounds(processor) -> tuple[list[int], list[int]]:
    cached = getattr(processor, "_magi2_video_sentinel_bounds", None)
    if cached is not None:
        return cached
    pad_id = int(processor.tokenizer.convert_tokens_to_ids("<|image_pad|>"))
    probe = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _VID_SENTINEL_PREFIX},
                    {"type": "text", "text": "<|image_pad|>"},
                    {"type": "text", "text": _VID_SENTINEL_SUFFIX},
                ],
            }
        ],
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
    )
    ids = probe["input_ids"][0].tolist()
    pos = ids.index(pad_id)
    bounds = (ids[:pos], ids[pos + 1 :])
    try:
        processor._magi2_video_sentinel_bounds = bounds
    except (AttributeError, TypeError):
        pass
    return bounds


def preprocess_image_item(
    item: Any,
    processor,
    *,
    image_cache: dict[str, Image.Image] | None = None,
) -> PreparedMediaItem:
    if isinstance(item, Image.Image):
        image = base_media.load_image(item)
    else:
        path = os.fspath(item)
        cached = image_cache.get(path) if image_cache is not None else None
        image = cached if cached is not None else base_media.load_image(path)
    prepared = processor.image_processor(images=[image], return_tensors="pt")
    return PreparedMediaItem(
        kind="image",
        pixel_values=prepared["pixel_values"].contiguous(),
        grid_thw=prepared["image_grid_thw"]
        .to(dtype=torch.long, device="cpu")
        .contiguous(),
    )


def preprocess_video_item(
    path: str,
    processor,
    *,
    video_frames_fn: Callable[[str, Any], tuple[list[Image.Image], Any]],
    video_fps: float,
) -> PreparedMediaItem:
    frames, metadata = video_frames_fn(path, processor)
    single = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _VID_SENTINEL_PREFIX},
                    {"type": "video", "video": frames},
                    {"type": "text", "text": _VID_SENTINEL_SUFFIX},
                ],
            }
        ],
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={
            "video_metadata": [metadata],
            "fps": video_fps,
            "cap_pixels_per_frame": False,
        },
    )
    ids = single["input_ids"][0].tolist()
    mm = single["mm_token_type_ids"][0].tolist()
    head_ids, tail_ids = _video_sentinel_bounds(processor)
    video_token_ids: tuple[int, ...] | None = None
    video_mm_type_ids: tuple[int, ...] | None = None
    if (
        len(ids) >= len(head_ids) + len(tail_ids)
        and ids[: len(head_ids)] == head_ids
        and (not tail_ids or ids[len(ids) - len(tail_ids) :] == tail_ids)
    ):
        end = len(ids) - len(tail_ids)
        video_token_ids = tuple(ids[len(head_ids) : end])
        video_mm_type_ids = tuple(mm[len(head_ids) : end])
    return PreparedMediaItem(
        kind="video",
        pixel_values=single["pixel_values_videos"].contiguous(),
        grid_thw=single["video_grid_thw"]
        .to(dtype=torch.long, device="cpu")
        .contiguous(),
        video_token_ids=video_token_ids,
        video_mm_type_ids=video_mm_type_ids,
    )


def build_prompt_inputs_from_media_meta(
    *,
    processor,
    prompt: str,
    groups: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    image_grids: list[torch.Tensor],
    video_grids: list[torch.Tensor],
    video_slots: list[tuple[tuple[int, ...], tuple[int, ...]]],
    image_token_id: int,
    rules_text: str,
    label_text: str,
    max_tokens: int,
    tokenizer_constants_fn: Callable[[Any], tuple[list[int], int, list[int]]],
) -> tuple[dict[str, torch.Tensor], int]:
    """Rebuild Qwen prompt input tensors from cached image/video grids without pixel work."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("MAGI-2 Base expects one nonempty text prompt")
    tokenizer = processor.tokenizer
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    if len(tokens) > max_tokens:
        raise ValueError(f"MAGI-2 Base supports at most {max_tokens} prompt tokens")

    content: list[dict[str, Any]] = [{"type": "text", "text": rules_text}]
    counts = {"figure": 0, "video": 0, "audio": 0}
    for ordinal, group in enumerate(groups, 1):
        if "image_path" in group:
            name = "figure"
            item: dict[str, Any] = {"type": "image"}
        elif "video_path" in group:
            name = "video"
            item = {"type": "video"}
        else:
            name = "audio"
            item = {"type": "text", "text": "[音频素材]"}
        counts[name] += 1
        label = f"ref_{ordinal} / {name}_{counts[name]}: "
        content.extend(
            ({"type": "text", "text": label}, item, {"type": "text", "text": "\n"})
        )
    content.append({"type": "text", "text": f"{label_text}\n{prompt}"})

    text = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=False,
    )
    merge_area = int(processor.image_processor.merge_size) ** 2
    for grid in image_grids:
        n_tokens = int(grid.prod().item()) // merge_area
        text = text.replace("<|image_pad|>", _IMG_PLACEHOLDER_SENTINEL * n_tokens, 1)
    text = text.replace(_IMG_PLACEHOLDER_SENTINEL, "<|image_pad|>")

    if video_slots:
        segments = text.split(_VID_PLACEHOLDER)
        if len(segments) != len(video_slots) + 1:
            raise ValueError(
                f"Video placeholder count mismatch: expected {len(video_slots)}, "
                f"found {len(segments) - 1}"
            )
        ids: list[int] = []
        mm_types: list[int] = []
        for idx, seg in enumerate(segments):
            if seg:
                seg_ids = tokenizer(seg, add_special_tokens=False)["input_ids"]
                ids.extend(seg_ids)
                mm_types.extend(1 if tid == image_token_id else 0 for tid in seg_ids)
            if idx < len(video_slots):
                v_ids, v_mm = video_slots[idx]
                ids.extend(v_ids)
                mm_types.extend(v_mm)
    else:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        mm_types = [1 if tid == image_token_id else 0 for tid in ids]

    label_ids, stop_id, delimiter = tokenizer_constants_fn(tokenizer)
    for end in range(len(label_ids), len(ids) + 1):
        if ids[end - len(label_ids) : end] == label_ids:
            break
    else:
        raise ValueError("Missing MAGI-2 Base prompt label in Qwen chat template")
    tail = max((i for i in range(end, len(ids)) if ids[i] == stop_id), default=len(ids))
    suffix = delimiter + tokens
    ids = ids[:end] + suffix + ids[tail:]
    mm_types = mm_types[:end] + [0] * len(suffix) + mm_types[tail:]

    input_ids = torch.tensor([ids], dtype=torch.long)
    inputs: dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "mm_token_type_ids": torch.tensor([mm_types], dtype=torch.int32),
    }
    if image_grids:
        inputs["image_grid_thw"] = torch.cat(image_grids, dim=0)
    if video_grids:
        inputs["video_grid_thw"] = torch.cat(video_grids, dim=0)
    return inputs, end + len(delimiter)


def embed_text_tokens_only(
    model: nn.Module,
    input_ids: torch.Tensor,
    media_positions: torch.Tensor,
) -> torch.Tensor:
    """Embed only non-media tokens from host-resident embed_tokens (bit-exact)."""
    embed_layer = model.get_input_embeddings()
    seq_len = int(input_ids.shape[1])
    device = input_ids.device
    if media_positions.numel() == 0 or media_positions.numel() >= seq_len:
        return embed_layer(input_ids)
    text_mask = torch.ones(seq_len, dtype=torch.bool, device=device)
    text_mask[media_positions] = False
    text_pos = text_mask.nonzero(as_tuple=True)[0]
    text_embeds = embed_layer(input_ids[:, text_pos])
    embeds = torch.empty(
        (input_ids.shape[0], seq_len, text_embeds.shape[-1]),
        dtype=text_embeds.dtype,
        device=text_embeds.device,
    )
    embeds[:, text_pos] = text_embeds
    return embeds


def assign_vision_misses(
    misses: list[tuple[str, Any]], *, world: int, eligible_ranks: tuple[int, ...]
) -> list[list[int]]:
    """Cost-weighted LPT assignment of visual ViT misses across eligible SP ranks."""
    assignments: list[list[int]] = [[] for _ in range(world)]
    loads: dict[int, float] = {r: 0.0 for r in eligible_ranks}
    ranked = [
        (10.0 if kind == "video" else 1.0, idx) for idx, (kind, _) in enumerate(misses)
    ]
    ranked.sort(key=lambda pair: (-pair[0], pair[1]))
    for cost, idx in ranked:
        owner = min(eligible_ranks, key=lambda r: (loads[r], r))
        assignments[owner].append(idx)
        loads[owner] += cost
    return assignments


def run_single_visual(
    visual: nn.Module,
    pv_cpu: torch.Tensor,
    grid_cpu: torch.Tensor,
    device: torch.device,
    *,
    visual_dtype: torch.dtype | None,
) -> torch.Tensor:
    """Run one B=1 Qwen3.5 vision forward (100% bit-exact vs model.get_*_features)."""
    pv_dev = (
        pv_cpu.to(device=device, dtype=visual_dtype, non_blocking=True)
        if visual_dtype is not None
        else pv_cpu.to(device=device, non_blocking=True)
    )
    grid_dev = grid_cpu.to(device=device, non_blocking=True)
    out = visual(pv_dev, grid_thw=grid_dev, return_dict=True)
    feat = out.pooler_output
    if isinstance(feat, (list, tuple)):
        feat = feat[0]
    res = feat.detach().contiguous()
    del pv_dev, grid_dev, out, feat
    return res


class Stage2MediaPrefetcher:
    """Single-thread background CPU prefetcher overlapping Stage 2 media prep with Stage 1 GPU VAE."""

    def __init__(
        self,
        processor,
        *,
        video_frames_fn: Callable[[str, Any], tuple[list[Image.Image], Any]],
        video_fps: float,
    ) -> None:
        self._processor = processor
        self._video_frames_fn = video_frames_fn
        self._video_fps = video_fps
        self._pool: ThreadPoolExecutor | None = None
        self._futures: dict[tuple[str, str], Future[PreparedMediaItem]] = {}

    def _ensure_pool(self) -> ThreadPoolExecutor:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="magi2-s2-prefetch"
            )
        return self._pool

    def submit_image(self, path: str, image: Image.Image | None = None) -> None:
        key = ("image", os.path.abspath(path))
        if key in self._futures:
            return
        cache = {key[1]: image} if image is not None else None
        self._futures[key] = self._ensure_pool().submit(
            preprocess_image_item, key[1], self._processor, image_cache=cache
        )

    def submit_video(self, path: str) -> None:
        key = ("video", os.path.abspath(path))
        if key in self._futures:
            return
        self._futures[key] = self._ensure_pool().submit(
            preprocess_video_item,
            key[1],
            self._processor,
            video_frames_fn=self._video_frames_fn,
            video_fps=self._video_fps,
        )

    def pop(self, kind: str, path: str) -> PreparedMediaItem | None:
        fut = self._futures.pop((kind, os.path.abspath(path)), None)
        if fut is None:
            return None
        try:
            return fut.result()
        except Exception:
            return None

    def close(self) -> None:
        for fut in self._futures.values():
            fut.cancel()
        self._futures.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None
