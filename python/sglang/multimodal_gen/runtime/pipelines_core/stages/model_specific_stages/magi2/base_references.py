# SPDX-License-Identifier: Apache-2.0
"""Encode the clean first frame and the ordered MAGI-2 reference slots."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch import nn

from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows
from sglang.multimodal_gen.runtime.cache.conditioning import conditioning_weights_epoch
from sglang.multimodal_gen.runtime.distributed import (
    get_local_torch_device,
    get_sp_group,
)
from sglang.multimodal_gen.runtime.distributed.group_coordinator import (
    GroupCoordinator,
)
from sglang.multimodal_gen.runtime.loader.skipped_component import is_skipped_component
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.device_errors import is_out_of_memory_error
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

from . import base_media
from .encoding import (
    broadcast_rank0_tensor_dict,
    make_rank_error_payload,
    raise_rank_error_payload,
)

logger = init_logger(__name__)

DEFAULT_REF_CACHE_MAX_BYTES = 512 * 1024 * 1024
DEFAULT_REF_CACHE_MAX_ENTRIES = 4096
_MAX_MEDIA_DECODE_WORKERS = 4
_PARALLEL_DECODE_WORKERS = 2
_DEFAULT_VIDEO_WEIGHT = 40.0


def _empty_cuda_cache(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _first_frame_cpu(source, width: int, height: int) -> torch.Tensor:
    image = base_media.load_image(source)
    w, h = image.size
    crop_w, crop_h = min(w, int(h * width / height)), min(h, int(w * height / width))
    image = image.crop(
        ((w - crop_w) / 2, (h - crop_h) / 2, (w + crop_w) / 2, (h + crop_h) / 2)
    )
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    pixels = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(
        2, 0, 1
    )
    return 2 * pixels - 1


def _pixels(frames, device):
    pixels = torch.as_tensor(frames, device=device).permute(3, 0, 1, 2).unsqueeze(0)
    return pixels.float().div_(127.5).sub_(1)


def _prepare_ref_image_with_cache(
    path,
    pil_cache: dict[str, Image.Image] | None,
    lock: threading.Lock | None = None,
) -> np.ndarray:
    if pil_cache is None:
        return base_media.prepare_reference_image(path)
    cache_key = os.fspath(path) if isinstance(path, (str, os.PathLike)) else None
    guard = lock if lock is not None else nullcontext()
    with guard:
        image = pil_cache.get(cache_key) if cache_key is not None else None
    if image is None:
        image = base_media.load_image(path)
        if cache_key is not None:
            with guard:
                pil_cache[cache_key] = image
    return base_media.prepare_reference_image_from_pil(image)


def _decode_visual_item(
    kind: str,
    item,
    width: int,
    height: int,
    pil_cache: dict[str, Image.Image] | None,
    lock: threading.Lock | None = None,
):
    if kind == "first_frame":
        return _first_frame_cpu(item, width, height)
    if kind == "ref_video":
        return base_media.prepare_reference_video(item)
    return _prepare_ref_image_with_cache(item, pil_cache, lock)


def _is_single_node_group(group, server_args: ServerArgs) -> bool:
    """True when every rank in ``group`` shares the same local filesystem."""
    if isinstance(server_args, ServerArgs) and server_args.nnodes <= 1:
        return True
    if isinstance(group, GroupCoordinator):
        if group.is_single_node:
            return True
        local_size = (
            server_args.num_gpus // server_args.nnodes
            if isinstance(server_args, ServerArgs) and server_args.nnodes > 0
            else int(
                os.environ.get("LOCAL_SIZE") or os.environ.get("LOCAL_WORLD_SIZE") or 0
            )
        )
        return local_size > 0 and len({r // local_size for r in group.ranks}) == 1
    local_raw = os.environ.get("LOCAL_SIZE") or os.environ.get("LOCAL_WORLD_SIZE")
    if local_raw is None:
        return not (isinstance(server_args, ServerArgs) and server_args.nnodes > 1)
    world = (
        torch.distributed.get_world_size()
        if torch.distributed.is_initialized()
        else group.world_size
    )
    return int(local_raw) >= world


def _file_cache_key(
    path,
    *,
    kind: str,
    target_w: int = 0,
    target_h: int = 0,
    own_track: bool = False,
) -> tuple | None:
    if not isinstance(path, (str, os.PathLike)):
        return None
    # The server snapshots client media per request, so the path is not stable.
    try:
        digest = base_media.file_content_digest(path)
    except OSError:
        return None
    return (
        digest,
        kind,
        int(target_w),
        int(target_h),
        bool(own_track),
    )


class _ReferenceLatentCache:
    """Bounded CPU LRU cache for encoded MAGI-2 reference latents."""

    def __init__(
        self,
        max_bytes: int = DEFAULT_REF_CACHE_MAX_BYTES,
        max_entries: int = DEFAULT_REF_CACHE_MAX_ENTRIES,
    ) -> None:
        if max_bytes < 0:
            raise ValueError("reference latent cache max_bytes must be nonnegative")
        if max_entries < 1:
            raise ValueError("reference latent cache max_entries must be positive")
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self._entries: OrderedDict[tuple, torch.Tensor] = OrderedDict()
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

    def _evict_to_fit(self, *, max_bytes: int, max_entries: int) -> None:
        while self._entries and (
            self.bytes > max_bytes or len(self._entries) > max_entries
        ):
            _, evicted = self._entries.popitem(last=False)
            self.bytes -= evicted.numel() * evicted.element_size()
            self.evictions += 1

    def configure(self, *, max_bytes: int, max_entries: int | None = None) -> None:
        if max_bytes < 0:
            raise ValueError("reference latent cache max_bytes must be nonnegative")
        self.max_bytes = max_bytes
        if max_entries is not None:
            if max_entries < 1:
                raise ValueError("reference latent cache max_entries must be positive")
            self.max_entries = max_entries
        if self.max_bytes == 0:
            self.clear()
            return
        self._evict_to_fit(max_bytes=self.max_bytes, max_entries=self.max_entries)

    def clear(self) -> None:
        self._entries.clear()
        self.bytes = 0

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: tuple | None) -> torch.Tensor | None:
        if key is None or self.max_bytes <= 0:
            return None
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return entry.clone()

    def put(self, key: tuple | None, tensor: torch.Tensor) -> None:
        if key is None or self.max_bytes <= 0:
            return
        cpu_tensor = tensor.detach().to("cpu", copy=True).contiguous()
        nbytes = cpu_tensor.numel() * cpu_tensor.element_size()
        if nbytes == 0 or nbytes > self.max_bytes:
            return
        old = self._entries.pop(key, None)
        if old is not None:
            self.bytes -= old.numel() * old.element_size()
        self._evict_to_fit(
            max_bytes=self.max_bytes - nbytes,
            max_entries=self.max_entries - 1,
        )
        self._entries[key] = cpu_tensor
        self.bytes += nbytes


_REF_FIELDS = {
    "ref_image": "ref_images",
    "ref_video": "ref_videos",
    "ref_audio": "ref_audios",
}


@dataclass
class _ReferencePlan:
    """Rank-zero CPU state. Only the work list and encoded tensors cross ranks."""

    cache: _ReferenceLatentCache | None
    parents: list[int]
    latents: dict[str, list[torch.Tensor | None]] = field(
        default_factory=lambda: {kind: [] for kind in _REF_FIELDS}
    )
    first_frame: torch.Tensor | None = None
    visual_misses: list[tuple[str, list[int], tuple | None, object]] = field(
        default_factory=list
    )
    audio_misses: list[tuple[list[int], tuple | None, object, bool]] = field(
        default_factory=list
    )

    def attach_latents(self, payload, device):
        # Lists of GPU tensors would be pickled onto the source rank's device.
        # Keep string indices until the last broadcast, including for cache hits.
        if self.first_frame is not None:
            payload["first_frame"] = self.first_frame.to(
                device, non_blocking=True
            ).contiguous()
        for kind, slots in self.latents.items():
            target = payload[_REF_FIELDS[kind]]
            for i, tensor in enumerate(slots):
                if tensor is not None:
                    target[str(i)] = tensor.to(device, non_blocking=True).contiguous()


def _visual_item_cost(kind: str, item) -> float:
    if kind != "ref_video":
        return 1.0
    if isinstance(item, (str, os.PathLike)):
        seconds = base_media.media_seconds(item)
        if seconds is not None and seconds > 0:
            return max(8.0, float(seconds) * 4.0)
    return _DEFAULT_VIDEO_WEIGHT


def _assign_parallel_work(
    work_items: list[tuple[str, list[int], object]],
    *,
    world: int,
    has_audio_misses: bool,
    audio_capable_ranks: tuple[int, ...],
) -> tuple[list[list[int]], int]:
    """Greedy LPT assignment of visual misses and audio encode across SP ranks.

    ``first_frame`` stays on rank 0 so an in-memory ``PIL.Image`` never crosses
    ranks. Heavy ``ref_video`` items are placed first so images and EAR-VAE
    audio encode land on lighter/idle peer ranks instead of stacking on video
    ranks.
    """
    assignments: list[list[int]] = [[] for _ in range(world)]
    loads = [0.0] * world
    deferred: list[tuple[float, int]] = []
    for idx, (kind, _, item) in enumerate(work_items):
        if kind == "first_frame":
            assignments[0].append(idx)
            loads[0] += 1.0
        else:
            deferred.append((_visual_item_cost(kind, item), idx))
    # Heavy videos first, preserving input order on ties for determinism.
    deferred.sort(key=lambda pair: (-pair[0], pair[1]))
    for cost, idx in deferred:
        owner = min(range(world), key=lambda r: (loads[r], r))
        assignments[owner].append(idx)
        loads[owner] += cost

    audio_owner = 0
    if has_audio_misses:
        eligible = [r for r in audio_capable_ranks if 0 <= r < world]
        if eligible:
            # Prefer lightest rank; break ties toward higher ranks to keep rank 0 light.
            audio_owner = min(eligible, key=lambda r: (loads[r], -r))
    return assignments, audio_owner


def _collect_media_digests(groups: list[dict]) -> dict[str, str]:
    digests: dict[str, str] = {}
    for group in groups:
        for key in ("image_path", "video_path"):
            path = group.get(key)
            if isinstance(path, (str, os.PathLike)):
                fspath = os.fspath(path)
                if fspath not in digests:
                    try:
                        digests[fspath] = base_media.file_content_digest(fspath)
                    except OSError:
                        pass
    return digests


def _empty_payload(parents=None):
    payload = {"first_frame": None}
    if parents is not None:
        payload["audio_parents"] = parents
    payload.update({name: {} for name in _REF_FIELDS.values()})
    return payload


class Magi2BaseReferenceStage(PipelineStage):
    def __init__(
        self,
        vae,
        audio_vae,
        *,
        cache_max_bytes: int | None = None,
        cache_max_entries: int = DEFAULT_REF_CACHE_MAX_ENTRIES,
        stage2_prefetch_factory=None,
    ):
        super().__init__()
        self.vae = vae
        self.audio_vae = audio_vae
        self._custom_cache_budget = cache_max_bytes is not None
        self._ref_cache = _ReferenceLatentCache(
            max_bytes=(
                DEFAULT_REF_CACHE_MAX_BYTES
                if cache_max_bytes is None
                else cache_max_bytes
            ),
            max_entries=cache_max_entries,
        )
        self._audio_capable_ranks: tuple[int, ...] | None = None
        self._stage2_prefetch_factory = stage2_prefetch_factory

    def _resolve_audio_capable_ranks(self, group) -> tuple[int, ...]:
        if self._audio_capable_ranks is not None:
            return self._audio_capable_ranks
        local_has = (
            self.audio_vae is not None
            and not isinstance(self.audio_vae, nn.Identity)
            and not is_skipped_component(self.audio_vae)
        )
        if group.world_size <= 1:
            self._audio_capable_ranks = (0,) if local_has else ()
            return self._audio_capable_ranks
        if dist.is_available() and dist.is_initialized():
            pg = (
                group.cpu_group
                if isinstance(group, GroupCoordinator) and group.cpu_group is not None
                else group.device_group
                if isinstance(group, GroupCoordinator)
                else None
            )
            gathered: list[bool] = [False] * group.world_size
            dist.all_gather_object(gathered, local_has, group=pg)
            self._audio_capable_ranks = tuple(r for r, ok in enumerate(gathered) if ok)
        else:
            self._audio_capable_ranks = (0,) if local_has else ()
        return self._audio_capable_ranks

    def component_uses(self, server_args, stage_name=None):
        return [
            ComponentUse(
                stage_name=self._component_stage_name(stage_name),
                component_name=name,
                start_at_stage_entry=False,
                release_after_use=current_platform.is_npu(),
                allow_prefetch=not current_platform.is_npu(),
            )
            for name in ("vae", "audio_vae")
        ]

    def _resolve_cache_policy(self, server_args: ServerArgs | None) -> bool:
        self._ref_cache.sync_epoch()
        if server_args is None:
            return self._ref_cache.max_bytes > 0
        if getattr(server_args, "disable_conditioning_cache", False):
            return False
        max_mb = getattr(server_args, "conditioning_cache_max_size_mb", None)
        if max_mb is not None:
            max_bytes = max(0, int(float(max_mb) * 1024 * 1024))
            if max_bytes == 0:
                return False
            if not self._custom_cache_budget:
                self._ref_cache.configure(max_bytes=max_bytes)
        return self._ref_cache.max_bytes > 0

    @staticmethod
    def _encode_visual_item_gpu(
        vae, kind: str, decoded, device: torch.device
    ) -> torch.Tensor:
        if kind == "first_frame":
            # Only the first frame goes through BF16 before the FP32 Wan encoder.
            pixels = decoded.to(device, torch.bfloat16)[None, :, None].float()
            latent_gpu = vae.encode(pixels)[0]
        elif hasattr(vae, "encode_video_streaming"):
            latent_gpu = vae.encode_video_streaming(decoded, device=device)[0]
        else:
            latent_gpu = vae.encode(_pixels(decoded, device))[0]
        return latent_gpu.detach().contiguous()

    @classmethod
    def _encode_visual_item(
        cls, vae, kind: str, decoded, device: torch.device
    ) -> torch.Tensor:
        latent_gpu = cls._encode_visual_item_gpu(vae, kind, decoded, device)
        latent_cpu = latent_gpu.to("cpu", copy=True).contiguous()
        del latent_gpu
        return latent_cpu

    def _plan_cache_and_misses(self, batch, source, groups, server_args=None):
        images, videos, audios, parents = base_media.split_groups(groups)
        cache = self._ref_cache if self._resolve_cache_policy(server_args) else None
        state = _ReferencePlan(cache, parents)
        pending_by_key: dict[tuple, list[int]] = {}

        def lookup(kind, idx, path, *, own_track=False, **size):
            key = None
            if cache is not None:
                key = _file_cache_key(path, kind=kind, own_track=own_track, **size)
                hit = cache.get(key)
                if hit is not None:
                    return hit
                cache.misses += 1
                if key in pending_by_key:
                    pending_by_key[key].append(idx)
                    return None
            indices = [idx]
            if key is not None:
                pending_by_key[key] = indices
            if kind == "ref_audio":
                state.audio_misses.append((indices, key, path, own_track))
            else:
                state.visual_misses.append((kind, indices, key, path))
            return None

        if source is not None:
            state.first_frame = lookup(
                "first_frame", -1, source, target_w=batch.width, target_h=batch.height
            )
        for kind, paths in (("ref_image", images), ("ref_video", videos)):
            state.latents[kind] = [
                lookup(kind, i, path) for i, path in enumerate(paths)
            ]
        for i, (path, parent) in enumerate(zip(audios, parents, strict=True)):
            own = parent >= 0 and videos[parent] == path
            state.latents["ref_audio"].append(
                lookup("ref_audio", i, path, own_track=own)
            )
        return state

    def _encode_audio_misses(
        self,
        state: _ReferencePlan,
        device: torch.device,
        *,
        wave_getters=None,
        target_slots: dict[str, torch.Tensor] | None = None,
    ) -> None:
        if not state.audio_misses:
            return
        getters = (
            wave_getters
            if wave_getters is not None
            else [
                partial(base_media.load_reference_audio, path, own_track=own)
                for _, _, path, own in state.audio_misses
            ]
        )
        with self.use_declared_component(
            component_name="audio_vae", module=self.audio_vae
        ) as ear:
            for (indices, key, _, _), get_wave in zip(
                state.audio_misses, getters, strict=True
            ):
                wave = get_wave()
                wave_tensor = torch.from_numpy(wave)
                del wave
                latent = ear.encode(wave_tensor).detach().contiguous()
                del wave_tensor
                if state.cache is not None:
                    state.cache.put(key, latent)
                if target_slots is not None:
                    for idx in indices:
                        target_slots[str(idx)] = latent
                else:
                    latent_cpu = latent.to("cpu", copy=True).contiguous()
                    del latent
                    for idx in indices:
                        state.latents["ref_audio"][idx] = latent_cpu
        _empty_cuda_cache(device)

    @staticmethod
    def _submit_stage2_prefetch(
        prefetcher,
        *,
        kind: str,
        item,
        pil_cache: dict[str, Image.Image] | None,
        lock: threading.Lock | None = None,
    ) -> None:
        if prefetcher is None or not isinstance(item, (str, os.PathLike)):
            return
        path = os.fspath(item)
        if kind == "ref_image":
            guard = lock if lock is not None else nullcontext()
            with guard:
                pil_img = pil_cache.get(path) if pil_cache is not None else None
            prefetcher.submit_image(path, pil_img)
        elif kind == "ref_video":
            prefetcher.submit_video(path)

    def _encode_from_plan(
        self,
        batch,
        device,
        state: _ReferencePlan,
        *,
        pil_cache=None,
        stage2_prefetcher=None,
    ):
        visual_misses = state.visual_misses
        audio_misses = state.audio_misses
        lock = threading.Lock() if pil_cache is not None else None
        count = len(visual_misses) + len(audio_misses)
        pool = (
            ThreadPoolExecutor(max_workers=min(_MAX_MEDIA_DECODE_WORKERS, count))
            if count > 1
            else None
        )
        image_jobs = {}

        def submit(fn, *args, **kwargs):
            if pool is None:
                return partial(fn, *args, **kwargs)
            return pool.submit(fn, *args, **kwargs).result

        def decode(kind, item):
            key = (
                os.fspath(item)
                if kind == "ref_image" and isinstance(item, (str, os.PathLike))
                else None
            )
            if key is not None and key in image_jobs:
                return image_jobs[key]
            job = submit(
                _decode_visual_item,
                kind,
                item,
                batch.width,
                batch.height,
                pil_cache,
                lock,
            )
            if key is not None:
                image_jobs[key] = job
            return job

        try:
            visual_futures = [decode(kind, item) for kind, _, _, item in visual_misses]
            audio_futures = [
                submit(base_media.load_reference_audio, path, own_track=own)
                for _, _, path, own in audio_misses
            ]
            if visual_misses:
                with self.use_declared_component(
                    component_name="vae", module=self.vae
                ) as vae:
                    for (kind, indices, key, item), fut in zip(
                        visual_misses, visual_futures, strict=True
                    ):
                        decoded = fut()
                        self._submit_stage2_prefetch(
                            stage2_prefetcher,
                            kind=kind,
                            item=item,
                            pil_cache=pil_cache,
                            lock=lock,
                        )
                        latent = self._encode_visual_item(vae, kind, decoded, device)
                        if state.cache is not None:
                            state.cache.put(key, latent)
                        if kind == "first_frame":
                            state.first_frame = latent
                        else:
                            for idx in indices:
                                state.latents[kind][idx] = latent
                _empty_cuda_cache(device)

            self._encode_audio_misses(state, device, wave_getters=audio_futures)
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)

        payload = _empty_payload(state.parents)
        state.attach_latents(payload, device)
        return payload

    def _encode_audio_work(
        self,
        audio_work: list[tuple[list[int], object, bool]],
        device: torch.device,
        *,
        wave_getters=None,
        target_slots: dict[str, torch.Tensor],
    ) -> None:
        if not audio_work:
            return
        getters = (
            wave_getters
            if wave_getters is not None
            else [
                partial(base_media.load_reference_audio, path, own_track=own)
                for _, path, own in audio_work
            ]
        )
        with self.use_declared_component(
            component_name="audio_vae", module=self.audio_vae
        ) as ear:
            for (indices, _, _), get_wave in zip(audio_work, getters, strict=True):
                wave = get_wave()
                wave_tensor = torch.from_numpy(wave)
                del wave
                latent = ear.encode(wave_tensor).detach().contiguous()
                del wave_tensor
                target_slots[str(indices[0])] = latent
        _empty_cuda_cache(device)

    def _encode_visual_parallel(
        self,
        *,
        group,
        batch: Req,
        source,
        work_items: list[tuple[str, list[int], object]],
        assignments: list[list[int]],
        audio_work: list[tuple[list[int], object, bool]],
        audio_owner: int,
        parents: list[int],
        state: _ReferencePlan | None,
        pil_cache: dict[str, Image.Image] | None,
        stage2_prefetcher=None,
    ) -> dict:
        """Encode uncached visual and audio references in parallel across SP ranks.

        Each rank runs its cost-balanced visual items with a background CPU
        decode prefetch pool so PIL/ffmpeg work overlaps with GPU Wan2.2 VAE,
        while ``audio_owner`` overlaps EAR-VAE audio encoding on the lightest
        audio-capable rank.
        """
        rank = group.rank_in_group
        world = group.world_size
        device = get_local_torch_device()

        my_items = [work_items[i] for i in assignments[rank]]
        my_audio = audio_work if rank == audio_owner else []
        local_piece = _empty_payload()
        local_cache: dict[str, Image.Image] = (
            pil_cache if rank == 0 and pil_cache is not None else {}
        )
        lock = threading.Lock()
        local_exc: BaseException | None = None
        total_local = len(my_items) + len(my_audio)
        pool = (
            ThreadPoolExecutor(max_workers=min(_PARALLEL_DECODE_WORKERS, total_local))
            if total_local > 1
            else None
        )
        try:

            def submit(fn, *args, **kwargs):
                if pool is None:
                    return partial(fn, *args, **kwargs)
                return pool.submit(fn, *args, **kwargs).result

            visual_getters = [
                submit(
                    _decode_visual_item,
                    kind,
                    source if kind == "first_frame" else item,
                    batch.width,
                    batch.height,
                    local_cache,
                    lock,
                )
                for kind, _, item in my_items
            ]
            audio_getters = [
                submit(base_media.load_reference_audio, path, own_track=own)
                for _, path, own in my_audio
            ]

            if my_items:
                with self.use_declared_component(
                    component_name="vae", module=self.vae
                ) as vae:
                    for (kind, indices, item), get_decoded in zip(
                        my_items, visual_getters, strict=True
                    ):
                        decoded = get_decoded()
                        self._submit_stage2_prefetch(
                            stage2_prefetcher,
                            kind=kind,
                            item=item,
                            pil_cache=local_cache,
                            lock=lock,
                        )
                        latent_gpu = self._encode_visual_item_gpu(
                            vae, kind, decoded, device
                        )
                        del decoded
                        if kind == "first_frame":
                            local_piece["first_frame"] = latent_gpu
                        else:
                            local_piece[_REF_FIELDS[kind]][str(indices[0])] = latent_gpu
                _empty_cuda_cache(device)

            if my_audio:
                self._encode_audio_work(
                    my_audio,
                    device,
                    wave_getters=audio_getters,
                    target_slots=local_piece["ref_audios"],
                )

            if rank == 0:
                assert state is not None
                state.attach_latents(local_piece, device)
        except Exception as exc:
            local_exc = exc
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)

        active_owners = sorted(
            {0}
            | {r for r in range(world) if assignments[r]}
            | ({audio_owner} if audio_work else set())
        )
        local_status = (
            make_rank_error_payload(local_exc, rank=rank)
            if local_exc is not None
            else {"ok": True}
        )
        # Phase 1: exchange CPU-only error status so we never broadcast GPU
        # tensors onto a failed/OOM rank and preserve OOM classification.
        failures = []
        for owner in active_owners:
            status = group.broadcast_tensor_dict(
                local_status if rank == owner else None, src=owner
            )
            if "error" in status:
                failures.append(status)
        if failures:
            # Prioritize an OOM on any rank over other local errors.
            failure = next((s for s in failures if s.get("oom")), failures[0])
            if local_exc is not None and (
                not failure.get("oom") or is_out_of_memory_error(local_exc)
            ):
                raise local_exc
            raise_rank_error_payload(failure, context="MAGI-2 conditioning failed")

        # Phase 2: all owners succeeded; gather encoded latent tensors.
        merged = _empty_payload(parents)
        for owner in active_owners:
            piece = group.broadcast_tensor_dict(
                local_piece if rank == owner else None, src=owner
            )
            if piece.get("first_frame") is not None:
                merged["first_frame"] = piece["first_frame"]
            for name in _REF_FIELDS.values():
                merged[name].update(piece.get(name, {}))

        # Replicate deduplicated visual and audio miss slots on every rank and
        # populate rank 0's bounded LRU cache for all newly encoded misses.
        for w_idx, (kind, indices, _) in enumerate(work_items):
            if kind == "first_frame":
                tensor = merged["first_frame"]
            else:
                slots = merged[_REF_FIELDS[kind]]
                tensor = slots[str(indices[0])]
                for idx in indices[1:]:
                    slots[str(idx)] = tensor
            if state is not None and state.cache is not None and tensor is not None:
                cache_key = state.visual_misses[w_idx][2]
                try:
                    state.cache.put(cache_key, tensor)
                except (RuntimeError, MemoryError):
                    logger.warning(
                        "Failed to store encoded MAGI-2 reference latent in CPU cache; "
                        "continuing without caching.",
                        exc_info=True,
                    )

        audio_slots = merged["ref_audios"]
        for a_idx, (indices, _, _) in enumerate(audio_work):
            tensor = audio_slots[str(indices[0])]
            for idx in indices[1:]:
                audio_slots[str(idx)] = tensor
            if state is not None and state.cache is not None and tensor is not None:
                cache_key = state.audio_misses[a_idx][1]
                try:
                    state.cache.put(cache_key, tensor)
                except (RuntimeError, MemoryError):
                    logger.warning(
                        "Failed to store encoded MAGI-2 audio latent in CPU cache; "
                        "continuing without caching.",
                        exc_info=True,
                    )

        return merged

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        group = get_sp_group()
        rank = group.rank_in_group
        world = group.world_size

        source = None
        state = None
        groups: list[dict] = []
        pil_cache: dict[str, Image.Image] | None = {} if rank == 0 else None
        stage2_prefetcher = (
            self._stage2_prefetch_factory()
            if self._stage2_prefetch_factory is not None
            else None
        )
        audio_capable_ranks = self._resolve_audio_capable_ranks(group)

        def build_plan():
            nonlocal source, state, groups
            sp = batch.sampling_params
            quality = sp.quality if sp is not None and sp.quality else "exact"
            # Shard uncached visual references (and overlap EAR-VAE audio on a
            # light peer rank) across SP ranks on a single host in lossless/high
            # tiers; keep exact tier strictly rank-0 serial.
            can_parallel_vae = (
                world > 1
                and self.vae is not None
                and not isinstance(self.vae, nn.Identity)
                and not is_skipped_component(self.vae)
                and _is_single_node_group(group, server_args)
                and quality_allows(quality, "lossless")
            )
            source = batch.condition_image
            if source is None:
                source = batch.image_path
            if isinstance(source, list):
                source = source[0] if source else None
            groups = base_media.parse_groups(batch.reference_groups)
            batch.extra["magi2_groups"] = groups
            state = self._plan_cache_and_misses(batch, source, groups, server_args)
            peer_audio_available = any(r != 0 for r in audio_capable_ranks)
            use_parallel = can_parallel_vae and (
                len(state.visual_misses) > 1
                or (
                    len(state.visual_misses) >= 1
                    and len(state.audio_misses) >= 1
                    and peer_audio_available
                )
            )
            if use_parallel:
                work_items = []
                for kind, indices, _, item in state.visual_misses:
                    if kind == "first_frame":
                        item = None
                    elif isinstance(item, os.PathLike):
                        item = os.fspath(item)
                    work_items.append((kind, indices, item))
                audio_work = [
                    (
                        indices,
                        os.fspath(path) if isinstance(path, os.PathLike) else path,
                        own,
                    )
                    for indices, _, path, own in state.audio_misses
                ]
                assignments, audio_owner = _assign_parallel_work(
                    work_items,
                    world=world,
                    has_audio_misses=bool(audio_work),
                    audio_capable_ranks=audio_capable_ranks,
                )
                return {
                    "parallel": True,
                    "work_items": work_items,
                    "assignments": assignments,
                    "audio_work": audio_work,
                    "audio_owner": audio_owner,
                    "audio_parents": state.parents,
                }
            payload = self._encode_from_plan(
                batch,
                get_local_torch_device(),
                state,
                pil_cache=pil_cache,
                stage2_prefetcher=stage2_prefetcher,
            )
            return {"parallel": False, "payload": payload}

        try:
            plan = broadcast_rank0_tensor_dict(
                group, build_plan, context="MAGI-2 conditioning failed"
            )

            if plan.get("parallel"):
                payload = self._encode_visual_parallel(
                    group=group,
                    batch=batch,
                    source=source if rank == 0 else None,
                    work_items=plan["work_items"],
                    assignments=plan["assignments"],
                    audio_work=plan["audio_work"],
                    audio_owner=plan["audio_owner"],
                    parents=plan["audio_parents"],
                    state=state,
                    pil_cache=pil_cache,
                    stage2_prefetcher=stage2_prefetcher,
                )
            else:
                payload = plan["payload"]
        except BaseException:
            if stage2_prefetcher is not None:
                stage2_prefetcher.close()
            raise

        if stage2_prefetcher is not None:
            batch.extra["_magi2_stage2_prefetch"] = stage2_prefetcher

        if rank == 0:
            if pil_cache:
                batch.extra["_magi2_ref_pil_cache"] = pil_cache
            if groups:
                media_digests = _collect_media_digests(groups)
                if media_digests:
                    batch.extra["_magi2_ref_media_digests"] = media_digests

        for name in _REF_FIELDS.values():
            slots = payload[name]
            payload[name] = [slots[str(i)] for i in range(len(slots))]
        batch.extra["magi2_conditions"] = payload
        return batch
